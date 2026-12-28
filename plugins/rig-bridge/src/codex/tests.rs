use std::future::Future;
use std::sync::{Arc, Mutex};

use rig_harness::rig_core::catalog::ReasoningSupport;
use rig_harness::rig_core::completion::{Effort, FinishReason, ToolDefinition};
use rig_harness::rig_core::error::FailureClass;
use rig_harness::rig_core::message::ToolName;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use super::{
    Codec, Codex, Opening, build_dynamic_tools, converse, dynamic_tool_result, image_extension,
    turn_failure,
};
use crate::harness::{
    ContextSnapshot, Controls, Event, Harness, Listed, Outcome, Part, Prompt, Steer, failure,
};
use crate::rpc::{RpcCodec, TurnCodec, Wire};
use crate::test_support::{
    drain_events, duplex_jsonrpc_server, jsonrpc_err, jsonrpc_notify, jsonrpc_ok, lock_or_recover,
    prompt_text, prompt_with_effort, reply_for, sent,
};

fn without_tools() -> Codec {
    Codec::new(Default::default(), mpsc::unbounded_channel().0)
}

fn tool_def(name: &str) -> Option<Arc<ToolDefinition>> {
    ToolName::new(name).ok().map(|name| {
        Arc::new(ToolDefinition::new(
            name,
            "desc",
            json!({ "type": "object" }),
        ))
    })
}

fn default_opening(system: &str, resume: Option<&str>, dynamic_tools: Vec<Value>) -> Opening {
    Opening {
        dir: "/session".into(),
        system: system.to_owned(),
        model: "gpt-a".to_owned(),
        resume: resume.map(str::to_owned),
        dynamic_tools,
    }
}

/// Scripted app server responder. A turn whose text is `fail` fails, `refuse`
/// does not start, `wait` stays open until steered/stopped, and `exit` closes.
fn codex_responder(signed_in: bool) -> impl FnMut(&Value) -> Option<Vec<Value>> + Send + 'static {
    move |message| {
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        let mut out = Vec::new();
        match message.get("method").and_then(Value::as_str) {
            Some("initialize") => out.push(jsonrpc_ok(&id, json!({ "userAgent": "x" }))),
            Some("account/read") => {
                let account = if signed_in {
                    json!({ "type": "chatgpt" })
                } else {
                    Value::Null
                };
                out.push(jsonrpc_ok(&id, json!({ "account": account })));
            }
            Some("thread/start" | "thread/resume") => {
                out.push(jsonrpc_ok(&id, json!({ "thread": { "id": "t1" } })));
            }
            Some("turn/start") => {
                let text = message.pointer("/params/input/0/text");
                if text == Some(&json!("exit")) {
                    return None;
                }
                let refusing = text == Some(&json!("refuse"));
                out.push(match refusing {
                    true => jsonrpc_err(&id, -32000, "busy"),
                    false => jsonrpc_ok(
                        &id,
                        json!({ "turn": { "id": "u1", "status": "inProgress" } }),
                    ),
                });
                if refusing || text == Some(&json!("wait")) {
                } else if text == Some(&json!("fail")) {
                    out.push(jsonrpc_notify(
                        "turn/completed",
                        json!({ "turn": { "status": "failed",
                            "error": { "message": "The model is not supported." } } }),
                    ));
                } else {
                    out.push(jsonrpc_notify(
                        "item/reasoning/summaryPartAdded",
                        json!({ "summaryIndex": 0 }),
                    ));
                    out.push(jsonrpc_notify(
                        "item/reasoning/summaryTextDelta",
                        json!({ "delta": "Plan" }),
                    ));
                    out.push(jsonrpc_notify(
                        "item/reasoning/summaryPartAdded",
                        json!({ "summaryIndex": 1 }),
                    ));
                    out.push(json!({ "id": 1, "method": "item/commandExecution/requestApproval", "params": {} }));
                    out.push(jsonrpc_notify(
                        "thread/tokenUsage/updated",
                        json!({ "tokenUsage": {
                            "total": { "inputTokens": 999 },
                            "last": { "inputTokens": 627, "cachedInputTokens": 100, "outputTokens": 208, "reasoningOutputTokens": 138 },
                        } }),
                    ));
                    out.push(jsonrpc_notify(
                        "item/agentMessage/delta",
                        json!({ "delta": "Hello" }),
                    ));
                    out.push(jsonrpc_notify("thread/status/changed", json!({})));
                    out.push(jsonrpc_notify(
                        "turn/completed",
                        json!({ "turn": { "status": "completed", "error": null } }),
                    ));
                }
            }
            Some("turn/interrupt") => {
                out.push(jsonrpc_ok(&id, json!({})));
                out.push(jsonrpc_notify(
                    "turn/completed",
                    json!({ "turn": { "status": "interrupted", "error": null } }),
                ));
            }
            Some("turn/steer") => {
                out.push(jsonrpc_ok(&id, json!({ "turnId": "u1" })));
                out.push(jsonrpc_notify(
                    "turn/completed",
                    json!({ "turn": { "status": "completed", "error": null } }),
                ));
            }
            _ => {}
        }
        Some(out)
    }
}

/// Runs `converse` concurrently with a driver future over a scripted duplex server.
async fn run_codex<F, Fut>(
    responder: impl FnMut(&Value) -> Option<Vec<Value>> + Send + 'static,
    codec: Codec,
    opening: Opening,
    driver: F,
) -> (
    Result<(), rig_harness::rig_core::error::ErrorReport>,
    Vec<Event>,
    Vec<Value>,
)
where
    F: FnOnce(
        Arc<Mutex<Vec<Value>>>,
        mpsc::UnboundedSender<Prompt>,
        mpsc::UnboundedSender<Steer>,
        mpsc::UnboundedSender<u64>,
    ) -> Fut,
    Fut: Future<Output = ()>,
{
    let (ours, theirs) = tokio::io::duplex(1 << 16);
    let received = Arc::<Mutex<Vec<Value>>>::default();
    let scripted = duplex_jsonrpc_server(theirs, received.clone(), false, responder);
    let (reader, writer) = tokio::io::split(ours);
    let (events_tx, mut events_rx) = mpsc::unbounded_channel();
    let mut wire = Wire::new(reader, writer, events_tx, codec);
    let (prompts_tx, prompts_rx) = mpsc::unbounded_channel();
    let (steers_tx, steers_rx) = mpsc::unbounded_channel();
    let (stops_tx, stops_rx) = mpsc::unbounded_channel();
    let (ended, ()) = tokio::join!(
        converse(
            &mut wire,
            opening,
            Controls::new(prompts_rx, steers_rx, stops_rx)
        ),
        driver(received.clone(), prompts_tx, steers_tx, stops_tx),
    );
    drop(wire);
    let _ = scripted.await;
    let events = drain_events(&mut events_rx);
    let received = lock_or_recover(&received).clone();
    (ended, events, received)
}

/// Runs `prompts` against the scripted server: the events reported and what the server received.
async fn conversation(prompts: &[&str], signed_in: bool) -> (Vec<Event>, Vec<Value>) {
    let prompts: Vec<Prompt> = prompts
        .iter()
        .map(|p| prompt_with_effort(p, Some(Effort::High)))
        .collect();
    let (ended, mut events, received) = run_codex(
        codex_responder(signed_in),
        without_tools(),
        default_opening("Be brief.", None, Vec::new()),
        |_, prompts_tx, _, _| async move {
            for prompt in prompts {
                let _ = prompts_tx.send(prompt);
            }
        },
    )
    .await;
    if let Err(why) = ended {
        events.push(Event::Done(Err(why)));
    }
    (events, received)
}

fn count_method(received: &Arc<Mutex<Vec<Value>>>, method: &str) -> usize {
    sent(&lock_or_recover(received), method).len()
}

fn params_of(received: &[Value], method: &str) -> Option<Value> {
    sent(received, method)
        .first()
        .and_then(|m| m.get("params"))
        .cloned()
}

async fn wait_for_method(received: &Arc<Mutex<Vec<Value>>>, method: &str, count: usize) {
    while count_method(received, method) < count {
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
}

#[test]
fn the_catalog_lists_the_shown_models_and_gives_none_of_them_tools() {
    let listing = json!({ "models": [
        { "slug": "gpt-a", "display_name": "GPT A", "visibility": "list", "context_window": 500000,
          "default_reasoning_level": "medium",
          "supported_reasoning_levels": [
              { "effort": "low" }, { "effort": "medium" }, { "effort": "high" }, { "effort": "xhigh" }
          ],
          "tool_mode": "code_mode_only", "multi_agent_version": "v2", "supports_search_tool": true,
          "service_tiers": [{ "id": "priority", "name": "Fast" }],
          "experimental_supported_tools": ["clock"], "apply_patch_tool_type": "freeform", "kept": 1 },
        { "slug": "gpt-hidden", "display_name": "Hidden", "visibility": "hide", "tool_mode": "code_mode_only" },
    ] });

    let read = Codex::new(&listing.to_string());
    let listed = read.as_ref().map(|(_, listed)| listed.clone());
    let catalog = read.and_then(|(codex, _)| serde_json::from_str::<Value>(&codex.catalog).ok());

    assert_eq!(
        listed,
        Some(vec![Listed {
            id: "gpt-a".to_owned(),
            name: Some("GPT A".to_owned()),
            context_window: Some(500_000),
            reasoning: ReasoningSupport::Listed {
                levels: vec![Effort::Low, Effort::Medium, Effort::High, Effort::XHigh],
                budget: None,
                can_disable: false,
                default: Some(Effort::Medium),
            },
            fast: true,
        }]),
    );
    assert_eq!(
        catalog.as_ref().and_then(|c| c.pointer("/models/0")),
        Some(&json!({
            "slug": "gpt-a", "display_name": "GPT A", "visibility": "list", "context_window": 500000,
            "default_reasoning_level": "medium",
            "supported_reasoning_levels": [
                { "effort": "low" }, { "effort": "medium" }, { "effort": "high" }, { "effort": "xhigh" }
            ],
            "tool_mode": "direct", "multi_agent_version": null, "supports_search_tool": false,
            "service_tiers": [{ "id": "priority", "name": "Fast" }],
            "experimental_supported_tools": [], "apply_patch_tool_type": null, "kept": 1,
        })),
    );
    assert_eq!(
        catalog
            .as_ref()
            .and_then(|c| c.pointer("/models/1/tool_mode")),
        Some(&json!("direct")),
    );
    assert!(Codex::new("You are not signed in.").is_none());
}

#[tokio::test]
async fn a_turn_is_answered_with_what_the_model_says_and_each_call_s_count() {
    let (events, _) = conversation(&["one", "fail"], true).await;

    let counted = events.iter().find_map(|event| match event {
        Event::Usage(u) => Some((
            u.input_tokens,
            u.cached_input_tokens,
            u.output_tokens,
            u.reasoning_tokens,
        )),
        _ => None,
    });
    let said: Vec<&Event> = events
        .iter()
        .filter(|event| !matches!(event, Event::Usage(_)))
        .collect();
    assert_eq!(counted, Some((Some(627), Some(100), Some(208), Some(138))));
    assert_eq!(
        said,
        [
            &Event::Saved("t1".to_owned()),
            &Event::Reasoning("Plan".to_owned()),
            &Event::Reasoning("\n\n".to_owned()),
            &Event::Text("Hello".to_owned()),
            &Event::Done(Ok(FinishReason::Stop)),
            &Event::Done(Err(failure("The model is not supported."))),
        ],
    );
}

#[test]
fn a_fast_prompt_asks_for_the_fast_tier_for_its_turn_alone() {
    let mut prompt = prompt_text("one");
    let tier = |prompt: &Prompt| {
        let params = Codec::command("t1", Some(prompt));
        params.get("serviceTierForTurn").cloned()
    };
    assert_eq!(tier(&prompt), None);
    prompt.fast = true;
    assert_eq!(tier(&prompt), Some(json!("priority")));
}

#[tokio::test]
async fn the_thread_opens_with_rig_s_prompt_and_nothing_to_approve() {
    let (_, received) = conversation(&["one"], true).await;

    let methods: Vec<&str> = received
        .iter()
        .filter_map(|message| message.get("method")?.as_str())
        .collect();
    assert_eq!(
        methods,
        [
            "initialize",
            "initialized",
            "account/read",
            "thread/start",
            "turn/start"
        ]
    );
    assert_eq!(
        params_of(&received, "initialize"),
        Some(json!({
            "clientInfo": { "name": "rig", "title": "Rig", "version": env!("CARGO_PKG_VERSION") },
            "capabilities": { "experimentalApi": true },
        })),
    );
    assert_eq!(
        params_of(&received, "thread/start"),
        Some(json!({
            "model": "gpt-a", "cwd": "/session", "approvalPolicy": "never", "sandbox": "read-only",
            "baseInstructions": "Be brief.", "dynamicTools": [],
        })),
    );
    assert_eq!(
        params_of(&received, "turn/start"),
        Some(json!({
            "threadId": "t1", "input": [{ "type": "text", "text": "one" }], "summary": "auto", "effort": "high",
        })),
    );
}

#[tokio::test]
async fn unexpected_server_requests_are_refused() {
    let (_, received) = conversation(&["one"], true).await;
    assert_eq!(
        reply_for(&received, 1).pointer("/error/code"),
        Some(&json!(-32601))
    );
}

#[tokio::test]
async fn a_program_that_is_not_signed_in_says_how_to_sign_in() {
    let (events, received) = conversation(&["one"], false).await;

    assert!(
        matches!(events.as_slice(), [Event::Done(Err(report))]
            if report.message == "it is not signed in: run `codex login`"
                && report.failure_class() == FailureClass::Auth),
        "{events:?}"
    );
    assert_eq!(received.len(), 3);
}

#[test]
fn effective_context_window_percent_and_image_extension_are_handled() {
    let listing = json!({ "models": [
        { "slug": "gpt-6.2-sol", "display_name": "GPT-6.2", "visibility": "list",
          "context_window": 500_000, "effective_context_window_percent": 95 }
    ] });
    let window = Codex::new(&listing.to_string())
        .and_then(|(_, listed)| listed.first().and_then(|model| model.context_window));
    assert_eq!(window, Some(475_000));

    assert_eq!(image_extension("image/jpeg"), "jpg");
    assert_eq!(image_extension("image/png; charset=binary"), "png");
    assert_eq!(image_extension("image/svg+xml"), "png");
    assert_eq!(image_extension("image/../../evil"), "png");
}

#[test]
fn token_usage_update_emits_runtime_model_context_window() {
    let counted = json!({
        "tokenUsage": {
            "last": { "inputTokens": 100, "outputTokens": 20 },
            "modelContextWindow": 475_000,
        }
    });
    let mut events = without_tools()
        .step("thread/tokenUsage/updated", &counted)
        .into_iter();
    assert_eq!(
        events.next(),
        Some(Event::Context(ContextSnapshot {
            used: None,
            window: Some(475_000)
        }))
    );
    assert!(matches!(events.next(), Some(Event::Usage(_))));
    let empty = json!({ "tokenUsage": { "last": {} } });
    assert_eq!(
        without_tools().step("thread/tokenUsage/updated", &empty),
        []
    );
}

#[tokio::test]
async fn a_steer_goes_into_the_running_turn_by_its_id() {
    let (taken, held) = oneshot::channel();
    let (ended, events, received) = run_codex(
        codex_responder(true),
        without_tools(),
        default_opening("", None, Vec::new()),
        |received, prompts, steers, _| async move {
            let _ = prompts.send(prompt_text("wait"));
            drop(prompts);
            wait_for_method(&received, "turn/start", 1).await;
            let _ = steers.send(Steer {
                parts: vec![Part::text("and b")],
                taken,
            });
        },
    )
    .await;

    assert_eq!(ended, Ok(()));
    assert_eq!(held.await, Ok(Ok(())));
    assert_eq!(
        params_of(&received, "turn/steer"),
        Some(json!({ "threadId": "t1", "expectedTurnId": "u1",
            "input": [{ "type": "text", "text": "and b" }] })),
    );
    assert_eq!(
        events,
        [
            Event::Saved("t1".to_owned()),
            Event::Done(Ok(FinishReason::Stop)),
        ]
    );
}

#[tokio::test]
async fn a_saved_thread_is_resumed_and_a_stop_interrupts_the_turn_it_names() {
    let (ended, events, received) = run_codex(
        codex_responder(true),
        without_tools(),
        default_opening("Be brief.", Some("t9"), Vec::new()),
        |received, prompts, _, stops| async move {
            for text in ["one", "wait"] {
                let _ = prompts.send(prompt_text(text));
            }
            drop(prompts);
            wait_for_method(&received, "turn/start", 2).await;
            let _ = stops.send(1);
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            assert_eq!(count_method(&received, "turn/interrupt"), 0);
            let _ = stops.send(2);
        },
    )
    .await;

    assert_eq!(ended, Ok(()));
    assert_eq!(params_of(&received, "thread/start"), None);
    assert_eq!(
        params_of(&received, "thread/resume"),
        Some(json!({
            "model": "gpt-a", "cwd": "/session", "approvalPolicy": "never", "sandbox": "read-only",
            "baseInstructions": "Be brief.", "threadId": "t9", "excludeTurns": true,
        })),
    );
    assert_eq!(
        params_of(&received, "turn/interrupt"),
        Some(json!({ "threadId": "t1", "turnId": "u1" })),
    );
    assert_eq!(sent(&received, "turn/interrupt").len(), 1);
    assert_eq!(events.first(), Some(&Event::Saved("t1".to_owned())));
    let ended: Vec<&Event> = events
        .iter()
        .filter(|e| matches!(e, Event::Done(_) | Event::Stopped))
        .collect();
    assert_eq!(
        ended,
        [&Event::Done(Ok(FinishReason::Stop)), &Event::Stopped]
    );
}

#[tokio::test]
async fn a_prompt_that_was_stopped_before_it_came_is_stopped_once_the_program_has_it() {
    let (ended, events, received) = run_codex(
        codex_responder(true),
        without_tools(),
        default_opening("", None, Vec::new()),
        |_, prompts, _, stops| async move {
            let _ = stops.send(1);
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            let _ = prompts.send(prompt_text("wait"));
        },
    )
    .await;

    assert_eq!(ended, Ok(()));
    assert_eq!(
        (
            sent(&received, "turn/start").len(),
            sent(&received, "turn/interrupt").len()
        ),
        (1, 1)
    );
    assert_eq!(events, [Event::Saved("t1".to_owned()), Event::Stopped]);
}

#[tokio::test]
async fn a_turn_the_program_refuses_to_start_fails_alone() {
    let (events, _) = conversation(&["refuse", "fail"], true).await;
    assert_eq!(
        events,
        [
            Event::Saved("t1".to_owned()),
            Event::Refused(failure("busy (-32000)")),
            Event::Done(Err(failure("The model is not supported."))),
        ]
    );
}

#[tokio::test]
async fn a_program_that_exits_as_a_turn_starts_fails_the_session_once() {
    let (events, _) = conversation(&["exit", "again"], true).await;
    assert_eq!(
        events,
        [
            Event::Saved("t1".to_owned()),
            Event::Done(Err(failure("the program exited"))),
        ]
    );
}

#[test]
fn dynamic_tool_mapping_preserves_valid_names_and_sanitizes_invalid_or_reserved_ones() {
    let tools: Vec<Arc<ToolDefinition>> = [
        "read",
        "shell",
        "rig_tool_ns_tool",
        "ns.tool",
        "mcp__ext__run",
        "read",
    ]
    .into_iter()
    .filter_map(tool_def)
    .collect();
    let (wire_to_rig, specs) = build_dynamic_tools(&tools);
    let wire_names: Vec<&str> = specs
        .iter()
        .filter_map(|spec| spec.get("name").and_then(Value::as_str))
        .collect();
    assert_eq!(
        wire_names,
        [
            "read",
            "shell",
            "rig_tool_ns_tool",
            "rig_tool_ns_tool_2",
            "rig_tool_mcp__ext__run",
        ]
    );
    assert_eq!(
        wire_to_rig.get("rig_tool_ns_tool").map(String::as_str),
        Some("rig_tool_ns_tool")
    );
    assert_eq!(
        wire_to_rig.get("rig_tool_ns_tool_2").map(String::as_str),
        Some("ns.tool")
    );
    assert_eq!(
        wire_to_rig
            .get("rig_tool_mcp__ext__run")
            .map(String::as_str),
        Some("mcp__ext__run")
    );

    let later: Vec<_> = ["ns.tool", "ns/tool", "ns.tool", "rig_tool_ns_tool"]
        .into_iter()
        .filter_map(tool_def)
        .collect();
    let (names, specs) = build_dynamic_tools(&later);
    assert_eq!(specs.len(), 3);
    assert_eq!(
        names.get("rig_tool_ns_tool_2").map(String::as_str),
        Some("ns.tool")
    );
    assert_eq!(
        names.get("rig_tool_ns_tool_3").map(String::as_str),
        Some("ns/tool")
    );

    let result = dynamic_tool_result(&Outcome {
        content: vec![
            Part::text("ok"),
            Part::Image {
                media_type: "image/png".to_owned(),
                data: "AAAA".to_owned(),
            },
        ],
        is_error: false,
    });
    assert_eq!(
        result,
        json!({
            "result": {
                "contentItems": [
                    { "type": "inputText", "text": "ok" },
                    { "type": "inputImage", "imageUrl": "data:image/png;base64,AAAA" },
                ],
                "success": true,
            }
        })
    );
    let codex = Codex {
        catalog: Arc::from("{}"),
    };
    assert_eq!(codex.note(None), "");
    assert!(!codex.retools_saved());
}

#[tokio::test]
async fn dynamic_tool_calls_run_in_parallel_and_reject_unknown_or_cancelled_calls() {
    let tools: Vec<Arc<ToolDefinition>> = ["read", "ns.tool"]
        .into_iter()
        .filter_map(tool_def)
        .collect();
    let (tool_map, dynamic_tools) = build_dynamic_tools(&tools);
    let (call_tx, mut call_rx) = mpsc::unbounded_channel();
    let mut tool_replies = 0usize;
    let responder = move |msg: &Value| {
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        let out = match msg.get("method").and_then(Value::as_str) {
            Some("initialize") => vec![jsonrpc_ok(&id, json!({ "userAgent": "x" }))],
            Some("account/read") => {
                vec![jsonrpc_ok(&id, json!({ "account": { "type": "chatgpt" } }))]
            }
            Some("thread/start") => vec![jsonrpc_ok(&id, json!({ "thread": { "id": "t1" } }))],
            Some("turn/start") => vec![
                jsonrpc_ok(&id, json!({ "turn": { "id": "u1" } })),
                json!({ "id": 10, "method": "item/tool/call", "params": { "tool": "read", "arguments": { "path": "a.txt" } } }),
                json!({ "id": 11, "method": "item/tool/call", "params": { "tool": "rig_tool_ns_tool", "arguments": "{\"k\":1}" } }),
                json!({ "id": 12, "method": "item/tool/call", "params": { "tool": "missing", "arguments": {} } }),
            ],
            None => {
                tool_replies += 1;
                if tool_replies == 3 {
                    vec![jsonrpc_notify(
                        "turn/completed",
                        json!({ "turn": { "status": "completed", "error": null } }),
                    )]
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        };
        Some(out)
    };

    let (ended, events, seen) = run_codex(
        responder,
        Codec::new(tool_map, call_tx),
        default_opening("", None, dynamic_tools),
        |_, prompts, _, _| async move {
            let _ = prompts.send(prompt_text("go"));
            drop(prompts);
            let first = call_rx.recv().await;
            let second = call_rx.recv().await;
            if let Some(call) = second {
                assert_eq!(call.name, "ns.tool");
                assert_eq!(call.arguments.get("k"), Some(&json!(1)));
                drop(call.answer);
            }
            if let Some(call) = first {
                assert_eq!(call.name, "read");
                assert_eq!(call.arguments.get("path"), Some(&json!("a.txt")));
                let _ = call.answer.send(Outcome {
                    content: vec![Part::text("contents")],
                    is_error: false,
                });
            }
        },
    )
    .await;

    assert_eq!(ended, Ok(()));
    assert_eq!(
        events,
        [
            Event::Saved("t1".to_owned()),
            Event::Done(Ok(FinishReason::Stop)),
        ]
    );
    assert_eq!(
        reply_for(&seen, 10).get("result"),
        Some(
            &json!({ "contentItems": [{ "type": "inputText", "text": "contents" }], "success": true })
        )
    );
    assert_eq!(
        reply_for(&seen, 11).pointer("/result/success"),
        Some(&json!(false))
    );
    assert_eq!(
        reply_for(&seen, 12).pointer("/result/success"),
        Some(&json!(false))
    );
}

#[test]
fn a_failed_turn_is_classified_by_its_error_info() {
    for (info, class, code) in [
        (
            json!("usageLimitExceeded"),
            FailureClass::Final,
            Some("quota_exceeded"),
        ),
        (
            json!("ContextWindowExceeded"),
            FailureClass::ContextOverflow,
            Some("context_length_exceeded"),
        ),
        (json!("unauthorized"), FailureClass::Auth, None),
        (
            json!({ "httpConnectionFailed": { "httpStatusCode": null } }),
            FailureClass::Transport,
            None,
        ),
        (
            json!({ "HttpConnectionFailed": { "httpStatusCode": 503 } }),
            FailureClass::Overloaded,
            None,
        ),
        (
            json!({ "responseTooManyFailedAttempts": { "httpStatusCode": 429 } }),
            FailureClass::RateLimited,
            None,
        ),
        (json!("other"), FailureClass::Final, None),
    ] {
        let turn = json!({ "error": { "message": "it failed", "codexErrorInfo": info } });
        let report = turn_failure(&turn);
        assert_eq!(report.failure_class(), class, "{info}");
        assert_eq!(report.is_retryable(), class.is_transient(), "{info}");
        assert_eq!(report.code.as_deref(), code, "{info}");
        assert_eq!(report.message, "it failed");
    }
}

#[test]
fn reports_native_checkpoints() {
    let mut codec = without_tools();
    assert_eq!(
        codec.step("thread/compacted", &json!({})),
        [Event::Compacted]
    );
    assert_eq!(
        codec.step(
            "item/completed",
            &json!({"item":{"type":"contextCompaction"}})
        ),
        [Event::Compacted]
    );
    assert!(
        codec
            .step("item/completed", &json!({"item":{"type":"agentMessage"}}))
            .is_empty()
    );
}
