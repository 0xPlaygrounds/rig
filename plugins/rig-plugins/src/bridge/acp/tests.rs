use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

use rig_harness::rig_core::completion::{Effort, FinishReason, Usage};
use rig_harness::rig_core::error::FailureClass;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use super::{Agent, Opening, Peer, Steering, converse, step_cumulative};
use crate::bridge::harness::{
    ContextSnapshot, Controls, Event, Part, Prompt, Steer, failure, parse_usage,
};
use crate::bridge::test_support::{
    drain_events, duplex_jsonrpc_server, jsonrpc_err, jsonrpc_notify, jsonrpc_ok, lock_or_recover,
    prompt_text, prompt_with_effort, reply_for, sent,
};

#[derive(Clone, Copy, Default)]
struct Plain<const CUMULATIVE: bool = false> {
    dynamic_effort: bool,
    steers: Option<bool>,
}

impl Plain {
    fn basic() -> Self {
        Self::default()
    }

    fn cumulative() -> Plain<true> {
        Plain::default()
    }
}

impl<const CUMULATIVE: bool> Agent for Plain<CUMULATIVE> {
    const NAME: &'static str = "plain";
    const LOGIN_HINT: &'static str = "plain login";
    const CUMULATIVE_USAGE: bool = CUMULATIVE;

    fn prepare(&self, _: &mut Command, _: &Opening) -> Result<(), String> {
        Ok(())
    }
    fn session_meta(&self, system: &str) -> Value {
        json!({ "system": system })
    }
    fn sign_in(&self, _: &Value) -> Option<String> {
        Some("cached".to_owned())
    }
    fn model_note(&self, _: Option<&std::path::Path>) -> String {
        String::new()
    }
    fn is_rig_tool(&self, tool_call: &Value, _: Option<&str>) -> bool {
        tool_call.get("title").and_then(Value::as_str) == Some("rig")
    }
    fn effort_value(&self, effort: Effort) -> Option<&'static str> {
        self.dynamic_effort.then(|| effort.as_str())
    }
    fn steer(&self, _: &Value, session: &str, _: &[Part]) -> Option<Steering> {
        Some(match self.steers? {
            true => Steering::Prompt,
            false => Steering::Request("x/steer", json!({ "sessionId": session })),
        })
    }
    fn steered(&self, result: &Value) -> bool {
        result.get("status") == Some(&json!("queued"))
    }
}

fn session_update(session: &str, kind: &str, text: &str) -> Value {
    jsonrpc_notify(
        "session/update",
        json!({
            "sessionId": session,
            "update": { "sessionUpdate": kind, "content": { "type": "text", "text": text } },
        }),
    )
}

fn end_turn(id: &Value, usage: Option<Value>) -> Value {
    let result = match usage {
        Some(usage) => json!({ "stopReason": "end_turn", "usage": usage }),
        None => json!({ "stopReason": "end_turn" }),
    };
    jsonrpc_ok(id, result)
}

fn first_ptr<'a>(received: &'a [Value], method: &str, ptr: &str) -> Option<&'a Value> {
    sent(received, method)
        .first()
        .and_then(|msg| msg.pointer(ptr))
}

fn usage_events(events: &[Event]) -> Vec<Usage> {
    events
        .iter()
        .filter_map(|ev| match ev {
            Event::Usage(u) => Some(*u),
            _ => None,
        })
        .collect()
}

/// Runs `prompts` against a scripted ACP duplex responder. Returning `None`
/// falls back to default ACP responses (`session/new` -> `s1`, requests -> `{}`).
async fn run_acp(
    agent: impl Agent,
    system: &str,
    prompts: Vec<Prompt>,
    responder: impl FnMut(Option<&str>, &Value) -> Option<Vec<Value>> + Send + 'static,
) -> (Vec<Event>, Vec<Value>) {
    run_acp_on(
        agent,
        system,
        None,
        prompts,
        mpsc::unbounded_channel().1,
        mpsc::unbounded_channel().1,
        responder,
    )
    .await
}

async fn run_acp_on(
    agent: impl Agent,
    system: &str,
    resume: Option<&str>,
    prompts: Vec<Prompt>,
    steers: mpsc::UnboundedReceiver<Steer>,
    stops: mpsc::UnboundedReceiver<u64>,
    mut responder: impl FnMut(Option<&str>, &Value) -> Option<Vec<Value>> + Send + 'static,
) -> (Vec<Event>, Vec<Value>) {
    let (client, server) = tokio::io::duplex(1 << 16);
    let received = Arc::<Mutex<Vec<Value>>>::default();
    let task = duplex_jsonrpc_server(server, received.clone(), true, move |msg| {
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        let method = msg.get("method").and_then(Value::as_str);
        Some(responder(method, &id).unwrap_or_else(|| match method {
            Some("session/new") => vec![jsonrpc_ok(&id, json!({ "sessionId": "s1" }))],
            Some(_) => vec![jsonrpc_ok(&id, json!({}))],
            None => Vec::new(),
        }))
    });

    let (reader, writer) = tokio::io::split(client);
    let (events_tx, mut events_rx) = mpsc::unbounded_channel();
    let (prompts_tx, prompts_rx) = mpsc::unbounded_channel();
    for prompt in prompts {
        let _ = prompts_tx.send(prompt);
    }
    drop(prompts_tx);
    let mut peer = crate::bridge::rpc::Wire::new(reader, writer, events_tx, Peer::new(agent));
    let ended = converse(
        &mut peer,
        Opening {
            dir: PathBuf::from("/work"),
            resume: resume.map(str::to_owned),
            system: system.to_owned(),
            model: "model-1".to_owned(),
            effort: None,
            mcp_url: "http://127.0.0.1:1/mcp".to_owned(),
            mcp_token: "secret".to_owned(),
            tools: vec!["read".to_owned()],
        },
        Controls::new(prompts_rx, steers, stops),
    )
    .await;
    drop(peer);
    let _ = task.await;
    let mut events = drain_events(&mut events_rx);
    if let Err(why) = ended {
        events.push(Event::Done(Err(why)));
    }
    (events, lock_or_recover(&received).clone())
}

async fn conversation() -> (Vec<Event>, Vec<Value>) {
    let mut signed_in = false;
    let mut asked = 100u64;
    run_acp(
        Plain::basic(),
        "Be brief.",
        vec![prompt_text("one"), prompt_text("two")],
        move |method, id| match method {
            Some("initialize") => Some(vec![jsonrpc_ok(id, json!({ "protocolVersion": 1 }))]),
            Some("session/new") if !signed_in => {
                Some(vec![jsonrpc_err(id, -32000, "Authentication required")])
            }
            Some("authenticate") => {
                signed_in = true;
                Some(vec![jsonrpc_ok(id, json!({}))])
            }
            Some("session/prompt") => {
                let options = json!([
                    { "optionId": "no", "kind": "reject_once" },
                    { "optionId": "yes", "kind": "allow_once" },
                ]);
                let mut out = vec![
                    session_update("s1", "agent_thought_chunk", "thinking"),
                    session_update("s1", "agent_message_chunk", "Hello"),
                    session_update("s1", "tool_call", "ignored"),
                ];
                for title in ["rig", "terminal"] {
                    asked += 1;
                    out.push(
                        json!({ "id": asked, "method": "session/request_permission", "params": {
                        "sessionId": "s1", "toolCall": { "title": title }, "options": options,
                    } }),
                    );
                }
                out.push(json!({ "id": 999, "method": "fs/read_text_file", "params": {} }));
                out.push(end_turn(
                    id,
                    Some(json!({ "inputTokens": 10, "outputTokens": 5, "cachedReadTokens": 4 })),
                ));
                Some(out)
            }
            _ => None,
        },
    )
    .await
}

#[tokio::test]
async fn a_prompt_is_answered_with_what_the_agent_says_and_counts() {
    let (mut events, _) = conversation().await;

    assert_eq!(events.first(), Some(&Event::Saved("s1".to_owned())));
    events.remove(0);
    assert_eq!(
        events.get(..2),
        Some(
            [
                Event::Reasoning("thinking".to_owned()),
                Event::Text("Hello".to_owned())
            ]
            .as_slice()
        ),
    );
    let counted = events.get(2).and_then(|event| match event {
        Event::Usage(usage) => Some((
            usage.input_tokens,
            usage.output_tokens,
            usage.cached_input_tokens,
        )),
        _ => None,
    });
    assert_eq!(counted, Some((Some(10), Some(5), Some(4))));
    assert_eq!(events.get(3), Some(&Event::Done(Ok(FinishReason::Stop))));
    assert_eq!(events.last(), Some(&Event::Done(Ok(FinishReason::Stop))));
}

#[tokio::test]
async fn the_session_opens_signed_in_with_rig_s_server_and_the_model() {
    let (_, received) = conversation().await;

    let methods: Vec<&str> = received
        .iter()
        .filter_map(|message| message.get("method")?.as_str())
        .take(6)
        .collect();
    assert_eq!(
        methods,
        [
            "initialize",
            "session/new",
            "authenticate",
            "session/new",
            "session/set_model",
            "session/prompt"
        ],
    );
    assert_eq!(
        first_ptr(&received, "session/new", "/params"),
        Some(&json!({
            "cwd": "/work",
            "mcpServers": [{
                "type": "http", "name": "rig", "url": "http://127.0.0.1:1/mcp",
                "headers": [{ "name": "Authorization", "value": "Bearer secret" }],
            }],
            "_meta": { "system": "Be brief." },
        })),
    );
    assert_eq!(
        first_ptr(&received, "initialize", "/params/clientCapabilities"),
        Some(
            &json!({ "fs": { "readTextFile": false, "writeTextFile": false }, "terminal": false })
        ),
    );
    assert_eq!(
        first_ptr(&received, "session/set_model", "/params/modelId"),
        Some(&json!("model-1")),
    );
}

#[tokio::test]
async fn a_request_sharing_the_open_id_is_not_the_answer() {
    let (events, received) = run_acp(Plain::basic(), "", Vec::new(), |method, id| {
        (method == Some("session/new")).then(|| {
            vec![
                json!({ "id": id, "method": "fs/read_text_file" }),
                json!({ "id": id, "method": null, "result": { "sessionId": "wrong" } }),
                jsonrpc_ok(id, json!({ "sessionId": "right" })),
            ]
        })
    })
    .await;
    assert_eq!(events, [Event::Saved("right".to_owned())]);
    let open_id = first_ptr(&received, "session/new", "/id");
    let refusal = received
        .iter()
        .find(|msg| msg.pointer("/error/code") == Some(&json!(-32601)));
    assert!(open_id.is_some());
    assert_eq!(refusal.and_then(|msg| msg.get("id")), open_id);
}

#[test]
fn only_grok_overrides_the_system_prompt_in_session_metadata() {
    assert_eq!(
        crate::bridge::grok::Grok.session_meta("Be brief."),
        json!({ "systemPromptOverride": "Be brief." })
    );
    assert_eq!(
        crate::bridge::antigravity::Antigravity.session_meta("Be brief."),
        json!({})
    );
    assert_eq!(
        crate::bridge::copilot::Copilot.session_meta("Be brief."),
        json!({})
    );
}

#[tokio::test]
async fn the_system_prompt_goes_in_session_metadata_not_in_user_messages() {
    let (_, received) = conversation().await;

    assert_eq!(
        first_ptr(&received, "session/new", "/params/_meta/system"),
        Some(&json!("Be brief."))
    );
    let prompts: Vec<Value> = sent(&received, "session/prompt")
        .into_iter()
        .filter_map(|prompt| prompt.pointer("/params/prompt").cloned())
        .collect();
    assert_eq!(
        prompts,
        vec![
            json!([{ "type": "text", "text": "one" }]),
            json!([{ "type": "text", "text": "two" }]),
        ],
    );
}

#[tokio::test]
async fn only_rig_s_tools_are_permitted_and_other_requests_refused() {
    let (_, received) = conversation().await;

    assert_eq!(
        reply_for(&received, 101).pointer("/result/outcome"),
        Some(&json!({ "outcome": "selected", "optionId": "yes" })),
    );
    assert_eq!(
        reply_for(&received, 102).pointer("/result/outcome"),
        Some(&json!({ "outcome": "selected", "optionId": "no" })),
    );
    assert_eq!(
        reply_for(&received, 999).pointer("/error/code"),
        Some(&json!(-32601))
    );
}

#[tokio::test]
async fn usage_update_session_window_and_max_tokens_are_emitted_cleanly() {
    let usage_update = |used: u64| {
        jsonrpc_notify(
            "session/update",
            json!({ "update": { "sessionUpdate": "usage_update", "used": used, "size": 1048576 } }),
        )
    };
    let (events, _) = run_acp(
        Plain::basic(),
        "",
        vec![prompt_text("go")],
        move |method, id| match method {
            Some("session/new") => Some(vec![jsonrpc_ok(
                id,
                json!({
                    "sessionId": "s1",
                    "models": { "availableModels": [{ "modelId": "model-1", "_meta": { "totalContextTokens": 256000 } }] }
                }),
            )]),
            Some("session/prompt") => Some(vec![
                usage_update(0),
                usage_update(100_000),
                usage_update(105_000),
                jsonrpc_ok(
                    id,
                    json!({
                        "stopReason": "max_tokens",
                        "usage": { "inputTokens": 3500000, "outputTokens": 40000, "cachedReadTokens": 3300000, "totalTokens": 3540000 }
                    }),
                ),
            ]),
            _ => None,
        },
    )
    .await;

    let contexts: Vec<ContextSnapshot> = events
        .iter()
        .filter_map(|event| match event {
            Event::Context(snapshot) => Some(*snapshot),
            _ => None,
        })
        .collect();
    assert_eq!(
        contexts.first().copied(),
        Some(ContextSnapshot {
            used: None,
            window: Some(256_000)
        })
    );
    assert_eq!(
        contexts.last().copied(),
        Some(ContextSnapshot {
            used: Some(105_000),
            window: Some(1_048_576)
        })
    );
    let usage = usage_events(&events).into_iter().next();
    assert_eq!(usage.and_then(|u| u.input_tokens), Some(3_500_000));
    assert_eq!(usage.and_then(|u| u.output_tokens), Some(40_000));
    assert_eq!(events.last(), Some(&Event::Done(Ok(FinishReason::Length))));
}

#[tokio::test]
async fn acp_updates_reasoning_effort_mid_session_and_restores_default() {
    let (_, received) = run_acp(
        Plain {
            dynamic_effort: true,
            ..Plain::basic()
        },
        "",
        vec![
            prompt_with_effort("first", None),
            prompt_with_effort("second", Some(Effort::Low)),
            prompt_with_effort("third", Some(Effort::Low)),
            prompt_with_effort("fourth", None),
        ],
        |method, id| match method {
            Some("session/new") => Some(vec![jsonrpc_ok(
                id,
                json!({
                    "sessionId": "s1",
                    "configOptions": [{ "id": "reasoning_effort", "currentValue": "medium" }]
                }),
            )]),
            Some("session/prompt") => Some(vec![end_turn(id, None)]),
            _ => None,
        },
    )
    .await;

    let updates: Vec<&str> = sent(&received, "session/set_config_option")
        .into_iter()
        .filter_map(|msg| msg.pointer("/params/value").and_then(Value::as_str))
        .collect();
    assert_eq!(updates, vec!["low", "medium"]);
}

#[tokio::test]
async fn cumulative_usage_agent_emits_per_turn_deltas_and_handles_resets() {
    let mut turns = vec![
        json!({ "inputTokens": 6000, "outputTokens": 20, "cachedReadTokens": 5000, "cachedWriteTokens": 100 }),
        json!({ "inputTokens": 27799, "outputTokens": 93, "cachedReadTokens": 23570, "cachedWriteTokens": 4214 }),
        json!({ "inputTokens": 22139, "outputTokens": 76, "cachedReadTokens": 17982, "cachedWriteTokens": 4145 }),
    ];
    let (events, _) = run_acp(
        Plain::cumulative(),
        "",
        vec![prompt_text("one"), prompt_text("two"), prompt_text("three")],
        move |method, id| {
            (method == Some("session/prompt")).then(|| vec![end_turn(id, turns.pop())])
        },
    )
    .await;

    let usages: Vec<_> = usage_events(&events)
        .into_iter()
        .map(|u| {
            (
                u.input_tokens,
                u.output_tokens,
                u.cached_input_tokens,
                u.cache_creation_input_tokens,
                u.total_tokens,
            )
        })
        .collect();
    assert_eq!(
        usages,
        vec![
            (Some(22139), Some(76), Some(17982), Some(4145), Some(22215)),
            (Some(5660), Some(17), Some(5588), Some(69), Some(5677)),
            (Some(6000), Some(20), Some(5000), Some(100), Some(6020)),
        ]
    );
}

async fn steered(takes_over: bool) -> (Vec<Event>, Vec<Value>, Option<Result<(), String>>) {
    let (steers, steered) = mpsc::unbounded_channel();
    let (taken, mut held) = oneshot::channel();
    let mut steer = Some(Steer {
        parts: vec![Part::text("and b")],
        taken,
    });
    let mut first = Value::Null;
    let ends = |id: &Value, input: u64| {
        end_turn(id, Some(json!({ "inputTokens": input, "outputTokens": 1 })))
    };
    let (events, received) = run_acp_on(
        Plain {
            steers: Some(takes_over),
            ..Plain::basic()
        },
        "",
        None,
        vec![prompt_text("one")],
        steered,
        mpsc::unbounded_channel().1,
        move |method, id| match method {
            Some("session/prompt") if first.is_null() => {
                first = id.clone();
                if let Some(steer) = steer.take() {
                    let _ = steers.send(steer);
                }
                Some(Vec::new())
            }
            Some("session/prompt") => Some(vec![ends(&first, 10), ends(id, 20)]),
            Some("x/steer") => Some(vec![
                jsonrpc_ok(id, json!({ "status": "queued" })),
                ends(&first, 10),
            ]),
            _ => None,
        },
    )
    .await;
    (events, received, held.try_recv().ok())
}

#[tokio::test]
async fn a_steer_is_the_agent_s_own_request_beside_the_prompt() {
    let (events, received, taken) = steered(false).await;

    assert_eq!(taken, Some(Ok(())));
    assert_eq!(sent(&received, "x/steer").len(), 1);
    assert_eq!(sent(&received, "session/prompt").len(), 1);
    assert_eq!(events.last(), Some(&Event::Done(Ok(FinishReason::Stop))));
}

#[tokio::test]
async fn a_steer_sent_as_the_next_prompt_carries_the_turn_on_under_it() {
    let (events, received, taken) = steered(true).await;

    assert_eq!(taken, Some(Ok(())));
    assert_eq!(
        sent(&received, "session/prompt")
            .last()
            .and_then(|sent| sent.pointer("/params/prompt")),
        Some(&json!([{ "type": "text", "text": "and b" }])),
    );
    let counted: Vec<_> = usage_events(&events)
        .into_iter()
        .map(|u| u.input_tokens)
        .collect();
    assert_eq!(counted, [Some(10), Some(20)]);
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Done(_)))
            .count(),
        1
    );
    assert_eq!(events.last(), Some(&Event::Done(Ok(FinishReason::Stop))));
}

#[tokio::test]
async fn a_saved_session_is_resumed_or_loaded_and_what_it_reports_again_is_no_answer() {
    for (able, opens) in [
        (
            json!({ "loadSession": true, "sessionCapabilities": { "resume": {} } }),
            "session/resume",
        ),
        (json!({ "loadSession": true }), "session/load"),
        (
            json!({ "loadSession": true, "sessionCapabilities": { "resume": false } }),
            "session/load",
        ),
    ] {
        let (events, received) = run_acp_on(
            Plain::basic(),
            "Be brief.",
            Some("s9"),
            vec![prompt_text("two")],
            mpsc::unbounded_channel().1,
            mpsc::unbounded_channel().1,
            move |method, id| match method {
                Some("initialize") => {
                    Some(vec![jsonrpc_ok(id, json!({ "agentCapabilities": able }))])
                }
                Some("session/load") => Some(vec![
                    session_update("s9", "agent_message_chunk", "echo: one"),
                    jsonrpc_ok(id, Value::Null),
                ]),
                Some("session/prompt") => Some(vec![
                    session_update("s9", "agent_message_chunk", "echo: two"),
                    end_turn(id, None),
                ]),
                _ => None,
            },
        )
        .await;

        assert_eq!(
            events,
            [
                Event::Saved("s9".to_owned()),
                Event::Text("echo: two".to_owned()),
                Event::Done(Ok(FinishReason::Stop)),
            ],
            "{opens}"
        );
        assert_eq!(
            first_ptr(&received, opens, "/params/sessionId"),
            Some(&json!("s9")),
            "{opens}"
        );
        assert_eq!(
            first_ptr(&received, opens, "/params/_meta/system"),
            Some(&json!("Be brief.")),
            "{opens}"
        );
        assert!(sent(&received, "session/new").is_empty());
        assert_eq!(
            first_ptr(&received, "session/prompt", "/params/prompt"),
            Some(&json!([{ "type": "text", "text": "two" }])),
        );
    }
}

async fn run_stopped(prompts: &[&str], stop_ids: &'static [u64]) -> (Vec<Event>, Vec<Value>) {
    let (stops, stopped) = mpsc::unbounded_channel();
    let mut first = Value::Null;
    run_acp_on(
        Plain::basic(),
        "",
        None,
        prompts.iter().copied().map(prompt_text).collect(),
        mpsc::unbounded_channel().1,
        stopped,
        move |method, id| match method {
            Some("session/prompt") if first.is_null() => {
                first = id.clone();
                for &stop in stop_ids {
                    let _ = stops.send(stop);
                }
                Some(Vec::new())
            }
            Some("session/cancel") => Some(vec![jsonrpc_ok(
                &first,
                json!({ "stopReason": "cancelled" }),
            )]),
            _ => None,
        },
    )
    .await
}

#[tokio::test]
async fn a_stop_cancels_the_prompt_being_answered() {
    let (events, received) = run_stopped(&["one"], &[0, 1]).await;

    let cancelled = sent(&received, "session/cancel");
    assert_eq!(cancelled.len(), 1);
    assert_eq!(
        cancelled.first().and_then(|sent| sent.get("params")),
        Some(&json!({ "sessionId": "s1" })),
    );
    assert_eq!(events.last(), Some(&Event::Stopped));
}

#[tokio::test]
async fn a_stop_for_the_next_prompt_that_comes_during_this_one_cancels_the_next() {
    let (_, received) = run_stopped(&["one", "two"], &[2, 1]).await;

    assert_eq!(sent(&received, "session/prompt").len(), 2);
    assert_eq!(sent(&received, "session/cancel").len(), 2);
}

#[tokio::test]
async fn a_cumulative_counter_left_out_of_one_result_keeps_its_total() {
    let mut results = vec![
        json!({ "inputTokens": 2000, "outputTokens": 400, "cachedReadTokens": 1200 }),
        json!({ "inputTokens": 1500, "outputTokens": 300 }),
        json!({ "inputTokens": 1000, "outputTokens": 200, "cachedReadTokens": 800 }),
    ];
    let (events, _) = run_acp(
        Plain::cumulative(),
        "",
        vec![prompt_text("one"), prompt_text("two"), prompt_text("three")],
        move |method, id| {
            (method == Some("session/prompt")).then(|| vec![end_turn(id, results.pop())])
        },
    )
    .await;

    let counted: Vec<_> = usage_events(&events)
        .into_iter()
        .map(|u| (u.input_tokens, u.cached_input_tokens))
        .collect();
    assert_eq!(
        counted,
        [
            (Some(1000), Some(800)),
            (Some(500), None),
            (Some(500), Some(400))
        ]
    );
}

#[test]
fn a_cumulative_total_is_counted_once_past_a_result_that_leaves_counters_out() {
    let steps = |results: &[Value]| {
        let mut totals = Usage::new();
        let mut steps = Vec::new();
        for result in results {
            let (kept, step) = step_cumulative(totals, parse_usage(result, false)?);
            totals = kept;
            steps.push(step.total_tokens);
        }
        Some(steps)
    };
    assert_eq!(
        steps(&[
            json!({ "inputTokens": 100, "outputTokens": 20 }),
            json!({ "totalTokens": 180 }),
            json!({ "inputTokens": 160, "outputTokens": 40 }),
        ]),
        Some(vec![Some(120), Some(60), Some(20)])
    );
    assert_eq!(
        steps(&[
            json!({ "inputTokens": 100, "outputTokens": 20, "totalTokens": 120 }),
            json!({ "inputTokens": 120, "totalTokens": 150 }),
            json!({ "inputTokens": 130, "outputTokens": 35, "totalTokens": 165 }),
        ]),
        Some(vec![Some(120), Some(30), Some(15)])
    );
    assert_eq!(
        steps(&[
            json!({ "inputTokens": 100, "outputTokens": 20 }),
            json!({ "totalTokens": 50 }),
            json!({ "totalTokens": 70 }),
        ]),
        Some(vec![Some(120), Some(50), Some(20)])
    );
}

#[test]
fn an_error_response_is_rejected_credentials_only_when_it_asks_for_a_sign_in() {
    let auth = super::rpc_failure(crate::bridge::rpc::RpcError::Refused {
        code: super::AUTH_REQUIRED,
        message: "sign in".to_owned(),
    });
    assert_eq!(auth.failure_class(), FailureClass::Auth);
    let other = super::rpc_failure(crate::bridge::rpc::RpcError::Refused {
        code: -32603,
        message: "corrupted thinking signature".to_owned(),
    });
    assert_eq!(other, failure("corrupted thinking signature (-32603)"));
    assert_eq!(other.failure_class(), FailureClass::Final);
    assert_eq!(
        crate::bridge::harness::refusal().failure_class(),
        FailureClass::Refusal
    );
}

async fn assert_signed_out(init: Value, allow_auth: bool) {
    let (events, _) = run_acp(
        Plain::basic(),
        "",
        vec![prompt_text("one")],
        move |method, id| match method {
            Some("initialize") => Some(vec![jsonrpc_ok(id, init.clone())]),
            Some("authenticate") if allow_auth => Some(vec![jsonrpc_ok(id, json!({}))]),
            Some(_) => Some(vec![jsonrpc_err(id, -32000, "Authentication required")]),
            None => Some(Vec::new()),
        },
    )
    .await;
    assert!(
        matches!(events.as_slice(), [Event::Done(Err(report))]
            if report.failure_class() == FailureClass::Auth
                && report.message.contains("plain login")),
        "{events:?}"
    );
}

#[tokio::test]
async fn an_agent_left_signed_out_fails_to_start_with_rejected_credentials() {
    assert_signed_out(json!({ "protocolVersion": 1 }), false).await;
}

#[tokio::test]
async fn an_agent_still_signed_out_after_authenticate_fails_with_rejected_credentials() {
    assert_signed_out(
        json!({ "protocolVersion": 1, "authMethods": [{ "id": "oauth" }] }),
        true,
    )
    .await;
}
