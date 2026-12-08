use std::sync::{Arc, Mutex, PoisonError};

use rig_harness::rig_core::catalog::ReasoningSupport;
use rig_harness::rig_core::completion::{Effort, FinishReason};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};
use tokio::sync::{mpsc, oneshot};

use super::{Codec, Codex, Opening, Wire, converse, image_extension};
use crate::harness::{ContextSnapshot, Event, Listed, Part, Prompt, Steer};
use crate::rpc::RpcCodec;

#[test]
fn the_catalog_lists_the_shown_models_and_gives_none_of_them_tools() {
    let listing = json!({ "models": [
        { "slug": "gpt-a", "display_name": "GPT A", "visibility": "list", "context_window": 500000,
          "default_reasoning_level": "medium",
          "supported_reasoning_levels": [
              { "effort": "low" }, { "effort": "medium" }, { "effort": "high" }, { "effort": "xhigh" }
          ],
          "tool_mode": "code_mode_only", "multi_agent_version": "v2", "supports_search_tool": true,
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
        }]),
    );
    assert_eq!(
        catalog
            .as_ref()
            .and_then(|catalog| catalog.pointer("/models/0")),
        Some(&json!({
            "slug": "gpt-a", "display_name": "GPT A", "visibility": "list", "context_window": 500000,
            "default_reasoning_level": "medium",
            "supported_reasoning_levels": [
                { "effort": "low" }, { "effort": "medium" }, { "effort": "high" }, { "effort": "xhigh" }
            ],
            "tool_mode": "direct", "multi_agent_version": null, "supports_search_tool": false,
            "experimental_supported_tools": [], "apply_patch_tool_type": null, "kept": 1,
        })),
    );
    assert_eq!(
        catalog
            .as_ref()
            .and_then(|catalog| catalog.pointer("/models/1/tool_mode")),
        Some(&json!("direct")),
    );
    assert!(Codex::new("You are not signed in.").is_none());
}

/// What the scripted program was sent, in order.
type Received = Arc<Mutex<Vec<Value>>>;

/// A scripted app server on the other end of `stream`. It answers a turn
/// with a reasoning summary, an approval request for one of Rig's tools
/// and for something else, a counted model call and a sentence; a turn
/// whose text is `fail` fails, one whose text is `refuse` does not start,
/// one whose text is `wait` goes on until it is steered, and one whose text
/// is `exit` is the program's last.
async fn server(stream: DuplexStream, received: Received, signed_in: bool) {
    let (reader, mut writer) = tokio::io::split(stream);
    let mut lines = BufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        received
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(message.clone());
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        let notify = |method: &str, params: Value| json!({ "method": method, "params": params });
        let mut out = Vec::new();
        match message.get("method").and_then(Value::as_str) {
            Some("initialize") => out.push(json!({ "id": id, "result": { "userAgent": "x" } })),
            Some("account/read") => {
                let account = if signed_in {
                    json!({ "type": "chatgpt" })
                } else {
                    Value::Null
                };
                out.push(json!({ "id": id, "result": { "account": account } }));
            }
            Some("thread/start" | "thread/resume") => {
                out.push(notify(
                    "mcpServer/startupStatus/updated",
                    json!({ "name": "rig", "status": "starting" }),
                ));
                out.push(json!({ "id": id, "result": { "thread": { "id": "t1" } } }));
                out.push(notify(
                    "mcpServer/startupStatus/updated",
                    json!({ "name": "other", "status": "failed" }),
                ));
                out.push(notify(
                    "mcpServer/startupStatus/updated",
                    json!({ "name": "rig", "status": "ready" }),
                ));
            }
            Some("turn/start") => {
                let text = message.pointer("/params/input/0/text");
                let failing = text == Some(&json!("fail"));
                if text == Some(&json!("exit")) {
                    return;
                }
                let refusing = text == Some(&json!("refuse"));
                out.push(match refusing {
                    true => json!({ "id": id, "error": { "code": -32000, "message": "busy" } }),
                    false => json!({ "id": id, "result": { "turn": { "id": "u1", "status": "inProgress" } } }),
                });
                if refusing || text == Some(&json!("wait")) {
                } else if failing {
                    out.push(notify(
                        "turn/completed",
                        json!({ "turn": { "status": "failed",
                        "error": { "message": "The model is not supported." } } }),
                    ));
                } else {
                    out.push(notify(
                        "item/reasoning/summaryPartAdded",
                        json!({ "summaryIndex": 0 }),
                    ));
                    out.push(notify(
                        "item/reasoning/summaryTextDelta",
                        json!({ "delta": "Plan" }),
                    ));
                    out.push(notify(
                        "item/reasoning/summaryPartAdded",
                        json!({ "summaryIndex": 1 }),
                    ));
                    // The program's request ids are its own, from 0.
                    out.push(json!({ "id": 0, "method": "mcpServer/elicitation/request",
                        "params": { "serverName": "rig", "message": "Allow?" } }));
                    out.push(json!({ "id": 1, "method": "item/commandExecution/requestApproval", "params": {} }));
                    out.push(notify("thread/tokenUsage/updated", json!({ "tokenUsage": {
                        "total": { "inputTokens": 999 },
                        "last": { "inputTokens": 627, "cachedInputTokens": 100, "outputTokens": 208, "reasoningOutputTokens": 138 },
                    } })));
                    out.push(notify(
                        "item/agentMessage/delta",
                        json!({ "delta": "Hello" }),
                    ));
                    out.push(notify("thread/status/changed", json!({})));
                    out.push(notify(
                        "turn/completed",
                        json!({ "turn": { "status": "completed", "error": null } }),
                    ));
                }
            }
            Some("turn/interrupt") => {
                out.push(json!({ "id": id, "result": {} }));
                out.push(notify(
                    "turn/completed",
                    json!({ "turn": { "status": "interrupted", "error": null } }),
                ));
            }
            Some("turn/steer") => {
                out.push(json!({ "id": id, "result": { "turnId": "u1" } }));
                out.push(notify(
                    "turn/completed",
                    json!({ "turn": { "status": "completed", "error": null } }),
                ));
            }
            _ => {}
        }
        for message in out {
            if writer
                .write_all(format!("{message}\n").as_bytes())
                .await
                .is_err()
            {
                return;
            }
        }
    }
}

/// Runs `prompts` against the scripted server: the events reported and
/// what the server received.
async fn conversation(prompts: &[&str], signed_in: bool) -> (Vec<Event>, Vec<Value>) {
    let (ours, theirs) = tokio::io::duplex(1 << 16);
    let received = Received::default();
    let scripted = tokio::spawn(server(theirs, received.clone(), signed_in));
    let (reader, writer) = tokio::io::split(ours);
    let (events, mut reported) = mpsc::unbounded_channel();
    let mut wire = Wire::new(reader, writer, events);
    let (sender, prompted) = mpsc::unbounded_channel();
    for prompt in prompts {
        let _ = sender.send(Prompt {
            parts: vec![Part::Text((*prompt).to_owned())],
            effort: Some(Effort::High),
        });
    }
    drop(sender);
    let opening = Opening {
        dir: "/session".into(),
        system: "Be brief.".to_owned(),
        model: "gpt-a".to_owned(),
        resume: None,
    };
    let (steers, stops) = (mpsc::unbounded_channel().1, mpsc::unbounded_channel().1);
    let ended = converse(&mut wire, opening, prompted, steers, stops).await;
    drop(wire);
    let _ = scripted.await;
    let mut events = Vec::new();
    while let Ok(event) = reported.try_recv() {
        events.push(event);
    }
    if let Err(why) = ended {
        events.push(Event::Done(Err(why)));
    }
    let received = received
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    (events, received)
}

#[tokio::test]
async fn a_turn_is_answered_with_what_the_model_says_and_each_call_s_count() {
    let (events, _) = conversation(&["one", "fail"], true).await;

    let counted = events.iter().find_map(|event| match event {
        Event::Usage(usage) => Some((
            usage.input_tokens,
            usage.cached_input_tokens,
            usage.output_tokens,
            usage.reasoning_tokens,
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
            &Event::Done(Err("The model is not supported.".to_owned())),
        ],
    );
}

#[tokio::test]
async fn the_thread_opens_with_rig_s_prompt_and_nothing_to_approve() {
    let (_, received) = conversation(&["one"], true).await;

    let sent = |method: &str| {
        let named =
            |message: &&Value| message.get("method").and_then(Value::as_str) == Some(method);
        received
            .iter()
            .find(named)
            .and_then(|message| message.get("params"))
            .cloned()
    };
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
        sent("thread/start"),
        Some(json!({
            "model": "gpt-a", "cwd": "/session", "approvalPolicy": "never", "sandbox": "read-only",
            "baseInstructions": "Be brief.",
        })),
    );
    assert_eq!(
        sent("turn/start"),
        Some(json!({
            "threadId": "t1", "input": [{ "type": "text", "text": "one" }], "summary": "auto", "effort": "high",
        })),
    );
}

#[tokio::test]
async fn only_a_call_of_rig_s_tools_is_approved() {
    let (_, received) = conversation(&["one"], true).await;

    let answer = |id: u64| {
        let answered = |message: &&Value| {
            message.get("method").is_none() && message.get("id").and_then(Value::as_u64) == Some(id)
        };
        received.iter().find(answered).cloned().unwrap_or_default()
    };
    assert_eq!(
        answer(0).get("result"),
        Some(&json!({ "action": "accept", "content": null }))
    );
    assert_eq!(answer(1).pointer("/error/code"), Some(&json!(-32601)));
}

#[tokio::test]
async fn a_program_that_is_not_signed_in_says_how_to_sign_in() {
    let (events, received) = conversation(&["one"], false).await;

    assert_eq!(
        events,
        [Event::Done(Err(
            "it is not signed in: run `codex login`".to_owned()
        ))]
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
    let mut events = Codec::default()
        .step("thread/tokenUsage/updated", &counted)
        .into_iter();
    assert_eq!(
        events.next(),
        Some(Event::Context(ContextSnapshot {
            used: None,
            window: Some(475_000),
        }))
    );
    assert!(matches!(events.next(), Some(Event::Usage(_))));
    // A report with no counter in it is not an inference's.
    let empty = json!({ "tokenUsage": { "last": {} } });
    assert_eq!(
        Codec::default().step("thread/tokenUsage/updated", &empty),
        []
    );
}

#[tokio::test]
async fn a_steer_goes_into_the_running_turn_by_its_id() {
    let (ours, theirs) = tokio::io::duplex(1 << 16);
    let received = Received::default();
    let scripted = tokio::spawn(server(theirs, received.clone(), true));
    let (reader, writer) = tokio::io::split(ours);
    let (events, mut reported) = mpsc::unbounded_channel();
    let mut wire = Wire::new(reader, writer, events);
    let (prompts, prompted) = mpsc::unbounded_channel();
    let _ = prompts.send(Prompt {
        parts: vec![Part::Text("wait".to_owned())],
        effort: None,
    });
    drop(prompts);
    let (steers, steered) = mpsc::unbounded_channel();
    let (taken, held) = oneshot::channel();
    let opening = Opening {
        dir: "/session".into(),
        system: String::new(),
        model: "gpt-a".to_owned(),
        resume: None,
    };
    let sent = |method: &str| {
        let received = received.lock().unwrap_or_else(PoisonError::into_inner);
        let named = |message: &&Value| message.get("method") == Some(&json!(method));
        received.iter().find(named).cloned()
    };
    // The user speaks once the turn runs.
    let steer = async {
        while sent("turn/start").is_none() {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        let parts = vec![Part::Text("and b".to_owned())];
        let _ = steers.send(Steer { parts, taken });
        drop(steers);
    };

    let stops = mpsc::unbounded_channel().1;
    let conversed = converse(&mut wire, opening, prompted, steered, stops);
    let (ended, ()) = tokio::join!(conversed, steer);
    drop(wire);
    let _ = scripted.await;

    assert_eq!(ended, Ok(()));
    assert_eq!(held.await, Ok(Ok(())));
    assert_eq!(
        sent("turn/steer").and_then(|steer| steer.get("params").cloned()),
        Some(json!({ "threadId": "t1", "expectedTurnId": "u1",
            "input": [{ "type": "text", "text": "and b" }] })),
    );
    assert_eq!(reported.try_recv(), Ok(Event::Saved("t1".to_owned())));
    assert_eq!(reported.try_recv(), Ok(Event::Done(Ok(FinishReason::Stop))));
}

#[tokio::test]
async fn a_saved_thread_is_resumed_and_a_stop_interrupts_the_turn_it_names() {
    let (ours, theirs) = tokio::io::duplex(1 << 16);
    let received = Received::default();
    let scripted = tokio::spawn(server(theirs, received.clone(), true));
    let (reader, writer) = tokio::io::split(ours);
    let (events, mut reported) = mpsc::unbounded_channel();
    let mut wire = Wire::new(reader, writer, events);
    let (prompts, prompted) = mpsc::unbounded_channel();
    for text in ["one", "wait"] {
        let _ = prompts.send(Prompt {
            parts: vec![Part::Text(text.to_owned())],
            effort: None,
        });
    }
    drop(prompts);
    let (stops, stopped) = mpsc::unbounded_channel();
    let opening = Opening {
        dir: "/session".into(),
        system: "Be brief.".to_owned(),
        model: "gpt-a".to_owned(),
        resume: Some("t9".to_owned()),
    };
    let asked = |method: &str| {
        let received = received.lock().unwrap_or_else(PoisonError::into_inner);
        let named = |message: &&Value| message.get("method") == Some(&json!(method));
        received.iter().filter(named).count()
    };
    let sent = |method: &str| {
        let received = received.lock().unwrap_or_else(PoisonError::into_inner);
        let named = |message: &&Value| message.get("method") == Some(&json!(method));
        let sent = received.iter().find(named);
        sent.and_then(|sent| sent.get("params").cloned())
    };
    // The user stops the second turn once it runs.
    let stop = async {
        while asked("turn/start") < 2 {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        // A stop for the first turn, which is over, interrupts nothing.
        let _ = stops.send(1);
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert_eq!(asked("turn/interrupt"), 0);
        let _ = stops.send(2);
        drop(stops);
    };

    let steers = mpsc::unbounded_channel().1;
    let conversed = converse(&mut wire, opening, prompted, steers, stopped);
    let (ended, ()) = tokio::join!(conversed, stop);
    drop(wire);
    let _ = scripted.await;

    assert_eq!(ended, Ok(()));
    assert_eq!(sent("thread/start"), None);
    assert_eq!(
        sent("thread/resume"),
        Some(json!({
            "model": "gpt-a", "cwd": "/session", "approvalPolicy": "never", "sandbox": "read-only",
            "baseInstructions": "Be brief.", "threadId": "t9", "excludeTurns": true,
        })),
    );
    assert_eq!(
        sent("turn/interrupt"),
        Some(json!({ "threadId": "t1", "turnId": "u1" })),
    );
    assert_eq!(asked("turn/interrupt"), 1);
    let mut events = Vec::new();
    while let Ok(event) = reported.try_recv() {
        events.push(event);
    }
    assert_eq!(events.first(), Some(&Event::Saved("t1".to_owned())));
    let ends = |event: &&Event| matches!(event, Event::Done(_) | Event::Stopped);
    let ended: Vec<&Event> = events.iter().filter(ends).collect();
    assert_eq!(
        ended,
        [&Event::Done(Ok(FinishReason::Stop)), &Event::Stopped]
    );
}

#[tokio::test]
async fn a_prompt_that_was_stopped_before_it_came_is_stopped_once_the_program_has_it() {
    let (ours, theirs) = tokio::io::duplex(1 << 16);
    let received = Received::default();
    let scripted = tokio::spawn(server(theirs, received.clone(), true));
    let (reader, writer) = tokio::io::split(ours);
    let (events, mut reported) = mpsc::unbounded_channel();
    let mut wire = Wire::new(reader, writer, events);
    let (prompts, prompted) = mpsc::unbounded_channel();
    let (stops, stopped) = mpsc::unbounded_channel();
    let opening = Opening {
        dir: "/session".into(),
        system: String::new(),
        model: "gpt-a".to_owned(),
        resume: None,
    };
    // The stop for the first prompt is seen before the prompt is.
    let _ = stops.send(1);
    let late = async {
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        let _ = prompts.send(Prompt {
            parts: vec![Part::Text("wait".to_owned())],
            effort: None,
        });
        drop(prompts);
    };

    let steers = mpsc::unbounded_channel().1;
    let conversed = converse(&mut wire, opening, prompted, steers, stopped);
    let (ended, ()) = tokio::join!(conversed, late);
    drop(wire);
    let _ = scripted.await;

    assert_eq!(ended, Ok(()));
    let asked = |method: &str| {
        let received = received.lock().unwrap_or_else(PoisonError::into_inner);
        let named = |message: &&Value| message.get("method") == Some(&json!(method));
        received.iter().filter(named).count()
    };
    // The program has the prompt, as the session's record will say.
    assert_eq!((asked("turn/start"), asked("turn/interrupt")), (1, 1));
    assert_eq!(reported.try_recv(), Ok(Event::Saved("t1".to_owned())));
    assert_eq!(reported.try_recv(), Ok(Event::Stopped));
}

#[tokio::test]
async fn a_turn_the_program_refuses_to_start_fails_alone() {
    let (events, _) = conversation(&["refuse", "fail"], true).await;
    // The thread is the same one for the second prompt.
    assert_eq!(
        events,
        [
            Event::Saved("t1".to_owned()),
            Event::Refused("busy (-32000)".to_owned()),
            Event::Done(Err("The model is not supported.".to_owned())),
        ]
    );
}

#[tokio::test]
async fn a_program_that_exits_as_a_turn_starts_fails_the_session_once() {
    let (events, _) = conversation(&["exit", "again"], true).await;
    // The caller reports the exit, with what the program last said.
    assert_eq!(
        events,
        [
            Event::Saved("t1".to_owned()),
            Event::Done(Err("the program exited".to_owned())),
        ]
    );
}
