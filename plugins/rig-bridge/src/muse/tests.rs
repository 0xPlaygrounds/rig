use rig_harness::rig_core::completion::FinishReason;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

use super::{Codec, Opening, converse, models, token_usage, uuidv7};
use crate::harness::{Controls, Event, Part, Prompt, failure};
use crate::rpc::{RpcCodec, Wire};

#[test]
fn listed_models_skip_diagnostics_and_deduplicate() {
    let listing = "\
muse: local session messaging disabled: session logging is required
muse-wonder-1.0
muse-wonder-full-1.0
muse-ember-1.0
muse-wonder-1.0

";
    assert_eq!(
        models(listing),
        vec![
            "muse-wonder-1.0".to_owned(),
            "muse-wonder-full-1.0".to_owned(),
            "muse-ember-1.0".to_owned(),
        ]
    );
}

#[test]
fn uuidv7_has_version_7_and_rfc4122_variant() {
    let id = uuidv7();
    let parsed = uuid::Uuid::parse_str(&id).ok();
    assert_eq!(parsed.map(|id| id.get_version_num()), Some(7));
    assert_eq!(parsed.map(|id| id.as_bytes()[8] & 0xc0), Some(0x80));
}

#[test]
fn token_usage_maps_prompt_and_cache_counters() {
    let params = json!({
        "promptTokens": 21626,
        "totalTokens": 21792,
        "usage": {
            "inputTokens": 262,
            "outputTokens": 166,
            "cachedTokens": 21364,
            "cacheReadTokens": 21364,
            "cacheWriteTokens": 0,
            "reasoningTokens": 40,
        }
    });
    let usage = token_usage(&params).unwrap_or_default();
    assert_eq!(usage.input_tokens, Some(21626));
    assert_eq!(usage.output_tokens, Some(166));
    assert_eq!(usage.cached_input_tokens, Some(21364));
    assert_eq!(usage.cache_creation_input_tokens, Some(0));
    assert_eq!(usage.reasoning_tokens, Some(40));
    assert_eq!(usage.total_tokens, Some(21792));
}

#[test]
fn a_delta_is_text_or_reasoning_by_the_kind_of_its_item() {
    let mut codec = Codec::default();
    let started = |id: &str, kind: &str| json!({ "item": { "itemId": id, "kind": kind } });
    let delta = |id: &str, text: &str| json!({ "itemId": id, "delta": text });
    let mut events = Vec::new();
    for (method, params) in [
        ("turn/modelAttemptStarted", json!({})),
        ("item/started", started("r", "reasoning")),
        ("item/started", started("m", "agentMessage")),
        ("item/started", started("t", "toolCall")),
        ("item/delta", delta("r", "hm")),
        ("item/delta", delta("m", "Hel")),
        (
            "item/delta",
            json!({ "itemId": "m", "delta": "lo", "field": "text" }),
        ),
        // Not the message's text, an empty piece, and items of no kind known.
        (
            "item/delta",
            json!({ "itemId": "m", "delta": "x", "field": "status" }),
        ),
        ("item/delta", delta("m", "")),
        ("item/delta", delta("t", "{")),
        ("item/delta", delta("unknown", "x")),
        ("item/completed", started("m", "agentMessage")),
        ("item/delta", delta("m", "late")),
        (
            "session/tokenUsage",
            json!({ "usage": { "outputTokens": 3 } }),
        ),
        ("session/unknown", json!({})),
    ] {
        events.extend(codec.step(method, &params));
    }

    let mut counted = rig_harness::rig_core::completion::Usage::new();
    counted.output_tokens = Some(3);
    assert_eq!(
        events,
        [
            Event::Began,
            Event::Reasoning("hm".to_owned()),
            Event::Text("Hel".to_owned()),
            Event::Text("lo".to_owned()),
            Event::Usage(counted),
        ]
    );
}

#[test]
fn a_turn_ends_as_the_program_says_and_forgets_its_items() {
    let mut codec = Codec::default();
    let mut ends = |params: Value| {
        let item = json!({ "item": { "itemId": "m", "kind": "agentMessage" } });
        let reported = [
            codec.step("item/started", &item),
            codec.step("turn/completed", &params),
            codec.step("item/delta", &json!({ "itemId": "m", "delta": "late" })),
        ];
        (
            reported.into_iter().flatten().collect::<Vec<_>>(),
            codec.ended.take(),
        )
    };
    let ended = |how: Event| (Vec::new(), Some(how));

    assert_eq!(
        ends(json!({ "terminal": "completed" })),
        ended(Event::Done(Ok(FinishReason::Stop)))
    );
    assert_eq!(
        ends(json!({ "terminal": "maxTokens" })),
        ended(Event::Done(Ok(FinishReason::Length)))
    );
    assert_eq!(
        ends(json!({ "terminal": "cancelled" })),
        ended(Event::Stopped)
    );
    assert_eq!(
        ends(json!({ "terminal": "failed", "error": { "message": "no quota" } })),
        ended(Event::Done(Err(failure("no quota"))))
    );
    assert_eq!(
        ends(json!({ "terminal": "failed", "reason": "overloaded" })),
        ended(Event::Done(Err(failure("overloaded"))))
    );
    assert_eq!(
        ends(json!({})),
        ended(Event::Done(Err(failure("the turn failed"))))
    );
}

#[test]
fn only_a_call_of_rig_s_tools_is_approved() {
    let mut codec = Codec::default();
    let asked = |tool: &str| {
        json!({ "subject": { "tool": tool }, "availableChoices": [
            { "choiceId": "no", "decision": "denied" },
            { "choiceId": "yes", "decision": "approved" },
        ] })
    };
    let mut decided =
        |method: &str, params: &Value| codec.decide(&json!(1), method, params).unwrap_or_default();

    assert_eq!(
        decided("approval/request", &asked("mcp__rig__read")),
        json!({ "result": { "choiceId": "yes" } })
    );
    assert_eq!(
        decided("approval/request", &asked("mcp__rig.read")),
        json!({ "result": { "choiceId": "yes" } })
    );
    for other in ["mcp__rigged__read", "shell"] {
        assert_eq!(
            decided("approval/request", &asked(other)),
            json!({ "result": { "choiceId": "no" } })
        );
    }
    // The tool's name may be under another key, and no choice may fit.
    let named = json!({ "subject": { "toolName": "mcp__rig__read" }, "availableChoices": [] });
    assert_eq!(
        decided("approval/request", &named).pointer("/error/message"),
        Some(&json!("approval declined"))
    );
    assert_eq!(
        decided("userInput/request", &json!({})).pointer("/error/code"),
        Some(&json!(-32601))
    );
}

#[tokio::test]
async fn a_turn_the_program_refuses_to_start_fails_alone() {
    let (ours, theirs) = tokio::io::duplex(1 << 16);
    let refusing = tokio::spawn(async move {
        let (reader, mut writer) = tokio::io::split(theirs);
        let mut lines = BufReader::new(reader).lines();
        let mut turns = 0;
        while let Ok(Some(line)) = lines.next_line().await {
            let message: Value = serde_json::from_str(&line).unwrap_or_default();
            let id = message.get("id").cloned().unwrap_or(Value::Null);
            let answer = |result: Value| json!({ "jsonrpc": "2.0", "id": id, "result": result });
            let out = match message.get("method").and_then(Value::as_str) {
                Some("initialize") => {
                    vec![answer(json!({ "grantedCapabilities": ["sessionMcp"] }))]
                }
                Some("session/start") => vec![answer(json!({ "session": { "sessionId": "s1" } }))],
                Some("turn/start") => {
                    turns += 1;
                    let refused = json!({ "code": -32000, "message": "rate limited" });
                    let done = json!({ "jsonrpc": "2.0", "method": "turn/completed",
                        "params": { "terminal": "completed" } });
                    match turns {
                        1 => vec![json!({ "jsonrpc": "2.0", "id": id, "error": refused })],
                        _ => vec![answer(json!({ "turnId": "t2" })), done],
                    }
                }
                _ => Vec::new(),
            };
            for message in out {
                let line = format!("{message}\n");
                if writer.write_all(line.as_bytes()).await.is_err() {
                    return;
                }
            }
        }
    });
    let (reader, writer) = tokio::io::split(ours);
    let (events, mut reported) = mpsc::unbounded_channel();
    let mut wire = Wire::<_, _, Codec>::new(reader, writer, events);
    let (prompts, prompted) = mpsc::unbounded_channel();
    for text in ["one", "two"] {
        let _ = prompts.send(Prompt {
            parts: vec![Part::Text(text.to_owned())],
            effort: None,
        });
    }
    drop(prompts);
    let opening = Opening {
        system: "Be brief.".to_owned(),
        model: "muse-a".to_owned(),
        resume: None,
        mcp_url: "http://127.0.0.1:1/mcp".to_owned(),
        mcp_token: "secret".to_owned(),
    };
    let (steers, stops) = (mpsc::unbounded_channel().1, mpsc::unbounded_channel().1);
    let ended = converse(&mut wire, opening, Controls::new(prompted, steers, stops)).await;
    drop(wire);
    let _ = refusing.await;

    // The session is the same one for the second prompt.
    assert_eq!(ended, Ok(()));
    let reported: Vec<Event> = std::iter::from_fn(|| reported.try_recv().ok()).collect();
    let refused = "the turn did not start: rate limited (-32000)".to_owned();
    assert_eq!(
        reported,
        [
            Event::Saved("s1".to_owned()),
            Event::Refused(failure(refused)),
            Event::Done(Ok(FinishReason::Stop)),
        ]
    );
}
