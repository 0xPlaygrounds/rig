use rig_harness::rig_core::completion::{FinishReason, Usage};
use serde_json::json;
use tokio::sync::oneshot;

use rig_harness::rig_core::error::FailureClass;

use super::{Reader, user_message};
use crate::harness::{Event, Part, failure, refusal};

fn read(reader: &mut Reader, line: serde_json::Value) -> Vec<Event> {
    reader.read(&line.to_string())
}

fn stream(event: serde_json::Value) -> serde_json::Value {
    json!({ "type": "stream_event", "event": event, "session_id": "s" })
}

fn usage(input: u64, output: u64, read: u64, written: u64, reasoning: u64) -> Usage {
    let mut usage = Usage::new();
    usage.input_tokens = Some(input);
    usage.output_tokens = Some(output);
    usage.total_tokens = Some(input + output);
    usage.cached_input_tokens = Some(read);
    usage.cache_creation_input_tokens = Some(written);
    usage.reasoning_tokens = Some(reasoning);
    usage
}

#[test]
fn a_streamed_message_is_its_deltas_then_one_usage() {
    let mut reader = Reader::default();
    let lines = [
        json!({ "type": "system", "subtype": "init", "tools": ["mcp__rig__read"] }),
        stream(
            json!({ "type": "message_start", "message": { "id": "msg_1", "usage": {
            "input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000,
        } } }),
        ),
        stream(
            json!({ "type": "content_block_delta", "delta": { "type": "thinking_delta", "thinking": "hm" } }),
        ),
        stream(
            json!({ "type": "content_block_delta", "delta": { "type": "signature_delta", "signature": "x" } }),
        ),
        stream(
            json!({ "type": "content_block_delta", "delta": { "type": "text_delta", "text": "Hel" } }),
        ),
        stream(
            json!({ "type": "content_block_delta", "delta": { "type": "text_delta", "text": "lo" } }),
        ),
        stream(
            json!({ "type": "content_block_delta", "delta": { "type": "input_json_delta", "partial_json": "{" } }),
        ),
        // The repeat of a streamed message adds nothing.
        json!({ "type": "assistant", "message": { "id": "msg_1", "model": "claude", "content": [
            { "type": "text", "text": "Hello" },
        ] } }),
        stream(
            json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" }, "usage": {
            "output_tokens": 40, "output_tokens_details": { "thinking_tokens": 7 },
        } }),
        ),
        json!({ "type": "rate_limit_event", "rate_limit_info": { "status": "allowed" } }),
    ];

    let events: Vec<Event> = lines
        .into_iter()
        .flat_map(|line| read(&mut reader, line))
        .collect();

    assert_eq!(
        events,
        vec![
            Event::Began,
            Event::Reasoning("hm".to_owned()),
            Event::Text("Hel".to_owned()),
            Event::Text("lo".to_owned()),
            Event::Usage(usage(1102, 40, 1000, 100, 7)),
        ],
    );
}

#[test]
fn a_message_that_was_not_streamed_is_read_whole() {
    let mut reader = Reader::default();
    let whole = json!({ "type": "assistant", "message": { "id": "msg_2", "model": "claude",
        "content": [
            { "type": "thinking", "thinking": "plan" },
            { "type": "text", "text": "Done." },
            { "type": "tool_use", "id": "toolu_1", "name": "mcp__rig__read", "input": {} },
        ],
        "usage": { "input_tokens": 5, "output_tokens": 9 },
    } });

    let first = read(&mut reader, whole.clone());
    let again = read(&mut reader, whole);

    let mut counted = Usage::new();
    counted.input_tokens = Some(5);
    counted.output_tokens = Some(9);
    counted.total_tokens = Some(14);
    assert_eq!(
        first,
        vec![
            Event::Reasoning("plan".to_owned()),
            Event::Text("Done.".to_owned()),
            Event::Usage(counted),
        ],
    );
    assert_eq!(again, Vec::new());
}

#[test]
fn a_result_ends_the_prompt_and_an_error_result_says_why() {
    let mut reader = Reader::default();

    let answered = read(
        &mut reader,
        json!({ "type": "result", "subtype": "success", "is_error": false, "result": "ok" }),
    );
    // Claude Code's own notice is not the model's text: the result carries it.
    let notice = read(&mut reader, synthetic_msg("You've hit your weekly limit."));
    let limited = read(&mut reader, error_result("You've hit your weekly limit."));
    let failed = read(
        &mut reader,
        json!({ "type": "result", "subtype": "error_during_execution", "is_error": true, "errors": ["a", "b"] }),
    );

    assert_eq!(answered, vec![Event::Done(Ok(FinishReason::Stop))]);
    assert_eq!(notice, Vec::new());
    let quota = failure("You've hit your weekly limit.").with_code("quota_exceeded");
    assert_eq!(limited, vec![Event::Done(Err(quota.clone()))]);
    assert_eq!(quota.failure_class(), FailureClass::Final);
    assert!(!quota.is_retryable());
    // The notice marks only the result that follows it.
    assert_eq!(failed, vec![Event::Done(Err(failure("a; b")))]);

    let truncated = read(
        &mut reader,
        json!({ "type": "result", "subtype": "success", "is_error": false, "stop_reason": "max_tokens" }),
    );
    let refused = read(
        &mut reader,
        json!({ "type": "result", "subtype": "success", "is_error": false, "stop_reason": "refusal" }),
    );
    assert_eq!(truncated, vec![Event::Done(Ok(FinishReason::Length))]);
    assert_eq!(refused, vec![Event::Done(Err(refusal()))]);
}

/// A provider's error reply Claude Code reports as `API Error: <status>
/// <body>` is classified as that reply: an overload is retried, rejected
/// credentials are not, and text that only looks like one stays words.
#[test]
fn an_api_error_result_is_classified_by_its_status_and_body() {
    let overloaded = r#"API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;
    let cases = [
        (overloaded, FailureClass::Overloaded, Some(529)),
        (
            "API Error: 529 Overloaded",
            FailureClass::Overloaded,
            Some(529),
        ),
        (
            "API Error: 429 Too many requests",
            FailureClass::RateLimited,
            Some(429),
        ),
        (
            "API Error: 401 Invalid bearer token",
            FailureClass::Auth,
            Some(401),
        ),
        ("API Error: Connection error.", FailureClass::Final, None),
        ("API Error: 5290 nonsense", FailureClass::Final, None),
    ];
    for (why, class, status) in cases {
        let mut reader = Reader::default();
        let Some(report) = read_error(&mut reader, why) else {
            continue;
        };
        assert_eq!(report.failure_class(), class, "{why}");
        assert_eq!(report.is_retryable(), class.is_transient(), "{why}");
        assert_eq!(report.http_status, status, "{why}");
        assert_eq!(report.message, why);
    }
}

#[test]
fn a_line_that_is_not_a_known_message_says_nothing() {
    let mut reader = Reader::default();

    assert_eq!(reader.read("not json"), Vec::new());
    assert_eq!(
        read(&mut reader, json!({ "type": "something_new", "x": 1 })),
        Vec::new()
    );
    assert_eq!(
        read(
            &mut reader,
            stream(json!({ "type": "content_block_stop", "index": 0 }))
        ),
        Vec::new()
    );
}

#[test]
fn a_prompt_is_one_user_message_of_text_and_images() {
    let prompt = [
        Part::text("look"),
        Part::Image {
            media_type: "image/png".to_owned(),
            data: "AAAA".to_owned(),
        },
    ];

    let content = json!([
        { "type": "text", "text": "look" },
        { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AAAA" } },
    ]);
    assert_eq!(
        user_message(&prompt, "id-1", false),
        json!({ "type": "user", "message": { "role": "user", "content": content }, "uuid": "id-1" }),
    );
    // One for the running turn waits for the tool calls in flight.
    assert_eq!(
        user_message(&prompt, "id-2", true),
        json!({ "type": "user", "message": { "role": "user", "content": content },
        "uuid": "id-2", "priority": "next" }),
    );
}

fn lifecycle(id: &str, state: &str) -> serde_json::Value {
    json!({ "type": "command_lifecycle", "command_uuid": id, "state": state })
}

fn result() -> serde_json::Value {
    json!({ "type": "result", "subtype": "success", "is_error": false, "result": "ok" })
}

fn error_result(why: &str) -> serde_json::Value {
    json!({ "type": "result", "subtype": "success", "is_error": true, "result": why })
}

fn synthetic_msg(text: &str) -> serde_json::Value {
    json!({ "type": "assistant", "message": { "id": "n", "model": "<synthetic>", "content": [{ "type": "text", "text": text }] } })
}

fn read_error(reader: &mut Reader, why: &str) -> Option<rig_harness::rig_core::error::ErrorReport> {
    let ended = read(reader, error_result(why));
    let report = match ended.as_slice() {
        [Event::Done(Err(report))] => Some(report.clone()),
        _ => None,
    };
    assert!(report.is_some(), "{why}: {ended:?}");
    report
}

#[test]
fn a_line_for_the_running_turn_is_taken_once_the_program_holds_it() {
    let mut reader = Reader::default();
    let (taken, mut held) = oneshot::channel();
    let (dropped, mut unread) = oneshot::channel();
    reader.offered.insert("steer".to_owned(), taken);
    reader.offered.insert("late".to_owned(), dropped);

    assert!(!reader.reports);
    read(&mut reader, lifecycle("prompt", "queued"));
    assert!(reader.reports);
    assert!(held.try_recv().is_err());
    read(&mut reader, lifecycle("steer", "queued"));
    read(&mut reader, lifecycle("late", "discarded"));

    assert_eq!(held.try_recv(), Ok(Ok(())));
    assert_eq!(
        unread.try_recv(),
        Ok(Err("Claude Code discarded the message unread".to_owned()))
    );
}

#[test]
fn a_result_with_a_line_still_held_ends_the_reply_only_if_the_line_is_dropped() {
    // The turn ended before the model read the line: the program answers
    // it as a turn of its own, and that turn's result ends the reply.
    let mut reader = Reader::default();
    read(&mut reader, lifecycle("prompt", "queued"));
    read(&mut reader, lifecycle("prompt", "started"));
    read(&mut reader, lifecycle("steer", "queued"));
    assert_eq!(read(&mut reader, result()), Vec::new());
    assert_eq!(
        read(&mut reader, lifecycle("prompt", "completed")),
        Vec::new()
    );
    assert_eq!(read(&mut reader, lifecycle("steer", "started")), Vec::new());
    assert_eq!(
        read(&mut reader, result()),
        vec![Event::Done(Ok(FinishReason::Stop))]
    );

    // The program dropped the line instead: the first result stands.
    let mut reader = Reader::default();
    read(&mut reader, lifecycle("steer", "queued"));
    assert_eq!(read(&mut reader, result()), Vec::new());
    assert_eq!(
        read(&mut reader, lifecycle("steer", "cancelled")),
        vec![Event::Done(Ok(FinishReason::Stop))]
    );

    // A line the model read in the turn leaves the result as it was.
    let mut reader = Reader::default();
    read(&mut reader, lifecycle("steer", "queued"));
    read(&mut reader, lifecycle("steer", "started"));
    assert_eq!(
        read(&mut reader, result()),
        vec![Event::Done(Ok(FinishReason::Stop))]
    );
}

#[test]
fn the_id_the_program_saves_the_session_under_is_reported_once() {
    let mut reader = Reader::default();
    let init = json!({ "type": "system", "subtype": "init", "session_id": "s1" });

    assert_eq!(
        read(&mut reader, init.clone()),
        vec![Event::Saved("s1".to_owned())]
    );
    // Each turn says it again.
    assert_eq!(read(&mut reader, init), Vec::new());
}

#[test]
fn a_program_that_leaves_fast_mode_off_says_why_once() {
    let fast = || Reader {
        fast: true,
        ..Reader::default()
    };
    let result = |state: &str| {
        json!({ "type": "result", "subtype": "success", "is_error": false, "result": "ok",
            "fast_mode_state": state, "fast_mode_disabled_reason": "extra_usage_disabled" })
    };
    let done = || Event::Done(Ok(FinishReason::Stop));
    let mut reader = fast();
    // It says this of every turn that asks for it.
    let init = json!({ "type": "system", "subtype": "init", "fast_mode_state": "on" });
    assert_eq!(read(&mut reader, init), Vec::new());
    let first = read(&mut reader, result("off"));
    assert!(
        matches!(first.as_slice(), [Event::Slow(why), last]
            if why.contains("extra_usage_disabled") && *last == done()),
        "{first:?}"
    );
    assert_eq!(read(&mut reader, result("off")), vec![done()]);
    // It is on, or nobody asked for it.
    assert_eq!(read(&mut fast(), result("on")), vec![done()]);
    assert_eq!(read(&mut Reader::default(), result("off")), vec![done()]);
}

#[test]
fn a_result_after_a_stop_says_the_turn_was_stopped_and_no_line_stays_held() {
    let mut reader = Reader::default();
    let failed = json!({ "type": "result", "subtype": "error_during_execution", "is_error": true });
    let stopping = json!({ "type": "control_response",
        "response": { "subtype": "success", "request_id": "i1" } });
    let (taken, mut offered) = oneshot::channel();
    reader.offered.insert("late".to_owned(), taken);
    read(&mut reader, lifecycle("steer", "queued"));
    reader.stop = super::StopState::Requested("i1".to_owned());

    // Once the program says it is stopping, the turn's end is the stop's.
    assert_eq!(read(&mut reader, stopping), Vec::new());
    assert_eq!(read(&mut reader, failed.clone()), vec![Event::Stopped]);
    // A message the program had not said it holds is not waited on.
    assert!(matches!(offered.try_recv(), Ok(Err(_))));
    // The next turn's end is not held back for the line the stop left.
    assert_eq!(
        read(&mut reader, result()),
        vec![Event::Done(Ok(FinishReason::Stop))]
    );
    // A turn whose failure was on its way before the program said so failed.
    reader.stop = super::StopState::Requested("i2".to_owned());
    assert!(matches!(
        read(&mut reader, failed).as_slice(),
        [Event::Done(Err(_))]
    ));
}

#[test]
fn a_turn_s_input_is_not_the_next_turn_s_and_a_huge_counter_saturates() {
    let mut reader = Reader::default();
    let start = stream(
        json!({ "type": "message_start", "message": { "id": "msg_1", "usage": {
        "input_tokens": u64::MAX, "cache_read_input_tokens": 1,
    } } }),
    );
    let delta = || {
        stream(json!({ "type": "message_delta", "delta": {}, "usage": { "output_tokens": 10 } }))
    };
    let counted = |events: Vec<Event>| match events.as_slice() {
        [Event::Usage(usage)] => Some((usage.input_tokens, usage.output_tokens)),
        _ => None,
    };

    read(&mut reader, start);
    assert_eq!(
        counted(read(&mut reader, delta())),
        Some((Some(u64::MAX), Some(10)))
    );
    read(&mut reader, result());
    // A message whose start was not seen has no input counter.
    assert_eq!(counted(read(&mut reader, delta())), Some((None, Some(10))));
}

/// An error result Claude Code words itself is classified by what it says,
/// whether or not a message of its own came first: an overflow is no
/// spent quota, a sign-in notice is rejected credentials, a usage limit is
/// a spent quota, and anything else names nothing.
#[test]
fn an_error_result_in_claude_codes_words_is_classified_by_what_it_says() {
    let cases = [
        ("Prompt is too long", FailureClass::ContextOverflow, None),
        (
            "Invalid API key · Please run /login",
            FailureClass::Auth,
            Some("authentication_error"),
        ),
        (
            "You've hit your weekly limit · resets Mon",
            FailureClass::Final,
            Some("quota_exceeded"),
        ),
        (
            "You've hit your limit of 60 requests per minute",
            FailureClass::Final,
            None,
        ),
        (
            "Quota exceeded for requests per minute",
            FailureClass::Final,
            None,
        ),
        ("Unable to check quota", FailureClass::Final, None),
        ("Could not read credit balance", FailureClass::Final, None),
        ("Usage limit service unavailable", FailureClass::Final, None),
        ("You've hit your rate limit", FailureClass::Final, None),
        ("Something else went wrong", FailureClass::Final, None),
    ];
    for (why, class, code) in cases {
        for synthetic in [false, true] {
            let mut reader = Reader::default();
            if synthetic {
                read(&mut reader, synthetic_msg(why));
            }
            let Some(report) = read_error(&mut reader, why) else {
                continue;
            };
            assert_eq!(report.failure_class(), class, "{why} {synthetic}");
            assert_eq!(report.code.as_deref(), code, "{why} {synthetic}");
            assert_eq!(report.message, why);
        }
    }
}

#[test]
fn initialization_uses_distinct_resolved_ids_not_picker_aliases() {
    use rig_harness::rig_core::completion::Effort;
    let response = json!({"subtype":"success", "response":{"models":[
        {"value":"default", "resolvedModel":"claude-opus-99-1"},
        {"value":"opus", "resolvedModel":"claude-opus-99-1", "supportsFastMode":true, "supportedEffortLevels":["high", "high", "future", "max"]},
        {"value":"sonnet"},
        {"value":"claude-test", "resolvedModel":null, "supportsEffort":false, "supportedEffortLevels":["high"]},
        {"resolvedModel":"claude-bad/id"}, {"resolvedModel":"--help"}, {}, null
    ]}});
    let models = super::models_from_init(&response);
    assert_eq!(models.len(), 2);
    let opus = crate::test_support::need!(models.iter().find(|m| m.id == "claude-opus-99-1"));
    let other = crate::test_support::need!(models.iter().find(|m| m.id == "claude-test"));
    assert_eq!(
        opus.reasoning.levels(),
        Some(&[Effort::High, Effort::Max][..])
    );
    assert_eq!(other.reasoning.levels(), Some(&[][..]));
    assert_eq!((opus.fast, other.fast), (true, false));
    assert!(
        super::models_from_init(&json!({"subtype":"error", "response":response.get("response")}))
            .is_empty()
    );
    assert!(super::models_from_init(&json!({"subtype":"success"})).is_empty());
}
