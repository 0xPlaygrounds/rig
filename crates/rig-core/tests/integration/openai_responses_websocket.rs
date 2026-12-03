//! The OpenAI Responses websocket session, driven over a scripted in-memory
//! connection.
//!
//! These are protocol tests: turn lifecycle, `previous_response_id` chaining,
//! the late `response.done` filter, accumulator replay, and what a session does
//! after a fatal event. None of that involves a socket, so none of it is tested
//! through one — the session takes a
//! [`WebSocketConnection`](rig_core::ws_client::WebSocketConnection) and the
//! script supplies the frames. The real backend is exercised end-to-end in
//! `rig-tungstenite`'s own suite.

#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

#[path = "../common/websocket_script.rs"]
mod websocket_script;

use rig_core::completion::CompletionRequest;
use rig_core::completion::{AssistantContent, FinishReason};
use serde_json::json;
use std::time::Duration;
use websocket_script::{Script, TestSession, session, session_with_timeout, test_client};

/// The terminal body every turn ends on unless a test needs another shape.
/// The provider's own terminal response object, read back off `raw`: the
/// session's `completion` folds it, and the document survives verbatim.
fn raw_response(response: rig_core::completion::CompletionResponse) -> serde_json::Value {
    response.raw
}

fn sample_response(status: &str) -> serde_json::Value {
    json!({
        "id": "resp_123",
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": "gpt-5.4",
        "usage": {
            "input_tokens": 1,
            "output_tokens": 2,
            "output_tokens_details": { "reasoning_tokens": 0 },
            "total_tokens": 3
        },
        "output": [],
        "tools": []
    })
}

/// [`sample_response`] under `id`.
fn response_with(id: &str, status: &str) -> serde_json::Value {
    let mut response = sample_response(status);
    response["id"] = json!(id);
    response
}

fn response_event(kind: &str, response: serde_json::Value, sequence: u64) -> String {
    json!({
        "type": kind,
        "sequence_number": sequence,
        "response": response,
    })
    .to_string()
}

/// Every session entry point writes a `response.create`; assert the script saw
/// one rather than trusting the turn advanced by accident.
fn assert_response_create(payload: &str) {
    assert!(
        payload.contains("\"type\":\"response.create\""),
        "expected response.create payload, got {payload}"
    );
}

#[tokio::test]
async fn websocket_serializes_input_and_output_cap_last() -> anyhow::Result<()> {
    use anyhow::Context;
    use rig_core::completion::{GenerationOptions, OnUnsupported};
    use rig_core::providers::openai::responses_api::websocket::ResponsesWebSocketCreateOptions;

    for generate in [None, Some(false)] {
        for cap in [None, Some(73)] {
            let script = Script::turn([]);
            let client = test_client();
            let mut session = session(&client, &script);
            let mut request = CompletionRequest::new("turn")
                .options(GenerationOptions::default().on_unsupported(OnUnsupported::Ignore));
            let mut raw = serde_json::Map::from_iter([
                ("zzz_order_sentinel".to_owned(), json!("stable")),
                ("stream".to_owned(), json!(true)),
                ("background".to_owned(), json!(true)),
                ("generate".to_owned(), json!(true)),
            ]);
            if let Some(cap) = cap {
                request.max_tokens = Some(50);
                raw.insert("max_output_tokens".to_owned(), json!(cap));
            }
            request.additional_params = Some(serde_json::Value::Object(raw));
            session
                .send_with_options(request, ResponsesWebSocketCreateOptions { generate })
                .await?;
            let sent = script.sent();
            let text = sent.first().context("response.create frame")?;
            let (stable, tail) = text.split_once("\"input\":").context("input field")?;
            anyhow::ensure!(stable.contains("\"type\":\"response.create\""), "{text}");
            anyhow::ensure!(
                stable.contains("\"zzz_order_sentinel\":\"stable\""),
                "{text}"
            );
            anyhow::ensure!(
                stable.contains("\"generate\":false") == generate.is_some(),
                "unexpected generate option: {text}"
            );
            anyhow::ensure!(!text.contains("\"stream\":"), "{text}");
            anyhow::ensure!(!text.contains("\"background\":"), "{text}");
            let parsed: serde_json::Value = serde_json::from_str(text)?;
            anyhow::ensure!(
                parsed.get("generate") == Some(&json!(generate.unwrap_or(true))),
                "unexpected generate precedence: {text}"
            );
            anyhow::ensure!(text.matches("\"generate\":").count() == 1, "{text}");
            let input = serde_json::to_string(parsed.get("input").context("input value")?)?;
            let expected = match cap {
                Some(cap) => format!("{input},\"max_output_tokens\":{cap}}}"),
                None => format!("{input}}}"),
            };
            anyhow::ensure!(tail == expected, "unexpected tail: {text}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn explicit_warmup_handles_empty_and_conflicting_raw_parameters() -> anyhow::Result<()> {
    use anyhow::Context;
    use rig_core::providers::openai::responses_api::websocket::ResponsesWebSocketCreateOptions;

    for raw in [None, Some(json!(null)), Some(json!({"generate": true}))] {
        let script = Script::turn([]);
        let client = test_client();
        let mut session = session(&client, &script);
        let mut request = CompletionRequest::new("warmup");
        request.additional_params = raw;
        session
            .send_with_options(request, ResponsesWebSocketCreateOptions::warmup())
            .await?;
        let sent = script.sent();
        let text = sent.first().context("warmup frame")?;
        let parsed: serde_json::Value = serde_json::from_str(text)?;
        anyhow::ensure!(parsed.get("generate") == Some(&json!(false)), "{text}");
        anyhow::ensure!(text.matches("\"generate\":").count() == 1, "{text}");
    }
    Ok(())
}

#[tokio::test]
async fn event_timeout_rejects_reuse_and_allows_close() {
    // A turn that is accepted and then goes quiet: only the event timeout ends
    // the wait.
    let script = Script::turn([]).stalling();

    let client = test_client();
    let mut session = session_with_timeout(&client, &script, Some(Duration::from_millis(20)));

    session
        .send(CompletionRequest::new("hello"))
        .await
        .expect("request should send");

    let error = session
        .next_event()
        .await
        .expect_err("next_event should time out");
    assert!(
        matches!(error, rig_core::error::ProviderError::Stalled(_)) && error.is_retryable(),
        "expected a retryable stall, got {error}"
    );

    let closed = session
        .send(CompletionRequest::new("retry"))
        .await
        .expect_err("timed-out session should close");
    assert!(
        closed.to_string().contains("session is closed"),
        "expected closed-session error, got {closed}"
    );

    session
        .close()
        .await
        .expect("explicit close after timeout should succeed");
    assert!(script.closed(), "the close handshake should reach the peer");
}

#[tokio::test]
async fn pings_do_not_hold_off_the_event_timeout() {
    // A turn that is accepted and then only pinged: the event timeout still
    // ends the wait, counted from when the turn was sent, not the last ping.
    let timeout = Duration::from_millis(100);
    let script = Script::turn([]).pinging(timeout / 5);

    let client = test_client();
    let mut session = session_with_timeout(&client, &script, Some(timeout));
    session
        .send(CompletionRequest::new("hello"))
        .await
        .expect("request should send");

    let error = tokio::time::timeout(timeout * 10, session.next_event())
        .await
        .expect("pings must not hold the wait open")
        .expect_err("next_event should time out");
    assert!(
        matches!(error, rig_core::error::ProviderError::Stalled(after) if after == timeout),
        "expected a stall, got {error}"
    );
}

#[tokio::test]
async fn events_within_the_event_timeout_never_stall_a_turn() {
    // Each event comes half the timeout after the last, the whole turn over
    // twice the timeout: every event restarts the wait, so the turn ends.
    let timeout = Duration::from_millis(200);
    let mut turn = vec![response_event(
        "response.created",
        response_with("resp_1", "in_progress"),
        1,
    )];
    for sequence in 2..5 {
        turn.push(response_event(
            "response.in_progress",
            response_with("resp_1", "in_progress"),
            sequence,
        ));
    }
    turn.push(response_event(
        "response.completed",
        response_with("resp_1", "completed"),
        5,
    ));
    let script = Script::turn(turn).paced(timeout / 2);

    let client = test_client();
    let mut session = session_with_timeout(&client, &script, Some(timeout));
    let response = session
        .completion(CompletionRequest::new("hello"))
        .await
        .expect("a turn whose events keep coming completes");
    assert_eq!(raw_response(response)["id"], "resp_1");
}

/// One completed turn: the terminal `response.completed`, then the trailing
/// `response.done` OpenAI may emit after it.
fn completed_turn_with_late_done(response_id: &str, sequence: u64) -> Vec<String> {
    let response = response_with(response_id, "completed");
    vec![
        response_event("response.completed", response, sequence),
        json!({
            "type": "response.done",
            "response": { "id": response_id, "status": "completed" },
        })
        .to_string(),
    ]
}

#[tokio::test]
async fn late_response_done_is_ignored_on_next_turn() {
    let script = Script::turns([
        completed_turn_with_late_done("resp_1", 1),
        completed_turn_with_late_done("resp_2", 3),
    ]);

    let client = test_client();
    let mut session = session(&client, &script);

    let first = raw_response(
        session
            .completion(CompletionRequest::new("first"))
            .await
            .expect("first response should complete"),
    );
    assert_eq!(first["id"], "resp_1");
    assert_eq!(session.previous_response_id(), Some("resp_1"));

    let second = raw_response(
        session
            .completion(CompletionRequest::new("second"))
            .await
            .expect("second response should complete"),
    );
    assert_eq!(second["id"], "resp_2");
    assert_eq!(session.previous_response_id(), Some("resp_2"));
}

#[tokio::test]
async fn clearing_previous_response_id_does_not_disable_late_done_filter() {
    let script = Script::turns([
        completed_turn_with_late_done("resp_1", 1),
        completed_turn_with_late_done("resp_2", 1),
    ]);

    let client = test_client();
    let mut session = session(&client, &script);

    let first = raw_response(
        session
            .completion(CompletionRequest::new("first"))
            .await
            .expect("first response should complete"),
    );
    assert_eq!(first["id"], "resp_1");

    session.clear_previous_response_id();
    assert_eq!(session.previous_response_id(), None);

    let second = raw_response(
        session
            .completion(CompletionRequest::new("second"))
            .await
            .expect("second response should complete"),
    );
    assert_eq!(second["id"], "resp_2");
}

#[tokio::test]
async fn failed_turn_keeps_late_done_out_of_next_request() {
    let failed = response_with("resp_failed", "failed");
    let script = Script::turns([
        vec![
            response_event("response.failed", failed, 1),
            json!({
                "type": "response.done",
                "response": { "id": "resp_failed", "status": "failed" },
            })
            .to_string(),
        ],
        completed_turn_with_late_done("resp_2", 2),
    ]);

    let client = test_client();
    let mut session = session(&client, &script);

    let error = session
        .completion(CompletionRequest::new("first"))
        .await
        .expect_err("failed response should error");
    assert!(error.to_string().contains("failed response"));
    assert_eq!(session.previous_response_id(), None);

    let second = raw_response(
        session
            .completion(CompletionRequest::new("second"))
            .await
            .expect("second response should complete"),
    );
    assert_eq!(second["id"], "resp_2");
}

#[tokio::test]
async fn done_first_failed_turn_does_not_chain_next_request() {
    let failed = response_with("resp_failed", "failed");
    let script = Script::turns([
        vec![
            json!({
                "type": "response.done",
                "response": failed,
            })
            .to_string(),
        ],
        vec![
            json!({
                "type": "response.done",
                "response": response_with("resp_2", "completed"),
            })
            .to_string(),
        ],
    ]);

    let client = test_client();
    let mut session = session(&client, &script);

    let error = session
        .completion(CompletionRequest::new("first"))
        .await
        .expect_err("failed response should error");
    assert!(error.to_string().contains("failed response"));
    assert_eq!(session.previous_response_id(), None);

    let second = raw_response(
        session
            .completion(CompletionRequest::new("second"))
            .await
            .expect("second response should complete"),
    );
    assert_eq!(second["id"], "resp_2");
    assert_eq!(session.previous_response_id(), Some("resp_2"));

    // A failed turn must not chain: the retry starts a fresh conversation.
    let sent = script.sent();
    assert!(
        !sent[1].contains("previous_response_id"),
        "a failed turn must not chain, got {}",
        sent[1]
    );
}

/// A `response.done` without a response id ends the turn when no earlier
/// turn left a trailing done pending, rather than being skipped as one.
#[tokio::test]
async fn an_id_less_done_ends_the_turn() {
    let mut response = sample_response("completed");
    if let Some(id) = response.get_mut("id") {
        *id = serde_json::Value::Null;
    }
    let script = Script::turn([json!({
        "type": "response.done",
        "response": response,
    })
    .to_string()])
    .stalling();

    let client = test_client();
    let mut session = session_with_timeout(&client, &script, Some(Duration::from_millis(200)));

    let completed = session
        .completion(CompletionRequest::new("hello"))
        .await
        .expect("the id-less done should end the turn");
    assert_eq!(raw_response(completed)["status"], "completed");
}

/// A trailing id-less `response.done` after an id-less `response.completed`
/// is still the previous turn's: the next turn skips it and ends on its own
/// events.
#[tokio::test]
async fn an_id_less_late_done_is_ignored_on_next_turn() {
    let mut first = sample_response("completed");
    if let Some(id) = first.get_mut("id") {
        *id = serde_json::Value::Null;
    }
    let script = Script::turns([
        vec![
            response_event("response.completed", first, 1),
            json!({
                "type": "response.done",
                "response": { "status": "completed" },
            })
            .to_string(),
        ],
        vec![response_event(
            "response.completed",
            response_with("resp_2", "completed"),
            3,
        )],
    ]);

    let client = test_client();
    let mut session = session(&client, &script);

    session
        .completion(CompletionRequest::new("first"))
        .await
        .expect("first response should complete");
    let second = raw_response(
        session
            .completion(CompletionRequest::new("second"))
            .await
            .expect("second response should complete"),
    );
    assert_eq!(second["id"], "resp_2");
}

#[tokio::test]
async fn close_is_idempotent() {
    let script = Script::turn([]);
    let client = test_client();
    let mut session = session(&client, &script);

    session.close().await.expect("first close should succeed");
    session.close().await.expect("second close should succeed");
    assert!(script.closed());
}

#[tokio::test]
async fn send_while_in_flight_returns_error() {
    // The turn is accepted and stays open: the session must refuse a second
    // `response.create` rather than interleaving turns.
    let script = Script::turn([]).stalling();
    let client = test_client();
    let mut session = session(&client, &script);

    session
        .send(CompletionRequest::new("first"))
        .await
        .expect("first request should send");

    let error = session
        .send(CompletionRequest::new("second"))
        .await
        .expect_err("second send while in-flight should error");
    assert!(
        error.to_string().contains("already in flight"),
        "expected in-flight error, got {error}"
    );
}

#[tokio::test]
async fn send_after_close_returns_error() {
    let script = Script::turn([]);
    let client = test_client();
    let mut session = session(&client, &script);

    session.close().await.expect("close should succeed");

    let error = session
        .send(CompletionRequest::new("after close"))
        .await
        .expect_err("send after close should error");
    assert!(
        error.to_string().contains("session is closed"),
        "expected closed-session error, got {error}"
    );
}

#[tokio::test]
async fn next_event_without_send_returns_error() {
    let script = Script::turn([]);
    let client = test_client();
    let mut session = session(&client, &script);

    let error = session
        .next_event()
        .await
        .expect_err("next_event without send should error");
    assert!(
        error
            .to_string()
            .contains("No OpenAI websocket response is currently in flight"),
        "expected not-in-flight error, got {error}"
    );
}

/// Re-wraps SSE conformance fixture frames as websocket text payloads: the wire
/// events are identical across the two transports, only the framing (`data:`
/// lines vs. one JSON message per ws frame) differs.
fn ws_messages_from_sse_frames<'a>(
    frames: impl IntoIterator<Item = &'a bytes::Bytes>,
) -> Vec<String> {
    frames
        .into_iter()
        .flat_map(|frame| {
            std::str::from_utf8(frame)
                .expect("SSE fixture frames should be UTF-8")
                .lines()
                .filter_map(|line| line.strip_prefix("data:").map(str::trim))
                .filter(|data| !data.is_empty() && *data != "[DONE]")
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Websocket conformance over the shared Responses fixture: the SAME frames the
/// SSE conformance suite streams, re-wrapped as ws messages, must yield the same
/// content through the shared `classify_responses_frame` + accumulator
/// interpretation — text and tool-call deltas delivered, the unknown event
/// skipped, usage and finish reason taken from the terminal.
#[tokio::test]
async fn websocket_conformance_replays_sse_fixture_frames() {
    let fixture =
        rig_core::test_utils::streaming_conformance::fixtures::openai_responses::fixture();
    // The shared fixture scripts byte frames; re-wrap them as ws messages.
    let byte_frame = |frame: &rig_core::test_utils::streaming_conformance::WireInput| {
        frame
            .as_bytes()
            .cloned()
            .expect("the Responses fixture scripts byte frames")
    };
    let mut frames: Vec<bytes::Bytes> = Vec::new();
    frames.extend(fixture.text_frames.iter().map(byte_frame));
    frames.extend(fixture.tool_call_frames.iter().map(byte_frame));
    frames.extend(fixture.unknown_event_frame.iter().map(byte_frame));
    frames.extend(fixture.terminal_frames.iter().map(byte_frame));

    let script = Script::turn(ws_messages_from_sse_frames(frames.iter()));
    let client = test_client();
    let mut session = session(&client, &script);

    let normalized = session
        .completion(CompletionRequest::new("hello"))
        .await
        .expect("fixture turn should normalize");

    assert_response_create(&script.sent()[0]);
    let texts: Vec<&str> = normalized
        .choice
        .iter()
        .filter_map(|content| match content {
            AssistantContent::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(texts, fixture.expected_texts);
    let tool_names: Vec<&str> = normalized
        .choice
        .iter()
        .filter_map(|content| match content {
            AssistantContent::ToolCall(call) => Some(call.function.name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(tool_names, vec![fixture.expected_tool_name]);
    assert_eq!(
        normalized.usage.total_tokens,
        Some(fixture.expected_usage_total)
    );
    // The fixture's expected finish reason applies to its text-only sequences;
    // this combined replay carries a tool call, which the shared normalization
    // maps to `ToolCalls` on every transport.
    assert_eq!(normalized.finish_reason(), Some(FinishReason::ToolCalls));
}

#[tokio::test]
async fn null_additional_params_still_chain_the_session() {
    for raw in [None, Some(json!({})), Some(json!(null))] {
        let script = Script::turns([
            completed_turn_with_late_done("resp_1", 1),
            completed_turn_with_late_done("resp_2", 3),
        ]);
        let client = test_client();
        let mut session = session(&client, &script);
        session
            .completion(CompletionRequest::new("first"))
            .await
            .expect("first response should complete");
        assert_eq!(session.previous_response_id(), Some("resp_1"));
        let mut second = CompletionRequest::new("second");
        second.additional_params = raw.clone();
        session
            .completion(second)
            .await
            .expect("second response should complete");
        let sent = script.sent();
        let frame: serde_json::Value =
            serde_json::from_str(sent.get(1).expect("second frame")).expect("json");
        assert_eq!(
            frame.get("previous_response_id"),
            Some(&json!("resp_1")),
            "additional_params = {raw:?}; frame = {frame}"
        );
    }
}

/// The `n`th frame the session sent, which must be a `response.create`.
fn create(script: &Script, n: usize) -> serde_json::Value {
    let sent = script.sent();
    let frame: serde_json::Value =
        serde_json::from_str(sent.get(n).expect("the create was sent")).expect("json");
    assert_eq!(
        frame.get("type"),
        Some(&json!("response.create")),
        "{frame}"
    );
    frame
}

/// A warmup sends `generate: false`, reads its turn to the terminal
/// response and returns that response's id, which the next turn continues.
#[tokio::test]
async fn warmup_returns_its_response_id_and_the_next_turn_continues_it() {
    let script = Script::turns([
        vec![
            response_event(
                "response.created",
                response_with("resp_warm", "in_progress"),
                1,
            ),
            response_event(
                "response.completed",
                response_with("resp_warm", "completed"),
                2,
            ),
        ],
        vec![response_event(
            "response.completed",
            response_with("resp_2", "completed"),
            3,
        )],
    ]);
    let client = test_client();
    let mut session = session(&client, &script);

    let warm = session
        .warmup(CompletionRequest::new("warm"))
        .await
        .expect("the warmup completes");
    assert_eq!(warm, "resp_warm");
    assert_eq!(session.previous_response_id(), Some("resp_warm"));
    let sent = script.sent();
    let first: serde_json::Value = serde_json::from_str(&sent[0]).expect("json");
    assert_eq!(first.get("generate"), Some(&json!(false)), "{first}");

    let next = session
        .completion(CompletionRequest::new("next"))
        .await
        .expect("the next turn completes");
    assert_eq!(raw_response(next)["id"], "resp_2");
    assert_eq!(
        create(&script, 1).get("previous_response_id"),
        Some(&json!("resp_warm"))
    );
    assert!(
        !script.sent()[1].contains("\"generate\""),
        "{}",
        script.sent()[1]
    );
}

/// A turn continues the last completed or incomplete response, unless its
/// request names its own `previous_response_id`; after
/// `clear_previous_response_id` it continues none.
#[tokio::test]
async fn the_next_turn_continues_the_chain_unless_named_or_cleared() {
    let script = Script::turns([
        vec![response_event(
            "response.completed",
            response_with("resp_1", "completed"),
            1,
        )],
        vec![response_event(
            "response.incomplete",
            response_with("resp_2", "incomplete"),
            2,
        )],
        vec![response_event(
            "response.completed",
            response_with("resp_3", "completed"),
            3,
        )],
        vec![response_event(
            "response.completed",
            response_with("resp_4", "completed"),
            4,
        )],
    ]);
    let client = test_client();
    let mut session = session(&client, &script);

    session
        .completion(CompletionRequest::new("first"))
        .await
        .expect("completes");
    let mut named = CompletionRequest::new("second");
    named.additional_params = Some(json!({"previous_response_id": "resp_other"}));
    session.completion(named).await.expect("completes");
    assert_eq!(
        session.previous_response_id(),
        Some("resp_2"),
        "an incomplete turn chains"
    );
    session
        .completion(CompletionRequest::new("third"))
        .await
        .expect("completes");
    session.clear_previous_response_id();
    session
        .completion(CompletionRequest::new("fourth"))
        .await
        .expect("completes");

    let creates: Vec<_> = (0..4).map(|n| create(&script, n)).collect();
    let chain: Vec<_> = creates
        .iter()
        .map(|frame| frame.get("previous_response_id"))
        .collect();
    assert_eq!(
        chain,
        [
            None,
            Some(&json!("resp_other")),
            Some(&json!("resp_2")),
            None
        ]
    );
}

/// A turn dropped before the connection accepted its `response.create`
/// leaves the session idle: nothing was sent, nothing is in flight, and the
/// next turn runs.
#[tokio::test]
async fn a_turn_dropped_before_its_create_is_accepted_leaves_the_session_idle() {
    let script = Script::turn([response_event(
        "response.completed",
        response_with("resp_1", "completed"),
        1,
    )])
    .holding_sends(1);
    let client = test_client();
    let mut session = session(&client, &script);

    {
        let mut pending = Box::pin(session.completion(CompletionRequest::new("dropped")));
        assert!(futures::poll!(pending.as_mut()).is_pending());
    }
    assert!(script.sent().is_empty());
    let idle = session.next_event().await.expect_err("nothing in flight");
    assert!(idle.to_string().contains("currently in flight"), "{idle}");

    let response = session
        .completion(CompletionRequest::new("next"))
        .await
        .expect("the next turn runs");
    assert_eq!(raw_response(response)["id"], "resp_1");
    assert_eq!(script.sent().len(), 1);
}

/// Baseline-only setup: the old API makes the caller pull the abandoned
/// turn's terminal event itself. Replaced in PR3, where the session drains
/// an abandoned turn through its terminal delimiter or invalidates the link,
/// so the test drives the session and never the abandoned handle.
async fn drain_abandoned_turn(session: &mut TestSession) {
    session
        .next_event()
        .await
        .expect("the abandoned turn's end");
}

/// A turn dropped after the connection accepted its `response.create` holds
/// the session: no second create is sent before the dropped turn's terminal
/// event, after which the session runs the next turn, continuing the
/// dropped one.
#[tokio::test]
async fn a_turn_dropped_after_its_create_is_accepted_holds_the_session_until_its_end() {
    let script = Script::turns([
        vec![],
        vec![response_event(
            "response.completed",
            response_with("resp_2", "completed"),
            2,
        )],
    ])
    .stalling();
    let client = test_client();
    let mut session = session(&client, &script);

    {
        let mut pending = Box::pin(session.completion(CompletionRequest::new("dropped")));
        assert!(futures::poll!(pending.as_mut()).is_pending());
    }
    assert_eq!(script.sent().len(), 1, "the create was accepted");
    // Whether the early turn fails or waits is not pinned; it sends nothing.
    // Polled once and dropped, so a session that waits for the delimiter
    // passes as well as one that refuses.
    {
        let mut early = Box::pin(session.send(CompletionRequest::new("early")));
        let _ = futures::poll!(early.as_mut());
    }
    assert_eq!(
        script.sent().len(),
        1,
        "no second create before the delimiter"
    );

    script.push(response_event(
        "response.completed",
        response_with("resp_1", "completed"),
        1,
    ));
    drain_abandoned_turn(&mut session).await;

    let response = session
        .completion(CompletionRequest::new("second"))
        .await
        .expect("the next turn runs");
    assert_eq!(raw_response(response)["id"], "resp_2");
    assert_eq!(script.sent().len(), 2);
    assert_eq!(
        create(&script, 1).get("previous_response_id"),
        Some(&json!("resp_1"))
    );
}
