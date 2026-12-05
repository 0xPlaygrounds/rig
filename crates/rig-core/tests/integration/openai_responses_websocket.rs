//! The OpenAI Responses websocket session, driven over the kit's memory link
//! on a clock the test moves.
//!
//! These are protocol tests: turn lifecycle, `previous_response_id` chaining,
//! the late `response.done` filter, accumulator replay, and what a session does
//! after a fatal event. None of that involves a socket, so none of it is tested
//! through one. The socket's own rules are the adapter's tests in
//! `rig_core::link::socket`, and the real backend is exercised end-to-end in
//! `rig-tungstenite`'s own suite.

#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

use rig_core::completion::CompletionRequest;
use rig_core::completion::{AssistantContent, FinishReason};
use rig_core::kit::{Manual, Memory};
use rig_core::link::{Recv, Sole};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::responses_api::websocket::{
    ResponsesSocket, ResponsesWebSocketSession,
};
use rig_core::session::Clock as _;
use rig_core::test_utils::RecordingHttpClient;
use serde_json::json;
use std::future::Future;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

type Link = Memory<ResponsesSocket>;
type TestSession = ResponsesWebSocketSession<Manual>;

/// A session over a memory link with an explicit event timeout, with the
/// link and the clock the test moves.
fn session_with_timeout(event_timeout: Option<Duration>) -> (TestSession, Link, Manual) {
    let (link, clock) = (Link::default(), Manual::default());
    // The HTTP transport is never used: a session borrows the wire only.
    let model = OpenAIConfig::new("test-key")
        .connect(RecordingHttpClient::new("{}"))
        .responses("gpt-4o");
    let (wire, opened) = (model.wire.clone(), link.folded());
    let session = TestSession::from_opened(wire, opened, event_timeout, clock.clone());
    (session, link, clock)
}

/// A session over a memory link, with no event timeout.
fn session() -> (TestSession, Link) {
    let (session, link, _) = session_with_timeout(None);
    (session, link)
}

/// Queue the server's events for the turn the test sends next.
fn serve(link: &Link, turn: impl IntoIterator<Item = String>) {
    let frames = turn.into_iter().map(|event| Recv::Frame(Sole, event));
    link.script().inbound.extend(frames);
}

/// Every text payload the session has handed to the link, in order.
fn sent(link: &Link) -> Vec<String> {
    let sent = link.script().sent.clone();
    sent.into_iter().map(|(Sole, frame)| frame).collect()
}

/// One poll of `future`: a wait on a clock that has not moved is pending.
fn poll<F: Future>(future: std::pin::Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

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
            let (mut session, link) = session();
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
            let sent = sent(&link);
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
        let (mut session, link) = session();
        let mut request = CompletionRequest::new("warmup");
        request.additional_params = raw;
        session
            .send_with_options(request, ResponsesWebSocketCreateOptions::warmup())
            .await?;
        let sent = sent(&link);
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
    let timeout = Duration::from_millis(20);
    let (mut session, link, clock) = session_with_timeout(Some(timeout));

    session
        .send(CompletionRequest::new("hello"))
        .await
        .expect("request should send");
    assert_eq!(sent(&link).len(), 1, "the create left with the send");

    {
        let mut next = std::pin::pin!(session.next_event());
        clock.set(timeout - Duration::from_micros(1));
        assert!(poll(next.as_mut()).is_pending(), "inside the timeout");
        clock.set(timeout);
        let Poll::Ready(Err(error)) = poll(next.as_mut()) else {
            panic!("next_event should time out")
        };
        assert!(
            matches!(error, rig_core::error::ProviderError::Stalled(after) if after == timeout)
                && error.is_retryable(),
            "expected a retryable stall, got {error}"
        );
    }

    let closed = session
        .send(CompletionRequest::new("retry"))
        .await
        .expect_err("timed-out session should close");
    assert!(
        closed.to_string().contains("session is closed"),
        "expected closed-session error, got {closed}"
    );

    // The failed session dropped its link: there is no handshake left to make.
    session
        .close()
        .await
        .expect("explicit close after timeout should succeed");
    assert_eq!(link.links(), 0, "the link is dropped");
    assert!(link.script().closed.is_none(), "an abort is no close");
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

    let (mut session, link, clock) = session_with_timeout(Some(timeout));
    let mut completion = std::pin::pin!(session.completion(CompletionRequest::new("hello")));
    let mut response = Poll::Pending;
    for event in turn {
        assert!(
            poll(completion.as_mut()).is_pending(),
            "the turn is not over"
        );
        clock.advance(timeout / 2);
        serve(&link, [event]);
        response = poll(completion.as_mut());
    }
    let Poll::Ready(response) = response else {
        panic!("a turn whose events keep coming completes")
    };
    let response = response.expect("a turn whose events keep coming completes");
    assert_eq!(raw_response(response)["id"], "resp_1");
    assert_eq!(clock.now(), timeout / 2 * 5, "longer than the timeout");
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
    let mut turns = [
        completed_turn_with_late_done("resp_1", 1),
        completed_turn_with_late_done("resp_2", 3),
    ]
    .into_iter();

    let (mut session, link) = session();

    serve(&link, turns.next().expect("a scripted turn"));
    let first = raw_response(
        session
            .completion(CompletionRequest::new("first"))
            .await
            .expect("first response should complete"),
    );
    assert_eq!(first["id"], "resp_1");
    assert_eq!(session.previous_response_id(), Some("resp_1"));

    serve(&link, turns.next().expect("a scripted turn"));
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
    let mut turns = [
        completed_turn_with_late_done("resp_1", 1),
        completed_turn_with_late_done("resp_2", 1),
    ]
    .into_iter();

    let (mut session, link) = session();

    serve(&link, turns.next().expect("a scripted turn"));
    let first = raw_response(
        session
            .completion(CompletionRequest::new("first"))
            .await
            .expect("first response should complete"),
    );
    assert_eq!(first["id"], "resp_1");

    session.clear_previous_response_id();
    assert_eq!(session.previous_response_id(), None);

    serve(&link, turns.next().expect("a scripted turn"));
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
    let mut turns = [
        vec![
            response_event("response.failed", failed, 1),
            json!({
                "type": "response.done",
                "response": { "id": "resp_failed", "status": "failed" },
            })
            .to_string(),
        ],
        completed_turn_with_late_done("resp_2", 2),
    ]
    .into_iter();

    let (mut session, link) = session();

    serve(&link, turns.next().expect("a scripted turn"));
    let error = session
        .completion(CompletionRequest::new("first"))
        .await
        .expect_err("failed response should error");
    assert!(error.to_string().contains("failed response"));
    assert_eq!(session.previous_response_id(), None);

    serve(&link, turns.next().expect("a scripted turn"));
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
    let mut turns = [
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
    ]
    .into_iter();

    let (mut session, link) = session();

    serve(&link, turns.next().expect("a scripted turn"));
    let error = session
        .completion(CompletionRequest::new("first"))
        .await
        .expect_err("failed response should error");
    assert!(error.to_string().contains("failed response"));
    assert_eq!(session.previous_response_id(), None);

    serve(&link, turns.next().expect("a scripted turn"));
    let second = raw_response(
        session
            .completion(CompletionRequest::new("second"))
            .await
            .expect("second response should complete"),
    );
    assert_eq!(second["id"], "resp_2");
    assert_eq!(session.previous_response_id(), Some("resp_2"));

    // A failed turn must not chain: the retry starts a fresh conversation.
    let sent = sent(&link);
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
    let (mut session, link, _) = session_with_timeout(Some(Duration::from_millis(200)));
    let done = json!({
        "type": "response.done",
        "response": response,
    });
    serve(&link, [done.to_string()]);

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
    let mut turns = [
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
    ]
    .into_iter();

    let (mut session, link) = session();

    serve(&link, turns.next().expect("a scripted turn"));
    session
        .completion(CompletionRequest::new("first"))
        .await
        .expect("first response should complete");
    serve(&link, turns.next().expect("a scripted turn"));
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
    let (mut session, link) = session();
    // The peer answers the close.
    link.script().inbound.push_back(Recv::Closed(None));

    session.close().await.expect("first close should succeed");
    session.close().await.expect("second close should succeed");
    assert_eq!(
        link.script().closed,
        Some(None),
        "one close, with no status"
    );
}

#[tokio::test]
async fn send_while_in_flight_returns_error() {
    // The turn is accepted and stays open: the session must refuse a second
    // `response.create` rather than interleaving turns.
    let (mut session, _link) = session();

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
    let (mut session, link) = session();
    link.script().inbound.push_back(Recv::Closed(None));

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
    let (mut session, _link) = session();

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

    let (mut session, link) = session();
    serve(&link, ws_messages_from_sse_frames(frames.iter()));

    let normalized = session
        .completion(CompletionRequest::new("hello"))
        .await
        .expect("fixture turn should normalize");

    assert_response_create(&sent(&link)[0]);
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
        let mut turns = [
            completed_turn_with_late_done("resp_1", 1),
            completed_turn_with_late_done("resp_2", 3),
        ]
        .into_iter();
        let (mut session, link) = session();
        serve(&link, turns.next().expect("a scripted turn"));
        session
            .completion(CompletionRequest::new("first"))
            .await
            .expect("first response should complete");
        assert_eq!(session.previous_response_id(), Some("resp_1"));
        let mut second = CompletionRequest::new("second");
        second.additional_params = raw.clone();
        serve(&link, turns.next().expect("a scripted turn"));
        session
            .completion(second)
            .await
            .expect("second response should complete");
        let sent = sent(&link);
        let frame: serde_json::Value =
            serde_json::from_str(sent.get(1).expect("second frame")).expect("json");
        assert_eq!(
            frame.get("previous_response_id"),
            Some(&json!("resp_1")),
            "additional_params = {raw:?}; frame = {frame}"
        );
    }
}
