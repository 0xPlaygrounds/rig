use super::*;
use crate::http_client::{HeaderMap, StatusCode};
use crate::kit::{Manual, Memory};
use crate::link::{Close, Recv};
use crate::providers::openai::OpenAIConfig;
use crate::ws_client::WebSocket;
use serde_json::json;

/// The wire a session is opened over.
fn test_wire(base_url: &str) -> Responses {
    OpenAIConfig::new("test-key")
        .with_base_url(base_url)
        .responses("gpt-5.4")
}

/// The shape a rejected upgrade reaches this module in: the backend has
/// already read the status, headers and body off the refusing HTTP
/// response.
fn rejection(
    status: u16,
    request_id: Option<&str>,
    body: Option<&str>,
    extra_headers: &[(&str, &str)],
) -> http_client::Error {
    let mut headers = HeaderMap::new();
    if let Some(request_id) = request_id {
        headers.insert(
            "x-request-id",
            request_id.parse().expect("header value should be valid"),
        );
    }
    for (name, value) in extra_headers {
        headers.insert(
            http::HeaderName::from_bytes(name.as_bytes()).expect("header name should be valid"),
            value.parse().expect("header value should be valid"),
        );
    }
    http_client::Error::non_success_with_details(
        StatusCode::from_u16(status).expect("status should be valid"),
        headers,
        body.unwrap_or_default().to_string(),
    )
}

/// Every status a refused upgrade can carry, **including 2xx and 3xx**:
/// tungstenite raises `Error::Http` for any non-101 response, and
/// `connect_async` does not follow redirects, so a `200` or a `302` reaches
/// this mapping exactly as a `401` does. Classification here follows the
/// call path, not the status class, so those two must survive too.
#[test]
fn websocket_provider_error_preserves_every_rejection_status() {
    for status in [200u16, 302, 400, 401, 403, 404, 429, 500, 503] {
        let error = ProviderError::from_transport_error(rejection(status, None, Some("{}"), &[]));
        assert_eq!(
            error.provider_response_status(),
            Some(StatusCode::from_u16(status).expect("status should be valid")),
            "status {status} should survive"
        );
    }
}

#[test]
fn websocket_error_event_preserves_provider_payload_as_json() {
    let mut extra = Map::new();
    extra.insert(
        "type".to_string(),
        Value::String("invalid_request_error".to_string()),
    );
    let event = ResponsesWebSocketErrorEvent {
        kind: ResponsesWebSocketErrorEventKind::Error,
        error: ResponsesWebSocketErrorPayload {
            code: Some("rate_limit_exceeded".to_string()),
            message: Some("slow down".to_string()),
            extra,
        },
    };

    let err = provider_error_from_event(&event);

    // No HTTP status on the websocket stream, and the raw payload round-trips
    // through provider_response_json() (code + message + extra all preserved).
    assert_eq!(err.provider_response_status(), None);
    let json = err
        .provider_response_json()
        .expect("preserved body should be valid JSON")
        .expect("provider response body should be present");
    assert_eq!(json["type"], "error");
    assert_eq!(json["error"]["code"], "rate_limit_exceeded");
    assert_eq!(json["error"]["message"], "slow down");
    assert_eq!(json["error"]["type"], "invalid_request_error");
}

fn sample_response(status: &str) -> Value {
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

#[test]
fn warmup_options_serialize_generate_false() {
    let options = ResponsesWebSocketCreateOptions::warmup();
    let json = serde_json::to_value(options).expect("options should serialize");

    assert_eq!(json, json!({ "generate": false }));
}

#[test]
fn websocket_request_rejects_an_unsupported_base_url_scheme() {
    let error = websocket_request(&test_wire("ftp://api.openai.com/v1"), None)
        .expect_err("ftp is not a websocket base");
    assert!(
        error.to_string().contains("ftp"),
        "the error should name the scheme, got {error}"
    );
    // Building the handshake request is request building, not transport.
    let error = ProviderError::from(error);
    assert!(matches!(error, ProviderError::Request(_)), "{error:?}");
    assert!(!error.is_retryable());
}

#[test]
fn parse_done_event_exposes_response_id() {
    let payload = json!({
        "type": "response.done",
        "response": {
            "id": "resp_done_1",
            "status": "completed"
        }
    });

    let (event, frame) = parse_server_event(&payload.to_string()).expect("done event");
    assert!(matches!(
        frame,
        Ok(WireEvent::Known(ResponsesEvent::Whole(body))) if body == payload["response"]
    ));

    assert!(matches!(
        event,
        ResponsesWebSocketEvent::Done(ResponsesWebSocketDoneEvent { .. })
    ));
    assert_eq!(event.response_id(), Some("resp_done_1"));
    assert!(event.is_terminal());
    // The event serializes back with its tag.
    let done = serde_json::from_value::<ResponsesWebSocketDoneEvent>(payload.clone());
    assert_eq!(
        done.ok().and_then(|done| serde_json::to_value(done).ok()),
        Some(payload)
    );
}

/// Each server event reads only under its own `type`.
#[test]
fn server_events_reject_a_wrong_or_missing_type_on_read() {
    let done = json!({"type": "error", "response": {}});
    assert!(serde_json::from_value::<ResponsesWebSocketDoneEvent>(done).is_err());
    let done = json!({"response": {}});
    assert!(serde_json::from_value::<ResponsesWebSocketDoneEvent>(done).is_err());
    let error = json!({"type": "response.done", "error": {}});
    assert!(serde_json::from_value::<ResponsesWebSocketErrorEvent>(error).is_err());
    let error = json!({"error": {}});
    assert!(serde_json::from_value::<ResponsesWebSocketErrorEvent>(error).is_err());
}

#[test]
fn only_tagged_objects_are_socket_events_and_typed_fields_must_be_unique() {
    for payload in [
        "[DONE]",
        "[]",
        r#"{"id":"not_an_event"}"#,
        r#"{"error":{"message":"missing type"}}"#,
        r#"{"type":null,"id":"not_an_event"}"#,
        r#"{"type":42,"response":{}}"#,
        r#"{"type":"response.done"}"#,
        r#"{"type":"error","error":{},"error":{}}"#,
        r#"{"type":"response.created","type":"response.completed"}"#,
        r#"{"type":"response.done","response":{},"response":{}}"#,
        r#"{"type":"error","error":{"code":"a","code":"b"}}"#,
    ] {
        let parsed = parse_server_event(payload);
        assert!(matches!(parsed, Err(ProviderError::Json(_))), "{payload}");
    }
}

/// A terminal event that states no response object still ends the turn:
/// nothing in it is needed to build a block.
#[test]
fn a_terminal_without_its_response_object_still_ends_the_turn() {
    let payload = json!({
        "type": "response.completed"
    });

    let (event, frame) = parse_server_event(&payload.to_string()).expect("sparse known event");
    assert!(frame.is_ok());
    assert!(event.is_terminal());
    assert_eq!(event.response_id(), None);
}

#[test]
fn terminal_response_requires_completed_status() {
    assert!(terminal_response_result(&sample_response("completed")).is_ok());

    let failed = terminal_response_result(&sample_response("failed"))
        .expect_err("failed response should error");
    assert!(failed.to_string().contains("failed response"));
}

#[test]
fn terminal_failed_response_with_error_preserves_raw_payload() {
    let mut response = sample_response("failed");
    response["error"] =
        json!({ "code": "server_error", "message": "the model failed to generate a response" });

    let Err(err) = terminal_response_result(&response) else {
        panic!("failed response with an error object should fail")
    };

    // The full failed-response envelope is preserved as a ProviderResponse with
    // no HTTP status (the websocket stream carries none), so the raw JSON parses
    // back with the provider error nested under `error` — proving the whole
    // envelope is kept, not just the error object.
    assert_eq!(err.provider_response_status(), None);

    let json = err
        .provider_response_json()
        .expect("preserved body should parse as JSON")
        .expect("preserved body should not be empty");
    assert_eq!(
        json["error"]["message"],
        "the model failed to generate a response"
    );
    assert_eq!(json["error"]["code"], "server_error");
}

#[test]
fn terminal_failed_response_without_error_is_rig_diagnostic() {
    let Err(err) = terminal_response_result(&sample_response("failed")) else {
        panic!("failed response should fail")
    };

    // No provider error object, so this is a Rig-authored diagnostic and exposes
    // no preserved provider response body.
    assert_eq!(err.provider_response_body(), None);
    assert!(err.to_string().contains("failed response"));
}

/// A machine on a memory link that opened, with the link.
fn turns(
    event_timeout: Option<Duration>,
) -> (LinkSession<ResponsesTurns>, Memory<ResponsesSocket>) {
    let link = Memory::default();
    let machine = ResponsesTurns::new(test_wire("wss://api.openai.com/v1"), event_timeout);
    let mut session = LinkSession::from_opened(machine, link.folded());
    // The first input of a link is its opening.
    assert!(poll(&mut session, &Manual::default()).is_ready());
    (session, link)
}

/// One poll of a turn: it never waits.
fn poll(
    session: &mut LinkSession<ResponsesTurns>,
    clock: &Manual,
) -> Poll<Result<ControlFlow<()>, ProviderError>> {
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    session.poll_turn(&mut cx, clock)
}

/// Ask for a turn at `now`, as the session's owner does.
fn ask(
    session: &mut LinkSession<ResponsesTurns>,
    now: Duration,
    prompt: &str,
) -> Result<ControlFlow<()>, ProviderError> {
    let request = crate::completion::CompletionRequest::new(prompt);
    let create = session.machine().create(request, Default::default())?;
    session.command(now, ResponsesAsk::Create(create))
}

/// Deliver `events`, turning the session once for each, and check that each turn goes on.
fn read(
    session: &mut LinkSession<ResponsesTurns>,
    link: &Memory<ResponsesSocket>,
    clock: &Manual,
    events: impl IntoIterator<Item = Value>,
) {
    for event in events {
        let frame = Recv::Frame(Sole, event.to_string());
        link.script().inbound.push_back(frame);
        let turn = poll(session, clock);
        assert!(
            matches!(turn, Poll::Ready(Ok(ControlFlow::Continue(())))),
            "{event}: {turn:?}"
        );
    }
}

fn lifecycle(kind: &str, id: &str, status: &str) -> Value {
    let mut response = sample_response(status);
    response["id"] = json!(id);
    json!({"type": kind, "response": response})
}

fn sent(link: &Memory<ResponsesSocket>) -> Vec<Value> {
    let sent = link.script().sent.clone();
    let parse = |(_, frame): (Sole, String)| serde_json::from_str(&frame).expect("json");
    sent.into_iter().map(parse).collect()
}

/// One turn is in flight from its create to its terminal event: no second
/// create leaves before that event, whatever else the turn reads, and the
/// next one leaves after it.
#[test]
fn no_second_create_leaves_before_the_first_turns_terminal_event() {
    let (mut session, link) = turns(None);
    let clock = Manual::default();
    let second = session
        .machine()
        .create(
            crate::completion::CompletionRequest::new("early"),
            Default::default(),
        )
        .expect("a create made while no turn is in flight");
    assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
    let midway = [
        lifecycle("response.created", "resp_1", "in_progress"),
        lifecycle("response.in_progress", "resp_1", "in_progress"),
        json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "item_id": "msg_1", "delta": "po"}),
        json!({"type": "response.some_future_event"}),
    ];
    read(&mut session, &link, &clock, midway);
    assert!(session.machine().in_flight());
    let refused = session.machine().create(
        crate::completion::CompletionRequest::new("x"),
        Default::default(),
    );
    assert!(refused.is_err_and(|error| error.to_string().contains("already in flight")));
    assert_eq!(sent(&link).len(), 1);
    // A create made earlier and commanded now is refused too, and ends the session.
    let turn = session.command(clock.now(), ResponsesAsk::Create(second));
    assert!(turn.is_err_and(|error| error.to_string().contains("already in flight")));
    assert!(poll(&mut session, &clock).is_ready());
    assert_eq!(sent(&link).len(), 1, "nothing of the second create left");

    let (mut session, link) = turns(None);
    assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
    read(
        &mut session,
        &link,
        &clock,
        [lifecycle("response.completed", "resp_1", "completed")],
    );
    assert!(!session.machine().in_flight());
    assert!(ask(&mut session, Duration::ZERO, "second").is_ok());
    read(
        &mut session,
        &link,
        &clock,
        [lifecycle("response.created", "resp_2", "in_progress")],
    );
    let sent = sent(&link);
    assert_eq!(sent.len(), 2);
    assert_eq!(
        sent.get(1)
            .and_then(|create| create.get("previous_response_id")),
        Some(&json!("resp_1"))
    );
}

/// Every terminal kind ends the turn, and sets what the next turn chains from.
#[test]
fn each_terminal_event_ends_the_turn_and_decides_the_chain() {
    let done = |status: &str| json!({"type": "response.done", "response": {"id": "resp_2", "status": status}});
    let cases = [
        (
            lifecycle("response.completed", "resp_2", "completed"),
            Some("resp_2"),
        ),
        (
            lifecycle("response.incomplete", "resp_2", "incomplete"),
            Some("resp_2"),
        ),
        (lifecycle("response.failed", "resp_2", "failed"), None),
        (
            json!({"type": "error", "error": {"code": "server_error"}}),
            None,
        ),
        (done("completed"), Some("resp_2")),
        (done("in_progress"), Some("resp_1")),
        // A turn that ended well leaves its own id or none, never the turn's before it.
        (
            json!({"type": "response.done", "response": {"status": "completed"}}),
            None,
        ),
        (
            json!({"type": "response.done", "response": {"id": "resp_2"}}),
            Some("resp_2"),
        ),
        (done("cancelled"), None),
    ];
    for (terminal, chained) in cases {
        let (mut session, link) = turns(None);
        let clock = Manual::default();
        assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
        read(
            &mut session,
            &link,
            &clock,
            [lifecycle("response.completed", "resp_1", "completed")],
        );
        assert!(ask(&mut session, Duration::ZERO, "second").is_ok());
        // The first turn's trailing done is not the second turn's end.
        let late =
            json!({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}});
        read(&mut session, &link, &clock, [late]);
        assert!(session.machine().in_flight(), "{terminal}");
        read(&mut session, &link, &clock, [terminal.clone()]);
        assert!(!session.machine().in_flight(), "{terminal}");
        assert_eq!(
            session.machine().previous_response_id(),
            chained,
            "{terminal}"
        );
        let told: Vec<_> = std::iter::from_fn(|| session.event()).collect();
        let replies = told.iter().filter(|told| told.reply.is_some()).count();
        assert_eq!(
            (told.len(), replies),
            (2, 2),
            "one event and one reply a turn: {terminal}"
        );
    }
}

/// A create carries the session's fields beside the request's own: the
/// warmup flag, and the chain unless the request names what it continues.
#[test]
fn a_create_adds_the_warmup_flag_and_the_chain_a_request_does_not_name() {
    let (mut session, link) = turns(None);
    let clock = Manual::default();
    assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
    let completed = lifecycle("response.completed", "resp_1", "completed");
    read(&mut session, &link, &clock, [completed.clone()]);
    let params = [
        (json!({"previous_response_id": "own", "user": "u"}), "own"),
        (json!({"previous_response_id": null}), "resp_1"),
        (Value::Null, "resp_1"),
    ];
    for (params, chained) in params {
        let request = prompt("next").additional_params(params.clone());
        let warmup = ResponsesWebSocketCreateOptions::warmup();
        let create = session.machine().create(request, warmup);
        let create = create.expect("no turn is in flight");
        let turn = session.command(clock.now(), ResponsesAsk::Create(create));
        assert!(turn.is_ok());
        read(&mut session, &link, &clock, [completed.clone()]);
        let sent = sent(&link).pop().expect("a create");
        let fields = ["generate", "previous_response_id", "user"].map(|name| sent.get(name));
        let user = params.get("user");
        assert_eq!(fields, [Some(&json!(false)), Some(&json!(chained)), user]);
    }
    // A request that asks for nothing more is sent with nothing more.
    let (mut session, link) = turns(None);
    assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
    assert!(poll(&mut session, &clock).is_pending());
    let sent = sent(&link).pop().expect("a create");
    assert_eq!(
        sent.get("generate").or(sent.get("previous_response_id")),
        None
    );
    // An empty object of params and no params are one request.
    let (session, _link) = turns(None);
    let payload = |request| {
        let create = session.machine().create(request, Default::default());
        create.map(|create| create.payload).ok()
    };
    let empty = prompt("x").additional_params(json!({}));
    assert_eq!(payload(empty), payload(prompt("x")));
}

/// A `response.done` that names no response is the trailing one of a turn
/// that named none only until the next turn reads an event of its own:
/// after that it ends the turn it arrives in.
#[test]
fn a_done_that_names_no_response_ends_the_turn_that_read_an_event_before_it() {
    let done = json!({"type": "response.done", "response": {"status": "completed"}});
    let completed = json!({"type": "response.completed", "response": {"status": "completed"}});
    let created = json!({"type": "response.created", "response": {"status": "in_progress"}});
    for first in [completed, done.clone()] {
        let (mut session, link) = turns(None);
        let clock = Manual::default();
        assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
        read(&mut session, &link, &clock, [first.clone()]);
        assert!(ask(&mut session, Duration::ZERO, "second").is_ok());
        read(&mut session, &link, &clock, [created.clone(), done.clone()]);
        assert!(!session.machine().in_flight(), "after {first}");
        let told = std::iter::from_fn(|| session.event());
        assert_eq!(told.filter(|told| told.reply.is_some()).count(), 2);
        // With no turn in flight it is told, and is no turn's reply.
        read(&mut session, &link, &clock, [done.clone()]);
        assert!(session.event().is_some_and(|told| told.reply.is_none()));
    }
    // Before the next turn's first event it is the last turn's, and is dropped.
    let (mut session, link) = turns(None);
    let clock = Manual::default();
    let completed = json!({"type": "response.completed", "response": {"status": "completed"}});
    assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
    read(&mut session, &link, &clock, [completed]);
    assert!(ask(&mut session, Duration::ZERO, "second").is_ok());
    read(&mut session, &link, &clock, [done]);
    assert!(session.machine().in_flight());
    // One that names the last turn's response is that turn's whenever it comes.
    let (mut session, link) = turns(None);
    assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
    let first = lifecycle("response.completed", "resp_1", "completed");
    read(&mut session, &link, &clock, [first]);
    assert!(ask(&mut session, Duration::ZERO, "second").is_ok());
    let late = json!({"type": "response.done", "response": {"id": "resp_1"}});
    read(&mut session, &link, &clock, [created, late]);
    assert!(session.machine().in_flight());
}

/// The event timeout is the machine's deadline: it runs from the create or
/// the last event read, only while a turn is in flight, and its tick fails
/// the session and drops the link.
#[test]
fn a_turn_that_reads_no_event_for_the_event_timeout_stalls() {
    let idle = Duration::from_secs(5);
    let (mut session, link) = turns(Some(idle));
    let clock = Manual::default();
    assert_eq!(session.machine().deadline(), None);
    clock.set(Duration::from_secs(1));
    assert!(ask(&mut session, clock.now(), "first").is_ok());
    assert_eq!(session.machine().deadline(), Some(Duration::from_secs(6)));
    clock.set(Duration::from_secs(4));
    read(
        &mut session,
        &link,
        &clock,
        [lifecycle("response.created", "resp_1", "in_progress")],
    );
    assert_eq!(session.machine().deadline(), Some(Duration::from_secs(9)));
    clock.set(Duration::from_secs(8));
    assert!(
        poll(&mut session, &clock).is_pending(),
        "inside the timeout"
    );
    clock.set(Duration::from_secs(9));
    let stalled = poll(&mut session, &clock);
    assert!(
        matches!(stalled, Poll::Ready(Err(ProviderError::Stalled(after))) if after == idle),
        "{stalled:?}"
    );
    assert_eq!(link.links(), 0, "a failed session drops its link");

    let (mut session, link) = turns(Some(idle));
    assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
    read(
        &mut session,
        &link,
        &clock,
        [lifecycle("response.completed", "resp_1", "completed")],
    );
    assert_eq!(
        session.machine().deadline(),
        None,
        "no turn in flight, no deadline"
    );
    // The last turn's trailing done is not this turn's event, and restarts nothing.
    assert!(ask(&mut session, Duration::from_secs(10), "second").is_ok());
    clock.set(Duration::from_secs(12));
    let late =
        json!({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}});
    read(&mut session, &link, &clock, [late]);
    assert_eq!(session.machine().deadline(), Some(Duration::from_secs(15)));
}

/// The link's end fails a turn in flight, naming the peer's reason, and
/// only ends a session that has none.
#[test]
fn a_link_that_ends_fails_the_turn_in_flight_and_ends_an_idle_session() {
    let closes = [
        (
            Some(Close::new(1011, "server restarting")),
            "server restarting",
        ),
        (None, "without a close reason"),
    ];
    for (close, reason) in closes {
        let clock = Manual::default();
        let (mut session, link) = turns(None);
        assert!(ask(&mut session, Duration::ZERO, "first").is_ok());
        link.script().inbound.push_back(Recv::Closed(close.clone()));
        let ended = poll(&mut session, &clock);
        assert!(
            matches!(&ended, Poll::Ready(Err(error)) if error.to_string().contains(reason)),
            "{ended:?}"
        );

        let (mut session, link) = turns(None);
        link.script().inbound.push_back(Recv::Closed(close));
        assert!(matches!(
            poll(&mut session, &clock),
            Poll::Ready(Ok(ControlFlow::Break(())))
        ));
    }
}

/// A turn's `raw` is the `Response` its events rebuild, as a stream's is: a
/// terminal that states no output takes the items the turn finished.
#[test]
fn a_turn_records_the_response_its_events_rebuild() {
    let (mut session, link) = turns(None);
    let clock = Manual::default();
    let item = json!({
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "pong", "annotations": []}]
    });
    let events = [
        json!({"type": "response.created", "response": sample_response("in_progress")}),
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "id": "msg_1", "role": "assistant", "content": []}}),
        json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "item_id": "msg_1", "delta": "pong"}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
        json!({"type": "response.completed", "response": sample_response("completed")}),
    ];
    assert!(ask(&mut session, Duration::ZERO, "ping").is_ok());
    read(&mut session, &link, &clock, events);
    let told: Vec<_> = std::iter::from_fn(|| session.event()).collect();
    assert_eq!(told.len(), 5, "every event is told");
    let reply = told.into_iter().find_map(|told| told.reply);
    let response = reply
        .expect("the terminal event carries the reply")
        .response();
    let mut expected = sample_response("completed");
    expected["output"] = json!([item]);
    assert_eq!(response.expect("the turn folds").raw, expected);
}

#[test]
fn incomplete_terminals_preserve_the_public_body_and_record_the_effective_status() {
    for (kind, stated) in [
        ("response.incomplete", "completed"),
        ("response.completed", "incomplete"),
        ("response.done", "incomplete"),
    ] {
        let (mut session, link) = turns(None);
        let mut body = sample_response(stated);
        body["incomplete_details"] = json!({"reason": "max_output_tokens"});
        let event = json!({"type": kind, "response": body, "beside": {"extra": true}});
        assert!(ask(&mut session, Duration::ZERO, "ping").is_ok());
        read(&mut session, &link, &Manual::default(), [event.clone()]);
        let told = session.event().expect("public terminal");
        match told.event {
            ResponsesWebSocketEvent::Response {
                kind: tag,
                response,
            } => {
                assert_eq!(tag, kind);
                assert_eq!(response, body);
                body["beside"] = event["beside"].clone();
            }
            ResponsesWebSocketEvent::Done(done) => {
                assert_eq!(kind, "response.done");
                assert_eq!(done.response, body);
            }
            _ => panic!("expected a terminal response"),
        }
        assert_eq!(session.machine().previous_response_id(), Some("resp_123"));
        let reply = told
            .reply
            .expect("reply")
            .response()
            .expect("partial reply");
        body["status"] = json!("incomplete");
        assert_eq!(reply.raw, body);
        let total = body["usage"]["total_tokens"].as_u64();
        assert_eq!(reply.usage.total_tokens, total);
        assert_eq!(reply.stop(), crate::message::StopReason::Length);
    }
}

#[test]
fn a_rejected_completion_clears_the_chain_but_still_filters_its_trailer() {
    for status in ["failed", "cancelled"] {
        let (mut session, link) = turns(None);
        let clock = Manual::default();
        for (id, stated) in [("prior", "completed"), ("bad", status)] {
            assert!(ask(&mut session, Duration::ZERO, id).is_ok());
            let event = lifecycle("response.completed", id, stated);
            read(&mut session, &link, &clock, [event]);
            let told = session.event().expect("terminal");
            assert_eq!(told.event.response_id(), Some(id));
            let result = told.reply.expect("reply").response();
            assert_eq!(result.is_err(), id == "bad");
        }
        assert_eq!(session.machine().previous_response_id(), None);
        assert!(ask(&mut session, Duration::ZERO, "next").is_ok());
        let trailer = lifecycle("response.done", "bad", status);
        read(&mut session, &link, &clock, [trailer]);
        assert!(session.event().is_none());
        assert!(session.machine().in_flight());
        let creates = sent(&link);
        let next = creates.get(2).expect("next create");
        assert!(next.get("previous_response_id").is_none());
    }
}

#[test]
fn a_done_without_a_decoded_end_is_truncated_and_cannot_chain() {
    let (mut session, link) = turns(None);
    let body = json!({"type": "keepalive", "id": "not_a_response"});
    let done = json!({"type": "response.done", "response": body});
    assert!(ask(&mut session, Duration::ZERO, "ping").is_ok());
    read(&mut session, &link, &Manual::default(), [done]);
    let told = session.event().expect("terminal");
    let result = told.reply.expect("reply").response();
    assert!(matches!(result, Err(ProviderError::Truncated)));
    assert_eq!(session.machine().previous_response_id(), None);
}

#[test]
fn unknowns_pass_through_and_bodyless_done_fails_only_the_reply() {
    for missing in [Value::Null, json!(false), json!([])] {
        let (mut session, link) = turns(None);
        let unknown = json!({"type": "response.future", "private": [1, {"value": "secret"}]});
        let done = json!({"type": "response.done", "response": missing});
        assert!(ask(&mut session, Duration::ZERO, "ping").is_ok());
        let events = [unknown.clone(), done];
        read(&mut session, &link, &Manual::default(), events);
        let ResponsesWebSocketEvent::Unknown(value) = session.event().expect("unknown").event
        else {
            panic!("unmodeled frame")
        };
        assert_eq!(value.value(), &unknown);
        assert!(!format!("{value:?}").contains("secret"));
        let told = session.event().expect("terminal");
        assert!(matches!(told.event, ResponsesWebSocketEvent::Done(_)));
        let error = told.reply.expect("reply").response().expect_err("no body");
        assert!(
            error
                .to_string()
                .contains("before a terminal response body")
        );
        assert_eq!(error.provider_response_body(), None);
        assert!(ask(&mut session, Duration::ZERO, "again").is_ok());
    }
}

/// An error event and a failed response fail that turn's reply with the
/// provider's envelope, and the session takes the next turn.
#[test]
fn a_turn_the_provider_fails_gives_its_error_as_the_reply_and_the_session_goes_on() {
    let mut failed = lifecycle("response.failed", "resp_1", "failed");
    failed["response"]["error"] = json!({"code": "rate_limit_exceeded", "message": "slow down"});
    let failures = [
        (
            json!({"type": "error", "error": {"code": "server_error"}}),
            "server_error",
        ),
        (failed, "rate_limit_exceeded"),
    ];
    for (failure, code) in failures {
        let (mut session, link) = turns(None);
        let clock = Manual::default();
        assert!(ask(&mut session, Duration::ZERO, "ping").is_ok());
        let created = lifecycle("response.created", "resp_1", "in_progress");
        read(&mut session, &link, &clock, [created, failure]);
        let reply = std::iter::from_fn(|| session.event()).find_map(|told| told.reply);
        let error = reply
            .expect("the turn ended")
            .response()
            .expect_err("it failed");
        assert_eq!(error.report().code.as_deref(), Some(code));
        assert!(ask(&mut session, Duration::ZERO, "again").is_ok());
    }
}

/// A frame that is no event fails the session, with a turn in flight or
/// with none: it cannot be told as an event, so a caller who reads by hand
/// would not hear of it from the turn's reply.
#[test]
fn a_frame_that_is_no_event_fails_the_session() {
    for flying in [true, false] {
        let (mut session, link) = turns(None);
        let clock = Manual::default();
        assert!(!flying || ask(&mut session, Duration::ZERO, "ping").is_ok());
        let frame = Recv::Frame(Sole, "upstream timed out".to_owned());
        link.script().inbound.push_back(frame);
        let turn = poll(&mut session, &clock);
        assert!(
            matches!(turn, Poll::Ready(Err(ProviderError::Json(_)))),
            "{flying}: {turn:?}"
        );
        assert_eq!(link.links(), 0, "a failed session drops its link");
    }
}

/// A websocket error event and a `response.failed` lifecycle event are
/// classified by their code, like the same envelope on the SSE stream.
#[test]
fn websocket_failures_with_a_transient_code_are_retryable() {
    let payload = json!({ "type": "error", "error": { "code": "server_error" } });
    let Ok((ResponsesWebSocketEvent::Error(error), Err(err))) =
        parse_server_event(&payload.to_string())
    else {
        panic!("an error event parses as one and fails the reply")
    };
    assert_eq!(error.error.code.as_deref(), Some("server_error"));
    assert_eq!(err.provider_response_status(), None);
    assert_eq!(err.provider_response_json().expect("JSON"), Some(payload));
    assert!(err.is_retryable(), "{err}");
    assert_eq!(err.report().code.as_deref(), Some("server_error"));

    let payload = json!({
        "type": "response.failed",
        "response": {
            "status": "failed",
            "error": { "code": "rate_limit_exceeded", "message": "slow down" }
        }
    });
    let Ok((ResponsesWebSocketEvent::Response { kind, response }, Err(err))) =
        parse_server_event(&payload.to_string())
    else {
        panic!("a failed lifecycle event parses as one and fails the reply")
    };
    assert_eq!(kind, "response.failed");
    assert_eq!(err.provider_response_status(), None);
    assert_eq!(err.provider_response_json().expect("JSON"), Some(response));
    assert!(err.is_retryable(), "{err}");
    assert_eq!(err.report().code.as_deref(), Some("rate_limit_exceeded"));
}

/// A session from the default builder fails a turn that sends no event for
/// the driver's idle timeout, as a streamed reply does, rather than waiting
/// indefinitely.
#[test]
fn the_default_builder_times_event_waits_as_the_driver_does() {
    let builder = ResponsesWebSocketSessionBuilder::new(test_wire("https://api.openai.com/v1"));
    assert_eq!(
        builder.event_timeout,
        Some(crate::driver::STREAM_IDLE_TIMEOUT)
    );
}

/// A backend that records the handshake it was asked to open and refuses it.
#[derive(Clone, Default)]
struct RecordingBackend(std::sync::Arc<std::sync::Mutex<Option<HeaderMap>>>);

impl WebSocketClientExt for RecordingBackend {
    async fn connect(
        &self,
        request: http_client::Request<NoBody>,
        _options: ConnectOptions,
    ) -> Result<WebSocket, http_client::Error> {
        *self.0.lock().expect("not poisoned") = Some(request.headers().clone());
        Err(rejection(401, None, None, &[]))
    }
}

/// A builder's cache key is the session identity its handshake carries, as
/// a completion's cache key is on HTTP, so reconnects share one session.
#[tokio::test]
async fn the_handshake_session_id_is_the_cache_key() {
    let wire =
        OpenAIConfig::with_key(&crate::providers::chatgpt::DIALECT, "tok").responses("gpt-5.4");
    let backend = RecordingBackend::default();
    let _refused = ResponsesWebSocketSessionBuilder::new(wire)
        .cache_key("agent-1")
        .connect_with(&backend)
        .await;
    let headers = backend
        .0
        .lock()
        .expect("not poisoned")
        .take()
        .expect("a handshake");
    assert_eq!(
        headers.get("session-id").and_then(|v| v.to_str().ok()),
        Some("agent-1")
    );
}

/// A caller's session on a memory link, timed by `clock`.
fn caller(clock: &Manual) -> (ResponsesWebSocketSession<Manual>, Memory<ResponsesSocket>) {
    let (link, wire) = (Memory::default(), test_wire("wss://api.openai.com/v1"));
    let session = ResponsesWebSocketSession::from_opened(wire, link.folded(), None, clock.clone());
    (session, link)
}

fn prompt(text: &str) -> crate::completion::CompletionRequest {
    crate::completion::CompletionRequest::new(text)
}

/// The shell's limit for a frame holds for a create, and refusing one ends the session.
#[tokio::test]
async fn a_create_over_four_mebibytes_is_refused_before_the_socket_sees_it() {
    let (mut session, link) = caller(&Manual::default());
    let refused = session.send(prompt(&"x".repeat(4 << 20))).await;
    assert!(
        matches!(
            refused,
            Err(ProviderError::Link(crate::error::LinkError::Full { .. }))
        ),
        "{refused:?}"
    );
    assert!(link.script().sent.is_empty());
    assert!(session.send(prompt("next")).await.is_err());
}

/// A send polls the session once: it reads what the socket holds, and a
/// create the socket never takes is stuck after ten seconds with no event timeout.
#[tokio::test]
async fn a_send_reads_what_is_there_and_a_create_never_taken_is_stuck() {
    use futures::FutureExt as _;
    let clock = Manual::default();
    let (mut session, link) = caller(&clock);
    let done = |id: &str| {
        let done = lifecycle("response.completed", id, "completed");
        Recv::Frame(Sole, done.to_string())
    };
    // The first poll of a link reads its opening.
    session.send(prompt("one")).await.expect("queued");
    link.script().inbound.push_back(done("resp_one"));
    session.next_event().await.expect("the terminal event");
    link.script().inbound.push_back(done("resp_early"));
    session.send(prompt("two")).await.expect("queued");
    assert_eq!(session.previous_response_id(), Some("resp_early"));

    let (mut session, link) = caller(&clock);
    link.script().blocked.push(Sole);
    session
        .send(prompt("one"))
        .await
        .expect("queued, not written");
    assert!(link.script().sent.is_empty());
    clock.advance(Duration::from_secs(10));
    let stuck = session.next_event().now_or_never();
    assert!(
        matches!(
            stuck,
            Some(Err(ProviderError::Link(
                crate::error::LinkError::Stuck { .. }
            )))
        ),
        "{stuck:?}"
    );
}

/// A close takes the session with it: dropped while it waits, it is not resumed.
#[tokio::test]
async fn a_close_dropped_while_it_waits_ends_the_session() {
    let (mut session, _link) = caller(&Manual::default());
    assert!(futures::poll!(std::pin::pin!(session.close())).is_pending());
    assert!(session.close().await.is_ok());
    assert!(session.send(prompt("after")).await.is_err());
}

/// A backend whose clone shares nothing with it.
#[derive(Default)]
struct Unshared(RecordingBackend);

impl Clone for Unshared {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl WebSocketClientExt for Unshared {
    async fn connect(
        &self,
        request: http_client::Request<NoBody>,
        options: ConnectOptions,
    ) -> Result<WebSocket, http_client::Error> {
        self.0.connect(request, options).await
    }
}

#[tokio::test]
async fn the_dial_is_made_on_the_backend_it_was_given() {
    let backend = Unshared::default();
    let builder = ResponsesWebSocketSessionBuilder::new(test_wire("wss://api.openai.com/v1"));
    let _refused = builder.connect_with(&backend).await;
    assert!(backend.0.0.lock().expect("not poisoned").is_some());
}

/// A socket that fails after the upgrade with a reply its backend preserved:
/// on a read, on a write, or on this side's close frame.
#[tokio::test]
async fn an_error_after_the_upgrade_keeps_the_providers_request_id() {
    use futures::StreamExt;
    let refusal = || rejection(503, Some("req_test"), Some("{}"), &[]);
    for failing in ["read", "write", "close"] {
        let sink = futures::sink::unfold((), move |(), frame| async move {
            match (failing, frame) {
                ("write", _) | ("close", crate::ws_client::Frame::Close(_)) => Err(refusal()),
                _ => Ok(()),
            }
        });
        let frames = futures::stream::iter((failing == "read").then(|| Err(refusal())));
        let socket = WebSocket {
            status: StatusCode::SWITCHING_PROTOCOLS,
            headers: HeaderMap::new(),
            sink: Box::pin(sink),
            stream: Box::pin(frames.chain(futures::stream::pending())),
        };
        let (wire, opened) = (
            test_wire("wss://api.openai.com/v1"),
            crate::link::socket::opened(socket),
        );
        let mut session =
            ResponsesWebSocketSession::from_opened(wire, opened, None, Manual::default());
        let request = crate::completion::CompletionRequest::new("hello");
        let failed = match failing {
            "close" => session.close().await.expect_err("the close fails"),
            _ => session
                .completion(request)
                .await
                .expect_err("the turn fails"),
        };
        assert_eq!(
            failed.provider_request_id(),
            Some("req_test"),
            "{failing}: {failed}"
        );
    }
}

/// The span each event was logged under, by the event's message.
#[derive(Clone, Default)]
struct EventSpans(std::sync::Arc<std::sync::Mutex<Vec<(String, Option<&'static str>)>>>);

impl<S> tracing_subscriber::Layer<S> for EventSpans
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    fn on_event(&self, event: &tracing::Event<'_>, ctx: tracing_subscriber::layer::Context<'_, S>) {
        struct Message(String);
        impl tracing::field::Visit for Message {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.0 = format!("{value:?}");
                }
            }
        }
        let mut message = Message(String::new());
        event.record(&mut message);
        let span = ctx.event_span(event).map(|span| span.name());
        crate::lock(&self.0).push((message.0, span));
    }
}

const UNMODELED: &str = "skipping unmodeled wire payload";

/// What `run` logged, and the span of each report of an unmodeled payload.
/// It runs twice, so a callsite another test disabled is live for the second.
fn logged(run: impl AsyncFn()) -> (crate::test_utils::TraceCapture, Vec<Option<&'static str>>) {
    use tracing_subscriber::layer::SubscriberExt as _;
    let _isolation = crate::test_utils::scoped_tracing_subscriber_guard_blocking();
    let (capture, spans) = (
        crate::test_utils::TraceCapture::default(),
        EventSpans::default(),
    );
    let subscriber = tracing_subscriber::registry()
        .with(capture.clone())
        .with(spans.clone());
    tracing::subscriber::with_default(subscriber, || {
        futures::executor::block_on(run());
        tracing::callsite::rebuild_interest_cache();
        capture.clear();
        crate::lock(&spans.0).clear();
        futures::executor::block_on(run());
    });
    let unmodeled = crate::lock(&spans.0)
        .iter()
        .filter(|(message, _)| message == UNMODELED)
        .map(|(_, span)| *span)
        .collect();
    (capture, unmodeled)
}

/// One turn whose second event is of a kind the wire does not model, read
/// to its end by `read`, with what was logged and under which span.
fn logged_by(
    read: impl AsyncFn(&mut ResponsesWebSocketSession<Manual>),
) -> (crate::test_utils::TraceCapture, Vec<Option<&'static str>>) {
    logged(async || {
        let (mut session, link) = caller(&Manual::default());
        session.send(prompt("ping")).await.expect("queued");
        for event in [
            lifecycle("response.created", "resp_1", "in_progress"),
            json!({"type": "response.brand_new", "sequence_number": 1}),
            lifecycle("response.completed", "resp_1", "completed"),
        ] {
            let frame = Recv::Frame(Sole, event.to_string());
            link.script().inbound.push_back(frame);
        }
        read(&mut session).await;
    })
}

/// The headers of an upgrade that names its request, in the case a server writes.
fn handshake_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        http::HeaderName::from_bytes(b"X-Request-Id").expect("header name should be valid"),
        http::HeaderValue::from_static("req_handshake"),
    );
    headers
}

/// A caller's session on a memory link whose upgrade named its request.
fn named_caller() -> (ResponsesWebSocketSession<Manual>, Memory<ResponsesSocket>) {
    let (link, wire) = (Memory::default(), test_wire("wss://api.openai.com/v1"));
    let opened = link
        .folded()
        .with_http(StatusCode::SWITCHING_PROTOCOLS, handshake_headers());
    let session = ResponsesWebSocketSession::from_opened(wire, opened, None, Manual::default());
    (session, link)
}

/// A turn read by hand logs what its reply noted, as the reply's fold
/// does, when the terminal event's reply is let go of.
#[test]
fn a_turn_read_by_hand_logs_what_its_reply_noted() {
    let (capture, unmodeled) = logged_by(async |session| {
        for _ in 0..3 {
            session.next_event().await.expect("an event");
        }
    });
    let warnings = capture.warnings();
    assert_eq!(unmodeled.len(), 1, "{warnings:?}");
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains(UNMODELED) && warning.contains("response.brand_new")),
        "{warnings:?}"
    );
}

/// A turn's reply is decoded and logged under the turn's own span, whether
/// the reply is folded or read by hand.
#[test]
fn a_turns_reply_is_logged_under_the_turns_span() {
    let folded = logged_by(async |session| {
        let (_, reply) = session.ended().await.expect("the turn ends");
        reply.response().expect("the turn folds");
    });
    let by_hand = logged_by(async |session| {
        for _ in 0..3 {
            session.next_event().await.expect("an event");
        }
    });
    for (capture, unmodeled) in [folded, by_hand] {
        let turn = capture.spans().into_iter().next().expect("the turn's span");
        assert_eq!(unmodeled, [Some(turn.name)], "{:?}", capture.warnings());
    }
}

/// Every turn's reply carries the request id the handshake gave, stated
/// by the transport or in the upgrade's headers, and records it on its span.
#[test]
fn a_turns_reply_carries_the_handshakes_request_id() {
    let headers = handshake_headers();
    let openings: [fn(Opened<String, String>, HeaderMap) -> Opened<String, String>; 2] = [
        |opened, _| opened.with_request_id(Some("req_handshake".to_owned())),
        |opened, headers| opened.with_http(StatusCode::SWITCHING_PROTOCOLS, headers),
    ];
    for open in openings {
        let link = Memory::default();
        let machine = ResponsesTurns::new(test_wire("wss://api.openai.com/v1"), None);
        let opened = open(link.folded(), headers.clone());
        let capture = crate::test_utils::TraceCapture::default();
        let _isolation = crate::test_utils::scoped_tracing_subscriber_guard_blocking();
        let _default = tracing::subscriber::set_default(capture.subscriber());
        let mut session = LinkSession::from_opened(machine, opened);
        let clock = Manual::default();
        assert!(poll(&mut session, &clock).is_ready());
        for id in ["resp_1", "resp_2"] {
            assert!(ask(&mut session, Duration::ZERO, "ping").is_ok());
            let done = lifecycle("response.completed", id, "completed");
            read(&mut session, &link, &clock, [done]);
            let reply = std::iter::from_fn(|| session.event()).find_map(|told| told.reply);
            let response = reply.expect("the turn ended").response();
            assert_eq!(
                response
                    .expect("the turn folds")
                    .provider_request_id
                    .as_deref(),
                Some("req_handshake"),
                "{id}"
            );
        }
        let recorded = capture.values_of(crate::telemetry::PROVIDER_REQUEST_ID_FIELD);
        assert_eq!(recorded, [json!("req_handshake"), json!("req_handshake")]);
    }
    // A caller's session reads its opening after its first create is in flight.
    let capture = crate::test_utils::TraceCapture::default();
    let _isolation = crate::test_utils::scoped_tracing_subscriber_guard_blocking();
    let _default = tracing::subscriber::set_default(capture.subscriber());
    let (mut session, link) = named_caller();
    for id in ["resp_1", "resp_2"] {
        let done = lifecycle("response.completed", id, "completed");
        let frame = Recv::Frame(Sole, done.to_string());
        link.script().inbound.push_back(frame);
        let response = futures::executor::block_on(session.completion(prompt("ping")));
        assert_eq!(
            response
                .expect("the turn folds")
                .provider_request_id
                .as_deref(),
            Some("req_handshake"),
            "{id}"
        );
    }
    let recorded = capture.values_of(crate::telemetry::PROVIDER_REQUEST_ID_FIELD);
    assert_eq!(recorded, [json!("req_handshake"), json!("req_handshake")]);
}

/// One turn on a named socket that fails after an event the wire does not
/// model, read to its end by `read`, and a second turn that completes.
/// Returns what `read` gave on each run, having checked that the note was
/// logged once under the failed turn's span and both spans name the request.
fn failed_turn(
    read: impl AsyncFn(&mut ResponsesWebSocketSession<Manual>) -> Option<ProviderError>,
) -> Vec<Option<ProviderError>> {
    let errors = std::sync::Mutex::new(Vec::new());
    let (capture, unmodeled) = logged(async || {
        let (mut session, link) = named_caller();
        let mut failed = lifecycle("response.failed", "resp_1", "failed");
        failed["response"]["error"] = json!({"code": "server_error", "message": "it broke"});
        for event in [
            lifecycle("response.created", "resp_1", "in_progress"),
            json!({"type": "response.brand_new", "sequence_number": 1}),
            failed,
        ] {
            let frame = Recv::Frame(Sole, event.to_string());
            link.script().inbound.push_back(frame);
        }
        let error = read(&mut session).await;
        crate::lock(&errors).push(error);
        let done = lifecycle("response.completed", "resp_2", "completed");
        let frame = Recv::Frame(Sole, done.to_string());
        link.script().inbound.push_back(frame);
        let next = session.completion(prompt("again")).await;
        let next = next.expect("the next turn folds");
        assert_eq!(next.provider_request_id.as_deref(), Some("req_handshake"));
    });
    let turn = capture.spans().into_iter().next().expect("the turn's span");
    let warnings = capture.warnings();
    assert_eq!(unmodeled, [Some(turn.name)], "{warnings:?}");
    let reports = warnings
        .iter()
        .filter(|warning| warning.contains(UNMODELED));
    assert_eq!(reports.count(), 1, "{warnings:?}");
    let recorded = capture.values_of(crate::telemetry::PROVIDER_REQUEST_ID_FIELD);
    assert_eq!(recorded, [json!("req_handshake"), json!("req_handshake")]);
    errors.into_inner().expect("not poisoned")
}

/// A turn that fails after its reply noted an unmodeled event logs the note
/// once under its span, however it is read, and its error carries the
/// handshake's request id. The session takes the next turn.
#[test]
fn a_failed_turn_logs_what_its_reply_noted_and_keeps_the_handshakes_request_id() {
    let by_hand = failed_turn(async |session| {
        session.send(prompt("ping")).await.expect("queued");
        for _ in 0..3 {
            session.next_event().await.expect("an event");
        }
        None
    });
    assert_eq!(by_hand.len(), 2);
    let ended = failed_turn(async |session| {
        session.send(prompt("ping")).await.expect("queued");
        let (_, reply) = session.ended().await.expect("the turn ends");
        reply.response().err()
    });
    let completion = failed_turn(async |session| session.completion(prompt("ping")).await.err());
    for error in ended.into_iter().chain(completion) {
        let error = error.expect("the turn failed");
        assert_eq!(error.report().code.as_deref(), Some("server_error"));
        assert_eq!(error.provider_request_id(), Some("req_handshake"));
    }
}

#[test]
fn a_later_provider_error_cannot_replace_the_decoder_failure_or_its_request_id() {
    let mut machine = ResponsesTurns::new(test_wire("wss://api.openai.com/v1"), None);
    machine.request_id = Some("req_handshake".to_owned());
    let create = machine.create(prompt("ping"), Default::default());
    let command = Input::Command(ResponsesAsk::Create(create.expect("create")));
    let turn = machine.step(Duration::ZERO, command, &mut Tx::default());
    assert!(turn.is_ok());
    let (reply, _) = machine.flight.as_mut().expect("in flight");
    let first = json!({"error": {"code": "first"}});
    let frame = WireEvent::Known(ResponsesEvent::Failure(first.to_string()));
    assert!(!reply.feed(Ok(frame)));
    let last = json!({"type": "error", "error": {"code": "last"}});
    let (event, frame) = parse_server_event(&last.to_string()).expect("terminal");
    let reply = machine
        .advance(Duration::ZERO, &event, frame)
        .expect("reply");
    let error = reply.response().expect_err("decoder failed");
    assert_eq!(error.provider_response_json().expect("JSON"), Some(first));
    assert_eq!(error.provider_request_id(), Some("req_handshake"));
}

/// A request id an error states itself is kept over the handshake's, when
/// the error fails the turn and when the handshake's id arrives later.
#[test]
fn an_error_that_names_its_request_keeps_that_name() {
    let wire = test_wire("wss://api.openai.com/v1");
    let mut machine = ResponsesTurns::new(wire, None);
    let create = machine.create(prompt("ping"), Default::default());
    let create = create.expect("no turn is in flight");
    let command = Input::Command(ResponsesAsk::Create(create));
    let turn = machine.step(Duration::ZERO, command, &mut Tx::default());
    assert!(turn.is_ok());
    let (mut flight, _) = machine.flight.expect("the turn is in flight");
    let handshake = "req_handshake".to_owned();
    flight.identify(Some(&handshake));
    let own = ProviderError::from_provider_body("{}".to_owned())
        .with_provider_request_id(Some("req_own".to_owned()));
    assert!(!flight.feed(Err(own)));
    flight.identify(Some(&handshake));
    let error = flight.folding.err().expect("the turn failed");
    assert_eq!(error.provider_request_id(), Some("req_own"));
}
