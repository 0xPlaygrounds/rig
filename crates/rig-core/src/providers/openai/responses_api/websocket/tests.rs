use super::*;
use crate::completion::CompletionRequest;
use crate::http_client::{HeaderMap, StatusCode};
use crate::kit::{Manual, Memory};
use crate::link::{Close, Recv};
use crate::providers::openai::OpenAIConfig;
use crate::providers::openai::tests::support::{output_message, sample_response};
use crate::ws_client::WebSocket;
use serde_json::json;

fn test_wire(base_url: &str) -> Responses {
    OpenAIConfig::new("test-key")
        .with_base_url(base_url)
        .responses("gpt-5.4")
}

fn prompt(text: &str) -> CompletionRequest {
    CompletionRequest::new(text)
}

fn rejection(status: u16, request_id: Option<&str>, body: Option<&str>) -> http_client::Error {
    let mut headers = HeaderMap::new();
    if let Some(request_id) = request_id {
        headers.insert("x-request-id", request_id.parse().expect("header value"));
    }
    http_client::Error::non_success_with_details(
        StatusCode::from_u16(status).expect("status"),
        headers,
        body.unwrap_or_default().to_string(),
    )
}

fn lifecycle(kind: &str, id: &str, status: &str) -> Value {
    let mut response = sample_response(status);
    response["id"] = json!(id);
    json!({"type": kind, "response": response})
}

fn push_event(link: &Memory<ResponsesSocket>, event: &Value) {
    link.script()
        .inbound
        .push_back(Recv::Frame(Sole, event.to_string()));
}

struct TurnBench {
    session: LinkSession<ResponsesTurns>,
    link: Memory<ResponsesSocket>,
    clock: Manual,
}

impl TurnBench {
    fn open(event_timeout: Option<Duration>) -> Self {
        let link = Memory::default();
        let machine = ResponsesTurns::new(test_wire("wss://api.openai.com/v1"), event_timeout);
        let mut bench = Self {
            session: LinkSession::from_opened(machine, link.folded()),
            link,
            clock: Manual::default(),
        };
        assert!(bench.poll().is_ready());
        bench
    }

    fn poll(&mut self) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        self.session.poll_turn(&mut cx, &self.clock)
    }

    fn ask(&mut self, text: &str) -> Result<ControlFlow<()>, ProviderError> {
        let create = self
            .session
            .machine()
            .create(prompt(text), Default::default())?;
        self.session
            .command(self.clock.now(), ResponsesAsk::Create(create))
    }

    fn read(&mut self, events: impl IntoIterator<Item = Value>) {
        for event in events {
            push_event(&self.link, &event);
            let turn = self.poll();
            assert!(
                matches!(turn, Poll::Ready(Ok(ControlFlow::Continue(())))),
                "{event}: {turn:?}"
            );
        }
    }

    fn sent(&self) -> Vec<Value> {
        self.link
            .script()
            .sent
            .iter()
            .map(|(_, frame)| serde_json::from_str(frame).expect("json"))
            .collect()
    }

    fn drain(&mut self) -> Vec<<ResponsesTurns as Machine>::Event> {
        std::iter::from_fn(|| self.session.event()).collect()
    }
}

#[test]
fn upgrade_rejections_warmup_and_event_parsing() {
    for status in [200u16, 302, 400, 401, 403, 404, 429, 500, 503] {
        let error = ProviderError::from_transport_error(rejection(status, None, Some("{}")));
        assert_eq!(
            error.provider_response_status(),
            Some(StatusCode::from_u16(status).expect("status"))
        );
    }

    assert_eq!(
        serde_json::to_value(ResponsesWebSocketCreateOptions::warmup()).expect("serialize"),
        json!({"generate": false})
    );

    let scheme_err =
        websocket_request(&test_wire("ftp://api.openai.com/v1"), None).expect_err("ftp refused");
    assert!(scheme_err.to_string().contains("ftp"));
    let scheme_err = ProviderError::from(scheme_err);
    assert!(matches!(scheme_err, ProviderError::Request(_)) && !scheme_err.is_retryable());

    let metadata = json!({"type": "response.metadata", "metadata": {"trace": 1}});
    let (event, _) = parse_server_event(&metadata.to_string()).expect("metadata event");
    assert!(!event.is_terminal());
    assert!(matches!(event, ResponsesWebSocketEvent::Item(frame) if frame == metadata));

    let done_payload =
        json!({"type": "response.done", "response": {"id": "resp_done_1", "status": "completed"}});
    let (event, frame) = parse_server_event(&done_payload.to_string()).expect("done event");
    assert!(matches!(
        frame,
        Ok(WireEvent::Known(ResponsesEvent::Whole(body))) if body == done_payload["response"]
    ));
    assert!(matches!(event, ResponsesWebSocketEvent::Done(_)));
    assert_eq!(event.response_id(), Some("resp_done_1"));
    assert!(event.is_terminal());
    let roundtrip = serde_json::from_value::<ResponsesWebSocketDoneEvent>(done_payload.clone())
        .ok()
        .and_then(|done| serde_json::to_value(done).ok());
    assert_eq!(roundtrip, Some(done_payload));

    for bad in [
        json!({"type": "error", "response": {}}),
        json!({"response": {}}),
    ] {
        assert!(serde_json::from_value::<ResponsesWebSocketDoneEvent>(bad).is_err());
    }
    for bad in [
        json!({"type": "response.done", "error": {}}),
        json!({"error": {}}),
    ] {
        assert!(serde_json::from_value::<ResponsesWebSocketErrorEvent>(bad).is_err());
    }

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
        assert!(
            matches!(parse_server_event(payload), Err(ProviderError::Json(_))),
            "{payload}"
        );
    }

    let (sparse, frame) = parse_server_event(r#"{"type":"response.completed"}"#).expect("sparse");
    assert!(frame.is_ok() && sparse.is_terminal() && sparse.response_id().is_none());

    let builder = ResponsesWebSocketSessionBuilder::new(test_wire("https://api.openai.com/v1"));
    assert_eq!(
        builder.event_timeout,
        Some(crate::driver::STREAM_IDLE_TIMEOUT)
    );
}

#[test]
fn error_events_and_terminal_failures_preserve_payload_and_retryability() {
    let mut extra = Map::new();
    extra.insert("type".to_string(), json!("invalid_request_error"));
    let event = ResponsesWebSocketErrorEvent {
        kind: ResponsesWebSocketErrorEventKind::Error,
        error: ResponsesWebSocketErrorPayload {
            code: Some("rate_limit_exceeded".to_string()),
            message: Some("slow down".to_string()),
            extra,
        },
    };
    let err = provider_error_from_event(&event);
    assert_eq!(err.provider_response_status(), None);
    let body = err
        .provider_response_json()
        .expect("json")
        .expect("present");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["code"], "rate_limit_exceeded");
    assert_eq!(body["error"]["message"], "slow down");
    assert_eq!(body["error"]["type"], "invalid_request_error");

    assert!(terminal_response_result(&sample_response("completed")).is_ok());

    let diag = terminal_response_result(&sample_response("failed")).expect_err("failed");
    assert_eq!(diag.provider_response_body(), None);
    assert!(diag.to_string().contains("failed response"));

    let mut with_err = sample_response("failed");
    with_err["error"] =
        json!({"code": "server_error", "message": "the model failed to generate a response"});
    let err = terminal_response_result(&with_err).expect_err("failed");
    assert_eq!(err.provider_response_status(), None);
    let body = err
        .provider_response_json()
        .expect("json")
        .expect("present");
    assert_eq!(body["error"]["code"], "server_error");
    assert_eq!(
        body["error"]["message"],
        "the model failed to generate a response"
    );

    let err_payload = json!({"type": "error", "error": {"code": "server_error"}});
    let Ok((ResponsesWebSocketEvent::Error(parsed), Err(err))) =
        parse_server_event(&err_payload.to_string())
    else {
        panic!("expected error event failure");
    };
    assert_eq!(parsed.error.code.as_deref(), Some("server_error"));
    assert_eq!(err.provider_response_status(), None);
    assert_eq!(
        err.provider_response_json().expect("json"),
        Some(err_payload)
    );
    assert!(err.is_retryable());
    assert_eq!(err.report().code.as_deref(), Some("server_error"));

    let failed_payload = json!({
        "type": "response.failed",
        "response": {
            "status": "failed",
            "error": {"code": "rate_limit_exceeded", "message": "slow down"}
        }
    });
    let Ok((ResponsesWebSocketEvent::Response { kind, response }, Err(err))) =
        parse_server_event(&failed_payload.to_string())
    else {
        panic!("expected failed lifecycle error");
    };
    assert_eq!(kind, "response.failed");
    assert_eq!(err.provider_response_status(), None);
    assert_eq!(err.provider_response_json().expect("json"), Some(response));
    assert!(err.is_retryable());
    assert_eq!(err.report().code.as_deref(), Some("rate_limit_exceeded"));
}

#[test]
fn in_flight_exclusivity_chaining_and_warmup_fields() {
    let mut bench = TurnBench::open(None);
    let second = bench
        .session
        .machine()
        .create(prompt("early"), Default::default())
        .expect("early create");
    assert!(bench.ask("first").is_ok());
    bench.read([
        lifecycle("response.created", "resp_1", "in_progress"),
        lifecycle("response.in_progress", "resp_1", "in_progress"),
        json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "item_id": "msg_1", "delta": "po"}),
        json!({"type": "response.some_future_event"}),
    ]);
    assert!(bench.session.machine().in_flight());
    let refused = bench
        .session
        .machine()
        .create(prompt("x"), Default::default());
    assert!(refused.is_err_and(|e| e.to_string().contains("already in flight")));
    assert_eq!(bench.sent().len(), 1);

    let turn = bench
        .session
        .command(bench.clock.now(), ResponsesAsk::Create(second));
    assert!(turn.is_err_and(|e| e.to_string().contains("already in flight")));
    assert!(bench.poll().is_ready());
    assert_eq!(bench.sent().len(), 1);

    let mut bench = TurnBench::open(None);
    assert!(bench.ask("first").is_ok());
    bench.read([lifecycle("response.completed", "resp_1", "completed")]);
    assert!(!bench.session.machine().in_flight());
    assert!(bench.ask("second").is_ok());
    bench.read([lifecycle("response.created", "resp_2", "in_progress")]);
    let sent = bench.sent();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[1].get("previous_response_id"), Some(&json!("resp_1")));

    let mut bench = TurnBench::open(None);
    assert!(bench.ask("first").is_ok());
    let completed = lifecycle("response.completed", "resp_1", "completed");
    bench.read([completed.clone()]);
    for (params, chained) in [
        (json!({"previous_response_id": "own", "user": "u"}), "own"),
        (json!({"previous_response_id": null}), "resp_1"),
        (Value::Null, "resp_1"),
    ] {
        let create = bench
            .session
            .machine()
            .create(
                prompt("next").additional_params(params.clone()),
                ResponsesWebSocketCreateOptions::warmup(),
            )
            .expect("create");
        assert!(
            bench
                .session
                .command(bench.clock.now(), ResponsesAsk::Create(create))
                .is_ok()
        );
        bench.read([completed.clone()]);
        let sent = bench.sent().pop().expect("a create");
        assert_eq!(
            ["generate", "previous_response_id", "user"].map(|k| sent.get(k)),
            [
                Some(&json!(false)),
                Some(&json!(chained)),
                params.get("user")
            ]
        );
    }

    let mut bench = TurnBench::open(None);
    assert!(bench.ask("first").is_ok());
    assert!(bench.poll().is_pending());
    let sent = bench.sent().pop().expect("a create");
    assert_eq!(
        sent.get("generate").or(sent.get("previous_response_id")),
        None
    );

    let bench = TurnBench::open(None);
    let payload = |r| {
        bench
            .session
            .machine()
            .create(r, Default::default())
            .map(|c| c.payload)
            .ok()
    };
    assert_eq!(
        payload(prompt("x").additional_params(json!({}))),
        payload(prompt("x"))
    );
}

#[test]
fn each_terminal_event_ends_the_turn_and_decides_the_chain() {
    let done = |status: &str| json!({"type": "response.done", "response": {"id": "resp_2", "status": status}});
    for (terminal, chained) in [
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
        (
            json!({"type": "response.done", "response": {"status": "completed"}}),
            None,
        ),
        (
            json!({"type": "response.done", "response": {"id": "resp_2"}}),
            Some("resp_2"),
        ),
        (done("cancelled"), None),
    ] {
        let mut bench = TurnBench::open(None);
        assert!(bench.ask("first").is_ok());
        bench.read([lifecycle("response.completed", "resp_1", "completed")]);
        assert!(bench.ask("second").is_ok());
        bench.read([
            json!({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}}),
        ]);
        assert!(bench.session.machine().in_flight(), "{terminal}");
        bench.read([terminal.clone()]);
        assert!(!bench.session.machine().in_flight(), "{terminal}");
        assert_eq!(
            bench.session.machine().previous_response_id(),
            chained,
            "{terminal}"
        );
        let told = bench.drain();
        let replies = told.iter().filter(|t| t.reply.is_some()).count();
        assert_eq!((told.len(), replies), (2, 2), "{terminal}");
    }
}

#[test]
fn trailing_done_filtering_and_rejected_or_bodyless_terminals() {
    let done = json!({"type": "response.done", "response": {"status": "completed"}});
    let completed = json!({"type": "response.completed", "response": {"status": "completed"}});
    let created = json!({"type": "response.created", "response": {"status": "in_progress"}});
    for first in [completed.clone(), done.clone()] {
        let mut bench = TurnBench::open(None);
        assert!(bench.ask("first").is_ok());
        bench.read([first]);
        assert!(bench.ask("second").is_ok());
        bench.read([created.clone(), done.clone()]);
        assert!(!bench.session.machine().in_flight());
        assert_eq!(
            bench
                .drain()
                .into_iter()
                .filter(|t| t.reply.is_some())
                .count(),
            2
        );
        bench.read([done.clone()]);
        assert!(bench.session.event().is_some_and(|t| t.reply.is_none()));
    }

    let mut bench = TurnBench::open(None);
    assert!(bench.ask("first").is_ok());
    bench.read([completed]);
    assert!(bench.ask("second").is_ok());
    bench.read([done]);
    assert!(bench.session.machine().in_flight());

    let mut bench = TurnBench::open(None);
    assert!(bench.ask("first").is_ok());
    bench.read([lifecycle("response.completed", "resp_1", "completed")]);
    assert!(bench.ask("second").is_ok());
    bench.read([
        created,
        json!({"type": "response.done", "response": {"id": "resp_1"}}),
    ]);
    assert!(bench.session.machine().in_flight());

    for status in ["failed", "cancelled"] {
        let mut bench = TurnBench::open(None);
        for (id, stated) in [("prior", "completed"), ("bad", status)] {
            assert!(bench.ask(id).is_ok());
            bench.read([lifecycle("response.completed", id, stated)]);
            let told = bench.session.event().expect("terminal");
            assert_eq!(told.event.response_id(), Some(id));
            assert_eq!(told.reply.expect("reply").response().is_err(), id == "bad");
        }
        assert_eq!(bench.session.machine().previous_response_id(), None);
        assert!(bench.ask("next").is_ok());
        bench.read([lifecycle("response.done", "bad", status)]);
        assert!(bench.session.event().is_none() && bench.session.machine().in_flight());
        assert!(
            bench
                .sent()
                .get(2)
                .expect("next")
                .get("previous_response_id")
                .is_none()
        );
    }

    let mut bench = TurnBench::open(None);
    assert!(bench.ask("ping").is_ok());
    bench.read([
        json!({"type": "response.done", "response": {"type": "keepalive", "id": "not_a_response"}}),
    ]);
    let result = bench
        .session
        .event()
        .expect("terminal")
        .reply
        .expect("reply")
        .response();
    assert!(matches!(result, Err(ProviderError::Truncated)));
    assert_eq!(bench.session.machine().previous_response_id(), None);

    for missing in [Value::Null, json!(false), json!([])] {
        let mut bench = TurnBench::open(None);
        let unknown = json!({"type": "response.future", "private": [1, {"value": "secret"}]});
        assert!(bench.ask("ping").is_ok());
        bench.read([
            unknown.clone(),
            json!({"type": "response.done", "response": missing}),
        ]);
        let ResponsesWebSocketEvent::Unknown(value) = bench.session.event().expect("unknown").event
        else {
            panic!("unmodeled frame");
        };
        assert_eq!(value.value(), &unknown);
        assert!(!format!("{value:?}").contains("secret"));
        let told = bench.session.event().expect("terminal");
        assert!(matches!(told.event, ResponsesWebSocketEvent::Done(_)));
        let err = told.reply.expect("reply").response().expect_err("no body");
        assert!(err.to_string().contains("before a terminal response body"));
        assert_eq!(err.provider_response_body(), None);
        assert!(bench.ask("again").is_ok());
    }
}

#[test]
fn timeout_close_invalid_frame_and_turn_failure_lifecycle() {
    let idle = Duration::from_secs(5);
    let mut bench = TurnBench::open(Some(idle));
    assert_eq!(bench.session.machine().deadline(), None);
    bench.clock.set(Duration::from_secs(1));
    assert!(bench.ask("first").is_ok());
    assert_eq!(
        bench.session.machine().deadline(),
        Some(Duration::from_secs(6))
    );
    bench.clock.set(Duration::from_secs(4));
    bench.read([lifecycle("response.created", "resp_1", "in_progress")]);
    assert_eq!(
        bench.session.machine().deadline(),
        Some(Duration::from_secs(9))
    );
    bench.clock.set(Duration::from_secs(8));
    assert!(bench.poll().is_pending());
    bench.clock.set(Duration::from_secs(9));
    assert!(
        matches!(bench.poll(), Poll::Ready(Err(ProviderError::Stalled(after))) if after == idle)
    );
    assert_eq!(bench.link.links(), 0);

    let mut bench = TurnBench::open(Some(idle));
    assert!(bench.ask("first").is_ok());
    bench.read([lifecycle("response.completed", "resp_1", "completed")]);
    assert_eq!(bench.session.machine().deadline(), None);
    bench.clock.set(Duration::from_secs(10));
    assert!(bench.ask("second").is_ok());
    bench.clock.set(Duration::from_secs(12));
    bench.read([
        json!({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}}),
    ]);
    assert_eq!(
        bench.session.machine().deadline(),
        Some(Duration::from_secs(15))
    );

    for (close, reason) in [
        (
            Some(Close::new(1011, "server restarting")),
            "server restarting",
        ),
        (None, "without a close reason"),
    ] {
        let mut bench = TurnBench::open(None);
        assert!(bench.ask("first").is_ok());
        bench
            .link
            .script()
            .inbound
            .push_back(Recv::Closed(close.clone()));
        assert!(matches!(bench.poll(), Poll::Ready(Err(e)) if e.to_string().contains(reason)));

        let mut bench = TurnBench::open(None);
        bench.link.script().inbound.push_back(Recv::Closed(close));
        assert!(matches!(
            bench.poll(),
            Poll::Ready(Ok(ControlFlow::Break(())))
        ));
    }

    for flying in [true, false] {
        let mut bench = TurnBench::open(None);
        assert!(!flying || bench.ask("ping").is_ok());
        bench
            .link
            .script()
            .inbound
            .push_back(Recv::Frame(Sole, "upstream timed out".to_owned()));
        assert!(matches!(
            bench.poll(),
            Poll::Ready(Err(ProviderError::Json(_)))
        ));
        assert_eq!(bench.link.links(), 0);
    }

    let mut failed = lifecycle("response.failed", "resp_1", "failed");
    failed["response"]["error"] = json!({"code": "rate_limit_exceeded", "message": "slow down"});
    for (failure, code) in [
        (
            json!({"type": "error", "error": {"code": "server_error"}}),
            "server_error",
        ),
        (failed, "rate_limit_exceeded"),
    ] {
        let mut bench = TurnBench::open(None);
        assert!(bench.ask("ping").is_ok());
        bench.read([
            lifecycle("response.created", "resp_1", "in_progress"),
            failure,
        ]);
        let reply = bench.drain().into_iter().find_map(|t| t.reply);
        let err = reply.expect("ended").response().expect_err("failed");
        assert_eq!(err.report().code.as_deref(), Some(code));
        assert!(bench.ask("again").is_ok());
    }
}

#[test]
fn turn_rebuilds_raw_response_and_preserves_incomplete_terminals() {
    let mut bench = TurnBench::open(None);
    let item = output_message("msg_1", "pong");
    assert!(bench.ask("ping").is_ok());
    bench.read([
        json!({"type": "response.created", "response": sample_response("in_progress")}),
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "id": "msg_1", "role": "assistant", "content": []}}),
        json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "item_id": "msg_1", "delta": "pong"}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
        json!({"type": "response.completed", "response": sample_response("completed")}),
    ]);
    let told = bench.drain();
    assert_eq!(told.len(), 5);
    let response = told
        .into_iter()
        .find_map(|t| t.reply)
        .expect("terminal reply")
        .response()
        .expect("folds");
    let mut expected = sample_response("completed");
    expected["output"] = json!([item]);
    assert_eq!(response.raw, expected);

    for (kind, stated) in [
        ("response.incomplete", "completed"),
        ("response.completed", "incomplete"),
        ("response.done", "incomplete"),
    ] {
        let mut bench = TurnBench::open(None);
        let mut body = sample_response(stated);
        body["incomplete_details"] = json!({"reason": "max_output_tokens"});
        let event = json!({"type": kind, "response": body, "beside": {"extra": true}});
        assert!(bench.ask("ping").is_ok());
        bench.read([event.clone()]);
        let told = bench.session.event().expect("terminal");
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
            _ => panic!("expected terminal response"),
        }
        assert_eq!(
            bench.session.machine().previous_response_id(),
            Some("resp_123")
        );
        let reply = told
            .reply
            .expect("reply")
            .response()
            .expect("partial reply");
        body["status"] = json!("incomplete");
        assert_eq!(reply.raw, body);
        assert_eq!(
            reply.usage.total_tokens,
            body["usage"]["total_tokens"].as_u64()
        );
        assert_eq!(reply.stop(), crate::message::StopReason::Length);
    }
}

#[derive(Clone, Default)]
struct RecordingBackend(std::sync::Arc<std::sync::Mutex<Option<HeaderMap>>>);

impl WebSocketClientExt for RecordingBackend {
    async fn connect(
        &self,
        request: http_client::Request<NoBody>,
        _options: ConnectOptions,
    ) -> Result<WebSocket, http_client::Error> {
        *self.0.lock().expect("not poisoned") = Some(request.headers().clone());
        Err(rejection(401, None, None))
    }
}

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

fn caller(clock: &Manual) -> (ResponsesWebSocketSession<Manual>, Memory<ResponsesSocket>) {
    let (link, wire) = (Memory::default(), test_wire("wss://api.openai.com/v1"));
    (
        ResponsesWebSocketSession::from_opened(wire, link.folded(), None, clock.clone()),
        link,
    )
}

fn handshake_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        http::HeaderName::from_bytes(b"X-Request-Id").expect("header name"),
        http::HeaderValue::from_static("req_handshake"),
    );
    headers
}

fn named_caller() -> (ResponsesWebSocketSession<Manual>, Memory<ResponsesSocket>) {
    let (link, wire) = (Memory::default(), test_wire("wss://api.openai.com/v1"));
    let opened = link
        .folded()
        .with_http(StatusCode::SWITCHING_PROTOCOLS, handshake_headers());
    (
        ResponsesWebSocketSession::from_opened(wire, opened, None, Manual::default()),
        link,
    )
}

#[tokio::test]
async fn handshake_headers_dial_backend_and_session_limits() {
    use futures::FutureExt as _;
    let wire =
        OpenAIConfig::with_key(&crate::providers::chatgpt::DIALECT, "tok").responses("gpt-5.4");
    let backend = RecordingBackend::default();
    let _ = ResponsesWebSocketSessionBuilder::new(wire)
        .cache_key("agent-1")
        .connect_with(&backend)
        .await;
    let headers = backend.0.lock().expect("lock").take().expect("handshake");
    assert_eq!(
        headers.get("session-id").and_then(|v| v.to_str().ok()),
        Some("agent-1")
    );

    let unshared = Unshared::default();
    let _ = ResponsesWebSocketSessionBuilder::new(test_wire("wss://api.openai.com/v1"))
        .connect_with(&unshared)
        .await;
    assert!(unshared.0.0.lock().expect("lock").is_some());

    let (mut session, link) = caller(&Manual::default());
    let oversized = session.send(prompt(&"x".repeat(4 << 20))).await;
    assert!(matches!(
        oversized,
        Err(ProviderError::Link(crate::error::LinkError::Full { .. }))
    ));
    assert!(link.script().sent.is_empty());
    assert!(session.send(prompt("next")).await.is_err());

    let clock = Manual::default();
    let (mut session, link) = caller(&clock);
    session.send(prompt("one")).await.expect("queued");
    push_event(
        &link,
        &lifecycle("response.completed", "resp_one", "completed"),
    );
    session.next_event().await.expect("terminal");
    push_event(
        &link,
        &lifecycle("response.completed", "resp_early", "completed"),
    );
    session.send(prompt("two")).await.expect("queued");
    assert_eq!(session.previous_response_id(), Some("resp_early"));

    let (mut session, link) = caller(&clock);
    link.script().blocked.push(Sole);
    session.send(prompt("one")).await.expect("queued");
    assert!(link.script().sent.is_empty());
    clock.advance(Duration::from_secs(10));
    assert!(matches!(
        session.next_event().now_or_never(),
        Some(Err(ProviderError::Link(
            crate::error::LinkError::Stuck { .. }
        )))
    ));

    let (mut session, _link) = caller(&Manual::default());
    assert!(futures::poll!(std::pin::pin!(session.close())).is_pending());
    assert!(session.close().await.is_ok());
    assert!(session.send(prompt("after")).await.is_err());
}

#[tokio::test]
async fn an_error_after_the_upgrade_keeps_the_providers_request_id() {
    use futures::StreamExt;
    let refusal = || rejection(503, Some("req_test"), Some("{}"));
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
        let mut session = ResponsesWebSocketSession::from_opened(
            test_wire("wss://api.openai.com/v1"),
            crate::link::socket::opened(socket),
            None,
            Manual::default(),
        );
        let failed = match failing {
            "close" => session.close().await.expect_err("close fails"),
            _ => session
                .completion(prompt("hello"))
                .await
                .expect_err("turn fails"),
        };
        assert_eq!(failed.provider_request_id(), Some("req_test"), "{failing}");
    }
}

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
        crate::lock(&self.0).push((message.0, ctx.event_span(event).map(|s| s.name())));
    }
}

const UNMODELED: &str = "skipping unmodeled wire payload";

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
        .filter(|(msg, _)| msg == UNMODELED)
        .map(|(_, span)| *span)
        .collect();
    (capture, unmodeled)
}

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
            push_event(&link, &event);
        }
        read(&mut session).await;
    })
}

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
            push_event(&link, &event);
        }
        let err = read(&mut session).await;
        crate::lock(&errors).push(err);
        push_event(
            &link,
            &lifecycle("response.completed", "resp_2", "completed"),
        );
        let next = session.completion(prompt("again")).await.expect("folds");
        assert_eq!(next.provider_request_id.as_deref(), Some("req_handshake"));
    });
    let turn = capture.spans().into_iter().next().expect("span");
    let warnings = capture.warnings();
    assert_eq!(unmodeled, [Some(turn.name)], "{warnings:?}");
    assert_eq!(warnings.iter().filter(|w| w.contains(UNMODELED)).count(), 1);
    assert_eq!(
        capture.values_of(crate::telemetry::PROVIDER_REQUEST_ID_FIELD),
        [json!("req_handshake"), json!("req_handshake")]
    );
    errors.into_inner().expect("not poisoned")
}

#[test]
fn turn_logging_spans_and_handshake_request_id_propagation() {
    let (capture, unmodeled) = logged_by(async |session| {
        for _ in 0..3 {
            session.next_event().await.expect("event");
        }
    });
    let warnings = capture.warnings();
    assert_eq!(unmodeled.len(), 1, "{warnings:?}");
    assert!(
        warnings
            .iter()
            .any(|w| w.contains(UNMODELED) && w.contains("response.brand_new"))
    );

    let folded = logged_by(async |session| {
        let (_, reply) = session.ended().await.expect("ends");
        reply.response().expect("folds");
    });
    let turn = folded.0.spans().into_iter().next().expect("span");
    assert_eq!(folded.1, [Some(turn.name)]);
    let turn_hand = capture.spans().into_iter().next().expect("span");
    assert_eq!(unmodeled, [Some(turn_hand.name)]);

    let headers = handshake_headers();
    let openings: [fn(Opened<String, String>, HeaderMap) -> Opened<String, String>; 2] = [
        |opened, _| opened.with_request_id(Some("req_handshake".to_owned())),
        |opened, headers| opened.with_http(StatusCode::SWITCHING_PROTOCOLS, headers),
    ];
    for open in openings {
        let link = Memory::default();
        let opened = open(link.folded(), headers.clone());
        let capture = crate::test_utils::TraceCapture::default();
        let _isolation = crate::test_utils::scoped_tracing_subscriber_guard_blocking();
        let _default = tracing::subscriber::set_default(capture.subscriber());
        let mut bench = TurnBench {
            session: LinkSession::from_opened(
                ResponsesTurns::new(test_wire("wss://api.openai.com/v1"), None),
                opened,
            ),
            link,
            clock: Manual::default(),
        };
        assert!(bench.poll().is_ready());
        for id in ["resp_1", "resp_2"] {
            assert!(bench.ask("ping").is_ok());
            bench.read([lifecycle("response.completed", id, "completed")]);
            let reply = bench
                .drain()
                .into_iter()
                .find_map(|t| t.reply)
                .expect("reply");
            assert_eq!(
                reply
                    .response()
                    .expect("folds")
                    .provider_request_id
                    .as_deref(),
                Some("req_handshake")
            );
        }
        assert_eq!(
            capture.values_of(crate::telemetry::PROVIDER_REQUEST_ID_FIELD),
            [json!("req_handshake"), json!("req_handshake")]
        );
    }

    {
        let capture = crate::test_utils::TraceCapture::default();
        let _isolation = crate::test_utils::scoped_tracing_subscriber_guard_blocking();
        let _default = tracing::subscriber::set_default(capture.subscriber());
        let (mut session, link) = named_caller();
        for id in ["resp_1", "resp_2"] {
            push_event(&link, &lifecycle("response.completed", id, "completed"));
            let response =
                futures::executor::block_on(session.completion(prompt("ping"))).expect("folds");
            assert_eq!(
                response.provider_request_id.as_deref(),
                Some("req_handshake")
            );
        }
        assert_eq!(
            capture.values_of(crate::telemetry::PROVIDER_REQUEST_ID_FIELD),
            [json!("req_handshake"), json!("req_handshake")]
        );
    }

    let by_hand = failed_turn(async |session| {
        session.send(prompt("ping")).await.expect("queued");
        for _ in 0..3 {
            session.next_event().await.expect("event");
        }
        None
    });
    assert_eq!(by_hand.len(), 2);
    let ended = failed_turn(async |session| {
        session.send(prompt("ping")).await.expect("queued");
        session.ended().await.expect("ends").1.response().err()
    });
    let completion = failed_turn(async |session| session.completion(prompt("ping")).await.err());
    for err in ended.into_iter().chain(completion) {
        let err = err.expect("failed");
        assert_eq!(err.report().code.as_deref(), Some("server_error"));
        assert_eq!(err.provider_request_id(), Some("req_handshake"));
    }
}

#[test]
fn decoder_failure_and_error_request_id_precedence() {
    let mut machine = ResponsesTurns::new(test_wire("wss://api.openai.com/v1"), None);
    machine.request_id = Some("req_handshake".to_owned());
    let create = machine
        .create(prompt("ping"), Default::default())
        .expect("create");
    assert!(
        machine
            .step(
                Duration::ZERO,
                Input::Command(ResponsesAsk::Create(create)),
                &mut Tx::default()
            )
            .is_ok()
    );
    let (reply, _) = machine.flight.as_mut().expect("in flight");
    let first = json!({"error": {"code": "first"}});
    assert!(!reply.feed(Ok(WireEvent::Known(ResponsesEvent::Failure(
        first.to_string()
    )))));
    let (event, frame) =
        parse_server_event(r#"{"type":"error","error":{"code":"last"}}"#).expect("terminal");
    let err = machine
        .advance(Duration::ZERO, &event, frame)
        .expect("reply")
        .response()
        .expect_err("decoder failed");
    assert_eq!(err.provider_response_json().expect("json"), Some(first));
    assert_eq!(err.provider_request_id(), Some("req_handshake"));

    let mut machine = ResponsesTurns::new(test_wire("wss://api.openai.com/v1"), None);
    let create = machine
        .create(prompt("ping"), Default::default())
        .expect("create");
    assert!(
        machine
            .step(
                Duration::ZERO,
                Input::Command(ResponsesAsk::Create(create)),
                &mut Tx::default()
            )
            .is_ok()
    );
    let (mut flight, _) = machine.flight.expect("in flight");
    let handshake = "req_handshake".to_owned();
    flight.identify(Some(&handshake));
    let own = ProviderError::from_provider_body("{}".to_owned())
        .with_provider_request_id(Some("req_own".to_owned()));
    assert!(!flight.feed(Err(own)));
    flight.identify(Some(&handshake));
    assert_eq!(
        flight.folding.err().expect("failed").provider_request_id(),
        Some("req_own")
    );
}
