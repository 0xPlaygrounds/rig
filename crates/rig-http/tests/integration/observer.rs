//! Proof `P-X1` (transport layer): scoped `observing`, `Observed<T>` over HTTP
//! and WebSocket, task isolation, dropped-stream `Interrupted`, and zero
//! header/key exposure.

use rig_http::wasm_compat::WasmBoxedStream;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::{SinkExt as _, StreamExt as _};
use http::{Request, Response, StatusCode};
use rig_http::http_client::{Error, HttpClientExt, NoBody, RequestBody};
use rig_http::observer::{AttemptMeta, CallId, Observation, Observed, Observer, observing};
use rig_http::ws_client::{CloseFrame, ConnectOptions, Frame, WebSocket, WebSocketClientExt};

#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    Request {
        call: CallId,
        attempt: u32,
        body: Vec<u8>,
    },
    Status {
        call: CallId,
        attempt: u32,
        status: u16,
    },
    Chunk {
        call: CallId,
        attempt: u32,
        bytes: Vec<u8>,
    },
    Completed {
        call: CallId,
        attempt: u32,
    },
    Interrupted {
        call: CallId,
        attempt: u32,
    },
}

#[derive(Default)]
struct MemoryObserver {
    events: Mutex<Vec<Event>>,
}

impl MemoryObserver {
    fn snapshot(&self) -> Vec<Event> {
        self.events.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl Observer for MemoryObserver {
    fn observe(&self, event: Observation<'_>) {
        let ev = match event {
            Observation::Request {
                call,
                attempt,
                body,
            } => Event::Request {
                call,
                attempt,
                body: body.to_vec(),
            },
            Observation::Status {
                call,
                attempt,
                status,
            } => Event::Status {
                call,
                attempt,
                status,
            },
            Observation::Chunk {
                call,
                attempt,
                bytes,
            } => Event::Chunk {
                call,
                attempt,
                bytes: bytes.to_vec(),
            },
            Observation::Completed { call, attempt } => Event::Completed { call, attempt },
            Observation::Interrupted { call, attempt } => Event::Interrupted { call, attempt },
        };
        if let Ok(mut g) = self.events.lock() {
            g.push(ev);
        }
    }
}

#[derive(Clone)]
struct StubHttp {
    status: StatusCode,
    chunks: Vec<Bytes>,
}

impl HttpClientExt for StubHttp {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + Send
    + 'static {
        let status = self.status;
        let chunks = self.chunks.clone();
        async move {
            let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                Box::pin(futures::stream::iter(chunks.into_iter().map(Ok)));
            let resp = Response::builder()
                .status(status)
                .header("x-secret-response-header", "RESP_SECRET_CANARY")
                .body(stream)?;
            Ok(resp)
        }
    }
}

#[derive(Clone)]
struct StubWs {
    close_code: Option<u16>,
}

impl WebSocketClientExt for StubWs {
    fn connect(
        &self,
        _request: Request<NoBody>,
        _options: ConnectOptions,
    ) -> impl std::future::Future<Output = Result<WebSocket, Error>> + Send {
        let close_code = self.close_code;
        async move {
            let up = futures::sink::drain().sink_map_err(|never| match never {});
            let mut frames = vec![Ok(Frame::Text("hello".into()))];
            if let Some(code) = close_code {
                frames.push(Ok(Frame::Close(Some(CloseFrame {
                    code,
                    reason: String::new(),
                }))));
            }
            Ok(WebSocket {
                status: StatusCode::SWITCHING_PROTOCOLS,
                headers: http::HeaderMap::new(),
                sink: Box::pin(up),
                stream: Box::pin(futures::stream::iter(frames)),
            })
        }
    }
}

#[tokio::test]
async fn observed_http_tracks_lifecycle_isolation_interruption_and_hides_headers() {
    let client = Observed::new(StubHttp {
        status: StatusCode::OK,
        chunks: vec![Bytes::from_static(b"part1-"), Bytes::from_static(b"part2")],
    });
    const SECRET: &str = "Bearer sk-observer-canary-987654";

    let build_req = |body: &'static [u8], meta: Option<AttemptMeta>| {
        let mut req = Request::post("https://example.com/v1/responses?api_key=QUERY_CANARY")
            .header("authorization", SECRET)
            .body(RequestBody::Bytes(Bytes::from_static(body)))
            .ok();
        if let (Some(req), Some(meta)) = (req.as_mut(), meta) {
            req.extensions_mut().insert(meta);
        }
        req
    };

    // 1. Outside any `observing` scope, nothing is observed.
    let obs_outer = Arc::new(MemoryObserver::default());
    if let Some(req) = build_req(b"unscoped", None)
        && let Ok(resp) = client.send(req).await
    {
        let _ = rig_http::http_client::read_all(resp.into_body()).await;
    }
    assert!(obs_outer.snapshot().is_empty());

    // 2. Inside `observing`, full Request -> Status -> Chunk* -> Completed sequence is recorded,
    //    spawned task with its own scope stays isolated, and a dropped stream records Interrupted.
    let obs_spawned = Arc::new(MemoryObserver::default());
    let client_for_spawn = client.clone();
    let obs_spawned_ref = Arc::clone(&obs_spawned);
    let call_meta = AttemptMeta {
        call: CallId::next(),
        attempt: 2,
    };

    observing(Arc::clone(&obs_outer) as Arc<dyn Observer>, async move {
        if let Some(req) = build_req(b"outer-body", Some(call_meta))
            && let Ok(resp) = client.send(req).await
        {
            let _ = rig_http::http_client::read_all(resp.into_body()).await;
        }

        // Spawned task with its own observer must NOT leak into obs_outer.
        let handle = tokio::spawn(observing(
            Arc::clone(&obs_spawned_ref) as Arc<dyn Observer>,
            async move {
                if let Some(req) = build_req(b"spawned-body", None)
                    && let Ok(resp) = client_for_spawn.send(req).await
                {
                    let _ = rig_http::http_client::read_all(resp.into_body()).await;
                }
            },
        ));
        let _ = handle.await;

        // Drop a streamed response half-way -> Interrupted.
        if let Some(req) = build_req(b"dropped-body", None)
            && let Ok(resp) = client.send(req).await
        {
            let mut body = resp.into_body();
            let _ = body.next().await;
            drop(body);
        }
    })
    .await;

    let outer = obs_outer.snapshot();
    let spawned = obs_spawned.snapshot();

    // Zero header/query/key leaks anywhere (inspect raw UTF-8/byte payloads directly).
    for ev in outer.iter().chain(spawned.iter()) {
        let bytes = match ev {
            Event::Request { body, .. } => body.as_slice(),
            Event::Chunk { bytes, .. } => bytes.as_slice(),
            Event::Status { .. } | Event::Completed { .. } | Event::Interrupted { .. } => &[],
        };
        let as_str = String::from_utf8_lossy(bytes);
        assert!(!as_str.contains("sk-observer-canary"));
        assert!(!as_str.contains("QUERY_CANARY"));
        assert!(!as_str.contains("RESP_SECRET_CANARY"));
    }

    // Exactly one terminal event for each observed call.
    let terminal_count = |events: &[Event], target: CallId| {
        events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    Event::Completed { call, .. } | Event::Interrupted { call, .. } if *call == target
                )
            })
            .count()
    };
    assert_eq!(terminal_count(&outer, call_meta.call), 1);

    // Pre-poll dropped send emits nothing.
    let obs_prepoll = Arc::new(MemoryObserver::default());
    let client_prepoll = Observed::new(StubHttp {
        status: StatusCode::OK,
        chunks: vec![Bytes::from_static(b"never")],
    });
    if let Some(req) = build_req(b"never-sent", None) {
        let fut = observing(
            Arc::clone(&obs_prepoll) as Arc<dyn Observer>,
            client_prepoll.send(req),
        );
        drop(fut);
    }
    assert!(obs_prepoll.snapshot().is_empty());

    // Interleaved single-thread `observing` scopes stay isolated across yield points.
    let obs_a = Arc::new(MemoryObserver::default());
    let obs_b = Arc::new(MemoryObserver::default());
    let client_a = Observed::new(StubHttp {
        status: StatusCode::OK,
        chunks: vec![Bytes::from_static(b"a-chunk")],
    });
    let client_b = Observed::new(StubHttp {
        status: StatusCode::OK,
        chunks: vec![Bytes::from_static(b"b-chunk")],
    });
    let fut_a = observing(Arc::clone(&obs_a) as Arc<dyn Observer>, async move {
        tokio::task::yield_now().await;
        if let Some(req) = build_req(b"body-a", None)
            && let Ok(resp) = client_a.send(req).await
        {
            let _ = rig_http::http_client::read_all(resp.into_body()).await;
        }
    });
    let fut_b = observing(Arc::clone(&obs_b) as Arc<dyn Observer>, async move {
        tokio::task::yield_now().await;
        if let Some(req) = build_req(b"body-b", None)
            && let Ok(resp) = client_b.send(req).await
        {
            let _ = rig_http::http_client::read_all(resp.into_body()).await;
        }
    });
    let _ = futures::future::join(fut_a, fut_b).await;
    assert!(
        obs_a
            .snapshot()
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"body-a"))
    );
    assert!(
        !obs_a
            .snapshot()
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"body-b"))
    );
    assert!(
        obs_b
            .snapshot()
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"body-b"))
    );
    assert!(
        !obs_b
            .snapshot()
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"body-a"))
    );

    // Spawned observer saw ONLY spawned-body and completed cleanly.
    assert!(
        spawned
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"spawned-body"))
    );
    assert!(
        !spawned
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"outer-body"))
    );
    assert!(spawned.iter().any(|e| matches!(e, Event::Completed { .. })));

    // Outer observer saw outer-body (with call_meta attempt=2 -> Completed) and dropped-body (-> Interrupted).
    assert!(
        !outer
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"spawned-body"))
    );
    assert!(outer.iter().any(|e| matches!(
        e,
        Event::Request { call, attempt, body }
            if *call == call_meta.call && *attempt == 2 && body == b"outer-body"
    )));
    assert!(outer.iter().any(|e| matches!(
        e,
        Event::Completed { call, attempt } if *call == call_meta.call && *attempt == 2
    )));
    assert!(outer.iter().any(|e| matches!(
        e,
        Event::Interrupted { call, .. } if *call != call_meta.call
    )));
}

#[tokio::test]
async fn observed_websocket_interrupts_only_when_the_last_half_is_dropped() {
    let obs = Arc::new(MemoryObserver::default());
    let client = Observed::new(StubWs {
        close_code: Some(1000),
    });
    let connection = observing(
        Arc::clone(&obs) as Arc<dyn Observer>,
        client.connect(Request::new(NoBody), ConnectOptions::new()),
    )
    .await;
    if let Ok(mut ws) = connection {
        // Local close is not a received Close. The stream is still live.
        assert!(ws.sink.close().await.is_ok());
        drop(ws.sink);
        assert!(matches!(ws.stream.next().await, Some(Ok(Frame::Text(_)))));
        assert_eq!(obs.snapshot().len(), 3);
        drop(ws.stream);
    }
    let events = obs.snapshot();
    assert_eq!(events.len(), 4);
    assert!(matches!(events.last(), Some(Event::Interrupted { .. })));
}

#[tokio::test]
async fn observed_websocket_tracks_frames_clean_close_and_unexpected_eof() {
    let obs_clean = Arc::new(MemoryObserver::default());
    let ws_clean = Observed::new(StubWs {
        close_code: Some(1000),
    });
    observing(Arc::clone(&obs_clean) as Arc<dyn Observer>, async move {
        if let Ok(req) = Request::get("wss://example.com/v1/live")
            .header("authorization", "Bearer WS_SECRET")
            .body(NoBody)
            && let Ok(mut ws) = ws_clean.connect(req, ConnectOptions::new()).await
        {
            let _ = ws.sink.send(Frame::Text("ping-text".into())).await;
            while ws.stream.next().await.is_some() {}
            // Sending on the sink after the stream terminated must NOT emit
            // post-terminal Request events.
            let _ = ws.sink.send(Frame::Text("after-close".into())).await;
        }
    })
    .await;
    let events = obs_clean.snapshot();
    for ev in &events {
        let bytes = match ev {
            Event::Request { body, .. } => body.as_slice(),
            Event::Chunk { bytes, .. } => bytes.as_slice(),
            _ => &[],
        };
        assert!(!String::from_utf8_lossy(bytes).contains("WS_SECRET"));
    }
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Status { status: 101, .. }))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"ping-text"))
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::Request { body, .. } if body == b"after-close"))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Chunk { bytes, .. } if bytes == b"hello"))
    );
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Completed { .. } | Event::Interrupted { .. }))
            .count(),
        1
    );
    assert!(events.iter().any(|e| matches!(e, Event::Completed { .. })));

    // Abnormal Close frame (1011) records Interrupted, not Completed.
    let obs_abnormal = Arc::new(MemoryObserver::default());
    let ws_abnormal = Observed::new(StubWs {
        close_code: Some(1011),
    });
    observing(Arc::clone(&obs_abnormal) as Arc<dyn Observer>, async move {
        if let Ok(req) = Request::get("wss://example.com/v1/live").body(NoBody)
            && let Ok(mut ws) = ws_abnormal.connect(req, ConnectOptions::new()).await
        {
            while ws.stream.next().await.is_some() {}
        }
    })
    .await;
    let abnormal = obs_abnormal.snapshot();
    assert!(
        abnormal
            .iter()
            .any(|e| matches!(e, Event::Interrupted { .. }))
    );
    assert!(
        !abnormal
            .iter()
            .any(|e| matches!(e, Event::Completed { .. }))
    );

    // Unexpected EOF without Close frame records Interrupted.
    let obs_eof = Arc::new(MemoryObserver::default());
    let ws_eof = Observed::new(StubWs { close_code: None });
    observing(Arc::clone(&obs_eof) as Arc<dyn Observer>, async move {
        if let Ok(req) = Request::get("wss://example.com/v1/live").body(NoBody)
            && let Ok(mut ws) = ws_eof.connect(req, ConnectOptions::new()).await
        {
            while ws.stream.next().await.is_some() {}
        }
    })
    .await;
    assert!(
        obs_eof
            .snapshot()
            .iter()
            .any(|e| matches!(e, Event::Interrupted { .. }))
    );
}
