//! Proof `P-X1` (transport layer): scoped `observing`, `Observed<T>` over HTTP
//! and WebSocket, task isolation, dropped-stream `Interrupted`, and zero
//! header/key exposure.

use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::{SinkExt as _, StreamExt as _};
use http::{Request, Response, StatusCode};
use rig_http::http_client::{BoxedStream, HttpClientExt, NoBody, RequestBody, Result};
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
    ) -> impl std::future::Future<Output = Result<Response<BoxedStream>>> + Send + 'static {
        let status = self.status;
        let chunks = self.chunks.clone();
        async move {
            let stream: BoxedStream = Box::pin(futures::stream::iter(chunks.into_iter().map(Ok)));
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
    clean_close: bool,
}

impl WebSocketClientExt for StubWs {
    fn connect(
        &self,
        _request: Request<NoBody>,
        _options: ConnectOptions,
    ) -> impl std::future::Future<Output = Result<WebSocket>> + Send {
        let clean_close = self.clean_close;
        async move {
            let up = futures::sink::drain().sink_map_err(|never| match never {});
            let mut frames = vec![Ok(Frame::Text("hello".into()))];
            if clean_close {
                frames.push(Ok(Frame::Close(Some(CloseFrame {
                    code: 1000,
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

    // Zero header/query/key leaks anywhere.
    for ev in outer.iter().chain(spawned.iter()) {
        let rendered = format!("{ev:?}");
        assert!(!rendered.contains("sk-observer-canary"));
        assert!(!rendered.contains("QUERY_CANARY"));
        assert!(!rendered.contains("RESP_SECRET_CANARY"));
    }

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
async fn observed_websocket_tracks_frames_clean_close_and_unexpected_eof() {
    let obs_clean = Arc::new(MemoryObserver::default());
    let ws_clean = Observed::new(StubWs { clean_close: true });
    observing(Arc::clone(&obs_clean) as Arc<dyn Observer>, async move {
        if let Ok(req) = Request::get("wss://example.com/v1/live")
            .header("authorization", "Bearer WS_SECRET")
            .body(NoBody)
            && let Ok(mut ws) = ws_clean.connect(req, ConnectOptions::new()).await
        {
            let _ = ws.sink.send(Frame::Text("ping-text".into())).await;
            while ws.stream.next().await.is_some() {}
        }
    })
    .await;
    let events = obs_clean.snapshot();
    assert!(
        !events
            .iter()
            .any(|e| format!("{e:?}").contains("WS_SECRET"))
    );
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
        events
            .iter()
            .any(|e| matches!(e, Event::Chunk { bytes, .. } if bytes == b"hello"))
    );
    assert!(events.iter().any(|e| matches!(e, Event::Completed { .. })));

    // Unexpected EOF without Close frame records Interrupted.
    let obs_eof = Arc::new(MemoryObserver::default());
    let ws_eof = Observed::new(StubWs { clean_close: false });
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
