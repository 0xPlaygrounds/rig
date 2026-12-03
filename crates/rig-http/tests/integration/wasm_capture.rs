//! In-memory HTTP capture consumer exercising `DynHttpClient` across unary
//! lazy bodies and streaming byte chunks.
//!
//! Native targets execute the consumer in a `#[tokio::test]` against a `Send`
//! (`Arc<Mutex>`) client. Browser wasm compiles the same generic consumer
//! against a local-only (`Rc`/`Cell`/`RefCell`) client (compile-checked only;
//! the workspace has no wasm test runner).

use bytes::Bytes;
use futures::StreamExt;
use rig_http::http_client::{DynHttpClient, HttpClientExt, Request, Result};

trait CaptureClient: HttpClientExt + Clone + 'static {
    fn requests(&self) -> Vec<Bytes>;
    fn body_polls(&self) -> usize;
    fn chunk_polls(&self) -> usize;
}

/// Observable outcome of running the shared capture consumer against a client.
#[derive(Debug, PartialEq, Eq)]
pub struct CaptureOutcome {
    /// Request bodies captured in send order.
    pub requests: Vec<Bytes>,
    /// Unary body polls observed before awaiting the response body.
    pub body_polls_before_await: usize,
    /// Unary body polls observed after awaiting the response body.
    pub body_polls_after_await: usize,
    /// Unary response body returned when awaited.
    pub body: Bytes,
    /// Stream chunk polls observed before pulling from the response stream.
    pub chunk_polls_before_await: usize,
    /// Streamed chunks received in order.
    pub chunks: Vec<Bytes>,
}

async fn exercise_capture<C: CaptureClient>(cap: C) -> Result<CaptureOutcome> {
    let client = DynHttpClient::new(cap.clone());

    let res = client
        .send(Request::new(Bytes::from_static(b"req-u")))
        .await?;
    let body_polls_before_await = cap.body_polls();
    let body = res.into_body().await?;
    let body_polls_after_await = cap.body_polls();

    let mut stream = client
        .send_streaming(Request::new(Bytes::from_static(b"req-s")))
        .await?
        .into_body();
    let chunk_polls_before_await = cap.chunk_polls();

    let mut chunks = Vec::new();
    while let Some(chunk) = stream.next().await {
        chunks.push(chunk?);
    }

    Ok(CaptureOutcome {
        requests: cap.requests(),
        body_polls_before_await,
        body_polls_after_await,
        body,
        chunk_polls_before_await,
        chunks,
    })
}

#[cfg(not(target_family = "wasm"))]
mod native {
    use std::{
        sync::{Arc, Mutex, MutexGuard},
        task::Poll,
    };

    use bytes::Bytes;
    use rig_http::{
        http_client::{Error, HttpClientExt, MultipartForm, Request, Response, Result},
        wasm_compat::{WasmBoxedFuture, WasmBoxedStream},
    };

    use super::{CaptureClient, CaptureOutcome, exercise_capture};

    #[derive(Default)]
    struct State {
        requests: Vec<Bytes>,
        body_polls: usize,
        chunk_polls: usize,
    }

    #[derive(Clone, Default)]
    struct NativeCapture {
        state: Arc<Mutex<State>>,
    }

    impl NativeCapture {
        fn lock(&self) -> MutexGuard<'_, State> {
            self.state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }
    }

    impl CaptureClient for NativeCapture {
        fn requests(&self) -> Vec<Bytes> {
            self.lock().requests.clone()
        }

        fn body_polls(&self) -> usize {
            self.lock().body_polls
        }

        fn chunk_polls(&self) -> usize {
            self.lock().chunk_polls
        }
    }

    impl HttpClientExt for NativeCapture {
        fn send(
            &self,
            req: Request<Bytes>,
        ) -> impl Future<Output = Result<Response<WasmBoxedFuture<'static, Result<Bytes>>>>>
        + Send
        + 'static {
            self.lock().requests.push(req.into_body());
            let state = Arc::clone(&self.state);
            async move {
                std::future::ready(()).await;
                let body: WasmBoxedFuture<'static, Result<Bytes>> = Box::pin(async move {
                    std::future::ready(()).await;
                    state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .body_polls += 1;
                    Ok(Bytes::from_static(b"lazy"))
                });
                Ok(Response::new(body))
            }
        }

        fn send_multipart(
            &self,
            _: Request<MultipartForm>,
        ) -> impl Future<Output = Result<Response<WasmBoxedFuture<'static, Result<Bytes>>>>>
        + Send
        + 'static {
            std::future::ready(Err(Error::StreamEnded))
        }

        fn send_streaming(
            &self,
            req: Request<Bytes>,
        ) -> impl Future<Output = Result<Response<WasmBoxedStream<'static, Result<Bytes>>>>> + Send
        {
            self.lock().requests.push(req.into_body());
            let state = Arc::clone(&self.state);
            async move {
                std::future::ready(()).await;
                let mut items = [b"a".as_slice(), b"b", b"c"].into_iter();
                let stream: WasmBoxedStream<'static, Result<Bytes>> =
                    Box::pin(futures::stream::poll_fn(move |_| {
                        state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .chunk_polls += 1;
                        Poll::Ready(items.next().map(|chunk| Ok(Bytes::from_static(chunk))))
                    }));
                Ok(Response::new(stream))
            }
        }
    }

    #[tokio::test]
    async fn capture_keeps_body_lazy_and_chunks_in_order() {
        assert_eq!(
            exercise_capture(NativeCapture::default())
                .await
                .map_err(|err| err.to_string()),
            Ok(CaptureOutcome {
                requests: vec![Bytes::from_static(b"req-u"), Bytes::from_static(b"req-s")],
                body_polls_before_await: 0,
                body_polls_after_await: 1,
                body: Bytes::from_static(b"lazy"),
                chunk_polls_before_await: 0,
                chunks: vec![
                    Bytes::from_static(b"a"),
                    Bytes::from_static(b"b"),
                    Bytes::from_static(b"c"),
                ],
            }),
        );
    }
}

#[cfg(target_family = "wasm")]
pub mod wasm {
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
        task::Poll,
    };

    use bytes::Bytes;
    use rig_http::{
        http_client::{Error, HttpClientExt, MultipartForm, Request, Response, Result},
        wasm_compat::{WasmBoxedFuture, WasmBoxedStream},
    };

    use super::{CaptureClient, CaptureOutcome, exercise_capture};

    #[derive(Clone, Default)]
    struct LocalCapture {
        requests: Rc<RefCell<Vec<Bytes>>>,
        body_polls: Rc<Cell<usize>>,
        chunk_polls: Rc<Cell<usize>>,
    }

    impl CaptureClient for LocalCapture {
        fn requests(&self) -> Vec<Bytes> {
            self.requests.borrow().clone()
        }

        fn body_polls(&self) -> usize {
            self.body_polls.get()
        }

        fn chunk_polls(&self) -> usize {
            self.chunk_polls.get()
        }
    }

    impl HttpClientExt for LocalCapture {
        fn send(
            &self,
            req: Request<Bytes>,
        ) -> impl Future<Output = Result<Response<WasmBoxedFuture<'static, Result<Bytes>>>>> + 'static
        {
            self.requests.borrow_mut().push(req.into_body());
            let polls = Rc::clone(&self.body_polls);
            async move {
                std::future::ready(()).await;
                let body: WasmBoxedFuture<'static, Result<Bytes>> = Box::pin(async move {
                    std::future::ready(()).await;
                    polls.set(polls.get() + 1);
                    Ok(Bytes::from_static(b"lazy"))
                });
                Ok(Response::new(body))
            }
        }

        fn send_multipart(
            &self,
            _: Request<MultipartForm>,
        ) -> impl Future<Output = Result<Response<WasmBoxedFuture<'static, Result<Bytes>>>>> + 'static
        {
            std::future::ready(Err(Error::StreamEnded))
        }

        fn send_streaming(
            &self,
            req: Request<Bytes>,
        ) -> impl Future<Output = Result<Response<WasmBoxedStream<'static, Result<Bytes>>>>>
        {
            self.requests.borrow_mut().push(req.into_body());
            let polls = Rc::clone(&self.chunk_polls);
            async move {
                std::future::ready(()).await;
                let mut items = [b"a".as_slice(), b"b", b"c"].into_iter();
                let stream: WasmBoxedStream<'static, Result<Bytes>> =
                    Box::pin(futures::stream::poll_fn(move |_| {
                        polls.set(polls.get() + 1);
                        Poll::Ready(items.next().map(|chunk| Ok(Bytes::from_static(chunk))))
                    }));
                Ok(Response::new(stream))
            }
        }
    }

    /// Compile-checked on wasm32 against the `!Send` local-only client.
    pub async fn capture_keeps_body_lazy_and_chunks_in_order() -> Result<CaptureOutcome> {
        exercise_capture(LocalCapture::default()).await
    }
}
