//! On browser wasm, an in-memory `!Send` HTTP capture client implements
//! `HttpClientExt` through `DynHttpClient`: requests are captured, unary
//! bodies stay lazy, and streamed chunks arrive in order while holding `Rc`
//! state across awaits and stream polls. Compiles only on wasm32.
#![cfg(all(target_arch = "wasm32", target_os = "unknown"))]

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    task::Poll,
};

use bytes::Bytes;
use futures::StreamExt;
use rig_http::{
    http_client::{DynHttpClient, Error, HttpClientExt, MultipartForm, Request, Response, Result},
    wasm_compat::{WasmBoxedFuture, WasmBoxedStream},
};

#[derive(Clone, Default)]
struct Capture {
    requests: Rc<RefCell<Vec<Bytes>>>,
    body_polls: Rc<Cell<usize>>,
    chunk_polls: Rc<Cell<usize>>,
    chunks: Rc<RefCell<Vec<Bytes>>>,
}

impl HttpClientExt for Capture {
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
    ) -> impl Future<Output = Result<Response<WasmBoxedStream<'static, Result<Bytes>>>>> {
        self.requests.borrow_mut().push(req.into_body());
        let (polls, seen) = (Rc::clone(&self.chunk_polls), Rc::clone(&self.chunks));
        async move {
            std::future::ready(()).await;
            let mut items = [b"a".as_slice(), b"b", b"c"].into_iter();
            let stream: WasmBoxedStream<'static, Result<Bytes>> =
                Box::pin(futures::stream::poll_fn(move |_| {
                    polls.set(polls.get() + 1);
                    Poll::Ready(items.next().map(|chunk| {
                        let bytes = Bytes::from_static(chunk);
                        seen.borrow_mut().push(bytes.clone());
                        Ok(bytes)
                    }))
                }));
            Ok(Response::new(stream))
        }
    }
}

/// Captures unary and streamed requests through `DynHttpClient` on wasm32.
pub async fn capture_keeps_body_lazy_and_chunks_in_order() -> Result<bool> {
    let cap = Capture::default();
    let client = DynHttpClient::new(cap.clone());
    let res = client
        .send(Request::new(Bytes::from_static(b"req-u")))
        .await?;
    let lazy_unary = cap.body_polls.get() == 0;
    let body = res.into_body().await?;

    let mut stream = client
        .send_streaming(Request::new(Bytes::from_static(b"req-s")))
        .await?
        .into_body();
    let lazy_stream = cap.chunk_polls.get() == 0;
    let mut got = Vec::new();
    while let Some(chunk) = stream.next().await {
        got.push(chunk?);
    }
    Ok(lazy_unary
        && lazy_stream
        && cap.body_polls.get() == 1
        && body == Bytes::from_static(b"lazy")
        && got == *cap.chunks.borrow()
        && cap.requests.borrow().len() == 2)
}
