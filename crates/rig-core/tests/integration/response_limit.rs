//! Proof `P-T7`: `Limits::max_response_bytes` enforced incrementally on both
//! unary and streamed replies, failing with `ProviderError::TooLarge { limit }`
//! without reading more than `limit + one chunk`, while `None` allows large
//! replies through.

use rig_core::wasm_compat::WasmBoxedStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, ensure};
use bytes::Bytes;
use http::{Request, Response, StatusCode};
use rig_core::ProviderError;
use rig_core::completion::CompletionRequest;
use rig_core::driver::Limits;
use rig_core::http_client::{DynHttpClient, Error, HttpClientExt, RequestBody};
use rig_core::providers::openai::OpenAIConfig;

const CHUNK_SIZE: usize = 64 * 1024;
const ONE_MB: usize = 1024 * 1024;
const TWO_MB: usize = 2 * 1024 * 1024;

#[derive(Clone)]
struct CountingLargeHttp {
    chunks: Vec<Bytes>,
    content_type: &'static str,
    bytes_yielded: Arc<AtomicUsize>,
}

impl CountingLargeHttp {
    fn unary_json(total_payload_bytes: usize) -> Self {
        let prefix = br#"{"id":"chatcmpl-big","object":"chat.completion","created":1700000000,"model":"gpt-4o-mini","choices":[{"index":0,"message":{"role":"assistant","content":""#;
        let suffix = br#""},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
        let mut body = Vec::with_capacity(total_payload_bytes + prefix.len() + suffix.len());
        body.extend_from_slice(prefix);
        body.resize(prefix.len() + total_payload_bytes, b'a');
        body.extend_from_slice(suffix);
        let chunks = body
            .chunks(CHUNK_SIZE)
            .map(Bytes::copy_from_slice)
            .collect();
        Self {
            chunks,
            content_type: "application/json",
            bytes_yielded: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn streamed_sse(total_payload_bytes: usize) -> Self {
        let mut chunks = Vec::new();
        let mut produced = 0;
        let piece = "b".repeat(CHUNK_SIZE.saturating_sub(256));
        while produced < total_payload_bytes {
            let line = format!(
                "data: {}\n\n",
                serde_json::json!({
                    "id": "chatcmpl-big-sse",
                    "object": "chat.completion.chunk",
                    "created": 1_700_000_000,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                })
            );
            produced = produced.saturating_add(line.len());
            chunks.push(Bytes::from(line));
        }
        let end = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            serde_json::json!({
                "id": "chatcmpl-big-sse",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            })
        );
        chunks.push(Bytes::from(end));
        Self {
            chunks,
            content_type: "text/event-stream",
            bytes_yielded: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn bytes_yielded(&self) -> usize {
        self.bytes_yielded.load(Ordering::SeqCst)
    }
}

impl HttpClientExt for CountingLargeHttp {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + Send
    + 'static {
        let chunks = self.chunks.clone();
        let content_type = self.content_type;
        let counter = Arc::clone(&self.bytes_yielded);
        async move {
            let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                Box::pin(async_stream::stream! {
                    for chunk in chunks {
                        counter.fetch_add(chunk.len(), Ordering::SeqCst);
                        yield Ok(chunk);
                    }
                });
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", content_type)
                .body(stream)?)
        }
    }
}

#[tokio::test]
async fn unary_and_streamed_replies_enforce_max_response_bytes_incrementally() -> Result<()> {
    // 1. Unary 2 MB reply with 1 MB limit fails with TooLarge after <= 1 MB + 1 chunk.
    let unary_http = CountingLargeHttp::unary_json(TWO_MB);
    let unary_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(unary_http.clone()))
        .chat("gpt-4o-mini")
        .with_limits(Limits::max_response_bytes(ONE_MB));
    let unary_err = unary_model.call(CompletionRequest::new("big unary")).await;
    ensure!(
        matches!(unary_err, Err(ProviderError::TooLarge { limit }) if limit == ONE_MB),
        "expected TooLarge(1 MB), got {unary_err:?}"
    );
    let unary_read = unary_http.bytes_yielded();
    ensure!(
        unary_read <= ONE_MB + CHUNK_SIZE,
        "unary read exceeded limit + 1 chunk: read {unary_read} bytes"
    );

    // 2. Streamed 2 MB reply with 1 MB limit fails with TooLarge after <= 1 MB + 1 chunk.
    let sse_http = CountingLargeHttp::streamed_sse(TWO_MB);
    let sse_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(sse_http.clone()))
        .chat("gpt-4o-mini")
        .layer(Limits::max_response_bytes(ONE_MB));
    let sse_err = sse_model
        .stream(CompletionRequest::new("big sse"))?
        .finish()
        .await;
    ensure!(
        matches!(sse_err, Err(ProviderError::TooLarge { limit }) if limit == ONE_MB),
        "expected TooLarge(1 MB) on stream, got {sse_err:?}"
    );
    let sse_read = sse_http.bytes_yielded();
    ensure!(
        sse_read <= ONE_MB + CHUNK_SIZE,
        "streamed read exceeded limit + 1 chunk: read {sse_read} bytes"
    );

    // 3. Smaller limit (32 KiB) stops promptly; 20 MB limit and None succeed on 2 MB.
    let small_http = CountingLargeHttp::unary_json(ONE_MB);
    let small_limit = 32 * 1024;
    let small_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(small_http.clone()))
        .chat("gpt-4o-mini")
        .with_limits(Limits::max_response_bytes(small_limit));
    let small_err = small_model.call(CompletionRequest::new("32k")).await;
    ensure!(matches!(
        small_err,
        Err(ProviderError::TooLarge { limit }) if limit == small_limit
    ));
    ensure!(small_http.bytes_yielded() <= small_limit + CHUNK_SIZE);

    let twenty_mb = 20 * 1024 * 1024;
    let ok_20m = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(CountingLargeHttp::unary_json(TWO_MB)))
        .chat("gpt-4o-mini")
        .with_limits(Limits::max_response_bytes(twenty_mb))
        .call(CompletionRequest::new("ok 20m"))
        .await?;
    ensure!(ok_20m.text().len() == TWO_MB);

    // 4. With `None` limit, both unary and streamed 2 MB replies succeed.
    let ok_unary = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(CountingLargeHttp::unary_json(TWO_MB)))
        .chat("gpt-4o-mini")
        .call(CompletionRequest::new("unlimited unary"))
        .await?;
    ensure!(ok_unary.text().len() == TWO_MB);

    let ok_sse = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(CountingLargeHttp::streamed_sse(TWO_MB)))
        .chat("gpt-4o-mini")
        .stream(CompletionRequest::new("unlimited sse"))?
        .finish()
        .await?;
    ensure!(ok_sse.text().len() >= TWO_MB / 2);

    // 5. Exact boundary: `len == limit` succeeds and `len == limit + 1` fails,
    //    and a non-success 503 response exceeding `limit` fails with `TooLarge`.
    let exact_body = Bytes::from(
        serde_json::json!({
            "id": "chatcmpl-exact",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })
        .to_string(),
    );
    let exact_len = exact_body.len();
    let exact_http = CountingLargeHttp {
        chunks: vec![exact_body.clone()],
        content_type: "application/json",
        bytes_yielded: Arc::new(AtomicUsize::new(0)),
    };
    let ok_exact = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(exact_http))
        .chat("gpt-4o-mini")
        .with_limits(Limits::max_response_bytes(exact_len))
        .call(CompletionRequest::new("exact"))
        .await?;
    ensure!(ok_exact.text() == "ok");

    let over_http = CountingLargeHttp {
        chunks: vec![exact_body],
        content_type: "application/json",
        bytes_yielded: Arc::new(AtomicUsize::new(0)),
    };
    let over_err = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(over_http))
        .chat("gpt-4o-mini")
        .with_limits(Limits::max_response_bytes(exact_len.saturating_sub(1)))
        .call(CompletionRequest::new("over by 1"))
        .await;
    ensure!(matches!(
        over_err,
        Err(ProviderError::TooLarge { limit }) if limit == exact_len.saturating_sub(1)
    ));

    #[derive(Clone)]
    struct BigErrorHttp;
    impl HttpClientExt for BigErrorHttp {
        #[allow(clippy::manual_async_fn)]
        fn send(
            &self,
            _req: Request<RequestBody>,
        ) -> impl std::future::Future<
            Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
        > + Send
        + 'static {
            async move {
                let payload = Bytes::from(vec![b'e'; 4096]);
                let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                    Box::pin(futures::stream::iter([Ok(payload)]));
                Ok(Response::builder()
                    .status(StatusCode::SERVICE_UNAVAILABLE)
                    .header("content-type", "application/json")
                    .body(stream)?)
            }
        }
    }
    let err_too_large = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(BigErrorHttp))
        .chat("gpt-4o-mini")
        .with_limits(Limits::max_response_bytes(512))
        .call(CompletionRequest::new("big 503"))
        .await;
    ensure!(matches!(
        err_too_large,
        Err(ProviderError::TooLarge { limit: 512 })
    ));

    Ok(())
}
