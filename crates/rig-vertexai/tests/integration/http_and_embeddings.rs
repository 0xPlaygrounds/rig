//! Integration tests for Vertex AI HTTP transport (`with_headers` with audio
//! content, real SSE `:streamGenerateContent?alt=sse` streaming, regional
//! `:predict` embeddings with pre-send dimension validation, and ADC-backed
//! `GoogleTts`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use futures::StreamExt;
use google_cloud_aiplatform_v1::client::PredictionService;
use rig_core::audio_generation::AudioGenerationRequestBuilder;
use rig_core::completion::CompletionRequest;
use rig_core::http_client::{
    BoxedStream, Bytes, HeaderMap, HeaderValue, HttpClientExt, Request, RequestBody, Response,
    StatusCode,
};
use rig_core::message::{Audio, AudioMediaType, DocumentSourceKind, Message, UserContent};
use rig_core::providers::google_tts::GoogleTts;
use rig_core::streaming::{Item, StreamEvent};
use rig_vertexai::VertexAi;
use rig_vertexai::client::VertexAiClientError;
use rig_vertexai::completion::GEMINI_2_5_FLASH;
use rig_vertexai::embedding::{GEMINI_EMBEDDING_001, VertexEmbeddingTaskType};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::support::SentinelCredentials;

#[derive(Clone)]
struct CapturedCall {
    uri: String,
    headers: HeaderMap,
    body: Bytes,
}

#[derive(Clone)]
struct MockVertexHttp {
    calls: Arc<Mutex<Vec<CapturedCall>>>,
    count: Arc<AtomicUsize>,
    handler: Arc<
        dyn Fn(usize, Request<RequestBody>) -> rig_core::http_client::Result<Response<BoxedStream>>
            + Send
            + Sync,
    >,
}

impl MockVertexHttp {
    fn new(
        handler: impl Fn(
            usize,
            Request<RequestBody>,
        ) -> rig_core::http_client::Result<Response<BoxedStream>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            calls: Arc::new(Mutex::new(Vec::new())),
            count: Arc::new(AtomicUsize::new(0)),
            handler: Arc::new(handler),
        }
    }

    fn calls(&self) -> Vec<CapturedCall> {
        self.calls.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl HttpClientExt for MockVertexHttp {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl std::future::Future<Output = rig_core::http_client::Result<Response<BoxedStream>>>
    + Send
    + 'static {
        let calls = Arc::clone(&self.calls);
        let idx = self.count.fetch_add(1, Ordering::SeqCst);
        let handler = Arc::clone(&self.handler);
        async move {
            let body = match req.body() {
                RequestBody::Bytes(b) => b.clone(),
                RequestBody::Multipart(form) => form.encode().1,
            };
            if let Ok(mut guard) = calls.lock() {
                guard.push(CapturedCall {
                    uri: req.uri().to_string(),
                    headers: req.headers().clone(),
                    body,
                });
            }
            handler(idx, req)
        }
    }
}

fn json_ok(value: &Value) -> rig_core::http_client::Result<Response<BoxedStream>> {
    let stream: BoxedStream = Box::pin(futures::stream::iter([Ok(Bytes::from(value.to_string()))]));
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(stream)?)
}

/// Vertex `GenerateContent` with `UserContent::Audio` and `with_headers` sends
/// flex headers + ADC credentials + media inlineData to the regional endpoint.
#[tokio::test]
async fn vertex_generate_content_sends_extra_headers_and_audio_part() -> Result<()> {
    let http = MockVertexHttp::new(|_, _| {
        json_ok(&json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "heard audio"}]},
                "finishReason": "STOP",
                "index": 0
            }],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3, "totalTokenCount": 15},
            "modelVersion": GEMINI_2_5_FLASH,
            "responseId": "resp_flex_1"
        }))
    });

    let mut flex_headers = HeaderMap::new();
    flex_headers.insert(
        "x-vertex-ai-llm-request-type",
        HeaderValue::from_static("shared"),
    );
    flex_headers.insert(
        "x-vertex-ai-llm-shared-request-type",
        HeaderValue::from_static("flex"),
    );

    let creds = SentinelCredentials::rotating("vertex-sentinel-tok");
    let client = VertexAi::builder()
        .with_project("rig-test-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_headers(flex_headers)
        .with_http_client(http.clone())
        .build()?;

    let audio_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt ";
    let request = CompletionRequest::from(vec![Message::User {
        content: vec![
            UserContent::Text("Transcribe the clip.".into()),
            UserContent::Audio(Audio {
                data: DocumentSourceKind::Base64(BASE64_STANDARD.encode(audio_bytes)),
                media_type: Some(AudioMediaType::WAV),
            }),
        ],
    }]);

    let reply = client.completion(GEMINI_2_5_FLASH).call(request).await?;
    ensure!(reply.text() == "heard audio");

    let calls = http.calls();
    ensure!(calls.len() == 1);
    let call = calls
        .first()
        .ok_or_else(|| anyhow::anyhow!("missing call"))?;
    ensure!(
        call.uri
            == "https://us-central1-aiplatform.googleapis.com/v1/projects/rig-test-proj/locations/us-central1/publishers/google/models/gemini-2.5-flash:generateContent"
    );
    ensure!(
        call.headers.get("x-vertex-ai-llm-request-type")
            == Some(&HeaderValue::from_static("shared"))
    );
    ensure!(
        call.headers.get("x-vertex-ai-llm-shared-request-type")
            == Some(&HeaderValue::from_static("flex"))
    );
    ensure!(
        call.headers
            .get(http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("Bearer vertex-sentinel-tok"))
    );

    let body: Value = serde_json::from_slice(&call.body)?;
    ensure!(
        body.get("model").is_none(),
        "model travels in URL, not body"
    );
    let parts = body
        .pointer("/contents/0/parts")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing contents[0].parts: {body}"))?;
    let has_audio = parts.iter().any(|p| {
        p.pointer("/inlineData/mimeType") == Some(&json!("audio/wav"))
            && p.pointer("/inlineData/data")
                .and_then(Value::as_str)
                .is_some()
    });
    ensure!(has_audio, "audio part missing from request: {body}");

    Ok(())
}

/// Real Vertex Gemini SSE streaming hits `:streamGenerateContent?alt=sse` and
/// yields incremental chunks BEFORE the server finishes streaming.
#[tokio::test]
async fn vertex_generate_content_streams_sse_incrementally() -> Result<()> {
    let (tx, rx) = mpsc::channel::<Bytes>(4);
    let rx = Arc::new(Mutex::new(Some(rx)));
    let http = MockVertexHttp::new(move |_, _| {
        let rx = rx
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .ok_or_else(|| rig_core::http_client::Error::permanent("consumed"))?;
        let stream: BoxedStream = Box::pin(futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|chunk| (Ok(chunk), rx))
        }));
        Ok(Response::builder()
            .status(StatusCode::OK)
            .header(http::header::CONTENT_TYPE, "text/event-stream")
            .body(stream)?)
    });

    let creds = SentinelCredentials::rotating("stream-tok");
    let client = VertexAi::builder()
        .with_project("rig-test-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_http_client(http.clone())
        .build()?;

    let mut stream = client
        .completion(GEMINI_2_5_FLASH)
        .stream(CompletionRequest::new("Say hello"))?;

    let chunk1 = format!(
        "data: {}\n\n",
        json!({
            "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello "}]}, "index": 0}]
        })
    );
    tx.send(Bytes::from(chunk1)).await?;

    // Chunk 1 must arrive BEFORE chunk 2 is sent or EOF closes the channel!
    let mut saw_first = false;
    while let Some(item) =
        tokio::time::timeout(std::time::Duration::from_secs(2), stream.next()).await?
    {
        if let Ok(Item::Event(StreamEvent::Text { text, .. })) = item
            && text == "Hello "
        {
            saw_first = true;
            break;
        }
    }
    ensure!(saw_first, "first SSE delta did not arrive incrementally");

    let chunk2 = format!(
        "data: {}\n\n",
        json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "world!"}]},
                "finishReason": "STOP",
                "index": 0
            }],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6}
        })
    );
    tx.send(Bytes::from(chunk2)).await?;
    drop(tx);

    let reply = stream.finish().await?;
    ensure!(reply.text() == "Hello world!");

    let calls = http.calls();
    ensure!(
        calls
            .first()
            .is_some_and(|c| c.uri.ends_with(":streamGenerateContent?alt=sse"))
    );

    Ok(())
}

/// Vertex regional `:predict` embeddings cover `us-west4` & `us-central1`,
/// dimensions `1536` & `768`, `RETRIEVAL_DOCUMENT` & `RETRIEVAL_QUERY`,
/// `autoTruncate: true`, token counts, and pre-send refusal of `0` & `3073`.
#[tokio::test]
async fn vertex_regional_predict_embeddings_and_dimension_guards() -> Result<()> {
    let http = MockVertexHttp::new(|idx, _| {
        let dim = if idx == 0 { 1536 } else { 768 };
        let values = vec![0.25_f64; dim];
        json_ok(&json!({
            "predictions": [{
                "embeddings": {
                    "values": values,
                    "statistics": {"token_count": 9, "truncated": false}
                }
            }]
        }))
    });

    let creds = SentinelCredentials::rotating("embed-tok");
    let client_west4 = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-west4")
        .with_credentials(creds.credentials())
        .with_http_client(http.clone())
        .build()?;

    let doc_model = client_west4.embedding_with(
        client_west4
            .predict_embedding(GEMINI_EMBEDDING_001)
            .with_dimensions(1536)
            .with_task_type(VertexEmbeddingTaskType::RetrievalDocument)
            .with_auto_truncate(true),
    );
    let doc_reply = doc_model
        .call(vec!["Sam Rivera lives on Harbor Road.".into()])
        .await?;
    ensure!(doc_reply.embeddings.len() == 1);
    ensure!(
        doc_reply
            .embeddings
            .first()
            .is_some_and(|e| e.vec.len() == 1536)
    );
    ensure!(doc_reply.usage.input_tokens == Some(9));

    let client_central1 = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_http_client(http.clone())
        .build()?;
    let query_model = client_central1.embedding_with(
        client_central1
            .predict_embedding(GEMINI_EMBEDDING_001)
            .with_dimensions(768)
            .with_task_type(VertexEmbeddingTaskType::RetrievalQuery)
            .with_auto_truncate(true),
    );
    let query_reply = query_model
        .call(vec!["Where does Sam live?".into()])
        .await?;
    ensure!(
        query_reply
            .embeddings
            .first()
            .is_some_and(|e| e.vec.len() == 768)
    );

    // Pre-send dimension validation: 0 and 3073 must fail BEFORE any HTTP call.
    let before = http.calls().len();
    for bad_dim in [0_usize, 3073_usize] {
        let bad_model = client_west4.embedding_with(
            client_west4
                .predict_embedding(GEMINI_EMBEDDING_001)
                .with_dimensions(bad_dim),
        );
        let res = bad_model.call(vec!["test".into()]).await;
        ensure!(
            res.is_err(),
            "dimension {bad_dim} should fail before sending"
        );
    }
    ensure!(
        http.calls().len() == before,
        "invalid dimensions must not issue HTTP requests"
    );

    let calls = http.calls();
    ensure!(calls.len() == 2);
    if let Some(first) = calls.first() {
        ensure!(
            first.uri
                == "https://us-west4-aiplatform.googleapis.com/v1/projects/rig-proj/locations/us-west4/publishers/google/models/gemini-embedding-001:predict"
        );
        let body: Value = serde_json::from_slice(&first.body)?;
        ensure!(body.pointer("/instances/0/task_type") == Some(&json!("RETRIEVAL_DOCUMENT")));
        ensure!(body.pointer("/parameters/outputDimensionality") == Some(&json!(1536)));
        ensure!(body.pointer("/parameters/autoTruncate") == Some(&json!(true)));
    }
    if let Some(second) = calls.get(1) {
        ensure!(
            second.uri
                == "https://us-central1-aiplatform.googleapis.com/v1/projects/rig-proj/locations/us-central1/publishers/google/models/gemini-embedding-001:predict"
        );
        let body: Value = serde_json::from_slice(&second.body)?;
        ensure!(body.pointer("/instances/0/task_type") == Some(&json!("RETRIEVAL_QUERY")));
        ensure!(body.pointer("/parameters/outputDimensionality") == Some(&json!(768)));
    }

    Ok(())
}

/// `VertexAi::google_tts` reuses the client's ADC credentials, extra headers,
/// and HTTP client; combining `with_headers` with `with_prediction_service` is
/// refused fail-closed at `build()`.
#[tokio::test]
async fn vertex_google_tts_and_headers_fail_closed_on_sdk_service() -> Result<()> {
    let wav = b"RIFF\x24\x00\x00\x00WAVEfmt ";
    let b64 = BASE64_STANDARD.encode(wav);
    let http = MockVertexHttp::new(move |_, _| json_ok(&json!({"audioContent": b64})));
    let creds = SentinelCredentials::rotating("tts-adc-tok");

    let client = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_http_client(http.clone())
        .build()?;
    let reply = client
        .google_tts(GoogleTts::regional("us")?.with_language("en-US"))
        .call(AudioGenerationRequestBuilder::new("Hello.", "en-US-Chirp3-HD-Aoede").build())
        .await?;
    ensure!(reply.audio == wav);

    // Fail-closed: with_headers + with_prediction_service is rejected at build().
    let service = PredictionService::builder()
        .with_endpoint("http://127.0.0.1:1")
        .with_credentials(creds.credentials())
        .build()
        .await?;
    let mut headers = HeaderMap::new();
    headers.insert("x-custom", HeaderValue::from_static("1"));
    let err = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_prediction_service(service)
        .with_headers(headers)
        .build()
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected HeadersUnsupportedOnPredictionService"))?;
    ensure!(matches!(
        err,
        VertexAiClientError::HeadersUnsupportedOnPredictionService
    ));

    Ok(())
}
