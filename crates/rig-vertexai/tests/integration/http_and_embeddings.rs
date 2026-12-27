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
use rig_core::audio_generation::{AudioEncoding, AudioGenerationRequest};
use rig_core::completion::CompletionRequest;
use rig_core::driver::{Model, Signed};
use rig_core::http_client::{
    Bytes, Error, HeaderMap, HeaderValue, HttpClientExt, Request, RequestBody, Response,
    ResponseBody, StatusCode,
};
use rig_core::message::{Audio, AudioMediaType, DocumentSourceKind, Message, UserContent};
use rig_core::streaming::{Item, StreamEvent};
use rig_vertexai::client::VertexAiClientError;
use rig_vertexai::completion::GEMINI_3_8_FLASH;
use rig_vertexai::embedding::{GEMINI_EMBEDDING_001, VertexEmbeddingTaskType};
use rig_vertexai::google_tts::GoogleTts;
use rig_vertexai::{AdcCredentials, VertexAi};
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
        dyn Fn(usize, Request<RequestBody>) -> Result<Response<ResponseBody>, Error> + Send + Sync,
    >,
}

impl MockVertexHttp {
    fn new(
        handler: impl Fn(usize, Request<RequestBody>) -> Result<Response<ResponseBody>, Error>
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
    ) -> impl std::future::Future<Output = Result<Response<ResponseBody>, Error>> + Send + 'static
    {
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

fn json_ok(value: &Value) -> Result<Response<ResponseBody>, Error> {
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(ResponseBody::Complete(Bytes::from(value.to_string())))?)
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
            "modelVersion": GEMINI_3_8_FLASH,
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

    let reply = client.completion(GEMINI_3_8_FLASH).call(request).await?;
    ensure!(reply.text() == "heard audio");

    let calls = http.calls();
    ensure!(calls.len() == 1);
    let call = calls
        .first()
        .ok_or_else(|| anyhow::anyhow!("missing call"))?;
    ensure!(
        call.uri
            == "https://us-central1-aiplatform.googleapis.com/v1/projects/rig-test-proj/locations/us-central1/publishers/google/models/gemini-3.8-flash:generateContent"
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
        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|chunk| (Ok(chunk), rx))
        });
        Ok(Response::builder()
            .status(StatusCode::OK)
            .header(http::header::CONTENT_TYPE, "text/event-stream")
            .body(ResponseBody::stream(stream))?)
    });

    let creds = SentinelCredentials::rotating("stream-tok");
    let client = VertexAi::builder()
        .with_project("rig-test-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_http_client(http.clone())
        .build()?;

    let mut stream = client
        .completion(GEMINI_3_8_FLASH)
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
            .with_task_type(VertexEmbeddingTaskType::RETRIEVAL_DOCUMENT)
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
            .with_task_type(VertexEmbeddingTaskType::RETRIEVAL_QUERY)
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

    // Float `token_count` (as returned by protobuf JSON Value) must parse cleanly,
    // and `gemini-embedding-001` must reject batches of > 1 document pre-send.
    let float_http = MockVertexHttp::new(|_, _| {
        json_ok(&json!({
            "predictions": [{
                "embeddings": {
                    "values": vec![0.25_f64; 768],
                    "statistics": {"token_count": 6.0, "truncated": false}
                }
            }]
        }))
    });
    let float_client = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_http_client(float_http.clone())
        .build()?;
    let float_model = float_client.embedding_with(
        float_client
            .predict_embedding(GEMINI_EMBEDDING_001)
            .with_dimensions(768),
    );
    let float_reply = float_model.call(vec!["Single doc".into()]).await?;
    ensure!(float_reply.usage.input_tokens == Some(6));

    let batch_err = float_model.call(vec!["Doc 1".into(), "Doc 2".into()]).await;
    ensure!(
        batch_err.is_err(),
        "gemini-embedding-001 must reject > 1 document pre-send"
    );
    ensure!(
        float_http.calls().len() == 1,
        "oversized embedding batch must fail before hitting the wire"
    );

    Ok(())
}

/// `GoogleTts` supports regional Chirp 3 HD and global Gemini TTS (both via
/// `VertexAi::google_tts` and `Signed` + `AdcCredentials`), deep-merges
/// `additional_params`, maps `Aac -> M4A`, rejects `Flac` and empty audio,
/// and validates `with_headers`/`with_base_url`/`with_http_client` fail-closed
/// against `with_prediction_service`.
#[tokio::test]
async fn vertex_google_tts_and_headers_fail_closed_on_sdk_service() -> Result<()> {
    let wav = b"RIFF\x24\x00\x00\x00WAVEfmt ";
    let b64 = BASE64_STANDARD.encode(wav);
    let http = MockVertexHttp::new(move |_, _| json_ok(&json!({"audioContent": b64})));
    let creds = SentinelCredentials::rotating("tts-adc-tok");

    // 1. Regional Chirp 3 HD + deep-merged audioConfig + Authorization collision check.
    let mut extra = HeaderMap::new();
    extra.insert("x-client", HeaderValue::from_static("rig-tts"));
    extra.insert(
        http::header::AUTHORIZATION,
        HeaderValue::from_static("Bearer static-decoy-secret"),
    );
    let client = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_headers(extra)
        .with_http_client(http.clone())
        .build()?;
    let reply = client
        .google_tts(GoogleTts::regional("us")?.with_language("en-US"))
        .call(
            AudioGenerationRequest::new("Hello.", "en-US-Chirp3-HD-Aoede")
                .additional_params(json!({"audioConfig": {"volumeGainDb": 3.0}})),
        )
        .await?;
    ensure!(reply.audio == wav);

    // 2. Global Gemini TTS via Signed + AdcCredentials.
    let signed = Signed::new(http.clone(), AdcCredentials::new(creds.credentials()));
    let gemini_model = Model::new(
        GoogleTts::global()
            .with_language("es-US")
            .with_model("gemini-2.5-flash-tts"),
        signed,
    );
    let gemini_reply = gemini_model
        .call(
            AudioGenerationRequest::new("Hola.", "Aoede")
                .format(AudioEncoding::Aac)
                .instructions("Speak slowly."),
        )
        .await?;
    ensure!(gemini_reply.audio == wav);

    let calls = http.calls();
    ensure!(calls.len() == 2);
    if let Some(first) = calls.first() {
        ensure!(first.uri == "https://us-texttospeech.googleapis.com/v1/text:synthesize");
        let auths: Vec<&HeaderValue> = first
            .headers
            .get_all(http::header::AUTHORIZATION)
            .iter()
            .collect();
        ensure!(
            auths.len() == 1,
            "fresh ADC Authorization must replace decoy without duplicating"
        );
        ensure!(
            auths
                .first()
                .and_then(|v| v.to_str().ok())
                .is_some_and(|s| s.contains("tts-adc-tok") && !s.contains("decoy"))
        );
        let body: Value = serde_json::from_slice(&first.body)?;
        // deep_merge must preserve audioEncoding alongside caller volumeGainDb.
        ensure!(body.pointer("/audioConfig/audioEncoding") == Some(&json!("LINEAR16")));
        ensure!(body.pointer("/audioConfig/volumeGainDb") == Some(&json!(3.0)));
    }
    if let Some(second) = calls.get(1) {
        ensure!(second.uri == "https://texttospeech.googleapis.com/v1/text:synthesize");
        let body: Value = serde_json::from_slice(&second.body)?;
        ensure!(body.pointer("/voice/modelName") == Some(&json!("gemini-2.5-flash-tts")));
        ensure!(body.pointer("/input/prompt") == Some(&json!("Speak slowly.")));
        ensure!(body.pointer("/audioConfig/audioEncoding") == Some(&json!("M4A")));
    }

    // 3. Unsupported FLAC encoding and non-loopback http:// fail pre-send.
    let flac_res = client
        .google_tts(GoogleTts::global())
        .call(
            AudioGenerationRequest::new("Hi", "en-US-Chirp3-HD-Aoede").format(AudioEncoding::Flac),
        )
        .await;
    ensure!(flac_res.is_err());
    let cleartext_res = client
        .google_tts(GoogleTts::global().with_base_url("http://remote.example/v1"))
        .call(AudioGenerationRequest::new("Hi", "en-US-Chirp3-HD-Aoede"))
        .await;
    ensure!(cleartext_res.is_err());
    ensure!(http.calls().len() == 2);

    // 4. Fail-closed builder checks with with_prediction_service.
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
        .with_prediction_service(service.clone())
        .with_headers(headers)
        .build()
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected SuppliedService"))?;
    ensure!(matches!(
        err,
        VertexAiClientError::SuppliedService {
            option: "with_headers()"
        }
    ));

    let err_http = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_prediction_service(service)
        .with_base_url("https://proxy.example")
        .build()
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected SuppliedService"))?;
    ensure!(matches!(
        err_http,
        VertexAiClientError::SuppliedService {
            option: "with_base_url()"
        }
    ));

    Ok(())
}

/// Authority injection, per-destination universe-domain enforcement, and
/// redacted `Debug` formatting on `VertexAiBuilder` / `VertexAi`.
#[tokio::test]
async fn vertex_security_boundaries_resource_validation_universe_and_redacted_debug() -> Result<()>
{
    let http = MockVertexHttp::new(|_, _| json_ok(&json!({"audioContent": "UklGRg=="})));

    // 1. Location/project/base_url injection rejected at build time.
    let creds = SentinelCredentials::rotating("sec-tok");
    ensure!(matches!(
        VertexAi::builder()
            .with_project("rig-proj")
            .with_location("evil.example/x?")
            .with_credentials(creds.credentials())
            .build(),
        Err(VertexAiClientError::InvalidResourceIdentifier { field: "location" })
    ));
    ensure!(matches!(
        VertexAi::builder()
            .with_project("proj/../../other")
            .with_location("us-central1")
            .with_credentials(creds.credentials())
            .build(),
        Err(VertexAiClientError::InvalidResourceIdentifier { field: "project" })
    ));
    ensure!(matches!(
        VertexAi::builder()
            .with_project("rig-proj")
            .with_location("us-central1")
            .with_credentials(creds.credentials())
            .with_base_url("http://remote.example")
            .build(),
        Err(VertexAiClientError::InvalidBaseUrl)
    ));

    // 2. Malformed model identifiers (including colon verb injection) fail closed
    //    before signing and classify as `FailureClass::ModelUnavailable`.
    let clean_client = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_http_client(http.clone())
        .build()?;
    for bad in ["gemini?injected=1", "gemini-2.5-flash:predict"] {
        let res = clean_client
            .completion(bad)
            .call(CompletionRequest::new("hi"))
            .await;
        let Err(err) = res else {
            anyhow::bail!("malformed model id `{bad}` must fail closed");
        };
        ensure!(
            err.failure_class() == rig_core::error::FailureClass::ModelUnavailable,
            "expected ModelUnavailable for `{bad}`, got {:?}",
            err.failure_class()
        );
    }
    ensure!(http.calls().is_empty());

    let prefixed_embed = clean_client.embedding("models/gemini-embedding-001");
    ensure!(prefixed_embed.id() == Some("gemini-embedding-001"));
    ensure!(prefixed_embed.capabilities().max_documents == 1);
    ensure!(prefixed_embed.capabilities().ndims == 3072);

    // 3. Per-destination universe check: custom Vertex base_url does NOT bypass
    //    universe check when signing GoogleTts targeting public googleapis.com!
    let wrong_universe =
        SentinelCredentials::rotating("wrong-uni-tok").with_universe_domain("other.invalid");
    let proxy_client = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_credentials(wrong_universe.credentials())
        .with_base_url("https://proxy.example")
        .with_http_client(http.clone())
        .build()?;
    let tts_err = proxy_client
        .google_tts(GoogleTts::global())
        .call(AudioGenerationRequest::new(
            "Hello.",
            "en-US-Chirp3-HD-Aoede",
        ))
        .await;
    ensure!(
        tts_err.is_err(),
        "GoogleTts targeting googleapis.com must still fail closed on universe mismatch"
    );
    ensure!(http.calls().is_empty());
    ensure!(
        wrong_universe.issued() == 0,
        "no token may be minted on universe mismatch"
    );

    // 4. Redacted Debug on VertexAiBuilder and VertexAi never prints header values.
    let secret_header = "super-secret-gateway-key-98765";
    let mut secret_headers = HeaderMap::new();
    secret_headers.insert("x-gateway-key", HeaderValue::from_static(secret_header));
    let builder = VertexAi::builder()
        .with_project("rig-proj")
        .with_location("us-central1")
        .with_credentials(creds.credentials())
        .with_headers(secret_headers);
    let builder_dbg = format!("{builder:?}");
    ensure!(
        !builder_dbg.contains(secret_header),
        "VertexAiBuilder Debug leaked header value: {builder_dbg}"
    );
    let client = builder.build()?;
    let client_dbg = format!("{client:?}");
    ensure!(
        !client_dbg.contains(secret_header),
        "VertexAi Debug leaked header value: {client_dbg}"
    );

    Ok(())
}
