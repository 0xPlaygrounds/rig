//! Integration tests covering streamed/bounded OpenAI TTS (`AudioEncoding`,
//! `instructions`, incremental `Bytes` chunks, `Limits::max_response_bytes`),
//! Groq Whisper STT (`WhisperLanguage`, preserved WAV/WebM MIME types, response
//! byte limit), and Google Cloud Text-to-Speech (`GoogleTts` + `Signed` +
//! `HttpCredentialSource` + `Observed` credential-blindness).

use rig_core::wasm_compat::WasmBoxedStream;
use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use bytes::Bytes;
use futures::StreamExt;
use rig_core::audio_generation::{AudioEncoding, AudioGenerationRequestBuilder};
use rig_core::driver::{Limits, Signed, StaticBearer};
use rig_core::error::ProviderError;
use rig_core::http_client::{
    DynHttpClient, Error, HeaderMap, HeaderValue, HttpClientExt, Request, RequestBody, Response,
    StatusCode,
};
use rig_core::providers::groq;
use rig_core::providers::openai::{GPT_4O_MINI_TTS, OpenAIConfig};
use rig_core::providers::xai;
use rig_core::streaming::Item;
use rig_core::transcription::{TranscriptionRequestBuilder, WhisperLanguage};
use rig_http::observer::{Observation, Observed, Observer, observing};
use serde_json::{Value, json};
use tokio::sync::mpsc;

#[derive(Clone)]
struct CapturedRequest {
    uri: String,
    headers: HeaderMap,
    body_bytes: Bytes,
    file_part_mime: Option<String>,
    file_part_name: Option<String>,
}

/// Mock HTTP client delivering scripted responses (including channel-gated
/// incremental chunk streams) while recording outbound requests.
#[derive(Clone)]
struct ScriptedHttp {
    captured: Arc<Mutex<Vec<CapturedRequest>>>,
    responder: Arc<
        dyn Fn(
                Request<RequestBody>,
            )
                -> Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>
            + Send
            + Sync,
    >,
}

impl ScriptedHttp {
    fn new(
        responder: impl Fn(
            Request<RequestBody>,
        )
            -> Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            captured: Arc::new(Mutex::new(Vec::new())),
            responder: Arc::new(responder),
        }
    }

    fn captured(&self) -> Vec<CapturedRequest> {
        self.captured
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }
}

impl HttpClientExt for ScriptedHttp {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + Send
    + 'static {
        let captured = Arc::clone(&self.captured);
        let responder = Arc::clone(&self.responder);
        async move {
            let uri = req.uri().to_string();
            let headers = req.headers().clone();
            let (body_bytes, file_part_mime, file_part_name) = match req.body() {
                RequestBody::Bytes(bytes) => (bytes.clone(), None, None),
                RequestBody::Multipart(form) => {
                    let mut mime = None;
                    let mut fname = None;
                    for part in form.parts() {
                        if part.name() == "file" {
                            mime = part.get_content_type().map(|m| m.as_ref().to_owned());
                            fname = part.get_filename().map(str::to_owned);
                        }
                    }
                    let (_, encoded) = form.encode();
                    (encoded, mime, fname)
                }
            };
            if let Ok(mut guard) = captured.lock() {
                guard.push(CapturedRequest {
                    uri,
                    headers,
                    body_bytes,
                    file_part_mime,
                    file_part_name,
                });
            }
            responder(req)
        }
    }
}

fn ok_json(
    value: &Value,
) -> Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error> {
    let bytes = Bytes::from(value.to_string());
    let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
        Box::pin(futures::stream::iter([Ok(bytes)]));
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(stream)?)
}

/// OpenAI streaming TTS yields raw PCM `Bytes` chunks incrementally BEFORE EOF
/// (proved via a channel barrier that only releases chunk 2 after chunk 1 is
/// observed by the caller), sends typed `response_format` and `instructions`,
/// and stops mid-stream with `ProviderError::TooLarge` when over limit.
#[tokio::test]
async fn openai_tts_streams_pcm_incrementally_and_enforces_response_limit() -> Result<()> {
    let (chunk_tx, chunk_rx) = mpsc::channel::<Bytes>(4);
    let chunk_rx = Arc::new(Mutex::new(Some(chunk_rx)));

    let http = ScriptedHttp::new(move |_req| {
        let rx = chunk_rx
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
            .ok_or_else(|| rig_core::http_client::Error::permanent("stream already consumed"))?;
        let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
            Box::pin(futures::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|chunk| (Ok(chunk), rx))
            }));
        Ok(Response::builder()
            .status(StatusCode::OK)
            .header(http::header::CONTENT_TYPE, "application/octet-stream")
            .body(stream)?)
    });

    let client = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.openai.example/v1")
        .connect(DynHttpClient::new(http.clone()));
    let model = client.audio_generation(GPT_4O_MINI_TTS);

    let request =
        AudioGenerationRequestBuilder::new("One moment while I open the next question.", "marin")
            .format(AudioEncoding::Pcm)
            .speed(1.0)
            .instructions("Speak warmly.")
            .build();

    // Limit to 1 minute of 24 kHz mono 16-bit PCM (2,880,000 bytes).
    let bounded = model.clone().layer(Limits::max_response_bytes(2_880_000));
    let mut stream = bounded.stream(request)?;

    // Release ONLY chunk 1 while keeping the channel open (EOF has NOT happened).
    chunk_tx.send(Bytes::from_static(&[1, 0, 2, 0])).await?;
    let first = tokio::time::timeout(std::time::Duration::from_secs(2), stream.next()).await?;
    match first {
        Some(Ok(Item::Event(bytes))) => ensure!(bytes.as_ref() == [1, 0, 2, 0]),
        other => anyhow::bail!("expected incremental first PCM chunk before EOF, got {other:?}"),
    }

    // Now release chunk 2 and close the sender to trigger EOF.
    chunk_tx.send(Bytes::from_static(&[3, 0, 4, 0])).await?;
    drop(chunk_tx);

    let second = stream.next().await;
    match second {
        Some(Ok(Item::Event(bytes))) => ensure!(bytes.as_ref() == [3, 0, 4, 0]),
        other => anyhow::bail!("expected second PCM chunk, got {other:?}"),
    }
    let final_reply = stream.finish().await?;
    ensure!(final_reply.audio == [1, 0, 2, 0, 3, 0, 4, 0]);
    ensure!(final_reply.audio.len() % 2 == 0);

    // Check encoded JSON payload carries model, voice, response_format=pcm, instructions.
    let sent = http.captured();
    let req_body: Value = serde_json::from_slice(
        sent.first()
            .ok_or_else(|| anyhow::anyhow!("missing request"))?
            .body_bytes
            .as_ref(),
    )?;
    ensure!(req_body.get("model") == Some(&json!("gpt-4o-mini-tts")));
    ensure!(req_body.get("voice") == Some(&json!("marin")));
    ensure!(req_body.get("response_format") == Some(&json!("pcm")));
    ensure!(req_body.get("instructions") == Some(&json!("Speak warmly.")));

    // Now test TooLarge mid-stream: limit = 6 bytes, server sends 4 bytes then 4 bytes.
    let (limit_tx, limit_rx) = mpsc::channel::<Bytes>(4);
    let limit_rx = Arc::new(Mutex::new(Some(limit_rx)));
    let limit_http = ScriptedHttp::new(move |_req| {
        let rx = limit_rx
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
            .ok_or_else(|| rig_core::http_client::Error::permanent("stream already consumed"))?;
        let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
            Box::pin(futures::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|chunk| (Ok(chunk), rx))
            }));
        Ok(Response::builder()
            .status(StatusCode::OK)
            .header(http::header::CONTENT_TYPE, "application/octet-stream")
            .body(stream)?)
    });
    let limit_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.openai.example/v1")
        .connect(DynHttpClient::new(limit_http))
        .audio_generation(GPT_4O_MINI_TTS);
    let tight = limit_model.layer(Limits::max_response_bytes(6));
    let mut tight_stream = tight.stream(
        AudioGenerationRequestBuilder::new("Too long", "marin")
            .format(AudioEncoding::Pcm)
            .build(),
    )?;
    limit_tx.send(Bytes::from_static(&[1, 0, 2, 0])).await?;
    let first = tight_stream.next().await;
    ensure!(matches!(first, Some(Ok(Item::Event(_)))));
    limit_tx.send(Bytes::from_static(&[3, 0, 4, 0])).await?;
    // Notice we do NOT drop limit_tx yet — TooLarge must fire before EOF!
    let second =
        tokio::time::timeout(std::time::Duration::from_secs(2), tight_stream.next()).await?;
    ensure!(
        matches!(second, Some(Err(ProviderError::TooLarge { limit: 6 }))),
        "expected TooLarge {{ limit: 6 }} before EOF, got {second:?}"
    );
    drop(limit_tx);

    Ok(())
}

/// Groq Whisper transcription preserves container MIME types (`audio/wav` and
/// `audio/webm`), accepts typed `WhisperLanguage`, and honors response limits.
#[tokio::test]
async fn groq_stt_preserves_container_mime_typed_language_and_response_limit() -> Result<()> {
    let http = ScriptedHttp::new(|_req| ok_json(&json!({"text": "My name is Sam Rivera."})));
    let client = OpenAIConfig::with_key(&rig_core::providers::openai::wire::GROQ, "gsk-test")
        .with_base_url("https://api.groq.example/openai/v1")
        .connect(DynHttpClient::new(http.clone()));
    let model = client.transcription(groq::WHISPER_LARGE_V3);

    // 1. WAV clip with explicit MIME (matching infer_audio_mime) and typed WhisperLanguage::En.
    let wav_mime = rig_core::transcription::infer_audio_mime("name_sam_rivera.wav")
        .ok_or_else(|| anyhow::anyhow!("expected audio/wav for .wav"))?;
    let wav_req = TranscriptionRequestBuilder::new(b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec())
        .filename("name_sam_rivera.wav".to_owned())
        .content_type(wav_mime)
        .language(WhisperLanguage::En)
        .build();
    let wav_reply = model.call(wav_req).await?;
    ensure!(wav_reply.text.contains("Sam"));

    // 2. WebM container with explicit content_type.
    let webm_req = TranscriptionRequestBuilder::new(vec![0x1a, 0x45, 0xdf, 0xa3])
        .filename("clip.webm".to_owned())
        .content_type("audio/webm")
        .language(WhisperLanguage::Es)
        .build();
    let _ = model.call(webm_req).await?;

    let sent = http.captured();
    ensure!(sent.len() == 2);
    if let Some(first) = sent.first() {
        ensure!(first.file_part_mime.as_deref() == Some("audio/wav"));
        ensure!(first.file_part_name.as_deref() == Some("name_sam_rivera.wav"));
        let body_text = String::from_utf8_lossy(&first.body_bytes);
        ensure!(body_text.contains("Content-Type: audio/wav"));
        ensure!(body_text.contains("name=\"language\"\r\n\r\nen"));
    }
    if let Some(second) = sent.get(1) {
        ensure!(second.file_part_mime.as_deref() == Some("audio/webm"));
        ensure!(second.file_part_name.as_deref() == Some("clip.webm"));
        let body_text = String::from_utf8_lossy(&second.body_bytes);
        ensure!(body_text.contains("Content-Type: audio/webm"));
        ensure!(body_text.contains("name=\"language\"\r\n\r\nes"));
    }

    // 3. Response byte limit rejects oversized transcription reply.
    let tight = model.layer(Limits::max_response_bytes(8));
    let err = tight
        .call(
            TranscriptionRequestBuilder::new(vec![0; 4])
                .filename("a.wav".to_owned())
                .build(),
        )
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected TooLarge"))?;
    ensure!(matches!(err, ProviderError::TooLarge { limit: 8 }));

    Ok(())
}

struct RecordingObserver {
    seen: Mutex<Vec<String>>,
}

impl Observer for RecordingObserver {
    fn observe(&self, event: Observation<'_>) {
        if let Ok(mut guard) = self.seen.lock() {
            guard.push(format!("{event:?}"));
        }
    }
}

/// `Signed` applies fresh `HttpCredentialSource` headers after extra headers
/// (replacing any colliding `Authorization` header with a single sensitive
/// value) while `Observed` remains completely credential-blind. Also verifies
/// empty speech responses fail closed and non-OpenAI speech dialects reject
/// unsupported `format`/`instructions`.
#[tokio::test]
async fn signed_transport_replaces_auth_keeps_observer_blind_and_speech_fails_closed() -> Result<()>
{
    let secret_token = "ya29.super-secret-bearer-token";
    let decoy_token = "decoy-static-authorization";
    let http = ScriptedHttp::new(|_req| ok_json(&json!({"text": "ok"})));

    let mut extra = HeaderMap::new();
    extra.insert("x-test-client", HeaderValue::from_static("rig-signed"));
    extra.insert(
        http::header::AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {decoy_token}"))?,
    );

    let observed_http = Observed::new(
        Signed::new(http.clone(), StaticBearer::new(secret_token)).with_headers(extra),
    );
    let observer = Arc::new(RecordingObserver {
        seen: Mutex::new(Vec::new()),
    });
    let observer_dyn: Arc<dyn Observer> = Arc::clone(&observer) as Arc<dyn Observer>;

    let req = Request::builder()
        .method(http::Method::POST)
        .uri("https://api.example.com/v1/test")
        .body(RequestBody::Bytes(Bytes::new()))?;
    let _ = observing(Arc::clone(&observer_dyn), observed_http.send(req)).await?;

    let sent = http.captured();
    ensure!(sent.len() == 1);
    if let Some(first) = sent.first() {
        ensure!(first.uri == "https://api.example.com/v1/test");
        let auth_values: Vec<&HeaderValue> = first
            .headers
            .get_all(http::header::AUTHORIZATION)
            .iter()
            .collect();
        ensure!(
            auth_values.len() == 1,
            "expected exactly 1 Authorization header, got {}",
            auth_values.len()
        );
        let auth = auth_values
            .first()
            .ok_or_else(|| anyhow::anyhow!("missing Authorization"))?;
        ensure!(auth.to_str()? == format!("Bearer {secret_token}"));
        ensure!(
            auth.is_sensitive(),
            "StaticBearer Authorization header must be marked sensitive"
        );
        ensure!(
            first.headers.get("x-test-client") == Some(&HeaderValue::from_static("rig-signed"))
        );
    }

    let recorded = observer
        .seen
        .lock()
        .map(|g| g.join("\n"))
        .unwrap_or_default();
    ensure!(!recorded.is_empty(), "observer should have seen HTTP calls");
    ensure!(
        !recorded.contains(secret_token) && !recorded.contains(decoy_token),
        "observer leaked credential token: {recorded}"
    );

    // Empty HTTP 200 speech response must fail rather than returning empty audio.
    let empty_http = ScriptedHttp::new(|_req| {
        let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
            Box::pin(futures::stream::iter([Ok(Bytes::new())]));
        Ok(Response::builder()
            .status(StatusCode::OK)
            .header(http::header::CONTENT_TYPE, "application/octet-stream")
            .body(stream)?)
    });
    let empty_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.openai.example/v1")
        .connect(DynHttpClient::new(empty_http))
        .audio_generation(GPT_4O_MINI_TTS);
    let empty_err = empty_model
        .call(AudioGenerationRequestBuilder::new("Hello", "marin").build())
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected error on empty audio body"))?;
    ensure!(matches!(empty_err, ProviderError::Response(_)));

    // xAI speech dialect must fail closed on explicit `format` or `instructions`.
    let xai_model = OpenAIConfig::with_key(&xai::DIALECT, "xai-test")
        .with_base_url("https://api.x.example/v1")
        .connect(DynHttpClient::new(http.clone()))
        .audio_generation(xai::GROK_4);
    let fmt_err = xai_model
        .call(
            AudioGenerationRequestBuilder::new("Hello", "eve")
                .format(AudioEncoding::Pcm)
                .build(),
        )
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected encode error for xAI format"))?;
    ensure!(matches!(fmt_err, ProviderError::Request(_)));
    let instr_err = xai_model
        .call(
            AudioGenerationRequestBuilder::new("Hello", "eve")
                .instructions("Speak softly.")
                .build(),
        )
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected encode error for xAI instructions"))?;
    ensure!(matches!(instr_err, ProviderError::Request(_)));

    Ok(())
}

#[tokio::test]
async fn separate_openai_configs_route_voice_and_helper_requests_to_distinct_bases() -> Result<()> {
    use rig_core::decision::{DecisionInput, DecisionRequest, Question};
    use rig_core::providers::openai::live_api::{decode_ack_reply, send_empty_once};
    use rig_live_fakes::{Clock, Fake, Protocol, Script};

    let voice_script = Script::new()
        .expect_open(json!({"method": "POST", "path": "/v1/live/sessions/live_v/hangup"}))
        .respond(204, json!({}));
    let helper_script = Script::new()
        .expect_open(
            json!({"method": "POST", "path": "/v1/decisions", "body": {"model": "gpt-6-luna"}}),
        )
        .respond(
            200,
            json!({
                "id": "dec_helper_1",
                "model": "gpt-6-luna",
                "answers": [{"type": "predicate", "name": "ok", "probability": 0.95}]
            }),
        );

    let clock = Clock::new();
    let voice_fake = Fake::start(Protocol::Http, voice_script, &clock).await?;
    let helper_fake = Fake::start(Protocol::Http, helper_script, &clock).await?;

    let voice_cfg =
        OpenAIConfig::new("sk-voice").with_base_url(format!("{}/v1", voice_fake.http_url()));
    let helper_cfg =
        OpenAIConfig::new("sk-helper").with_base_url(format!("{}/v1", helper_fake.http_url()));
    let http = rig_reqwest::shared();

    let (status, _) = send_empty_once(&http, voice_cfg.live_hangup("live_v")?).await?;
    decode_ack_reply(status)?;

    let dec_model = helper_cfg
        .connect(DynHttpClient::new(http))
        .decisions("gpt-6-luna");
    let reply = dec_model
        .call(DecisionRequest {
            input: DecisionInput::Text("ready".into()),
            questions: vec![Question::predicate(Some("ok".into()), "Is it ready?")],
            safety_identifier: None,
            source_limit: 0,
            extra: None,
        })
        .await?;
    ensure!(reply.answers.len() == 1);

    let voice_frames = voice_fake.finish().await?;
    let helper_frames = helper_fake.finish().await?;
    ensure!(voice_frames.len() == 1 && helper_frames.len() == 1);
    Ok(())
}
