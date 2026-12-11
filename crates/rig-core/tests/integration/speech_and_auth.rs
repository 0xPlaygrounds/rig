//! Integration tests covering streamed/bounded OpenAI TTS (`AudioEncoding`,
//! `instructions`, incremental `Bytes` chunks, `Limits::max_response_bytes`),
//! Groq Whisper STT (`WhisperLanguage`, preserved WAV/WebM MIME types, response
//! byte limit), and Google Cloud Text-to-Speech (`GoogleTts` + `Signed` +
//! `HttpCredentialSource` + `Observed` credential-blindness).

use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use bytes::Bytes;
use futures::StreamExt;
use rig_core::audio_generation::{AudioEncoding, AudioGenerationRequestBuilder};
use rig_core::driver::{Limits, Model, Signed, StaticBearer};
use rig_core::error::ProviderError;
use rig_core::http_client::{
    BoxedStream, DynHttpClient, HeaderMap, HeaderValue, HttpClientExt, Request, RequestBody,
    Response, StatusCode,
};
use rig_core::providers::google_tts::GoogleTts;
use rig_core::providers::groq;
use rig_core::providers::openai::{GPT_4O_MINI_TTS, OpenAIConfig};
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
        dyn Fn(Request<RequestBody>) -> rig_core::http_client::Result<Response<BoxedStream>>
            + Send
            + Sync,
    >,
}

impl ScriptedHttp {
    fn new(
        responder: impl Fn(Request<RequestBody>) -> rig_core::http_client::Result<Response<BoxedStream>>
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
    ) -> impl std::future::Future<Output = rig_core::http_client::Result<Response<BoxedStream>>>
    + Send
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

fn ok_json(value: &Value) -> rig_core::http_client::Result<Response<BoxedStream>> {
    let bytes = Bytes::from(value.to_string());
    let stream: BoxedStream = Box::pin(futures::stream::iter([Ok(bytes)]));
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
        let stream: BoxedStream = Box::pin(futures::stream::unfold(rx, |mut rx| async move {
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
        let stream: BoxedStream = Box::pin(futures::stream::unfold(rx, |mut rx| async move {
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

/// Google Cloud TTS (`GoogleTts`) signs requests through `Signed` +
/// `HttpCredentialSource`, honors configurable regional/global endpoints,
/// supports Chirp 3 HD and Gemini TTS (`modelName` + `prompt`), decodes WAV
/// bytes, and never leaks credentials into `Observed` telemetry.
#[tokio::test]
async fn google_tts_regional_chirp_gemini_signed_and_credential_blind_observer() -> Result<()> {
    let wav_header = b"RIFF\x24\x00\x00\x00WAVEfmt ";
    let encoded_wav = BASE64_STANDARD.encode(wav_header);
    let http = ScriptedHttp::new(move |_req| ok_json(&json!({"audioContent": encoded_wav})));

    let secret_token = "ya29.super-secret-google-adc-token";
    let mut extra = HeaderMap::new();
    extra.insert("x-test-client", HeaderValue::from_static("rig-tts"));

    let observed_http = Observed::new(
        Signed::new(http.clone(), StaticBearer::new(secret_token)).with_headers(extra),
    );
    let observer = Arc::new(RecordingObserver {
        seen: Mutex::new(Vec::new()),
    });
    let observer_dyn: Arc<dyn Observer> = Arc::clone(&observer) as Arc<dyn Observer>;

    // 1. Regional endpoint + Chirp 3 HD voice.
    let regional_wire = GoogleTts::regional("us")?.with_language("en-US");
    ensure!(regional_wire.base_url == "https://us-texttospeech.googleapis.com/v1");
    let regional_model = Model::new(regional_wire, observed_http.clone());
    let chirp_reply = observing(Arc::clone(&observer_dyn), async {
        regional_model
            .call(AudioGenerationRequestBuilder::new("Hello.", "en-US-Chirp3-HD-Aoede").build())
            .await
    })
    .await?;
    ensure!(chirp_reply.audio.starts_with(b"RIFF"));
    ensure!(chirp_reply.audio.get(8..12) == Some(&b"WAVE"[..]));

    // 2. Global endpoint + Gemini TTS model field + prompt instructions.
    let gemini_wire = GoogleTts::global()
        .with_language("es-US")
        .with_model("gemini-2.5-flash-tts");
    let gemini_model = Model::new(gemini_wire, observed_http);
    let gemini_reply = observing(Arc::clone(&observer_dyn), async {
        gemini_model
            .call(
                AudioGenerationRequestBuilder::new("Hola.", "Aoede")
                    .instructions("Speak slowly.")
                    .build(),
            )
            .await
    })
    .await?;
    ensure!(gemini_reply.audio.starts_with(b"RIFF"));

    let sent = http.captured();
    ensure!(sent.len() == 2);
    if let Some(first) = sent.first() {
        ensure!(first.uri == "https://us-texttospeech.googleapis.com/v1/text:synthesize");
        ensure!(
            first.headers.get(http::header::AUTHORIZATION)
                == Some(&HeaderValue::from_str(&format!("Bearer {secret_token}"))?)
        );
        ensure!(first.headers.get("x-test-client") == Some(&HeaderValue::from_static("rig-tts")));
        let body: Value = serde_json::from_slice(&first.body_bytes)?;
        ensure!(body.pointer("/voice/name") == Some(&json!("en-US-Chirp3-HD-Aoede")));
        ensure!(body.pointer("/voice/languageCode") == Some(&json!("en-US")));
        ensure!(body.pointer("/voice/modelName").is_none());
        ensure!(body.pointer("/audioConfig/audioEncoding") == Some(&json!("LINEAR16")));
    }
    if let Some(second) = sent.get(1) {
        ensure!(second.uri == "https://texttospeech.googleapis.com/v1/text:synthesize");
        let body: Value = serde_json::from_slice(&second.body_bytes)?;
        ensure!(body.pointer("/voice/modelName") == Some(&json!("gemini-2.5-flash-tts")));
        ensure!(body.pointer("/voice/name") == Some(&json!("Aoede")));
        ensure!(body.pointer("/input/prompt") == Some(&json!("Speak slowly.")));
    }

    // Observer MUST NEVER record the bearer credential header.
    let recorded = observer
        .seen
        .lock()
        .map(|g| g.join("\n"))
        .unwrap_or_default();
    ensure!(!recorded.is_empty(), "observer should have seen HTTP calls");
    ensure!(
        !recorded.contains(secret_token),
        "observer leaked credential token: {recorded}"
    );

    Ok(())
}
