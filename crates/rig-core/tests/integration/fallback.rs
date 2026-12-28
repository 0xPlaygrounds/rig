//! Proof `P-T8`: `Fallback` layer switches once from `primary` to `secondary`
//! with ONLY the `model` field changed on 503, 429, transport drop (and 404
//! when configured), never falls back on an invalid/corrupt reply, and never
//! falls back twice.

use rig_core::wasm_compat::WasmCompatSend;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use bytes::Bytes;
use http::{Request, Response, StatusCode};
use rig_core::completion::CompletionRequest;
use rig_core::driver::Fallback;
use rig_core::error::{FailureClass, ProviderError};
use rig_core::http_client::{self, DynHttpClient, Error, HttpClientExt, RequestBody, ResponseBody};
use rig_core::providers::openai::OpenAIConfig;
use serde_json::Value;

enum ReplyAction {
    Response(StatusCode, Bytes),
    TransportDrop,
}

#[derive(Clone)]
struct FallbackHttp {
    actions: Arc<Mutex<VecDeque<ReplyAction>>>,
    bodies: Arc<Mutex<Vec<Value>>>,
    paths: Arc<Mutex<Vec<String>>>,
}

impl FallbackHttp {
    fn new(actions: Vec<ReplyAction>) -> Self {
        Self {
            actions: Arc::new(Mutex::new(VecDeque::from(actions))),
            bodies: Arc::new(Mutex::new(Vec::new())),
            paths: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn bodies(&self) -> Vec<Value> {
        self.bodies.lock().map(|g| g.clone()).unwrap_or_default()
    }

    fn paths(&self) -> Vec<String> {
        self.paths.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl HttpClientExt for FallbackHttp {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let actions = Arc::clone(&self.actions);
        let bodies = Arc::clone(&self.bodies);
        let paths = Arc::clone(&self.paths);
        async move {
            if let Ok(mut g) = paths.lock() {
                g.push(req.uri().path().to_owned());
            }
            if let RequestBody::Bytes(bytes) = req.body()
                && let Ok(val) = serde_json::from_slice::<Value>(bytes)
                && let Ok(mut g) = bodies.lock()
            {
                g.push(val);
            }
            let action = actions
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or(ReplyAction::TransportDrop);
            match action {
                ReplyAction::Response(status, body) => Ok(Response::builder()
                    .status(status)
                    .header("content-type", "application/json")
                    .body(ResponseBody::Complete(body))?),
                ReplyAction::TransportDrop => {
                    Err(http_client::Error::transient("connection reset"))
                }
            }
        }
    }
}

fn chat_ok(model: &str, text: &str) -> Bytes {
    Bytes::from(
        serde_json::json!({
            "id": "chatcmpl-fb",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        })
        .to_string(),
    )
}

fn assert_only_model_changed(first: &Value, second: &Value) -> Result<()> {
    ensure!(first.get("model").and_then(Value::as_str) == Some("primary"));
    ensure!(second.get("model").and_then(Value::as_str) == Some("secondary"));
    let mut normalized_first = first.clone();
    let mut normalized_second = second.clone();
    if let Some(obj) = normalized_first.as_object_mut() {
        obj.insert("model".into(), Value::String("SAME".into()));
    }
    if let Some(obj) = normalized_second.as_object_mut() {
        obj.insert("model".into(), Value::String("SAME".into()));
    }
    ensure!(
        normalized_first == normalized_second,
        "fallback changed fields other than `model`:\nfirst={first}\nsecond={second}"
    );
    Ok(())
}

#[test]
fn matching_checks_the_error_not_the_remaining_models() {
    let policy = Fallback::to(Vec::<rig_core::DynModel<rig_core::operation::Completion>>::new())
        .on([FailureClass::Timeout])
        .on_status([404]);
    assert!(policy.matches(&ProviderError::TimedOut(std::time::Duration::ZERO)));
    assert!(policy.matches(&ProviderError::from_http_response(
        StatusCode::NOT_FOUND,
        ""
    )));
    assert!(!policy.matches(&ProviderError::from_http_response(
        StatusCode::TOO_MANY_REQUESTS,
        ""
    )));
    assert!(!policy.matches(&ProviderError::from_provider_body("404")));
}

#[tokio::test]
async fn fallback_triggers_on_503_429_transport_drop_and_404_but_never_on_corrupt_reply()
-> Result<()> {
    let fallback_layer = |client: &rig_core::providers::openai::OpenAI| {
        Fallback::to([client.chat("secondary")])
            .on([
                FailureClass::Transport,
                FailureClass::Overloaded,
                FailureClass::RateLimited,
                FailureClass::Timeout,
            ])
            .on_status([404])
    };

    // 1. 503 -> falls back once to secondary with ONLY `model` changed.
    for (label, first_action) in [
        (
            "503",
            ReplyAction::Response(
                StatusCode::SERVICE_UNAVAILABLE,
                Bytes::from_static(br#"{"error":{"message":"overloaded"}}"#),
            ),
        ),
        (
            "429",
            ReplyAction::Response(
                StatusCode::TOO_MANY_REQUESTS,
                Bytes::from_static(br#"{"error":{"message":"rate limit"}}"#),
            ),
        ),
        ("transport_drop", ReplyAction::TransportDrop),
        (
            "404",
            ReplyAction::Response(
                StatusCode::NOT_FOUND,
                Bytes::from_static(br#"{"error":{"message":"model not found"}}"#),
            ),
        ),
    ] {
        let http = FallbackHttp::new(vec![
            first_action,
            ReplyAction::Response(StatusCode::OK, chat_ok("secondary", "from-secondary")),
        ]);
        let client = OpenAIConfig::new("sk-test")
            .with_base_url("https://example.test/v1")
            .connect(DynHttpClient::new(http.clone()));
        let model = client.chat("primary").layer(fallback_layer(&client));
        let resp = model
            .call(CompletionRequest::new("hello").temperature(0.2))
            .await?;
        ensure!(
            resp.text() == "from-secondary",
            "{label}: expected fallback response"
        );
        let bodies = http.bodies();
        ensure!(
            bodies.len() == 2,
            "{label}: expected 2 sends, got {}",
            bodies.len()
        );
        let first = bodies.first().ok_or_else(|| anyhow::anyhow!("missing 0"))?;
        let second = bodies.get(1).ok_or_else(|| anyhow::anyhow!("missing 1"))?;
        assert_only_model_changed(first, second)?;
    }

    // 2. Corrupt / invalid JSON reply (200 OK) is FailureClass::Final -> NO fallback!
    let corrupt_http = FallbackHttp::new(vec![
        ReplyAction::Response(StatusCode::OK, Bytes::from_static(b"{not valid json")),
        ReplyAction::Response(StatusCode::OK, chat_ok("secondary", "must-not-run")),
    ]);
    let corrupt_client = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(corrupt_http.clone()));
    let corrupt_model = corrupt_client
        .chat("primary")
        .layer(fallback_layer(&corrupt_client));
    let err = corrupt_model.call(CompletionRequest::new("invalid")).await;
    ensure!(err.is_err());
    ensure!(
        corrupt_http.bodies().len() == 1,
        "invalid reply must NOT fall back, saw {} sends",
        corrupt_http.bodies().len()
    );

    // 3. When both primary and secondary fail with 503, NO second fallback happens!
    let both_fail_http = FallbackHttp::new(vec![
        ReplyAction::Response(
            StatusCode::SERVICE_UNAVAILABLE,
            Bytes::from_static(br#"{"error":{"message":"down1"}}"#),
        ),
        ReplyAction::Response(
            StatusCode::SERVICE_UNAVAILABLE,
            Bytes::from_static(br#"{"error":{"message":"down2"}}"#),
        ),
        ReplyAction::Response(StatusCode::OK, chat_ok("secondary", "never-reached")),
    ]);
    let both_fail_client = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(both_fail_http.clone()));
    let both_fail_model = both_fail_client
        .chat("primary")
        .layer(fallback_layer(&both_fail_client));
    let err2 = both_fail_model.call(CompletionRequest::new("both")).await;
    ensure!(err2.is_err());
    ensure!(
        both_fail_http.bodies().len() == 2,
        "a second fallback must never happen, saw {} sends",
        both_fail_http.bodies().len()
    );

    // 4. Decisions fallback uses `wire.with_model` path and changes only `model`.
    let dec_ok = Bytes::from(
        serde_json::json!({
            "id": "dec-fb",
            "model": "secondary-dec",
            "answers": [{"type": "predicate", "name": "ok", "probability": 0.9}]
        })
        .to_string(),
    );
    let dec_http = FallbackHttp::new(vec![
        ReplyAction::Response(
            StatusCode::SERVICE_UNAVAILABLE,
            Bytes::from_static(br#"{"error":{"message":"down"}}"#),
        ),
        ReplyAction::Response(StatusCode::OK, dec_ok),
    ]);
    let dec_client = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(dec_http.clone()));
    let dec_model = dec_client
        .decisions("primary-dec")
        .layer(Fallback::to([dec_client.decisions("secondary-dec")]));
    let dec_resp = dec_model
        .call(rig_core::decision::DecisionRequest::new(
            "fallback decide",
            vec![rig_core::decision::Question::predicate(
                Some("ok".into()),
                "ok?",
            )],
        ))
        .await?;
    ensure!(dec_resp.answers.len() == 1);
    let dec_bodies = dec_http.bodies();
    ensure!(dec_bodies.len() == 2);
    ensure!(
        dec_bodies
            .first()
            .and_then(|v| v.get("model"))
            .and_then(Value::as_str)
            == Some("primary-dec")
    );
    ensure!(
        dec_bodies
            .get(1)
            .and_then(|v| v.get("model"))
            .and_then(Value::as_str)
            == Some("secondary-dec")
    );

    Ok(())
}

fn gemini_ok(model: &str, text: &str) -> Bytes {
    Bytes::from(
        serde_json::json!({
            "modelVersion": model,
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6}
        })
        .to_string(),
    )
}

fn gemini_not_found(model: &str) -> Bytes {
    Bytes::from(
        serde_json::json!({
            "error": {
                "code": 404,
                "message": format!("models/{model} is not found for API version v1beta"),
                "status": "NOT_FOUND"
            }
        })
        .to_string(),
    )
}

fn gemini_image_ok(model: &str) -> Bytes {
    // 1x1 PNG encoded as base64.
    const PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    Bytes::from(
        serde_json::json!({
            "modelVersion": model,
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"inlineData": {"mimeType": "image/png", "data": PNG_B64}}]
                },
                "finishReason": "STOP"
            }]
        })
        .to_string(),
    )
}

#[tokio::test]
async fn gemini_completion_fallback_retargets_url_strips_models_prefix_and_clears_cached_content()
-> Result<()> {
    use rig_core::providers::gemini::GeminiConfig;

    let http = FallbackHttp::new(vec![
        ReplyAction::Response(StatusCode::NOT_FOUND, gemini_not_found("gemini-4-neon")),
        ReplyAction::Response(
            StatusCode::OK,
            gemini_ok("gemini-4-hydrogen", "from-hydrogen"),
        ),
    ]);
    let client = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(http.clone()));
    let mut primary = client.completion("models/gemini-4-neon");
    primary.wire = primary.wire.with_cached_content("cachedContents/neon-only");
    let model = primary.layer(
        Fallback::to([client.completion("gemini-4-hydrogen")]).on([FailureClass::ModelUnavailable]),
    );

    let resp = model.call(CompletionRequest::new("hello")).await?;
    ensure!(resp.text() == "from-hydrogen");
    ensure!(
        http.paths()
            == vec![
                "/v1beta/models/gemini-4-neon:generateContent",
                "/v1beta/models/gemini-4-hydrogen:generateContent",
            ],
        "unexpected Gemini paths: {:?}",
        http.paths()
    );
    let bodies = http.bodies();
    ensure!(bodies.len() == 2);
    let first = bodies.first().ok_or_else(|| anyhow::anyhow!("missing 0"))?;
    let second = bodies.get(1).ok_or_else(|| anyhow::anyhow!("missing 1"))?;
    ensure!(first.get("cachedContent").and_then(Value::as_str) == Some("cachedContents/neon-only"));
    ensure!(
        second.get("cachedContent").is_none(),
        "primary's model-scoped cachedContent leaked onto fallback: {second}"
    );
    Ok(())
}

#[tokio::test]
async fn gemini_image_generation_fallback_works_on_layer_and_dyn_chain() -> Result<()> {
    use rig_core::image_generation::ImageGenerationRequest;
    use rig_core::providers::gemini::GeminiConfig;

    // 1. Single-wire `Model::layer(Fallback)` on Gemini image generation.
    let http = FallbackHttp::new(vec![
        ReplyAction::Response(StatusCode::NOT_FOUND, gemini_not_found("gemini-bad-image")),
        ReplyAction::Response(StatusCode::OK, gemini_image_ok("gemini-3.1-flash-image")),
    ]);
    let img_client = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(http.clone()));
    let img_model = img_client.image_generation("gemini-bad-image").layer(
        Fallback::to([img_client.image_generation("gemini-3.1-flash-image")])
            .on([FailureClass::ModelUnavailable]),
    );
    let req = ImageGenerationRequest {
        prompt: "a fox hacker".to_owned(),
        width: 512,
        height: 512,
        images: Vec::new(),
        additional_params: None,
    };
    let resp = img_model.call(req.clone()).await?;
    ensure!(!resp.image.is_empty());
    ensure!(
        http.paths()
            == vec![
                "/v1beta/models/gemini-bad-image:generateContent",
                "/v1beta/models/gemini-3.1-flash-image:generateContent",
            ],
        "unexpected image paths: {:?}",
        http.paths()
    );

    // 2. Erased `DynModel::layer(Fallback)` across Gemini image models with `on_fallback` hook.
    let http2 = FallbackHttp::new(vec![
        ReplyAction::Response(StatusCode::NOT_FOUND, gemini_not_found("gemini-bad-image")),
        ReplyAction::Response(StatusCode::OK, gemini_image_ok("gemini-3.1-flash-image")),
    ]);
    let client = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(http2.clone()));
    let events: Arc<Mutex<Vec<(String, String, FailureClass)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&events);
    let chain = client.image_generation("gemini-bad-image").erase().layer(
        Fallback::to([client.image_generation("gemini-3.1-flash-image")]).on_fallback(move |ev| {
            if let Ok(mut g) = seen.lock() {
                g.push((
                    ev.from_model.unwrap_or_default().to_owned(),
                    ev.to_model.unwrap_or_default().to_owned(),
                    ev.error.failure_class(),
                ));
            }
        }),
    );
    let resp2 = chain.call(req).await?;
    ensure!(!resp2.image.is_empty());
    ensure!(
        http2.paths()
            == vec![
                "/v1beta/models/gemini-bad-image:generateContent",
                "/v1beta/models/gemini-3.1-flash-image:generateContent",
            ]
    );
    let recorded = events.lock().map(|g| g.clone()).unwrap_or_default();
    ensure!(
        recorded
            == vec![(
                "gemini-bad-image".to_owned(),
                "gemini-3.1-flash-image".to_owned(),
                FailureClass::ModelUnavailable
            )],
        "unexpected fallback events: {recorded:?}"
    );
    Ok(())
}

#[tokio::test]
async fn dyn_fallback_chain_handles_invalid_uri_cross_provider_and_refits_options() -> Result<()> {
    use rig_core::catalog::{Catalog, ModelFacts, ModelSpec, ReasoningSupport};
    use rig_core::completion::{Effort, GenerationOptions};
    use rig_core::providers::gemini::GeminiConfig;
    use rig_core::providers::registry::ProviderId;

    // 1. Typo'd PostHog flag with trailing space fails at Gemini encode() -> falls back to Hydrogen.
    let http = FallbackHttp::new(vec![ReplyAction::Response(
        StatusCode::OK,
        gemini_ok("gemini-4-hydrogen", "saved-from-bad-flag"),
    )]);
    let client = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(http.clone()));
    let chain = client
        .completion("gemini-4-neon ")
        .erase()
        .layer(Fallback::to([client.completion("gemini-4-hydrogen")]));
    let resp = chain.call(CompletionRequest::new("hi")).await?;
    ensure!(resp.text() == "saved-from-bad-flag");
    ensure!(http.paths() == vec!["/v1beta/models/gemini-4-hydrogen:generateContent"]);

    // 2. Cross-provider fallback (Gemini 404 -> OpenAI 200) updates response.provider and fits options.
    let http2 = FallbackHttp::new(vec![
        ReplyAction::Response(StatusCode::NOT_FOUND, gemini_not_found("gemini-4-neon")),
        ReplyAction::Response(StatusCode::OK, chat_ok("plain-openai", "from-openai")),
    ]);
    let gemini_primary = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(http2.clone()))
        .completion("gemini-4-neon")
        .erase();
    let openai_vendor = ProviderId::catalog("openai").ok_or_else(|| anyhow::anyhow!("openai"))?;
    let plain_spec =
        ModelSpec::new(openai_vendor, "plain-openai").with_reasoning(ReasoningSupport::None);
    let mut openai_fallback = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http2.clone()))
        .chat("plain-openai");
    openai_fallback.wire = openai_fallback
        .wire
        .with_facts(ModelFacts::new(plain_spec).with_catalog(Catalog::builtin()));
    let cross = gemini_primary.layer(Fallback::to([openai_fallback]));
    // Request asks for xhigh reasoning (unsupported by plain-openai); fit_options drops it.
    let req =
        CompletionRequest::new("hi").options(GenerationOptions::default().reasoning(Effort::XHigh));
    let resp2 = cross.call(req).await?;
    ensure!(resp2.text() == "from-openai");
    ensure!(
        resp2.provider() == "openai",
        "got provider: {}",
        resp2.provider()
    );
    ensure!(
        http2.paths()
            == vec![
                "/v1beta/models/gemini-4-neon:generateContent",
                "/v1/chat/completions",
            ]
    );

    // 3. Streaming post-commit safety: once first chunk is yielded, mid-stream failure never falls back.
    struct MidStreamDropHttp;
    impl HttpClientExt for MidStreamDropHttp {
        #[allow(clippy::manual_async_fn)]
        fn send(
            &self,
            _req: Request<RequestBody>,
        ) -> impl Future<Output = std::result::Result<Response<ResponseBody>, Error>>
        + WasmCompatSend
        + 'static {
            async move {
                let first = Bytes::from_static(
                    b"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"partial\"}]}}]}\n\n",
                );
                let stream = ResponseBody::stream(futures::stream::iter([
                    Ok(first),
                    Err(http_client::Error::transient("mid-stream drop")),
                ]));
                Ok(Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(stream)?)
            }
        }
    }
    let backup_http = FallbackHttp::new(vec![ReplyAction::Response(
        StatusCode::OK,
        gemini_ok("gemini-4-hydrogen", "must-not-run"),
    )]);
    let primary_stream = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(MidStreamDropHttp))
        .completion("gemini-4-neon")
        .erase();
    let backup_stream = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(backup_http.clone()))
        .completion("gemini-4-hydrogen")
        .erase();
    let stream_chain = primary_stream.layer(Fallback::to([backup_stream]));
    let mut stream = stream_chain.stream(CompletionRequest::new("stream"))?;
    use futures::StreamExt;
    let mut saw_ok = false;
    let mut saw_err = false;
    while let Some(item) = stream.next().await {
        match item {
            Ok(_) => saw_ok = true,
            Err(_) => saw_err = true,
        }
    }
    ensure!(saw_ok && saw_err, "expected partial item then error");
    ensure!(
        backup_http.paths().is_empty(),
        "post-commit failure must never trigger fallback"
    );

    // 4. Retry wait exceeding Deadline falls through to healthy Fallback instead of failing,
    // and fallback candidates honor their own layered RetryPolicy.
    use rig_core::driver::{Backoff, Deadline, RetryPolicy};
    use std::time::Duration;
    let deadline_http = FallbackHttp::new(vec![
        ReplyAction::Response(
            StatusCode::TOO_MANY_REQUESTS,
            Bytes::from_static(br#"{"error":{"message":"slow down","retryDelay":"30s"}}"#),
        ),
        ReplyAction::Response(
            StatusCode::SERVICE_UNAVAILABLE,
            Bytes::from_static(br#"{"error":{"message":"transient blip"}}"#),
        ),
        ReplyAction::Response(
            StatusCode::OK,
            gemini_ok("gemini-4-hydrogen", "recovered-under-deadline"),
        ),
    ]);
    let deadline_client = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(deadline_http.clone()));
    let fallback_with_retry = deadline_client
        .completion("gemini-4-hydrogen")
        .layer(RetryPolicy::new(1).with_backoff(Backoff::fixed(Duration::ZERO)));
    let chained = deadline_client
        .completion("gemini-4-neon")
        .layer(Deadline::total(Duration::from_secs(10)))
        .layer(RetryPolicy::new(2))
        .layer(Fallback::to([fallback_with_retry]));
    let recovered = chained.call(CompletionRequest::new("hello")).await?;
    ensure!(recovered.text() == "recovered-under-deadline");
    ensure!(
        deadline_http.paths()
            == vec![
                "/v1beta/models/gemini-4-neon:generateContent",
                "/v1beta/models/gemini-4-hydrogen:generateContent",
                "/v1beta/models/gemini-4-hydrogen:generateContent",
            ]
    );

    // 5. `into_relay` on a fallback stream emits the winning fallback's Origin, not primary's.
    let relay_http = FallbackHttp::new(vec![
        ReplyAction::Response(StatusCode::NOT_FOUND, gemini_not_found("gemini-4-neon")),
        ReplyAction::Response(
            StatusCode::OK,
            Bytes::from_static(
                b"data: {\"id\":\"chatcmpl-fb\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-5-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"relayed-ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
            ),
        ),
    ]);
    let relay_gemini = GeminiConfig::new("gk-test")
        .with_base_url("https://example.test")
        .connect(DynHttpClient::new(relay_http.clone()))
        .completion("gemini-4-neon")
        .erase();
    let relay_openai = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(relay_http))
        .chat("gpt-5-mini")
        .erase();
    let mut relay = relay_gemini
        .layer(Fallback::to([relay_openai]))
        .stream(CompletionRequest::new("hello"))?
        .into_relay();
    let first = relay.next().await.transpose()?;
    ensure!(
        matches!(
            first,
            Some(rig_core::streaming::Relayed::Origin(ref origin))
                if origin.provider == "openai" && origin.model == "gpt-5-mini"
        ),
        "expected fallback Origin(openai/gpt-5-mini), got: {first:?}"
    );
    Ok(())
}
