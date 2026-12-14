//! Proof `P-T8`: `Fallback` layer switches once from `primary` to `secondary`
//! with ONLY the `model` field changed on 503, 429, transport drop (and 404
//! when configured), never falls back on an invalid/corrupt reply, and never
//! falls back twice.

use rig_core::wasm_compat::WasmBoxedStream;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use bytes::Bytes;
use http::{Request, Response, StatusCode};
use rig_core::completion::CompletionRequest;
use rig_core::driver::Fallback;
use rig_core::error::{FailureClass, ProviderError};
use rig_core::http_client::{self, DynHttpClient, Error, HttpClientExt, RequestBody};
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
}

impl FallbackHttp {
    fn new(actions: Vec<ReplyAction>) -> Self {
        Self {
            actions: Arc::new(Mutex::new(VecDeque::from(actions))),
            bodies: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn bodies(&self) -> Vec<Value> {
        self.bodies.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl HttpClientExt for FallbackHttp {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + Send
    + 'static {
        let actions = Arc::clone(&self.actions);
        let bodies = Arc::clone(&self.bodies);
        async move {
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
                ReplyAction::Response(status, body) => {
                    let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                        Box::pin(futures::stream::iter([Ok(body)]));
                    Ok(Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(stream)?)
                }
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
    let policy = Fallback::to(Vec::<String>::new())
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
    let fallback_layer = || {
        Fallback::to(["secondary"])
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
        let model = OpenAIConfig::new("sk-test")
            .with_base_url("https://example.test/v1")
            .connect(DynHttpClient::new(http.clone()))
            .chat("primary")
            .layer(fallback_layer());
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
    let corrupt_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(corrupt_http.clone()))
        .chat("primary")
        .layer(fallback_layer());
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
    let both_fail_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(both_fail_http.clone()))
        .chat("primary")
        .layer(fallback_layer());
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
    let dec_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(dec_http.clone()))
        .decisions("primary-dec")
        .layer(Fallback::to(["secondary-dec"]));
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
