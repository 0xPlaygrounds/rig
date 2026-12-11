//! Offline HTTP proofs for `rig_core::decision::Decide` and OpenAI's Decisions
//! wire (`P-D1`): mixed question types, boolean vs string choices, per-question
//! refusals, preserved unknown fields, scrubbed HTTP/decode errors, and
//! non-redirect enforcement.

use anyhow::{Result, ensure};
use http::{Response, StatusCode};
use rig_core::completion::message::ImageDetail;
use rig_core::decision::{
    Answer, Choice, ChoiceOption, ChoiceValue, DecisionMessage, DecisionPart, DecisionRequest,
    Evaluate, Query, Question, ScoreLevel,
};
use rig_core::error::FailureClass;
use rig_core::http_client::{Bytes, DynHttpClient, Error as HttpError, HttpClientExt, RequestBody};
use rig_core::providers::openai::OpenAIConfig;
use serde_json::json;

#[derive(Clone)]
struct FixedReplyHttp {
    status: StatusCode,
    body: Bytes,
    location: Option<&'static str>,
}

impl HttpClientExt for FixedReplyHttp {
    fn send(
        &self,
        req: http::Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = std::result::Result<Response<rig_core::http_client::BoxedStream>, HttpError>,
    > + rig_core::wasm_compat::WasmCompatSend
    + 'static {
        let status = self.status;
        let body = self.body.clone();
        let location = self.location;
        let has_no_redirects = req
            .extensions()
            .get::<rig_core::http_client::NoRedirects>()
            .is_some();
        async move {
            if !has_no_redirects {
                return Err(HttpError::permanent("missing NoRedirects extension"));
            }
            let mut builder = Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .header("x-request-id", "req_dec_1");
            if let Some(loc) = location {
                builder = builder.header("location", loc);
            }
            let stream: rig_core::http_client::BoxedStream =
                Box::pin(futures::stream::once(async move { Ok(body) }));
            builder.body(stream).map_err(HttpError::Protocol)
        }
    }
}

#[tokio::test]
async fn openai_decisions_batch_handles_booleans_refusals_images_and_extra_fields() -> Result<()> {
    let reply = json!({
        "model": "gpt-6-luna",
        "answers": [
            {"type": "predicate", "name": "approves_review", "probability": 0.91},
            {
                "type": "choice",
                "name": "next",
                "choice": true,
                "confidence": 0.87,
                "distribution": [
                    {"value": "SAVE", "probability": 0.08},
                    {"value": "ASK", "probability": 0.05},
                    {"value": true, "probability": 0.87}
                ]
            },
            {
                "type": "score",
                "name": "certainty",
                "score": 4.0,
                "confidence": 0.82,
                "distribution": {"1": 0.02, "2": 0.03, "3": 0.1, "4": 0.65, "5": 0.2}
            },
            {"type": "refusal", "name": "blocked", "reason": "policy"}
        ],
        "usage": {
            "input_tokens": 120,
            "input_tokens_details": {"cached_tokens": 64},
            "output_tokens": 0,
            "total_tokens": 120
        },
        "vendor_trace": "kept-verbatim"
    });
    let http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from(serde_json::to_vec(&reply)?),
        location: None,
    });
    let model = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(http)
        .decisions("gpt-6-luna");

    let request = DecisionRequest::new(
        vec![DecisionMessage::user(vec![
            DecisionPart::Text(
                "The person said: yes, that looks right. The screen shows a review.".into(),
            ),
            DecisionPart::Image {
                url: "data:image/jpeg;base64,AA==".into(),
                detail: Some(ImageDetail::Original),
            },
        ])],
        vec![
            Question::predicate(Some("approves_review".into()), "Does the person approve?"),
            Question::choice(
                Some("next".into()),
                "What next?",
                vec![
                    ChoiceOption::new("SAVE"),
                    ChoiceOption::new("ASK"),
                    ChoiceOption::new(true),
                ],
            ),
            Question::score(
                Some("certainty".into()),
                "How certain?",
                (1..=5).map(ScoreLevel::new).collect(),
            ),
            Question::predicate(Some("blocked".into()), "Refused question"),
        ],
    );

    let response = model.call(request).await?;
    ensure!(response.model.as_deref() == Some("gpt-6-luna"));
    ensure!(response.provider_request_id.as_deref() == Some("req_dec_1"));
    ensure!(response.extra.get("vendor_trace") == Some(&json!("kept-verbatim")));
    ensure!(response.answers.len() == 4);

    ensure!(matches!(
        response.answers.first(),
        Some(Answer::Predicate { name: Some(n), probability, .. })
            if n == "approves_review" && (*probability - 0.91).abs() < 1e-9
    ));
    ensure!(matches!(
        response.answers.get(1),
        Some(Answer::Choice { name: Some(n), choice: ChoiceValue::Boolean(true), .. })
            if n == "next"
    ));
    ensure!(matches!(
        response.answers.get(2),
        Some(Answer::Score { name: Some(n), score, .. })
            if n == "certainty" && (*score - 4.0).abs() < 1e-9
    ));
    ensure!(matches!(
        response.answers.get(3),
        Some(Answer::Refusal { name: Some(n), reason: Some(r) })
            if n == "blocked" && r == "policy"
    ));
    ensure!(
        response
            .usage
            .as_ref()
            .is_some_and(|u| u.input_tokens == Some(120) && u.cached_input_tokens == Some(64))
    );
    Ok(())
}

#[tokio::test]
async fn openai_decisions_scrubs_http_prose_decode_values_and_rejects_redirects() -> Result<()> {
    // 1. HTTP 429 with spent-quota body preserves FailureClass::Final while hiding provider prose.
    let secret_prose = "SENSITIVE_PROVIDER_PROSE_DO_NOT_ECHO";
    let quota_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::TOO_MANY_REQUESTS,
        body: Bytes::from(
            json!({"error": {"code": "insufficient_quota", "message": secret_prose}}).to_string(),
        ),
        location: None,
    });
    let quota_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(quota_http)
        .decisions("gpt-6-luna");
    let err = quota_model
        .call(DecisionRequest::new(
            "hi",
            vec![Question::predicate(Some("p".into()), "ok?")],
        ))
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected HTTP error"))?;
    let shown = err.to_string();
    ensure!(shown.contains("429"), "expected status in Display: {shown}");
    ensure!(
        shown.contains("final"),
        "expected failure class in Display: {shown}"
    );
    ensure!(
        !shown.contains(secret_prose),
        "provider prose leaked into Display: {shown}"
    );
    ensure!(err.failure_class() == FailureClass::Final);

    // 2. Malformed JSON decode error reports category + position and never echoes rejected value.
    let secret_token = "SECRET_REJECTED_VALUE_999";
    let bad_json_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from(format!("{{\"answers\": [{secret_token}]}}")),
        location: None,
    });
    let bad_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(bad_json_http)
        .decisions("gpt-6-luna");
    let decode_err = bad_model
        .call(DecisionRequest::new(
            "hi",
            vec![Question::predicate(Some("p".into()), "ok?")],
        ))
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected decode error"))?;
    let decode_shown = decode_err.to_string();
    ensure!(
        decode_shown.contains("syntax") && decode_shown.contains("line 1"),
        "expected category and position: {decode_shown}"
    );
    ensure!(
        !decode_shown.contains(secret_token),
        "rejected value leaked into decode error: {decode_shown}"
    );

    // 3. HTTP 302 redirect fails instead of following.
    let redirect_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::FOUND,
        body: Bytes::from_static(b"redirect prose"),
        location: Some("https://elsewhere.example.com/decisions"),
    });
    let redirect_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(redirect_http)
        .decisions("gpt-6-luna");
    let redirect_err = redirect_model
        .call(DecisionRequest::new(
            "hi",
            vec![Question::predicate(Some("p".into()), "ok?")],
        ))
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected 302 redirect failure"))?;
    ensure!(redirect_err.provider_response_status() == Some(StatusCode::FOUND));
    ensure!(!redirect_err.to_string().contains("redirect prose"));

    // 4. Typed Choice query works directly over OpenAI Decisions.
    let typed_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from(
            json!({
                "model": "gpt-6-luna",
                "answers": [{
                    "type": "choice",
                    "name": "next",
                    "choice": "ADDRESS",
                    "confidence": 0.9,
                    "distribution": {"NAME": 0.1, "ADDRESS": 0.9}
                }]
            })
            .to_string(),
        ),
        location: None,
    });
    let typed_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(typed_http)
        .decisions("gpt-6-luna");
    let query = Choice::from_values(
        "Which field is next?",
        ["NAME".to_owned(), "ADDRESS".to_owned()],
    )?
    .named("next")?;
    let eval = typed_model.evaluate(&"Name saved.", query).await?;
    ensure!(eval.answers.choice == "ADDRESS");
    ensure!(eval.answers.probabilities.get("ADDRESS") == Some(&0.9));
    Ok(())
}
