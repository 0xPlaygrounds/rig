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
use rig_core::wasm_compat::WasmBoxedStream;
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
        Output = std::result::Result<
            Response<WasmBoxedStream<'static, Result<Bytes, HttpError>>>,
            HttpError,
        >,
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
            let stream: WasmBoxedStream<'static, Result<Bytes, HttpError>> =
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
        Some(Answer::Refusal { name: Some(n), reason: Some(r), .. })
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

#[tokio::test]
async fn distribution_keys_are_unique_before_and_after_conversion() -> Result<()> {
    let call = |question: Question, answer: &str, distribution: &str| {
        let body = format!(r#"{{"answers":[{{{answer},"distribution":{distribution}}}]}}"#);
        async move {
            OpenAIConfig::new("offline")
                .connect(DynHttpClient::new(FixedReplyHttp {
                    status: StatusCode::OK,
                    body: Bytes::from(body),
                    location: None,
                }))
                .decisions("gpt-6-luna")
                .call(DecisionRequest::new("hi", vec![question]))
                .await
        }
    };
    let score = Question::score(None, "rate", vec![ScoreLevel::new(0), ScoreLevel::new(1)]);
    let selected = r#""type":"score","score":0.5"#;
    for distribution in [
        r#"{"0":0.25,"1":0,"1":0.75}"#,
        r#"{"0":0.25,"01":0,"1":0.75}"#,
        r#"{"-0":0.25,"0":0,"1":0.75}"#,
        r#"[{"level":0,"level":1,"probability":1}]"#,
        r#"[{"level":0,"value":1,"value":0,"probability":1}]"#,
        r#"[{"level":0,"probability":0,"probability":1}]"#,
        r#"[{"level":0,"value":1,"probability":1},{"score":0,"probability":0}]"#,
        r#"null,"distribution":{"0":1}"#,
    ] {
        let result = call(score.clone(), selected, distribution).await;
        ensure!(result.is_err_and(|e| e.to_string().contains("duplicate")));
    }
    for distribution in [
        r#"[{"level":0,"vendor":1,"vendor":2,"probability":1}]"#,
        r#"[{"level":0,"value":1,"probability":1}]"#,
        r#"[{"value":1,"score":0,"probability":1}]"#,
        r#"[{"score":1,"level":0,"probability":1}]"#,
    ] {
        let reply = call(score.clone(), selected, distribution).await?;
        ensure!(matches!(
            reply.answers.first(),
            Some(Answer::Score { distribution: Some(d), .. }) if d.get(&0) == Some(&1.0)
        ));
    }
    let missing = call(score.clone(), selected, r#"[{"probability":1}]"#).await;
    ensure!(missing.is_err_and(|e| e.to_string().contains("missing_field")));
    let reply = call(score.clone(), selected, "null").await?;
    ensure!(matches!(
        reply.answers.first(),
        Some(Answer::Score {
            distribution: None,
            ..
        })
    ));
    let refused = call(score.clone(), r#""refusal":"policy""#, "false").await?;
    ensure!(matches!(
        refused.answers.first(),
        Some(Answer::Refusal { .. })
    ));
    for answer in [
        r#""type":"refusal","reason":"policy","distribution":null"#,
        r#""type":"score","distribution":false,"refusal":"policy""#,
        r#""type":"score","distribution":{},"distribution":[],"refusal":"policy""#,
    ] {
        let reply = call(score.clone(), answer, r#"{"0":0,"0":1}"#).await?;
        ensure!(matches!(
            reply.answers.first(),
            Some(Answer::Refusal { reason: Some(reason), .. }) if reason == "policy"
        ));
    }
    let choice = Question::choice(
        None,
        "pick",
        vec![ChoiceOption::new(true), ChoiceOption::new("true")],
    );
    let selected = r#""type":"choice","choice":true"#;
    let repeated = r#"{"true":0.5,"\u0074rue":0.5}"#;
    let result = call(choice.clone(), selected, repeated).await;
    ensure!(result.is_err_and(|e| e.to_string().contains("duplicate")));
    for distinct in [
        r#"[{"choice":true,"probability":0.1},{"value":"true","probability":0.7}]"#,
        r#"[{"value":"true","choice":true,"probability":0.1},{"value":"true","probability":0.7}]"#,
    ] {
        let reply = call(choice.clone(), selected, distinct).await?;
        ensure!(matches!(
            reply.answers.first(),
            Some(Answer::Choice { distribution: Some(d), .. })
                if d.get(&ChoiceValue::from(true)) == Some(&0.1)
                    && d.get(&ChoiceValue::from("true")) == Some(&0.7)
        ));
    }
    Ok(())
}

#[derive(Clone)]
struct ErrorHttp(fn() -> rig_core::http_client::Error);

impl HttpClientExt for ErrorHttp {
    fn send(
        &self,
        _req: http::Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = Result<
            http::Response<WasmBoxedStream<'static, Result<Bytes, HttpError>>>,
            HttpError,
        >,
    > + rig_core::wasm_compat::WasmCompatSend
    + 'static {
        let err = (self.0)();
        async move { Err(err) }
    }
}

#[tokio::test]
async fn decisions_monster_barring_regressions() -> anyhow::Result<()> {
    // 1. Mixed-choice object distributions resolve by question options, not winner.
    let mixed_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from(
            json!({
                "model": "gpt-6-luna",
                "answers": [
                    {
                        "type": "choice",
                        "name": "mixed_a",
                        "choice": "SAVE",
                        "confidence": 0.6,
                        "distribution": {"SAVE": 0.6, "ASK": 0.3, "true": 0.1}
                    },
                    {
                        "type": "choice",
                        "name": "mixed_b",
                        "choice": true,
                        "confidence": 0.8,
                        "distribution": {"true": 0.8, "false": 0.2}
                    },
                    {
                        "type": "predicate",
                        "name": "null_refusal",
                        "probability": 0.75,
                        "refusal": null
                    }
                ]
            })
            .to_string(),
        ),
        location: None,
    });
    let mixed_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1?tenant=alpha")
        .connect(mixed_http)
        .decisions("gpt-6-luna");
    let mixed_req = DecisionRequest::new(
        "hello",
        vec![
            Question::choice(
                Some("mixed_a".into()),
                "action",
                vec![
                    ChoiceOption::new(ChoiceValue::String("SAVE".into())),
                    ChoiceOption::new(ChoiceValue::String("ASK".into())),
                    ChoiceOption::new(ChoiceValue::Boolean(true)),
                ],
            ),
            Question::choice(
                Some("mixed_b".into()),
                "flag or string",
                vec![
                    ChoiceOption::new(ChoiceValue::Boolean(true)),
                    ChoiceOption::new(ChoiceValue::String("false".into())),
                ],
            ),
            Question::predicate(Some("null_refusal".into()), "ok?"),
        ],
    );
    let mixed_resp = mixed_model.call(mixed_req).await?;
    match mixed_resp.answers.first() {
        Some(Answer::Choice {
            choice,
            distribution: Some(dist),
            ..
        }) => {
            ensure!(*choice == ChoiceValue::String("SAVE".into()));
            ensure!(dist.get(&ChoiceValue::Boolean(true)) == Some(&0.1));
        }
        other => anyhow::bail!("expected mixed_a choice: {other:?}"),
    }
    match mixed_resp.answers.get(1) {
        Some(Answer::Choice {
            choice,
            distribution: Some(dist),
            ..
        }) => {
            ensure!(*choice == ChoiceValue::Boolean(true));
            ensure!(dist.get(&ChoiceValue::Boolean(true)) == Some(&0.8));
            ensure!(dist.get(&ChoiceValue::String("false".into())) == Some(&0.2));
        }
        other => anyhow::bail!("expected mixed_b choice: {other:?}"),
    }
    ensure!(matches!(
        mixed_resp.answers.get(2),
        Some(Answer::Predicate { probability, .. }) if (*probability - 0.75).abs() < 1e-9
    ));

    // 2. Scrubbing covers Display AND Debug on middleware status errors, headers, transport errors,
    //    data decode errors, and typed query refusals.
    let mw_http = DynHttpClient::new(ErrorHttp(|| {
        let mut headers = http::HeaderMap::new();
        if let Ok(val) = http::HeaderValue::from_str("https://evil.test?secret=SENTINEL_HDR") {
            headers.insert(http::header::LOCATION, val);
        }
        rig_core::http_client::Error::non_success_with_details(
            StatusCode::TOO_MANY_REQUESTS,
            headers,
            r#"{"error":{"code":"insufficient_quota","message":"SENTINEL_MW_BODY"}}"#.to_owned(),
        )
    }));
    let mw_err = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(mw_http)
        .decisions("gpt-6-luna")
        .call(DecisionRequest::new(
            "hi",
            vec![Question::predicate(Some("p".into()), "ok?")],
        ))
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected middleware error"))?;
    let mw_display = mw_err.to_string();
    let mw_debug = format!("{mw_err:?}");
    ensure!(!mw_display.contains("SENTINEL_MW_BODY") && !mw_debug.contains("SENTINEL_MW_BODY"));
    ensure!(!mw_display.contains("SENTINEL_HDR") && !mw_debug.contains("SENTINEL_HDR"));
    ensure!(mw_err.failure_class() == FailureClass::Final);

    // Persisted scrubbed_class survives serde round-trip on ProviderResponseError.
    if let rig_core::error::ProviderError::ProviderResponse(ref resp_err) = mw_err {
        let wire_json = serde_json::to_string(resp_err)?;
        let round_trip: rig_core::ProviderResponseError = serde_json::from_str(&wire_json)?;
        ensure!(round_trip.failure_class() == FailureClass::Final);
    } else {
        anyhow::bail!("expected ProviderResponse error");
    }

    // Transport error is scrubbed in both Display and Debug.
    let tx_http = DynHttpClient::new(ErrorHttp(|| {
        rig_core::http_client::Error::permanent("http://internal?token=SENTINEL_TX")
    }));
    let tx_err = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(tx_http)
        .decisions("gpt-6-luna")
        .call(DecisionRequest::new(
            "hi",
            vec![Question::predicate(Some("p".into()), "ok?")],
        ))
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected transport error"))?;
    ensure!(!tx_err.to_string().contains("SENTINEL_TX"));
    ensure!(!format!("{tx_err:?}").contains("SENTINEL_TX"));

    // Valid JSON with rejected unknown answer type never echoes rejected value.
    let data_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from(r#"{"answers":[{"type":"SENTINEL_UNKNOWN_KIND"}]}"#),
        location: None,
    });
    let data_err = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(data_http)
        .decisions("gpt-6-luna")
        .call(DecisionRequest::new(
            "hi",
            vec![Question::predicate(Some("p".into()), "ok?")],
        ))
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected data decode error"))?;
    ensure!(!data_err.to_string().contains("SENTINEL_UNKNOWN_KIND"));
    ensure!(!format!("{data_err:?}").contains("SENTINEL_UNKNOWN_KIND"));

    // Typed query refusal never echoes refusal reason prose.
    let refusal_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from(
            json!({
                "answers": [{"name": "p", "refusal": "SENTINEL_REFUSAL_PROSE"}]
            })
            .to_string(),
        ),
        location: None,
    });
    let refusal_err = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(refusal_http)
        .decisions("gpt-6-luna")
        .evaluate(
            &"hi",
            rig_core::decision::Predicate::new("ok?")?.named("p")?,
        )
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected refusal error"))?;
    ensure!(!refusal_err.to_string().contains("SENTINEL_REFUSAL_PROSE"));
    ensure!(!format!("{refusal_err:?}").contains("SENTINEL_REFUSAL_PROSE"));

    // 3. DecideFold rejects mismatched counts and missing names, and aligns shuffled named answers.
    let shuffled_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from(
            json!({
                "answers": [
                    {"type": "predicate", "name": "b", "probability": 0.2},
                    {"type": "predicate", "name": "a", "probability": 0.9}
                ]
            })
            .to_string(),
        ),
        location: None,
    });
    let shuffled = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(shuffled_http)
        .decisions("gpt-6-luna")
        .call(DecisionRequest::new(
            "hi",
            vec![
                Question::predicate(Some("a".into()), "A?"),
                Question::predicate(Some("b".into()), "B?"),
            ],
        ))
        .await?;
    ensure!(matches!(
        shuffled.answers.first(),
        Some(Answer::Predicate { name: Some(n), probability, .. }) if n == "a" && (*probability - 0.9).abs() < 1e-9
    ));
    ensure!(matches!(
        shuffled.answers.get(1),
        Some(Answer::Predicate { name: Some(n), probability, .. }) if n == "b" && (*probability - 0.2).abs() < 1e-9
    ));

    let misaligned_http = DynHttpClient::new(FixedReplyHttp {
        status: StatusCode::OK,
        body: Bytes::from(
            json!({
                "answers": [
                    {"type": "predicate", "name": "b", "probability": 0.2},
                    {"type": "predicate", "probability": 0.9}
                ]
            })
            .to_string(),
        ),
        location: None,
    });
    let misaligned = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .connect(misaligned_http)
        .decisions("gpt-6-luna")
        .call(DecisionRequest::new(
            "hi",
            vec![
                Question::predicate(Some("a".into()), "A?"),
                Question::predicate(Some("b".into()), "B?"),
            ],
        ))
        .await;
    ensure!(
        misaligned.is_err(),
        "partial-named response must be rejected"
    );

    // 4. Reject non-HTTP(S) schemes, fragments, and userinfo in base URL.
    for bad_base in [
        "ftp://api.example.com/v1",
        "file:///tmp/decisions",
        "https://api.example.com/v1#frag",
        "https://user:pass@api.example.com/v1",
    ] {
        let model = OpenAIConfig::new("sk-test")
            .with_base_url(bad_base)
            .connect(DynHttpClient::new(FixedReplyHttp {
                status: StatusCode::OK,
                body: Bytes::new(),
                location: None,
            }))
            .decisions("gpt-6-luna");
        let err = model
            .call(DecisionRequest::new(
                "hi",
                vec![Question::predicate(Some("p".into()), "ok?")],
            ))
            .await;
        ensure!(
            err.is_err(),
            "expected invalid base URL rejection: {bad_base}"
        );
    }

    Ok(())
}

#[test]
fn source_capture_preserves_labels_without_changing_the_wire_dialect() -> Result<()> {
    use rig_core::wire::{Mode, WireFrame, decode_reply};

    let wire = OpenAIConfig::new("offline").decisions("gpt-6-luna");
    let score = Question::score(None, "rate", vec![ScoreLevel::new(1), ScoreLevel::new(2)]);
    for field in ["distribution", "probabilities"] {
        let row = json!({"type":"score", "score":1, (field):[
            {"level":1, "label":"low", "probability":0.9},
            {"level":2, "label":"high", "probability":0.1}
        ]});
        let body = json!({"answers":[row], "usage":{"future_counter":42}});
        let mut request = DecisionRequest::new("state", vec![score.clone()]);
        let frame = WireFrame::Bytes(serde_json::to_vec(&body)?);
        let decode = |r: &DecisionRequest| {
            decode_reply(&wire, r, Mode::Unary, [frame.clone()]).map_err(|e| anyhow::anyhow!("{e}"))
        };
        let ordinary = decode(&request)?;
        request.source_limit = frame.as_bytes().len();
        let captured = decode(&request)?;
        ensure!(ordinary == captured);
        let sources = captured
            .answers
            .sources()
            .ok_or_else(|| anyhow::anyhow!("missing source"))?;
        ensure!(
            sources
                .read::<serde_json::Value>(0)
                .is_ok_and(|raw| raw == row)
        );
        ensure!(sources.document() == Some(frame.as_bytes()));
        ensure!(
            matches!(captured.answers.first(), Some(Answer::Score { distribution, .. })
            if distribution.is_some() == (field == "distribution"))
        );
    }
    Ok(())
}

#[tokio::test]
async fn sources_follow_questions_not_lossy_projection_outputs() -> Result<()> {
    use rig_core::decision::Predicate;
    use rig_core::wire::{Mode, WireFrame, decode_reply};

    #[derive(serde::Deserialize)]
    struct Extension<'a> {
        tag: &'a str,
        choice: &'a str,
    }
    let row = r#"{"name":"b", "type":"choice","choice":"true","tag":"PRIVATE"}"#;
    let body =
        format!(r#" {{"answers":[{row},{{"name":"a","type":"predicate","probability":5e-1}}]}} "#);
    let config = OpenAIConfig::new("test");
    let wire = config.decisions("gpt-6-luna");
    let model = config
        .connect(DynHttpClient::new(FixedReplyHttp {
            status: StatusCode::OK,
            body: Bytes::from(body.clone()),
            location: None,
        }))
        .decisions("gpt-6-luna");
    let query = Predicate::new("A?")?
        .named("a")?
        .join(Choice::from_values("B?", [true, false])?.named("b")?)
        .map(|(a, b)| a.probability > 0.0 && b.choice);
    let mut questions = Vec::new();
    query.collect(None, &mut questions)?;
    let result = model
        .evaluate_with_sources(&"state", query, body.len())
        .await?;
    ensure!(result.answers && !format!("{result:?}").contains("PRIVATE"));
    let source = result
        .sources()
        .ok_or_else(|| anyhow::anyhow!("missing sources"))?;
    ensure!(source.document() == Some(body.as_bytes()));
    ensure!(source.answer(1) == Some(row.as_bytes()));
    let extension: Extension<'_> = source.read(1)?;
    ensure!(extension.tag == "PRIVATE" && extension.choice == "true");
    ensure!(
        source
            .read::<bool>(1)
            .is_err_and(|e| !format!("{e:?}").contains("PRIVATE"))
    );
    ensure!(source.read::<bool>(2).is_err());
    let id = result.provider_request_id;
    ensure!(id.as_deref() == Some("req_dec_1"));

    let mut request = DecisionRequest::new("state", questions);
    let replay = |request: &DecisionRequest| {
        decode_reply(
            &wire,
            request,
            Mode::Unary,
            [WireFrame::Bytes(body.as_bytes().to_vec())],
        )
    };
    request.source_limit = body.len() - 1;
    let short = replay(&request)?;
    ensure!(short.answers.sources().is_none());
    request.source_limit = body.len();
    let exact = replay(&request)?;
    ensure!(exact == short);
    ensure!(exact.answers.sources().and_then(|s| s.answer(1)) == Some(row.as_bytes()));
    let other = Choice::from_values("Other?", [String::from("x"), String::from("y")])?;
    ensure!(
        other
            .decode(exact.answers.get(1..).unwrap_or_default())
            .is_err()
    );
    Ok(())
}
