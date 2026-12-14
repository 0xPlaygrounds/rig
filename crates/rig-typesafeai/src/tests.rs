use std::collections::BTreeMap;

use anyhow::ensure;
use rig_core::error::ProviderError;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openrouter::extension::{DataCollection, ProviderPreferences};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Route {
    Billing,
    Technical,
    Other,
}

struct Batch<R, U, F> {
    route: R,
    urgency: U,
    refund: F,
}

impl<R: Query, U: Query, F: Query> Query for Batch<R, U, F> {
    type Output = Batch<R::Output, U::Output, F::Output>;

    fn collect(&self, _name: Option<&str>, out: &mut Vec<Question>) -> Result<(), ProviderError> {
        self.route.collect(Some("route"), out)?;
        self.urgency.collect(Some("urgency"), out)?;
        self.refund.collect(Some("refund_requested"), out)
    }

    fn decode<'a>(
        &self,
        answers: &'a [Answer],
    ) -> Result<(Self::Output, &'a [Answer]), ProviderError> {
        let (route, answers) = self.route.decode(answers)?;
        let (urgency, answers) = self.urgency.decode(answers)?;
        let (refund, answers) = self.refund.decode(answers)?;
        Ok((
            Batch {
                route,
                urgency,
                refund,
            },
            answers,
        ))
    }
}

fn route() -> Result<Choice<Route>, ProviderError> {
    Choice::new(
        "Which team should handle the customer message?",
        [
            (Route::Billing, "Charges, payments, and refunds"),
            (Route::Technical, "Software faults"),
            (Route::Other, "Anything else"),
        ],
    )
}

#[derive(Deserialize)]
struct Fixture {
    request: Value,
    response: Value,
}

fn fixture() -> Result<Fixture, serde_json::Error> {
    serde_json::from_str(include_str!("../fixtures/triage.json"))
}

/// Replays recorded Jev traffic and asserts exact outbound wire JSON and typed answers.
#[tokio::test]
async fn recorded_mixed_batch() -> anyhow::Result<()> {
    let fixture = fixture()?;
    let server = httpmock::MockServer::start_async().await;
    let mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST)
                .path("/v1/systemone")
                .header("authorization", "Bearer test-token")
                .json_body(fixture.request.clone());
            then.status(200)
                .header("content-type", "application/json")
                .header("x-typesafe-request-id", "test-request-id")
                .json_body(fixture.response.clone());
        })
        .await;
    let client = JevConfig::new("test-token")
        .with_endpoint(server.url("/v1/systemone"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let result = client
        .evaluate(
            &fixture
                .request
                .get("state")
                .ok_or_else(|| anyhow::anyhow!("fixture missing state"))?,
            Batch {
                route: route()?,
                urgency: DynamicScore::new(
                    "How soon does the customer ask for action?",
                    ["No deadline", "Within a week", "Today"],
                )?,
                refund: Predicate::new("Does the customer explicitly request a refund?")?,
            },
        )
        .await?;
    mock.assert_async().await;
    ensure!(result.answers.route.choice == Route::Billing);
    ensure!(result.answers.route.confidence.is_some());
    ensure!((0.0..=2.0).contains(&result.answers.urgency.score));
    ensure!((0.0..=1.0).contains(&result.answers.refund.probability));
    ensure!(result.provider_request_id.as_deref() == Some("test-request-id"));
    Ok(())
}

/// Boolean choices serialize with `"true"`/`"false"` Jev wire labels and decode back as `bool`.
#[tokio::test]
async fn boolean_choices_round_trip_through_jev_wire() -> anyhow::Result<()> {
    let server = httpmock::MockServer::start_async().await;
    let mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST)
                .path("/v1/systemone")
                .json_body(json!({
                    "model": "jev-latest",
                    "state": "Ship now.",
                    "questions": {
                        "proceed": {
                            "type": "choice",
                            "instructions": "Proceed?",
                            "criteria": {"true": "Yes", "false": "No"}
                        }
                    }
                }));
            then.status(200)
                .header("content-type", "application/json")
                .json_body(json!({
                    "model": "jev-latest",
                    "answers": {
                        "proceed": {
                            "type": "choice",
                            "choice": "true",
                            "probabilities": {"true": 0.75, "false": 0.25},
                            "confidence": 0.5
                        }
                    }
                }));
        })
        .await;
    let client = JevConfig::new("test-token")
        .with_endpoint(server.url("/v1/systemone"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let question = Choice::new("Proceed?", [(true, "Yes"), (false, "No")])?.named("proceed")?;
    let result = client.evaluate(&"Ship now.", question).await?;
    mock.assert_async().await;
    ensure!(result.answers.choice);
    ensure!(result.answers.probabilities == BTreeMap::from([(true, 0.75), (false, 0.25)]));
    ensure!(result.answers.confidence == Some(0.5));
    Ok(())
}

/// One typed `Choice` query runs unchanged on both OpenAI Decisions and TypeSafe Jev (`P-D2`).
#[tokio::test]
async fn one_typed_choice_query_evaluates_on_both_openai_and_jev() -> anyhow::Result<()> {
    let server = httpmock::MockServer::start_async().await;
    let openai_mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path("/v1/decisions");
            then.status(200)
                .header("content-type", "application/json")
                .json_body(json!({
                    "model": "gpt-6-luna",
                    "answers": [{
                        "type": "choice",
                        "name": "next",
                        "choice": "ADDRESS",
                        "confidence": 0.85,
                        "distribution": {"NAME": 0.15, "ADDRESS": 0.85}
                    }]
                }));
        })
        .await;
    let jev_mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path("/v1/systemone");
            then.status(200)
                .header("content-type", "application/json")
                .json_body(json!({
                    "model": "jev-latest",
                    "answers": {
                        "next": {
                            "type": "choice",
                            "choice": "ADDRESS",
                            "confidence": 0.85,
                            "probabilities": {"NAME": 0.15, "ADDRESS": 0.85}
                        }
                    }
                }));
        })
        .await;

    let query = Choice::from_values(
        "Which field is next?",
        ["NAME".to_owned(), "ADDRESS".to_owned()],
    )?
    .named("next")?;
    let state = "Name already recorded.";

    let openai_model = OpenAIConfig::new("sk-test")
        .with_base_url(server.url("/v1"))
        .connect(rig_reqwest::ReqwestClient::default())
        .decisions("gpt-6-luna");
    let jev_model = JevConfig::new("jev-test")
        .with_endpoint(server.url("/v1/systemone"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();

    let openai_answer = openai_model.evaluate(&state, &query).await?.answers;
    let jev_answer = jev_model.evaluate(&state, &query).await?.answers;

    openai_mock.assert_async().await;
    jev_mock.assert_async().await;
    ensure!(openai_answer == jev_answer);
    ensure!(openai_answer.choice == "ADDRESS");
    ensure!(openai_answer.probabilities.get("ADDRESS") == Some(&0.85));
    Ok(())
}

#[test]
fn jev_config_redacts_token_rejects_unknown_fields_and_keeps_openrouter_prefs() -> anyhow::Result<()>
{
    let config = JevConfig::new("secret-token").provider(
        ProviderPreferences::new()
            .zdr(true)
            .data_collection(DataCollection::Deny),
    );
    ensure!(!format!("{config:?}").contains("secret-token"));
    let serialized = serde_json::to_string(&config)?;
    ensure!(!serialized.contains("secret-token"));
    let bad: Result<JevConfig, _> = serde_json::from_str(
        r#"{"token":"","model":"jev-latest","endpoint":"https://x","extra_key":1}"#,
    );
    ensure!(bad.is_err());
    Ok(())
}

async fn evaluate_reply<Q: Query>(
    server: &httpmock::MockServer,
    path: &str,
    query: Q,
    answers: &str,
) -> Result<Q::Output, ProviderError> {
    let mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path(path);
            then.status(200)
                .header("content-type", "application/json")
                .body(format!(r#"{{"model":"jev-latest","answers":{answers}}}"#));
        })
        .await;
    let model = JevConfig::new("tok")
        .with_endpoint(server.url(path))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let result = model.evaluate(&"s", query).await;
    mock.assert_async().await;
    result.map(|evaluation| evaluation.answers)
}

fn scrubbed(error: ProviderError) -> bool {
    matches!(error, ProviderError::Response(message) if !message.contains("PRIVATE"))
}

#[test]
fn raw_answer_keeps_empty_probability_and_legend_keys() -> anyhow::Result<()> {
    let raw = json!({
        "type": "score", "score": 0.0, "confidence": 1.0,
        "probabilities": {"": 0.75}, "legend": {"": "low"}
    });
    let answer: types::Answer = serde_json::from_str(&raw.to_string())?;
    ensure!(serde_json::to_value(answer)? == raw);
    Ok(())
}

#[tokio::test]
async fn raw_answers_preserve_members_that_evaluation_must_reject() -> anyhow::Result<()> {
    let server = httpmock::MockServer::start_async().await;
    let query = Predicate::new("ready?")?.named("PRIVATE")?;
    let answer = r#"{"type":"noul","noul":0.5}"#;
    for (path, id) in [("/duplicate", "PRIVATE"), ("/escaped", r"PRIV\u0041TE")] {
        let answers = format!(r#"{{"PRIVATE":{answer},"{id}":{answer}}}"#);
        let body = format!(r#"{{"model":"jev-latest","answers":{answers}}}"#);
        let raw: types::Response = serde_json::from_str(&body)?;
        ensure!(raw.answers.get() == answers);
        ensure!(serde_json::to_string(&raw)?.contains(&answers));
        ensure!(
            evaluate_reply(&server, path, &query, &answers)
                .await
                .is_err_and(scrubbed)
        );
    }
    for (path, answers) in [
        ("/empty", r#"{"":{"type":"noul","noul":0.5}}"#),
        ("/bounds", r#"{"PRIVATE":{"type":"noul","noul":1.01}}"#),
        ("/unknown", r#"{"PRIVATE":{"type":"PRIVATE"}}"#),
    ] {
        ensure!(
            evaluate_reply(&server, path, &query, answers)
                .await
                .is_err_and(scrubbed)
        );
    }
    Ok(())
}

#[tokio::test]
async fn jev_restores_distribution_score_and_mixed_boolean_invariants() -> anyhow::Result<()> {
    let server = httpmock::MockServer::start_async().await;
    let q = Choice::from_values("pick", ["a".to_owned(), "b".to_owned()])?.named("c")?;
    let repeated = r#"{"c":{"type":"choice","choice":"a","confidence":1,
        "probabilities":{"a":-1,"\u0061":0.75,"b":0.25}}}"#;
    ensure!(
        evaluate_reply(&server, "/repeat_choice", &q, repeated)
            .await
            .is_err_and(scrubbed)
    );
    for (path, a, b, confidence) in [
        ("/unnorm", 0.5, 0.0, 0.5),
        ("/nonmax", 0.3, 0.7, 0.7),
        ("/negative", 1.0, -0.01, 0.5),
        ("/confidence", 0.7, 0.3, 1.01),
        ("/precision", 0.701, 0.29, 0.5),
    ] {
        let answers = json!({"c": {
            "type": "choice", "choice": "a", "confidence": confidence,
            "probabilities": {"a": a, "b": b}
        }});
        let result = evaluate_reply(&server, path, &q, &answers.to_string()).await;
        ensure!(result.is_err_and(scrubbed), "{path}");
    }
    let sq = DynamicScore::new("rate", ["low", "high"])?.named("s")?;
    for (path, probabilities, legend) in [
        (
            "/repeat_score",
            r#""0":0,"1":2,"1":1"#,
            r#""0":"low","1":"high""#,
        ),
        (
            "/repeat_legend",
            r#""0":0,"1":1"#,
            r#""0":"low","1":"PRIVATE","\u0031":"high""#,
        ),
    ] {
        let answers = format!(
            r#"{{"s":{{"type":"score","score":1,"confidence":1,
                "probabilities":{{{probabilities}}},"legend":{{{legend}}}}}}}"#
        );
        ensure!(
            evaluate_reply(&server, path, &sq, &answers)
                .await
                .is_err_and(scrubbed)
        );
    }
    for (path, score, high) in [
        ("/bad_score", 99.0, "high"),
        ("/outside", 1.001, "high"),
        ("/mean", 0.5, "high"),
        ("/legend", 1.0, "PRIVATE"),
    ] {
        let answers = json!({"s": {
            "type": "score", "score": score, "confidence": 1.0,
            "probabilities": {"0": 0.0, "1": 1.0}, "legend": {"0": "low", "1": high}
        }});
        let result = evaluate_reply(&server, path, &sq, &answers.to_string()).await;
        ensure!(result.is_err_and(scrubbed), "{path}");
    }
    for (path, low) in [("/under", 0.49), ("/over", 0.51)] {
        let answers = json!({"s": {
            "type": "score", "score": 0.5, "confidence": 1.0,
            "probabilities": {"0": low, "1": 0.5}, "legend": {"0": "low", "1": "high"}
        }});
        let answer = evaluate_reply(&server, path, &sq, &answers.to_string()).await?;
        ensure!(answer.probabilities == BTreeMap::from([(0, low), (1, 0.5)]));
    }

    let model = JevConfig::new("tok")
        .with_endpoint(server.url("/bad_score"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let raw_req = DecisionRequest::new(
        "s",
        vec![Question::score(
            Some("s".into()),
            "rate",
            vec![ScoreLevel::new(10), ScoreLevel::new(20)],
        )],
    );
    ensure!(model.call(raw_req).await.is_err());

    // Mixed [true, "ASK"] choice resolves "true" back to Boolean(true) on Jev.
    let mixed = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path("/mixed");
            then.status(200)
                .header("content-type", "application/json")
                .json_body(json!({
                    "model": "jev-latest",
                    "usage": {"input_tokens": "7", "output_tokens": false, "cost": "0.125"},
                    "metadata": {"fraction": 0.125},
                    "answers": {
                        "m": {
                            "type": "choice",
                            "choice": "true",
                            "confidence": 0.8,
                            "probabilities": {"true": 0.8, "ASK": 0.2}
                        }
                    }
                }));
        })
        .await;
    let mixed_model = JevConfig::new("tok")
        .with_endpoint(server.url("/mixed"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let mixed_resp = mixed_model
        .call(DecisionRequest::new(
            "s",
            vec![Question::choice(
                Some("m".into()),
                "pick",
                vec![
                    ChoiceOption::new(ChoiceValue::Boolean(true)),
                    ChoiceOption::new(ChoiceValue::String("ASK".into())),
                ],
            )],
        ))
        .await?;
    mixed.assert_async().await;
    let usage = mixed_resp
        .usage
        .ok_or_else(|| anyhow::anyhow!("missing usage"))?;
    ensure!(usage.input_tokens == Some(7) && usage.output_tokens.is_none());
    ensure!(usage.cost.map(|cost| cost.total) == Some(0.125));
    ensure!(mixed_resp.extra == BTreeMap::from([("metadata".into(), json!({"fraction": 0.125}))]));
    match mixed_resp.answers.first() {
        Some(Answer::Choice {
            choice,
            distribution: Some(dist),
            ..
        }) => {
            ensure!(*choice == ChoiceValue::Boolean(true));
            ensure!(dist.get(&ChoiceValue::Boolean(true)) == Some(&0.8));
            ensure!(dist.get(&ChoiceValue::String("ASK".into())) == Some(&0.2));
        }
        other => anyhow::bail!("expected mixed boolean choice: {other:?}"),
    }

    Ok(())
}

fn inspection_request(limit: usize) -> DecisionRequest {
    let question = Question::predicate(Some("ready".into()), "Ready?");
    let mut request = DecisionRequest::new("state", vec![question]);
    request.source_limit = limit;
    request
}

fn check_private_error(error: &ProviderError) -> anyhow::Result<()> {
    let report = error.report();
    ensure!(!format!("{report:?} {}", serde_json::to_string(&report)?).contains("PRIVATE"));
    let mut cause: Option<&dyn std::error::Error> = Some(error);
    while let Some(current) = cause {
        ensure!(!format!("{current:?} {current}").contains("PRIVATE"));
        cause = current.source();
    }
    Ok(())
}

#[tokio::test]
async fn inspect_keeps_only_in_budget_rejected_documents_without_rows() -> anyhow::Result<()> {
    let server = httpmock::MockServer::start_async().await;
    let row = r#"{"type":"noul","noul":3e-1,"note":"PRIVATE"}"#;
    for (path, body) in [
        (
            "/malformed",
            r#" {"model":"PRIVATE","answers": "#.to_owned(),
        ),
        (
            "/duplicate",
            format!(r#"{{"model":"jev","answers":{{"ready":{row},"re\u0061dy":{row}}}}}"#),
        ),
        (
            "/empty",
            format!(r#"{{"model":"jev","answers":{{"":{row}}}}}"#),
        ),
        (
            "/wrong-id",
            format!(r#" {{"model":"jev","answers":{{"PRIVATE":{row}}}}} "#),
        ),
    ] {
        let mock = server
            .mock_async(|when, then| {
                when.method(httpmock::Method::POST).path(path);
                then.status(200)
                    .header("content-type", "application/json")
                    .body(body.clone());
            })
            .await;
        let model = JevConfig::new("tok")
            .with_endpoint(server.url(path))
            .connect(rig_reqwest::ReqwestClient::default())
            .evaluation();
        let Err(ordinary) = model.call(inspection_request(0)).await else {
            anyhow::bail!("ordinary call accepted {path}");
        };
        for limit in [0, body.len() - 1, body.len()] {
            let (result, rejected) = model.inspect(inspection_request(limit)).await;
            let Err(error) = result else {
                anyhow::bail!("inspection accepted {path}");
            };
            ensure!(matches!(error, ProviderError::Response(_)));
            ensure!(error.to_string() == ordinary.to_string());
            check_private_error(&error)?;
            ensure!(!format!("{rejected:?}").contains("PRIVATE"));
            ensure!(rejected.is_some() == (limit == body.len()));
            if let Some(source) = rejected {
                ensure!(source.document() == Some(body.as_bytes()));
                ensure!(source.answer(0).is_none());
            }
        }
        mock.assert_calls_async(4).await;
    }
    Ok(())
}

#[tokio::test]
async fn http_rejection_keeps_verdict_and_wait_but_no_evidence() -> anyhow::Result<()> {
    use std::time::{Duration, SystemTime};

    let server = httpmock::MockServer::start_async().await;
    let body = r#"{"error":{"type":"insufficient_quota","message":"PRIVATE"}}"#;
    let mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path("/quota");
            then.status(429)
                .header("content-type", "application/json")
                .header("x-typesafe-request-id", "PRIVATE-id")
                .header("retry-after", "7")
                .body(body);
        })
        .await;
    let model = JevConfig::new("tok")
        .with_endpoint(server.url("/quota"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let (result, rejected) = model.inspect(inspection_request(body.len())).await;
    mock.assert_async().await;
    ensure!(rejected.is_none());
    let Err(error) = result else {
        anyhow::bail!("accepted quota rejection");
    };
    check_private_error(&error)?;
    ensure!(error.provider_response_headers().is_none());
    ensure!(error.provider_request_id().is_none());
    let report = error.report();
    ensure!(report.http_status == Some(429));
    ensure!(report.failure_class() == rig_core::error::FailureClass::Final);
    ensure!(report.retry_after(SystemTime::now()) == Some(Duration::from_secs(7)));
    Ok(())
}

#[test]
fn keyed_source_is_not_sorted_or_request_position() -> anyhow::Result<()> {
    use rig_core::wire::{Mode, WireFrame, decode_reply};

    let row = r#"{ "type":"noul","noul":3e-1,"note":"PRIVATE"}"#;
    let body = format!(
        r#"{{"model":"jev","answers":{{"b":{row},"c":{{"type":"noul","noul":1}},"a":{{"type":"noul","noul":0}}}}}}"#
    );
    let questions = ["c", "a", "b"]
        .into_iter()
        .map(|id| Question::predicate(Some(id.into()), "Yes?"))
        .collect();
    let mut request = DecisionRequest::new("state", questions);
    request.source_limit = body.len();
    let reply = decode_reply(
        &JevConfig::new("test"),
        &request,
        Mode::Unary,
        [WireFrame::Bytes(body.as_bytes().to_vec())],
    )?;
    ensure!(!format!("{reply:?}").contains("PRIVATE"));
    ensure!(reply.answers.last().and_then(Answer::name) == Some("b"));
    let source = reply
        .answers
        .sources()
        .ok_or_else(|| anyhow::anyhow!("missing source"))?;
    ensure!(source.document() == Some(body.as_bytes()));
    ensure!(source.answer(2) == Some(row.as_bytes()));
    Ok(())
}
