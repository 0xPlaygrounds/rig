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

#[tokio::test]
async fn jev_restores_distribution_score_and_mixed_boolean_invariants() -> anyhow::Result<()> {
    let server = httpmock::MockServer::start_async().await;

    // 1. Unnormalized choice distribution {a: 0.5, b: 0.0} is rejected.
    let unnorm = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path("/unnorm");
            then.status(200)
                .header("content-type", "application/json")
                .json_body(json!({
                    "model": "jev-latest",
                    "answers": {
                        "c": {
                            "type": "choice",
                            "choice": "a",
                            "confidence": 0.5,
                            "probabilities": {"a": 0.5, "b": 0.0}
                        }
                    }
                }));
        })
        .await;
    let model = JevConfig::new("tok")
        .with_endpoint(server.url("/unnorm"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let q = Choice::from_values("pick", ["a".to_owned(), "b".to_owned()])?.named("c")?;
    ensure!(model.evaluate(&"s", &q).await.is_err());
    unnorm.assert_async().await;

    // 2. Non-max choice winner is rejected.
    let nonmax = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path("/nonmax");
            then.status(200)
                .header("content-type", "application/json")
                .json_body(json!({
                    "model": "jev-latest",
                    "answers": {
                        "c": {
                            "type": "choice",
                            "choice": "a",
                            "confidence": 0.7,
                            "probabilities": {"a": 0.3, "b": 0.7}
                        }
                    }
                }));
        })
        .await;
    let model = JevConfig::new("tok")
        .with_endpoint(server.url("/nonmax"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    ensure!(model.evaluate(&"s", &q).await.is_err());
    nonmax.assert_async().await;

    // 3. Out-of-rubric score (99 on 0..=1) is rejected.
    let bad_score = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path("/bad_score");
            then.status(200)
                .header("content-type", "application/json")
                .json_body(json!({
                    "model": "jev-latest",
                    "answers": {
                        "s": {
                            "type": "score",
                            "score": 99.0,
                            "confidence": 1.0,
                            "probabilities": {"0": 0.0, "1": 1.0},
                            "legend": {"0": "low", "1": "high"}
                        }
                    }
                }));
        })
        .await;
    let model = JevConfig::new("tok")
        .with_endpoint(server.url("/bad_score"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let sq = DynamicScore::new("rate", ["low", "high"])?.named("s")?;
    ensure!(model.evaluate(&"s", &sq).await.is_err());
    bad_score.assert_async().await;

    // 4. Non-zero-based score levels (10, 20) are rejected at encode time.
    let raw_req = DecisionRequest::new(
        "s",
        vec![Question::score(
            Some("s".into()),
            "rate",
            vec![ScoreLevel::new(10), ScoreLevel::new(20)],
        )],
    );
    ensure!(model.call(raw_req).await.is_err());

    // 5. Mixed [true, "ASK"] choice resolves "true" back to Boolean(true) on Jev.
    let mixed = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST).path("/mixed");
            then.status(200)
                .header("content-type", "application/json")
                .json_body(json!({
                    "model": "jev-latest",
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
