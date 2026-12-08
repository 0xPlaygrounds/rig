use super::*;
use crate::decode::DecodeAnswer;
use crate::types::Answer;
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Route {
    Billing,
    Technical,
    Other,
}

#[derive(Serialize, Deserialize)]
struct Batch<R, U, F> {
    route: R,
    urgency: U,
    #[serde(rename = "refund_requested")]
    refund: F,
}
impl<R: Query, U: Query, F: Query> Query for Batch<R, U, F> {
    type Response = Batch<R::Response, U::Response, F::Response>;
    type Output = Batch<R::Output, U::Output, F::Output>;
    fn decode(&self, response: Self::Response) -> Result<Self::Output, ProviderError> {
        Ok(Batch {
            route: self.route.decode(response.route)?,
            urgency: self.urgency.decode(response.urgency)?,
            refund: self.refund.decode(response.refund)?,
        })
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

/// Replays actual Jev traffic and asserts the outbound request as well as typed answers.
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
    let route = route()?;
    let urgency = DynamicScore::new(
        "How soon does the customer ask for action?",
        ["No deadline", "Within a week", "Today"],
    )?;
    let refund = Noul::new("Does the customer explicitly request a refund?")?;
    let client = JevConfig::new("test-token")
        .with_endpoint(server.url("/v1/systemone"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let result = client
        .evaluate(
            &fixture
                .request
                .get("state")
                .ok_or_else(|| anyhow::anyhow!("missing fixture state"))?,
            Batch {
                route: &route,
                urgency: &urgency,
                refund: &refund,
            },
        )
        .await?;
    ensure!(result.answers.route.choice == Route::Billing);
    ensure!(result.answers.route.probabilities.get(&Route::Billing) == Some(&1.0));
    ensure!(result.answers.urgency.score == 2.0);
    ensure!(result.answers.refund.noul == 0.99);
    ensure!(result.model == "jev-1.13.0");
    ensure!(result.provider_request_id.as_deref() == Some("test-request-id"));
    mock.assert_async().await;
    Ok(())
}

/// Local schema invariants cannot be established by provider recordings.
#[test]
fn rejects_duplicate_ids_and_choices() -> anyhow::Result<()> {
    let q = route()?;
    ensure!(matches!(
        validation::request_ids(&serde_json::value::to_raw_value(
            &(&q).named("route")?.join((&q).named("route")?)
        )?),
        Err(ProviderError::Request(_))
    ));
    ensure!(Choice::new("route", [(Route::Billing, "one"), (Route::Billing, "two")]).is_err());
    ensure!(DynamicScore::try_from_iter("rate", ["only one"]).is_err());
    Ok(())
}

/// Mutations test the validation boundary rather than claiming provider behavior.
#[test]
fn rejects_corrupt_answers() -> anyhow::Result<()> {
    let q = route()?;
    for replacement in [
        json!({"type":"noul","noul":0.5}),
        json!({"type":"choice","choice":"unknown","confidence":1.0,"probabilities":{"unknown":1.0}}),
        json!({"type":"choice","choice":"billing","confidence":1.0,"probabilities":{"billing":0.5,"technical":0.0,"other":0.0}}),
        json!({"type":"choice","choice":"billing","confidence":1.2,"probabilities":{"billing":1.0,"technical":0.0,"other":0.0}}),
    ] {
        ensure!(matches!(
            q.decode(serde_json::from_value(replacement)?),
            Err(ProviderError::Response(_))
        ));
    }
    Ok(())
}

/// Credentials must stay redacted even when users debug provider configuration.
#[test]
fn redacts_configuration() -> anyhow::Result<()> {
    let wire = JevConfig::new("sensitive-test-value");
    ensure!(!format!("{wire:?}").contains("sensitive-test-value"));
    ensure!(!serde_json::to_string(&wire)?.contains("sensitive-test-value"));
    Ok(())
}

/// Asymmetric Serde labels can reverse routing before the model is involved.
#[test]
fn rejects_labels_that_decode_to_a_different_variant() {
    #[derive(Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
    enum Asymmetric {
        #[serde(rename(serialize = "first", deserialize = "second"))]
        First,
        #[serde(rename(serialize = "second", deserialize = "first"))]
        Second,
    }
    assert!(matches!(
        Choice::new(
            "choose",
            [(Asymmetric::First, "one"), (Asymmetric::Second, "two")]
        ),
        Err(ProviderError::Request(_))
    ));
}

/// A label `Choice::new` accepts decodes back into its value, string newtypes included.
#[test]
fn accepted_labels_decode_into_their_values() -> anyhow::Result<()> {
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
    struct Team(String);
    fn decodes<T: serde::de::DeserializeOwned + Serialize + Ord + Clone>(
        first: T,
        second: T,
    ) -> anyhow::Result<()> {
        let choice = Choice::new("Choose", [(first.clone(), "One"), (second.clone(), "Two")])?;
        let [Value::String(a), Value::String(b)] = [
            serde_json::to_value(&first)?,
            serde_json::to_value(&second)?,
        ] else {
            anyhow::bail!("labels serialize to strings");
        };
        let answer = choice.decode(serde_json::from_value(json!({
            "type": "choice",
            "choice": a,
            "probabilities": BTreeMap::from([(a.clone(), 0.75), (b, 0.25)]),
            "confidence": 0.5
        }))?)?;
        ensure!(answer.choice == first);
        ensure!(answer.probabilities.get(&second) == Some(&0.25));
        Ok(())
    }
    decodes(Team("billing".into()), Team("other".into()))?;
    decodes("billing".to_owned(), "other".to_owned())?;
    decodes("true".to_owned(), "false".to_owned())?;
    decodes(Route::Billing, Route::Other)
}

#[test]
fn boolean_choices_keep_wire_labels_and_decode_typed_answers() -> anyhow::Result<()> {
    let question = Choice::new("Proceed?", [(true, "Yes"), (false, "No")])?;
    ensure!(
        serde_json::to_value(&question)?
            == json!({
                "type": "choice",
                "instructions": "Proceed?",
                "criteria": {"true": "Yes", "false": "No"}
            })
    );

    for selected in [false, true] {
        let answer = question.decode(Answer::Choice {
            choice: selected.to_string(),
            probabilities: BTreeMap::from([
                (selected.to_string(), 0.75),
                ((!selected).to_string(), 0.25),
            ]),
            confidence: 0.5,
        })?;
        ensure!(answer.choice == selected);
        ensure!(answer.probabilities == BTreeMap::from([(selected, 0.75), (!selected, 0.25)]));
    }
    Ok(())
}

/// Replays structured criteria accepted by Jev, including an undescribed choice.
#[tokio::test]
async fn recorded_structured_batch_into_named_answers() -> anyhow::Result<()> {
    #[derive(Serialize)]
    struct Description<'a> {
        description: &'a str,
        examples: [&'a str; 1],
    }
    #[derive(Serialize)]
    struct Deadline<'a> {
        deadline: &'a str,
    }
    struct Assessment {
        route: ChoiceAnswer<Route>,
        urgency: DynamicScoreAnswer,
        refund: NoulAnswer,
    }
    let fixture: Fixture = serde_json::from_str(include_str!("../fixtures/structured.json"))?;
    let server = httpmock::MockServer::start_async().await;
    let mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST)
                .path("/v1/systemone")
                .json_body(fixture.request.clone());
            then.status(200)
                .header("content-type", "application/json")
                .json_body(fixture.response.clone());
        })
        .await;
    let route = Choice::new(
        json!({"question":"Which team should handle this request?","focus":"Use the customer message"}),
        [
            (
                Route::Billing,
                Some(Description {
                    description: "Charges and refunds",
                    examples: ["duplicate charge"],
                }),
            ),
            (
                Route::Technical,
                Some(Description {
                    description: "Software faults",
                    examples: ["page crashes"],
                }),
            ),
            (Route::Other, None),
        ],
    )?;
    let urgency = DynamicScore::new(
        "How soon does the customer ask for action?",
        [
            Deadline { deadline: "none" },
            Deadline {
                deadline: "within a week",
            },
            Deadline { deadline: "today" },
        ],
    )?;
    let refund = Noul::new(json!({"question":"Does the customer explicitly request a refund?"}))?
        .criteria(
        Description {
            description: "Explicit refund request",
            examples: ["please refund"],
        },
        Description {
            description: "No explicit refund request",
            examples: ["explain this charge"],
        },
    )?;
    let questions = Batch {
        route: &route,
        urgency: &urgency,
        refund: &refund,
    }
    .map(|answer| Assessment {
        route: answer.route,
        urgency: answer.urgency,
        refund: answer.refund,
    });
    let client = JevConfig::new("test-token")
        .with_endpoint(server.url("/v1/systemone"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let state = fixture
        .request
        .get("state")
        .ok_or_else(|| anyhow::anyhow!("missing state"))?;
    // Borrowing allows a static schema to be reused across independent states.
    let result = client.evaluate(state, &questions).await?;
    ensure!(result.answers.route.choice == Route::Billing);
    ensure!(result.answers.urgency.score == 2.0);
    ensure!(result.answers.refund.noul == 0.99);
    let raw: types::Response = serde_json::from_value(fixture.response)?;
    ensure!(
        questions
            .decode(serde_json::from_str(raw.answers.get())?)?
            .route
            .choice
            == Route::Billing
    );
    mock.assert_async().await;
    Ok(())
}

/// Description shape and dynamic counts are local construction invariants.
#[test]
fn validates_description_shapes_and_dynamic_counts() -> anyhow::Result<()> {
    let empty: Vec<(Route, &str)> = Vec::new();
    ensure!(Choice::try_from_iter("choose", empty).is_err());
    ensure!(DynamicScore::try_from_iter("rate", vec!["level"; 11]).is_err());
    ensure!(Noul::new(42).is_err());
    ensure!(
        Noul::new(Value::Null)?
            .criteria(Value::Null, json!(["no evidence"]))
            .is_ok()
    );
    ensure!(questions::state(Value::Null).is_err());
    ensure!(questions::state(json!({"message":"hello"})).is_ok());
    Ok(())
}

/// Replays the full captured decision matrix whose rounded score weights sum to 0.99.
#[tokio::test]
async fn recorded_rounded_probability_matrix() -> anyhow::Result<()> {
    let fixture: Fixture = serde_json::from_str(include_str!("../fixtures/rounded.json"))?;
    let definitions = serde_json::from_value(
        fixture
            .request
            .get("questions")
            .ok_or_else(|| anyhow::anyhow!("missing questions"))?
            .clone(),
    )?;
    let schema = DynamicQuery::new(definitions)?;
    let server = httpmock::MockServer::start_async().await;
    let mock = server
        .mock_async(|when, then| {
            when.method(httpmock::Method::POST)
                .path("/v1/systemone")
                .json_body(fixture.request.clone());
            then.status(200)
                .header("content-type", "application/json")
                .json_body(fixture.response.clone());
        })
        .await;
    let client = JevConfig::new("test-token")
        .with_endpoint(server.url("/v1/systemone"))
        .connect(rig_reqwest::ReqwestClient::default())
        .evaluation();
    let state = fixture
        .request
        .get("state")
        .ok_or_else(|| anyhow::anyhow!("missing state"))?;
    let result = client.evaluate(state, &schema).await?;
    let score = DynamicScoreAnswer::decode(
        result
            .answers
            .get("a0_progress")
            .ok_or_else(|| anyhow::anyhow!("missing progress"))?,
    )?;
    ensure!(score.probabilities == BTreeMap::from([(0, 0.01), (1, 0.23), (2, 0.67), (3, 0.08)]));
    ensure!((score.probabilities.values().sum::<f64>() - 0.99).abs() < 1e-12);
    let actual = serde_json::to_value(&result.answers)?;
    let actual_answers = &actual;
    let recorded_answers = fixture
        .response
        .get("answers")
        .ok_or_else(|| anyhow::anyhow!("missing recorded answers"))?;
    ensure!(actual_answers == recorded_answers);
    mock.assert_async().await;
    Ok(())
}

/// Synthetic edge cases bound the rounding exception without inventing provider traffic.
#[test]
fn bounds_probability_rounding_tolerance() -> anyhow::Result<()> {
    let distribution = |weights: &[f64]| {
        questions::distribution(
            &weights
                .iter()
                .enumerate()
                .map(|(index, weight)| (index.to_string(), *weight))
                .collect(),
        )
    };
    for weights in [
        [0.01, 0.23, 0.67, 0.08],
        [0.02, 0.23, 0.67, 0.09],
        [0.24, 0.24, 0.25, 0.25],
        [0.25, 0.25, 0.26, 0.26],
    ] {
        distribution(&weights)?;
    }
    for weights in [
        vec![0.5, 0.0, 0.0],
        vec![0.24, 0.24, 0.24, 0.25],
        vec![0.241, 0.239, 0.25, 0.26],
        vec![0.0; 255],
        vec![0.01; 105],
        vec![f64::NAN, 1.0],
        vec![f64::INFINITY, 0.0],
        vec![-0.01, 1.01],
    ] {
        ensure!(distribution(&weights).is_err());
    }
    Ok(())
}

#[test]
fn rejects_choice_values_that_are_neither_strings_nor_booleans() {
    #[derive(PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
    #[serde(tag = "kind")]
    enum Tagged {
        One,
        Two,
    }
    assert!(matches!(
        Choice::new("Choose", [(Tagged::One, "One"), (Tagged::Two, "Two")]),
        Err(ProviderError::Request(_))
    ));
    assert!(matches!(
        Choice::new("Choose", [(1u8, "One"), (2u8, "Two")]),
        Err(ProviderError::Request(_))
    ));
}

#[tokio::test]
async fn preserves_http_error_metadata() -> anyhow::Result<()> {
    for status in [429, 529] {
        let server = httpmock::MockServer::start_async().await;
        let mock = server
            .mock_async(|when, then| {
                when.method(httpmock::Method::POST).path("/v1/systemone");
                then.status(status)
                    .header("content-type", "application/json")
                    .header("x-typesafe-request-id", "error-request")
                    .body(r#"{"error":"overloaded"}"#);
            })
            .await;
        let client = JevConfig::new("test-token")
            .with_endpoint(server.url("/v1/systemone"))
            .connect(rig_reqwest::ReqwestClient::default())
            .evaluation();
        let error = client
            .evaluate(&"state", Noul::new("Ready?")?.named("ready")?)
            .await
            .err()
            .ok_or_else(|| anyhow::anyhow!("expected provider error"))?;
        let ProviderError::ProviderResponse(response) = &error else {
            anyhow::bail!("wrong error: {error}");
        };
        ensure!(response.status.map(|s| s.as_u16()) == Some(status));
        ensure!(response.provider_request_id.as_deref() == Some("error-request"));
        ensure!(response.body == r#"{"error":"overloaded"}"#);
        ensure!(error.report().retryable);
        mock.assert_async().await;
    }
    Ok(())
}

#[tokio::test]
async fn rejects_missing_and_extra_response_ids() -> anyhow::Result<()> {
    for answers in [
        json!({}),
        json!({"ready":{"type":"noul","noul":0.8},"extra":{"type":"noul","noul":0.5}}),
    ] {
        let server = httpmock::MockServer::start_async().await;
        let mock = server
            .mock_async(|when, then| {
                when.method(httpmock::Method::POST).path("/v1/systemone");
                then.status(200)
                    .header("content-type", "application/json")
                    .json_body(json!({"model":"test", "answers": answers}));
            })
            .await;
        let client = JevConfig::new("test-token")
            .with_endpoint(server.url("/v1/systemone"))
            .connect(rig_reqwest::ReqwestClient::default())
            .evaluation();
        ensure!(
            matches!(client.evaluate(&"state", Noul::new("Ready?")?.named("ready")?).await,
            Err(ProviderError::Response(message)) if message == "response question IDs differ from request")
        );
        mock.assert_async().await;
    }
    Ok(())
}

#[test]
fn dynamic_query_rejects_invalid_runtime_definitions() -> anyhow::Result<()> {
    ensure!(DynamicQuery::new(BTreeMap::new()).is_err());
    for (id, definition) in [
        ("", json!({"type":"noul","instructions":"Ready?"})),
        (
            "score",
            json!({"type":"score","instructions":"Rate", "criteria":[]}),
        ),
        (
            "score",
            json!({"type":"score","instructions":"Rate", "criteria":["one"]}),
        ),
        (
            "choice",
            json!({"type":"choice","instructions":"Choose", "criteria":{"":"bad", "a":"good"}}),
        ),
        (
            "choice",
            json!({"type":"choice","instructions":"Choose", "criteria":{"a":true, "b":"good"}}),
        ),
        ("gate", json!({"type":"noul","instructions":3})),
        (
            "gate",
            json!({"type":"noul","instructions":"Ready?", "criteria":{"yes":"yes", "no":"no"}}),
        ),
    ] {
        let definition = serde_json::from_value(definition)?;
        ensure!(matches!(
            DynamicQuery::new(BTreeMap::from([(id.into(), definition)])),
            Err(ProviderError::Request(_))
        ));
    }
    Ok(())
}

/// Synthetic contradictions and rounding boundaries cannot be captured as valid provider traffic.
#[test]
fn validates_score_against_distribution() -> anyhow::Result<()> {
    let dynamic = DynamicScore::new("Rate", ["low", "medium", "high", "highest"])?;
    let typed = Score::new(
        "Rate",
        [(0, "low"), (1, "medium"), (2, "high"), (3, "highest")],
    )?;
    for (weights, score, valid) in [
        ([0.0, 0.0, 1.0, 0.0], 0.0, false),
        ([0.0, 0.0, 1.0, 0.0], 2.0, true),
        ([0.01, 0.23, 0.67, 0.08], 1.83, true),
        ([0.02, 0.23, 0.67, 0.09], 1.82 / 1.01, true),
        ([0.0, 0.0, 0.0, 0.99], 3.0, true),
        ([0.0, 0.0, 0.0, 1.0], 2.9, false),
        ([0.0, 0.14, 0.76, 0.1], 1.95, true),
        ([0.01, 0.23, 0.67, 0.08], 2.0, false),
        ([0.1234, 0.2345, 0.3456, 0.2965], 1.82, true),
        ([0.1234, 0.2345, 0.3456, 0.2965], 1.84, false),
    ] {
        let answer = types::Answer::Score {
            score,
            probabilities: weights
                .into_iter()
                .enumerate()
                .map(|(index, weight)| (index.to_string(), weight))
                .collect(),
            legend: ["low", "medium", "high", "highest"]
                .into_iter()
                .enumerate()
                .map(|(index, description)| (index.to_string(), json!(description)))
                .collect(),
            confidence: 0.5,
        };
        ensure!(
            dynamic.decode(answer.clone()).is_ok() == valid,
            "dynamic: {weights:?}, {score}"
        );
        ensure!(
            typed.decode(answer).is_ok() == valid,
            "typed: {weights:?}, {score}"
        );
    }
    Ok(())
}

/// A request the endpoint URL cannot carry fails as a request that could not
/// be built.
#[test]
fn an_unbuildable_request_is_a_request_failure() -> anyhow::Result<()> {
    use rig_core::error::{ErrorKind, ProviderError};
    use rig_core::wire::{Mode, Wire};

    let request = serde_json::from_value(json!({"state": 1, "questions": {}}))?;
    let Err(error) = JevConfig::new("token")
        .with_endpoint("http://bad host")
        .encode(request, Mode::Unary)
    else {
        anyhow::bail!("the request must not build");
    };
    let report = ProviderError::from(error).report();
    ensure!(report.kind == ErrorKind::Request);
    ensure!(!report.retryable);
    ensure!(report.message == "RequestError: invalid uri character");
    Ok(())
}

/// An empty credential or a blank model is refused before a request is
/// built, as a request failure.
#[test]
fn an_empty_credential_or_blank_model_is_refused() -> anyhow::Result<()> {
    use rig_core::error::{ErrorKind, ProviderError};
    use rig_core::wire::{Mode, Wire};

    for config in [JevConfig::new(""), JevConfig::new("token").model(" ")] {
        let request = serde_json::from_value(json!({"state": 1, "questions": {}}))?;
        let Err(error) = config.encode(request, Mode::Unary) else {
            anyhow::bail!("the request must not build");
        };
        let report = ProviderError::from(error).report();
        ensure!(report.kind == ErrorKind::Request);
        ensure!(
            report
                .message
                .contains("credential and model must be nonempty"),
            "{}",
            report.message
        );
    }
    Ok(())
}

/// OpenRouter reports the charge as a bare number of USD beside Jev's
/// counters (recorded from a live call); a cost of another shape is dropped
/// without failing the reply. A serialized response reads back the same.
#[test]
fn reads_openrouter_usage_cost() -> anyhow::Result<()> {
    let reply = |cost: Value| {
        serde_json::from_value::<types::Response>(json!({
            "model": "typesafe/jev-1.13-20260917",
            "answers": {},
            "usage": {"input_tokens": 283, "output_tokens": 20, "cost": cost},
        }))
    };
    let usage = reply(json!(0.000011886))?.usage;
    let tokens = types::Usage::new().input_tokens(283).output_tokens(20);
    ensure!(usage == Some(tokens.cost(rig_core::completion::Cost::from_total(0.000011886))));
    ensure!(reply(json!({"credits": 1}))?.usage == Some(tokens));
    let response = reply(json!(0.000011886))?;
    let again: types::Response = serde_json::from_value(serde_json::to_value(&response)?)?;
    ensure!(again.model == response.model && again.answers.get() == response.answers.get());
    ensure!(again.usage == response.usage);
    Ok(())
}

/// A reloaded configuration keeps its routing preferences, in both forms of
/// each untagged setting, and one stored without them still loads. Only the
/// credential must be supplied again.
#[test]
fn provider_preferences_survive_reloading_the_configuration() -> anyhow::Result<()> {
    use rig_core::providers::openrouter::extension::{
        DataCollection, LatencyThreshold, MaxPrice, PercentileThresholds, ProviderPreferences,
        ProviderSortConfig, ProviderSortStrategy, Quantization, SortPartition, ThroughputThreshold,
    };

    let reload = |config: &JevConfig| -> anyhow::Result<JevConfig> {
        Ok(serde_json::from_value(serde_json::to_value(config)?)?)
    };
    let simple = ProviderPreferences::new()
        .cheapest()
        .preferred_min_throughput(ThroughputThreshold::Simple(5.0))
        .preferred_max_latency(LatencyThreshold::Simple(2.0));
    let detailed = ProviderPreferences::new()
        .zdr(true)
        .data_collection(DataCollection::Deny)
        .only(["typesafe"])
        .sort(ProviderSortConfig::new(ProviderSortStrategy::Latency).partition(SortPartition::None))
        .preferred_min_throughput(ThroughputThreshold::Percentile(
            PercentileThresholds::new().p50(5.0),
        ))
        .preferred_max_latency(LatencyThreshold::Percentile(
            PercentileThresholds::new().p99(2.0),
        ))
        .max_price(MaxPrice::new().prompt(1.0))
        .quantizations([Quantization::Fp8]);
    for preferences in [simple, detailed] {
        let config = JevConfig::new("token").provider(preferences.clone());
        ensure!(reload(&config)? == JevConfig::new("").provider(preferences));
    }
    ensure!(reload(&JevConfig::new("token"))? == JevConfig::new(""));
    Ok(())
}

/// A stored routing preference with a misspelled key fails to load, naming
/// the key, instead of loading without that restriction.
#[test]
fn a_misspelled_provider_preference_fails_to_load() {
    let stored = serde_json::json!({
        "token": "",
        "model": "jev-latest",
        "endpoint": "https://api.typesafe.ai/v1/systemone",
        "provider": { "data_colection": "deny" },
    });
    let error = serde_json::from_value::<JevConfig>(stored).map(|_| ());
    assert!(
        error
            .as_ref()
            .is_err_and(|e| e.to_string().contains("data_colection")),
        "{error:?}"
    );
}

/// A stored configuration with a misspelled top-level key fails to load,
/// naming the key, instead of loading without the restrictions it meant.
#[test]
fn a_misspelled_configuration_key_fails_to_load() {
    let stored = serde_json::json!({
        "token": "[redacted]",
        "model": "jev-latest",
        "endpoint": "https://api.typesafe.ai/v1/systemone",
        "provder": { "data_collection": "deny" },
    });
    let error = serde_json::from_value::<JevConfig>(stored).map(|_| ());
    assert!(
        error
            .as_ref()
            .is_err_and(|e| e.to_string().contains("provder")),
        "{error:?}"
    );
}

/// A stored configuration loads without its credential and refuses to send
/// until one is set again; then its request carries that bearer credential.
#[test]
fn a_reloaded_configuration_sends_once_its_token_is_set() -> anyhow::Result<()> {
    use rig_core::wire::{Mode, Wire};

    let stored = serde_json::to_value(JevConfig::new("stored-token").model("jev-1"))?;
    let loaded: JevConfig = serde_json::from_value(stored)?;
    let request = || serde_json::from_value(json!({"state": 1, "questions": {}}));
    ensure!(loaded.encode(request()?, Mode::Unary).is_err());
    let encoded = loaded
        .with_token("fresh-token")
        .encode(request()?, Mode::Unary)?;
    let authorization = encoded.request.headers().get(http::header::AUTHORIZATION);
    ensure!(authorization.is_some_and(|value| value == "Bearer fresh-token"));
    Ok(())
}
