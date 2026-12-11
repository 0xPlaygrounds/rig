use std::collections::BTreeMap;

use anyhow::ensure;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::*;
use crate::completion::message::ImageDetail;
use crate::providers::openai::OpenAIConfig;
use crate::wire::{Mode, Wire};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Route {
    Billing,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Risk {
    Low,
    Medium,
    High,
}

#[test]
fn choice_value_keeps_boolean_and_string_strictly_distinct() -> anyhow::Result<()> {
    let bool_true: ChoiceValue = serde_json::from_str("true")?;
    let str_true: ChoiceValue = serde_json::from_str("\"true\"")?;
    ensure!(bool_true == ChoiceValue::Boolean(true));
    ensure!(str_true == ChoiceValue::String("true".into()));
    ensure!(bool_true != str_true);
    ensure!(serde_json::to_value(&bool_true)? == json!(true));
    ensure!(serde_json::to_value(&str_true)? == json!("true"));
    Ok(())
}

#[test]
fn typed_choice_supports_booleans_strings_and_enums() -> anyhow::Result<()> {
    let bool_q = Choice::new("Proceed?", [(true, "Yes"), (false, "No")])?;
    let mut qs = Vec::new();
    bool_q.collect(Some("proceed"), &mut qs)?;
    ensure!(qs.len() == 1);
    let answers = [Answer::Choice {
        name: Some("proceed".into()),
        choice: ChoiceValue::Boolean(true),
        confidence: Some(0.9),
        distribution: Some(BTreeMap::from([
            (ChoiceValue::Boolean(true), 0.9),
            (ChoiceValue::Boolean(false), 0.1),
        ])),
    }];
    let (ans, rest) = bool_q.decode(&answers)?;
    ensure!(rest.is_empty());
    ensure!(ans.choice);
    ensure!(ans.probabilities.get(&true) == Some(&0.9));

    let str_q = Choice::new(
        "Literal?",
        [
            ("true".to_owned(), "Literal true"),
            ("false".to_owned(), "Literal false"),
        ],
    )?;
    let (str_ans, _) = str_q.decode(&[Answer::Choice {
        name: None,
        choice: ChoiceValue::String("true".into()),
        confidence: None,
        distribution: None,
    }])?;
    ensure!(str_ans.choice == "true");

    let enum_q = Choice::from_values("Route?", [Route::Billing, Route::Other])?;
    let (enum_ans, _) = enum_q.decode(&[Answer::Choice {
        name: None,
        choice: ChoiceValue::String("billing".into()),
        confidence: Some(0.8),
        distribution: None,
    }])?;
    ensure!(enum_ans.choice == Route::Billing);
    Ok(())
}

#[test]
fn joined_and_mapped_queries_collect_and_decode_in_order() -> anyhow::Result<()> {
    let q = Predicate::new("Approve?")?
        .named("approve")?
        .join(
            Score::new(
                "Risk?",
                [
                    (Risk::Low, "Low"),
                    (Risk::Medium, "Medium"),
                    (Risk::High, "High"),
                ],
            )?
            .named("risk")?,
        )
        .map(|(p, s)| (p.probability, s.score));

    let mut defs = Vec::new();
    q.collect(None, &mut defs)?;
    ensure!(defs.len() == 2);
    ensure!(defs.first().and_then(Question::name) == Some("approve"));
    ensure!(defs.get(1).and_then(Question::name) == Some("risk"));

    let answers = [
        Answer::Predicate {
            name: Some("approve".into()),
            probability: 0.75,
            distribution: None,
        },
        Answer::Score {
            name: Some("risk".into()),
            score: 1.5,
            confidence: Some(0.6),
            distribution: Some(BTreeMap::from([(0, 0.1), (1, 0.5), (2, 0.4)])),
            legend: None,
        },
    ];
    let ((prob, score), rest) = q.decode(&answers)?;
    ensure!(rest.is_empty());
    ensure!((prob - 0.75).abs() < f64::EPSILON);
    ensure!((score - 1.5).abs() < f64::EPSILON);
    Ok(())
}

#[test]
fn image_detail_round_trips_original_and_other() -> anyhow::Result<()> {
    ensure!(serde_json::to_value(ImageDetail::Original)? == json!("original"));
    ensure!(serde_json::to_value(ImageDetail::Other("ultra".into()))? == json!("ultra"));
    let orig: ImageDetail = serde_json::from_str("\"original\"")?;
    let other: ImageDetail = serde_json::from_str("\"ultra\"")?;
    ensure!(orig == ImageDetail::Original);
    ensure!(other == ImageDetail::Other("ultra".into()));
    Ok(())
}

#[test]
fn openai_decisions_wire_encodes_mixed_questions_and_original_image_detail() -> anyhow::Result<()> {
    let wire = OpenAIConfig::new("sk-test")
        .with_base_url("https://api.example.com/v1")
        .decisions("gpt-6-luna");
    let request = DecisionRequest::new(
        vec![DecisionMessage::user(vec![
            DecisionPart::Text("Inspect the page.".into()),
            DecisionPart::Image {
                url: "data:image/jpeg;base64,AA==".into(),
                detail: Some(ImageDetail::Original),
            },
        ])],
        vec![
            Question::predicate(Some("ok".into()), "Looks good?"),
            Question::choice(
                Some("next".into()),
                "Next step?",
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
        ],
    )
    .with_safety_identifier("session-1");

    let encoded = wire.encode(request, Mode::Unary)?;
    ensure!(encoded.request.uri() == "https://api.example.com/v1/decisions");
    ensure!(encoded.scrub_error_body);
    ensure!(
        encoded
            .request
            .extensions()
            .get::<crate::http_client::NoRedirects>()
            .is_some()
    );
    let crate::wire::Body::Bytes(bytes) = encoded.request.body() else {
        anyhow::bail!("expected JSON byte body");
    };
    let body: Value = serde_json::from_slice(bytes)?;
    ensure!(body.pointer("/model") == Some(&json!("gpt-6-luna")));
    ensure!(body.pointer("/safety_identifier") == Some(&json!("session-1")));
    ensure!(body.pointer("/input/0/content/1/detail") == Some(&json!("original")));
    ensure!(body.pointer("/questions/1/choices/2") == Some(&json!(true)));
    ensure!(body.pointer("/questions/2/levels") == Some(&json!([1, 2, 3, 4, 5])));
    Ok(())
}

#[test]
fn openai_decisions_wire_rejects_non_http_base_url() -> anyhow::Result<()> {
    let wire = OpenAIConfig::new("sk-test")
        .with_base_url("not-a-url")
        .decisions("gpt-6-luna");
    let request = DecisionRequest::new("hello", vec![Question::predicate(None, "Ready?")]);
    ensure!(wire.encode(request, Mode::Unary).is_err());
    Ok(())
}
