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
        extra: Default::default(),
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
        extra: Default::default(),
        choice: ChoiceValue::String("true".into()),
        confidence: None,
        distribution: None,
    }])?;
    ensure!(str_ans.choice == "true");

    let enum_q = Choice::from_values("Route?", [Route::Billing, Route::Other])?;
    let (enum_ans, _) = enum_q.decode(&[Answer::Choice {
        name: None,
        extra: Default::default(),
        choice: ChoiceValue::String("billing".into()),
        confidence: Some(0.8),
        distribution: None,
    }])?;
    ensure!(enum_ans.choice == Route::Billing);
    Ok(())
}

#[test]
fn distinct_choice_labels_must_remain_distinct_probability_keys() -> anyhow::Result<()> {
    use std::path::PathBuf;

    let paths = [PathBuf::from("PRIVATE"), PathBuf::from("PRIVATE/")];
    let [a, b] = &paths;
    ensure!(a == b && serde_json::to_value(a)? != serde_json::to_value(b)?);
    let Err(err) = Choice::from_values("Pick", paths) else {
        anyhow::bail!("accepted two labels for one probability key");
    };
    ensure!(!format!("{err} {err:?}").contains("PRIVATE"));

    let keys = [ChoiceValue::from(true), ChoiceValue::from("true")];
    let query = Choice::from_values("Pick", keys.clone())?;
    let [flag, text] = keys;
    let distribution = BTreeMap::from([(flag.clone(), 0.8), (text, 0.2)]);
    let (answer, _) = query.decode(&[Answer::Choice {
        name: None,
        extra: Default::default(),
        choice: flag,
        confidence: None,
        distribution: Some(distribution.clone()),
    }])?;
    ensure!(answer.probabilities == distribution);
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
            extra: Default::default(),
            probability: 0.75,
            distribution: None,
        },
        Answer::Score {
            name: Some("risk".into()),
            extra: Default::default(),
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
fn http_and_live_check_the_same_batches_before_sending() -> anyhow::Result<()> {
    use crate::live::{LiveMachine, LiveSetup};
    use crate::providers::openai::gpt_live::{Delegation, GptLive};

    let wire = OpenAIConfig::new("sk-test").decisions("gpt-6-luna");
    let unnamed = Question::predicate(None, "Ready?");
    let named = unnamed.clone().with_name("sk-private");
    let mut criteria = Vec::new();
    Predicate::new("Ready?")?
        .criteria("yes", "no")?
        .collect(None, &mut criteria)?;
    let [predicate] = criteria.as_slice() else {
        anyhow::bail!("expected one predicate");
    };
    validate_question(predicate)?;
    for (questions, valid) in [
        (vec![], false),
        (vec![unnamed.clone().with_name("")], false),
        (vec![named.clone(), unnamed.clone(), named.clone()], false),
        (vec![unnamed.clone(), named, unnamed], true),
        (criteria, false),
        (
            vec![Question::score(None, "Rate", vec![ScoreLevel::new(1); 2])],
            false,
        ),
    ] {
        let request = DecisionRequest::new("state", questions.clone());
        let http = wire.encode(request, Mode::Unary);
        let live = GptLive::new(LiveSetup {
            model: "gpt-live-1".into(),
            ..LiveSetup::default()
        })
        .with_delegation(Delegation::Decisions {
            model: wire.model.clone(),
            questions,
        })
        .validate_setup();
        ensure!(http.is_ok() == valid && live.is_ok() == valid);
        if let (Err(http), Err(live)) = (http, live) {
            ensure!(live.field == "delegation.questions");
            ensure!(!format!("{http} {live}").contains("sk-private"));
        }
    }
    Ok(())
}

#[test]
fn dynamic_questions_validate_the_effective_name_and_both_criteria() -> anyhow::Result<()> {
    for (id, key, no, valid) in [
        ("q", "false", json!(null), true),
        ("", "false", json!(null), false),
        ("q", "no", json!(null), false),
        ("q", "false", json!(false), false),
    ] {
        let question = Question::Predicate {
            name: Some(String::new()),
            instructions: json!("Ready?"),
            criteria: Some(BTreeMap::from([
                ("true".into(), json!("yes")),
                (key.into(), no),
            ])),
        };
        let query = DynamicQuery::new(BTreeMap::from([(id.into(), question)]));
        ensure!(query.is_ok() == valid);
        if let Ok(query) = query {
            let mut questions = Vec::new();
            query.collect(None, &mut questions)?;
            ensure!(questions.first().and_then(Question::name) == Some(id));
        }
    }
    Ok(())
}

#[test]
fn invalid_descriptions_precede_later_duplicate_labels() {
    for (question, field) in [
        (
            Question::choice(
                None,
                "Pick",
                vec![
                    ChoiceOption::with_description("x", json!(false)),
                    ChoiceOption::new("x"),
                ],
            ),
            "choice description",
        ),
        (
            Question::score(
                None,
                "Rate",
                vec![
                    ScoreLevel::with_description(1, json!(1)),
                    ScoreLevel::new(1),
                ],
            ),
            "score description",
        ),
    ] {
        assert!(validate_question(&question).is_err_and(|e| e.to_string().contains(field)));
    }
}

#[test]
fn runtime_rubrics_and_choices_stop_at_the_first_excess_item() -> anyhow::Result<()> {
    for count in [0_usize, 1, 2, 10, 11, 255, 256, 1000] {
        let mut labels = (0..count).map(|i| (i.to_string(), ()));
        let choice = Choice::try_from_iter("Pick", &mut labels);
        ensure!(choice.is_ok() == (2..=255).contains(&count));
        ensure!(labels.len() == count.saturating_sub(256));

        let mut levels = (0..count).map(|i| i.to_string());
        let score = DynamicScore::try_from_iter("Rate", &mut levels);
        ensure!(score.is_ok() == (2..=10).contains(&count));
        ensure!(levels.len() == count.saturating_sub(11));
    }
    ensure!(Score::new("Rate", [(0, "low"), (0, "high")]).is_err());
    ensure!(DynamicScore::new("Rate", [json!(null), json!(false)]).is_err());
    ensure!(DynamicScore::new(false, ["low", "high"]).is_err());
    Ok(())
}

#[tokio::test]
async fn live_uses_the_http_contract_only_for_the_matching_delegation() -> anyhow::Result<()> {
    use crate::live::tests::Bench;
    use crate::live::{LiveEvent::Native, LiveSetup};
    use crate::providers::openai::gpt_live::GptLiveEvent::{Decided, DecisionFailed, Delegated};
    use crate::providers::openai::gpt_live::{Delegation, GptLive};
    use crate::wire::{WireFrame, decode_reply};

    let wire = OpenAIConfig::new("").decisions("gpt-6-luna");
    let flag = json!({
        "type":"choice", "name":"c", "choice":"true", "distribution":{"true":1.0},
        "trace": [null, "PRIVATE"]
    });
    let predicate = |p: f64| json!({"type":"predicate", "name":"p", "probability":p});
    for (other, expected) in [
        (ChoiceValue::from(false), ChoiceValue::from(true)),
        (ChoiceValue::from("true"), ChoiceValue::from("true")),
    ] {
        let questions = vec![
            Question::predicate(Some("p".into()), "Ready?"),
            Question::choice(
                Some("c".into()),
                "Pick",
                vec![ChoiceOption::new(true), ChoiceOption::new(other)],
            ),
        ];
        let machine = GptLive::new(LiveSetup {
            model: "gpt-live-1".into(),
            voice: Some("marin".into()),
            ..LiveSetup::default()
        })
        .with_decision_source_limit(1024)
        .with_delegation(Delegation::Decisions {
            model: wire.model.clone(),
            questions: questions.clone(),
        });
        let request = DecisionRequest::new("state", questions);
        let mut bench = Bench::open(machine);
        bench.read([json!({"type":"session.started", "session":{"id":"s", "model":"gpt-live-1"}})]);
        for (i, (answers, valid)) in [
            (json!([flag, predicate(0.0)]), true),
            (
                json!([flag, {"name":"p", "refusal":"no", "trace":false}]),
                true,
            ),
            (json!([flag, predicate(-0.1)]), false),
            (json!([flag, predicate(1.2)]), false),
            (json!([flag]), false),
            (
                json!([flag, {"name":"c", "type":"predicate", "probability":0.5}]),
                false,
            ),
            (
                json!([flag, {"name":"p", "type":"choice", "choice":true}]),
                false,
            ),
            (
                json!([predicate(1.0), {"name":"c", "type":"choice", "choice":"unknown"}]),
                false,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let id = format!("delegation_{i}");
            bench.read([json!({
                "type":"session.delegation.created", "delegation":{"id":id, "target":"decisions"}
            })]);
            ensure!(bench.told().iter().any(|event| matches!(event,
                Native(Delegated { delegation, .. }) if delegation == &id
            )));
            if i == 0 {
                bench.read([
                    json!({"type":"decision.completed", "trigger_id":"t", "answers":[flag]}),
                    json!({"type":"decision.completed", "trigger_id":"u", "answers":[predicate(1.2)]}),
                ]);
                let events = bench.told();
                let [
                    Native(Decided { decision, .. }),
                    Native(DecisionFailed {
                        delegation: None, ..
                    }),
                ] = events.as_slice()
                else {
                    anyhow::bail!("triggers must check bounds without applying pending questions");
                };
                ensure!(!decision.answers.is_matched());
                ensure!(matches!(&*decision.answers,
                    [Answer::Choice { choice, .. }] if choice.as_str() == Some("true")
                ));
            }
            let body = json!({"answers":answers});
            let frame = WireFrame::Bytes(serde_json::to_vec(&body)?);
            let offline = decode_reply(&wire, &request, Mode::Unary, [frame]);
            let transport = crate::test_utils::RecordingHttpClient::new(body.to_string());
            let http = OpenAIConfig::new("offline")
                .connect(transport)
                .decisions("gpt-6-luna")
                .call(request.clone())
                .await;
            ensure!(offline.is_ok() == valid && http.is_ok() == valid);
            if let (Ok(recorded), Ok(sent)) = (&offline, &http) {
                ensure!(recorded.answers == sent.answers);
            }
            bench.read([json!({"type":"decision.event", "delegation_id":id,
                "event":{"type":"decision.completed", "decision":body}})]);
            match (http, bench.told().as_slice()) {
                (Ok(reply), [Native(Decided { decision, .. })]) => {
                    ensure!(decision.answers.is_matched());
                    ensure!(decision.answers == reply.answers);
                    ensure!(reply.answers.sources().is_none());
                    let source = decision
                        .answers
                        .sources()
                        .ok_or_else(|| anyhow::anyhow!("no source"))?;
                    ensure!(source.document().is_none());
                    ensure!(source.read::<Value>(1)? == flag);
                    let [first, last] = &*decision.answers else {
                        anyhow::bail!("expected two aligned answers");
                    };
                    ensure!(last.extra().get("trace") == Some(&json!([null, "PRIVATE"])));
                    if matches!(first, Answer::Refusal { .. }) {
                        ensure!(source.read::<Value>(0)?.get("refusal") == Some(&json!("no")));
                        ensure!(first.extra().get("trace") == Some(&json!(false)));
                    } else {
                        ensure!(first.extra().is_empty());
                    }
                    ensure!(!format!("{decision:?}").contains("PRIVATE"));
                    ensure!(matches!(decision.answers.last(), Some(Answer::Choice {
                        choice, distribution: Some(dist), ..
                    }) if choice == &expected && dist.contains_key(&expected)));
                }
                (
                    Err(_),
                    [
                        Native(DecisionFailed {
                            delegation: Some(d),
                            ..
                        }),
                    ],
                ) if d == &id => {}
                _ => anyhow::bail!("HTTP and Live disagreed on case {i}"),
            }
        }
    }
    Ok(())
}

#[test]
fn direct_score_decoders_agree_on_rubric_and_bounds() -> anyhow::Result<()> {
    let typed = Score::new("Rate", [(Risk::Low, "low"), (Risk::High, "high")])?;
    let dynamic = DynamicScore::new("Rate", ["low", "high"])?;
    for (index, p, high, valid) in [
        (1, 1.0, "high", true),
        (-1, 0.5, "high", false),
        (2, 0.5, "high", false),
        (1, f64::NAN, "high", false),
        (1, 1.0, "low", false),
    ] {
        let answers = [Answer::Score {
            name: None,
            extra: Default::default(),
            score: 0.5,
            confidence: Some(1.0),
            distribution: Some(BTreeMap::from([(0, 0.0), (index, p)])),
            legend: Some(BTreeMap::from([(0, json!("low")), (1, json!(high))])),
        }];
        ensure!(typed.decode(&answers).is_ok() == valid);
        ensure!(dynamic.decode(&answers).is_ok() == valid);
        if valid {
            let (a, _) = typed.decode(&answers)?;
            let (b, _) = dynamic.decode(&answers)?;
            ensure!(a.probabilities.get(&Risk::High) == Some(&p));
            ensure!(b.probabilities.get(&1) == Some(&p));
            ensure!(b.legend.get(&1) == Some(&json!("high")));
        }
    }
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
                vec![
                    ScoreLevel::new(0),
                    ScoreLevel::with_description(1, json!({"when": "sure"})),
                ],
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
    ensure!(body.pointer("/questions/1/choices/2") == Some(&json!({"value": true})));
    ensure!(
        body.pointer("/questions/2/levels")
            == Some(&json!([
                {"label": "0"},
                {"label": "1", "description": r#"{"when":"sure"}"#},
            ]))
    );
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
