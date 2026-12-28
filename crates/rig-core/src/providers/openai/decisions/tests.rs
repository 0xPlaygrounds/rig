use super::*;
use serde_json::json;

fn decode_response(value: Value) -> Result<DecisionResponse<Vec<Answer>>, ProviderError> {
    super::decode_response(value.to_string().as_bytes())
}

#[test]
fn repeated_answer_fields_cannot_change_the_interpretation() {
    for fields in [
        r#""type":"refusal","ty\u0070e":"predicate","probability":1"#,
        r#""type":"predicate","probability":"PRIVATE","probability":1"#,
        r#""type":"choice","choice":false,"choice":true"#,
        r#""type":"score","score":-1,"score":1"#,
        r#""type":"score","score":1,"confidence":null,"confidence":1"#,
        r#""type":"score","score":1,"refusal":"PRIVATE","refusal":null"#,
        r#""type":"refusal","reason":"PRIVATE","reason":"policy""#,
        r#""refusal":{"message":"PRIVATE","message":"policy"}"#,
    ] {
        let raw = format!(r#"{{"answers":[{{{fields}}}]}}"#);
        assert!(super::decode_response(raw.as_bytes()).is_err_and(|e| {
            matches!(e, ProviderError::Response(_)) && !format!("{e} {e:?}").contains("PRIVATE")
        }));
    }
    let raw = br#"{"answers":[{"type":"choice","choice":true,"vendor":0,"vendor":1}]}"#;
    assert!(super::decode_response(raw).is_ok_and(|r| {
        r.answers
            .first()
            .is_some_and(|answer| json!(answer.extra()) == json!({"vendor":1}))
    }));
}

#[test]
fn choice_rows_prefer_choice_over_value_before_normalization() {
    let decode = |kind| {
        decode_response(json!({"answers": [{
            "type": kind, "choice": true, "probability": 0.75,
            "distribution": [
                {"value": false, "choice": "true", "probability": 0.25},
                {"choice": true, "value": false, "probability": 0.75}
            ]
        }]}))
    };
    assert!(decode("choice").is_ok_and(|r| matches!(
        r.answers.first(),
        Some(Answer::Choice { distribution: Some(d), .. })
            if d.get(&ChoiceValue::from("true")) == Some(&0.25)
                && d.get(&ChoiceValue::from(true)) == Some(&0.75)
    )));
    assert!(decode("predicate").is_err_and(|e| e.to_string().contains("duplicate_key")));
}

#[test]
fn score_aliases_share_one_integer_domain() {
    for left in ["level", "score", "value"] {
        for right in ["level", "score", "value"] {
            for level in [i64::MIN, -1, 0, i64::MAX] {
                let other = !level;
                let decode = |second: i64| {
                    decode_response(json!({"answers": [{
                        "type": "score", "score": 0,
                        "distribution": [
                            {(left): level, "probability": 0.25},
                            {(right): second, "probability": 0.75}
                        ]
                    }]}))
                };
                assert!(decode(level).is_err_and(|e| e.to_string().contains("duplicate")));
                assert!(decode(other).is_ok_and(|r| matches!(
                    r.answers.first(),
                    Some(Answer::Score { distribution: Some(d), .. })
                        if d.get(&level) == Some(&0.25) && d.get(&other) == Some(&0.75)
                )));
            }
        }
    }
}

#[test]
fn refusal_wins_without_promoting_answer_fields_to_response_metadata() {
    let response = decode_response(json!({
        "vendor": "root",
        "answers": [{
            "type": "choice", "choice": true, "distribution": "invalid",
            "refusal": {"message": "policy", "vendor": [null, "PRIVATE"]}, "vendor": false
        }]
    }));
    assert!(response.is_ok_and(|r| {
        matches!(r.answers.first(), Some(Answer::Refusal { reason: Some(s), .. }) if s == "policy")
            && r.answers.first().is_some_and(|a| {
                json!(a.extra())
                    == json!({"vendor": false, "refusal": {"vendor": [null, "PRIVATE"]}})
            })
            && r.extra.get("vendor") == Some(&json!("root"))
            && !format!("{r:?}").contains("PRIVATE")
    }));
}

#[test]
fn refusal_forms_keep_only_extensions_and_prefer_nested_reasons() {
    for (refusal, expected) in [
        (Value::Null, Some("outer")),
        (json!("inner"), Some("inner")),
        (json!({"message":"inner"}), Some("inner")),
        (json!({}), None),
    ] {
        let result = decode_response(json!({"answers":[{
            "type":"refusal", "refusal":refusal, "reason":"outer", "message":"ignored",
            "choice":true, "score":1, "probability":0, "confidence":1, "distribution":false,
            "vendor":"PRIVATE"
        }]}));
        assert!(result.is_ok_and(|r| {
            r.answers.first().is_some_and(|a| {
                matches!(a, Answer::Refusal { reason, .. } if reason.as_deref() == expected)
                    && json!(a.extra()) == json!({"vendor":"PRIVATE"})
                    && !format!("{a:?}").contains("PRIVATE")
            })
        }));
    }
}

#[test]
fn answer_extensions_are_local_and_redacted() {
    for mut answer in [
        json!({"type":"predicate", "probability":0, "refusal":null}),
        json!({"type":"choice", "choice":true, "confidence":null}),
        json!({"type":"score", "score":1, "confidence":0.5}),
        json!({"type":"refusal", "message":"policy"}),
    ] {
        if let Some(fields) = answer.as_object_mut() {
            fields.insert("PRIVATE_KEY".into(), json!({"nested":"PRIVATE_VALUE"}));
        }
        let result = decode_response(json!({"answers":[answer]}));
        assert!(result.is_ok_and(|r| {
            r.extra.is_empty()
                && !format!("{r:#?}").contains("PRIVATE")
                && r.answers.first().is_some_and(|a| {
                    json!(a.extra()) == json!({"PRIVATE_KEY":{"nested":"PRIVATE_VALUE"}})
                })
        }));
    }
}

#[test]
fn usage_selects_the_first_non_null_cache_count_before_validation() {
    for details in [Value::Null, json!({}), json!({"cached_tokens": null})] {
        for flat in [None, Some(0), Some(7)] {
            let usage = decode_usage(&json!({
                "input_tokens": null, "output_tokens": null, "total_tokens": null,
                "input_tokens_details": details, "output_tokens_details": null,
                "cached_input_tokens": flat, "cost": null
            }));
            assert!(usage.is_ok_and(|u| u == Usage::new().cached_input_tokens(flat)));
        }
    }
    for nested in [0, 3, u64::MAX] {
        let usage = decode_usage(&json!({
            "input_tokens_details": {"cached_tokens": nested, "cache_write_tokens": null},
            "output_tokens_details": {"reasoning_tokens": null},
            "cached_input_tokens": "PRIVATE"
        }));
        assert!(usage.is_ok_and(|u| u == Usage::new().cached_input_tokens(nested)));
    }
}

#[test]
fn usage_keeps_reported_zeroes_and_rejects_malformed_counts_without_echoing_them() {
    let decode = |usage: Value| decode_response(json!({"answers": [], "usage": usage}));
    for n in [0, 3] {
        let response = decode(json!({
            "input_tokens": 20, "output_tokens": 8, "cached_input_tokens": 7,
            "input_tokens_details": {"cached_tokens": n, "cache_write_tokens": n},
            "output_tokens_details": {"reasoning_tokens": n}, "cost": 0.125
        }));
        assert!(response.is_ok_and(|r| r.usage.is_some_and(|u| {
            u.cached_input_tokens == Some(n)
                && u.cache_creation_input_tokens == Some(n)
                && u.reasoning_tokens == Some(n)
                && u.total_tokens.is_none()
                && u.cost.is_some_and(|c| c.total == 0.125)
        })));
    }
    for invalid in [
        json!(-1),
        json!(0.5),
        json!("1"),
        json!("PRIVATE"),
        json!(false),
    ] {
        for usage in [
            json!({"output_tokens": invalid}),
            json!({"cached_input_tokens": invalid, "input_tokens_details": {"cached_tokens": null}}),
            json!({"cached_input_tokens": 7, "input_tokens_details": {"cached_tokens": invalid}}),
            json!({"input_tokens_details": {"cache_write_tokens": invalid}}),
            json!({"output_tokens_details": {"reasoning_tokens": invalid}}),
            json!({"input_tokens_details": invalid}),
        ] {
            assert!(decode(usage).is_err_and(|e| !format!("{e} {e:?}").contains("PRIVATE")));
        }
    }
}

#[test]
fn rows_are_checked_without_sorting_the_provider_evidence() {
    let rows = json!([{"value":"true","probability":0.2},{"value":true,"probability":0.8}]);
    let reply =
        json!({"answers":[{"name":"q","type":"choice","choice":true,"probabilities":rows}]});
    let bytes = serde_json::to_vec(&reply).expect("json");
    let modern = super::decode_response(&bytes).expect("modern");
    assert!(
        matches!(modern.answers.first(),Some(Answer::Choice{distribution:Some(d),..}) if d.len()==2)
    );
    assert_eq!(
        modern
            .answers
            .first()
            .and_then(|a| a.extra().get("probabilities")),
        Some(&rows)
    );
    for fields in [
        r#""distribution":null,"probabilities":[]"#,
        r#""probabilities":[],"probabilities":[]"#,
        r#""probabilities":[{"value":true,"probability":0.2},{"value":true,"probability":0.8}]"#,
        r#""probabilities":[{"value":true,"value":false,"probability":0.2}]"#,
    ] {
        let body = format!(r#"{{"answers":[{{"type":"choice","choice":true,{fields}}}]}}"#);
        assert!(super::decode_response(body.as_bytes()).is_err());
    }
}

#[test]
fn partial_batches_preserve_siblings_but_reject_ambiguous_identity() {
    use crate::decision::ChoiceOption;
    let questions = ["a", "b", "c"].map(|name| {
        Question::choice(
            Some(name.into()),
            "select",
            vec![ChoiceOption::new(true), ChoiceOption::new("true")],
        )
    });
    let payload = br#"{"answers":[{"name":"c","type":"choice","choice":true},{"name":"b","type":"choice","choice":"alien"},{"name":"a","type":"choice","choice":"true"}]}"#;
    assert!(
        super::decode_response(payload)
            .expect("frame")
            .checked(Some(&questions), None)
            .is_err()
    );
    let batch = Decisions::decode_partial(&questions, payload).expect("identifiable rows");
    let [a, b, c] = batch.answers.as_slice() else {
        panic!("three rows")
    };
    assert_eq!([a.wire_index, b.wire_index, c.wire_index], [2, 1, 0]);
    assert!(matches!(&a.result,Ok(Answer::Choice{choice:ChoiceValue::String(s),..}) if s=="true"));
    assert!(b.result.is_err());
    assert!(matches!(&c.result,Ok(Answer::Choice{choice,..}) if choice.as_bool()==Some(true)));
    for bad in [
        r#""name":"a""#,
        r#""name":"unknown""#,
        r#""name":"b","name":"b""#,
        r#""name":null"#,
    ] {
        let body = std::str::from_utf8(payload)
            .expect("json")
            .replace(r#""name":"b""#, bad);
        assert!(Decisions::decode_partial(&questions, body.as_bytes()).is_err());
    }
    let malformed = std::str::from_utf8(payload)
        .expect("json")
        .replace(r#""alien""#, "42");
    let batch =
        Decisions::decode_partial(&questions, malformed.as_bytes()).expect("known identities");
    assert_eq!(
        batch
            .answers
            .iter()
            .map(|row| row.result.is_ok())
            .collect::<Vec<_>>(),
        [true, false, true]
    );
}

#[test]
fn ordered_rows_cannot_assign_a_weight_to_two_different_alternatives() {
    use crate::decision::ChoiceOption;
    let questions = [Question::choice(
        Some("q".into()),
        "choose",
        vec![ChoiceOption::new("A"), ChoiceOption::new("B")],
    )];
    let raw = br#"{"answers":[{"type":"choice","name":"q","choice":"A","probabilities":[{"choice":"A","value":"B","probability":1}]}]}"#;
    let response = Decisions::decode_partial(&questions, raw).expect("intact framing");
    assert!(
        response
            .answers
            .first()
            .is_some_and(|row| row.result.is_err())
    );
}

#[test]
fn a_refusal_ignores_rows_in_either_spelling() {
    for rows in [
        r#"{"a":1}"#,
        "7",
        r#"[{"probability":1}]"#,
        r#"[{"value":"a","choice":"b","probability":1}]"#,
    ] {
        for kind in ["distribution", "probabilities"] {
            let body = format!(
                r#"{{"answers":[{{"name":"q","type":"refusal","reason":"no","{kind}":{rows}}}]}}"#
            );
            let reply = super::decode_response(body.as_bytes());
            assert!(
                matches!(
                    reply.as_ref().map(|r| r.answers.as_slice()),
                    Ok([Answer::Refusal { .. }])
                ),
                "{body}: {:?}",
                reply.err()
            );
        }
    }
}

#[test]
fn the_raw_post_carries_the_dialects_own_headers() {
    use crate::wire::Mode;
    let provider = OpenAIConfig::with_key(&crate::providers::copilot::DIALECT, "synthetic")
        .with_base_url("https://unit.invalid/v1");
    let names = |h: &http::HeaderMap| {
        h.keys()
            .map(|k| k.as_str().to_owned())
            .collect::<std::collections::BTreeSet<_>>()
    };
    let wire = Decisions::new(provider.clone(), "m")
        .encode(
            crate::decision::DecisionRequest::new("x", vec![Question::predicate(None, "ok?")]),
            Mode::Unary,
        )
        .expect("encoded");
    let raw = super::post_request(&provider, bytes::Bytes::from_static(b"{}")).expect("request");
    assert_eq!(names(raw.headers()), names(wire.request.headers()));
}

#[test]
fn no_alias_of_any_kind_may_contradict_an_ordered_row() {
    for (answer, row, accepted) in [
        (
            r#""type":"choice","choice":"a""#,
            r#""value":"a","score":99"#,
            false,
        ),
        (
            r#""type":"choice","choice":"a""#,
            r#""score":"b","score":"a","value":"a""#,
            false,
        ),
        (
            r#""type":"score","score":1"#,
            r#""value":1,"choice":"other""#,
            false,
        ),
        (
            r#""type":"score","score":1"#,
            r#""value":1,"level":1,"score":1"#,
            true,
        ),
        (
            r#""type":"choice","choice":"a""#,
            r#""value":"a","rank":7"#,
            true,
        ),
    ] {
        let body =
            format!(r#"{{"answers":[{{{answer},"probabilities":[{{{row},"probability":1}}]}}]}}"#);
        let reply = super::decode_response(body.as_bytes());
        assert_eq!(reply.is_ok(), accepted, "{body}");
    }
}

#[test]
fn a_predicate_distribution_has_only_two_alternatives() {
    let questions = [Question::predicate(Some("q".into()), "ok?")];
    for field in ["distribution", "probabilities"] {
        for (key, accepted) in [("true", true), (r#""false""#, true), (r#""purple""#, false)] {
            let body = format!(
                r#"{{"answers":[{{"name":"q","type":"predicate","probability":0.5,"{field}":[{{"value":{key},"probability":0.5}}]}}]}}"#
            );
            let reply = super::decode_response(body.as_bytes()).expect("readable");
            let checked = reply.checked(Some(&questions), None);
            assert_eq!(checked.is_ok(), accepted, "{body}");
        }
    }
}

#[test]
fn a_typed_rubric_reaches_openai_and_null_content_stays_out() {
    use crate::decision::{ChoiceOption, Query, Score};
    let mut questions = vec![Question::choice(
        None,
        "pick",
        vec![
            ChoiceOption::with_description("a", Value::Null),
            ChoiceOption::with_description("b", json!(["x"])),
        ],
    )];
    let score = Score::new("Risk?", [("low", "fine"), ("high", "stop")]).expect("rubric");
    score.collect(None, &mut questions).expect("question");
    let encoded = super::encode_questions(&questions).expect("valid");
    let [choice, score] = encoded.as_slice() else {
        panic!("two questions")
    };
    assert_eq!(
        choice.get("choices"),
        Some(&json!([{"value":"a"},{"value":"b","description":r#"["x"]"#}]))
    );
    assert_eq!(
        score.get("levels"),
        Some(&json!([{"label":"0","description":"fine"},{"label":"1","description":"stop"}]))
    );
}

/// A reader by position and a reader by name must see the same level.
#[test]
fn a_returned_label_must_name_the_level_at_its_position() {
    use crate::decision::ScoreLevel;
    let named = ["simple", "overloaded"];
    let levels = (0..).zip(named);
    let labelled = levels.map(|(at, name)| ScoreLevel::new(at).with_label(name));
    let labelled = [Question::score(
        Some("q".into()),
        "rate",
        labelled.collect(),
    )];
    let numbered = vec![ScoreLevel::new(0), ScoreLevel::new(1)];
    let numbered = [Question::score(Some("q".into()), "rate", numbered)];
    let accepts = |questions: &[Question], first: Value, second: Value| {
        let rows = json!([
            {"value":0,"label":first,"probability":0.75},
            {"value":1,"label":second,"probability":0.25}
        ]);
        let reply = json!({"answers":[
            {"name":"q","type":"score","score":0.25,"probabilities":rows}
        ]});
        let bytes = serde_json::to_vec(&reply).expect("json");
        let strict = super::decode_response(&bytes).expect("rows");
        let strict = strict.checked(Some(questions), None).is_ok();
        let partial = Decisions::decode_partial(questions, &bytes).expect("framing");
        let partial = partial
            .answers
            .first()
            .is_some_and(|row| row.result.is_ok());
        assert_eq!(strict, partial, "one check serves both");
        strict
    };
    assert!(accepts(&labelled, json!("simple"), json!("overloaded")));
    assert!(!accepts(&labelled, json!("overloaded"), json!("simple")));
    assert!(!accepts(&labelled, json!("simple"), json!("invented")));
    assert!(!accepts(&labelled, json!("simple"), json!(1)));
    // Nobody named these levels, so no name can contradict the question.
    assert!(accepts(&numbered, json!("low"), json!("high")));
    // The provider need not repeat the labels.
    assert!(accepts(&labelled, Value::Null, Value::Null));
    // A refusal holds no distribution for its extra rows to contradict.
    let rows = json!([{"value":0,"label":"overloaded","probability":0.75}]);
    let refused = json!({"answers":[
        {"name":"q","type":"refusal","refusal":"no","probabilities":rows}
    ]});
    let refused = serde_json::to_vec(&refused).expect("json");
    let refused = super::decode_response(&refused).expect("a refusal");
    assert!(refused.checked(Some(&labelled), None).is_ok());
}

#[test]
fn a_null_reason_does_not_hide_the_message() {
    for refusal in [
        json!({"type": "refusal", "reason": null, "message": "policy"}),
        json!({"refusal": {"reason": null, "message": "policy"}}),
    ] {
        let response = decode_response(json!({"answers": [refusal]})).expect("decodes");
        let answer = response.answers.first().expect("an answer");
        let kept = matches!(answer, Answer::Refusal { reason: Some(s), .. } if s == "policy");
        assert!(kept, "{refusal}");
    }
}
