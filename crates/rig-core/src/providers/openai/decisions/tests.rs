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
