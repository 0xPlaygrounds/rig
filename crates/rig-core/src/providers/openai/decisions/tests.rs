use super::*;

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
            "refusal": {"message": "policy"}, "vendor": "PRIVATE"
        }]
    }));
    assert!(response.is_ok_and(|r| {
        matches!(r.answers.first(), Some(Answer::Refusal { reason: Some(s), .. }) if s == "policy")
            && r.extra.get("vendor") == Some(&json!("root"))
            && !format!("{r:?}").contains("PRIVATE")
    }));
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
            json!({"cached_input_tokens": 7, "input_tokens_details": {"cached_tokens": invalid}}),
            json!({"input_tokens_details": {"cache_write_tokens": invalid}}),
            json!({"output_tokens_details": {"reasoning_tokens": invalid}}),
            json!({"input_tokens_details": invalid}),
        ] {
            assert!(decode(usage).is_err_and(|e| !format!("{e} {e:?}").contains("PRIVATE")));
        }
    }
}
