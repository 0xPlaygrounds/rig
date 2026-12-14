
mod semantic_distribution {
    use super::*;
    use rig_core::decision::Predicate;

    fn transport(body: String) -> DynHttpClient {
        DynHttpClient::new(FixedReplyHttp {
            status: StatusCode::OK,
            body: Bytes::from(body),
            location: None,
        })
    }

    #[tokio::test]
    async fn semantic_distribution_keys() -> Result<()> {
        // Preserve repeated object members until Rig parses the response bytes.
        for (kind, question, selected, cases) in [
            (
                "score",
                Question::score(Some("q".into()), "rate", vec![ScoreLevel::new(0), ScoreLevel::new(1)]),
                r#""score":0.75"#,
                [
                    ("control", r#"[{"level":0,"probability":0.25},{"level":1,"probability":0.75}]"#),
                    ("object_control", r#"{"0":0.25,"1":0.75}"#),
                    ("alias_control", r#"[{"score":0,"probability":0.25},{"value":1,"probability":0.75}]"#),
                    ("repeat_unit", r#"[{"level":0,"probability":0.25},{"level":1,"probability":0.25},{"level":1,"probability":0.5}]"#),
                    ("alias_unit", r#"[{"level":0,"probability":0.25},{"score":1,"probability":0.0},{"value":1,"probability":0.75}]"#),
                    ("object_repeat_unit", r#"{"0":0.25,"1":0.0,"1":0.75}"#),
                    ("repeat", r#"[{"level":0,"probability":0.25},{"level":1,"probability":0.5},{"level":1,"probability":0.75}]"#),
                    ("alias", r#"[{"level":0,"probability":0.25},{"score":1,"probability":0.5},{"value":1,"probability":0.75}]"#),
                    ("object_repeat", r#"{"0":0.25,"1":0.5,"1":0.75}"#),
                    ("integer_collision", r#"{"0":0.25,"01":0.5,"1":0.75}"#),
                ],
            ),
            (
                "choice",
                Question::choice(Some("q".into()), "pick", vec![ChoiceOption::new("0"), ChoiceOption::new("1")]),
                r#""choice":"1""#,
                [
                    ("control", r#"[{"choice":"0","probability":0.25},{"choice":"1","probability":0.75}]"#),
                    ("object_control", r#"{"0":0.25,"1":0.75}"#),
                    ("alias_control", r#"[{"choice":"0","probability":0.25},{"value":"1","probability":0.75}]"#),
                    ("repeat_unit", r#"[{"choice":"0","probability":0.25},{"choice":"1","probability":0.25},{"choice":"1","probability":0.5}]"#),
                    ("alias_unit", r#"[{"choice":"0","probability":0.25},{"choice":"1","probability":0.0},{"value":"1","probability":0.75}]"#),
                    ("object_repeat_unit", r#"{"0":0.25,"1":0.0,"1":0.75}"#),
                    ("repeat", r#"[{"choice":"0","probability":0.25},{"choice":"1","probability":0.5},{"choice":"1","probability":0.75}]"#),
                    ("alias", r#"[{"choice":"0","probability":0.25},{"choice":"1","probability":0.5},{"value":"1","probability":0.75}]"#),
                    ("object_repeat", r#"{"0":0.25,"1":0.5,"1":0.75}"#),
                    ("nonmax", r#"{"0":0.75,"1":0.25}"#),
                ],
            ),
        ] {
            for (case, distribution) in cases {
                let body = format!(
                    r#"{{"answers":[{{"name":"q","type":"{kind}",{selected},"distribution":{distribution}}}]}}"#
                );
                let model = OpenAIConfig::new("offline")
                    .with_base_url("https://example.invalid/v1")
                    .connect(transport(body))
                    .decisions("gpt-6-luna");
                let result = model.call(DecisionRequest::new("probe", vec![question.clone()])).await;
                let observed = match &result {
                    Ok(reply) => match reply.answers.first() {
                        Some(Answer::Score { score, distribution, .. }) => {
                            json!({"score":score,"distribution":distribution})
                        }
                        Some(Answer::Choice { choice, distribution, .. }) => {
                            json!({"choice":choice,"distribution":distribution})
                        }
                        _ => json!("other_answer"),
                    },
                    Err(err) => json!({"error":format!("{:?}", err.failure_class()),
                        "duplicate":err.to_string().contains("duplicate")}),
                };
                println!("SEMANTIC distribution.{kind}.{case} {observed}");
                if matches!(case, "control" | "object_control" | "alias_control") {
                    ensure!(observed.get(kind).is_some());
                    ensure!(observed.pointer("/distribution/0") == Some(&json!(0.25)));
                    ensure!(observed.pointer("/distribution/1") == Some(&json!(0.75)));
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn semantic_distribution_metadata() -> Result<()> {
        let predicate = json!({"type":"predicate","name":"q","probability":0.75});
        let query = Predicate::new("ready?")?.named("q")?;
        let mut control = None;
        for (case, answer, usage) in [
            ("control", predicate.clone(), None),
            ("unknown_answer", json!({"type":"predicate","name":"q","probability":0.75,
                "vendor_detail":{"marker":"answer_only"}}), None),
            ("usage_empty", predicate.clone(), Some(json!({}))),
            ("usage_zero", predicate.clone(), Some(json!({
                "input_tokens":0,"output_tokens":0,"total_tokens":0,
                "input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},
                "output_tokens_details":{"reasoning_tokens":0},"cost":0
            }))),
            ("usage_details", predicate.clone(), Some(json!({
                "input_tokens":20,"output_tokens":8,"total_tokens":28,
                "input_tokens_details":{"cached_tokens":6,"cache_write_tokens":4},
                "output_tokens_details":{"reasoning_tokens":3},"cost":0.125
            }))),
            ("usage_flat_cache", predicate.clone(), Some(json!({"input_tokens":20,"cached_input_tokens":7}))),
            ("usage_cache_precedence", predicate.clone(), Some(json!({"input_tokens":20,
                "cached_input_tokens":7,"input_tokens_details":{"cached_tokens":0}}))),
            ("usage_bad_details", predicate.clone(), Some(json!({
                "input_tokens":20,"output_tokens":8,"total_tokens":28,"cached_input_tokens":7,
                "input_tokens_details":{"cached_tokens":-1,"cache_write_tokens":false},
                "output_tokens_details":{"reasoning_tokens":1.5}
            }))),
            ("usage_bad_counts", predicate.clone(), Some(json!({
                "input_tokens":20,"output_tokens":"many","total_tokens":-1,"cached_input_tokens":[]
            }))),
            ("usage_numeric_strings", predicate, Some(json!({
                "input_tokens":"20","output_tokens":"8","total_tokens":"28",
                "input_tokens_details":{"cached_tokens":"6"},"output_tokens_details":{"reasoning_tokens":"3"}
            }))),
            ("refusal", json!({"type":"refusal","name":"q","reason":"probe_reason"}), None),
            ("refusal_conflict", json!({"type":"predicate","name":"q","probability":0.75,
                "refusal":{"message":"probe_reason"}}), None),
        ] {
            let mut body = json!({"answers":[answer],"vendor_trace":"root_only"});
            if let Some(usage) = usage {
                body.as_object_mut().ok_or_else(|| anyhow::anyhow!("invalid probe envelope"))?
                    .insert("usage".into(), usage);
            }
            let model = OpenAIConfig::new("offline")
                .with_base_url("https://example.invalid/v1")
                .connect(transport(body.to_string()))
                .decisions("gpt-6-luna");
            let raw = model.call(DecisionRequest::new(
                "probe", vec![Question::predicate(Some("q".into()), "ready?")],
            )).await;
            let typed = model.evaluate(&"probe", &query).await;
            let observed = match &raw {
                Ok(reply) => {
                    let answer = match reply.answers.first() {
                        Some(Answer::Predicate { probability, .. }) => json!({"p":probability}),
                        Some(Answer::Refusal { reason, .. }) => json!({"refusal":true,
                            "reason_kept":reason.as_deref() == Some("probe_reason")}),
                        _ => json!("other_answer"),
                    };
                    if case == "control" {
                        control = Some(reply.answers.clone());
                    }
                    json!({"answer":answer,"usage":reply.usage,
                        "same_answers":control.as_ref() == Some(&reply.answers),
                        "root_kept":reply.extra.get("vendor_trace") == Some(&json!("root_only")),
                        "answer_marker_in_response_debug":format!("{reply:?}").contains("answer_only")})
                }
                Err(err) => json!({"error":format!("{:?}", err.failure_class())}),
            };
            let evaluation = match &typed {
                Ok(result) => json!({"ok":true,"usage_matches":raw.as_ref().is_ok_and(|r| r.usage == result.usage)}),
                Err(err) => json!({"error":format!("{:?}", err.failure_class()),
                    "reason_visible":format!("{err} {err:?}").contains("probe_reason")}),
            };
            println!("SEMANTIC distribution.{case} {}", json!({"raw":observed,"typed":evaluation}));
            if case == "control" {
                ensure!(observed.pointer("/answer/p") == Some(&json!(0.75)) && typed.is_ok());
            }
        }
        Ok(())
    }
}
