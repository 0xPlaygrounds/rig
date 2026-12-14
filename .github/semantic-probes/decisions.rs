
mod semantic_decisions {
    use super::*;
    use crate::decision::{Answer as DecisionAnswer, ChoiceOption, DecisionRequest, Question};
    use crate::link::Recv;
    use crate::wire::{Mode, WireFrame, decode_reply};
    use std::task::Poll;

    fn semantic_answers(answers: &[DecisionAnswer]) -> Value {
        Value::Array(
            answers
                .iter()
                .map(|answer| match answer {
                    DecisionAnswer::Predicate { name, probability, .. } => {
                        json!({"name": name, "probability": probability})
                    }
                    DecisionAnswer::Choice { name, choice, distribution, .. } => {
                        let rows = distribution.as_ref().map(|d| d.iter().collect::<Vec<_>>());
                        json!({"name": name, "choice": choice, "distribution": rows})
                    }
                    DecisionAnswer::Score { name, score, distribution, .. } => {
                        let rows = distribution.as_ref().map(|d| d.iter().collect::<Vec<_>>());
                        json!({"name": name, "score": score, "distribution": rows})
                    }
                    DecisionAnswer::Refusal { name, .. } => json!({"name": name, "refused": true}),
                })
                .collect(),
        )
    }

    fn semantic_live(questions: Option<&[Question]>, body: &Value) -> Vec<Value> {
        let mut machine = GptLive::new(setup(false));
        if let Some(questions) = questions {
            machine = machine.with_delegation(Delegation::Decisions {
                model: "gpt-6-luna".into(),
                questions: questions.to_vec(),
            });
        }
        let mut bench = Bench::open(machine);
        let sent = bench.sent();
        let configured = sent.first().and_then(|v| v.pointer("/session/delegation/questions"));
        assert_eq!(configured.and_then(Value::as_array).map(Vec::len), questions.map(<[_]>::len));
        bench.read([json!({"type":"session.started","session":{"id":"s","model":"gpt-live-1"}})]);
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
        let frame = if questions.is_some() {
            bench.read([json!({
                "type":"session.delegation.created", "delegation":{"id":"d","target":"decisions"}
            })]);
            assert!(bench.told().iter().any(|event| matches!(event,
                LiveEvent::Native(GptLiveEvent::Delegated {
                    delegation, target: DelegationTarget::Decisions, ..
                }) if delegation == "d"
            )));
            json!({"type":"decision.event", "delegation_id":"d",
                "event":{"type":"decision.completed", "decision":body}})
        } else {
            json!({"type":"decision.event", "trigger_id":"t",
                "event":{"type":"decision.completed", "decision":body}})
        };

        // Bench::read asserts that the machine continues. A terminal turn is data here.
        bench.link.script().inbound.push_back(Recv::Frame(LiveLane::Control, frame.to_string()));
        let turn = bench.turn();
        let mut observed = Vec::new();
        for event in bench.told() {
            match event {
                LiveEvent::Native(GptLiveEvent::Decided { decision, .. }) => {
                    observed.push(json!({"decided": semantic_answers(&decision.answers)}));
                }
                LiveEvent::Native(GptLiveEvent::DecisionFailed { .. }) => observed.push(json!("failed")),
                LiveEvent::Error(_) => observed.push(json!("error")),
                _ => {}
            }
        }
        match turn {
            Poll::Ready(Ok(ControlFlow::Continue(()))) => {}
            Poll::Ready(Ok(ControlFlow::Break(_))) => observed.push(json!("closed")),
            Poll::Ready(Err(_)) => observed.push(json!("turn_error")),
            Poll::Pending => observed.push(json!("pending")),
        }
        observed
    }

    #[test]
    fn semantic_decisions_http_and_native_events() {
        let wire = OpenAIConfig::new("").decisions("gpt-6-luna");
        let a = Question::predicate(Some("a".into()), "Is A present?");
        let b = Question::predicate(Some("b".into()), "Is B present?");
        let predicate = |name: &str, p: f64| json!({"name":name,"type":"predicate","probability":p});
        let choice = |other: ChoiceOption| Question::choice(
            Some("c".into()), "Choose one.", vec![ChoiceOption::new(true), other],
        );
        let flags = choice(ChoiceOption::new(false));
        let both = choice(ChoiceOption::new("true"));
        let string_true = json!({"name":"c","type":"choice","choice":"true","distribution":{"true":1.0}});
        for (case, questions, answers) in [
            ("control", vec![a.clone()], json!([predicate("a", 0.75)])),
            ("above_one", vec![a.clone()], json!([predicate("a", 1.2)])),
            ("below_zero", vec![a.clone()], json!([predicate("a", -0.1)])),
            ("missing_answer", vec![a.clone()], json!([])),
            ("wrong_id", vec![a.clone()], json!([predicate("b", 0.75)])),
            ("wrong_type", vec![a.clone()], json!([{"name":"a","type":"choice","choice":true}])),
            ("unknown_choice", vec![flags.clone()], json!([{"name":"c","type":"choice","choice":"other"}])),
            ("reversed", vec![a, b], json!([predicate("b", 0.25), predicate("a", 0.75)])),
            ("string_bool_only", vec![flags], json!([string_true])),
            ("string_bool_both", vec![both], json!([string_true])),
        ] {
            let request = DecisionRequest::new("A", questions);
            let body = json!({"answers": answers});
            let frame = WireFrame::Bytes(body.to_string().into_bytes());
            let http = match decode_reply(&wire, &request, Mode::Unary, [frame]) {
                Ok(response) => json!({"accepted": semantic_answers(&response.answers)}),
                Err(_) => json!("rejected"),
            };
            let live = semantic_live(Some(&request.questions), &body);
            let triggered = semantic_live(None, &body);
            let observation = json!({
                "probe":"decisions", "case":case, "http":http, "live":live,
                "triggered_no_questions":triggered
            });
            println!("SEMANTIC {observation}");
            if case == "control" {
                let valid = json!([{"name":"a","probability":0.75}]);
                assert_eq!(http, json!({"accepted":valid}));
                assert_eq!(live, [json!({"decided":valid})]);
                assert_eq!(triggered, [json!({"decided":valid})]);
            }
        }
    }
}
