
mod semantic_lifecycle {
    use super::*;
    use crate::link::Recv;
    use crate::live::{ErrorClass, ErrorPolicy};

    type Event = LiveEvent<GptLiveEvent>;

    fn start(machine: GptLive) -> Bench<GptLive> {
        let mut bench = Bench::open(machine);
        bench.read([json!({"type":"session.started","session":{"id":"s","model":"gpt-live-1"}})]);
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
        bench
    }

    fn delegate(bench: &mut Bench<GptLive>, id: &str) {
        bench.read([json!({"type":"session.delegation.created","delegation":{"id":id,"target":"decisions"}})]);
        assert!(bench.told().iter().any(|event| matches!(event,
            LiveEvent::Native(GptLiveEvent::Delegated { delegation, .. }) if delegation == id
        )));
    }

    // Unlike Bench::read, a diagnostic turn may end the session.
    fn deliver(bench: &mut Bench<GptLive>, frame: &Value) -> (&'static str, Vec<Event>) {
        use std::task::Poll;
        bench.link.script().inbound.push_back(Recv::Frame(LiveLane::Control, frame.to_string()));
        let turn = match bench.turn() {
            Poll::Ready(Ok(ControlFlow::Continue(()))) => "continue",
            Poll::Ready(Ok(ControlFlow::Break(()))) => "break",
            Poll::Ready(Err(_)) => "error",
            Poll::Pending => "pending",
        };
        (turn, bench.told())
    }

    fn completion() -> Value {
        json!({
            "type":"decision.completed","model":"gpt-6-luna",
            "answers":[{"type":"predicate","name":"ready","probability":0.8}]
        })
    }

    #[test]
    fn semantic_native_completion_replay() {
        let event = completion();
        for (correlation, frame) in [
            ("delegation", json!({"type":"decision.event","event":event,"delegation_id":"d1"})),
            ("trigger_source", json!({
                "type":"decision.event","event":event,"trigger_id":"t1",
                "source_event_type":"input","source_event_id":"input1"
            })),
            ("event_id", json!({"type":"decision.event","event":event,"event_id":"e1"})),
            ("none", json!({"type":"decision.event","event":event})),
        ] {
            let mut bench = ready();
            if correlation == "delegation" {
                delegate(&mut bench, "d1");
            }
            let observe = |events: &[Event]| events.iter().filter_map(|event| match event {
                LiveEvent::Native(GptLiveEvent::Decided { delegation, trigger, source, .. }) => {
                    let source = source.as_ref().map(|source| match source {
                        DecisionSource::InputTranscript { event } => json!({"input":event}),
                        DecisionSource::OutputTranscript { event } => json!({"output":event}),
                    });
                    Some(json!({"delegation":delegation,"trigger":trigger,"source":source}))
                }
                _ => None,
            }).collect::<Vec<_>>();
            let (initial, first) = deliver(&mut bench, &frame);
            let first = observe(&first);
            if correlation == "delegation" {
                assert_eq!(first.len(), 1, "valid delegated completion");
            }
            let (turn, replay) = deliver(&mut bench, &frame);
            println!("SEMANTIC lifecycle.replay {}", json!({
                "key":correlation,"initial":initial,"first":first,"replay":observe(&replay),"turn":turn,
                "failed":replay.iter().filter(|e| matches!(e, LiveEvent::Native(GptLiveEvent::DecisionFailed { .. }))).count()
            }));
        }
    }

    fn ack(bench: &mut Bench<GptLive>, id: CommandId, kind: &str) -> usize {
        let frame = json!({"type":kind,"client_event_id":format!("c-{id}")});
        let (_, events) = deliver(bench, &frame);
        events.iter().filter(|e| matches!(e, LiveEvent::Accepted { command, .. } if *command == id)).count()
    }

    #[test]
    fn semantic_ownership_boundaries() {
        let mut bench = ready();
        let id = bench.native(GptLiveControl::Describe);
        assert_eq!(ack(&mut bench, id, "session.updated"), 1);
        let duplicate = LiveInput::Control(id, LiveControl::Native(GptLiveControl::Describe));
        assert!(bench.session.command(Duration::ZERO, duplicate).is_ok());
        let refused = bench.told().iter().any(|e| matches!(e, LiveEvent::Refused { command, .. } if *command == id));
        let late = ack(&mut bench, id, "session.updated");
        let mut bench = ready();
        delegate(&mut bench, "a");
        let raw = r#"{"type":"decision.completed","delegation_id":"a","decision":{"answers":[]},"decision":{"answers":[]}}"#;
        bench.link.script().inbound.push_back(Recv::Frame(LiveLane::Control, raw.to_owned()));
        let _ = bench.turn();
        let owned = bench.told().iter().any(|e| matches!(e, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(id), .. }) if id == "a"));
        println!("OWNERSHIP reuse_refused={refused} late_accepted={late} duplicate_payload_owned_failure={owned}");
    }

    #[test]
    fn semantic_receipts_at_257() {
        for deadline in [None, Some(Duration::from_secs(5))] {
            let mut bench = start(GptLive::new(setup(true)).with_receipt_deadline(deadline));
            let initial = bench.sent().len();
            let first = bench.native(GptLiveControl::Describe);
            let second = bench.native(GptLiveControl::Describe);
            for _ in 2..256 {
                bench.native(GptLiveControl::Describe);
            }
            assert_eq!(bench.sent().len(), initial + 256);
            assert!(bench.told().is_empty());
            let result = bench.session.native(Duration::ZERO, GptLiveControl::Describe);
            let (status, last) = match result {
                Ok(ControlFlow::Continue(id)) => {
                    let _ = bench.turn();
                    ("continue", Some(id))
                }
                Ok(ControlFlow::Break(())) => ("break", None),
                Err(_) => ("error", None),
            };
            let sent = bench.sent().len() - initial;
            let events = bench.told();
            let refused = events.iter().filter_map(|e| match e {
                LiveEvent::Refused { command, error } => Some(json!({
                    "id":command.get(),"full":matches!(error, LiveError::TooManyPendingCommands { .. })
                })),
                _ => None,
            }).collect::<Vec<_>>();
            let mut accept = |id| ack(&mut bench, id, "session.updated");
            let oldest = accept(first);
            let neighbor = accept(second);
            let newest = last.map(accept);
            println!("SEMANTIC lifecycle.capacity {}", json!({
                "timed":deadline.is_some(),"status":status,"sent":sent,"refused":refused,
                "accepted_1":oldest,"accepted_2":neighbor,"accepted_257":newest
            }));
        }
    }

    #[test]
    fn semantic_matching_id_wrong_ack_kind() {
        use GptLiveControl::*;
        use LiveControl::{Native, Text};
        let thinking = Native(Context {
            channel: ContextChannel::Thinking,
            text: "probe".into(),
            about: None,
        });
        let item = "response.item.created";
        let thought = "session.thinking.appended";
        for (name, control, wrong, right) in [
            ("text", Text("probe".into()), thought, item),
            ("backend", Native(BackendItem(json!({"type":"message","role":"user","content":"probe"}))), thought, item),
            ("thinking", thinking.clone(), item, thought),
            ("thinking", thinking, "session.commentary.appended", thought),
            ("mute", Native(Mute(true)), "session.unmuted", "session.muted"),
            ("describe", Native(Describe), "session.muted", "session.updated"),
            ("remove", Native(RemoveDecisionItem("di".into())), "decision.item.created", "decision.item.deleted"),
            ("run", Native(RunBackend), item, "response.created"),
        ] {
            let mut bench = ready();
            let clean = bench.control(control.clone());
            assert_eq!(ack(&mut bench, clean, right), 1, "positive control: {name}");
            let id = bench.control(control);
            assert!(bench.told().is_empty());
            let mismatch = ack(&mut bench, id, wrong);
            let subsequent = ack(&mut bench, id, right);
            println!("SEMANTIC lifecycle.ack {}", json!({
                "command":name,"wrong":wrong,"right":right,"accepted_wrong":mismatch,"accepted_right_after":subsequent
            }));
        }
    }

    fn class(error: &LiveError) -> &'static str {
        match error {
            LiveError::Provider { class: ErrorClass::EndsSession, .. } => "fatal",
            LiveError::Provider { class: ErrorClass::Survivable, .. } => "survivable",
            _ => "other",
        }
    }

    #[test]
    fn semantic_decision_failure_policy() {
        for strict in [false, true] {
            for kind in ["decision.failed", "error"] {
                let mut machine = GptLive::new(setup(true));
                if strict {
                    machine = machine.with_error_policy(ErrorPolicy::strict());
                }
                let mut bench = start(machine);
                delegate(&mut bench, "d1");
                delegate(&mut bench, "d2");
                let pending = bench.native(GptLiveControl::Describe);
                assert!(bench.told().is_empty());
                let frame = json!({"type":kind,"delegation_id":"d1",
                    "error":{"code":"decision_failed","param":"d1","message":"decision d1 failed"}});
                let (turn, events) = deliver(&mut bench, &frame);
                let sequence = events.iter().map(|event| match event {
                    LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation, error }) => {
                        json!(["failed",delegation,class(error)])
                    }
                    LiveEvent::Error(error) => json!(["error",class(error)]),
                    LiveEvent::Refused { command, error } if *command == pending => json!(["refused",class(error)]),
                    LiveEvent::Ended(_) => json!(["ended"]),
                    _ => json!(["other"]),
                }).collect::<Vec<_>>();
                let (next, followup) = deliver(&mut bench, &json!({"type":"session.output_transcript.delta","delta":"probe"}));
                let said = followup.iter().any(|e| matches!(e, LiveEvent::Said { text, .. } if text == "probe"));
                let d2_decided = said.then(|| {
                    let frame = json!({"type":"decision.event","delegation_id":"d2","event":completion()});
                    let (_, events) = deliver(&mut bench, &frame);
                    events.iter().filter(|e| matches!(e,
                        LiveEvent::Native(GptLiveEvent::Decided { delegation: Some(id), .. }) if id == "d2"
                    )).count()
                });
                println!("SEMANTIC lifecycle.failure {}", json!({
                    "strict":strict,"kind":kind,"turn":turn,"events":sequence,"next":next,"said":said,
                    "d2_decided":d2_decided
                }));
            }
        }
    }
}
