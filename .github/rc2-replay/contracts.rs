
#[test]
fn decision_contract_survives_replacing_the_machine_configuration() {
    let named = |name: &str| crate::decision::Question::predicate(Some(name.into()), "Ready?");
    let first = strict_predicate(named("old"));
    let machine = first.session.into_machine().with_delegation(Delegation::Decisions {
        model: "gpt-6-luna".into(),
        questions: vec![named("new")],
    });
    let mut bench = Bench::open(machine);
    bench.read([decision_owner("b"), decision_owner("a")]);
    let _ = bench.told();
    bench.read([
        predicate_answer("first", Some("a"), "old"),
        predicate_answer("second", Some("b"), "new"),
    ]);
    let events = bench.told();
    assert!(matches!(events.as_slice(), [
        LiveEvent::Native(GptLiveEvent::Decided { delegation: Some(a), decision: left, .. }),
        LiveEvent::Native(GptLiveEvent::Decided { delegation: Some(b), decision: right, .. }),
    ] if a == "a" && b == "b" && left.answers.is_matched() && right.answers.is_matched()),
        "pending delegation lost its original questions");
}

#[test]
fn decision_contract_survives_converting_to_a_call() {
    let (machine, _) = GptLive::new(setup(false))
        .with_decision_source_limit(512)
        .into_call(AudioFormat::PCM_8K)
        .expect("valid call setup");
    let mut bench = Bench::open(machine);
    bench.read([json!({"type":"session.started"})]);
    let _ = bench.told();
    let event = predicate_answer("first", None, "q");
    bench.read([event.clone()]);
    let events = bench.told();
    let [LiveEvent::Native(GptLiveEvent::Decided { decision, .. })] = events.as_slice() else {
        panic!("expected an unsolicited decision");
    };
    let source = decision.answers.sources().expect("call lost decision source policy");
    assert!(source.document().is_none());
    assert_eq!(source.read::<Value>(0).ok().as_ref(), event.pointer("/answers/0"));
}
