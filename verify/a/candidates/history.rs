#[test]
fn equal_positions_in_different_runs_require_a_snapshot() {
    let view = View {
        changes: VecDeque::from([(1, 0)]),
        through: 1,
        ..Default::default()
    };
    let old = Cursor {
        run: "old".into(),
        at: 1,
    };
    let answer = since(&view, "new", Some(old));
    assert!(matches!(answer, Reply::Snapshot { .. }), "{answer:?}");
}

#[test]
fn a_tool_without_a_result_or_live_work_is_uncertain() {
    let (mut running, _) = Running::of("hang");
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    let agent = running.entity();
    let conversation = need(running.app.world().get::<Conversation>(agent), "no agent");
    let history = rows(conversation, &BTreeMap::new(), &Live::default(), None);
    assert_eq!(statuses(&history), [CallStatus::Uncertain]);
}
