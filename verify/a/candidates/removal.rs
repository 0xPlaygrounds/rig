#[test]
fn two_removals_before_one_frame_drop_all_waiting_messages() {
    let (mut running, _) = Running::of("hang");
    running.take(submit("1", "go"));
    running.until("running call", |rows| {
        statuses(rows) == [CallStatus::Running]
    });
    for peer in ["tablet", "laptop"] {
        let message = Op::Submit {
            id: "2".into(),
            text: peer.into(),
            from: Origin::Person,
            queue: true,
        };
        assert!(matches!(
            running.ask_as(peer, message),
            Reply::Accepted { .. }
        ));
    }
    let client = running.client();
    drop(client.remove("tablet"));
    drop(client.remove("laptop"));
    let rows = running.rows();
    assert!(!rows.iter().any(|row| row.kind == RowKind::Waiting));
}
