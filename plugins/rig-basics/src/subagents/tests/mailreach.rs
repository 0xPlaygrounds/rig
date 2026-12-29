// Post-design probes; not part of the mutation score.
use super::*;

#[test]
fn takeover_without_a_ledger_entry() {
    let mut session = Session::scripted();
    let sender = session.task("sender");
    let receiver = session.task("receiver");
    session.advance();
    let wait = session.wait(receiver, sender);
    session.app.add_systems(
        AgentPass,
        (|mut mail: Query<(&Incoming, &mut Decision), ReadyToStart>| {
            for (m, mut d) in &mut mail {
                if m.text() == "Check." {
                    d.decide(Decider::plugin("consumer"), Outcome::custom(true));
                }
            }
        })
        .in_set(Stage::Gate),
    );
    let sent = session.msg(sender, receiver, "check", "Check.");
    assert!(sent.contains("it was waiting for you"), "{sent}");
    session.advance();
    assert!(session.app.world().get::<ActiveTurn>(sender).is_some());
    assert!(session.app.world().get::<Awaits>(wait).is_none());
}

#[test]
fn exit_before_acceptance() {
    let mut session = Session::scripted();
    let lead = session.task("lead");
    session.call(
        lead,
        TASK,
        "child",
        json!({"description":"child","prompt":"Review."}),
    );
    let child = session.last_child(lead);
    session.advance();
    session.answer(lead);
    assert!(
        matches!(session.app.world().get::<Lifecycle>(lead),Some(Lifecycle::WaitingOn(on)) if *on==child)
    );
    session.quit();
    let report = session.to(lead);
    assert!(
        report
            .iter()
            .any(|(_, mode, _)| *mode == DeliveryMode::Inform),
        "{report:?}"
    );
    let upstream = session.to(session.parent);
    assert!(
        upstream
            .iter()
            .any(|(id, mode, _)| *id == "lead" && *mode == DeliveryMode::Inform),
        "{upstream:?}"
    );
}
