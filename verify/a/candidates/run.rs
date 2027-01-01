#[test]
fn resuming_holds_the_session_until_the_claim_is_dropped() {
    let home = TempHome::new("rig-claim", "duration");
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    let (claimed, _) = need_ok!(claim(&home, Start::Resume(id), None));
    assert!(need_ok!(session.hold_existing()).is_none());
    drop(claimed);
    assert!(need_ok!(session.hold_existing()).is_some());
}
