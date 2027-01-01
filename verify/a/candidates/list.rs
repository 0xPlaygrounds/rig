#[test]
fn an_open_turn_without_live_work_has_an_unknown_outcome() {
    let mut conversation = Saved::from_messages([Message::user("go")]);
    conversation.open_turn();
    let row = listed(
        &AgentId::default(),
        (None, None),
        &Activity::default(),
        &conversation,
        None,
    );
    assert_eq!(row.state, AgentState::Uncertain);
}
