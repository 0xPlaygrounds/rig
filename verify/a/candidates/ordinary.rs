#[test]
fn a_promised_message_alone_requires_the_registry() {
    let (store, paired) = (MemoryStore::default(), Paired::new());
    let mut running = Running::start(&store, &calling("work"), &Runs::default());
    wait_for_tools(&mut running.app);
    running
        .app
        .world_mut()
        .spawn((Name::new("mcp:files"), Starting));
    running.app.update();
    running.take(submit("1", "from the laptop"));
    drop(running);
    paired.readable(false);
    assert_eq!(goes_on(app_on(&store), &paired.home(), || {}), None);
}

#[test]
fn an_unasked_message_out_of_the_inbox_still_requires_the_registry() {
    let (store, paired) = (MemoryStore::default(), Paired::new());
    let mut running = Running::start(&store, &calling("work"), &Runs::default());
    let agent = running.entity();
    let author = Author {
        request: Some(name("laptop", "1")),
        ..Author::user()
    };
    let entry = Entry::new(Message::user("from the laptop")).by(author);
    let world = running.app.world_mut();
    need(world.get_mut::<Conversation>(agent), "no agent").push(entry);
    running.app.update();
    let conversation = need(running.app.world().get::<Conversation>(agent), "no agent");
    assert!(unasked(conversation).any(|at| sender(conversation.author(at)).is_some()));
    assert!(
        !conversation
            .asides()
            .any(|(_, aside)| aside.kind.starts_with("rig.inbox"))
    );
    drop(running);
    paired.readable(false);
    assert_eq!(goes_on(app_on(&store), &paired.home(), || {}), None);
}

#[test]
fn the_log_alone_does_not_make_the_first_message_resumable() {
    let (mut running, _) = Running::of("work");
    let dir = need(tempfile::tempdir().ok(), "no directory");
    let (_, session) = need(Home::at(dir.path()).new_session().ok(), "no session");
    running.app.insert_resource(SessionPaths(session));
    let reply = running.ask(submit("1", "go"));
    assert_eq!(reply, Reply::Rejected(Reject::Uncertain));
}
