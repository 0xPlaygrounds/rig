#[test]
fn a_resumed_session_does_not_open_the_microphone() {
    let store = MemoryStore::default();
    let (mut app, _) = session(&store, true);
    app.update();
    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    app.update();
    app.update();
    drop(app);
    let (app, _) = session(&store, false);
    assert!(!app.world().resource::<VoiceWanted>().open, "WITNESS W17");
}
