#[test]
fn the_only_pending_user_message_survives_a_certified_no_write() {
    let dir = scratch("user-retry");
    let (store, fault, writer) = running(&dir);
    let mut main = Conversation::from_messages([Message::user("before")]);
    writer.save("main", &mut main);
    assert!(writer.flush().is_ok());
    main.push(Message::user("accepted while offline"));
    writer.save("main", &mut main);
    fault.arm("main", Cut::Before);
    assert!(writer.flush().is_err());
    assert!(writer.flush().is_ok());
    let restored = load(&*store, "main").ok();
    assert_eq!(restored, Some(main), "WITNESS j20");
}
