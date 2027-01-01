#[test]
fn takeover_closes_the_old_stream_before_another_opens() {
    let seat = seat();
    let mut lines = listen(&seat);
    let mut inner = seat.tab.lock();
    inner.moved();
    inner.say("next".to_owned());
    assert!(lines.try_recv().is_ok_and(|line| line.contains("moved")));
    assert!(matches!(
        lines.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    ));
}
