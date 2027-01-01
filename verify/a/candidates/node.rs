#[test]
fn stopping_without_an_activity_report_requires_confirmation() {
    use std::io::Read;

    let home = with_plugin("unknown");
    let launch = need_ok!(test_launch(&home, std::path::Path::new("/nonexistent/rig")));
    let layout = HoldLayout::new(home.root());
    need_ok!(layout.ensure_dirs());
    let _terminal = need_ok!(UnixListener::bind(need_ok!(layout.socket_path(HELD))));
    let control = need_ok!(UnixListener::bind(need_ok!(layout.control_path(HELD))));
    let probe = std::thread::spawn(move || {
        let (mut stream, _) = need_ok!(control.accept());
        let mut status = [0];
        need_ok!(stream.read_exact(&mut status));
        assert_eq!(status, [b'?']);
        need_ok!(stream.write_all(&[1, 0, 0, 0, 0]));
    });
    let result = stop(&launch, &home, &layout, false);
    assert!(probe.join().is_ok());
    let refused = ExitCode::from(rig_harness_protocol::REFUSED_EXIT_CODE);
    assert_eq!(need_ok!(result), refused);
}
