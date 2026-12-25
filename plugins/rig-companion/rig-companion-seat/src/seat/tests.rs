use super::*;

#[test]
fn only_the_stop_shortcut_pressed_twice_stops() {
    let mut escape = DoubleEscape::default();
    let mut hear = |id, pressed, at_ms| {
        let (event, stops) = shortcut(Press { id, pressed, at_ms }, &mut escape);
        assert_eq!(event, SeatEvent::Shortcut { id, pressed, at_ms });
        stops
    };
    for id in [ShortcutId::VoicePtt, ShortcutId::VoiceToggle, ShortcutId::VoiceInterrupt] {
        for (at, pressed) in [(1, true), (20, false), (40, true), (60, false)] {
            assert!(!hear(id, pressed, at), "{id:?}");
        }
    }
    // A tap of another between, or a release, neither completes nor counts.
    assert!(!hear(ShortcutId::Stop, true, 100));
    assert!(!hear(ShortcutId::Stop, false, 120));
    assert!(!hear(ShortcutId::VoicePtt, true, 130));
    assert!(hear(ShortcutId::Stop, true, 140));
}

#[test]
fn a_window_is_found_by_address_or_a_class_only_it_has() {
    let client = |address: &str, class: &str| ClientSnap {
        address: address.into(),
        pid: Some(1),
        class: Some(class.into()),
        mapped: true,
        hidden: false,
        workspace: 1,
        pinned: false,
        floating: false,
        fullscreen: false,
        at: [0, 0],
        size: [1, 1],
    };
    let now = Snapshot {
        clients: vec![client("0xa", "firefox"), client("0xb", "foot"), client("0xc", "foot"), client("0xd", "KeePassXC")],
        ..Snapshot::default()
    };
    let find = |window: &str| match pick_window(&now, window, &["keepassxc".to_owned()]) {
        Ok(client) => Ok(client.address.clone()),
        Err(Fail::Refused(code, _)) => Err(code),
        Err(Fail::HeldUnknown(why)) => panic!("{why}"),
    };
    assert_eq!(find("Firefox"), Ok("0xa".to_owned()));
    assert_eq!(find("0xc"), Ok("0xc".to_owned()));
    assert_eq!(find("foot"), Err(RefusalCode::Policy));
    assert_eq!(find(""), Err(RefusalCode::Policy));
    assert_eq!(find("0xa\ndispatch exit"), Err(RefusalCode::Policy));
    assert_eq!(find("0xd"), Err(RefusalCode::ExcludedApp));
}
