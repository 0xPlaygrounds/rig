use super::*;

#[test]
fn chords_are_read_as_people_write_them() {
    let stroke = |key, held| Ok(Stroke { key, held });
    assert_eq!(chord("ctrl+l"), stroke(38, 4));
    assert_eq!(chord("Return"), stroke(28, 0));
    assert_eq!(chord("Ctrl + Shift + T"), stroke(20, 5));
    assert_eq!(chord("alt+F4"), stroke(62, 8));
    assert_eq!(chord("ctrl+-"), stroke(12, 4));
    assert_eq!(chord("ctrl+plus"), stroke(13, 5));
    assert_eq!(chord("ctrl+L"), stroke(38, 4), "the key, not the capital");
    assert_eq!(chord("L"), stroke(38, 1));
    assert_eq!(chord("?"), stroke(53, 1));
    for wrong in ["", "ctrl+", "hyper+x", "nokey"] {
        assert!(chord(wrong).is_err(), "{wrong}");
    }
}

#[test]
fn characters_no_keyboard_has_get_a_key() {
    assert_eq!(typed('平'), None);
    let map = String::from_utf8_lossy(&keymap(&['é', '平', '🦊'])).into_owned();
    for line in [
        "<FK13> { [ U00E9 ] }",
        "<FK14> { [ U5E73 ] }",
        "<FK15> { [ U1F98A ] }",
    ] {
        assert!(map.contains(line), "{map}");
    }
    assert!(map.ends_with('\0'));
}
