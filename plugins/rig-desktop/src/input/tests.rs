use super::*;

#[test]
fn chords_are_read_as_people_write_them() {
    let held = |keys: &[u32], modifiers| {
        let keys = keys.to_vec();
        Ok(Held { keys, modifiers })
    };
    assert_eq!(chord("ctrl+l"), held(&[29, 38], 4));
    assert_eq!(chord("Return"), held(&[28], 0));
    assert_eq!(chord("Ctrl + Shift + T"), held(&[29, 42, 20], 5));
    assert_eq!(chord("alt+F4"), held(&[56, 62], 8));
    assert_eq!(chord("ctrl+-"), held(&[29, 12], 4));
    assert_eq!(chord("ctrl+plus"), held(&[29, 42, 13], 5));
    assert_eq!(chord("ctrl++"), chord("ctrl+plus"));
    assert_eq!(chord("+"), held(&[42, 13], 1));
    assert_eq!(chord("ctrl+L"), chord("ctrl+l"), "the key, not the capital");
    assert_eq!(chord("L"), held(&[42, 38], 1));
    assert_eq!(chord("?"), held(&[42, 53], 1));
    // Modifiers by themselves, and keys that are none, to hold.
    assert_eq!(chord("shift"), held(&[42], 1));
    assert_eq!(chord("w+d"), held(&[17, 32], 0));
    for wrong in ["", "ctrl+", "hyper+x", "nokey", "ctrl++x"] {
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
