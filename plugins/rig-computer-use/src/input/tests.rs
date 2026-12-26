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
    assert_eq!(
        chord("cmd+option+c"),
        chord("super+alt+c"),
        "as Macs say it"
    );
    assert_eq!(chord("L"), held(&[42, 38], 1));
    assert_eq!(chord("?"), held(&[42, 53], 1));
    // Modifiers by themselves, and keys that are none, to hold.
    assert_eq!(chord("shift"), held(&[42], 1));
    assert_eq!(chord("w+d"), held(&[17, 32], 0));
    for wrong in ["", "ctrl+", "hyper+x", "nokey", "ctrl++x"] {
        assert!(chord(wrong).is_err(), "{wrong}");
    }
}
