use super::*;

/// The keyboard of a compositor whose layout is `layout`, where the system has layouts.
fn keyboard(layout: &str) -> Option<Keys> {
    let map = format!(
        "xkb_keymap {{\n\
         xkb_keycodes {{ include \"evdev+aliases(qwerty)\" }};\n\
         xkb_types {{ include \"complete\" }};\n\
         xkb_compat {{ include \"complete\" }};\n\
         xkb_symbols {{ include \"pc+{layout}+inet(evdev)\" }};\n\
         }};\n\0left over"
    );
    let keys = Keys::new(map.as_bytes());
    let required = std::env::var_os("RIG_DESKTOP").is_some();
    assert!(keys.is_some() || !required, "no keyboard layouts here");
    keys
}

fn letter(text: &str) -> (Key, Option<String>) {
    (Key::Character(text.into()), Some(text.to_owned()))
}

#[test]
fn a_key_is_what_the_layout_says() {
    let (Some(mut us), Some(mut german)) = (keyboard("us"), keyboard("de")) else {
        println!("skipped: needs libxkbcommon and its layouts");
        return;
    };
    assert_eq!(us.read(21, true), letter("y"));
    assert_eq!(german.read(21, true), letter("z"));
    assert_eq!(german.read(26, true), letter("ü"));
    german.modify([1, 0, 0, 0]);
    assert_eq!(german.read(26, true), letter("Ü"));
    german.modify([0; 4]);
    // Ctrl leaves the letter as it is.
    us.modify([4, 0, 0, 0]);
    assert_eq!(us.read(17, true), letter("w"));
    us.modify([0; 4]);
    for (key, name, text) in [
        (28, Key::Enter, Some("\r")),
        (96, Key::Enter, Some("\r")),
        (57, Key::Space, Some(" ")),
        (105, Key::ArrowLeft, None),
        (42, Key::Shift, None),
    ] {
        assert_eq!(us.read(key, true), (name, text.map(str::to_owned)));
    }
    assert!(us.repeats(30) && !us.repeats(42), "a letter, and Shift");
}

#[test]
fn caps_lock_and_another_layout_need_no_key_of_theirs() {
    let Some(mut both) = keyboard("us+de:2") else {
        println!("skipped: needs libxkbcommon and its layouts");
        return;
    };
    both.modify([0, 0, 2, 0]);
    assert_eq!(both.read(21, true), letter("Y"));
    both.modify([0, 0, 0, 1]);
    assert_eq!(both.read(21, true), letter("z"));
    assert_eq!(both.modifiers(), [false; 4]);
    // Super and Shift, held since before.
    both.modify([65, 0, 0, 0]);
    assert_eq!(both.modifiers(), [true, false, false, true]);
}

#[test]
fn a_dead_key_waits_for_its_letter() {
    // The accent beside Backspace, then E and the accent twice.
    let Some(mut german) = keyboard("de") else {
        println!("skipped: needs libxkbcommon and its layouts");
        return;
    };
    if german.compose.is_none() {
        println!("skipped: this locale composes nothing");
        return;
    }
    assert_eq!(german.read(13, true), (Key::Dead(None), None));
    german.modify([1, 0, 0, 0]);
    // Shift on the way to a capital letter changes nothing.
    assert_eq!(german.read(42, true), (Key::Shift, None));
    assert_eq!(german.read(18, true), letter("É"));
    german.modify([0; 4]);
    assert_eq!(german.read(18, true), letter("e"));
    // Before Space it is the accent alone, and the next Space is one.
    german.read(13, true);
    let (key, text) = german.read(57, true);
    let accent = text.clone().unwrap_or_default();
    assert!(!accent.trim().is_empty(), "{text:?}");
    assert_eq!((key, text), letter(&accent));
    assert_eq!(german.read(57, true).0, Key::Space);
}

#[test]
fn what_is_no_keymap_is_no_keyboard() {
    assert!(Keys::new(b"").is_none());
    assert!(Keys::new(b"xkb_keymap {").is_none());
}
