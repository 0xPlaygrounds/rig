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

fn text(typed: &str) -> Press {
    Press::Text(typed.to_owned())
}

#[test]
fn keys_type_what_the_layout_says() {
    let (Some(mut us), Some(mut german)) = (keyboard("us"), keyboard("de")) else {
        println!("skipped: needs libxkbcommon and its layouts");
        return;
    };
    assert_eq!(us.press(21), text("y"));
    assert_eq!(german.press(21), text("z"));
    assert_eq!(german.press(26), text("ü"));
    german.modify([1, 0, 0, 0]);
    assert_eq!(german.press(26), text("Ü"));
    // Ctrl and a letter is no text, nor is Shift.
    us.modify([4, 0, 0, 0]);
    assert_eq!(us.press(46), text(""));
    assert_eq!(us.press(42), text(""));
    us.modify([0; 4]);
    for (key, press) in [
        (1, Press::Escape),
        (14, Press::Backspace),
        (28, Press::Enter),
        (96, Press::Enter),
    ] {
        assert_eq!(us.press(key), press);
    }
}

#[test]
fn what_is_no_keymap_is_no_keyboard() {
    assert!(Keys::new(b"").is_none());
    assert!(Keys::new(b"xkb_keymap {").is_none());
}
