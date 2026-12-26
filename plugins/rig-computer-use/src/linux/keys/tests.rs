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

/// What `line` holds once `key` was pressed.
fn after(keys: &mut Keys, key: u32, line: &mut Editor) -> String {
    assert_eq!(keys.press(key, line), None);
    line.text().to_owned()
}

#[test]
fn keys_type_what_the_layout_says_and_edit_as_in_rig() {
    let (Some(mut us), Some(mut german)) = (keyboard("us"), keyboard("de")) else {
        println!("skipped: needs libxkbcommon and its layouts");
        return;
    };
    let mut line = Editor::default();
    assert_eq!(after(&mut us, 21, &mut line), "y");
    assert_eq!(after(&mut german, 21, &mut line), "yz");
    assert_eq!(after(&mut german, 26, &mut line), "yzü");
    german.modify([1, 0, 0, 0]);
    assert_eq!(after(&mut german, 26, &mut line), "yzüÜ");
    // Left, Delete, Home, Tab, which is no text, and Shift alone.
    for (key, text) in [
        (105, "yzüÜ"),
        (111, "yzü"),
        (102, "yzü"),
        (15, "yzü"),
        (42, "yzü"),
    ] {
        assert_eq!(after(&mut us, key, &mut line), text);
    }
    assert_eq!(line.cursor(), 0);
    assert_eq!(after(&mut us, 57, &mut line), " yzü");
    assert_eq!(after(&mut us, 107, &mut line), " yzü");
    // Ctrl+W, and Ctrl+S, which does nothing.
    us.modify([4, 0, 0, 0]);
    assert_eq!(after(&mut us, 17, &mut line), " ");
    assert_eq!(after(&mut us, 31, &mut line), " ");
    us.modify([0; 4]);
    for (key, sends) in [(1, false), (28, true), (96, true)] {
        assert_eq!(us.press(key, &mut line), Some(sends));
    }
}

#[test]
fn what_is_no_keymap_is_no_keyboard() {
    assert!(Keys::new(b"").is_none());
    assert!(Keys::new(b"xkb_keymap {").is_none());
}
