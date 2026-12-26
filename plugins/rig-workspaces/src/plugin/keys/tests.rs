use rig_tui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use super::*;

fn press(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
    KeyEvent::new(code, modifiers)
}

#[test]
fn encodes_printable_ascii_and_utf8() {
    let modes = InputModes::default();
    assert_eq!(
        encode_key(&press(KeyCode::Char('a'), KeyModifiers::NONE), modes),
        Some(b"a".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Char('Z'), KeyModifiers::SHIFT), modes),
        Some(b"Z".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Char('λ'), KeyModifiers::NONE), modes),
        Some("λ".as_bytes().to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Char('🦊'), KeyModifiers::NONE), modes),
        Some("🦊".as_bytes().to_vec())
    );
}

#[test]
fn encodes_editing_and_navigation_keys() {
    let normal = InputModes::default();
    let app = InputModes {
        application_cursor: true,
        bracketed_paste: false,
    };

    assert_eq!(
        encode_key(&press(KeyCode::Enter, KeyModifiers::NONE), normal),
        Some(b"\r".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Tab, KeyModifiers::NONE), normal),
        Some(b"\t".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::BackTab, KeyModifiers::SHIFT), normal),
        Some(b"\x1b[Z".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Tab, KeyModifiers::SHIFT), normal),
        Some(b"\x1b[Z".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Backspace, KeyModifiers::NONE), normal),
        Some(b"\x7f".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Esc, KeyModifiers::NONE), normal),
        Some(b"\x1b".to_vec())
    );

    // Arrows in normal vs application-cursor mode.
    assert_eq!(
        encode_key(&press(KeyCode::Up, KeyModifiers::NONE), normal),
        Some(b"\x1b[A".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Down, KeyModifiers::NONE), normal),
        Some(b"\x1b[B".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Right, KeyModifiers::NONE), normal),
        Some(b"\x1b[C".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Left, KeyModifiers::NONE), normal),
        Some(b"\x1b[D".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Up, KeyModifiers::NONE), app),
        Some(b"\x1bOA".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Down, KeyModifiers::NONE), app),
        Some(b"\x1bOB".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Right, KeyModifiers::NONE), app),
        Some(b"\x1bOC".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Left, KeyModifiers::NONE), app),
        Some(b"\x1bOD".to_vec())
    );

    // Home/End/PgUp/PgDn/Insert/Delete.
    assert_eq!(
        encode_key(&press(KeyCode::Home, KeyModifiers::NONE), normal),
        Some(b"\x1b[H".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::End, KeyModifiers::NONE), normal),
        Some(b"\x1b[F".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Home, KeyModifiers::NONE), app),
        Some(b"\x1bOH".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::End, KeyModifiers::NONE), app),
        Some(b"\x1bOF".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Insert, KeyModifiers::NONE), normal),
        Some(b"\x1b[2~".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Delete, KeyModifiers::NONE), normal),
        Some(b"\x1b[3~".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::PageUp, KeyModifiers::NONE), normal),
        Some(b"\x1b[5~".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::PageDown, KeyModifiers::NONE), normal),
        Some(b"\x1b[6~".to_vec())
    );
}

#[test]
fn encodes_function_keys_f1_through_f12() {
    let modes = InputModes::default();
    let expected: [(u8, &[u8]); 12] = [
        (1, b"\x1bOP"),
        (2, b"\x1bOQ"),
        (3, b"\x1bOR"),
        (4, b"\x1bOS"),
        (5, b"\x1b[15~"),
        (6, b"\x1b[17~"),
        (7, b"\x1b[18~"),
        (8, b"\x1b[19~"),
        (9, b"\x1b[20~"),
        (10, b"\x1b[21~"),
        (11, b"\x1b[23~"),
        (12, b"\x1b[24~"),
    ];
    for (n, bytes) in expected {
        assert_eq!(
            encode_key(&press(KeyCode::F(n), KeyModifiers::NONE), modes),
            Some(bytes.to_vec()),
            "F{n}"
        );
    }
}

#[test]
fn encodes_ctrl_alt_and_modified_keys_and_ignores_releases() {
    let modes = InputModes::default();
    assert_eq!(
        encode_key(&press(KeyCode::Char('a'), KeyModifiers::CONTROL), modes),
        Some(vec![0x01])
    );
    assert_eq!(
        encode_key(&press(KeyCode::Char('b'), KeyModifiers::CONTROL), modes),
        Some(vec![0x02])
    );
    assert_eq!(
        encode_key(&press(KeyCode::Char('c'), KeyModifiers::CONTROL), modes),
        Some(vec![0x03])
    );
    assert_eq!(
        encode_key(&press(KeyCode::Char('z'), KeyModifiers::CONTROL), modes),
        Some(vec![0x1a])
    );
    assert_eq!(
        encode_key(&press(KeyCode::Char('x'), KeyModifiers::ALT), modes),
        Some(b"\x1bx".to_vec())
    );
    assert_eq!(
        encode_key(
            &press(
                KeyCode::Char('a'),
                KeyModifiers::ALT | KeyModifiers::CONTROL
            ),
            modes
        ),
        Some(vec![0x1b, 0x01])
    );
    assert_eq!(
        encode_key(&press(KeyCode::Enter, KeyModifiers::ALT), modes),
        Some(b"\x1b\r".to_vec())
    );
    assert_eq!(
        encode_key(&press(KeyCode::Up, KeyModifiers::CONTROL), modes),
        Some(b"\x1b[1;5A".to_vec())
    );

    let release = KeyEvent::new_with_kind(
        KeyCode::Char('a'),
        KeyModifiers::NONE,
        KeyEventKind::Release,
    );
    assert_eq!(encode_key(&release, modes), None);
}

#[test]
fn encodes_plain_and_bracketed_paste() {
    assert_eq!(
        encode_paste("hello\nworld", false),
        b"hello\nworld".to_vec()
    );
    assert_eq!(
        encode_paste("hello\nworld", true),
        b"\x1b[200~hello\nworld\x1b[201~".to_vec()
    );
}
