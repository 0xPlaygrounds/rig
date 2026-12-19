#![allow(clippy::unwrap_used, clippy::indexing_slicing)]
use super::*;

#[test]
fn edits_move_over_whole_graphemes() {
    let mut d = Draft::default();
    // A family emoji (one grapheme of several code points), a
    // combining accent and a wide CJK character.
    d.insert("a👨‍👩‍👧e\u{301}漢");
    d.left();
    d.backspace();
    assert_eq!(d.text(), "a👨‍👩‍👧漢");
    d.backspace();
    assert_eq!(d.text(), "a漢");
    d.home();
    d.delete();
    assert_eq!(d.text(), "漢");
    d.end();
    d.insert("\r\nx");
    assert_eq!(d.text(), "漢\nx");
}

#[test]
fn vertical_moves_keep_the_display_column() {
    let mut d = Draft::default();
    d.insert("漢字ab\nxyzw");
    d.left(); // xyz|w, column 3
    assert!(d.up());
    // Column 3 falls inside 字 (columns 2..4); the cursor stops before it.
    d.insert("|");
    assert_eq!(d.text(), "漢|字ab\nxyzw");
    assert!(d.down());
    assert!(!d.down());
}

#[test]
fn layout_wraps_by_width_and_places_the_cursor() {
    let mut d = Draft::default();
    d.insert("漢字漢\nab");
    let (rows, cursor) = d.layout(4);
    assert_eq!(rows, ["漢字", "漢", "ab"]);
    assert_eq!(cursor, (2, 2));
    d.home();
    d.up();
    d.right();
    d.right();
    assert_eq!(d.layout(4).1, (1, 0));
    for row in &rows {
        assert!(row.width() <= 4);
    }
}

#[test]
fn kills_and_take_leave_valid_state() {
    let mut d = Draft::default();
    d.insert("hello wörld  ");
    d.kill_word();
    assert_eq!(d.text(), "hello ");
    d.kill_line();
    assert!(d.is_empty());
    d.insert("x");
    assert_eq!(d.take(), "x");
    assert!(d.is_empty());
    d.backspace();
    d.delete();
    assert!(!d.up() && !d.down());
}
