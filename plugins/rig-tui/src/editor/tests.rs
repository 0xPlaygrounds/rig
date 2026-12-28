use super::*;

/// The text of each row past its two-column prompt.
fn texts(layout: &Layout) -> Vec<String> {
    let rows = layout.rows.iter().map(|row| row.to_string());
    rows.map(|row| row.chars().skip(2).collect()).collect()
}

/// `text` without its blanks.
fn solid(text: &str) -> String {
    text.chars()
        .filter(|character| !character.is_whitespace())
        .collect()
}

#[test]
fn a_long_prompt_breaks_at_spaces_with_the_cursor_where_it_is_drawn() {
    let words = [
        "please",
        "read",
        "the",
        "wrapping",
        "code\tand",
        "explain",
        "👩\u{200d}💻",
        "why",
        "abcdefghij",
        "e\u{301}",
    ];
    let mut editor = Editor::default();
    editor.set(format!("{} ", words.join(" ")).repeat(3));
    let text = editor.text().to_owned();
    let ends = text
        .grapheme_indices(true)
        .map(|(at, grapheme)| at + grapheme.len());
    let cursors: Vec<usize> = std::iter::once(0).chain(ends).collect();
    for width in 12..40 {
        for &cursor in &cursors {
            editor.set_cursor(cursor);
            let layout = editor.layout(width);
            let rows = texts(&layout);
            assert!(
                layout
                    .rows
                    .iter()
                    .all(|row| row.width() <= usize::from(width)),
                "{rows:?}"
            );
            // Every word is whole in one row: none is split.
            let pieces = rows.iter().flat_map(|row| row.split_whitespace());
            assert!(
                pieces.clone().all(|piece| words
                    .iter()
                    .any(|word| word.split('\t').any(|part| part == piece))),
                "{rows:?}"
            );
            // The caret is inside the input, after exactly the text before
            // the cursor: the rows above it, then its row up to its column.
            assert!(
                layout.cursor_column < usize::from(width),
                "{cursor} at {width}: {rows:?}"
            );
            let row = rows.get(layout.cursor_row).map_or("", String::as_str);
            let column = layout.cursor_column - 2;
            let drawn: String = row
                .graphemes(true)
                .scan(0, |at, grapheme| {
                    *at += grapheme.width();
                    Some((*at, grapheme))
                })
                .take_while(|(at, _)| *at <= column)
                .map(|(_, grapheme)| grapheme)
                .collect();
            let above = rows.get(..layout.cursor_row).unwrap_or_default().concat();
            let before = text.get(..cursor).unwrap_or_default();
            assert_eq!(
                solid(&above) + &solid(&drawn),
                solid(before),
                "{cursor} at {width}: {rows:?}"
            );
            // Past a row's text only in the spaces its break dropped.
            let after_row = drawn.width() == row.width() && before.ends_with(' ');
            assert!(
                drawn.width() == column || after_row,
                "{cursor} at {width}: {rows:?}"
            );
        }
    }
}

#[test]
fn a_cursor_in_the_space_after_a_full_row_stays_inside_the_input() {
    let mut editor = Editor::default();
    editor.set("abcdefghij xyz");
    editor.set_cursor(10);
    let layout = editor.layout(12);
    assert!(layout.cursor_column < 12, "{}", layout.cursor_column);
    editor.set("abcdefghij\nxyz");
    editor.set_cursor(10);
    let layout = editor.layout(12);
    assert!(layout.cursor_column < 12, "{}", layout.cursor_column);
}

#[test]
fn the_cursor_never_lands_inside_a_grapheme() {
    let mut editor = Editor::default();
    editor.set("e\u{301} 👩\u{200d}💻x");
    editor.home();
    editor.word_right();
    assert_eq!(editor.cursor(), "e\u{301}".len());
    editor.backspace();
    assert_eq!(editor.text(), " 👩\u{200d}💻x");
    editor.set_cursor(" 👩".len());
    assert_eq!(editor.cursor(), 1);
    editor.delete();
    assert_eq!(editor.text(), " x");
    // Deleting between two pieces that join into one grapheme leaves the
    // cursor after it.
    let joins: [(&str, usize, fn(&mut Editor)); 6] = [
        ("e\n\u{301}", 2, Editor::backspace),
        ("e\n\u{301}", 1, Editor::delete),
        ("🇺x🇸", "🇺x".len(), Editor::backspace),
        ("🇺x🇸", "🇺".len(), Editor::delete),
        ("👩\u{200d}x💻", "👩\u{200d}x".len(), Editor::backspace),
        ("e\nab\u{301}", 2, Editor::delete_word_after),
    ];
    for (text, at, edit) in joins {
        editor.set(text);
        editor.set_cursor(at);
        edit(&mut editor);
        let edited = editor.text();
        let ends = edited
            .grapheme_indices(true)
            .map(|(at, grapheme)| at + grapheme.len());
        let boundaries: Vec<usize> = std::iter::once(0).chain(ends).collect();
        assert!(
            boundaries.contains(&editor.cursor()),
            "{text:?} -> {edited:?} at {}",
            editor.cursor()
        );
    }
    editor.set("a\r\nb\rc");
    assert_eq!(editor.text(), "a\nb\nc");
    editor.set("\u{301}");
    editor.home();
    editor.insert("e");
    assert_eq!(editor.cursor(), "e\u{301}".len());
}

#[test]
fn a_history_entry_with_a_carriage_return_is_walked_like_any_other() {
    let history = ["old".to_owned(), "a\r\nb".to_owned(), "new".to_owned()];
    let mut editor = Editor::default();
    editor.set("draft");
    editor.home();
    editor.up(&history);
    editor.up(&history);
    assert!(editor.recalled());
    editor.up(&history);
    assert_eq!(editor.text(), "old");
    editor.down(&history);
    editor.down(&history);
    editor.down(&history);
    assert_eq!(editor.text(), "draft");
}

#[test]
fn drop_question_is_a_no_op_when_not_answering() {
    let mut editor = Editor::default();
    editor.set("keep me");
    editor.drop_question();
    assert_eq!(editor.text(), "keep me");

    let history = ["earlier".to_owned()];
    editor.home();
    editor.up(&history);
    assert_eq!(editor.text(), "earlier");
    editor.drop_question();
    editor.down(&history);
    assert_eq!(editor.text(), "keep me");
}

#[test]
fn one_row_keeps_the_cursor_in_sight() {
    let mut editor = Editor::default();
    let row = |editor: &Editor, width| {
        let (row, column) = editor.row(width);
        (row.to_string(), column)
    };
    assert_eq!(row(&editor, 8), (String::new(), 0));
    editor.set("one two three");
    assert_eq!(row(&editor, 20), ("one two three".to_owned(), 13));
    assert_eq!(row(&editor, 8), ("o three".to_owned(), 7));
    editor.home();
    assert_eq!(row(&editor, 8), ("one two ".to_owned(), 0));
    // Two columns each, never cut in half.
    editor.set("平均平均");
    assert_eq!(row(&editor, 4), ("均".to_owned(), 2));
    editor.set("a\tb\ne\u{301}");
    assert_eq!(row(&editor, 9), ("a b e\u{301}".to_owned(), 5));
    for width in 0..4 {
        assert!(row(&editor, width).1 <= width);
    }
}
