use ratatui_core::style::Modifier;
use ratatui_core::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

use crate::markdown::{Palette, Plain, render};

fn rendered(markdown: &str, width: Option<usize>) -> Vec<Line<'static>> {
    let lines = render(markdown, &Palette::default(), width, &Plain);
    lines.into_iter().map(|(line, _)| line).collect()
}

fn text(markdown: &str, width: usize) -> Vec<String> {
    let lines = rendered(markdown, Some(width));
    lines
        .iter()
        .map(|line| line.to_string().trim_end().to_owned())
        .collect()
}

const WIDE: &str = "\
| Tool | What it did |
| --- | --- |
| read | Read the first five lines of the workspace manifest, which name the package and its edition |
| shell | Ran ls on a path that does not exist and failed with exit code 2 |
";

#[test]
fn a_table_that_fits_is_drawn_at_its_widest_cells_with_a_bold_header() {
    let markdown = "| a | bb |\n| - | - |\n| ccc | d |\n";
    assert_eq!(text(markdown, 80), ["a     bb", "ccc   d"]);
    let lines = rendered(markdown, Some(80));
    let header = lines
        .first()
        .and_then(|line| line.spans.iter().find(|span| span.content == "a"));
    let bold = Modifier::BOLD | Modifier::UNDERLINED;
    assert!(header.is_some_and(|span| span.style.add_modifier.contains(bold)));
}

#[test]
fn a_wide_table_wraps_its_cells_in_columns_that_fit() {
    let lines = text(WIDE, 50);
    assert!(lines.iter().all(|line| line.width() <= 50), "{lines:#?}");
    let words = |text: &str| {
        text.split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let drawn: Vec<String> = lines.iter().flat_map(|line| words(line)).collect();
    assert!(
        words(WIDE)
            .iter()
            .filter(|word| word.chars().all(char::is_alphanumeric))
            .all(|word| drawn.contains(word)),
        "{lines:#?}"
    );
    // Each row's first line starts with its tool, the second column beside it.
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("read") && line.contains("Read the")),
        "{lines:#?}"
    );
    // Rows that wrapped are apart.
    assert!(lines.iter().any(String::is_empty), "{lines:#?}");
}

#[test]
fn a_table_too_narrow_for_its_columns_is_drawn_as_records() {
    let lines = text(WIDE, 16);
    assert!(lines.iter().all(|line| line.width() <= 16), "{lines:#?}");
    assert_eq!(
        lines.first().map(String::as_str),
        Some("Tool"),
        "{lines:#?}"
    );
    assert_eq!(
        lines.get(1).map(String::as_str),
        Some("  read"),
        "{lines:#?}"
    );
    assert!(lines.iter().any(|line| line == "What it did"), "{lines:#?}");
}

#[test]
fn a_br_breaks_a_cell_and_a_line() {
    let lines = text("| a | b |\n| - | - |\n| one<br>two | x |\n", 80);
    assert_eq!(lines, ["a     b", "one   x", "two"]);
    assert_eq!(text("first<br/>second", 80), ["first", "second"]);
}

/// A tab in a cell is measured as the four spaces it is drawn as, so the
/// cell stays on one row when there is room.
#[test]
fn a_cell_with_a_tab_fits_on_one_row() {
    let markdown = "| a\tb | c |\n| - | - |\n| d | e |\n";
    assert_eq!(text(markdown, 80), ["a    b   c", "d        e"]);
}

/// A tab in a header is drawn as four spaces in its record label, and the
/// values after the labels stay in one column.
#[test]
fn a_records_label_with_a_tab_keeps_its_values_aligned() {
    let markdown = "| a\tb | c | d |\n| - | - | - |\n| abcdef | abcdef | abcdef |\n";
    let lines = rendered(markdown, Some(22));
    let rows = crate::wrap::wrap_all(&lines, 22);
    let rows: Vec<String> = rows.iter().map(ToString::to_string).collect();
    assert_eq!(rows, ["a    b  abcdef", "c       abcdef", "d       abcdef"]);
}

/// A link's target and inline HTML are written in the cell they are in.
#[test]
fn a_link_and_inline_html_in_a_cell_stay_in_the_table() {
    let rows = "| docs | [guide](https://e.x/g) <kbd>k</kbd> |\n| home | <https://e.x> |\n";
    let markdown = format!("| name | where |\n| - | - |\n{rows}\nafter\n");
    let docs = "docs   guide (https://e.x/g) <kbd>k</kbd>";
    let expected = ["name   where", docs, "home   https://e.x", "", "after"];
    assert_eq!(text(&markdown, 80), expected);
}

/// Shrunk columns use all the room, none past its widest cell.
#[test]
fn shrunk_columns_fill_the_room_within_their_widest_cells() {
    let cell = |words: usize| super::Cell {
        lines: vec![vec![Span::from(vec!["word"; words].join(" "))]],
    };
    let (rows, natural) = ([vec![cell(7), cell(5), cell(9)]], [34, 24, 44]);
    assert_eq!(super::fit(&rows, &natural, 17), None);
    for room in 18..102 {
        let widths = super::fit(&rows, &natural, room).unwrap_or_default();
        assert_eq!(widths.iter().sum::<usize>(), room, "{widths:?}");
        let mut bounded = widths.iter().zip(natural);
        assert!(
            bounded.all(|(width, wide)| (6..=wide).contains(width)),
            "{widths:?}"
        );
    }
}

/// Shares are split by want even when a want times the spare room passes
/// `usize`.
#[test]
fn shares_of_widths_whose_product_passes_usize_stay_proportional() {
    let (wide, least) = (usize::MAX / 4, super::NARROWEST);
    let even = super::fit(&[], &[wide, wide], wide).unwrap_or_default();
    let half = least + (wide - 2 * least) / 2;
    assert_eq!(even, [half + 1, half]);

    let uneven = super::fit(&[], &[wide, wide / 2], wide).unwrap_or_default();
    assert_eq!(uneven.iter().sum::<usize>(), wide, "{uneven:?}");
    let shares: Vec<usize> = uneven.iter().map(|width| width - least).collect();
    let (more, less) = (shares.first().copied(), shares.get(1).copied());
    let twice = more.zip(less).map(|(more, less)| more.abs_diff(2 * less));
    assert!(twice.is_some_and(|off| off <= 2 * least), "{uneven:?}");
}
