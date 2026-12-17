//! The draft: Unicode text edited by grapheme cluster. It lives in memory
//! only; nothing here writes it anywhere, and dropping it forgets it.

use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Text being written, with a cursor that always sits between graphemes.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Draft {
    text: String,
    /// A byte offset on a grapheme boundary.
    cursor: usize,
}

impl Draft {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// The text, leaving the draft empty.
    pub fn take(&mut self) -> String {
        self.cursor = 0;
        std::mem::take(&mut self.text)
    }

    /// Replaces the text and puts the cursor at its end.
    pub fn set(&mut self, text: &str) {
        self.text = text.to_owned();
        self.cursor = self.text.len();
    }

    fn before(&self) -> &str {
        self.text.get(..self.cursor).unwrap_or_default()
    }

    fn after(&self) -> &str {
        self.text.get(self.cursor..).unwrap_or_default()
    }

    /// Inserts typed or pasted text; carriage returns become newlines.
    pub fn insert(&mut self, s: &str) {
        let s = s.replace("\r\n", "\n").replace('\r', "\n");
        self.text.insert_str(self.cursor, &s);
        self.cursor += s.len();
    }

    fn prev(&self) -> usize {
        self.before()
            .grapheme_indices(true)
            .next_back()
            .map_or(0, |(i, _)| i)
    }

    fn next(&self) -> usize {
        self.cursor + self.after().graphemes(true).next().map_or(0, str::len)
    }

    pub fn left(&mut self) {
        self.cursor = self.prev();
    }

    pub fn right(&mut self) {
        self.cursor = self.next();
    }

    pub fn backspace(&mut self) {
        let start = self.prev();
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    pub fn delete(&mut self) {
        let end = self.next();
        self.text.replace_range(self.cursor..end, "");
    }

    fn line_start(&self) -> usize {
        self.before().rfind('\n').map_or(0, |i| i + 1)
    }

    fn line_end(&self) -> usize {
        self.after()
            .find('\n')
            .map_or(self.text.len(), |i| self.cursor + i)
    }

    pub fn home(&mut self) {
        self.cursor = self.line_start();
    }

    pub fn end(&mut self) {
        self.cursor = self.line_end();
    }

    /// Deletes from the start of the line to the cursor.
    pub fn kill_line(&mut self) {
        let start = self.line_start();
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    /// Deletes the word before the cursor and the spaces after it.
    pub fn kill_word(&mut self) {
        let before = self.before();
        let trimmed = before.trim_end_matches([' ', '\t']);
        let start = trimmed
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map_or(0, |(i, c)| i + c.len_utf8());
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    fn column(&self) -> usize {
        self.text
            .get(self.line_start()..self.cursor)
            .map_or(0, UnicodeWidthStr::width)
    }

    /// Moves to the line starting at `start`, at display column `col` or
    /// the nearest grapheme before it.
    fn seek(&mut self, start: usize, col: usize) {
        let line = self
            .text
            .get(start..)
            .unwrap_or_default()
            .split('\n')
            .next()
            .unwrap_or_default();
        let (mut width, mut at) = (0, start);
        for g in line.graphemes(true) {
            let w = g.width();
            if width + w > col {
                break;
            }
            width += w;
            at += g.len();
        }
        self.cursor = at;
    }

    /// Moves a line up; false on the first line.
    pub fn up(&mut self) -> bool {
        let start = self.line_start();
        if start == 0 {
            return false;
        }
        let col = self.column();
        let prev = self
            .text
            .get(..start - 1)
            .and_then(|t| t.rfind('\n'))
            .map_or(0, |i| i + 1);
        self.seek(prev, col);
        true
    }

    /// Moves a line down; false on the last line.
    pub fn down(&mut self) -> bool {
        let end = self.line_end();
        if end >= self.text.len() {
            return false;
        }
        let col = self.column();
        self.seek(end + 1, col);
        true
    }

    /// The draft wrapped to `width` columns, and the cursor's row and
    /// column among those rows.
    pub fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let mut rows = Vec::new();
        let mut cursor = (0, 0);
        let mut offset = 0;
        for line in self.text.split('\n') {
            let wrapped = wrap(line, width);
            let mut at = offset;
            for (i, row) in wrapped.iter().enumerate() {
                let end = at + row.len();
                let last = i + 1 == wrapped.len();
                if self.cursor >= at && (self.cursor < end || (last && self.cursor == end)) {
                    let col = row
                        .get(..self.cursor - at)
                        .map_or(0, UnicodeWidthStr::width);
                    cursor = (rows.len(), col);
                }
                rows.push(row.clone());
                at = end;
            }
            offset += line.len() + 1;
        }
        (rows, cursor)
    }
}

/// `text` (one line) split into rows of at most `width` columns, never
/// inside a grapheme. An empty line is one empty row.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = vec![String::new()];
    let mut used = 0;
    for g in text.graphemes(true) {
        let w = g.width();
        if used + w > width && used > 0 {
            rows.push(String::new());
            used = 0;
        }
        if let Some(row) = rows.last_mut() {
            row.push_str(g);
        }
        used += w;
    }
    rows
}

#[cfg(test)]
mod tests {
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
}
