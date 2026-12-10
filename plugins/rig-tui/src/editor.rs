//! The input editor.

use bevy_ecs::prelude::*;
use bevy_reflect::prelude::*;
use ratatui::layout::Position;
use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph};
use rig_ecs::agent::ActiveTurn;
use rig_harness::main_agent::ShownAgent;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::hints::{self, HintOrder, Key, KeyHint, KeyHints, fit_keys};
use super::input::InputContext;
use super::keys::KeyFocus;
use super::panel::PanelCanvas;
use super::pick::Choices;
use super::status::{StatusLine, StatusSources};
use super::theme::Theme;
use super::wrap::wrap_typed;

/// The prompt before the first line of the input.
const PROMPT: &str = "› ";

/// Most lines an editor that fits its text shows; past them it scrolls to
/// keep the cursor in sight.
const MOST_LINES: usize = 10;

/// A text being typed: multiline, with a cursor and emacs-style editing
/// keys. The keys type into the [`MainEditor`], or into the editor of the
/// panel with the [`KeyFocus`](crate::KeyFocus); Enter sends the main
/// one's text to the shown agent. A plugin reads and edits a draft as the
/// keys do (a template, a dictated message, the text an editor wrote), the
/// main one through [`MainInput`]; `is_changed` on it says the draft was
/// edited. Up and Down move between lines; Up on the first line goes to
/// its start, and from there to the [`PromptHistory`](crate::PromptHistory),
/// keeping the draft, which Down past the newest prompt brings back; Ctrl+P
/// goes there from anywhere on the first line. While a prompt of it is
/// shown unchanged with the cursor at its start or end, Up and Down walk
/// the history. Text of the person's that the editor drops unsent goes to
/// the history, so Up brings it back: the draft behind a prompt shown when
/// another text replaces it, and what [`clear`](Self::clear) empties; a
/// question's answer never does, and Up in it stays in it. In a panel
/// placed at the top, the bottom or below the input, it is as tall as its
/// text, up to ten lines. The editor the keys type into shows its keys in
/// its top row while it is empty.
///
/// ```no_run
/// use rig_harness::prelude::*;
/// use rig_tui::MainInput;
///
/// /// Puts a template in the input.
/// fn template(mut input: MainInput) {
///     input.set("Review the diff for:\n- ");
/// }
/// ```
#[derive(Component, Reflect, Clone, Debug, Default)]
#[reflect(Component, Default)]
#[require(Caret)]
pub struct Editor {
    text: String,
    /// A byte offset in `text`, on a grapheme boundary.
    cursor: usize,
    mode: Mode,
    /// The texts for the history, in the order the editor gave them up:
    /// the person's dropped unsent and those sent (`true`).
    kept: Vec<(String, bool)>,
}

/// What the editor is currently holding besides its visible text.
#[derive(Reflect, Clone, Debug, Default)]
enum Mode {
    #[default]
    Composing,
    Browsing(usize, String, String),
    /// The answer to the question `ask`, the person's text kept as `draft`.
    Answering {
        ask: Entity,
        draft: String,
    },
}

/// Marks the editor the keys type into while no panel has the
/// [`KeyFocus`](crate::KeyFocus), whose text Enter sends to the shown
/// agent, and which a recalled message or a reload's draft comes back to:
/// the default screen's. An app that builds its own screen marks its own.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct MainEditor;

/// The main editor's text, to read or edit. A system with it is skipped
/// when there is no such editor, as in an app without the default screen.
pub type MainInput<'w, 's> = Single<'w, 's, &'static mut Editor, With<MainEditor>>;

/// Where an editor drew the cursor of the keys, on screen, while it has
/// them and no picker does.
#[derive(Component, Default)]
pub(crate) struct Caret(pub(crate) Option<Position>);

/// The input laid out to a width: its rows and where the cursor is.
pub(crate) struct Layout {
    pub(crate) rows: Vec<Line<'static>>,
    pub(crate) cursor_row: usize,
    pub(crate) cursor_column: usize,
}

impl Editor {
    /// The text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The cursor: a byte offset in [`Self::text`], on a grapheme
    /// boundary.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Whether nothing is typed.
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Replaces the text, with the cursor at its end and each `\r\n` or `\r`
    /// as a newline. The text replaced is not kept, as a plugin edits with
    /// it too: one that discards the person's text calls
    /// [`clear`](Self::clear) first. Another text ends browsing the history,
    /// keeping the draft behind it there.
    pub fn set(&mut self, text: impl Into<String>) {
        let text = newlines(text.into());
        if text != self.text {
            self.stop_browsing();
        }
        self.show(text);
    }

    /// Puts the cursor at byte `offset`, or the nearest grapheme boundary
    /// before it.
    pub fn set_cursor(&mut self, offset: usize) {
        let starts = self.text.grapheme_indices(true).map(|(at, _)| at);
        self.cursor = starts.take_while(|at| *at <= offset).last().unwrap_or(0);
        if offset >= self.text.len() {
            self.cursor = self.text.len();
        }
    }

    /// Moves the cursor to the end of the grapheme it is in, if any, as
    /// text typed before a combining mark, or deleted between two that
    /// join, makes one.
    fn settle(&mut self) {
        let ends = self
            .text
            .grapheme_indices(true)
            .map(|(at, grapheme)| at + grapheme.len());
        let mut ends = std::iter::once(0).chain(ends);
        self.cursor = ends
            .find(|end| *end >= self.cursor)
            .unwrap_or(self.text.len());
    }

    /// Shows `text`, with the cursor at its end, keeping the history's
    /// place.
    fn show(&mut self, text: String) {
        self.text = text;
        self.cursor = self.text.len();
    }

    /// Empties the editor and stops browsing the history. The person's
    /// text, and the draft behind a prompt of the history shown, go to
    /// the history.
    pub fn clear(&mut self) {
        let recalled = self.recalled();
        self.stop_browsing();
        let text = std::mem::take(&mut self.text);
        if !recalled {
            self.keep(text);
        }
        self.cursor = 0;
    }

    /// Takes the text out, leaving the input empty, for the caller to send
    /// or keep. The draft behind a prompt of the history shown goes to the
    /// history.
    pub fn take(&mut self) -> String {
        self.cursor = 0;
        self.stop_browsing();
        std::mem::take(&mut self.text)
    }

    /// Gives the input to the question `ask` answered in it, with its
    /// `initial` answer, stashing the person's text (the draft behind a
    /// recalled prompt, else the text). Until
    /// [`take_answer`](Self::take_answer) or
    /// [`drop_question`](Self::drop_question), nothing it drops is kept.
    pub(crate) fn answer(&mut self, ask: Entity, initial: impl Into<String>) {
        let draft = match std::mem::take(&mut self.mode) {
            Mode::Browsing(_, entry, draft) if entry == self.text => draft,
            Mode::Answering { draft, .. } => draft,
            Mode::Browsing(_, _, draft) => {
                self.keep(draft);
                self.take()
            }
            Mode::Composing => self.take(),
        };
        self.show(newlines(initial.into()));
        self.mode = Mode::Answering { ask, draft };
    }

    /// The question whose answer it holds, if any.
    pub(crate) fn answering(&self) -> Option<Entity> {
        match self.mode {
            Mode::Answering { ask, .. } => Some(ask),
            Mode::Composing | Mode::Browsing(..) => None,
        }
    }

    /// Hands the answer it holds to the question `to`, which took the place
    /// of the one it was for.
    pub(crate) fn answer_instead(&mut self, to: Entity) {
        if let Mode::Answering { ask, .. } = &mut self.mode {
            *ask = to;
        }
    }

    /// Takes a question's answer out when the question closes and restores
    /// the person's draft.
    pub(crate) fn take_answer(&mut self) -> String {
        let answer = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.drop_question();
        answer
    }

    /// For a question gone without closing: drops its answer and puts back
    /// the person's text taken out for it.
    pub(crate) fn drop_question(&mut self) {
        if let Mode::Answering { draft, .. } = &mut self.mode {
            let draft = std::mem::take(draft);
            self.mode = Mode::Composing;
            self.show(draft);
        }
    }

    /// Whether a prompt of the history is shown unchanged.
    pub(crate) fn recalled(&self) -> bool {
        matches!(&self.mode, Mode::Browsing(_, entry, _) if *entry == self.text)
    }

    /// The person's own text: the draft behind a prompt of the history
    /// shown unchanged or a question being answered, else the text.
    pub(crate) fn unsent(&self) -> &str {
        match &self.mode {
            Mode::Browsing(_, entry, draft) if *entry == self.text => draft,
            Mode::Answering { draft, .. } => draft,
            Mode::Composing | Mode::Browsing(..) => &self.text,
        }
    }

    /// Records `text`, which the caller sent, for the history, after what
    /// the editor dropped before it.
    pub(crate) fn sent(&mut self, text: String) {
        self.kept.push((text, true));
    }

    /// The texts dropped or sent (`true`) since the last call, in order,
    /// for the history. An edited prompt of the history is the person's own text
    /// from now on.
    pub(crate) fn take_dropped(&mut self) -> Vec<(String, bool)> {
        if !self.recalled() {
            self.stop_browsing();
        }
        std::mem::take(&mut self.kept)
    }

    /// Stops browsing the history, keeping the draft there: a prompt of it
    /// shown is the person's own text from now on, as if typed.
    pub(crate) fn stop_browsing(&mut self) {
        if let Mode::Browsing(_, _, draft) = &mut self.mode {
            let draft = std::mem::take(draft);
            self.mode = Mode::Composing;
            self.keep(draft);
        }
    }

    /// Keeps `text` for the history as the newest, unless it is blank or an
    /// answer.
    fn keep(&mut self, text: String) {
        if self.answering().is_none() && !text.trim().is_empty() {
            self.kept.push((text, false));
        }
    }

    /// Types `text` at the cursor, which ends up after it.
    pub fn insert(&mut self, text: &str) {
        let text = newlines(text.to_owned());
        self.text.insert_str(self.cursor, &text);
        self.cursor += text.len();
        self.settle();
    }

    /// Types `character` at the cursor, which ends up after it.
    pub fn insert_char(&mut self, character: char) {
        self.text.insert(self.cursor, character);
        self.cursor += character.len_utf8();
        self.settle();
    }

    /// Replaces the bytes `start..self.cursor()` with `text`.
    pub(crate) fn replace_before_cursor(&mut self, start: usize, text: &str) {
        if start <= self.cursor && self.text.is_char_boundary(start) {
            self.text.replace_range(start..self.cursor, text);
            self.cursor = start + text.len();
            self.settle();
        }
    }

    /// Enter with a `\` before the cursor: the `\` becomes a newline.
    /// Returns whether it did.
    pub(crate) fn continue_line(&mut self) -> bool {
        if self
            .text
            .get(..self.cursor)
            .is_some_and(|before| before.ends_with('\\'))
        {
            self.cursor -= 1;
            self.text.remove(self.cursor);
            self.insert_char('\n');
            return true;
        }
        false
    }

    /// Where the grapheme before `from` starts, so an emoji or an accented
    /// letter moves and deletes as one.
    fn previous_boundary(&self, from: usize) -> usize {
        self.text
            .get(..from)
            .and_then(|before| before.grapheme_indices(true).next_back())
            .map_or(0, |(index, _)| index)
    }

    /// Where the grapheme at `from` ends.
    fn next_boundary(&self, from: usize) -> usize {
        self.text
            .get(from..)
            .and_then(|after| after.graphemes(true).next())
            .map_or(self.text.len(), |grapheme| from + grapheme.len())
    }

    /// A grapheme back.
    pub fn left(&mut self) {
        self.cursor = self.previous_boundary(self.cursor);
    }

    /// A grapheme forward.
    pub fn right(&mut self) {
        self.cursor = self.next_boundary(self.cursor);
    }

    /// The start of the word before the cursor.
    fn word_start(&self) -> usize {
        self.text
            .get(..self.cursor)
            .unwrap_or("")
            .grapheme_indices(true)
            .rev()
            .skip_while(|(_, g)| !word_grapheme(g))
            .take_while(|(_, g)| word_grapheme(g))
            .last()
            .map_or(0, |(at, _)| at)
    }

    /// The end of the word after the cursor.
    fn word_end(&self) -> usize {
        self.text
            .get(self.cursor..)
            .unwrap_or("")
            .grapheme_indices(true)
            .skip_while(|(_, g)| !word_grapheme(g))
            .take_while(|(_, g)| word_grapheme(g))
            .last()
            .map_or(self.text.len(), |(at, g)| self.cursor + at + g.len())
    }

    /// The start of the word before the cursor.
    pub fn word_left(&mut self) {
        self.cursor = self.word_start();
    }

    /// The end of the word after the cursor.
    pub fn word_right(&mut self) {
        self.cursor = self.word_end();
    }

    /// The start of the cursor's line.
    fn line_start(&self) -> usize {
        self.text
            .get(..self.cursor)
            .and_then(|before| before.rfind('\n'))
            .map_or(0, |index| index + 1)
    }

    /// The end of the cursor's line.
    fn line_end(&self) -> usize {
        self.text
            .get(self.cursor..)
            .and_then(|after| after.find('\n'))
            .map_or(self.text.len(), |index| self.cursor + index)
    }

    /// The start of the cursor's line.
    pub fn home(&mut self) {
        self.cursor = self.line_start();
    }

    /// The end of the cursor's line.
    pub fn end(&mut self) {
        self.cursor = self.line_end();
    }

    /// Deletes the grapheme before the cursor.
    pub fn backspace(&mut self) {
        self.remove(self.previous_boundary(self.cursor)..self.cursor);
    }

    /// Deletes the grapheme after the cursor.
    pub fn delete(&mut self) {
        self.remove(self.cursor..self.next_boundary(self.cursor));
    }

    /// Deletes the word before the cursor.
    pub fn delete_word_before(&mut self) {
        self.remove(self.word_start()..self.cursor);
    }

    /// Deletes the word after the cursor.
    pub fn delete_word_after(&mut self) {
        self.remove(self.cursor..self.word_end());
    }

    /// Deletes to the start of the line, or the newline before it when the
    /// cursor is at the start already.
    pub fn delete_to_line_start(&mut self) {
        let start = match self.line_start() {
            start if start == self.cursor => self.previous_boundary(start),
            start => start,
        };
        self.remove(start..self.cursor);
    }

    /// Deletes to the end of the line, or the newline after it when the
    /// cursor is at the end already.
    pub fn delete_to_line_end(&mut self) {
        let end = match self.line_end() {
            end if end == self.cursor => self.next_boundary(end),
            end => end,
        };
        self.remove(self.cursor..end);
    }

    /// Deletes the bytes `range`, the cursor at their place, or past the
    /// grapheme the text on each side joins into there.
    fn remove(&mut self, range: std::ops::Range<usize>) {
        self.cursor = range.start;
        self.text.replace_range(range, "");
        self.settle();
    }

    /// The cursor's column on its line, in graphemes.
    fn column(&self) -> usize {
        self.text
            .get(self.line_start()..self.cursor)
            .map_or(0, |line| line.graphemes(true).count())
    }

    /// Moves to `column` of the line starting at `start`, or its end.
    fn move_to_column(&mut self, start: usize, column: usize) {
        let line = self.text.get(start..).unwrap_or_default();
        let line = line.split('\n').next().unwrap_or_default();
        self.cursor = start
            + line
                .grapheme_indices(true)
                .nth(column)
                .map_or(line.len(), |(index, _)| index);
    }

    /// Whether Up and Down walk the history: a prompt of it is shown
    /// unchanged, the cursor at its start or end.
    fn walking(&self) -> bool {
        self.recalled() && (self.cursor == 0 || self.cursor == self.text.len())
    }

    /// Up: the previous prompt of `history` (oldest first) while walking
    /// it, else the line above, else the start of the first line, else
    /// the newest prompt, keeping the text as the draft.
    pub fn up(&mut self, history: &[String]) {
        self.up_from(history, true);
    }

    /// Ctrl+P: as [`up`](Self::up), but from anywhere on the first line
    /// straight to the history.
    pub(crate) fn line_up(&mut self, history: &[String]) {
        self.up_from(history, false);
    }

    /// Up, going first to the start of the first line if `to_start`. A
    /// question's answer is not a prompt, so Up stays in it.
    fn up_from(&mut self, history: &[String], to_start: bool) {
        let history = if self.answering().is_some() {
            &[]
        } else {
            history
        };
        let start = self.line_start();
        if self.walking() || (start == 0 && (self.cursor == 0 || !to_start)) {
            self.history_back(history);
            return;
        }
        if start == 0 {
            self.cursor = 0;
            return;
        }
        let column = self.column();
        let above = self
            .text
            .get(..start - 1)
            .and_then(|before| before.rfind('\n'))
            .map_or(0, |index| index + 1);
        self.move_to_column(above, column);
    }

    /// Down: the next prompt of `history`, or the draft after the newest,
    /// while walking it, else the line below, else the end of the last
    /// line.
    pub fn down(&mut self, history: &[String]) {
        if self.walking() {
            self.history_forward(history);
            return;
        }
        let end = self.line_end();
        if end == self.text.len() {
            self.cursor = end;
            return;
        }
        let column = self.column();
        self.move_to_column(end + 1, column);
    }

    fn history_back(&mut self, history: &[String]) {
        if !self.recalled() {
            self.stop_browsing();
        }
        let (index, draft) = match &self.mode {
            Mode::Browsing(index, entry, draft) => match place(*index, entry, history) {
                0 => return,
                index => (index - 1, draft.clone()),
            },
            Mode::Answering { .. } => return,
            Mode::Composing if history.is_empty() => return,
            Mode::Composing => (history.len() - 1, self.text.clone()),
        };
        self.browse(history, index, draft);
    }

    fn history_forward(&mut self, history: &[String]) {
        let Mode::Browsing(index, entry, draft) = &mut self.mode else {
            return;
        };
        let next = place(*index, entry, history) + 1;
        let draft = std::mem::take(draft);
        if next < history.len() {
            self.browse(history, next, draft);
        } else {
            self.mode = Mode::Composing;
            self.show(draft);
        }
    }

    /// Shows the history entry at `index`.
    fn browse(&mut self, history: &[String], index: usize, draft: String) {
        let text = history.get(index).cloned().unwrap_or_default();
        self.mode = Mode::Browsing(index, text.clone(), draft);
        self.show(text);
    }

    /// The rows it fits its text in, `width` columns wide with its border:
    /// one line at least, [`MOST_LINES`] at most.
    pub(crate) fn fit_rows(&self, width: u16) -> u16 {
        let lines = self.layout(width.saturating_sub(2)).rows.len();
        u16::try_from(lines.clamp(1, MOST_LINES) + 2).unwrap_or(u16::MAX)
    }

    /// The text laid out in rows `width` columns wide, each line word
    /// wrapped as typed text, the first row after the prompt and the others
    /// indented under it. A tab or other control character shows as a space
    /// per byte. The cursor stays inside the rows: at the end of a line on a
    /// full row it goes to a new row, and in the spaces a row break dropped
    /// it stays after the row while there is room, else starts the next.
    pub(crate) fn layout(&self, width: u16) -> Layout {
        // The prompt is two columns wide.
        let width = usize::from(width).max(3) - 2;
        let mut rows = Vec::new();
        let mut cursor = (0, 0);
        let mut start = 0;
        for line in self.text.split('\n') {
            let shown: String = line
                .chars()
                .map(|character| match character.is_control() {
                    true => " ".repeat(character.len_utf8()),
                    false => character.to_string(),
                })
                .collect();
            let at = self
                .cursor
                .checked_sub(start)
                .filter(|at| *at <= line.len());
            let mut end = 0;
            for (row, joint) in wrap_typed(&Line::from(shown.as_str()), width) {
                let (gap, indent) = joint
                    .as_ref()
                    .map_or(("", 0), |joint| (joint.gap.as_str(), joint.indent));
                let from = end + gap.len();
                if let Some(at) = at
                    && (end..from).contains(&at)
                {
                    let dropped = gap.get(..at - end).map_or(0, UnicodeWidthStr::width);
                    let column = rows.last().map_or(0, Line::width) + dropped;
                    cursor = match column < width {
                        true => (rows.len().saturating_sub(1), column),
                        false => (rows.len(), indent),
                    };
                }
                let bytes: usize = row.spans.iter().map(|span| span.content.len()).sum();
                end = from + bytes.saturating_sub(indent);
                if let Some(at) = at
                    && (from..=end).contains(&at)
                {
                    let before = shown.get(from..at).map_or(0, UnicodeWidthStr::width);
                    cursor = (rows.len(), indent + before);
                }
                rows.push(row);
            }
            if at == Some(line.len()) && cursor.1 >= width {
                cursor = (rows.len(), 0);
                rows.push(Line::default());
            }
            start += line.len() + 1;
        }
        let rows = rows.into_iter().enumerate().map(|(index, row)| {
            let prefix = if index == 0 { PROMPT } else { "  " };
            let mut spans = vec![Span::from(prefix).dim()];
            spans.extend(row.spans);
            Line::from(spans)
        });
        Layout {
            rows: rows.collect(),
            cursor_row: cursor.0,
            cursor_column: cursor.1 + 2,
        }
    }
}

/// `text` with each `\r\n` or lone `\r` as a `\n`.
fn newlines(text: String) -> String {
    match text.contains('\r') {
        true => text.replace("\r\n", "\n").replace('\r', "\n"),
        false => text,
    }
}

/// Whether `grapheme` is part of a word: it starts with a letter, a digit
/// or `_`.
fn word_grapheme(grapheme: &str) -> bool {
    grapheme
        .chars()
        .next()
        .is_some_and(|first| first.is_alphanumeric() || first == '_')
}

/// Where the history entry `(index, text)` is now: at its index while it is
/// still there, else where its text moved, else past the newest.
fn place(index: usize, text: &str, history: &[String]) -> usize {
    if history.get(index).map(String::as_str) == Some(text) {
        return index;
    }
    history
        .iter()
        .rposition(|entry| entry == text)
        .unwrap_or(history.len())
}

/// Draws each editor with room into its canvas, on the input's band with a
/// row above and below and a cell each side, scrolled to
/// keep its cursor in sight. The one the keys type into is titled by the
/// question it answers, if any, and while nothing is typed says over its
/// text the question's keys, how to take the keys back from a panel, what
/// the keys do with [`KeyHints`] on and then each [`KeyHint`], or while it
/// shows a prompt of the history, that Down goes back; it places the caret,
/// unless a picker or a panel without an editor has the keys. An editor with
/// a [`StatusLine`] draws it in its bottom row.
pub(crate) fn draw_editors(
    mut editors: Query<(
        Entity,
        &Editor,
        Option<&StatusLine>,
        &mut PanelCanvas,
        &mut Caret,
    )>,
    (state, choices, focus): (Res<InputContext>, Choices, Res<KeyFocus>),
    (shown, active): (Res<ShownAgent>, Query<(), With<ActiveTurn>>),
    (theme, status, key_hints): (Res<Theme>, StatusSources, Option<Res<KeyHints>>),
    added: Query<(Entity, &KeyHint, Option<&HintOrder>)>,
) {
    let answering = state.answering().and_then(|ask| choices.shown(ask));
    let busy = shown.0.is_some_and(|agent| active.contains(agent));
    let mut idle_keys: Option<Vec<Key>> = None;
    for (entity, editor, line, mut canvas, mut caret) in &mut editors {
        let caret = &mut caret.bypass_change_detection().0;
        *caret = None;
        let area = canvas.area();
        if area.width < 3 || area.height < 3 {
            continue;
        }
        let layout = editor.layout(area.width - 2);
        let top = (layout.cursor_row + 1).saturating_sub(usize::from(area.height - 2));
        let (mut title, mut keys): (_, &[Key]) = (Line::default(), &[]);
        if state.editor() == Some(entity) {
            let elsewhere = focus.0.is_some_and(|focused| focused != entity);
            keys = match &answering {
                Some(ask) => {
                    title = Line::from(format!(" {} ", ask.title)).bold();
                    &[
                        ("Enter answers", 3),
                        ("Shift+Enter or Ctrl+J new line", 1),
                        ("Esc refuses", 2),
                    ]
                }
                None if elsewhere => &[("A panel has the keys", 1), ("Esc gives them back", 2)],
                None => idle_keys
                    .get_or_insert_with(|| hints::row(key_hints.is_some(), busy, added.iter()))
                    .as_slice(),
            };
            let keyed = !elsewhere && state.picking().is_none();
            if let Mode::Browsing(_, entry, draft) = &editor.mode
                && *entry == editor.text
                && answering.is_none()
                && keyed
            {
                keys = match draft.trim().is_empty() {
                    true => &[("An earlier prompt", 1), ("Down back to an empty input", 2)],
                    false => &[("An earlier prompt", 1), ("Down back to your draft", 2)],
                };
            } else if !editor.is_empty() {
                keys = &[];
            }
            if keyed {
                let column = u16::try_from(layout.cursor_column).unwrap_or(u16::MAX);
                let row = u16::try_from(layout.cursor_row - top).unwrap_or(0);
                let x = area.x.saturating_add(1).saturating_add(column);
                *caret = Some(Position::new(
                    x,
                    area.y.saturating_add(1).saturating_add(row),
                ));
            }
        }
        let top = u16::try_from(top).unwrap_or(u16::MAX);
        let (left, right) = match line {
            Some(line) => {
                let (left, right) = status.line(line, area.width - 2);
                let pad = |mut line: Line<'static>, at: usize| {
                    line.spans.insert(at.min(line.spans.len()), Span::from(" "));
                    line
                };
                (pad(left, 0), pad(right, usize::MAX))
            }
            None => (Line::default(), Line::default()),
        };
        let keys = fit_keys(keys, usize::from(area.width).saturating_sub(title.width()));
        // Titles, empty or not, keep the rows above and below the text.
        let block = Block::new()
            .bg(theme.input)
            .padding(Padding::horizontal(1))
            .title(title.left_aligned())
            .title(Line::from(keys).dim().right_aligned())
            .title_bottom(left.left_aligned())
            .title_bottom(right.right_aligned());
        canvas.render(Paragraph::new(layout.rows).scroll((top, 0)).block(block));
    }
}

#[cfg(test)]
mod tests;
