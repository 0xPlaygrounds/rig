//! A one-line prompt the client owns (`:`, `/`, a picker's query), kept
//! apart from the `rig-tui` editor so nothing typed here reaches prompt
//! history, and dropped as a whole when the prompt closes.

/// A palette choice must not follow focus or survive replacement of its owner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub recipient: super::draft::Recipient,
    pub incarnation: String,
}

impl Binding {
    pub fn current(client: &super::Client) -> Option<Self> {
        let recipient = client.focused_agent()?;
        let slot = client.slot(&recipient.session)?;
        if slot.stale.is_some() {
            return None;
        }
        Some(Self {
            incarnation: slot.incarnation.clone()?,
            recipient,
        })
    }
}

/// What a prompt is for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptKind {
    /// A `:` command line.
    Command,
    /// A directly typed owner command, separate from literal draft contents.
    Slash(Option<Binding>),
    /// Argument collection for an operation chosen from the catalog.
    Arguments {
        binding: Binding,
        address: String,
        field: Option<String>,
    },
    /// A `/` (forward) or `?` (backward) search of the focused pane.
    Search {
        /// Whether `n` moves toward the end.
        forward: bool,
    },
}

/// Editable single-line text with a cursor on a char boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LineInput {
    text: String,
    cursor: usize,
}

impl LineInput {
    /// The text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The cursor's byte offset.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Replaces the text, cursor at its end.
    pub fn set(&mut self, text: impl Into<String>) {
        self.text = text.into();
        self.cursor = self.text.len();
    }

    /// Inserts `s` at the cursor.
    pub fn insert(&mut self, s: &str) {
        let s: String = s.chars().filter(|c| !c.is_control()).collect();
        self.text.insert_str(self.cursor, &s);
        self.cursor += s.len();
    }

    fn prev(&self) -> usize {
        self.text
            .get(..self.cursor)
            .and_then(|head| head.char_indices().next_back())
            .map_or(0, |(i, _)| i)
    }

    fn next(&self) -> usize {
        self.text
            .get(self.cursor..)
            .and_then(|tail| tail.chars().next())
            .map_or(self.cursor, |c| self.cursor + c.len_utf8())
    }

    /// Deletes the char before the cursor; false when there is none.
    pub fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let at = self.prev();
        self.text.replace_range(at..self.cursor, "");
        self.cursor = at;
        true
    }

    /// Deletes the char under the cursor.
    pub fn delete(&mut self) {
        let end = self.next();
        self.text.replace_range(self.cursor..end, "");
    }

    /// Deletes the word before the cursor (`C-w`).
    pub fn delete_word(&mut self) {
        let head = self.text.get(..self.cursor).unwrap_or_default();
        let trimmed = head.trim_end();
        let start = trimmed
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map_or(0, |(i, c)| i + c.len_utf8());
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    /// Moves left one char.
    pub fn left(&mut self) {
        self.cursor = self.prev();
    }

    /// Moves right one char.
    pub fn right(&mut self) {
        self.cursor = self.next();
    }

    /// To the start.
    pub fn home(&mut self) {
        self.cursor = 0;
    }

    /// To the end.
    pub fn end(&mut self) {
        self.cursor = self.text.len();
    }
}

/// Completes `typed` (a `:` line's first word) against `names`: the
/// longest common prefix of the matches, and the matches themselves.
pub fn complete<'a>(
    typed: &str,
    names: impl IntoIterator<Item = &'a str>,
) -> (String, Vec<String>) {
    let mut matches: Vec<String> = names
        .into_iter()
        .filter(|name| name.starts_with(typed))
        .map(str::to_owned)
        .collect();
    matches.sort();
    matches.dedup();
    let Some(first) = matches.first() else {
        return (typed.to_owned(), matches);
    };
    let mut common = first.clone();
    for other in &matches {
        while !other.starts_with(common.as_str()) {
            common.pop();
        }
    }
    let common = if common.len() < typed.len() {
        typed.to_owned()
    } else {
        common
    };
    (common, matches)
}
