//! Markdown drawn as styled lines: headings, emphasis, inline code, fenced
//! code, lists, quotes and alerts, links, rules and tables. Parsing is
//! pulldown-cmark's, with strikethrough, tables, task lists and GitHub's
//! alerts on. Code sits on the palette's code tint, with a fenced block's
//! language over it when the [`Highlight`] colors it, and an alert
//! (`> [!NOTE]`) on the tint of what it is, under its name in bold.
//!
//! ```
//! use rig_markdown::markdown::{Palette, Plain, render};
//!
//! let lines = render("Some *markdown*.", &Palette::default(), None, &Plain);
//! assert_eq!(lines.len(), 1);
//! ```

use pulldown_cmark::{
    BlockQuoteKind, CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd,
};
use ratatui_core::style::{Color, Style, Stylize};
use ratatui_core::text::{Line, Span};

use table::Table;

mod table;

/// The extensions parsed: strikethrough, tables, task lists and GitHub's
/// alerts.
fn options() -> Options {
    Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TABLES
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_GFM
}

/// The tints markdown is drawn on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Palette {
    /// Behind code: a fenced block, and inline code.
    pub code: Color,
    /// Behind a note (`> [!NOTE]`).
    pub note: Color,
    /// Behind a tip (`> [!TIP]`).
    pub tip: Color,
    /// Behind something important (`> [!IMPORTANT]`).
    pub important: Color,
    /// Behind a warning (`> [!WARNING]`).
    pub warning: Color,
    /// Behind a caution (`> [!CAUTION]`).
    pub caution: Color,
    /// No colors: inline code keeps its backticks instead of a tint.
    pub plain: bool,
}

/// Colors a fenced code block's lines, such as by its language's grammar.
pub trait Highlight {
    /// What a colored line carries beside its text, such as where its
    /// colors are found.
    type Mark;

    /// The lines of `code` in `language`, each after `prefix`, with their
    /// marks, or `None` when it has no colors for `language`, so the block
    /// is drawn plain and unlabelled. A colored block is drawn under the
    /// language's name, which takes the first line's list marker. A block
    /// that names no language is never colored.
    fn block(
        &self,
        code: &str,
        language: &str,
        prefix: &[Span<'static>],
    ) -> Option<Vec<(Line<'static>, Option<Self::Mark>)>>;
}

/// No colors for any code: every block is plain and unlabelled.
#[derive(Clone, Copy, Debug, Default)]
pub struct Plain;

impl Highlight for Plain {
    type Mark = ();

    fn block(
        &self,
        _: &str,
        _: &str,
        _: &[Span<'static>],
    ) -> Option<Vec<(Line<'static>, Option<()>)>> {
        None
    }
}

/// What a line [`render`] draws is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind<M> {
    /// Text, to wrap to a width.
    Text,
    /// A line of a code block, kept whole, with its mark when the
    /// [`Highlight`] colored it.
    Code(Option<M>),
}

/// `text` as markdown on `palette`, in lines not yet wrapped, its tables
/// fit to `width` (at their widest cells with `None`), its fenced code
/// colored by `highlight`. Each line says whether it is code.
pub fn render<H: Highlight>(
    text: &str,
    palette: &Palette,
    width: Option<usize>,
    highlight: &H,
) -> Vec<(Line<'static>, Kind<H::Mark>)> {
    let mut writer = Writer {
        lines: Vec::new(),
        line: Vec::new(),
        styles: Vec::new(),
        lists: Vec::new(),
        item_marker: None,
        links: Vec::new(),
        table: None,
        gap: false,
        width,
        palette: *palette,
        alerts: Vec::new(),
        highlight,
    };
    let mut events = Parser::new_ext(text, options());
    while let Some(event) = events.next() {
        if let Event::Start(Tag::CodeBlock(kind)) = event {
            writer.block();
            let mut code = String::new();
            for part in events.by_ref() {
                match part {
                    Event::End(TagEnd::CodeBlock) => break,
                    Event::Text(text) => code.push_str(&text),
                    _ => {}
                }
            }
            writer.code_block(kind, &code);
            writer.gap = true;
        } else {
            writer.event(event);
        }
    }
    writer.flush();
    writer.lines
}

/// Whether `text` as markdown has a table, so its lines depend on the
/// width they are rendered at.
pub fn has_table(text: &str) -> bool {
    let bytes = text.as_bytes();
    if !bytes.contains(&b'|') || !bytes.contains(&b'-') {
        return false;
    }
    Parser::new_ext(text, options()).any(|event| matches!(event, Event::Start(Tag::Table(_))))
}

struct Writer<'h, H: Highlight> {
    /// The lines written, each with whether it is code.
    lines: Vec<(Line<'static>, Kind<H::Mark>)>,
    /// The line being written.
    line: Vec<Span<'static>>,
    /// Inline styles open, innermost last.
    styles: Vec<Style>,
    /// The next number of each enclosing list, or `None` for bullets.
    lists: Vec<Option<u64>>,
    /// The prefix of the current item's first line, until it is written.
    item_marker: Option<String>,
    /// Link targets of the open links, written after their text.
    links: Vec<String>,
    table: Option<Table>,
    /// A blank line goes before the next block.
    gap: bool,
    /// What tables are fit to.
    width: Option<usize>,
    palette: Palette,
    /// The open block quotes: an alert's first line and its tint, `None`
    /// for a plain quote.
    alerts: Vec<Option<(usize, Color)>>,
    highlight: &'h H,
}

impl<H: Highlight> Writer<'_, H> {
    fn style(&self) -> Style {
        self.styles.last().copied().unwrap_or_default()
    }

    fn enter(&mut self, style: Style) {
        self.styles.push(self.style().patch(style));
    }

    /// The indent of the current line: the quote depth and the list depth.
    fn prefix(&mut self) -> Vec<Span<'static>> {
        let depth = self.lists.len();
        let alerts = self.alerts.len();
        if alerts == 0 && depth == 0 {
            return Vec::new();
        }
        let mut prefix =
            Vec::with_capacity(usize::from(alerts > 0) + if depth > 0 { 2 } else { 0 });
        if alerts > 0 {
            prefix.push(Span::from(crate::wrap::spaces(alerts * 2)));
        }
        if depth > 0 {
            match self.item_marker.take() {
                Some(marker) => {
                    if depth > 1 {
                        prefix.push(Span::from(crate::wrap::spaces((depth - 1) * 2)));
                    }
                    prefix.push(Span::from(marker).cyan());
                }
                None => prefix.push(Span::from(crate::wrap::spaces(depth * 2))),
            }
        }
        prefix
    }

    /// Starts a block: a blank line after the previous one.
    fn block(&mut self) {
        self.flush();
        if self.gap && !self.lines.is_empty() && self.lists.is_empty() {
            self.lines.push((Line::default(), Kind::Text));
        }
        self.gap = false;
    }

    /// Ends the current line, if it has text.
    fn flush(&mut self) {
        if self.line.is_empty() {
            return;
        }
        if self.alerts.is_empty() && self.lists.is_empty() {
            self.lines
                .push((Line::from(std::mem::take(&mut self.line)), Kind::Text));
            return;
        }
        let mut prefix = self.prefix();
        prefix.reserve(self.line.len());
        prefix.append(&mut self.line);
        self.lines.push((Line::from(prefix), Kind::Text));
    }

    /// Writes a code block's `code` on the code tint, each line kept, empty
    /// ones too. When the highlight colors its fence's `language`, the code
    /// is in its colors under the language's name; otherwise it is plain
    /// and unlabelled.
    fn code_block(&mut self, kind: CodeBlockKind<'_>, code: &str) {
        let language = match &kind {
            CodeBlockKind::Fenced(info) => info.split_whitespace().next().unwrap_or_default(),
            CodeBlockKind::Indented => "",
        };
        let code = code.strip_suffix('\n').unwrap_or(code);
        let tint = self.palette.code;
        let mut first = self.prefix();
        let mut rest = self.prefix();
        rest.push(Span::from("  "));
        if !language.is_empty()
            && let Some(colored) = self.highlight.block(code, language, &rest)
        {
            first.push(Span::from(format!("  {language}")).dim().italic());
            self.lines.push((Line::from(first).bg(tint), Kind::Text));
            self.lines.extend(
                colored
                    .into_iter()
                    .map(|(line, mark)| (line.bg(tint), Kind::Code(mark))),
            );
        } else {
            first.push(Span::from("  "));
            let prefixes = std::iter::once(first).chain(std::iter::repeat(rest));
            for (line, mut spans) in code.split('\n').zip(prefixes) {
                spans.push(Span::from(crate::code::untabbed(line)));
                self.lines
                    .push((Line::from(spans).bg(tint), Kind::Code(None)));
            }
        }
    }

    /// Inline code: on the code tint, or in its backticks with no colors.
    fn inline_code(&mut self, code: &str) {
        let span = match self.palette.plain {
            true => Span::from(format!("`{code}`")),
            false => Span::styled(code.to_owned(), Style::new().bg(self.palette.code)),
        };
        self.line.push(span.patch_style(self.style()));
    }

    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) => {
                let style = self.style();
                crate::wrap::append(&mut self.line, &text, style);
            }
            Event::Code(code) => self.inline_code(&code),
            Event::Html(html) | Event::InlineHtml(html) if is_break(&html) => self.hard_break(),
            Event::Html(html) | Event::InlineHtml(html) => {
                let style = self.style().dim();
                for (index, line) in html.trim_end_matches('\n').split('\n').enumerate() {
                    if index > 0 {
                        self.hard_break();
                    }
                    self.line.push(Span::styled(line.to_owned(), style));
                }
            }
            Event::SoftBreak => self.line.push(Span::from(" ")),
            Event::HardBreak => self.hard_break(),
            Event::Rule => {
                self.block();
                // A hairline: blank cells underlined.
                let rule = Line::from(crate::wrap::spaces(40)).dark_gray().underlined();
                self.lines.push((rule, Kind::Text));
                self.gap = true;
            }
            Event::TaskListMarker(done) => {
                let mark = match done {
                    true => Span::from("✓ ").green().bold(),
                    false => Span::from("○ ").dim(),
                };
                self.line.push(mark);
            }
            // Math and footnotes, which `render` does not turn on.
            _ => {}
        }
    }

    fn start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => self.block(),
            Tag::Heading { level, .. } => {
                self.block();
                let style = match level {
                    HeadingLevel::H1 => Style::new().bold().underlined().cyan(),
                    HeadingLevel::H2 => Style::new().bold().cyan(),
                    _ => Style::new().bold(),
                };
                self.enter(style);
            }
            Tag::BlockQuote(kind) => {
                self.block();
                // An alert's name is written at the depth of what holds it.
                let alert = kind.map(|kind| self.alert(kind));
                // A plain quote is set apart in gray italics; an alert by its tint.
                let style = match alert {
                    Some(_) => Style::new(),
                    None => Style::new().italic().dark_gray(),
                };
                self.enter(style);
                self.alerts.push(alert);
            }
            Tag::List(start) => {
                if self.lists.is_empty() {
                    self.block();
                } else {
                    self.flush();
                }
                self.lists.push(start);
            }
            Tag::Item => {
                self.flush();
                let marker = match self.lists.last_mut() {
                    Some(Some(number)) => {
                        let marker = format!("{number}. ");
                        *number += 1;
                        marker
                    }
                    _ => "• ".to_owned(),
                };
                self.item_marker = Some(marker);
            }
            Tag::Emphasis => self.enter(Style::new().italic()),
            Tag::Strong => self.enter(Style::new().bold()),
            Tag::Strikethrough => self.enter(Style::new().crossed_out()),
            // An image is drawn as a link to it.
            Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. } => {
                self.enter(Style::new().underlined().blue());
                self.links.push(dest_url.to_string());
            }
            Tag::Table(_) => {
                self.block();
                self.table = Some(Table::default());
            }
            Tag::TableHead | Tag::TableRow => {
                if let Some(table) = &mut self.table {
                    table.rows.push(Vec::new());
                }
            }
            Tag::TableCell => {
                if let Some(row) = self.table.as_mut().and_then(|table| table.rows.last_mut()) {
                    row.push(table::Cell::default());
                }
            }
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph | TagEnd::HtmlBlock => {
                self.flush();
                self.gap = true;
            }
            TagEnd::Heading(_) => {
                self.styles.pop();
                self.flush();
                self.gap = true;
            }
            TagEnd::BlockQuote(_) => {
                self.flush();
                self.styles.pop();
                if let Some(Some((first, tint))) = self.alerts.pop() {
                    for (line, _) in self.lines.iter_mut().skip(first) {
                        line.style.bg = line.style.bg.or(Some(tint));
                    }
                }
                self.gap = true;
            }
            TagEnd::TableCell => self.hard_break(),
            TagEnd::List(_) => {
                self.flush();
                self.lists.pop();
                self.gap = true;
            }
            TagEnd::Item => self.flush(),
            TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => {
                self.styles.pop();
            }
            TagEnd::Link | TagEnd::Image => {
                self.styles.pop();
                if let Some(url) = self.links.pop().filter(|url| !url.is_empty())
                    && self
                        .line
                        .last()
                        .is_none_or(|span| span.content.as_ref() != url)
                {
                    self.line.push(Span::from(format!(" ({url})")).dark_gray());
                }
            }
            TagEnd::Table => {
                if let Some(table) = self.table.take() {
                    self.table_lines(table);
                }
                self.gap = true;
            }
            TagEnd::TableHead => {
                if let Some(table) = &mut self.table {
                    table.header_rows = table.rows.len();
                }
            }
            _ => {}
        }
    }

    /// Writes a table fit to the width, in the block it is in.
    fn table_lines(&mut self, table: Table) {
        let prefixes = (self.prefix(), self.prefix());
        let lines = table::lines(table, prefixes, self.width);
        self.lines
            .extend(lines.into_iter().map(|line| (line, Kind::Text)));
    }

    /// Starts an alert of `kind`: its name in bold on its first line; the
    /// first of its lines and its tint.
    fn alert(&mut self, kind: BlockQuoteKind) -> (usize, Color) {
        let palette = self.palette;
        let (name, tint) = match kind {
            BlockQuoteKind::Note => ("Note", palette.note),
            BlockQuoteKind::Tip => ("Tip", palette.tip),
            BlockQuoteKind::Important => ("Important", palette.important),
            BlockQuoteKind::Warning => ("Warning", palette.warning),
            BlockQuoteKind::Caution => ("Caution", palette.caution),
        };
        let first = self.lines.len();
        let mut spans = self.prefix();
        spans.push(Span::from(name).bold());
        self.lines.push((Line::from(spans), Kind::Text));
        (first, tint)
    }

    /// Ends the line here: in a table cell, starts the cell's next line.
    fn hard_break(&mut self) {
        match &mut self.table {
            Some(table) => {
                if let Some(cell) = table.rows.last_mut().and_then(|row| row.last_mut()) {
                    cell.lines.push(std::mem::take(&mut self.line));
                }
            }
            None => self.flush(),
        }
    }
}

/// Whether `html` is a line break: `<br>`, `<br/>` or `<br />`, in any case.
fn is_break(html: &str) -> bool {
    html.chars()
        .filter(|c| !c.is_whitespace() && *c != '/')
        .map(|c| c.to_ascii_lowercase())
        .eq("<br>".chars())
}

#[cfg(test)]
mod tests;
