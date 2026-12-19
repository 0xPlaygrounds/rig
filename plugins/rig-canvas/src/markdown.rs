//! Semantic Markdown parser, syntax highlighter, vetted local image resolver,
//! and incremental block reconciler for the native Bevy Canvas transcript.
//!
//! Pure data and parsing (no Bevy UI dependency), so chunked vs. whole
//! streaming parity, block reconciliation, and image-path vetting can be
//! tested thoroughly in isolation.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use syntect::easy::HighlightLines;
use syntect::highlighting::{Color as SynColor, Style as SynStyle};
use syntect::parsing::SyntaxSet;

/// Allowed local image extensions for inline rendering.
const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "gif"];

/// Cached `two-face` syntax definitions + dark `syntect` theme.
struct HighlightAssets {
    syntaxes: SyntaxSet,
    theme: syntect::highlighting::Theme,
}

fn highlight_assets() -> &'static HighlightAssets {
    static ASSETS: OnceLock<HighlightAssets> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let syntaxes = two_face::syntax::extra_newlines();
        let themes = two_face::theme::extra();
        let theme = themes
            .get(two_face::theme::EmbeddedThemeName::Base16OceanDark)
            .clone();
        HighlightAssets { syntaxes, theme }
    })
}

/// Allowed root directories from which Markdown `![alt](path)` images may be
/// loaded. Remote URLs and paths outside these roots are never fetched.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageRoots {
    roots: Vec<PathBuf>,
}

impl ImageRoots {
    /// Creates an image policy allowing canonical files under `roots`.
    #[must_use]
    pub fn new(roots: impl IntoIterator<Item = PathBuf>) -> Self {
        let canonical = roots
            .into_iter()
            .filter_map(|root| std::fs::canonicalize(root).ok())
            .collect();
        Self { roots: canonical }
    }

    /// Resolves `raw_dest` to a canonical local image file if and only if:
    /// - it is not a remote URL (`http://`, `https://`, `data:`, etc.),
    /// - it exists as a regular file with a supported raster image extension,
    /// - and its canonical path resides inside one of the vetted `roots`.
    #[must_use]
    pub fn vet_path(&self, raw_dest: &str) -> Option<PathBuf> {
        let trimmed = raw_dest.trim();
        if trimmed.is_empty() {
            return None;
        }
        let local_path = if let Some(rest) = trimmed.strip_prefix("file://") {
            let path = rest.strip_prefix("localhost").unwrap_or(rest);
            if !path.starts_with('/') {
                return None;
            }
            PathBuf::from(path)
        } else if trimmed.contains("://") || trimmed.starts_with("data:") {
            // Never auto-fetch remote or inline scheme URLs from model text.
            return None;
        } else {
            PathBuf::from(trimmed)
        };

        let candidate = if local_path.is_absolute() {
            std::fs::canonicalize(&local_path).ok()?
        } else {
            // Try resolving relative to each vetted root in order.
            self.roots
                .iter()
                .find_map(|root| std::fs::canonicalize(root.join(&local_path)).ok())?
        };

        if !candidate.is_file() || !has_image_extension(&candidate) {
            return None;
        }

        self.roots
            .iter()
            .any(|root| candidate.starts_with(root))
            .then_some(candidate)
    }
}

fn has_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            IMAGE_EXTENSIONS
                .iter()
                .any(|allowed| ext.eq_ignore_ascii_case(allowed))
        })
}

/// Inline text style flags for a Markdown span.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct InlineStyle {
    pub bold: bool,
    pub italic: bool,
    pub strikethrough: bool,
    pub code: bool,
}

/// One inline element inside a paragraph, heading, list item, or table cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MdInline {
    /// Styled text run.
    Text { text: String, style: InlineStyle },
    /// Clickable link or citation (never auto-fetched).
    Link {
        text: String,
        dest: String,
        style: InlineStyle,
    },
    /// Soft/hard line break.
    Break,
}

/// One syntax-highlighted token inside a fenced code block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeToken {
    pub text: String,
    pub rgb: [u8; 3],
    pub bold: bool,
    pub italic: bool,
}

/// One item in a bullet, numbered, or task list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MdListItem {
    pub checked: Option<bool>,
    pub blocks: Vec<MdBlock>,
}

/// A top-level or nested semantic Markdown block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MdBlock {
    Heading {
        level: u8,
        inlines: Vec<MdInline>,
    },
    Paragraph {
        inlines: Vec<MdInline>,
    },
    CodeBlock {
        language: Option<String>,
        raw: String,
        lines: Vec<Vec<CodeToken>>,
    },
    BlockQuote {
        blocks: Vec<MdBlock>,
    },
    List {
        ordered_start: Option<u64>,
        items: Vec<MdListItem>,
    },
    Table {
        headers: Vec<Vec<MdInline>>,
        rows: Vec<Vec<Vec<MdInline>>>,
    },
    Image {
        alt: String,
        path: PathBuf,
    },
    Rule,
}

/// Result of reconciling a previous block list with a newly parsed block list
/// (e.g. during token streaming).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockDiff {
    /// Number of leading blocks identical to the previous parse that can keep
    /// their existing Bevy UI entities untouched.
    pub unchanged_prefix: usize,
    /// Number of previous trailing blocks to despawn (`old.len() - unchanged_prefix`).
    pub remove_tail: usize,
}

/// Computes the exact leading prefix that remained semantically identical
/// between `previous` and `next`.
///
/// Handles non-append-only Markdown edits (such as closing a fence, completing
/// a table header, or resolving a late reference link definition) by shrinking
/// `unchanged_prefix` to the first differing block.
#[must_use]
pub fn reconcile_blocks(previous: &[MdBlock], next: &[MdBlock]) -> BlockDiff {
    let unchanged_prefix = previous
        .iter()
        .zip(next.iter())
        .take_while(|(a, b)| a == b)
        .count();
    BlockDiff {
        unchanged_prefix,
        remove_tail: previous.len().saturating_sub(unchanged_prefix),
    }
}

/// Parses raw Markdown `source` into semantic [`MdBlock`]s, vetting any
/// image destinations against `image_roots`.
#[must_use]
pub fn parse_markdown(source: &str, image_roots: &ImageRoots) -> Vec<MdBlock> {
    let options =
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let parser = Parser::new_ext(source, options);
    let mut builder = DocBuilder::new(image_roots);
    for event in parser {
        builder.push(event);
    }
    builder.finish()
}

/// Syntax-highlights `raw` code using `two-face`/`syntect`.
#[must_use]
pub fn highlight_code(language: Option<&str>, raw: &str) -> Vec<Vec<CodeToken>> {
    let assets = highlight_assets();
    let syntax = language
        .filter(|lang| !lang.trim().is_empty())
        .and_then(|lang| {
            let token = lang.split_whitespace().next().unwrap_or(lang);
            assets
                .syntaxes
                .find_syntax_by_token(token)
                .or_else(|| assets.syntaxes.find_syntax_by_extension(token))
        })
        .unwrap_or_else(|| assets.syntaxes.find_syntax_plain_text());

    let mut highlighter = HighlightLines::new(syntax, &assets.theme);
    let mut out = Vec::new();
    for line in raw.lines() {
        let mut tokens = Vec::new();
        match highlighter.highlight_line(line, &assets.syntaxes) {
            Ok(ranges) => {
                for (style, piece) in ranges {
                    tokens.push(syn_token(style, piece));
                }
            }
            Err(_) => {
                tokens.push(CodeToken {
                    text: line.to_owned(),
                    rgb: [220, 224, 232],
                    bold: false,
                    italic: false,
                });
            }
        }
        out.push(tokens);
    }
    if out.is_empty() && !raw.is_empty() {
        out.push(vec![CodeToken {
            text: raw.to_owned(),
            rgb: [220, 224, 232],
            bold: false,
            italic: false,
        }]);
    }
    out
}

fn syn_token(style: SynStyle, text: &str) -> CodeToken {
    let SynColor { r, g, b, .. } = style.foreground;
    CodeToken {
        text: text.to_owned(),
        rgb: [r, g, b],
        bold: style
            .font_style
            .contains(syntect::highlighting::FontStyle::BOLD),
        italic: style
            .font_style
            .contains(syntect::highlighting::FontStyle::ITALIC),
    }
}

enum Container {
    Root(Vec<MdBlock>),
    BlockQuote(Vec<MdBlock>),
    List {
        ordered_start: Option<u64>,
        items: Vec<MdListItem>,
    },
    ListItem {
        checked: Option<bool>,
        blocks: Vec<MdBlock>,
    },
    Paragraph(Vec<MdInline>),
    Heading {
        level: u8,
        inlines: Vec<MdInline>,
    },
    CodeBlock {
        language: Option<String>,
        raw: String,
    },
    Table {
        headers: Vec<Vec<MdInline>>,
        rows: Vec<Vec<Vec<MdInline>>>,
        in_head: bool,
        current_row: Vec<Vec<MdInline>>,
    },
    TableCell(Vec<MdInline>),
    Image {
        dest: String,
        alt: String,
    },
}

struct DocBuilder<'a> {
    image_roots: &'a ImageRoots,
    stack: Vec<Container>,
    style: InlineStyle,
    link_dest: Option<String>,
}

impl<'a> DocBuilder<'a> {
    fn new(image_roots: &'a ImageRoots) -> Self {
        Self {
            image_roots,
            stack: vec![Container::Root(Vec::new())],
            style: InlineStyle::default(),
            link_dest: None,
        }
    }

    fn push(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start_tag(tag),
            Event::End(tag) => self.end_tag(tag),
            Event::Text(text) => self.push_text(&text),
            Event::Code(code) => {
                let mut style = self.style;
                style.code = true;
                self.push_inline_text(&code, style);
            }
            Event::SoftBreak => self.push_inline(MdInline::Text {
                text: " ".to_owned(),
                style: self.style,
            }),
            Event::HardBreak => self.push_inline(MdInline::Break),
            Event::Rule => self.push_block(MdBlock::Rule),
            Event::TaskListMarker(checked) => {
                if let Some(Container::ListItem { checked: slot, .. }) = self
                    .stack
                    .iter_mut()
                    .rev()
                    .find(|c| matches!(c, Container::ListItem { .. }))
                {
                    *slot = Some(checked);
                }
            }
            Event::Html(html) | Event::InlineHtml(html) => {
                // Render HTML literally as text rather than interpreting it.
                self.push_text(&html);
            }
            Event::FootnoteReference(name) => {
                self.push_inline_text(&format!("[^{name}]"), self.style);
            }
            Event::InlineMath(math) | Event::DisplayMath(math) => {
                let mut style = self.style;
                style.code = true;
                self.push_inline_text(&math, style);
            }
        }
    }

    fn start_tag(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => self.stack.push(Container::Paragraph(Vec::new())),
            Tag::Heading { level, .. } => {
                let level = match level {
                    HeadingLevel::H1 => 1,
                    HeadingLevel::H2 => 2,
                    HeadingLevel::H3 => 3,
                    HeadingLevel::H4 => 4,
                    HeadingLevel::H5 => 5,
                    HeadingLevel::H6 => 6,
                };
                self.stack.push(Container::Heading {
                    level,
                    inlines: Vec::new(),
                });
            }
            Tag::BlockQuote(_) => self.stack.push(Container::BlockQuote(Vec::new())),
            Tag::CodeBlock(kind) => {
                let language = match kind {
                    CodeBlockKind::Fenced(info) => {
                        let lang = info.trim();
                        (!lang.is_empty()).then(|| lang.to_owned())
                    }
                    CodeBlockKind::Indented => None,
                };
                self.stack.push(Container::CodeBlock {
                    language,
                    raw: String::new(),
                });
            }
            Tag::List(start) => self.stack.push(Container::List {
                ordered_start: start,
                items: Vec::new(),
            }),
            Tag::Item => self.stack.push(Container::ListItem {
                checked: None,
                blocks: Vec::new(),
            }),
            Tag::Table(_) => self.stack.push(Container::Table {
                headers: Vec::new(),
                rows: Vec::new(),
                in_head: false,
                current_row: Vec::new(),
            }),
            Tag::TableHead => {
                if let Some(Container::Table {
                    in_head,
                    current_row,
                    ..
                }) = self.stack.last_mut()
                {
                    *in_head = true;
                    current_row.clear();
                }
            }
            Tag::TableRow => {
                if let Some(Container::Table { current_row, .. }) = self.stack.last_mut() {
                    current_row.clear();
                }
            }
            Tag::TableCell => self.stack.push(Container::TableCell(Vec::new())),
            Tag::Emphasis => self.style.italic = true,
            Tag::Strong => self.style.bold = true,
            Tag::Strikethrough => self.style.strikethrough = true,
            Tag::Link { dest_url, .. } => self.link_dest = Some(dest_url.into_string()),
            Tag::Image { dest_url, .. } => self.stack.push(Container::Image {
                dest: dest_url.into_string(),
                alt: String::new(),
            }),
            _ => {}
        }
    }

    fn end_tag(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Emphasis => self.style.italic = false,
            TagEnd::Strong => self.style.bold = false,
            TagEnd::Strikethrough => self.style.strikethrough = false,
            TagEnd::Link => self.link_dest = None,
            TagEnd::Paragraph => {
                if let Some(Container::Paragraph(inlines)) = self.stack.pop()
                    && !inlines.is_empty()
                {
                    self.push_block(MdBlock::Paragraph { inlines });
                }
            }
            TagEnd::Heading(_) => {
                if let Some(Container::Heading { level, inlines }) = self.stack.pop() {
                    self.push_block(MdBlock::Heading { level, inlines });
                }
            }
            TagEnd::BlockQuote(_) => {
                if let Some(Container::BlockQuote(blocks)) = self.stack.pop() {
                    self.push_block(MdBlock::BlockQuote { blocks });
                }
            }
            TagEnd::CodeBlock => {
                if let Some(Container::CodeBlock { language, raw }) = self.stack.pop() {
                    let trimmed = raw.strip_suffix('\n').unwrap_or(&raw).to_owned();
                    let lines = highlight_code(language.as_deref(), &trimmed);
                    self.push_block(MdBlock::CodeBlock {
                        language,
                        raw: trimmed,
                        lines,
                    });
                }
            }
            TagEnd::List(_) => {
                if let Some(Container::List {
                    ordered_start,
                    items,
                }) = self.stack.pop()
                {
                    self.push_block(MdBlock::List {
                        ordered_start,
                        items,
                    });
                }
            }
            TagEnd::Item => {
                if let Some(Container::ListItem { checked, blocks }) = self.stack.pop()
                    && let Some(Container::List { items, .. }) = self.stack.last_mut()
                {
                    items.push(MdListItem { checked, blocks });
                }
            }
            TagEnd::TableHead => {
                if let Some(Container::Table {
                    headers,
                    in_head,
                    current_row,
                    ..
                }) = self.stack.last_mut()
                {
                    *headers = std::mem::take(current_row);
                    *in_head = false;
                }
            }
            TagEnd::TableRow => {
                if let Some(Container::Table {
                    rows,
                    in_head,
                    current_row,
                    ..
                }) = self.stack.last_mut()
                    && !*in_head
                {
                    rows.push(std::mem::take(current_row));
                }
            }
            TagEnd::TableCell => {
                if let Some(Container::TableCell(inlines)) = self.stack.pop()
                    && let Some(Container::Table { current_row, .. }) = self.stack.last_mut()
                {
                    current_row.push(inlines);
                }
            }
            TagEnd::Table => {
                if let Some(Container::Table { headers, rows, .. }) = self.stack.pop() {
                    self.push_block(MdBlock::Table { headers, rows });
                }
            }
            TagEnd::Image => {
                if let Some(Container::Image { dest, alt }) = self.stack.pop() {
                    if let Some(path) = self.image_roots.vet_path(&dest) {
                        // Emit vetted local image as its own block so it renders
                        // cleanly clipped inside the transcript container.
                        if let Some(Container::Paragraph(inlines)) = self.stack.last_mut()
                            && !inlines.is_empty()
                        {
                            let prefix = std::mem::take(inlines);
                            // Flush preceding paragraph text first.
                            self.flush_paragraph_before_image(prefix);
                        }
                        self.push_block_above_paragraph(MdBlock::Image { alt, path });
                    } else {
                        // Unvetted or remote image: degrade to a non-fetching
                        // labeled link span so the user sees the reference safely.
                        let label = if alt.is_empty() {
                            format!("[image: {dest}]")
                        } else {
                            format!("[image: {alt}]")
                        };
                        self.push_inline(MdInline::Link {
                            text: label,
                            dest,
                            style: self.style,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    fn flush_paragraph_before_image(&mut self, inlines: Vec<MdInline>) {
        // Insert paragraph into the container directly below the current Paragraph.
        if self.stack.len() >= 2 {
            let parent_idx = self.stack.len() - 2;
            if let Some(parent) = self.stack.get_mut(parent_idx) {
                push_block_into(parent, MdBlock::Paragraph { inlines });
            }
        }
    }

    fn push_block_above_paragraph(&mut self, block: MdBlock) {
        if matches!(self.stack.last(), Some(Container::Paragraph(_))) && self.stack.len() >= 2 {
            let parent_idx = self.stack.len() - 2;
            if let Some(parent) = self.stack.get_mut(parent_idx) {
                push_block_into(parent, block);
                return;
            }
        }
        self.push_block(block);
    }

    fn push_text(&mut self, text: &str) {
        match self.stack.last_mut() {
            Some(Container::CodeBlock { raw, .. }) => raw.push_str(text),
            Some(Container::Image { alt, .. }) => alt.push_str(text),
            _ => self.push_inline_text(text, self.style),
        }
    }

    fn push_inline_text(&mut self, text: &str, style: InlineStyle) {
        if text.is_empty() {
            return;
        }
        if let Some(dest) = &self.link_dest {
            self.push_inline(MdInline::Link {
                text: text.to_owned(),
                dest: dest.clone(),
                style,
            });
        } else {
            self.push_inline(MdInline::Text {
                text: text.to_owned(),
                style,
            });
        }
    }

    fn push_inline(&mut self, inline: MdInline) {
        match self.stack.last_mut() {
            Some(
                Container::Paragraph(inlines)
                | Container::Heading { inlines, .. }
                | Container::TableCell(inlines),
            ) => push_merged_inline(inlines, inline),
            Some(Container::ListItem { blocks, .. }) => {
                // Loose/tight list item text without an explicit Paragraph wrapper.
                if let Some(MdBlock::Paragraph { inlines }) = blocks.last_mut() {
                    push_merged_inline(inlines, inline);
                } else {
                    blocks.push(MdBlock::Paragraph {
                        inlines: vec![inline],
                    });
                }
            }
            _ => {}
        }
    }

    fn push_block(&mut self, block: MdBlock) {
        if let Some(top) = self.stack.last_mut() {
            push_block_into(top, block);
        }
    }

    fn finish(mut self) -> Vec<MdBlock> {
        // Close any open containers cleanly (essential for partial/streaming Markdown!).
        while self.stack.len() > 1 {
            match self.stack.pop() {
                Some(Container::CodeBlock { language, raw }) => {
                    let trimmed = raw.strip_suffix('\n').unwrap_or(&raw).to_owned();
                    let lines = highlight_code(language.as_deref(), &trimmed);
                    self.push_block(MdBlock::CodeBlock {
                        language,
                        raw: trimmed,
                        lines,
                    });
                }
                Some(Container::Paragraph(inlines)) if !inlines.is_empty() => {
                    self.push_block(MdBlock::Paragraph { inlines });
                }
                Some(Container::Heading { level, inlines }) => {
                    self.push_block(MdBlock::Heading { level, inlines });
                }
                Some(Container::BlockQuote(blocks)) => {
                    self.push_block(MdBlock::BlockQuote { blocks });
                }
                Some(Container::ListItem { checked, blocks }) => {
                    if let Some(Container::List { items, .. }) = self.stack.last_mut() {
                        items.push(MdListItem { checked, blocks });
                    }
                }
                Some(Container::List {
                    ordered_start,
                    items,
                }) => {
                    self.push_block(MdBlock::List {
                        ordered_start,
                        items,
                    });
                }
                Some(Container::Table { headers, rows, .. }) => {
                    self.push_block(MdBlock::Table { headers, rows });
                }
                _ => {}
            }
        }
        match self.stack.pop() {
            Some(Container::Root(blocks)) => blocks,
            _ => Vec::new(),
        }
    }
}

fn push_block_into(container: &mut Container, block: MdBlock) {
    match container {
        Container::Root(blocks)
        | Container::BlockQuote(blocks)
        | Container::ListItem { blocks, .. } => blocks.push(block),
        _ => {}
    }
}

fn push_merged_inline(inlines: &mut Vec<MdInline>, inline: MdInline) {
    if let (
        Some(MdInline::Text {
            text: prev,
            style: prev_style,
        }),
        MdInline::Text { text, style },
    ) = (inlines.last_mut(), &inline)
        && *prev_style == *style
    {
        prev.push_str(text);
        return;
    }
    inlines.push(inline);
}
