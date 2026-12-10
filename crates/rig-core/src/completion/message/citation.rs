//! What a provider says supports an answer text. A [`Citation`] lives on the
//! [`Text`] it cites, with a byte [`Span`] into that text or none for the
//! whole block, and the [`Source`]s behind it. The list is bound to the text
//! it was resolved against: once the text is edited, [`Text::citations`]
//! reads empty.
//!
//! Decoders never build a span: they hand the fold a
//! [`WireCitation`] whose span names its unit, and
//! the fold resolves it to bytes when the text block closes.
//!
//! ```
//! use rig_core::message::{Citation, Source, SourceLocation, Text};
//!
//! let text = Text::new("Dock Seven is open.");
//! let span = text.span(0..10).ok_or("on a character boundary")?;
//! let mut citation = Citation::new([Source::new(SourceLocation::Url {
//!     url: "https://example.com/docks".to_owned(),
//! })]);
//! citation.span = Some(span);
//! let text = text.with_citations([citation]);
//! assert_eq!(text.cited(&text.citations()[0]), Some("Dock Seven"));
//! # Ok::<(), &str>(())
//! ```

use std::ops::Range;

use serde::{Deserialize, Serialize};

use super::{Fingerprint, Text};
use crate::wire::{SpanUnit, WireCitation, WireSpan};

/// A claim in a text and the sources that support it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Citation {
    /// The bytes of the text it covers; `None` for the whole block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span: Option<Span>,
    /// What supports the claim.
    #[serde(default)]
    pub sources: Vec<Source>,
}

impl Citation {
    /// A citation of the whole block by `sources`.
    pub fn new(sources: impl IntoIterator<Item = Source>) -> Self {
        Self {
            span: None,
            sources: sources.into_iter().collect(),
        }
    }
}

/// A byte range of a text, on character boundaries. The fold and
/// [`Text::span`] make one, and stored history deserializes one;
/// [`Text::with_citations`] drops any that is off a character boundary of
/// its text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Span {
    start: usize,
    end: usize,
}

impl Span {
    /// The first byte.
    pub fn start(&self) -> usize {
        self.start
    }

    /// The byte after the last.
    pub fn end(&self) -> usize {
        self.end
    }

    /// `start..end`.
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }
}

/// One source of a citation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Source {
    /// Where the source is.
    pub location: SourceLocation,
    /// The source's title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The passage of the source the provider quoted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cited_text: Option<String>,
    /// The provider's confidence, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

impl Source {
    /// A source at `location` with no title, quote or confidence.
    pub fn new(location: SourceLocation) -> Self {
        Self {
            location,
            title: None,
            cited_text: None,
            confidence: None,
        }
    }

    /// Set the title.
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Set the quoted passage of the source.
    pub fn cited_text(mut self, text: impl Into<String>) -> Self {
        self.cited_text = Some(text.into());
        self
    }

    /// Set the provider's confidence.
    pub fn confidence(mut self, confidence: f32) -> Self {
        self.confidence = Some(confidence);
        self
    }
}

/// Where a cited source is.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SourceLocation {
    /// A document of the request, by position or id, and where in it.
    Document {
        /// The document's position in the request.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        index: Option<u32>,
        /// The document's id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// The part of the document cited.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        within: Option<DocumentRange>,
    },
    /// A web page.
    Url {
        /// The page's address.
        url: String,
    },
    /// A file the provider stores.
    File {
        /// The provider's file id.
        file_id: String,
        /// The file's name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
        /// The container holding the file.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        container_id: Option<String>,
    },
    /// A search result the request supplied.
    SearchResult {
        /// The result's position in the request.
        index: u32,
        /// The result's source, as the request named it.
        source: String,
        /// The content blocks of the result cited.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        blocks: Option<Range<u32>>,
    },
    /// A tool's output.
    ToolOutput {
        /// The tool call or output id.
        id: String,
    },
}

/// The part of a document a citation covers.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "unit", rename_all = "snake_case")]
pub enum DocumentRange {
    /// Characters of the document's text.
    Chars(Range<u64>),
    /// Pages, from 1, the end exclusive.
    Pages(Range<u32>),
    /// Content blocks or chunks.
    Blocks(Range<u32>),
}

/// The citations of one text and the fingerprint of the text they fit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Citations {
    fingerprint: Fingerprint,
    list: Vec<Citation>,
}

fn fingerprint(text: &str) -> Fingerprint {
    Fingerprint::of_canonical(&text)
}

/// Whether `citation`'s span lies on character boundaries of `text`.
fn fits(text: &str, citation: &Citation) -> bool {
    citation
        .span
        .is_none_or(|span| text.get(span.range()).is_some())
}

impl Text {
    /// The citations, while `text` is what they were resolved against;
    /// empty once it has been edited.
    pub fn citations(&self) -> &[Citation] {
        match &self.citations {
            Some(citations) if citations.fingerprint == fingerprint(&self.text) => &citations.list,
            _ => &[],
        }
    }

    /// This text with `citations`, bound to its current text. A citation
    /// whose span is off a character boundary or past the end is dropped
    /// with a warning.
    pub fn with_citations(mut self, citations: impl IntoIterator<Item = Citation>) -> Self {
        let list = citations
            .into_iter()
            .filter(|citation| {
                let fits = fits(&self.text, citation);
                if !fits {
                    tracing::warn!(
                        span = ?citation.span,
                        "dropped a citation whose span does not fit its text"
                    );
                }
                fits
            })
            .collect();
        self.bind(list);
        self
    }

    /// The text `citation` covers: its span, or the whole block. It reads
    /// any citation against the current text and does not check that the
    /// citation belongs to it, so a citation kept from before an edit gives
    /// whatever text now sits at its span, or `None` past the end. Read
    /// citations through [`Text::citations`], which hides them once the
    /// text changes.
    pub fn cited(&self, citation: &Citation) -> Option<&str> {
        match citation.span {
            Some(span) => self.text.get(span.range()),
            None => Some(&self.text),
        }
    }

    /// A span over `range`, in bytes of this text; `None` when either end
    /// is off a character boundary or past the end, or `range` is reversed.
    pub fn span(&self, range: Range<usize>) -> Option<Span> {
        self.text.get(range.clone()).map(|_| Span {
            start: range.start,
            end: range.end,
        })
    }

    fn bind(&mut self, list: Vec<Citation>) {
        self.citations = (!list.is_empty()).then(|| Citations {
            fingerprint: fingerprint(&self.text),
            list,
        });
    }

    /// Stored citations whose spans do not fit the stored text are dropped.
    pub(super) fn checked(mut self) -> Self {
        if let Some(citations) = &mut self.citations {
            citations.list.retain(|citation| fits(&self.text, citation));
            if citations.list.is_empty() {
                self.citations = None;
            }
        }
        self
    }
}

/// Attach `wire` to `text`, the block the provider's item at `index` became:
/// each span resolved to bytes of the text, after `kept`, the citations the
/// block holds already. A span that does not resolve, or covers other text
/// than the provider quoted, drops its citation; a citation never fails a
/// reply. Returns why each dropped citation was dropped, for the caller to
/// report.
#[cfg(test)]
pub(crate) fn attach(
    text: &mut Text,
    kept: Vec<Citation>,
    wire: Vec<WireCitation>,
) -> Vec<&'static str> {
    let mut list = kept;
    let dropped = resolve_into(&text.text, wire, &mut list);
    text.bind(list);
    dropped
}

/// Resolves `wire` against `text` and appends to (or replaces) `text.citations`
/// in place without re-cloning existing citations or recomputing the text's
/// fingerprint on every appended citation. The completion fold is the only
/// caller, and never edits `text.text` after closing the block.
pub(crate) fn attach_in_place(
    text: &mut Text,
    replace: bool,
    wire: Vec<WireCitation>,
) -> Vec<&'static str> {
    if wire.is_empty() && !replace {
        return Vec::new();
    }
    if !replace && let Some(existing) = &mut text.citations {
        return resolve_into(&text.text, wire, &mut existing.list);
    }
    let mut list = Vec::with_capacity(wire.len());
    let dropped = resolve_into(&text.text, wire, &mut list);
    text.bind(list);
    dropped
}

/// Checkpoint stride (in chars or UTF-16 code units) used to resolve multiple
/// citations against non-ASCII text in linear time.
const CHECKPOINT_STRIDE: usize = 64;

enum SpanIndex {
    Ascii,
    Single,
    Checkpoints {
        /// Byte offset of every `CHECKPOINT_STRIDE`-th char, if needed.
        chars: Option<Vec<usize>>,
        /// `(utf16_units, byte_offset)` checkpoints every `CHECKPOINT_STRIDE`
        /// UTF-16 code units, if needed.
        utf16: Option<Vec<(usize, usize)>>,
    },
}

impl SpanIndex {
    fn build(text: &str, wire: &[WireCitation]) -> Self {
        if text.is_ascii() {
            return Self::Ascii;
        }
        if wire.len() <= 1 {
            return Self::Single;
        }
        let mut need_chars = false;
        let mut need_utf16 = false;
        for citation in wire {
            if let Some(span) = &citation.span {
                match span.unit {
                    SpanUnit::Bytes => {}
                    SpanUnit::Chars => need_chars = true,
                    SpanUnit::Utf16 => need_utf16 = true,
                }
            }
        }
        if !need_chars && !need_utf16 {
            return Self::Single;
        }
        let chars = need_chars.then(|| {
            let mut table = Vec::with_capacity(text.len() / CHECKPOINT_STRIDE + 1);
            for (count, (at, _)) in text.char_indices().enumerate() {
                if count % CHECKPOINT_STRIDE == 0 {
                    table.push(at);
                }
            }
            table
        });
        let utf16 = need_utf16.then(|| {
            let mut table = Vec::with_capacity(text.len() / CHECKPOINT_STRIDE + 1);
            let mut units = 0usize;
            let mut next = 0usize;
            for (at, ch) in text.char_indices() {
                if units >= next {
                    table.push((units, at));
                    next = units + CHECKPOINT_STRIDE;
                }
                units += ch.len_utf16();
            }
            table
        });
        Self::Checkpoints { chars, utf16 }
    }

    fn resolve_pair(
        &self,
        text: &str,
        unit: SpanUnit,
        start: usize,
        end: usize,
    ) -> Option<(usize, usize)> {
        if start > end {
            return None;
        }
        match (self, unit) {
            (_, SpanUnit::Bytes) | (Self::Ascii, SpanUnit::Chars | SpanUnit::Utf16) => {
                (end <= text.len()).then_some((start, end))
            }
            (Self::Single, SpanUnit::Chars) => char_offset_pair(text, 0, 0, start, end),
            (Self::Single, SpanUnit::Utf16) => utf16_offset_pair(text, 0, 0, start, end),
            (Self::Checkpoints { chars, .. }, SpanUnit::Chars) => {
                let table = chars.as_deref()?;
                let slot = (start / CHECKPOINT_STRIDE).min(table.len().saturating_sub(1));
                let byte_base = table.get(slot).copied().unwrap_or(0);
                let char_base = slot * CHECKPOINT_STRIDE;
                char_offset_pair(text, byte_base, char_base, start, end)
            }
            (Self::Checkpoints { utf16, .. }, SpanUnit::Utf16) => {
                let table = utf16.as_deref()?;
                let pos = table
                    .partition_point(|&(units, _)| units <= start)
                    .saturating_sub(1);
                let (unit_base, byte_base) = table.get(pos).copied().unwrap_or((0, 0));
                utf16_offset_pair(text, byte_base, unit_base, start, end)
            }
        }
    }
}

fn resolve_into(text: &str, wire: Vec<WireCitation>, out: &mut Vec<Citation>) -> Vec<&'static str> {
    let index = SpanIndex::build(text, &wire);
    let mut dropped = Vec::new();
    out.reserve(wire.len());
    for citation in wire {
        let WireCitation { span, sources } = citation;
        match span
            .map(|span| resolve_with(text, &span, &index))
            .transpose()
        {
            Ok(span) => out.push(Citation { span, sources }),
            Err(reason) => dropped.push(reason),
        }
    }
    dropped
}

/// The byte span `span` names in `text`.
#[cfg(test)]
fn resolve(text: &str, span: &WireSpan) -> Result<Span, &'static str> {
    let index = if text.is_ascii() {
        SpanIndex::Ascii
    } else {
        SpanIndex::Single
    };
    resolve_with(text, span, &index)
}

fn resolve_with(text: &str, span: &WireSpan, index: &SpanIndex) -> Result<Span, &'static str> {
    let wire = |offset: u64| usize::try_from(offset).ok();
    let (Some(start), Some(end)) = (wire(span.start), wire(span.end)) else {
        return Err("the span is past the end of the text");
    };
    let Some((start, end)) = index.resolve_pair(text, span.unit, start, end) else {
        return Err("the span is past the end of the text or splits a character");
    };
    let Some(covered) = text.get(start..end) else {
        return Err("the span is reversed, past the end of the text or splits a character");
    };
    if span
        .quoted
        .as_deref()
        .is_some_and(|quoted| quoted != covered)
    {
        return Err("the span covers other text than the provider quoted");
    }
    Ok(Span { start, end })
}

/// Byte offsets of `(start, end)` characters (`start <= end`), scanning from
/// `(byte_base, char_base)` in a single pass.
fn char_offset_pair(
    text: &str,
    byte_base: usize,
    char_base: usize,
    start: usize,
    end: usize,
) -> Option<(usize, usize)> {
    let tail = text.get(byte_base..)?;
    let mut start_byte = (char_base == start).then_some(byte_base);
    let mut end_byte = (char_base == end).then_some(byte_base);
    if let (Some(s), Some(e)) = (start_byte, end_byte) {
        return Some((s, e));
    }
    let mut count = char_base;
    for (rel, ch) in tail.char_indices() {
        let abs = byte_base + rel;
        if start_byte.is_none() && count == start {
            start_byte = Some(abs);
        }
        if count == end {
            end_byte = Some(abs);
            break;
        }
        count += 1;
        let next_abs = abs + ch.len_utf8();
        if start_byte.is_none() && count == start {
            start_byte = Some(next_abs);
        }
        if count == end {
            end_byte = Some(next_abs);
            break;
        }
    }
    if start_byte.is_none() && count == start {
        start_byte = Some(text.len());
    }
    if end_byte.is_none() && count == end {
        end_byte = Some(text.len());
    }
    Some((start_byte?, end_byte?))
}

/// Byte offsets of `(start, end)` UTF-16 code units (`start <= end`), scanning
/// from `(byte_base, unit_base)` in a single pass.
fn utf16_offset_pair(
    text: &str,
    byte_base: usize,
    unit_base: usize,
    start: usize,
    end: usize,
) -> Option<(usize, usize)> {
    let tail = text.get(byte_base..)?;
    let mut start_byte = (unit_base == start).then_some(byte_base);
    let mut end_byte = (unit_base == end).then_some(byte_base);
    if let (Some(s), Some(e)) = (start_byte, end_byte) {
        return Some((s, e));
    }
    let mut seen = unit_base;
    for (rel, ch) in tail.char_indices() {
        let abs = byte_base + rel;
        if start_byte.is_none() {
            if seen == start {
                start_byte = Some(abs);
            } else if seen > start {
                return None;
            }
        }
        if seen == end {
            end_byte = Some(abs);
            break;
        }
        if seen > end {
            return None;
        }
        seen += ch.len_utf16();
    }
    if start_byte.is_none() && seen == start {
        start_byte = Some(text.len());
    }
    if end_byte.is_none() && seen == end {
        end_byte = Some(text.len());
    }
    Some((start_byte?, end_byte?))
}

#[cfg(test)]
mod tests;
