//! A GenerateContent candidate's `groundingMetadata` and `citationMetadata`
//! as citations of the answer text. Both sit beside the content, not in a
//! part, so the decoder tracks where each part's text landed and places
//! each segment in the block holding it.

use std::ops::Range;

use serde_json::Value;

use crate::json_utils::Lenient;
use crate::message::{Source, SourceLocation};
use crate::operation::Completion;
use crate::wire::{Out, SpanUnit, WireCitation, WireSpan};

/// A borrowed view of the fold in wire order. GenerateContent opens only
/// one run at a time, so closed blocks precede the active one.
pub(super) struct AnswerText<'a, 'id> {
    pub(super) indices: &'a [usize],
    pub(super) out: &'a Out<'id, Completion>,
}

impl AnswerText<'_, '_> {
    /// Each block's wire index, starting byte in the answer, and text.
    fn blocks(&self) -> impl Iterator<Item = (usize, usize, &str)> {
        let mut start = 0;
        self.indices
            .iter()
            .copied()
            .zip(self.out.serial_text())
            .map(move |(index, text)| {
                let block = (index, start, text);
                start += text.len();
                block
            })
    }

    fn locate(&self, at: usize) -> Option<(usize, usize)> {
        let (index, start, _) = self
            .blocks()
            .find(|(_, start, text)| at < *start + text.len())?;
        Some((index, at - start))
    }

    /// Return the last fragment, saving any earlier ones in answer order.
    /// An invalid span goes to the fold unsplit so it reports the dropped citation.
    pub(super) fn place(
        &self,
        recitation: Recitation,
        earlier: &mut Vec<(usize, WireCitation)>,
    ) -> Option<(usize, WireCitation)> {
        let Recitation { bytes, source } = recitation;
        let Some(bytes) = bytes else {
            return Some((
                *self.indices.first()?,
                WireCitation::new(None, vec![source]),
            ));
        };
        let mut blocks = self.blocks().filter(|(_, _, text)| !text.is_empty());
        let (mut index, base, mut text) =
            blocks.find(|(_, base, text)| bytes.start < base + text.len())?;
        let mut start = bytes.start - base;
        let mut end = bytes.end - base;
        let cite = |start: usize, end: usize, source| {
            let span = WireSpan::new(start as u64, end as u64, SpanUnit::Bytes);
            WireCitation::new(Some(span), vec![source])
        };
        // Validate both endpoints before splitting. Otherwise a valid prefix
        // could survive a truncated or misaligned range.
        if end > text.len()
            && text.is_char_boundary(start)
            && self
                .blocks()
                .any(|(_, base, text)| bytes.end >= base && text.is_char_boundary(bytes.end - base))
        {
            while end > text.len() {
                earlier.push((index, cite(start, text.len(), source.clone())));
                end -= text.len();
                start = 0;
                (index, _, text) = blocks.next()?;
            }
        }
        Some((index, cite(start, end, source)))
    }

    fn block(&self, index: usize) -> Option<(usize, &str)> {
        let (_, start, text) = self.blocks().find(|(at, _, _)| *at == index)?;
        Some((start, text))
    }

    /// The nearest occurrence wins. Equal distances prefer the first match.
    fn find(&self, quoted: &str, near: usize) -> Option<(usize, usize)> {
        self.blocks()
            .flat_map(|(index, start, text)| {
                text.match_indices(quoted)
                    .map(move |(offset, _)| ((start + offset).abs_diff(near), index, offset))
            })
            .min_by_key(|(distance, _, _)| *distance)
            .map(|(_, index, offset)| (index, offset))
    }
}

/// Each `groundingSupports` segment of `metadata` as a citation of the
/// block holding it. A segment counts bytes within `parts[partIndex]`,
/// which `placed` maps to its block and the byte offset the part starts
/// at; a streamed reply restarts part indices in every chunk, so a segment
/// whose `text` is not there is looked for as a position in the whole
/// answer, then as the occurrence of its text nearest that position.
pub(super) fn grounding(
    metadata: &Value,
    placed: &[Option<(usize, usize)>],
    answer: &AnswerText<'_, '_>,
    streamed: bool,
) -> Vec<(usize, WireCitation)> {
    let chunks = metadata.arr("groundingChunks");
    metadata
        .arr("groundingSupports")
        .iter()
        .filter_map(|support| {
            let scores = support.arr("confidenceScores");
            let sources: Vec<Source> = support
                .arr("groundingChunkIndices")
                .iter()
                .enumerate()
                .filter_map(|(at, chunk)| {
                    let chunk = chunks.get(usize::try_from(chunk.as_u64()?).ok()?)?;
                    let source = chunk_source(chunk)?;
                    Some(match scores.get(at).and_then(Value::as_f64) {
                        Some(score) => source.confidence(score as f32),
                        None => source,
                    })
                })
                .collect();
            if sources.is_empty() {
                return None;
            }
            let (index, span) = segment(support.get("segment")?, placed, answer, streamed)?;
            Some((index, WireCitation::new(Some(span), sources)))
        })
        .collect()
}

/// The block and span of a `segment`. Proto3 JSON leaves out a zero index.
fn segment(
    segment: &Value,
    placed: &[Option<(usize, usize)>],
    answer: &AnswerText<'_, '_>,
    streamed: bool,
) -> Option<(usize, WireSpan)> {
    let offset = |key: &str| usize::try_from(segment.u64(key).unwrap_or(0)).ok();
    let (start, end) = (offset("startIndex")?, offset("endIndex")?);
    // Provider bytes: a reversed or overflowing range drops the citation
    // rather than panic.
    let len = end.checked_sub(start)?;
    let in_part = offset("partIndex")
        .and_then(|part| placed.get(part).copied().flatten())
        .and_then(|(index, at)| Some((index, at.checked_add(start)?)));
    let in_answer = answer.locate(start);
    let quoted = segment.str("text").filter(|text| !text.is_empty());
    let (index, at) = match quoted {
        // Nothing to check the span against: a reply over several chunks
        // counts bytes in the whole answer, a whole reply in its part.
        None if streamed => in_answer?,
        None => in_part.or(in_answer)?,
        Some(quoted) => [in_part, in_answer]
            .into_iter()
            .flatten()
            .find(|(index, at)| {
                answer
                    .block(*index)
                    .and_then(|(_, text)| text.get(*at..at.checked_add(len)?))
                    == Some(quoted)
            })
            .or_else(|| {
                let near = in_part
                    .and_then(|(index, at)| answer.block(index)?.0.checked_add(at))
                    .unwrap_or(start);
                answer.find(quoted, near)
            })
            .or(in_part)
            .or(in_answer)?,
    };
    let span = WireSpan::new(at as u64, at.checked_add(len)? as u64, SpanUnit::Bytes);
    Some((
        index,
        match quoted {
            Some(quoted) => span.quoted(quoted),
            None => span,
        },
    ))
}

/// The source a grounding chunk names: a web page or a map place by its
/// URI, retrieved context by its URI or else its document.
fn chunk_source(chunk: &Value) -> Option<Source> {
    let (kind, fields) = ["web", "retrievedContext", "maps"]
        .into_iter()
        .find_map(|kind| chunk.get(kind).map(|fields| (kind, fields)))?;
    let location = match (fields.str("uri"), kind) {
        (Some(uri), _) => SourceLocation::Url {
            url: uri.to_owned(),
        },
        (None, "retrievedContext") => SourceLocation::Document {
            index: None,
            id: fields.str("documentName").map(str::to_owned),
            within: None,
        },
        (None, _) => return None,
    };
    let mut source = Source::new(location);
    if let Some(title) = fields.str("title") {
        source = source.title(title);
    }
    if kind == "retrievedContext"
        && let Some(text) = fields.str("text")
    {
        source = source.cited_text(text);
    }
    Some(source)
}

/// Gemini counts bytes of the answer. Vertex states no unit and cites
/// the first text block whole.
#[derive(Debug)]
pub(super) struct Recitation {
    bytes: Option<Range<usize>>,
    source: Source,
}

pub(super) fn recitations(metadata: &Value) -> impl Iterator<Item = Recitation> {
    let source = |citation: &Value| {
        let mut source = Source::new(SourceLocation::Url {
            url: citation.str("uri")?.to_owned(),
        });
        if let Some(title) = citation.str("title") {
            source = source.title(title);
        }
        Some(source)
    };
    let gemini = metadata
        .arr("citationSources")
        .iter()
        .filter_map(move |citation| {
            let start = match citation.get("startIndex") {
                None | Some(Value::Null) => 0,
                Some(value) => usize::try_from(value.as_u64_lenient()?).ok()?,
            };
            let end = usize::try_from(citation.u64("endIndex")?).ok()?;
            if start > end {
                return None;
            }
            Some(Recitation {
                bytes: Some(start..end),
                source: source(citation)?,
            })
        });
    let vertex = metadata
        .arr("citations")
        .iter()
        .filter_map(move |citation| {
            Some(Recitation {
                bytes: None,
                source: source(citation)?,
            })
        });
    gemini.chain(vertex)
}

#[cfg(test)]
mod tests;
