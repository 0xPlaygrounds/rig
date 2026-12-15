//! The Converse reply decoder. It reads the JSON Bedrock sent through
//! [`Lenient`]: a stream's events one by one, and a whole reply as the
//! events that would have streamed it, so both fold into the same turn.
//!
//! Every Converse content block becomes a block, its Converse JSON assembled
//! as its deltas arrive. Signed or redacted reasoning, cited text, a client
//! call with object input, and every block Rig has no canonical form for
//! keep that JSON as the provider item, set only when the block is
//! complete: at its `contentBlockStop`, or in a whole reply, where the item
//! is the block as Bedrock sent it. A hosted tool's `toolUse`, typed other
//! than `tool_use`, and its `toolResult` are opaque items that replay to the
//! same model together, never a call Rig runs.

use std::collections::BTreeMap;

use base64::{Engine, prelude::BASE64_STANDARD};
use rig_core::completion::{FinishReason, Usage};
use rig_core::error::ProviderError;
use rig_core::json_utils::Lenient;
use rig_core::json_utils::remove_preserving_order;
use rig_core::message::{
    DocumentRange, DocumentSourceKind, Image, ImageMediaType, Source, SourceLocation,
};
use rig_core::operation::{Block, CallFragment, Completion, Finish, merge};
use rig_core::wire::{Flow, Out, WireCitation, WireEvent};
use serde_json::{Map, Value, json};

use crate::completion::ConverseFrame;
use crate::types::errors;

/// What an open block is and its accumulated wire fields.
#[derive(Debug)]
enum Open {
    Text {
        text: String,
        citations: Vec<Value>,
    },
    Reasoning {
        text: String,
        signature: Option<String>,
        redacted: Option<Vec<String>>,
    },
    Call {
        hosted: bool,
        fields: Map<String, Value>,
        input: String,
    },
    // The live decoder writes images and opaque items directly to Out.
    Image,
    Opaque,
    // The raw document also needs partial blocks, including unknown unions.
    RawImage {
        fields: Map<String, Value>,
        chunks: Vec<String>,
    },
    RawResult {
        fields: Map<String, Value>,
        content: Vec<Value>,
    },
    Other {
        kind: String,
        fields: Map<String, Value>,
    },
}

/// Raw evidence keeps malformed payloads. Replay keeps only items the model accepts.
#[derive(Clone, Copy, PartialEq)]
enum Projection<'a> {
    Document,
    Replay(Option<&'a Value>),
}

/// Base64 chunks must be joined as bytes. Preserve undecodable evidence in
/// the document, but only send back the chunks that decoded.
fn joined(chunks: &[String], projection: Projection<'_>) -> String {
    let total: usize = chunks.iter().map(String::len).sum();
    let mut bytes = Vec::with_capacity((total / 4) * 3 + 3);
    for chunk in chunks {
        let before = bytes.len();
        if BASE64_STANDARD.decode_vec(chunk, &mut bytes).is_err() {
            if projection == Projection::Document {
                return chunks.concat();
            }
            bytes.truncate(before);
        }
    }
    BASE64_STANDARD.encode(bytes)
}

impl Open {
    fn call(body: &Value) -> Self {
        Self::Call {
            hosted: body.str("type").is_some_and(|kind| kind != "tool_use"),
            fields: body.as_object().cloned().unwrap_or_default(),
            input: String::new(),
        }
    }

    fn implicit(kind: &str) -> Option<Self> {
        match kind {
            "text" | "citation" => Some(Self::Text {
                text: String::new(),
                citations: Vec::new(),
            }),
            "reasoningContent" => Some(Self::Reasoning {
                text: String::new(),
                signature: None,
                redacted: None,
            }),
            _ => None,
        }
    }

    fn absorb(&mut self, kind: &str, body: &Value) {
        match (self, kind) {
            (Self::Text { text, .. }, "text") => text.push_str(body.as_str().unwrap_or_default()),
            (Self::Text { citations, .. }, "citation") => citations.push(body.clone()),
            (
                Self::Reasoning {
                    text,
                    signature,
                    redacted,
                },
                "reasoningContent",
            ) => {
                text.push_str(body.str("text").unwrap_or_default());
                if let Some(more) = body.str("signature") {
                    signature.get_or_insert_default().push_str(more);
                }
                if let Some(chunk) = body.get("redactedContent") {
                    redacted
                        .get_or_insert_default()
                        .extend(chunk.as_str().map(str::to_owned));
                }
            }
            (Self::Call { input, .. }, "toolUse") => {
                input.push_str(body.str("input").unwrap_or_default())
            }
            (Self::RawResult { content, .. }, "toolResult") => match body {
                Value::Array(parts) => content.extend(parts.iter().cloned()),
                Value::Null => {}
                part => content.push(part.clone()),
            },
            (Self::RawImage { chunks, .. }, "image") => {
                chunks.extend(image_bytes(body).map(str::to_owned));
            }
            (Self::Other { kind: own, fields }, kind) if own == kind => {
                document::merge(fields, body, false);
            }
            _ => {}
        }
    }

    fn finish(self, projection: Projection<'_>) -> Option<Value> {
        let raw = projection == Projection::Document;
        let whole = match projection {
            Projection::Replay(whole) => whole,
            Projection::Document => None,
        };
        Some(match self {
            Self::Text { text, citations } if citations.is_empty() => {
                return raw.then(|| field("text", Value::String(text)));
            }
            Self::Text { text, citations } => whole.cloned().unwrap_or_else(|| {
                let content = vec![field("text", Value::String(text))];
                let fields = Map::from_iter([
                    ("content".to_owned(), Value::Array(content)),
                    ("citations".to_owned(), Value::Array(citations)),
                ]);
                field("citationsContent", Value::Object(fields))
            }),
            Self::Reasoning {
                redacted: Some(chunks),
                ..
            } if !raw || !chunks.is_empty() => whole.cloned().unwrap_or_else(|| {
                let redacted = joined(&chunks, projection);
                field(
                    "reasoningContent",
                    field("redactedContent", Value::String(redacted)),
                )
            }),
            Self::Reasoning {
                text, signature, ..
            } => {
                if !raw && signature.is_none() {
                    return None;
                }
                if let Some(block) = whole {
                    return Some(block.clone());
                }
                let mut reasoning = Map::new();
                reasoning.insert("text".to_owned(), Value::String(text));
                if let Some(signature) = signature {
                    reasoning.insert("signature".to_owned(), Value::String(signature));
                }
                field(
                    "reasoningContent",
                    field("reasoningText", Value::Object(reasoning)),
                )
            }
            Self::Call {
                hosted,
                mut fields,
                input,
            } => {
                let parsed = rig_core::json_utils::parse_tool_arguments(&input)
                    .unwrap_or(Value::String(input));
                let input = if raw || parsed.is_object() {
                    parsed
                } else if hosted {
                    json!({})
                } else {
                    return None;
                };
                fields.insert("input".to_owned(), input);
                field("toolUse", Value::Object(fields))
            }
            Self::RawResult {
                mut fields,
                content,
            } => {
                fields.insert("content".to_owned(), Value::Array(content));
                field("toolResult", Value::Object(fields))
            }
            Self::RawImage { mut fields, chunks } => {
                if !chunks.is_empty() {
                    fields.insert(
                        "source".to_owned(),
                        field("bytes", Value::String(joined(&chunks, projection))),
                    );
                }
                field("image", Value::Object(fields))
            }
            Self::Other { kind, fields } => field(&kind, Value::Object(fields)),
            Self::Image | Self::Opaque => return None,
        })
    }
}

/// One Converse reply's state: a whole reply or a stream of events.
#[derive(Default)]
pub struct StreamState {
    open: BTreeMap<usize, Open>,
    reason: Option<String>,
}

/// Wrap an assembled field without serializing its subtree again.
fn field(key: &str, value: Value) -> Value {
    Value::Object(Map::from_iter([(key.to_owned(), value)]))
}

/// The one key of a Converse union and its value.
fn member(value: &Value) -> Option<(&str, &Value)> {
    let (key, value) = value.as_object()?.iter().next()?;
    Some((key.as_str(), value))
}

fn image_bytes(body: &Value) -> Option<&str> {
    body.get("source")?.str("bytes")
}

impl StreamState {
    /// Converse starts tool-use, tool-result and image blocks, and any
    /// block it adds later.
    fn start(
        &mut self,
        out: &mut Out<'_, Completion>,
        index: usize,
        start: &Value,
    ) -> Result<(), ProviderError> {
        let Some((kind, body)) = member(start) else {
            return Ok(());
        };
        let open = match kind {
            // Converse types a client call `tool_use` or leaves it untyped;
            // any other type is a hosted tool's use. A call that never names
            // its tool is dropped at its end, since nothing can answer it.
            "toolUse" => {
                let call = Open::call(body);
                if matches!(call, Open::Call { hosted: true, .. }) {
                    out.open(index, Block::Opaque { replay: true }, start.clone())?;
                } else {
                    out.fragment(
                        Some(index),
                        CallFragment {
                            id: body.str("toolUseId"),
                            name: body.str("name"),
                            arguments: None,
                        },
                    )?;
                }
                call
            }
            "image" if let Some(media_type) = media_type(body.str("format")) => {
                let image = Image {
                    data: DocumentSourceKind::Base64(String::new()),
                    media_type: Some(media_type),
                    ..Image::default()
                };
                out.open(index, Block::Image(image), Value::Null)?;
                Open::Image
            }
            // An image in a format Rig does not name keeps its JSON and does
            // not replay.
            kind => {
                let replay = kind != "image";
                out.open(index, Block::Opaque { replay }, start.clone())?;
                Open::Opaque
            }
        };
        self.open.insert(index, open);
        Ok(())
    }

    /// One delta: its text, reasoning or arguments go out as they arrive,
    /// and it folds into the block's accumulator without per-token JSON merges.
    fn delta(
        &mut self,
        out: &mut Out<'_, Completion>,
        index: usize,
        kind: &str,
        body: &Value,
    ) -> Result<(), ProviderError> {
        if let std::collections::btree_map::Entry::Vacant(entry) = self.open.entry(index) {
            if let Some(open) = Open::implicit(kind) {
                let block = if kind == "reasoningContent" {
                    Block::Reasoning {
                        redacted: body.get("redactedContent").is_some(),
                    }
                } else {
                    Block::Text
                };
                out.open(index, block, Value::Null)?;
                entry.insert(open);
            } else if kind == "toolUse" {
                self.start(out, index, &json!({ "toolUse": {} }))?;
            } else {
                skip(kind);
                return Ok(());
            }
        }
        let Some(open) = self.open.get_mut(&index) else {
            return Ok(());
        };
        match (kind, &mut *open) {
            ("text", Open::Text { .. }) => {
                if let Some(chunk) = body.as_str() {
                    out.push(index, chunk)?;
                }
            }
            ("citation", Open::Text { .. }) => {
                if let Some(cited) = citation_of(body) {
                    out.cite(index, cited);
                }
            }
            ("reasoningContent", Open::Reasoning { .. }) => {
                if let Some(chunk) = body.str("text") {
                    out.push(index, chunk)?;
                }
            }
            ("toolUse", Open::Call { hosted, fields, .. }) => {
                if !*hosted {
                    out.fragment(
                        Some(index),
                        CallFragment {
                            arguments: body.str("input"),
                            ..CallFragment::default()
                        },
                    )?;
                }
                if let Some(obj) = body.as_object() {
                    for (key, value) in obj {
                        if key != "input" {
                            fields.insert(key.clone(), value.clone());
                        }
                    }
                }
            }
            ("toolResult", Open::Opaque) => {
                return out.edit(index, |item| {
                    if let Some(at) = item.get_mut("toolResult") {
                        let mut merged = Map::with_capacity(1);
                        merged.insert("content".to_owned(), body.clone());
                        merge(at, &merged);
                    }
                });
            }
            ("image", Open::Image) => {
                if let Some(data) = image_bytes(body) {
                    out.push(index, data)?;
                }
                return Ok(());
            }
            _ => {
                skip(kind);
                return Ok(());
            }
        }
        open.absorb(kind, body);
        Ok(())
    }

    /// The block at `index` stopped: it becomes whole, with `whole` as its
    /// item when it came in a whole reply.
    fn stop(
        &mut self,
        out: &mut Out<'_, Completion>,
        index: usize,
        whole: Option<&Value>,
    ) -> Result<(), ProviderError> {
        let Some(open) = self.open.remove(&index) else {
            return Ok(());
        };
        if let Some(item) = open.finish(Projection::Replay(whole)) {
            out.edit(index, |slot| *slot = item)?;
        }
        out.finish(index)
    }

    /// A whole reply, written as the events that would have streamed it.
    fn whole(
        &mut self,
        document: &Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let content = document
            .at("/output/message")
            .map_or(&[][..], |message| message.arr("content"));
        for (index, block) in content.iter().enumerate() {
            let Some((kind, body)) = member(block) else {
                continue;
            };
            let mut delta = |kind: &str, body: &Value| self.delta(&mut out, index, kind, body);
            match kind {
                "text" => delta(kind, body)?,
                "citationsContent" => {
                    for part in body.arr("content") {
                        delta("text", part.get("text").unwrap_or(&Value::Null))?;
                    }
                    for cited in body.arr("citations") {
                        delta("citation", cited)?;
                    }
                }
                "reasoningContent" => delta(kind, body.get("reasoningText").unwrap_or(body))?,
                "toolUse" => {
                    // The parsed input goes last, just as it does on a streamed call.
                    let mut start = body.clone();
                    let input = start
                        .as_object_mut()
                        .and_then(|fields| remove_preserving_order(fields, "input"));
                    self.start(&mut out, index, &field("toolUse", start))?;
                    let input = input.as_ref().map(Value::to_string);
                    self.delta(&mut out, index, kind, &field("input", input.into()))?;
                }
                _ => {
                    // Opaque blocks already have their complete item.
                    self.start(&mut out, index, block)?;
                    if kind == "image" {
                        self.delta(&mut out, index, kind, body)?;
                    }
                }
            }
            self.stop(&mut out, index, Some(block))?;
        }
        // Unary replies count a missing usage object as zero. A stream missing
        // usage in metadata leaves the counters unreported.
        let counts = document.get("usage").unwrap_or(&Value::Null);
        Ok(out.end(finish(Some(counts), document.str("stopReason"))))
    }
}

fn finish(counts: Option<&Value>, reason: Option<&str>) -> Finish {
    Finish {
        usage: counts.map(usage).unwrap_or_default(),
        reason: reason.map(finish_reason),
        ..Finish::default()
    }
}

/// One Converse citation as a whole-block [`WireCitation`]: Converse cites
/// each `citationsContent` block as a whole. A location kind this crate does
/// not know, or a search result without its `source`, is `None` and stays
/// only in the block's item. Ranges are as Anthropic's, which Converse
/// relays: end exclusive, pages from 1, characters and chunks from 0.
fn citation_of(citation: &Value) -> Option<WireCitation> {
    let (kind, at) = member(citation.get("location")?)?;
    let number = |key: &str| at.u64(key).and_then(|n| u32::try_from(n).ok());
    let range = || Some(number("start")?..number("end")?);
    let document = |within: Option<DocumentRange>| SourceLocation::Document {
        index: number("documentIndex"),
        id: None,
        within,
    };
    let location = match kind {
        "documentChar" => document(
            at.u64("start")
                .zip(at.u64("end"))
                .map(|(start, end)| DocumentRange::Chars(start..end)),
        ),
        "documentPage" => document(range().map(DocumentRange::Pages)),
        "documentChunk" => document(range().map(DocumentRange::Blocks)),
        "searchResultLocation" => SourceLocation::SearchResult {
            index: number("searchResultIndex")?,
            source: citation.str("source")?.to_owned(),
            blocks: range(),
        },
        "web" => SourceLocation::Url {
            url: at.str("url")?.to_owned(),
        },
        _ => return None,
    };
    let mut source = Source::new(location);
    if let Some(title) = citation.str("title") {
        source = source.title(title);
    }
    let quoted: Vec<&str> = citation
        .arr("sourceContent")
        .iter()
        .filter_map(|part| part.str("text"))
        .collect();
    if !quoted.is_empty() {
        source = source.cited_text(quoted.concat());
    }
    Some(WireCitation::new(None, vec![source]))
}

/// The image type a Converse image `format` names.
fn media_type(format: Option<&str>) -> Option<ImageMediaType> {
    let format = format?;
    crate::request::IMAGE_FORMATS
        .into_iter()
        .find_map(|(key, media)| (key == format).then_some(media))
}

/// Warns from inside the reply's step: rig-core gives a decoder outside it
/// no way to report for the log.
fn skip(item: &str) {
    tracing::warn!(item, "a Converse item this crate does not model");
}

/// Every stop reason Converse documents. An end of turn or a stop sequence
/// is `Stop`, the token limit and an exceeded context window are `Length`,
/// guardrail and content-filter interventions are `ContentFilter`, and any
/// other reason keeps its wire spelling in `Other`, which fails the turn.
fn finish_reason(reason: &str) -> FinishReason {
    match reason {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        "content_filtered" | "guardrail_intervened" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_owned()),
    }
}

/// Rig's input is Bedrock's `inputTokens` plus its cache reads and writes,
/// and its total input plus output, which is `totalTokens`.
fn usage(usage: &Value) -> Usage {
    let cache_read = usage.u64("cacheReadInputTokens");
    let cache_write = usage.u64("cacheWriteInputTokens");
    let input = [usage.u64("inputTokens"), cache_read, cache_write]
        .into_iter()
        .flatten()
        .fold(0, u64::saturating_add);
    let output = usage.u64("outputTokens").unwrap_or(0);
    Usage::new()
        .input_tokens(input)
        .output_tokens(output)
        .total_tokens(input.saturating_add(output))
        .cached_input_tokens(cache_read)
        .cache_creation_input_tokens(cache_write)
}

impl rig_core::wire::Decoder<Completion, ConverseFrame> for StreamState {
    type Event = ConverseFrame;

    fn classify(&self, frame: ConverseFrame) -> WireEvent<Self::Event> {
        WireEvent::Known(frame)
    }

    /// EOF without Bedrock's `metadata` event is truncation.
    fn decode(
        &mut self,
        frame: ConverseFrame,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let event = match frame {
            ConverseFrame::Whole(document) => return self.whole(&document, out),
            ConverseFrame::Event(event) => event,
        };
        let Some((kind, payload)) = member(&event) else {
            return Ok(Flow::More);
        };
        let index = payload
            .u64("contentBlockIndex")
            .and_then(|index| usize::try_from(index).ok())
            .unwrap_or(0);
        match kind {
            "contentBlockStart" => {
                if let Some(start) = payload.get("start") {
                    self.start(&mut out, index, start)?;
                }
            }
            "contentBlockDelta" => {
                if let Some((kind, body)) = payload.get("delta").and_then(member) {
                    self.delta(&mut out, index, kind, body)?;
                }
            }
            "contentBlockStop" => self.stop(&mut out, index, None)?,
            "messageStop" => self.reason = payload.str("stopReason").map(str::to_owned),
            // The writer closes every block still open as incomplete.
            "metadata" => return Ok(out.end(finish(payload.get("usage"), self.reason.as_deref()))),
            "messageStart" => {}
            kind if kind.ends_with("Exception") => return Err(errors::exception(kind, payload)),
            kind => skip(kind),
        }
        Ok(Flow::More)
    }
}

pub(crate) mod document;

#[cfg(test)]
pub(crate) mod tests;
