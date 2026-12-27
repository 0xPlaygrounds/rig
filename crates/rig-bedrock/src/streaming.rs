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
use rig_core::error::{ProviderError, ResponseError, ResponseFault};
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
    // An image keeps the bytes that do not fill a base64 group yet.
    Image(Vec<u8>),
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
enum Projection {
    Document,
    Replay(Option<Value>),
}

/// Base64 chunks must be joined as bytes. Preserve undecodable evidence in
/// the document, but only send back the chunks that decoded.
fn joined(chunks: &[String], raw: bool) -> String {
    let total: usize = chunks.iter().map(String::len).sum();
    let mut bytes = Vec::with_capacity((total / 4) * 3 + 3);
    for chunk in chunks {
        let before = bytes.len();
        if BASE64_STANDARD.decode_vec(chunk, &mut bytes).is_err() {
            if raw {
                return chunks.concat();
            }
            bytes.truncate(before);
        }
    }
    BASE64_STANDARD.encode(bytes)
}

impl Open {
    fn call(body: &Value, input: String) -> Self {
        Self::Call {
            hosted: body.str("type").is_some_and(|kind| kind != "tool_use"),
            fields: body.as_object().cloned().unwrap_or_default(),
            input,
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

    fn finish(self, projection: Projection) -> Option<Value> {
        let (raw, whole) = match projection {
            Projection::Replay(whole) => (false, whole),
            Projection::Document => (true, None),
        };
        Some(match self {
            Self::Text { text, citations } if citations.is_empty() => {
                return raw.then(|| field("text", text));
            }
            Self::Text { text, citations } => whole.unwrap_or_else(|| {
                let content = vec![field("text", text)];
                let fields = crate::request::object([
                    ("content", Value::Array(content)),
                    ("citations", Value::Array(citations)),
                ]);
                field("citationsContent", fields)
            }),
            Self::Reasoning {
                redacted: Some(chunks),
                ..
            } if !raw || !chunks.is_empty() => whole.unwrap_or_else(|| {
                let redacted = joined(&chunks, raw);
                field("reasoningContent", field("redactedContent", redacted))
            }),
            Self::Reasoning {
                text, signature, ..
            } => {
                if !raw && signature.is_none() {
                    return None;
                }
                if let Some(block) = whole {
                    return Some(block);
                }
                let reasoning = crate::request::object([
                    ("text", text.into()),
                    ("signature", signature.into()),
                ]);
                field("reasoningContent", field("reasoningText", reasoning))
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
                field("toolUse", fields)
            }
            Self::RawResult {
                mut fields,
                content,
            } => {
                fields.insert("content".to_owned(), Value::Array(content));
                field("toolResult", fields)
            }
            Self::RawImage { mut fields, chunks } => {
                if !chunks.is_empty() {
                    fields.insert("source".to_owned(), field("bytes", joined(&chunks, raw)));
                }
                field("image", fields)
            }
            Self::Other { kind, fields } => field(kind, fields),
            Self::Image(_) | Self::Opaque => return None,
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
pub(crate) fn field(key: impl Into<String>, value: impl Into<Value>) -> Value {
    Value::Object(Map::from_iter([(key.into(), value.into())]))
}

/// The one key of a Converse union and its value.
fn member(value: &Value) -> Option<(&str, &Value)> {
    let (key, value) = value.as_object()?.iter().next()?;
    Some((key.as_str(), value))
}

fn member_mut(value: &mut Value) -> Option<(&str, &mut Value)> {
    let (key, value) = value.as_object_mut()?.iter_mut().next()?;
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
        start: &mut Value,
        whole: bool,
    ) -> Result<(), ProviderError> {
        let Some((kind, body)) = member_mut(start) else {
            return Ok(());
        };
        let open = match kind {
            // Converse types a client call `tool_use` or leaves it untyped;
            // any other type is a hosted tool's use. A call that never names
            // its tool is dropped at its end, since nothing can answer it.
            "toolUse" => {
                // Parse the input last, as on a streamed call. A streamed
                // start's input is only a placeholder.
                let input = if whole && let Value::Object(fields) = body {
                    remove_preserving_order(fields, "input").map(|input| input.to_string())
                } else {
                    None
                };
                let call = Open::call(body, input.unwrap_or_default());
                if let Open::Call {
                    hosted: false,
                    input,
                    ..
                } = &call
                {
                    out.fragment(
                        Some(index),
                        CallFragment {
                            id: body.str("toolUseId"),
                            name: body.str("name"),
                            arguments: None,
                        },
                    )?;
                    out.push(index, input)?;
                } else {
                    out.open(index, Block::Opaque { replay: true }, start.take())?;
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
                if whole && let Some(bytes) = image_bytes(body) {
                    out.push(index, bytes)?;
                }
                Open::Image(Vec::new())
            }
            // An image in a format Rig does not name keeps its JSON and does
            // not replay.
            kind => {
                let replay = kind != "image";
                out.open(index, Block::Opaque { replay }, start.take())?;
                if whole && !replay {
                    skip("image");
                }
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
        use std::collections::btree_map::Entry;
        let open = match self.open.entry(index) {
            Entry::Occupied(entry) => entry.into_mut(),
            // The first fragment opens an anonymous client call itself.
            Entry::Vacant(entry) if kind == "toolUse" => {
                entry.insert(Open::call(&Value::Null, String::new()))
            }
            Entry::Vacant(entry) => {
                let Some(open) = Open::implicit(kind) else {
                    skip(kind);
                    return Ok(());
                };
                let block = if kind == "reasoningContent" {
                    Block::Reasoning {
                        redacted: body.get("redactedContent").is_some(),
                    }
                } else {
                    Block::Text
                };
                out.open(index, block, Value::Null)?;
                entry.insert(open)
            }
        };
        match (kind, &mut *open) {
            ("text", Open::Text { .. }) => out.push(index, body.as_str().unwrap_or_default())?,
            ("citation", Open::Text { .. }) => {
                if let Some(cited) = citation_of(body) {
                    out.cite(index, cited);
                }
            }
            ("reasoningContent", Open::Reasoning { .. }) => {
                out.push(index, body.str("text").unwrap_or_default())?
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
                        merge(at, &Map::from_iter([("content".to_owned(), body.clone())]));
                    }
                });
            }
            // Each chunk is base64 of its own, so its padding must not land
            // inside the image.
            ("image", Open::Image(rest)) => {
                rest.extend(
                    BASE64_STANDARD
                        .decode(image_bytes(body).unwrap_or_default())
                        .map_err(|error| {
                            ResponseError::new(
                                ResponseFault::Malformed,
                                "Converse sent an image that is not base64",
                            )
                            .caused_by(error)
                        })?,
                );
                let whole = rest.len() - rest.len() % 3;
                let ready: Vec<u8> = rest.drain(..whole).collect();
                return out.push(index, &BASE64_STANDARD.encode(ready));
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
        whole: Option<Value>,
    ) -> Result<(), ProviderError> {
        let Some(open) = self.open.remove(&index) else {
            return Ok(());
        };
        if let Open::Image(rest) = &open {
            out.push(index, &BASE64_STANDARD.encode(rest))?;
        }
        if let Some(item) = open.finish(Projection::Replay(whole)) {
            out.edit(index, |slot| *slot = item)?;
        }
        out.finish(index)
    }

    /// A whole reply, written as the events that would have streamed it.
    fn whole(
        &mut self,
        mut document: Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let content = document
            .pointer_mut("/output/message/content")
            .and_then(Value::as_array_mut);
        for (index, block) in content.into_iter().flatten().enumerate() {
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
                _ => self.start(&mut out, index, block, true)?,
            }
            self.stop(&mut out, index, Some(block.take()))?;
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
    source.title = citation.str("title").map(str::to_owned);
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
        let mut event = match frame {
            ConverseFrame::Whole(document) => return self.whole(document, out),
            ConverseFrame::Event(event) => event,
        };
        let Some((kind, payload)) = member_mut(&mut event) else {
            return Ok(Flow::More);
        };
        let index = payload
            .u64("contentBlockIndex")
            .and_then(|index| usize::try_from(index).ok())
            .unwrap_or(0);
        match kind {
            "contentBlockStart" => {
                if let Some(start) = payload.get_mut("start") {
                    self.start(&mut out, index, start, false)?;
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
