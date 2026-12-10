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
    Image,
    Opaque,
}

/// One Converse reply's state: a whole reply or a stream of events.
#[derive(Default)]
pub struct StreamState {
    open: BTreeMap<usize, Open>,
    reason: Option<String>,
}

/// The one key of a Converse union and its value.
fn member(value: &Value) -> Option<(&str, &Value)> {
    let (key, value) = value.as_object()?.iter().next()?;
    Some((key.as_str(), value))
}

impl StreamState {
    /// Write one event in delivery order; the reply's end at `metadata`.
    fn event(
        &mut self,
        event: &Value,
        out: &mut Out<'_, Completion>,
    ) -> Result<Option<Finish>, ProviderError> {
        let Some((kind, payload)) = member(event) else {
            return Ok(None);
        };
        let index = payload
            .u64("contentBlockIndex")
            .and_then(|index| usize::try_from(index).ok())
            .unwrap_or(0);
        let part = |key| payload.get(key).unwrap_or(&Value::Null);
        match kind {
            "contentBlockStart" => self.start(out, index, part("start"))?,
            "contentBlockDelta" => self.delta(out, index, part("delta"))?,
            "contentBlockStop" => self.stop(out, index, None)?,
            "messageStop" => self.reason = payload.str("stopReason").map(str::to_owned),
            // The writer closes every block still open as incomplete.
            "metadata" => {
                return Ok(Some(Finish {
                    usage: payload.get("usage").map(usage).unwrap_or_default(),
                    reason: self.reason.as_deref().map(finish_reason),
                    ..Finish::default()
                }));
            }
            "messageStart" => {}
            kind if kind.ends_with("Exception") => return Err(errors::exception(kind, payload)),
            kind => skip(kind),
        }
        Ok(None)
    }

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
            "toolUse" if body.str("type").is_none_or(|kind| kind == "tool_use") => {
                let fragment = CallFragment {
                    id: body.str("toolUseId"),
                    name: body.str("name"),
                    arguments: None,
                };
                out.fragment(Some(index), fragment)?;
                Open::Call {
                    hosted: false,
                    fields: body.as_object().cloned().unwrap_or_default(),
                    input: String::new(),
                }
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
                if kind == "toolUse" {
                    Open::Call {
                        hosted: true,
                        fields: body.as_object().cloned().unwrap_or_default(),
                        input: String::new(),
                    }
                } else {
                    Open::Opaque
                }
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
        delta: &Value,
    ) -> Result<(), ProviderError> {
        let Some((kind, body)) = member(delta) else {
            return Ok(());
        };
        let redacted = body.get("redactedContent");
        if !self.open.contains_key(&index) {
            let (block, open) = match kind {
                "text" | "citation" => (
                    Block::Text,
                    Open::Text {
                        text: String::new(),
                        citations: Vec::new(),
                    },
                ),
                "reasoningContent" => (
                    Block::Reasoning {
                        redacted: redacted.is_some(),
                    },
                    Open::Reasoning {
                        text: String::new(),
                        signature: None,
                        redacted: None,
                    },
                ),
                "toolUse" => {
                    self.start(out, index, &json!({ "toolUse": {} }))?;
                    return self.delta(out, index, delta);
                }
                kind => {
                    skip(kind);
                    return Ok(());
                }
            };
            out.open(index, block, Value::Null)?;
            self.open.insert(index, open);
        }
        match (kind, self.open.get_mut(&index)) {
            ("text", Some(Open::Text { text, .. })) => {
                if let Some(chunk) = body.as_str() {
                    out.push(index, chunk)?;
                    text.push_str(chunk);
                }
                Ok(())
            }
            ("citation", Some(Open::Text { citations, .. })) => {
                if let Some(cited) = citation_of(body) {
                    out.cite(index, cited);
                }
                citations.push(body.clone());
                Ok(())
            }
            (
                "reasoningContent",
                Some(Open::Reasoning {
                    text,
                    signature,
                    redacted: redacted_chunks,
                }),
            ) => {
                if let Some(chunk) = body.str("text") {
                    out.push(index, chunk)?;
                    text.push_str(chunk);
                }
                if let Some(sig) = body.str("signature") {
                    signature.get_or_insert_default().push_str(sig);
                }
                // Redacted bytes are kept as their chunks and encoded once whole:
                // base64 of each chunk would not concatenate.
                if let Some(chunk) = redacted {
                    let chunks = redacted_chunks.get_or_insert_with(Vec::new);
                    if let Some(s) = chunk.as_str() {
                        chunks.push(s.to_owned());
                    }
                }
                Ok(())
            }
            (
                "toolUse",
                Some(Open::Call {
                    hosted,
                    fields,
                    input,
                }),
            ) => {
                let arguments = body.str("input");
                if !*hosted {
                    let fragment = CallFragment {
                        id: None,
                        name: None,
                        arguments,
                    };
                    out.fragment(Some(index), fragment)?;
                }
                if let Some(chunk) = arguments {
                    input.push_str(chunk);
                }
                if let Some(obj) = body.as_object()
                    && obj.len() > usize::from(arguments.is_some())
                {
                    for (key, value) in obj {
                        if key != "input" {
                            fields.insert(key.clone(), value.clone());
                        }
                    }
                }
                Ok(())
            }
            ("toolResult", Some(Open::Opaque)) => out.edit(index, |item| {
                if let Some(at) = item.get_mut("toolResult") {
                    let mut merged = Map::with_capacity(1);
                    merged.insert("content".to_owned(), body.clone());
                    merge(at, &merged);
                }
            }),
            ("image", Some(Open::Image)) => {
                if let Some(data) = body
                    .get("source")
                    .and_then(|source| source.get("bytes"))
                    .and_then(Value::as_str)
                {
                    out.push(index, data)?;
                }
                Ok(())
            }
            (kind, _) => {
                skip(kind);
                Ok(())
            }
        }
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
        match open {
            Open::Text { text, citations } => {
                if !citations.is_empty() {
                    let built = match whole {
                        Some(whole) => whole.clone(),
                        None => json!({
                            "citationsContent": {
                                "content": [{ "text": text }],
                                "citations": citations,
                            }
                        }),
                    };
                    out.edit(index, |item| *item = built)?;
                }
            }
            // Unsigned reasoning keeps no item: it is rebuilt from its
            // text, as text for a family that rejects unsigned reasoning.
            Open::Reasoning {
                text,
                signature,
                redacted,
            } => {
                let built = match (redacted, signature) {
                    (Some(chunks), _) => Some(match whole {
                        Some(whole) => whole.clone(),
                        None => {
                            let total_b64: usize = chunks.iter().map(String::len).sum();
                            let mut bytes = Vec::with_capacity((total_b64 / 4) * 3 + 3);
                            for chunk in &chunks {
                                let before = bytes.len();
                                if BASE64_STANDARD.decode_vec(chunk, &mut bytes).is_err() {
                                    bytes.truncate(before);
                                }
                            }
                            let redacted = BASE64_STANDARD.encode(&bytes);
                            json!({ "reasoningContent": { "redactedContent": redacted } })
                        }
                    }),
                    (None, Some(signature)) => Some(match whole {
                        Some(whole) => whole.clone(),
                        None => json!({
                            "reasoningContent": {
                                "reasoningText": { "text": text, "signature": signature }
                            }
                        }),
                    }),
                    (None, None) => None,
                };
                if let Some(built) = built {
                    out.edit(index, |item| *item = built)?;
                }
            }
            // Converse takes a JSON object as a tool's input; a call's
            // input is the one its arguments were read from.
            Open::Call {
                hosted,
                mut fields,
                input,
            } => {
                let input = if input.trim().is_empty() {
                    "{}"
                } else {
                    input.as_str()
                };
                let input = serde_json::from_str::<Value>(input)
                    .ok()
                    .filter(Value::is_object)
                    .or_else(|| hosted.then(|| Value::Object(Map::new())));
                if let Some(parsed) = input {
                    fields.insert("input".to_owned(), parsed);
                    out.edit(index, |item| *item = json!({ "toolUse": fields }))?;
                }
            }
            Open::Image => {}
            Open::Opaque => {
                if let Some(whole) = whole {
                    out.edit(index, |item| *item = whole.clone())?;
                }
            }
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
            // A started block's streamed field arrives as its delta.
            let (started, deltas) = match kind {
                "text" => (None, vec![json!({ "text": body })]),
                "citationsContent" => {
                    let text = body
                        .arr("content")
                        .iter()
                        .map(|part| json!({ "text": part.get("text") }));
                    let cited = body
                        .arr("citations")
                        .iter()
                        .map(|citation| json!({ "citation": citation }));
                    (None, text.chain(cited).collect())
                }
                "reasoningContent" => {
                    let reasoning = body.get("reasoningText").unwrap_or(body);
                    (None, vec![json!({ "reasoningContent": reasoning })])
                }
                "toolUse" => {
                    let input = body.get("input").map(Value::to_string);
                    (
                        Some("input"),
                        vec![json!({ "toolUse": { "input": input } })],
                    )
                }
                "toolResult" => (
                    Some("content"),
                    vec![json!({ "toolResult": body.get("content") })],
                ),
                "image" => (
                    Some("source"),
                    vec![json!({ "image": { "source": body.get("source") } })],
                ),
                _ => (Some(""), Vec::new()),
            };
            if let Some(field) = started {
                let mut opened = body.clone();
                if let Value::Object(fields) = &mut opened {
                    remove_preserving_order(fields, field);
                }
                self.start(&mut out, index, &json!({ kind: opened }))?;
            }
            for delta in &deltas {
                self.delta(&mut out, index, delta)?;
            }
            self.stop(&mut out, index, Some(block))?;
        }
        self.reason = document.str("stopReason").map(str::to_owned);
        let end = json!({ "metadata": { "usage": document.get("usage") } });
        Ok(match self.event(&end, &mut out)? {
            Some(end) => out.end(end),
            None => Flow::More,
        })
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
    match format? {
        "gif" => Some(ImageMediaType::GIF),
        "jpeg" => Some(ImageMediaType::JPEG),
        "png" => Some(ImageMediaType::PNG),
        "webp" => Some(ImageMediaType::WEBP),
        _ => None,
    }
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
        let Some(end) = self.event(&event, &mut out)? else {
            return Ok(Flow::More);
        };
        Ok(out.end(end))
    }
}

pub(crate) mod document;

#[cfg(test)]
pub(crate) mod tests;
