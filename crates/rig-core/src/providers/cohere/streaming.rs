//! The native chat reply decoder, for a whole reply and for the event
//! stream alike. Each content part, the tool plan and each tool call
//! becomes one block in the order it arrives. A block's provider item is
//! the part as Cohere stated it, with the citations that point at it, so
//! citations and the tool plan round-trip through history.
//!
//! ```
//! use rig_core::providers::cohere::streaming::ChatDecoder;
//!
//! let decoder = ChatDecoder::default();
//! # let _ = decoder;
//! ```

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use super::chat::PLAN;
use crate::completion::{FinishReason, Usage};
use crate::error::{ProviderError, ResponseFault};
use crate::json_utils::{Lenient, is_whole_object};
use crate::message::{Source, SourceLocation};
use crate::operation::{Block, Completion, Finish};
use crate::providers::internal::{chat, wire};
use crate::wire::document::{list, slot};
use crate::wire::reply::Note;
use crate::wire::{Decoder, Flow, Out, SpanUnit, WireCitation, WireEvent, WireFrame, WireSpan};

/// The stream's event tags; any other tag classifies as unknown.
const KNOWN_EVENT_TYPES: &[&str] = &[
    "message-start",
    "content-start",
    "content-delta",
    "content-end",
    "tool-plan-delta",
    "tool-call-start",
    "tool-call-delta",
    "tool-call-end",
    "citation-start",
    "citation-end",
    "message-end",
    "debug",
];

/// The wire index of the tool plan. Content parts keep their own indices,
/// and calls theirs from [`CALLS`] on.
const PLAN_INDEX: usize = 1 << 21;

/// The wire index of the first tool call. A content or call index Cohere
/// states must stay below it.
const CALLS: usize = 1 << 20;

/// `index` as Cohere stated it for a content part or call, failing when it
/// would reach the indices the decoder keeps for calls and the plan.
fn checked(index: usize) -> Result<usize, ProviderError> {
    if index < CALLS {
        Ok(index)
    } else {
        Err(ProviderError::response(
            ResponseFault::TooMuch,
            format!(
                "Cohere stated index {index}, past the {CALLS} parts or calls a reply may hold"
            ),
        ))
    }
}

/// One stream event, or the whole reply a unary call answers (`kind` is
/// then empty), as Cohere sent it. Cohere's error body is kept as its text,
/// a JSON string.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatEvent {
    /// The event as sent.
    pub fields: Value,
}

impl ChatEvent {
    fn kind(&self) -> &str {
        self.fields.str("type").unwrap_or_default()
    }

    /// The part or call the event addresses.
    fn index(&self) -> Result<usize, ProviderError> {
        chat::wire_index(&self.fields)
            .ok_or_else(|| {
                ProviderError::response(
                    ResponseFault::Missing,
                    format!("Cohere `{}` names no index", self.kind()),
                )
            })
            .and_then(checked)
    }

    fn message(&self) -> &Value {
        self.fields.at("/delta/message").unwrap_or(&Value::Null)
    }

    fn take_start(&mut self, key: &str) -> Option<Map<String, Value>> {
        let message = self.fields.get_mut("delta")?.get_mut("message")?;
        Some(std::mem::take(message.get_mut(key)?.as_object_mut()?))
    }
}

/// An open block, or the citation target left after it closes.
#[derive(Debug)]
enum Kind {
    Text,
    Thinking,
    Plan,
    Call(String),
    Opaque,
    Closed { text: bool },
}

/// Decodes native chat replies, a whole reply or a stream of events. An
/// `*-end` event states its block complete, and `message-end` states every
/// block still open complete, but a call whose arguments are not JSON.
#[derive(Debug, Default)]
pub struct ChatDecoder {
    blocks: BTreeMap<usize, Kind>,
    message_id: Option<String>,
}

impl ChatDecoder {
    /// Open a content part or call and return its checked wire index.
    fn start(
        &mut self,
        base: usize,
        offset: usize,
        fields: Map<String, Value>,
        out: &mut Out<'_, Completion>,
    ) -> Result<usize, ProviderError> {
        // The plan is whole once the calls it plans begin.
        if base == CALLS && matches!(self.blocks.get(&PLAN_INDEX), Some(Kind::Plan)) {
            self.stop(PLAN_INDEX, out)?;
        }
        let index = base + checked(offset)?;
        let item = Value::Object(fields);
        if base == CALLS {
            let arguments = item
                .at("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            chat::open_call(out, index, item, |item| item.get("function")?.str("name"))?;
            out.push(index, &arguments)?;
            self.blocks.insert(index, Kind::Call(arguments));
            return Ok(index);
        }
        let (kind, block, key) = match item.str("type") {
            Some("text") | None => (Kind::Text, Block::Text, "text"),
            Some("thinking") => (
                Kind::Thinking,
                Block::Reasoning { redacted: false },
                "thinking",
            ),
            Some(_) => (Kind::Opaque, Block::Opaque { replay: true }, ""),
        };
        let text = item.str(key).unwrap_or_default().to_owned();
        self.blocks.insert(index, kind);
        out.open(index, block, item)?;
        out.push(index, &text)?;
        Ok(index)
    }

    /// A delta extends both the live block and its replay item. A plan has
    /// no start event. Only a call defers updating its item until it closes.
    fn grow(
        &mut self,
        index: usize,
        delta: &Value,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let key = match self.blocks.get_mut(&index) {
            Some(Kind::Thinking) => "thinking",
            Some(Kind::Text) => "text",
            Some(Kind::Opaque) => {
                if let Some(delta) = delta.as_object() {
                    out.edit(index, |item| {
                        crate::operation::completion::merge(item, delta)
                    })?;
                }
                return Ok(());
            }
            Some(Kind::Call(json)) => {
                let fragment = delta
                    .at("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                json.push_str(fragment);
                return out.push(index, fragment);
            }
            None if index == PLAN_INDEX => {
                if delta.str(PLAN).is_none() {
                    return Ok(());
                }
                self.blocks.insert(index, Kind::Plan);
                let item = json!({"type": PLAN, PLAN: ""});
                out.open(index, Block::Reasoning { redacted: false }, item)?;
                PLAN
            }
            // A late fragment must reach the writer, not reopen the plan.
            _ if index == PLAN_INDEX => PLAN,
            _ if index >= CALLS => {
                return Err(ProviderError::response(
                    ResponseFault::OutOfOrder,
                    format!(
                        "Cohere streamed arguments to call {}, which is not open",
                        index - CALLS
                    ),
                ));
            }
            _ => {
                return Err(ProviderError::response(
                    ResponseFault::OutOfOrder,
                    format!("Cohere streamed content to part {index}, which is not open"),
                ));
            }
        };
        let Some(text) = delta.str(key) else {
            return Ok(());
        };
        out.push(index, text)?;
        out.edit(index, |item| {
            if let Some(Value::String(existing)) = item
                .as_object_mut()
                .and_then(|fields| slot(fields, key, Value::String))
            {
                existing.push_str(text);
            }
        })
    }

    /// A stream appends one citation. A whole reply can replace a block's
    /// citations together, editing the closed item only once.
    fn cite(
        &self,
        citations: impl ExactSizeIterator<Item = Value>,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let mut batched: BTreeMap<usize, (Vec<WireCitation>, Vec<Value>)> = BTreeMap::new();
        let single = citations.len() == 1;
        for citation in citations {
            let index = if citation.str("type") == Some("PLAN") {
                PLAN_INDEX
            } else {
                let index = citation.u64("content_index").unwrap_or_default();
                checked(usize::try_from(index).unwrap_or(usize::MAX))?
            };
            let Some(kind) = self.blocks.get(&index) else {
                let what = "Cohere cited a block the reply never opened; dropping it";
                out.note(Note::Item(what, index));
                continue;
            };
            let cited = match kind {
                Kind::Text | Kind::Closed { text: true } => citation_of(&citation),
                _ => None,
            };
            if single {
                if let Some(cited) = cited {
                    out.cite(index, cited);
                }
                return out.edit(index, |item| {
                    if let Some(raw) = list(item, "citations") {
                        raw.push(citation);
                    }
                });
            }
            let (wired, raw) = batched.entry(index).or_default();
            wired.extend(cited);
            raw.push(citation);
        }
        for (index, (wired, raw)) in batched {
            if !wired.is_empty() {
                out.set_citations(index, wired);
            }
            out.edit(index, |item| {
                if let Some(citations) = list(item, "citations") {
                    citations.extend(raw);
                }
            })?;
        }
        Ok(())
    }

    /// End the block at `index` as stated complete. Its item becomes the
    /// block's native unless it would replay nothing: blank text, or a call
    /// whose arguments are not a JSON object.
    fn stop(&mut self, index: usize, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        let Some(kind) = self
            .blocks
            .get_mut(&index)
            .filter(|kind| !matches!(kind, Kind::Closed { .. }))
        else {
            return Err(ProviderError::response(
                ResponseFault::OutOfOrder,
                format!("Cohere ended block {index}, which is not open"),
            ));
        };
        let text = matches!(kind, Kind::Text);
        let open = std::mem::replace(kind, Kind::Closed { text });
        Self::finish_block(index, open, false, out)
    }

    /// A message end alone cannot complete a call with partial arguments.
    fn finish_block(
        index: usize,
        kind: Kind,
        implicit: bool,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        match kind {
            Kind::Closed { .. } => return Ok(()),
            Kind::Call(json) if !is_whole_object(&json) => {
                if implicit {
                    return Ok(());
                }
                out.edit(index, |item| *item = Value::Null)?;
            }
            Kind::Call(json) => out.edit(index, |item| {
                if let Some(function) = item.get_mut("function").and_then(Value::as_object_mut) {
                    let arguments = if json.trim().is_empty() {
                        "{}".to_owned()
                    } else {
                        json
                    };
                    function.insert("arguments".to_owned(), Value::String(arguments));
                }
            })?,
            Kind::Text => out.edit(index, |item| {
                if item.str("text").unwrap_or_default().trim().is_empty() {
                    *item = Value::Null;
                }
            })?,
            Kind::Thinking | Kind::Plan | Kind::Opaque => {}
        }
        out.finish(index)
    }

    /// End the reply: every block still open is complete, but a call whose
    /// arguments are not JSON yet, which the end closes unfinished. Its
    /// cost is the `billed_units` priced at the catalog, since the `tokens`
    /// it reports as usage include tokens Cohere does not bill.
    fn end(
        &mut self,
        fields: &Value,
        error: Option<&str>,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        for (index, kind) in std::mem::take(&mut self.blocks) {
            Self::finish_block(index, kind, true, &mut out)?;
        }
        let reason = fields.str("finish_reason");
        let usage_value = fields.get("usage");
        let error = error
            .filter(|error| !error.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                (reason == Some("ERROR")).then(|| "Cohere ended the reply with an error".to_owned())
            });
        let mut usage = usage_of(usage_value)?;
        if let Some(billed) = billed_of(usage_value) {
            usage.cost = out
                .catalog_pricing(None)
                .and_then(|pricing| pricing.cost(&billed));
        }
        Ok(out.end(Finish {
            usage,
            reason: reason.map(finish_of),
            response_id: self.message_id.take(),
            model: None,
            error,
        }))
    }

    /// A whole reply, written block by block through the calls a stream
    /// makes, then ended.
    fn whole(
        &mut self,
        mut reply: Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        self.message_id = reply.str("id").map(str::to_owned);
        // Cohere's error body, sent with a success status, as `classify` kept it.
        if let Value::String(body) = reply {
            return Err(ProviderError::from_provider_body(body));
        }
        let mut message = reply
            .get_mut("message")
            .map(Value::take)
            .unwrap_or_default();
        // The plan leads, as it streams first.
        if message.str(PLAN).is_some_and(|plan| !plan.is_empty()) {
            self.grow(PLAN_INDEX, &message, &mut out)?;
            self.stop(PLAN_INDEX, &mut out)?;
        }
        // A part or call that is not an object states nothing to keep.
        for (key, base) in [("content", 0), ("tool_calls", CALLS)] {
            for (index, item) in chat::take_array(&mut message, key).enumerate() {
                if let Value::Object(fields) = item {
                    let index = self.start(base, index, fields, &mut out)?;
                    self.stop(index, &mut out)?;
                }
            }
        }
        self.cite(chat::take_array(&mut message, "citations"), &mut out)?;
        self.end(&reply, None, out)
    }
}

/// How a native `finish_reason` ends the turn. `ERROR`, `TIMEOUT` and any
/// reason Cohere does not document are [`FinishReason::Other`], which fails
/// the turn.
fn finish_of(reason: &str) -> FinishReason {
    match reason {
        "COMPLETE" | "STOP_SEQUENCE" => FinishReason::Stop,
        "MAX_TOKENS" => FinishReason::Length,
        "TOOL_CALL" => FinishReason::ToolCalls,
        other => FinishReason::Other(other.to_owned()),
    }
}

/// One native citation as a [`WireCitation`]: a span of its content part
/// in characters, checked against the `text` Cohere quotes, cited by each
/// document or tool output it names. A citation without both offsets is
/// `None` and stays only in the item.
fn citation_of(citation: &Value) -> Option<WireCitation> {
    let mut span = WireSpan::new(
        citation.u64("start")?,
        citation.u64("end")?,
        SpanUnit::Chars,
    );
    if let Some(text) = citation.str("text") {
        span = span.quoted(text);
    }
    let sources = citation
        .arr("sources")
        .iter()
        .filter_map(|source| {
            let id = source.str("id")?.to_owned();
            match source.str("type") {
                Some("document") => {
                    let mut cited = Source::new(SourceLocation::Document {
                        index: None,
                        id: Some(id),
                        within: None,
                    });
                    let title = source.at("/document/title").and_then(Value::as_str);
                    cited.title = title.map(str::to_owned);
                    Some(cited)
                }
                Some("tool") => Some(Source::new(SourceLocation::ToolOutput { id })),
                _ => None,
            }
        })
        .collect();
    Some(WireCitation::new(Some(span), sources))
}

/// The `billed_units` Cohere charges for, as usage to price: input and
/// output, which leave out the tokens Cohere adds and does not bill.
/// `None` unless both are reported.
fn billed_of(usage: Option<&Value>) -> Option<Usage> {
    let billed = usage?.get("billed_units")?;
    let input = billed.u64("input_tokens")?;
    let output = billed.u64("output_tokens")?;
    Some(Usage::new().input_tokens(input).output_tokens(output))
}

/// Rig's usage from Cohere's: the `tokens` the model read and wrote,
/// else the `billed_units`, with `cached_tokens` among the input; an error
/// when their sum overflows.
fn usage_of(usage: Option<&Value>) -> Result<Usage, ProviderError> {
    let usage = usage.unwrap_or(&Value::Null);
    let tokens = usage.get("tokens").unwrap_or(&Value::Null);
    let count = |key| {
        tokens
            .u64(key)
            .or_else(|| usage.get("billed_units")?.u64(key))
    };
    chat::with_total(Usage {
        input_tokens: count("input_tokens"),
        output_tokens: count("output_tokens"),
        cached_input_tokens: usage.u64("cached_tokens"),
        reasoning_tokens: tokens.u64("reasoning_tokens"),
        ..Usage::default()
    })
}

impl Decoder<Completion> for ChatDecoder {
    type Event = ChatEvent;

    /// A stream event by its `type`; a frame without one is the whole
    /// reply, recognized by its `message`.
    fn classify(&self, frame: WireFrame) -> WireEvent<ChatEvent> {
        let data = frame.as_str();
        wire::classify_tagged_or_markers_value(
            &data,
            "type",
            |tag| KNOWN_EVENT_TYPES.contains(&tag),
            &["message"],
            false,
            4,
        )
        // An untagged frame with a `message` string is Cohere's error body,
        // reported as sent.
        .map(|fields| {
            let event = ChatEvent { fields };
            match event.fields.get("message") {
                Some(Value::String(_)) if event.kind().is_empty() => ChatEvent {
                    fields: Value::String(data.into_owned()),
                },
                _ => event,
            }
        })
    }

    fn decode(
        &mut self,
        mut event: ChatEvent,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let field = |key: &str| event.message().get(key).unwrap_or(&Value::Null);
        match event.kind() {
            "" => return self.whole(event.fields, out),
            "message-start" => self.message_id = event.fields.str("id").map(str::to_owned),
            "content-start" => {
                let part = event.take_start("content").unwrap_or_default();
                self.start(0, event.index()?, part, &mut out)?;
            }
            "content-delta" => self.grow(event.index()?, field("content"), &mut out)?,
            "content-end" => self.stop(event.index()?, &mut out)?,
            "tool-plan-delta" => self.grow(PLAN_INDEX, event.message(), &mut out)?,
            "tool-call-start" => {
                let call = event.take_start("tool_calls").unwrap_or_default();
                self.start(CALLS, event.index()?, call, &mut out)?;
            }
            "tool-call-delta" => {
                self.grow(CALLS + event.index()?, field("tool_calls"), &mut out)?
            }
            "tool-call-end" => self.stop(CALLS + event.index()?, &mut out)?,
            "citation-start" => {
                if let Some(citation) = event.take_start("citations") {
                    self.cite(std::iter::once(Value::Object(citation)), &mut out)?;
                }
            }
            "message-end" => {
                let delta = event.fields.get("delta").unwrap_or(&Value::Null);
                return self.end(delta, delta.str("error"), out);
            }
            // `citation-end` and `debug`: the classifier passes only the
            // listed tags.
            _ => {}
        }
        Ok(Flow::More)
    }
}

pub(crate) mod document;

#[cfg(test)]
mod tests;
