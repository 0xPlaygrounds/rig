//! The Messages reply decoder, for a whole message and for the event stream
//! alike. Each content block becomes one block, in wire order, whose
//! provider item is the block as the provider states it complete, and only
//! when the wire would take that item back.
//!
//! ```
//! use rig_core::providers::anthropic::streaming::MessagesDecoder;
//!
//! use rig_core::providers::anthropic::wire::Quirks;
//!
//! let decoder = MessagesDecoder::new(Quirks::anthropic());
//! # let _ = decoder;
//! ```

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::completion::{FinishReason, Usage, token_sum};
use crate::error::{ProviderError, ResponseFault};
use crate::json_utils::Lenient;
use crate::message::{DocumentRange, Source, SourceLocation};
use crate::operation::{Block, Completion, Finish};
use crate::providers::internal::{chat, object, set_fields, wire};
use crate::wire::document::list;
use crate::wire::{Decoder, Flow, Out, WireCitation, WireEvent, WireFrame};

/// Recognized Messages event tags; any other tag classifies as unknown.
/// `message` is the whole message a unary reply is.
const KNOWN_EVENT_TYPES: &[&str] = &[
    "message",
    "message_start",
    "content_block_start",
    "content_block_delta",
    "content_block_stop",
    "message_delta",
    "message_stop",
    "ping",
    "error",
];

/// One Messages event, or the whole message a unary reply is, as the
/// provider sent it. The decoder reads each field it needs on its own, so
/// an invented field, or a known one of another type, never fails a reply.
#[derive(Debug, Clone, PartialEq)]
pub struct MessagesEvent {
    /// The event as sent.
    pub fields: Value,
    /// The frame's text when it is an `error` event, whose envelope is
    /// reported verbatim.
    raw: Option<String>,
}

impl MessagesEvent {
    fn kind(&self) -> &str {
        self.fields.str("type").unwrap_or_default()
    }

    /// The content block the event addresses.
    fn index(&self) -> Result<usize, ProviderError> {
        chat::wire_index(&self.fields).ok_or_else(|| {
            ProviderError::response(
                ResponseFault::Missing,
                format!("Anthropic `{}` names no block index", self.kind()),
            )
        })
    }

    /// The block or delta under `key`, which must name its `type`.
    fn item(&self, key: &str) -> Result<(usize, &str, &Map<String, Value>), ProviderError> {
        match self.fields.get(key) {
            Some(Value::Object(item)) if let Some(Value::String(kind)) = item.get("type") => {
                Ok((self.index()?, kind, item))
            }
            _ => Err(ProviderError::response(
                ResponseFault::Malformed,
                format!(
                    "Anthropic `{}` carries no `{key}` with a string `type`",
                    self.kind()
                ),
            )),
        }
    }
}

/// A gateway can omit the start of a text or thinking block.
fn implicit_block(kind: &str) -> Option<Map<String, Value>> {
    let key = match kind {
        "text_delta" => "text",
        "thinking_delta" => "thinking",
        _ => return None,
    };
    Some(set_fields([
        ("type", Some(Value::from(key))),
        (key, Some(Value::String(String::new()))),
    ]))
}

/// Merge the same delta into the replay item and the raw document.
fn merge_delta(item: &mut Value, kind: &str, delta: &Map<String, Value>) {
    if kind == "citations_delta" {
        if let Some(citations) = list(item, "citations") {
            citations.push(delta.get("citation").cloned().unwrap_or_default());
        }
    } else {
        crate::operation::completion::merge(item, delta);
    }
}

/// Anthropic's usage counters, read leniently.
#[derive(Debug, Clone, Default, PartialEq)]
struct Counts {
    /// As reported: input excludes cache reads and writes until `usage`.
    reported: Usage,
    /// Five-minute and one-hour writes, when the latest split is valid.
    split: Option<(u64, u64)>,
}

impl Counts {
    /// Delta counters replace earlier readings. Only the input count uses
    /// zero as a gateway's placeholder for the start value.
    fn update(&mut self, usage: &Value, initial: bool) {
        if let Some(input) = usage.u64("input_tokens").filter(|n| initial || *n != 0) {
            self.reported.input_tokens = Some(input);
        }
        let reported = &mut self.reported;
        reported.output_tokens = usage.u64("output_tokens").or(reported.output_tokens);
        reported.cached_input_tokens = usage
            .u64("cache_read_input_tokens")
            .or(reported.cached_input_tokens);
        reported.cache_creation_input_tokens = usage
            .u64("cache_creation_input_tokens")
            .or(reported.cache_creation_input_tokens);
        reported.reasoning_tokens = usage
            .get("output_tokens_details")
            .and_then(|details| details.u64("thinking_tokens"))
            .or(reported.reasoning_tokens);
        // A malformed split supersedes earlier readings, leaving writes unpriced.
        if let Some(split) = usage.get("cache_creation").filter(|split| !split.is_null()) {
            let tokens = |key: &str| split.get(key)?.as_u64();
            self.split =
                tokens("ephemeral_5m_input_tokens").zip(tokens("ephemeral_1h_input_tokens"));
        }
    }

    /// Input includes cache reads and writes. Only report a total when
    /// both input and output are known. Overflow fails the reply.
    fn usage(&self) -> Result<Usage, ProviderError> {
        let mut usage = self.reported;
        if let Some(uncached) = usage.input_tokens {
            usage.input_tokens = Some(token_sum([
                uncached,
                usage.cached_input_tokens.unwrap_or(0),
                usage.cache_creation_input_tokens.unwrap_or(0),
            ])?);
        }
        chat::with_total(usage)
    }

    /// What the cache writes cost at `(input_rate, cache_write_rate)` by their
    /// TTL split: five-minute writes at `cache_write_rate`, one-hour writes at
    /// twice `input_rate`. `None` when the split is absent, does not add up to
    /// the writes, or any required rate is missing, negative, or non-finite.
    /// These are standard API list prices, not subscription charges or a custom
    /// endpoint's invoice.
    fn write_cost(&self, input_rate: f64, cache_write_rate: Option<f64>) -> Option<f64> {
        let written = self.reported.cache_creation_input_tokens.unwrap_or(0);
        if written == 0 {
            return Some(0.0);
        }
        let (short, long) = self.split?;
        if short.checked_add(long)? != written {
            return None;
        }
        // A missing rate matters only for a nonzero bucket.
        let rate = |tokens, rate: Option<f64>| match tokens {
            0 => Some(0.0),
            _ => rate.filter(|rate| rate.is_finite() && *rate >= 0.0),
        };
        let short_rate = rate(short, cache_write_rate)?;
        let long_rate = rate(long, Some(input_rate))?;
        let subtotal = short as f64 * short_rate + long as f64 * long_rate * 2.0;
        let total = if subtotal.is_finite() {
            subtotal / 1_000_000.0
        } else {
            (short as f64 / 1_000_000.0) * short_rate
                + (long as f64 / 1_000_000.0) * (long_rate * 2.0)
        };
        (total.is_finite() && total >= 0.0).then_some(total)
    }
}

/// How a Messages `stop_reason` ends the turn, and the error a refusal
/// reports. A reason Anthropic does not document is
/// [`FinishReason::Other`], which fails the turn.
fn finish_of(reason: &str, details: Option<&Value>) -> (Option<FinishReason>, Option<String>) {
    let reason = match reason {
        // `pause_turn` is a server-tool loop that stopped at its limit: the
        // turn is replayed as it is to resume it (pi's rule).
        "end_turn" | "stop_sequence" | "pause_turn" => FinishReason::Stop,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        // A refusal fails the turn with its explanation (pi's rule).
        "refusal" => {
            let explanation = details
                .and_then(|details| details.str("explanation"))
                .filter(|explanation| !explanation.is_empty())
                .unwrap_or("The model refused to complete the request");
            return (
                Some(FinishReason::ContentFilter),
                Some(explanation.to_owned()),
            );
        }
        other => FinishReason::Other(other.to_owned()),
    };
    (Some(reason), None)
}

/// One Messages citation as a whole-block [`WireCitation`]: Anthropic
/// cites each text block as a whole. A location kind rig does not know, or
/// one without the field that names its source, is `None` and stays only in
/// the block's native item, as does `encrypted_index`. Document ranges end
/// exclusive, pages count from 1, characters and blocks from 0.
fn citation_of(citation: &Value) -> Option<WireCitation> {
    let number = |key: &str| citation.u64(key).and_then(|n| u32::try_from(n).ok());
    let range = |start: &str, end: &str| Some(number(start)?..number(end)?);
    let document = |within| SourceLocation::Document {
        index: number("document_index"),
        id: citation.str("file_id").map(str::to_owned),
        within,
    };
    let location = match citation.str("type")? {
        "char_location" => document(
            citation
                .u64("start_char_index")
                .zip(citation.u64("end_char_index"))
                .map(|(start, end)| DocumentRange::Chars(start..end)),
        ),
        "page_location" => {
            document(range("start_page_number", "end_page_number").map(DocumentRange::Pages))
        }
        "content_block_location" => {
            document(range("start_block_index", "end_block_index").map(DocumentRange::Blocks))
        }
        "search_result_location" => SourceLocation::SearchResult {
            index: number("search_result_index")?,
            source: citation.str("source")?.to_owned(),
            blocks: range("start_block_index", "end_block_index"),
        },
        "web_search_result_location" => SourceLocation::Url {
            url: citation.str("url")?.to_owned(),
        },
        _ => return None,
    };
    let mut source = Source::new(location);
    source.title = citation
        .str("document_title")
        .or_else(|| citation.str("title"))
        .map(str::to_owned);
    source.cited_text = citation.str("cited_text").map(str::to_owned);
    Some(WireCitation::new(None, vec![source]))
}

/// Only tool calls and opaque provider blocks accept streamed input.
#[derive(Debug)]
enum Open {
    Content,
    Call(String),
    Opaque(String),
}

/// A streamed input replaces the initial value. Only client tools default
/// a missing or null input to an empty object.
fn settle_input(item: &mut Value, json: &str, call: bool) -> bool {
    let input = if json.is_empty() {
        match item.get("input") {
            None if !call => return true,
            None | Some(Value::Null) if call => json!({}),
            input => return input.is_some_and(Value::is_object),
        }
    } else {
        match crate::json_utils::parse_tool_arguments(json) {
            Ok(input @ Value::Object(_)) => input,
            Ok(Value::Null) if call => json!({}),
            _ => return false,
        }
    };
    // A nameless client call has no item and the writer drops it.
    if let Value::Object(block) = item {
        block.insert("input".to_owned(), input);
    }
    true
}

/// What a reconnecting gateway replays of a reply under way, tracked alike
/// by the decoder and the reassembler. Only a repeated envelope establishes
/// replay context; a start equal to one already taken at its index is then
/// a replay, skipped with its deltas until its stop.
#[derive(Debug, Default)]
struct Replays {
    /// Every accepted start at each wire index. Complete starts are compared
    /// because a gateway may reuse both wire indexes and tool ids.
    started: BTreeMap<usize, Vec<Map<String, Value>>>,
    reconnecting: bool,
    /// Closed blocks a reconnecting gateway is replaying.
    replayed: BTreeSet<usize>,
    message_started: bool,
}

impl Replays {
    /// Note a `message_start` that has a message body. Whether it is the
    /// first, the envelope that owns the reply metadata.
    fn message_start(&mut self) -> bool {
        self.reconnecting |= self.message_started;
        !std::mem::replace(&mut self.message_started, true)
    }

    /// Only a closed index can be replayed after a reconnect.
    fn start(&mut self, index: usize, block: &Map<String, Value>, closed: bool) -> bool {
        let starts = self.started.entry(index).or_default();
        if closed && self.reconnecting && starts.contains(block) {
            self.replayed.insert(index);
            return false;
        }
        self.replayed.remove(&index);
        self.reconnecting = false;
        starts.push(block.clone());
        true
    }
}

/// Decodes Messages replies, a whole message or a stream of events.
/// `content_block_stop` states a block complete; a stop reason states every
/// block still open complete, but a call whose input is not yet JSON.
#[derive(Debug)]
pub struct MessagesDecoder {
    /// Each open block's kind and the input JSON streamed to it.
    open: BTreeMap<usize, Open>,
    replays: Replays,
    /// Whether a block other than a leading `fallback` marker opened.
    opened: bool,
    /// Whether the dialect takes thinking back without a signature.
    unsigned_thinking: bool,
    /// Whether the dialect prices cache writes by their TTL split
    /// ([`Quirks::cache_ttl_pricing`](super::wire::Quirks::cache_ttl_pricing)).
    cache_ttl_pricing: bool,
    /// The counters `message_start` and each later `message_delta` before the
    /// last reported, for a terminal `message_delta` that does not repeat them.
    counts: Counts,
    message_id: Option<String>,
    response_model: Option<String>,
    container: Option<Value>,
}

impl MessagesDecoder {
    /// A fresh decoder for one reply on a dialect with `quirks`.
    pub fn new(quirks: super::wire::Quirks) -> Self {
        Self {
            open: BTreeMap::new(),
            replays: Replays::default(),
            opened: false,
            unsigned_thinking: quirks.unsigned_thinking,
            cache_ttl_pricing: quirks.cache_ttl_pricing,
            counts: Counts::default(),
            message_id: None,
            response_model: None,
            container: None,
        }
    }

    /// Open the content block at `index` as the provider states it.
    fn start(
        &mut self,
        index: usize,
        fields: Map<String, Value>,
        whole: bool,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        // No later envelope can replay a whole message. A reconnect already
        // under way can still replay a block that preceded the message.
        if self.open.contains_key(&index) {
            return Ok(());
        }
        if whole && !self.replays.reconnecting {
            self.replays.replayed.remove(&index);
        } else if !self.replays.start(index, &fields, true) {
            return Ok(());
        }
        let item = Value::Object(fields);
        let kind = item.str("type").unwrap_or_default();
        // A leading `fallback` names the model that took over; one after
        // output began is a fallback rig cannot represent (pi's rule).
        if kind == "fallback" && self.opened {
            return Err(ProviderError::response(
                ResponseFault::OutOfOrder,
                "Anthropic performed an unsupported mid-output model fallback",
            ));
        }
        self.opened |= kind != "fallback";
        let opened = match kind {
            "text" => Block::Text,
            "thinking" | "redacted_thinking" => Block::Reasoning {
                redacted: kind == "redacted_thinking",
            },
            "tool_use" => {
                self.open.insert(index, Open::Call(String::new()));
                let input = item.get("input").cloned().unwrap_or_default();
                chat::open_call(out, index, item, |item| item.str("name"))?;
                // A whole reply states the input on the block; a stream
                // streams it, and the fragments win.
                return out.announce(index, input);
            }
            _ => {
                self.open.insert(index, Open::Opaque(String::new()));
                let replay = kind != "fallback";
                return out.open(index, Block::Opaque { replay }, item);
            }
        };
        self.open.insert(index, Open::Content);
        out.open(index, opened, Value::Null)?;
        if kind == "text" {
            for citation in item.arr("citations").iter().filter_map(citation_of) {
                out.cite(index, citation);
            }
        }
        if kind != "redacted_thinking"
            && let Some(text) = item.str(kind)
        {
            out.push(index, text)?;
        }
        out.edit(index, |slot| *slot = item)
    }

    /// Apply a delta to the open block at `index`: text and reasoning grow
    /// both the block and its item, input JSON is assembled, a citation is
    /// appended to the item and cited, and any other delta merges into the
    /// item by key.
    fn delta(
        &mut self,
        index: usize,
        kind: &str,
        delta: &Map<String, Value>,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        if self.replays.replayed.contains(&index) {
            return Ok(());
        }
        // The fragment a block is built from must be text.
        let fragment = |key: &str| {
            delta.get(key).and_then(Value::as_str).ok_or_else(|| {
                ProviderError::response(
                    ResponseFault::Malformed,
                    format!("Anthropic `{kind}` carries no string `{key}`"),
                )
            })
        };
        if !self.replays.started.contains_key(&index)
            && let Some(block) = implicit_block(kind)
        {
            self.start(index, block, false, out)?;
        }
        match kind {
            "text_delta" => out.push(index, fragment("text")?)?,
            "thinking_delta" => out.push(index, fragment("thinking")?)?,
            "input_json_delta" => {
                let fragment = fragment("partial_json")?;
                match self.open.get_mut(&index) {
                    Some(Open::Call(json)) => {
                        json.push_str(fragment);
                        out.push(index, fragment)?;
                    }
                    Some(Open::Opaque(json)) => json.push_str(fragment),
                    _ => {
                        return Err(ProviderError::response(
                            ResponseFault::OutOfOrder,
                            format!(
                                "Anthropic streamed input to content block {index}, which takes none"
                            ),
                        ));
                    }
                }
                return Ok(());
            }
            _ => {}
        }
        out.edit(index, |item| merge_delta(item, kind, delta))?;
        if kind == "citations_delta"
            && let Some(cited) = delta.get("citation").and_then(citation_of)
        {
            out.cite(index, cited);
        }
        Ok(())
    }

    /// End the block at `index` as stated complete. Its item becomes the
    /// block's native only when the wire takes it back: text that is not
    /// blank, thinking with its signature (unless the dialect takes it
    /// unsigned), redacted thinking with its data, and a call with an
    /// object `input`, set from what streamed. A hosted item whose input is
    /// not an object never completed.
    fn stop(&mut self, index: usize, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        if self.replays.replayed.remove(&index) {
            return Ok(());
        }
        let Some(open) = self.open.remove(&index) else {
            return out.finish(index);
        };
        self.settle(index, open, out)
    }

    fn settle(
        &self,
        index: usize,
        open: Open,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let mut complete = true;
        out.edit(index, |item| {
            let kept = match &open {
                Open::Content => match item.str("type") {
                    Some("text") => item.str("text").is_some_and(|s| !s.trim().is_empty()),
                    Some("thinking") => {
                        self.unsigned_thinking
                            || item.str("signature").is_some_and(|s| !s.is_empty())
                    }
                    _ => item.str("data").is_some_and(|s| !s.is_empty()),
                },
                Open::Call(json) => settle_input(item, json, true),
                Open::Opaque(json) => {
                    complete = settle_input(item, json, false);
                    true
                }
            };
            if !kept {
                *item = Value::Null;
            }
        })?;
        if complete {
            out.finish(index)
        } else {
            out.close(index)
        }
    }

    /// Note the metadata a whole message or `message_start` states.
    fn metadata(&mut self, message: &mut Value) {
        self.counts = Counts::default();
        if let Some(usage) = message.get("usage") {
            self.counts.update(usage, true);
        }
        self.message_id = chat::take_string(message, "id");
        self.response_model = chat::take_string(message, "model");
        self.note_container(message);
    }

    fn note_container(&mut self, message: &mut Value) {
        if let Some(container) = message
            .get_mut("container")
            .filter(|value| !value.is_null())
        {
            self.container = Some(container.take());
        }
    }

    /// End the reply with Anthropic's terminal record. Every block still
    /// open is complete, but a call whose input is not JSON yet, and any
    /// call of a reply the output limit cut, whose `content_block_stop`
    /// never came: the end of the reply closes it unfinished. The container
    /// the reply ran in is a last opaque block.
    fn end(
        &mut self,
        stop_reason: Option<&str>,
        details: Option<&Value>,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let (reason, error) = stop_reason.map_or((None, None), |reason| finish_of(reason, details));
        let cut = reason.as_ref().is_some_and(FinishReason::truncated_output);
        for (index, block) in std::mem::take(&mut self.open) {
            if let Open::Call(json) = &block
                && (cut || !crate::json_utils::is_whole_object(json))
            {
                continue;
            }
            self.settle(index, block, &mut out)?;
        }
        if let Some(container) = self.container.take() {
            let index = out.fresh_index();
            let item = object! { "type": "container", "container": container };
            out.whole(index, Block::Opaque { replay: true }, item, "")?;
        }
        let mut counted = self.counts.usage()?;
        if self.cache_ttl_pricing {
            counted.cost = out
                .catalog_pricing(self.response_model.as_deref())
                .and_then(|pricing| {
                    pricing.cost_with_resolved_write(&counted, |input_rate, cache_write_rate| {
                        self.counts.write_cost(input_rate, cache_write_rate)
                    })
                });
        }
        Ok(out.end(Finish {
            usage: counted,
            reason,
            response_id: self.message_id.take(),
            model: self.response_model.take(),
            error,
        }))
    }

    /// A whole message, written block by block through the calls a stream
    /// makes, then ended. Empty content is a turn like any other, as it is
    /// streamed (pi's rule): the stop reason decides how it ends.
    fn whole(
        &mut self,
        mut message: Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        self.metadata(&mut message);
        for (index, block) in chat::take_array(&mut message, "content").enumerate() {
            let block = match block {
                Value::Object(block) if block.get("type").is_some_and(Value::is_string) => block,
                _ => {
                    return Err(ProviderError::response(
                        ResponseFault::Malformed,
                        format!("Anthropic content block {index} has no string `type`"),
                    ));
                }
            };
            self.start(index, block, true, &mut out)?;
            self.stop(index, &mut out)?;
        }
        self.end(message.str("stop_reason"), message.get("stop_details"), out)
    }

    /// Reports the running counters as the usage so far.
    fn report(&self, out: &mut Out<'_, Completion>) {
        if let Ok(usage) = self.counts.usage() {
            out.usage(usage);
        }
    }
}

impl Decoder<Completion> for MessagesDecoder {
    type Event = MessagesEvent;

    fn classify(&self, frame: WireFrame) -> WireEvent<MessagesEvent> {
        let data = frame.as_str();
        wire::classify_tagged_value(&data, "type", |tag| KNOWN_EVENT_TYPES.contains(&tag), 4).map(
            |fields| {
                // The one event whose payload leaves this crate as bytes rather
                // than as decoded fields, so it is captured where the frame is
                // still in hand.
                let raw = (fields.str("type") == Some("error")).then(|| data.to_string());
                MessagesEvent { fields, raw }
            },
        )
    }

    fn decode(
        &mut self,
        mut event: MessagesEvent,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        match event.kind() {
            "message" => return self.whole(event.fields, out),
            // A `message_start` without a message body (a Bedrock-compatible
            // gateway sends one) is a no-op.
            "message_start" => {
                if let Some(message) = event.fields.get_mut("message").filter(|m| m.is_object())
                    && self.replays.message_start()
                {
                    self.metadata(message);
                    self.report(&mut out);
                    // `message_start` carries placeholder output/thinking
                    // counts (often 0 or 1); only later `message_delta`
                    // frames report real output/thinking totals.
                    self.counts.reported.output_tokens = None;
                    self.counts.reported.reasoning_tokens = None;
                }
            }
            "content_block_start" => {
                let (index, ..) = event.item("content_block")?;
                if let Some(Value::Object(block)) = event.fields.get_mut("content_block") {
                    self.start(index, std::mem::take(block), false, &mut out)?;
                }
            }
            "content_block_delta" => {
                let (index, kind, delta) = event.item("delta")?;
                self.delta(index, kind, delta, &mut out)?;
            }
            "content_block_stop" => self.stop(event.index()?, &mut out)?,
            "message_delta" => {
                let usage = event.fields.get("usage");
                if let Some(usage) = usage {
                    self.counts.update(usage, false);
                }
                let reported = usage.is_some();
                if let Some(delta) = event.fields.get_mut("delta") {
                    self.note_container(delta);
                    if let Some(reason) = delta.str("stop_reason") {
                        return self.end(Some(reason), delta.get("stop_details"), out);
                    }
                }
                if reported {
                    self.report(&mut out);
                }
            }
            // Preserve the complete error envelope rather than re-encode
            // modeled fields.
            "error" => {
                return Err(ProviderError::from_provider_body(
                    event.raw.unwrap_or_default(),
                ));
            }
            // `message_stop`, `ping`, and nothing else: the classifier
            // passes only the listed tags.
            _ => {}
        }
        Ok(Flow::More)
    }
}

pub(crate) mod document;

/// The document a Messages reply reassembles into.
pub use document::Message as MessagesDocument;

#[cfg(test)]
mod tests;
