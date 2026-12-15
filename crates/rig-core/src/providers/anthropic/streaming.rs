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
use crate::error::ProviderError;
use crate::json_utils::Lenient;
use crate::message::{DocumentRange, Source, SourceLocation, ToolName};
use crate::operation::{Block, CallFragment, Completion, Finish};
use crate::providers::internal::set_fields;
use crate::providers::internal::wire;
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
        self.fields
            .u64("index")
            .and_then(|index| usize::try_from(index).ok())
            .ok_or_else(|| {
                ProviderError::Response(format!("Anthropic `{}` names no block index", self.kind()))
            })
    }

    /// The block or delta under `key`, which must name its `type`.
    fn item(&self, key: &str) -> Result<(usize, &Map<String, Value>), ProviderError> {
        match self.fields.get(key) {
            Some(Value::Object(item)) if item.get("type").is_some_and(Value::is_string) => {
                Ok((self.index()?, item))
            }
            _ => Err(ProviderError::Response(format!(
                "Anthropic `{}` carries no `{key}` with a string `type`",
                self.kind()
            ))),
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
    uncached: Option<u64>,
    /// The counters the provider reports directly, without the two sums.
    reported: Usage,
    /// Five-minute and one-hour writes, when the latest split is valid.
    split: Option<(u64, u64)>,
}

impl Counts {
    /// Delta counters replace earlier readings. Only the input count uses
    /// zero as a gateway's placeholder for the start value.
    fn update(&mut self, usage: &Value, initial: bool) {
        let count = |pointer: &str| usage.at(pointer)?.as_u64_lenient();
        if let Some(input) = count("/input_tokens").filter(|n| initial || *n != 0) {
            self.uncached = Some(input);
        }
        let reported = &mut self.reported;
        reported.output_tokens = count("/output_tokens").or(reported.output_tokens);
        reported.cached_input_tokens =
            count("/cache_read_input_tokens").or(reported.cached_input_tokens);
        reported.cache_creation_input_tokens =
            count("/cache_creation_input_tokens").or(reported.cache_creation_input_tokens);
        reported.reasoning_tokens =
            count("/output_tokens_details/thinking_tokens").or(reported.reasoning_tokens);
        // A malformed split supersedes earlier readings, leaving writes unpriced.
        if let Some(split) = usage.at("/cache_creation") {
            let tokens = |key: &str| split.get(key)?.as_u64();
            self.split =
                tokens("ephemeral_5m_input_tokens").zip(tokens("ephemeral_1h_input_tokens"));
        }
    }

    /// Input includes cache reads and writes. Only report a total when
    /// both input and output are known. Overflow fails the reply.
    fn usage(&self) -> Result<Usage, ProviderError> {
        let mut usage = self.reported;
        if let Some(uncached) = self.uncached {
            let input = token_sum([
                uncached,
                usage.cached_input_tokens.unwrap_or(0),
                usage.cache_creation_input_tokens.unwrap_or(0),
            ])?;
            usage.input_tokens = Some(input);
            if let Some(output) = usage.output_tokens {
                usage.total_tokens = Some(token_sum([input, output])?);
            }
        }
        Ok(usage)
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
    if let Some(title) = citation
        .str("document_title")
        .or_else(|| citation.str("title"))
    {
        source = source.title(title);
    }
    if let Some(cited) = citation.str("cited_text") {
        source = source.cited_text(cited);
    }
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
    if !json.is_empty() {
        match crate::json_utils::parse_tool_arguments(json) {
            Ok(input @ Value::Object(_)) => {
                crate::operation::completion::merge(item, &set_fields([("input", Some(input))]));
                return true;
            }
            Ok(Value::Null) if call => {}
            _ => return false,
        }
    } else {
        match item.get("input") {
            None if !call => return true,
            None | Some(Value::Null) if call => {}
            input => return input.is_some_and(Value::is_object),
        }
    }
    crate::operation::completion::merge(item, &set_fields([("input", Some(json!({})))]));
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
    started: BTreeMap<usize, Vec<Value>>,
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

    /// Record a new start, returning its stored fields. Only a closed
    /// index can be replayed after a reconnect.
    fn start(&mut self, index: usize, block: &Map<String, Value>, closed: bool) -> Option<&Value> {
        let starts = self.started.entry(index).or_default();
        if closed
            && self.reconnecting
            && starts.iter().any(|start| start.as_object() == Some(block))
        {
            self.replayed.insert(index);
            return None;
        }
        self.replayed.remove(&index);
        self.reconnecting = false;
        starts.push(Value::Object(block.clone()));
        starts.last()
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
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        if self.open.contains_key(&index) {
            return Ok(());
        }
        let Some(block) = self.replays.start(index, &fields, true) else {
            return Ok(());
        };
        let item = Value::Object(fields);
        let kind = block.str("type").unwrap_or_default();
        // A leading `fallback` names the model that took over; one after
        // output began is a fallback rig cannot represent (pi's rule).
        if kind == "fallback" && self.opened {
            return Err(ProviderError::Response(
                "Anthropic performed an unsupported mid-output model fallback".to_owned(),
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
                let id = block.str("id").unwrap_or_default();
                let input = block.get("input").cloned().unwrap_or_default();
                match ToolName::new(block.str("name").unwrap_or_default()) {
                    Ok(name) => {
                        let id = out.call_id(id);
                        out.open(index, Block::Call { id, name }, item)?;
                    }
                    // A nameless call: the writer drops it with a warning.
                    Err(_) => out.fragment(
                        Some(index),
                        CallFragment {
                            id: Some(id),
                            ..CallFragment::default()
                        },
                    )?,
                }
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
        out.open(index, opened, item)?;
        if kind == "text" {
            for citation in block.arr("citations").iter().filter_map(citation_of) {
                out.cite(index, citation);
            }
        }
        if kind != "redacted_thinking"
            && let Some(text) = block.str(kind)
        {
            out.push(index, text)?;
        }
        Ok(())
    }

    /// Apply a delta to the open block at `index`: text and reasoning grow
    /// both the block and its item, input JSON is assembled, a citation is
    /// appended to the item and cited, and any other delta merges into the
    /// item by key.
    fn delta(
        &mut self,
        index: usize,
        delta: &Map<String, Value>,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        if self.replays.replayed.contains(&index) {
            return Ok(());
        }
        let kind = delta
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        // The fragment a block is built from must be text.
        let fragment = |key: &str| {
            delta.get(key).and_then(Value::as_str).ok_or_else(|| {
                ProviderError::Response(format!("Anthropic `{kind}` carries no string `{key}`"))
            })
        };
        if !self.replays.started.contains_key(&index)
            && let Some(block) = implicit_block(kind)
        {
            self.start(index, block, out)?;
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
                        return Err(ProviderError::Response(format!(
                            "Anthropic streamed input to content block {index}, which takes none"
                        )));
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
    fn metadata(&mut self, message: &Value) {
        self.counts = Counts::default();
        if let Some(usage) = message.get("usage") {
            self.counts.update(usage, true);
        }
        self.message_id = message.str("id").map(str::to_owned);
        self.response_model = message.str("model").map(str::to_owned);
        self.note_container(message.get("container"));
    }

    fn note_container(&mut self, container: Option<&Value>) {
        if let Some(container) = container.filter(|value| !value.is_null()) {
            self.container = Some(container.clone());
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
        let open: Vec<_> = self
            .open
            .iter()
            .filter_map(|(&index, block)| match block {
                Open::Call(json) if cut || !crate::json_utils::is_whole_object(json) => None,
                _ => Some(index),
            })
            .collect();
        for index in open {
            self.stop(index, &mut out)?;
        }
        if let Some(container) = &self.container {
            let index = out.fresh_index();
            let item = json!({ "type": "container", "container": container });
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
            response_id: self.message_id.clone(),
            model: self.response_model.clone(),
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
        self.metadata(&message);
        let content = match message.get_mut("content").map(Value::take) {
            Some(Value::Array(content)) => content,
            _ => Vec::new(),
        };
        for (index, block) in content.into_iter().enumerate() {
            let block = match block {
                Value::Object(block) if block.get("type").is_some_and(Value::is_string) => block,
                _ => {
                    return Err(ProviderError::Response(format!(
                        "Anthropic content block {index} has no string `type`"
                    )));
                }
            };
            self.start(index, block, &mut out)?;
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
        event: MessagesEvent,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        match event.kind() {
            "message" => return self.whole(event.fields, out),
            // A `message_start` without a message body (a Bedrock-compatible
            // gateway sends one) is a no-op.
            "message_start" => {
                if let Some(message) = event.fields.get("message").filter(|m| m.is_object())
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
                let (index, block) = event.item("content_block")?;
                self.start(index, block.clone(), &mut out)?;
            }
            "content_block_delta" => {
                let (index, delta) = event.item("delta")?;
                self.delta(index, delta, &mut out)?;
            }
            "content_block_stop" => self.stop(event.index()?, &mut out)?,
            "message_delta" => {
                let delta = event.fields.get("delta");
                self.note_container(delta.and_then(|delta| delta.get("container")));
                let usage = event.fields.get("usage");
                if let Some(usage) = usage {
                    self.counts.update(usage, false);
                }
                if let Some(reason) = delta.and_then(|delta| delta.str("stop_reason")) {
                    let details = delta.and_then(|delta| delta.get("stop_details"));
                    return self.end(Some(reason), details, out);
                }
                if usage.is_some() {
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
