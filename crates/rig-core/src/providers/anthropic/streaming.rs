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

use crate::completion::{FinishReason, token_sum};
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
    fn item(&self, key: &str) -> Result<&Map<String, Value>, ProviderError> {
        match self.fields.get(key) {
            Some(Value::Object(item)) if item.get("type").is_some_and(Value::is_string) => Ok(item),
            _ => Err(ProviderError::Response(format!(
                "Anthropic `{}` carries no `{key}` with a string `type`",
                self.kind()
            ))),
        }
    }
}

/// Anthropic's usage counters, read leniently.
#[derive(Debug, Clone, Default, PartialEq)]
struct Counts {
    input: Option<u64>,
    output: Option<u64>,
    cache_read: Option<u64>,
    cache_creation: Option<u64>,
    /// The per-TTL breakdown of `cache_creation`, as sent. A malformed one is
    /// kept, so it replaces an earlier one and leaves the writes unpriced.
    cache_creation_split: Option<Value>,
    thinking: Option<u64>,
}

impl Counts {
    fn of(usage: Option<&Value>) -> Self {
        let count = |pointer: &str| usage?.at(pointer)?.as_u64_lenient();
        Self {
            input: count("/input_tokens"),
            output: count("/output_tokens"),
            cache_read: count("/cache_read_input_tokens"),
            cache_creation: count("/cache_creation_input_tokens"),
            cache_creation_split: usage
                .and_then(|usage| usage.get("cache_creation"))
                .filter(|split| !split.is_null())
                .cloned(),
            thinking: count("/output_tokens_details/thinking_tokens"),
        }
    }

    /// Rig's usage: its input is `input_tokens` plus the cache reads and
    /// writes counted beside it, its output `output_tokens` (thinking
    /// included), and its total their sum when both are known; an error
    /// when a sum overflows.
    fn usage(&self) -> Result<crate::completion::Usage, ProviderError> {
        let (read, written) = (
            self.cache_read.unwrap_or(0),
            self.cache_creation.unwrap_or(0),
        );
        let input = self
            .input
            .map(|uncached| token_sum([uncached, read, written]))
            .transpose()?;
        let total = input
            .zip(self.output)
            .map(|(input, output)| token_sum([input, output]))
            .transpose()?;
        Ok(crate::completion::Usage {
            input_tokens: input,
            output_tokens: self.output,
            cached_input_tokens: self.cache_read,
            cache_creation_input_tokens: self.cache_creation,
            reasoning_tokens: self.thinking,
            total_tokens: total,
            tool_use_prompt_tokens: None,
            ..Default::default()
        })
    }

    /// What the cache writes cost at `(input_rate, cache_write_rate)` by their
    /// TTL split: five-minute writes at `cache_write_rate`, one-hour writes at
    /// twice `input_rate`. `None` when the split is absent, does not add up to
    /// the writes, or any required rate is missing, negative, or non-finite.
    /// These are standard API list prices, not subscription charges or a custom
    /// endpoint's invoice.
    fn write_cost(&self, input_rate: f64, cache_write_rate: Option<f64>) -> Option<f64> {
        let written = self.cache_creation.unwrap_or(0);
        if written == 0 {
            return Some(0.0);
        }
        let split = self.cache_creation_split.as_ref()?;
        let short = split.get("ephemeral_5m_input_tokens")?.as_u64()?;
        let long = split.get("ephemeral_1h_input_tokens")?.as_u64()?;
        if short.checked_add(long)? != written {
            return None;
        }
        let short_cost = if short == 0 {
            0.0
        } else {
            let rate = cache_write_rate.filter(|rate| rate.is_finite() && *rate >= 0.0)?;
            short as f64 * rate
        };
        let long_cost = if long == 0 {
            0.0
        } else {
            if !input_rate.is_finite() || input_rate < 0.0 {
                return None;
            }
            long as f64 * input_rate * 2.0
        };
        let total = if (short_cost + long_cost).is_finite() {
            (short_cost + long_cost) / 1_000_000.0
        } else {
            let s = if short == 0 {
                0.0
            } else {
                (short as f64 / 1_000_000.0) * cache_write_rate?
            };
            let l = if long == 0 {
                0.0
            } else {
                (long as f64 / 1_000_000.0) * (input_rate * 2.0)
            };
            s + l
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

/// What an open content block is, for the checks its end makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text,
    Thinking,
    Redacted,
    Call,
    Opaque,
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

    /// Whether `block`, started at an `index` with no block open, is a new
    /// block to take rather than a replay to skip.
    fn takes(&mut self, index: usize, block: &Map<String, Value>) -> bool {
        let previous = self.started.get(&index);
        if self.reconnecting && previous.is_some_and(|previous| previous.contains(block)) {
            self.replayed.insert(index);
            return false;
        }
        self.accept(index, block);
        true
    }

    /// Note `block` as a start taken at `index`, which ends replay context.
    fn accept(&mut self, index: usize, block: &Map<String, Value>) {
        self.replayed.remove(&index);
        self.reconnecting = false;
        self.started.entry(index).or_default().push(block.clone());
    }
}

/// Decodes Messages replies, a whole message or a stream of events.
/// `content_block_stop` states a block complete; a stop reason states every
/// block still open complete, but a call whose input is not yet JSON.
#[derive(Debug)]
pub struct MessagesDecoder {
    /// Each open block's kind and the input JSON streamed to it.
    open: BTreeMap<usize, (Kind, String)>,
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
    start: Counts,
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
            start: Counts::default(),
            message_id: None,
            response_model: None,
            container: None,
        }
    }

    /// Open the content block at `index` as the provider states it.
    fn start(
        &mut self,
        index: usize,
        block: Map<String, Value>,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        if self.open.contains_key(&index) || !self.replays.takes(index, &block) {
            return Ok(());
        }
        let block = Value::Object(block);
        let kind = block.str("type").unwrap_or_default();
        // A leading `fallback` names the model that took over; one after
        // output began is a fallback rig cannot represent (pi's rule).
        if kind == "fallback" {
            if self.opened {
                return Err(ProviderError::Response(
                    "Anthropic performed an unsupported mid-output model fallback".to_owned(),
                ));
            }
            self.open.insert(index, (Kind::Opaque, String::new()));
            return out.open(index, Block::Opaque { replay: false }, block);
        }
        self.opened = true;
        let (opened, kind, text) = match kind {
            "text" => (Block::Text, Kind::Text, block.str("text")),
            "thinking" => (
                Block::Reasoning { redacted: false },
                Kind::Thinking,
                block.str("thinking"),
            ),
            "redacted_thinking" => (Block::Reasoning { redacted: true }, Kind::Redacted, None),
            "tool_use" => {
                self.open.insert(index, (Kind::Call, String::new()));
                let id = block.str("id").unwrap_or_default().to_owned();
                let input = block.get("input").cloned().unwrap_or_default();
                match ToolName::new(block.str("name").unwrap_or_default()) {
                    Ok(name) => {
                        let id = out.call_id(&id);
                        out.open(index, Block::Call { id, name }, block)?;
                    }
                    // A nameless call: the writer drops it with a warning.
                    Err(_) => out.fragment(
                        Some(index),
                        CallFragment {
                            id: Some(&id),
                            ..CallFragment::default()
                        },
                    )?,
                }
                // A whole reply states the input on the block; a stream
                // streams it, and the fragments win.
                return out.announce(index, input);
            }
            _ => (Block::Opaque { replay: true }, Kind::Opaque, None),
        };
        let text = text.unwrap_or_default().to_owned();
        let citations: Vec<WireCitation> = match kind {
            Kind::Text => block
                .arr("citations")
                .iter()
                .filter_map(citation_of)
                .collect(),
            _ => Vec::new(),
        };
        self.open.insert(index, (kind, String::new()));
        out.open(index, opened, block)?;
        for citation in citations {
            out.cite(index, citation);
        }
        out.push(index, &text)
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
        // A gateway that skips `content_block_start` still streams the
        // block's text, so the first delta opens it.
        if !self.replays.started.contains_key(&index) {
            let opened = match kind {
                "text_delta" => Some(json!({"type": "text", "text": ""})),
                "thinking_delta" => Some(json!({"type": "thinking", "thinking": ""})),
                _ => None,
            };
            if let Some(Value::Object(block)) = opened {
                self.start(index, block, out)?;
            }
        }
        match kind {
            "text_delta" => out.push(index, fragment("text")?)?,
            "thinking_delta" => out.push(index, fragment("thinking")?)?,
            "input_json_delta" => {
                let fragment = fragment("partial_json")?;
                let Some((kind @ (Kind::Call | Kind::Opaque), json)) = self.open.get_mut(&index)
                else {
                    return Err(ProviderError::Response(format!(
                        "Anthropic streamed input to content block {index}, which takes none"
                    )));
                };
                json.push_str(fragment);
                if *kind == Kind::Call {
                    out.push(index, fragment)?;
                }
                return Ok(());
            }
            "citations_delta" => {
                let citation = delta.get("citation").cloned().unwrap_or_default();
                let cited = citation_of(&citation);
                out.edit(index, |item| {
                    if let Some(citations) = list(item, "citations") {
                        citations.push(citation);
                    }
                })?;
                if let Some(cited) = cited {
                    out.cite(index, cited);
                }
                return Ok(());
            }
            _ => {}
        }
        // Text and signatures concatenate; `compaction_delta` and kinds
        // rig has never seen land in the item too.
        out.edit(index, |item| {
            crate::operation::completion::merge(item, delta)
        })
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
        let Some((kind, json)) = self.open.remove(&index) else {
            return out.finish(index);
        };
        let streamed = (!json.is_empty()).then(|| crate::json_utils::parse_tool_arguments(&json));
        let unsigned = self.unsigned_thinking;
        let mut complete = true;
        out.edit(index, |item| {
            let input = match streamed {
                Some(Ok(parsed)) => Ok(Some(parsed)),
                Some(Err(_)) => Err(()),
                None => Ok(item.get("input").cloned()),
            };
            let kept = match (kind, input) {
                (Kind::Text, _) => !item.str("text").unwrap_or_default().trim().is_empty(),
                (Kind::Thinking, _) => {
                    unsigned || item.str("signature").is_some_and(|s| !s.is_empty())
                }
                (Kind::Redacted, _) => item.str("data").is_some_and(|data| !data.is_empty()),
                (Kind::Opaque, Ok(None)) => true,
                (Kind::Call | Kind::Opaque, Ok(Some(input @ Value::Object(_)))) => {
                    crate::operation::completion::merge(
                        item,
                        &set_fields([("input", Some(input))]),
                    );
                    true
                }
                (Kind::Call, Ok(None | Some(Value::Null))) => {
                    crate::operation::completion::merge(
                        item,
                        &set_fields([("input", Some(json!({})))]),
                    );
                    true
                }
                (Kind::Call, _) => false,
                (Kind::Opaque, _) => {
                    complete = false;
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
        self.start = Counts::of(message.get("usage"));
        self.message_id = message.str("id").map(str::to_owned);
        self.response_model = message.str("model").map(str::to_owned);
        self.note_container(message.get("container"));
    }

    fn note_container(&mut self, container: Option<&Value>) {
        self.container = container
            .filter(|c| !c.is_null())
            .or(self.container.as_ref())
            .cloned();
    }

    /// End the reply with Anthropic's terminal record. Every block still
    /// open is complete, but a call whose input is not JSON yet, and any
    /// call of a reply the output limit cut, whose `content_block_stop`
    /// never came: the end of the reply closes it unfinished. The container
    /// the reply ran in is a last opaque block.
    fn end(
        &mut self,
        usage: &Counts,
        stop_reason: Option<&str>,
        details: Option<&Value>,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let (reason, error) = stop_reason.map_or((None, None), |reason| finish_of(reason, details));
        let cut = reason.as_ref().is_some_and(FinishReason::truncated_output);
        let open: Vec<usize> = self
            .open
            .iter()
            .filter(|(_, (kind, json))| {
                *kind != Kind::Call
                    || !cut
                        && (json.is_empty()
                            || crate::json_utils::parse_tool_arguments(json)
                                .is_ok_and(|v| v.is_object()))
            })
            .map(|(index, _)| *index)
            .collect();
        for index in open {
            self.stop(index, &mut out)?;
        }
        if let Some(container) = &self.container {
            let index = out.fresh_index();
            let item = json!({ "type": "container", "container": container });
            out.whole(index, Block::Opaque { replay: true }, item, "")?;
        }
        let mut counted = usage.usage()?;
        if self.cache_ttl_pricing {
            counted.cost = out
                .catalog_pricing(self.response_model.as_deref())
                .and_then(|pricing| {
                    pricing.cost_with_resolved_write(&counted, |input_rate, cache_write_rate| {
                        usage.write_cost(input_rate, cache_write_rate)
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
        let usage = self.start.clone();
        self.end(
            &usage,
            message.str("stop_reason"),
            message.get("stop_details"),
            out,
        )
    }

    /// Reports the running counters as the usage so far.
    fn report(&self, out: &mut Out<'_, Completion>) {
        if let Ok(usage) = self.start.usage() {
            out.usage(usage);
        }
    }

    /// A `message_delta`'s counters, falling back to `message_start` for
    /// input/cache counts and to earlier `message_delta` frames for any
    /// counter it omits (including output and thinking).
    fn terminal(&self, usage: Option<&Value>) -> Counts {
        let (terminal, start) = (Counts::of(usage), self.start.clone());
        Counts {
            // Zero-as-missing is a gateway heuristic for the input count
            // only; explicit zeros on output, thinking, and cache counts stand.
            input: terminal.input.filter(|tokens| *tokens > 0).or(start.input),
            output: terminal.output.or(start.output),
            cache_read: terminal.cache_read.or(start.cache_read),
            cache_creation: terminal.cache_creation.or(start.cache_creation),
            cache_creation_split: terminal.cache_creation_split.or(start.cache_creation_split),
            thinking: terminal.thinking.or(start.thinking),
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
                    self.start.output = None;
                    self.start.thinking = None;
                }
            }
            "content_block_start" => {
                let block = event.item("content_block")?.clone();
                self.start(event.index()?, block, &mut out)?;
            }
            "content_block_delta" => {
                let delta = event.item("delta")?;
                self.delta(event.index()?, delta, &mut out)?;
            }
            "content_block_stop" => self.stop(event.index()?, &mut out)?,
            "message_delta" => {
                let delta = event.fields.get("delta");
                self.note_container(delta.and_then(|delta| delta.get("container")));
                // Only a `message_delta` carrying a stop reason is the
                // provider's end; without one its counters update the
                // running ones, as they do the reassembled reply.
                let Some(reason) = delta.and_then(|delta| delta.str("stop_reason")) else {
                    if let Some(usage) = event.fields.get("usage") {
                        self.start = self.terminal(Some(usage));
                        self.report(&mut out);
                    }
                    return Ok(Flow::More);
                };
                let usage = self.terminal(event.fields.get("usage"));
                let details = delta.and_then(|delta| delta.get("stop_details"));
                return self.end(&usage, Some(reason), details, out);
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
