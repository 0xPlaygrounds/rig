//! Responses frame classification and event decoding: one block per output
//! item, in the order the items arrive, each holding the item as the
//! provider stated it complete.
//!
//! Frames are read as JSON and classified by their `type` alone, and every
//! field is read leniently, so a gateway that omits or retypes a field no
//! block or finish needs never fails a reply.
//!
//! ```
//! use rig_core::providers::openai::responses_api::streaming::ResponsesDecoder;
//! let decoder = ResponsesDecoder::new();
//! # let _ = decoder;
//! ```

use std::borrow::Cow;
use std::collections::HashMap;

use serde_json::{Value, json};

use crate::completion::{FinishReason, Usage};
use crate::error::ProviderError;
use crate::json_utils::Lenient;
use crate::message::{Source, SourceLocation};
use crate::operation::{Block, CallFragment, Completion, Finish};
use crate::providers::internal::wire;
use crate::providers::openai::wire::chat::reported;
use crate::wire::{Decoder, Flow, Out, WireCitation, WireEvent, WireFrame};

/// Whether `kind` is a Responses event type this decoder reads. A frame of
/// any other type passes through as unknown. `keepalive` is ChatGPT's idle
/// heartbeat, read and skipped.
fn is_known_responses_event_type(kind: &str) -> bool {
    if matches!(kind, "error" | "keepalive") || is_lifecycle_event(kind) {
        return true;
    }
    let Some(event) = kind.strip_prefix("response.") else {
        return false;
    };
    match event.split_once('.') {
        Some(("output_item" | "content_part" | "reasoning_summary_part", "added" | "done")) => true,
        Some((field, "delta" | "done")) => delta_field(field).is_some(),
        _ => false,
    }
}

/// Whether `kind` is a response lifecycle event, which carries the response
/// object under `response`.
pub(crate) fn is_lifecycle_event(kind: &str) -> bool {
    matches!(
        kind,
        "response.created" | "response.queued" | "response.in_progress"
    ) || terminal_status(kind, None).is_some()
}

/// The status a terminal lifecycle event of `kind` gives its response, whose
/// body `stated`: `response.incomplete` and `response.failed` name theirs,
/// and `response.completed` keeps a terminal `incomplete`, `failed` or
/// `cancelled` its body states and is otherwise `completed`.
pub(in crate::providers::openai) fn terminal_status(
    kind: &str,
    stated: Option<&str>,
) -> Option<&'static str> {
    match kind {
        "response.completed" => match stated {
            Some("incomplete") => Some("incomplete"),
            Some("failed") => Some("failed"),
            Some("cancelled") => Some("cancelled"),
            _ => Some("completed"),
        },
        "response.incomplete" => Some("incomplete"),
        "response.failed" => Some("failed"),
        _ => None,
    }
}

/// Normalize a lifecycle body for both decoding and recording. Return whether
/// this is the final document. The public socket event keeps the stated body.
fn normalize(kind: &str, response: &mut Value) -> bool {
    let Some(status) = terminal_status(kind, response.str("status")) else {
        return false;
    };
    if let Some(fields) = response.as_object_mut() {
        fields.insert("status".to_owned(), Value::from(status));
    }
    true
}

/// A classified Responses payload.
#[derive(Debug)]
pub enum ResponsesEvent {
    /// A stream event of a known `type`, as the provider sent it.
    Frame {
        /// The event's `type`.
        kind: String,
        /// The event.
        frame: Value,
        /// The payload of a `response.failed` event, verbatim, for the
        /// error the failed reply reports; `None` for every other event.
        raw: Option<String>,
    },
    /// The unary reply: the response object itself, which carries no `type`
    /// because it is not an event.
    Whole(Value),
    /// The provider's error, as the stream's `error` event or a success
    /// body holding an error envelope instead of a response.
    Failure(String),
    /// The `[DONE]` sentinel. The provider's end is `response.completed`.
    Sentinel,
}

/// The keys a response object, or the error envelope a success body can
/// hold instead, always has one of.
const WHOLE_BODY_MARKERS: &[&str] = &["object", "output", "status", "id", "error"];

/// A socket `response.done` already holds parsed JSON. Keep the ordinary
/// classifier's diagnostics for unmarked bodies and nested event tags.
pub(super) fn done_body(body: &Value) -> WireEvent<ResponsesEvent> {
    if body.get("type").is_some() || !WHOLE_BODY_MARKERS.iter().any(|key| body.get(key).is_some()) {
        return classify_responses_payload(&body.to_string());
    }
    WireEvent::Known(response_event(body.clone(), || body.to_string()))
}

/// An error event or an untagged error envelope instead of a response.
pub(in crate::providers::openai) fn is_response_error(body: &Value) -> bool {
    match body.str("type") {
        Some(kind) => kind == "error",
        None => {
            body.get("error").is_some_and(|error| !error.is_null())
                && body.get("output").is_none()
                && body.get("status").is_none()
        }
    }
}

/// Classify one payload by its `type`; a payload without one is the unary
/// response object or an error envelope.
pub fn classify_responses_payload(data: &str) -> WireEvent<ResponsesEvent> {
    if data.trim() == "[DONE]" {
        return WireEvent::Known(ResponsesEvent::Sentinel);
    }
    classify_response_frame(data, false).map(|frame| response_event(frame, || data.to_owned()))
}

/// Classify the JSON frame before projecting errors to their verbatim payload.
/// Socket frames always carry a tag and also recognize `response.done`.
pub(in crate::providers::openai) fn classify_response_frame(
    data: &str,
    socket: bool,
) -> WireEvent<Value> {
    wire::classify_tagged_or_markers_value(
        data,
        "type",
        |kind| (socket && kind == "response.done") || is_known_responses_event_type(kind),
        if socket { &[] } else { WHOLE_BODY_MARKERS },
        true,
        8,
    )
}

pub(super) fn classify_socket_payload(data: &str) -> WireEvent<ResponsesEvent> {
    classify_response_frame(data, true).map(|frame| response_event(frame, || data.to_owned()))
}

fn response_event(frame: Value, raw: impl FnOnce() -> String) -> ResponsesEvent {
    if is_response_error(&frame) {
        return ResponsesEvent::Failure(raw());
    }
    match frame.str("type") {
        Some(kind) => ResponsesEvent::Frame {
            raw: (kind == "response.failed").then(raw),
            kind: kind.to_owned(),
            frame,
        },
        None => ResponsesEvent::Whole(frame),
    }
}

/// What an output item becomes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Message,
    Reasoning,
    Call,
    Opaque,
}

impl Kind {
    fn of(item: &Value) -> Self {
        match item.str("type") {
            Some("message") => Self::Message,
            Some("reasoning") => Self::Reasoning,
            Some("function_call" | "custom_tool_call") => Self::Call,
            _ => Self::Opaque,
        }
    }
}

/// A streamed slot's relation to the terminal output.
#[derive(Clone, Copy, PartialEq)]
enum Position {
    Unindexed,
    Aligned,
    Shifted,
    Taken,
}

/// One output item of the reply, as the decoder saw it.
struct Slot {
    /// The writer index its block opened at.
    at: usize,
    kind: Kind,
    /// The item id it states.
    id: Option<String>,
    open: bool,
    /// Exactly what was sent, including JSON escaping for custom calls.
    streamed: String,
    /// Only the first reasoning channel contributes text. Its part
    /// boundaries separate paragraphs.
    reasoning: Option<(ReasoningField, u64)>,
    custom: bool,
    /// Whether the call's id was stated.
    named: bool,
    /// Whether the call's tool name was stated.
    titled: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum ReasoningField {
    Summary,
    Raw,
}

/// A refusal contributes to the assistant message, not a separate block.
fn delta_field(field: &str) -> Option<(Kind, Option<ReasoningField>)> {
    Some(match field {
        "output_text" | "refusal" => (Kind::Message, None),
        "reasoning_summary_text" => (Kind::Reasoning, Some(ReasoningField::Summary)),
        "reasoning_text" => (Kind::Reasoning, Some(ReasoningField::Raw)),
        "function_call_arguments" | "custom_tool_call_input" => (Kind::Call, None),
        _ => return None,
    })
}

impl Slot {
    /// A final item either extends the streamed prefix or replaces it silently.
    fn suffix<'a>(
        &self,
        stated: &'a str,
        out: &mut Out<'_, Completion>,
    ) -> Result<&'a str, ProviderError> {
        if let Some(rest) = stated.strip_prefix(self.streamed.as_str()) {
            return Ok(rest);
        }
        out.restate(self.at, stated)?;
        Ok("")
    }
}

/// The item types the client executes, which nothing in rig answers: they
/// are kept in history and never sent back.
const CLIENT_EXECUTED: &[&str] = &[
    "computer_call",
    "local_shell_call",
    "shell_call",
    "apply_patch_call",
    "mcp_approval_request",
];

fn item_id(item: &Value) -> Option<&str> {
    item.str("id").filter(|id| !id.is_empty())
}

/// The text a done item states: a message's parts joined, refusals
/// included; reasoning's summary, or its raw content when it has none.
fn text_of(item: &Value, kind: Kind) -> String {
    let texts = |key: &str| -> Vec<&str> {
        match item.get(key) {
            Some(Value::String(text)) => vec![text.as_str()],
            _ => item
                .arr(key)
                .iter()
                .filter_map(|part| {
                    part.as_str()
                        .or_else(|| part.str("text"))
                        .or_else(|| part.str("refusal"))
                })
                .collect(),
        }
    };
    match kind {
        Kind::Message => texts("content").concat(),
        Kind::Reasoning => Some(texts("summary"))
            .filter(|summary| !summary.is_empty())
            .unwrap_or_else(|| texts("content"))
            .join("\n\n"),
        Kind::Call | Kind::Opaque => String::new(),
    }
}

/// `item`, a done item that states no text, stating `text`, so the item
/// replays as the block it is.
fn stating(mut item: Value, kind: Kind, text: &str) -> Value {
    let (key, part) = match kind {
        Kind::Message => (
            "content",
            json!({"type": "output_text", "text": text, "annotations": []}),
        ),
        _ => ("summary", json!({"type": "summary_text", "text": text})),
    };
    super::set(&mut item, key, Value::Array(vec![part]));
    item
}

/// The provider's own words for a failed or cancelled response.
fn provider_message(response: &Value, fallback: &str) -> String {
    let parts: Vec<&str> = ["/error/code", "/error/message"]
        .iter()
        .filter_map(|pointer| response.at(pointer).and_then(Value::as_str))
        .collect();
    if parts.is_empty() {
        fallback.to_owned()
    } else {
        parts.join(": ")
    }
}

/// How the turn ended, for every status the API documents. A response
/// without a status ended with a stop. A status that is
/// not a documented end, including one still `queued` or `in_progress`, is
/// a failed turn.
pub(crate) fn finish_reason_of(response: &Value) -> (FinishReason, Option<String>) {
    let reason = response
        .at("/incomplete_details/reason")
        .and_then(Value::as_str)
        .filter(|reason| !reason.is_empty());
    let other = |reason: &str, error: String| (FinishReason::Other(reason.to_owned()), Some(error));
    match response.str("status") {
        None | Some("completed") => (FinishReason::Stop, None),
        Some("incomplete") => match reason {
            Some("max_output_tokens") => (FinishReason::Length, None),
            Some("content_filter") => (FinishReason::ContentFilter, None),
            Some(reason) => other(
                &format!("incomplete: {reason}"),
                format!("Response incomplete: {reason}"),
            ),
            None => other(
                "incomplete",
                "Response incomplete without a provider reason".to_owned(),
            ),
        },
        Some(status @ ("failed" | "cancelled")) => other(
            status,
            provider_message(response, &format!("Response {status}")),
        ),
        Some(status @ ("queued" | "in_progress")) => {
            other(status, format!("Response ended while {status}"))
        }
        Some(status) => other(
            status,
            format!("Response ended with the unknown status `{status}`"),
        ),
    }
}

/// The usage a Responses `usage` value reports; a counter that is absent or
/// not a count is unreported. Its cost is the one the provider reports.
pub(crate) fn usage_of(usage: &Value) -> Usage {
    let count = |pointer: &str| usage.at(pointer).and_then(Lenient::as_u64_lenient);
    Usage {
        input_tokens: count("/input_tokens"),
        output_tokens: count("/output_tokens"),
        total_tokens: count("/total_tokens"),
        cached_input_tokens: count("/input_tokens_details/cached_tokens"),
        cache_creation_input_tokens: count("/input_tokens_details/cache_write_tokens"),
        reasoning_tokens: count("/output_tokens_details/reasoning_tokens"),
        cost: reported::usage_cost(usage),
        ..Usage::default()
    }
}

/// The citations a message item's `output_text` parts state, in part order.
/// The API does not document the unit of `start_index` and `end_index` and
/// quotes no text, so each cites the whole block and its offsets stay in the
/// item.
fn citations_of(item: &Value) -> Vec<WireCitation> {
    item.arr("content")
        .iter()
        .flat_map(|part| part.arr("annotations"))
        .filter_map(source_of)
        .map(|source| WireCitation::new(None, vec![source]))
        .collect()
}

/// The source an annotation names; `None` for an annotation that names
/// none or is of an unknown type.
fn source_of(annotation: &Value) -> Option<Source> {
    let text = |key: &str| {
        annotation
            .str(key)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };
    let location = match annotation.str("type")? {
        "url_citation" => SourceLocation::Url { url: text("url")? },
        "file_citation" | "file_path" | "container_file_citation" => SourceLocation::File {
            file_id: text("file_id")?,
            filename: text("filename"),
            container_id: text("container_id"),
        },
        _ => return None,
    };
    let source = Source::new(location);
    Some(match text("title") {
        Some(title) => source.title(title),
        None => source,
    })
}

/// The OpenAI Responses wire's decoder: one state machine for the SSE
/// stream, the unary body and the websocket session.
///
/// Each output item becomes one block. It opens when it is announced, or at
/// its first delta, with no provider item, and its done item closes it,
/// becoming the block's native: an item the provider never stated complete
/// replays from its canonical fields. A done item merges into what streamed:
/// a call keeps the id and name it was announced with and the arguments it
/// streamed when its done item leaves them out, and text the done item
/// leaves out stays, written into the item. The terminal response is the
/// whole output: it finishes the items no done event carried, writes the
/// ones the stream never stated, which is how a unary body decodes, and
/// backfills the ciphertext of reasoning done without it.
#[derive(Default)]
pub struct ResponsesDecoder {
    /// Every item, in the order it arrived.
    slots: Vec<Slot>,
    /// The latest slot at each output index the provider named.
    indexed: HashMap<usize, usize>,
    /// The writer indices of reasoning done and waiting for the item after
    /// it to complete.
    held: Vec<usize>,
}

impl ResponsesDecoder {
    /// A decoder for one reply of a Responses endpoint.
    pub fn new() -> Self {
        Self::default()
    }

    /// The slot `frame` addresses, an event for an item of `kind`: the one
    /// at its output index, else the one its item id names, else the open
    /// one the stream is on, when the frame names no index or that item
    /// was opened by a frame that named none (an envelope-less delta, then
    /// its envelope-full done item). `None` for an item no slot holds yet.
    fn addressed(&self, frame: &Value, index: Option<usize>, kind: Kind) -> Option<usize> {
        if let Some(slot) = index.and_then(|index| self.indexed.get(&index)) {
            return Some(*slot);
        }
        let id = frame
            .at("/item/id")
            .and_then(Value::as_str)
            .or_else(|| frame.str("item_id"));
        if let Some(slot) = id.filter(|id| !id.is_empty()).and_then(|id| {
            self.slots
                .iter()
                .rposition(|slot| slot.id.as_deref() == Some(id))
        }) {
            return Some(slot);
        }
        let (current, slot) = self.slots.iter().enumerate().next_back()?;
        (slot.open
            && slot.kind == kind
            && (index.is_none() || !self.indexed.values().any(|&at| at == current)))
        .then_some(current)
    }

    /// Open the block of `item` as a new slot at output `index`, closing what
    /// is still open there.
    fn added(
        &mut self,
        index: Option<usize>,
        kind: Kind,
        item: &Value,
        out: &mut Out<'_, Completion>,
    ) -> Result<usize, ProviderError> {
        if let Some(previous) = index.and_then(|index| self.indexed.get(&index).copied()) {
            self.vacate(previous, out)?;
        }
        let at = match index {
            Some(index) if !self.slots.iter().any(|slot| slot.at == index) => index,
            _ => out.fresh_index(),
        };
        let custom = item.str("type") == Some("custom_tool_call");
        match kind {
            Kind::Message => out.open(at, Block::Text, Value::Null)?,
            Kind::Reasoning => out.open(at, Block::Reasoning { redacted: false }, Value::Null)?,
            Kind::Call => out.fragment(
                Some(at),
                CallFragment {
                    id: item.str("call_id"),
                    name: item.str("name"),
                    arguments: None,
                },
            )?,
            // An item that names no type is kept and never sent back.
            Kind::Opaque => {
                let replay = item
                    .str("type")
                    .is_some_and(|kind| !CLIENT_EXECUTED.contains(&kind));
                out.open(at, Block::Opaque { replay }, item.clone())?;
            }
        }
        let slot = self.slots.len();
        let draft = self.slots.push_mut(Slot {
            at,
            kind,
            id: item_id(item).map(str::to_owned),
            open: true,
            streamed: String::new(),
            reasoning: None,
            custom,
            named: item.str("call_id").is_some_and(|id| !id.is_empty()),
            titled: item.str("name").is_some_and(|name| !name.is_empty()),
        });
        if let Some(index) = index {
            self.indexed.insert(index, slot);
        }
        if kind == Kind::Call {
            let arguments = item.str(if custom { "input" } else { "arguments" });
            send(draft, arguments.unwrap_or_default(), out)?;
        }
        Ok(slot)
    }

    /// Close the slot's block before another item takes its place: the
    /// provider never stated it complete. A call keeps what streamed.
    fn vacate(&mut self, slot: usize, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        let Some(open) = self.slots.get_mut(slot).filter(|slot| slot.open) else {
            return Ok(());
        };
        open.open = false;
        let at = open.at;
        if open.kind == Kind::Call {
            finish_call(open, &Value::Null, out)?;
        }
        open.streamed = String::new();
        out.close(at)?;
        self.release(false, out)
    }

    /// End the reasoning held for the item after it: complete when that
    /// item completed, else as never stated complete.
    fn release(
        &mut self,
        complete: bool,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        for at in self.held.drain(..) {
            if complete {
                out.finish(at)?;
            } else {
                out.close(at)?;
            }
        }
        Ok(())
    }

    /// Only text can start an unannounced block. A closed block already
    /// stated its contents, even when more deltas arrive.
    fn delta(
        &mut self,
        frame: &Value,
        event: &str,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let Some((kind, reasoning)) = event
            .strip_prefix("response.")
            .and_then(|tag| tag.strip_suffix(".delta"))
            .and_then(delta_field)
        else {
            return Ok(());
        };
        let delta = frame.str("delta").unwrap_or_default();
        if delta.is_empty() && kind != Kind::Call {
            return Ok(());
        }
        let index = output_index(frame)?;
        let known = self
            .addressed(frame, index, kind)
            .filter(|at| self.slots.get(*at).is_some_and(|slot| slot.kind == kind));
        let slot = match known {
            Some(at) => at,
            None if kind == Kind::Call => return Ok(()),
            None => self.added(index, kind, &Value::Null, out)?,
        };
        let Some(draft) = self.slots.get_mut(slot).filter(|slot| slot.open) else {
            return Ok(());
        };
        if kind == Kind::Call {
            return send(draft, delta, out);
        }
        if let Some(field) = reasoning {
            let key = match field {
                ReasoningField::Summary => "summary_index",
                ReasoningField::Raw => "content_index",
            };
            let part = frame.u64(key).unwrap_or_default();
            if let Some((known, previous)) = draft.reasoning {
                if known != field {
                    return Ok(());
                }
                if previous != part {
                    draft.streamed.push_str("\n\n");
                    out.push(draft.at, "\n\n")?;
                }
            }
            draft.reasoning = Some((field, part));
        }
        draft.streamed.push_str(delta);
        out.push(draft.at, delta)
    }

    /// The item at `slot` is done: it merges into what streamed and becomes
    /// the block's native. A call the item states `incomplete`, as one the
    /// output limit cut, closes as never stated complete.
    fn done(
        &mut self,
        slot: usize,
        mut item: Value,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let Some(done) = self.slots.get_mut(slot) else {
            return Ok(());
        };
        done.open = false;
        if done.id.is_none() {
            done.id = item_id(&item).map(str::to_owned);
        }
        let at = done.at;
        let mut nameless = false;
        let incomplete = done.kind == Kind::Call && item.str("status") == Some("incomplete");
        match done.kind {
            Kind::Call => {
                nameless = !done.titled && item.str("name").is_none_or(str::is_empty);
                finish_call(done, &item, out)?;
            }
            Kind::Message | Kind::Reasoning => {
                let text = text_of(&item, done.kind);
                if text.is_empty() {
                    // Raw reasoning text the done item leaves out stays out:
                    // written in as a summary, it would replay one the
                    // provider never produced.
                    if !done.streamed.is_empty()
                        && !matches!(done.reasoning, Some((ReasoningField::Raw, _)))
                    {
                        item = stating(item, done.kind, &done.streamed);
                    }
                } else {
                    let rest = done.suffix(&text, out)?;
                    out.push(at, rest)?;
                }
                if done.kind == Kind::Message {
                    let citations = citations_of(&item);
                    if !citations.is_empty() {
                        // The item restates every annotation, so its list
                        // replaces any an earlier snapshot gave.
                        out.set_citations(at, citations);
                    }
                }
            }
            Kind::Opaque => {}
        }
        done.streamed = String::new();
        let reasoning = done.kind == Kind::Reasoning;
        out.edit(at, |native| *native = item)?;
        if reasoning {
            // Reasoning is sent only with the item it precedes, so it is
            // complete only once that item is.
            self.held.push(at);
            return Ok(());
        }
        if incomplete {
            out.close(at)?;
        } else {
            out.finish(at)?;
        }
        // The writer drops a call with no name, so the reasoning it held
        // has no item to go with.
        self.release(!nameless && !incomplete, out)
    }

    /// Write one output-item event into the reply.
    fn item_event(
        &mut self,
        added: bool,
        mut frame: Value,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let Some(item) = frame.get("item").filter(|item| item.is_object()) else {
            return Ok(());
        };
        let index = output_index(&frame)?;
        let kind = Kind::of(item);
        if added {
            return self.added(index, kind, item, out).map(|_| ());
        }
        let id = item_id(item);
        // A named index takes precedence over a conflicting item id.
        let known = self.addressed(&frame, index, kind).and_then(|at| {
            let slot = self.slots.get(at)?;
            let same = id.zip(slot.id.as_deref()).map(|(id, known)| id == known);
            let restates =
                slot.open && slot.kind == kind && (index.is_some() || same != Some(false));
            Some((at, restates, same == Some(true)))
        });
        let slot = match known {
            Some((slot, true, _)) => slot,
            // The item this one restates is already done.
            Some((_, false, true)) => return Ok(()),
            _ => self.added(index, kind, item, out)?,
        };
        let item = frame.get_mut("item").map(Value::take).unwrap_or_default();
        self.done(slot, item, out)
    }

    /// Prefer an exact id, then the stated index even with a different id.
    /// Anonymous matches take unindexed slots before shifted ones.
    fn restated(
        &self,
        index: usize,
        id: Option<&str>,
        kind: Kind,
        positions: &mut [Position],
    ) -> Option<usize> {
        let free = |&at: &usize| {
            positions.get(at).is_some_and(|p| *p != Position::Taken)
                && self.slots.get(at).is_some_and(|slot| slot.kind == kind)
        };
        let find = |fits: &dyn Fn(&Slot, Position) -> bool| {
            self.slots
                .iter()
                .zip(positions.iter())
                .enumerate()
                .find(|(at, (slot, p))| free(at) && fits(slot, **p))
                .map(|(at, _)| at)
        };
        let fallback = |target| find(&|slot, p| p == target && (id.is_none() || slot.id.is_none()));
        let at = id
            .and_then(|id| find(&|slot, _| slot.id.as_deref() == Some(id)))
            .or_else(|| self.indexed.get(&index).copied().filter(free))
            .or_else(|| fallback(Position::Unindexed))
            .or_else(|| fallback(Position::Shifted))?;
        *positions.get_mut(at)? = Position::Taken;
        Some(at)
    }

    /// The terminal response: finish or write each item of its output,
    /// backfill the ciphertext of reasoning done without it, then end with
    /// how the turn ended. A body that reports its reasoning as one
    /// top-level string and no reasoning item is written that reasoning
    /// first.
    fn finish(
        &mut self,
        mut response: Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let output = match response.get_mut("output") {
            Some(Value::Array(output)) => std::mem::take(output),
            _ => Vec::new(),
        };
        if self.slots.is_empty()
            && !output.iter().any(|item| Kind::of(item) == Kind::Reasoning)
            && let Some(reasoning) = response.str("reasoning").filter(|text| !text.is_empty())
        {
            // Index 0 orders it before the output; it closes at once, so the
            // output's first item may open there after it.
            out.whole(
                0,
                Block::Reasoning { redacted: false },
                Value::Null,
                reasoning,
            )?;
        }
        // Only pre-terminal slots can be restated. Classify each index
        // once, before consuming the output that tells us which shifted.
        let mut positions = vec![Position::Unindexed; self.slots.len()];
        for (&index, &at) in &self.indexed {
            if let (Some(position), Some(slot)) = (positions.get_mut(at), self.slots.get(at)) {
                *position = match output.get(index) {
                    Some(item) if Kind::of(item) == slot.kind => Position::Aligned,
                    _ => Position::Shifted,
                };
            }
        }
        for (index, item) in output
            .into_iter()
            .enumerate()
            .filter(|(_, item)| item.is_object())
        {
            let kind = Kind::of(&item);
            let slot = match self.restated(index, item_id(&item), kind, &mut positions) {
                Some(slot) => slot,
                None => self.added(
                    Some(index).filter(|index| !self.indexed.contains_key(index)),
                    kind,
                    &item,
                    &mut out,
                )?,
            };
            let Some(held) = self.slots.get(slot) else {
                continue;
            };
            if held.open {
                self.done(slot, item, &mut out)?;
            } else if held.kind == Kind::Reasoning
                && let Some(cipher) = item
                    .str("encrypted_content")
                    .filter(|cipher| !cipher.is_empty())
            {
                out.edit(held.at, |native| {
                    if native.str("encrypted_content").is_none_or(str::is_empty)
                        && let Some(fields) = native.as_object_mut()
                    {
                        fields.insert("encrypted_content".to_owned(), Value::from(cipher));
                    }
                })?;
            }
        }
        // Reasoning still waiting is complete when nothing after it is left
        // open.
        let open = self.slots.iter().any(|slot| slot.open);
        self.release(!open, &mut out)?;
        // A call never done shows what streamed, in a turn that fails.
        for slot in &self.slots {
            if slot.open && slot.kind == Kind::Call {
                finish_call(slot, &Value::Null, &mut out)?;
            }
        }
        let (reason, error) = finish_reason_of(&response);
        let end = Finish {
            usage: response.get("usage").map(usage_of).unwrap_or_default(),
            reason: Some(reason),
            response_id: item_id(&response).map(str::to_owned),
            model: response
                .str("model")
                .filter(|model| !model.is_empty())
                .map(str::to_owned),
            error,
        };
        Ok(out.end(end))
    }
}

/// Complete a call from its final item. Without a restatement, the
/// arguments already streamed are final. Only custom input needs closing.
fn finish_call(
    slot: &Slot,
    item: &Value,
    out: &mut Out<'_, Completion>,
) -> Result<(), ProviderError> {
    let stated = if item.str("type") == Some("custom_tool_call") {
        item.str("input")
            .map(|input| Cow::Owned(json!({"input": input}).to_string()))
    } else {
        item.get("arguments")
            .filter(|value| !value.is_null() && value.as_str() != Some(""))
            .map(crate::json_utils::value_to_json_cow)
    };
    let rest = match stated.as_deref() {
        Some(arguments) => slot.suffix(arguments, out)?,
        None if !slot.custom => "",
        None if slot.streamed.is_empty() => r#"{"input":""}"#,
        None => "\"}",
    };
    out.fragment(
        Some(slot.at),
        CallFragment {
            id: item.str("call_id").filter(|_| !slot.named),
            name: item.str("name"),
            arguments: Some(rest),
        },
    )
}

/// Append `delta` to `slot`'s call and write it to the call, which
/// streams it. A custom call's input streams inside its `{"input": ...}`
/// object, escaped as the object's string, so its fragments join to the
/// object its end states: JSON escapes each character on its own, so the
/// escaped delta extends what was written.
fn send(slot: &mut Slot, delta: &str, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
    if delta.is_empty() {
        return Ok(());
    }
    let quoted;
    let fragment = if slot.custom {
        quoted = serde_json::to_string(delta)?;
        let open = quoted.strip_suffix('"').unwrap_or(&quoted);
        match open.strip_prefix('"') {
            Some(escaped) if !slot.streamed.is_empty() => Cow::Borrowed(escaped),
            _ => Cow::Owned(format!("{{\"input\":{open}")),
        }
    } else {
        Cow::Borrowed(delta)
    };
    slot.streamed.push_str(&fragment);
    let fragment = CallFragment {
        arguments: Some(&fragment),
        ..CallFragment::default()
    };
    out.fragment(Some(slot.at), fragment)
}

/// The output index `frame` names.
fn output_index(frame: &Value) -> Result<Option<usize>, ProviderError> {
    frame
        .u64("output_index")
        .map(|index| {
            usize::try_from(index).map_err(|_| {
                ProviderError::Response(format!("output_index {index} is out of range"))
            })
        })
        .transpose()
}

impl Decoder<Completion> for ResponsesDecoder {
    type Event = ResponsesEvent;

    fn classify(&self, frame: WireFrame) -> WireEvent<ResponsesEvent> {
        classify_responses_payload(&frame.as_str())
    }

    fn decode(
        &mut self,
        event: ResponsesEvent,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        // A terminal may state items the stream never announced; they take
        // their place by output index.
        out.order_by_index();
        match event {
            ResponsesEvent::Frame {
                kind,
                mut frame,
                raw,
            } => match kind.as_str() {
                // `response.incomplete` is a genuine terminal that keeps the
                // partial output and usage. Each terminal has the status
                // `terminal_status` gives it, as the document does.
                "response.failed" => {
                    Err(ProviderError::from_provider_body(raw.unwrap_or_default()))
                }
                kind if terminal_status(kind, None).is_some() => {
                    let mut response = frame
                        .get_mut("response")
                        .map(Value::take)
                        .filter(Value::is_object)
                        .unwrap_or_else(|| json!({}));
                    normalize(kind, &mut response);
                    self.finish(response, out)
                }
                "response.output_item.added" | "response.output_item.done" => {
                    self.item_event(kind == "response.output_item.added", frame, &mut out)?;
                    Ok(Flow::More)
                }
                kind => {
                    self.delta(&frame, kind, &mut out)?;
                    Ok(Flow::More)
                }
            },
            // A whole body that failed with the provider's error and produced
            // no output is that error, as a stream's `response.failed` is. A
            // failed body that did produce output folds into a failed reply so
            // history conformance can keep or drop it explicitly.
            ResponsesEvent::Whole(body)
                if body.str("status") == Some("failed")
                    && body.get("error").is_some_and(|error| !error.is_null())
                    && body
                        .get("output")
                        .and_then(Value::as_array)
                        .is_none_or(Vec::is_empty) =>
            {
                Err(ProviderError::from_provider_body(body.to_string()))
            }
            // The unary reply is the terminal response with no stream before it.
            ResponsesEvent::Whole(body) => self.finish(body, out),
            ResponsesEvent::Failure(raw) => Err(ProviderError::from_provider_body(raw)),
            // Nothing to write: the provider's end is `response.completed`.
            ResponsesEvent::Sentinel => Ok(Flow::More),
        }
    }
}

pub(crate) mod document;

#[cfg(test)]
mod tests;
