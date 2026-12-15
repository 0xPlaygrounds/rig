//! The decoder of Interactions replies: a whole interaction resource, or a
//! stream of `event_type`-tagged step events, read as JSON.
//!
//! ```
//! use rig_core::providers::gemini::interactions_api::streaming::InteractionsDecoder;
//!
//! let decoder = InteractionsDecoder::default();
//! # let _ = decoder;
//! ```

use std::borrow::Cow;
use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::completion::{FinishReason, Usage, token_sum};
use crate::error::ProviderError;
use crate::json_utils::Lenient;
use crate::json_utils::remove_preserving_order;
use crate::message::{
    DocumentRange, DocumentSourceKind, Image, ImageMediaType, MimeType, Source, SourceLocation,
};
use crate::operation::completion::merge;
use crate::operation::{Block, CallFragment, Completion, Finish};
use crate::providers::internal::wire;
use crate::wire::{Decoder, Flow, Out, SpanUnit, WireCitation, WireEvent, WireFrame, WireSpan};

/// Recognized Interactions SSE tags; unlisted tags classify as unknown.
const KNOWN_EVENT_TYPES: &[&str] = &[
    "interaction.created",
    "interaction.completed",
    "interaction.status_update",
    "step.start",
    "step.delta",
    "step.stop",
    "error",
];

/// Top-level keys that mark an untagged frame as a whole interaction
/// resource.
const INTERACTION_MARKER_KEYS: &[&str] = &["steps", "status", "usage", "object", "id"];

/// The tag of the unknown payload a [`StreamCursor`] travels in.
const CURSOR_TYPE: &str = "gemini.stream_cursor";

/// Where a resumable stream picks up: the interaction, and the last
/// `event_id` the API marked as a resume point. A stream carries one after
/// `interaction.created`, with no event yet, and one after each event with
/// an `event_id`, as an [`Item::Unknown`](crate::streaming::Item::Unknown)
/// that [`Self::of`] reads. A stream resumed with
/// [`Gemini::interaction_resumed`](crate::providers::gemini::Gemini::interaction_resumed)
/// continues after the event, or from the start without one, so a step
/// that was open arrives without its start.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StreamCursor {
    /// The interaction's id, when the stream named it.
    pub interaction_id: Option<String>,
    /// The `event_id` to resume after; `None` resumes from the start.
    pub event_id: Option<String>,
}

impl StreamCursor {
    /// The cursor `item` carries, if it is one.
    pub fn of<E>(item: &crate::streaming::Item<E>) -> Option<Self> {
        let crate::streaming::Item::Unknown(payload) = item else {
            return None;
        };
        let payload = payload.value();
        let field = |key: &str| payload.str(key).map(str::to_owned);
        (payload.str("type") == Some(CURSOR_TYPE)).then(|| Self {
            interaction_id: field("interaction_id"),
            event_id: field("event_id"),
        })
    }

    /// The unknown payload that carries this cursor.
    fn payload(&self) -> crate::streaming::UnknownPayload {
        crate::streaming::UnknownPayload::new(json!({
            "type": CURSOR_TYPE,
            "interaction_id": self.interaction_id,
            "event_id": self.event_id,
        }))
    }
}

/// A decoded frame, verbatim: the decoder reads the fields it needs.
pub enum InteractionsEvent {
    /// One `event_type`-tagged streaming event.
    Sse(SseEvent),
    /// The whole interaction resource, as the unary reply delivers it.
    Whole(Map<String, Value>),
}

/// A streaming event: its tag, and its other fields verbatim.
#[derive(Debug)]
pub struct SseEvent {
    /// The event's `event_type`.
    pub event_type: String,
    /// Every other field.
    pub fields: Map<String, Value>,
}

/// Read as one object whose `event_type` is taken out, rather than through
/// `#[serde(flatten)]`, which buffers every field before building the map.
impl<'de> serde::Deserialize<'de> for SseEvent {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut fields = Map::deserialize(deserializer)?;
        match remove_preserving_order(&mut fields, "event_type") {
            Some(Value::String(event_type)) => Ok(Self { event_type, fields }),
            Some(_) => Err(serde::de::Error::custom("`event_type` is not a string")),
            None => Err(serde::de::Error::missing_field("event_type")),
        }
    }
}

/// The Gemini Interactions wire's decoder. Steps decode in step order: a
/// thought, a call and any other step is one block, and a model output is
/// one block per content item, whose provider item is the model output step
/// holding that item alone. A step opens on `step.start`, grows with its
/// `step.delta`s, and becomes its blocks' provider item on `step.stop`, where
/// the API states it complete. A whole interaction states each step
/// complete. A step still open when the reply ends keeps no provider item.
/// A text item's annotations, stated with it or streamed after it, cite its
/// block when the step stops.
#[derive(Default)]
pub struct InteractionsDecoder {
    /// The open steps, by wire index.
    steps: BTreeMap<usize, Open>,
    /// The model `interaction.created` named, for a completion that does
    /// not.
    model: Option<String>,
    /// The last status a stream reported.
    status: Option<String>,
    /// The interaction the stream reads, for its cursors.
    interaction_id: Option<String>,
}

/// What an open step decodes to.
enum Open {
    Thought,
    /// A model output: the step's other fields, and each content item with
    /// its block's writer index.
    Output(Value, Vec<(usize, Value)>),
    /// A function call, with the argument JSON streamed so far.
    Call(Arguments),
    Opaque,
}

/// Rig's usage for an interaction's `usage`, read leniently: input is
/// `total_input_tokens` plus the tool-use tokens, output
/// `total_output_tokens` plus the thought tokens, and the total their sum;
/// without a base count, that side and the total stay absent. An error when
/// a sum overflows.
pub fn usage_of(usage: &Value) -> Result<Usage, ProviderError> {
    let tool_use = usage.u64("total_tool_use_tokens");
    let thoughts = usage.u64("total_thought_tokens");
    let add = |key: &str, more: Option<u64>| {
        usage
            .u64(key)
            .map(|count| token_sum([count, more.unwrap_or(0)]))
            .transpose()
    };
    let (input_tokens, output_tokens) = (
        add("total_input_tokens", tool_use)?,
        add("total_output_tokens", thoughts)?,
    );
    let total_tokens = input_tokens
        .zip(output_tokens)
        .map(|(input, output)| token_sum([input, output]))
        .transpose()?;
    Ok(Usage {
        input_tokens,
        output_tokens,
        cached_input_tokens: usage.u64("total_cached_tokens"),
        reasoning_tokens: thoughts,
        tool_use_prompt_tokens: tool_use,
        total_tokens,
        cache_creation_input_tokens: None,
        ..Usage::default()
    })
}

/// The image a content item states, when it has data or a URI.
fn image_of(content: &Value) -> Option<Image> {
    let data = match (content.str("data"), content.str("uri")) {
        (Some(data), _) => DocumentSourceKind::Base64(data.to_owned()),
        (None, Some(uri)) => DocumentSourceKind::Url(uri.to_owned()),
        (None, None) => return None,
    };
    Some(Image {
        data,
        media_type: content
            .str("mime_type")
            .and_then(ImageMediaType::from_mime_type),
        detail: None,
        native: None,
    })
}

/// Open the block for `content`, a model output's newest content item.
fn open_content(
    content: Value,
    out: &mut Out<'_, Completion>,
) -> Result<(usize, Value), ProviderError> {
    let index = out.fresh_index();
    let block = match content.str("type") {
        Some("text") => Block::Text,
        Some("image") => image_of(&content).map_or(Block::Opaque { replay: true }, Block::Image),
        _ => Block::Opaque { replay: true },
    };
    let text = matches!(block, Block::Text);
    out.open(index, block, Value::Null)?;
    if let Some(fragment) = content.str("text").filter(|_| text) {
        out.push(index, fragment)?;
    }
    Ok((index, content))
}

impl InteractionsDecoder {
    /// The decoder of a stream that reads the interaction `interaction_id`.
    pub fn resuming(interaction_id: impl Into<String>) -> Self {
        Self {
            interaction_id: Some(interaction_id.into()),
            ..Self::default()
        }
    }

    /// Open the step at `index` as it starts, writing the content it
    /// already states.
    fn start(
        &mut self,
        index: usize,
        step: Value,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let open = match step.str("type") {
            Some("thought") => {
                out.open(index, Block::Reasoning { redacted: false }, Value::Null)?;
                for item in step.arr("summary") {
                    if let Some(text) = summary_text(item) {
                        out.push(index, text)?;
                    }
                }
                out.edit(index, |slot| *slot = step)?;
                Open::Thought
            }
            Some("model_output") => {
                let mut step = step;
                let content = step
                    .as_object_mut()
                    .and_then(|step| step.insert("content".to_owned(), Value::Array(Vec::new())));
                let items = match content {
                    Some(Value::Array(items)) => items,
                    _ => Vec::new(),
                };
                let items = items.into_iter().map(|content| open_content(content, out));
                Open::Output(step, items.collect::<Result<_, _>>()?)
            }
            Some("function_call") => {
                if let Some(fields) = step.as_object() {
                    call_fields(index, fields, out)?;
                }
                out.edit(index, |slot| *slot = step)?;
                Open::Call(Arguments::default())
            }
            // Input a reply restates is kept and never sent back; a
            // hosted-tool step, or one rig does not know, replays.
            kind => {
                let replay = !matches!(kind, Some("user_input" | "function_result"));
                out.open(index, Block::Opaque { replay }, step)?;
                Open::Opaque
            }
        };
        self.steps.insert(index, open);
        Ok(())
    }

    /// Apply one delta to the step at `index`. A delta for a step that
    /// never started opens the step it implies: a resumed stream can join
    /// a step after its start.
    fn delta(
        &mut self,
        index: usize,
        mut delta: Map<String, Value>,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let kind = delta
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !self.steps.contains_key(&index) {
            self.start(index, json!({ "type": step_kind(kind) }), out)?;
        }
        let Some(open) = self.steps.get_mut(&index) else {
            return Ok(());
        };
        match (open, kind) {
            // Text and its annotations extend the last text item and its
            // block; any other delta is a content item of its own.
            (Open::Output(_, items), _) => match items.last_mut() {
                Some((block, item)) if extends_text(item, kind) => {
                    if let Some(fragment) = delta.get("text").and_then(Value::as_str)
                        && kind == "text"
                    {
                        out.push(*block, fragment)?;
                    }
                    merge(item, &delta);
                    Ok(())
                }
                _ => {
                    items.push(open_content(Value::Object(delta), out)?);
                    Ok(())
                }
            },
            (Open::Thought, "thought_summary") => {
                let content = remove_preserving_order(&mut delta, "content").unwrap_or_default();
                if let Some(text) = summary_text(&content) {
                    out.push(index, text)?;
                }
                out.edit(index, |item| {
                    if let Some(summary) = crate::wire::document::list(item, "summary") {
                        summary.push(content);
                    }
                })
            }
            (Open::Call(arguments), "arguments_delta") => {
                let fragment = arguments.push(&delta);
                let fragment = CallFragment {
                    arguments: Some(&fragment),
                    ..CallFragment::default()
                };
                out.fragment(Some(index), fragment)
            }
            (open, _) => {
                if matches!(open, Open::Call(_)) && kind == "function_call" {
                    call_fields(index, &delta, out)?;
                }
                // A delta that restates its step (it carries the step's own
                // `type`) replaces the fields it names; any other merges.
                out.edit(index, |item| {
                    if item.get("type") != delta.get("type") {
                        merge(item, &delta);
                    } else if let Some(item) = item.as_object_mut() {
                        item.extend(delta);
                    }
                })
            }
        }
    }

    /// Finish the step at `index`: the API states it complete.
    fn stop(&mut self, index: usize, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        match self.steps.remove(&index) {
            None => Ok(()),
            Some(Open::Call(arguments)) => {
                out.edit(index, |item| arguments.finish(item))?;
                out.finish(index)
            }
            // An output with no content is one empty text block holding it.
            Some(Open::Output(step, items)) if items.is_empty() => {
                let block = out.fresh_index();
                out.open(block, Block::Text, step)?;
                out.finish(block)
            }
            Some(Open::Output(mut step, items)) => {
                let mut items = items.into_iter();
                while let Some((block, item)) = items.next() {
                    for annotation in item.arr("annotations") {
                        if let Some(citation) = annotation_citation(annotation) {
                            out.cite(block, citation);
                        }
                    }
                    let mut step = if items.len() == 0 {
                        step.take()
                    } else {
                        step.clone()
                    };
                    if let Some(step) = step.as_object_mut() {
                        step.insert("content".to_owned(), Value::Array(vec![item]));
                    }
                    out.edit(block, |slot| *slot = step)?;
                    out.finish(block)?;
                }
                Ok(())
            }
            Some(Open::Thought | Open::Opaque) => out.finish(index),
        }
    }

    /// End the reply with the interaction resource it completed with.
    fn complete(
        &mut self,
        interaction: Map<String, Value>,
        out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let interaction = Value::Object(interaction);
        let field = |key: &str| interaction.str(key).map(str::to_owned);
        // An agent interaction names its agent in place of a model.
        let model = field("model")
            .or_else(|| field("agent"))
            .or_else(|| self.model.take());
        let status = field("status").or_else(|| self.status.take());
        let (reason, error) = ending(status.as_deref(), interaction.arr("errors"));
        let finish = Finish {
            usage: usage_of(interaction.get("usage").unwrap_or(&Value::Null))?,
            reason,
            response_id: field("id"),
            model,
            error,
        };
        Ok(out.end(finish))
    }
}

/// The finish an interaction's `status` states, and the failure it reports.
/// `completed` and `requires_action` (calls wait for results) are
/// successes; `incomplete` is the token or execution budget running out,
/// and `budget_exceeded` its deprecated spelling. `failed` and `cancelled`
/// are failures carrying the interaction's `errors`; `in_progress` and
/// `queued` are an interaction read before it ended. An unknown status, or
/// none, is a failure.
fn ending(status: Option<&str>, errors: &[Value]) -> (Option<FinishReason>, Option<String>) {
    let messages: Vec<&str> = errors
        .iter()
        .filter_map(|error| error.str("message"))
        .collect();
    let detail = (!messages.is_empty()).then(|| format!(": {}", messages.join("; ")));
    let detail = detail.unwrap_or_default();
    let other = |status: &str| Some(FinishReason::Other(status.to_owned()));
    match status {
        Some("completed") => (Some(FinishReason::Stop), None),
        Some("requires_action") => (Some(FinishReason::ToolCalls), None),
        Some("incomplete" | "budget_exceeded") => (Some(FinishReason::Length), None),
        Some(status @ ("failed" | "cancelled")) => (
            other(status),
            Some(format!("The interaction {status}{detail}")),
        ),
        Some(status @ ("in_progress" | "queued")) => (
            other(status),
            Some(format!("The interaction was read while {status}")),
        ),
        Some(status) => (other(status), None),
        None => (None, Some("The interaction states no status".to_owned())),
    }
}

/// The citation a text item's annotation states: a `url_citation` cites a
/// web page, a `file_citation` a document and its page, a `place_citation`
/// a place by its URL or id. Offsets count bytes of the item's text.
/// Other annotations cite nothing.
fn annotation_citation(annotation: &Value) -> Option<WireCitation> {
    let field = |key: &str| annotation.str(key).map(str::to_owned);
    let (location, title) = match annotation.str("type")? {
        "url_citation" => (SourceLocation::Url { url: field("url")? }, field("title")),
        "file_citation" => {
            let page = annotation
                .u64("page_number")
                .and_then(|page| u32::try_from(page).ok());
            let within = page.map(|page| DocumentRange::Pages(page..page.saturating_add(1)));
            let id = field("document_uri");
            (
                SourceLocation::Document {
                    index: None,
                    id,
                    within,
                },
                field("file_name"),
            )
        }
        "place_citation" => {
            let location = match (field("url"), field("place_id")) {
                (Some(url), _) => SourceLocation::Url { url },
                (None, Some(id)) => SourceLocation::Document {
                    index: None,
                    id: Some(id),
                    within: None,
                },
                (None, None) => return None,
            };
            (location, field("name"))
        }
        _ => return None,
    };
    let mut source = Source::new(location);
    if let Some(title) = title {
        source = source.title(title);
    }
    // Proto3 JSON leaves out a zero start.
    let span = annotation.u64("end_index").map(|end| {
        WireSpan::new(
            annotation.u64("start_index").unwrap_or(0),
            end,
            SpanUnit::Bytes,
        )
    });
    Some(WireCitation::new(span, vec![source]))
}

/// The kind of step a `delta` type belongs to, for a step no `step.start`
/// opened.
fn step_kind(delta: &str) -> &str {
    match delta {
        "text" | "text_annotation_delta" | "image" | "audio" | "document" | "video" => {
            "model_output"
        }
        "thought_summary" | "thought_signature" => "thought",
        "arguments_delta" => "function_call",
        other => other,
    }
}

fn summary_text(item: &Value) -> Option<&str> {
    item.str("text")
        .filter(|_| item.str("type") == Some("text"))
}

fn extends_text(item: &Value, kind: &str) -> bool {
    matches!(kind, "text" | "text_annotation_delta") && item.str("type") == Some("text")
}

/// The streamed arguments supersede the announced ones only at step.stop,
/// and only if the complete fragment sequence parses.
#[derive(Default)]
struct Arguments(String);

impl Arguments {
    fn push<'a>(&mut self, delta: &'a Map<String, Value>) -> Cow<'a, str> {
        let fragment = match delta.get("arguments") {
            Some(Value::String(text)) => Cow::Borrowed(text.as_str()),
            Some(Value::Null) | None => Cow::Borrowed(""),
            Some(other) => Cow::Owned(other.to_string()),
        };
        self.0.push_str(&fragment);
        fragment
    }

    fn finish(self, step: &mut Value) {
        if !self.0.is_empty()
            && let Some(step) = step.as_object_mut()
            && let Ok(args) = crate::json_utils::parse_tool_arguments(&self.0)
        {
            step.insert("arguments".to_owned(), args);
        }
    }
}

/// Write the id, name and announced arguments a call step states.
fn call_fields(
    index: usize,
    step: &Map<String, Value>,
    out: &mut Out<'_, Completion>,
) -> Result<(), ProviderError> {
    let field = |key: &str| step.get(key).and_then(Value::as_str);
    out.fragment(
        Some(index),
        CallFragment {
            id: field("id"),
            name: field("name"),
            arguments: None,
        },
    )?;
    step.get("arguments")
        .map_or(Ok(()), |arguments| out.announce(index, arguments.clone()))
}

/// EOF without `interaction.completed` is truncation, not successful
/// completion, so the decoder has nothing to add at the end of the reply.
impl Decoder<Completion> for InteractionsDecoder {
    type Event = InteractionsEvent;

    /// Classify a frame by its `event_type` tag, or as a whole resource by
    /// its marker keys when it carries no tag. A tagged frame never passes
    /// for a whole resource.
    fn classify(&self, frame: WireFrame) -> WireEvent<InteractionsEvent> {
        wire::classify_or_untagged(
            &frame.as_str(),
            "event_type",
            |tag| KNOWN_EVENT_TYPES.contains(&tag),
            InteractionsEvent::Sse,
            |data| {
                wire::classify_marker_keyed_frame(data, INTERACTION_MARKER_KEYS)
                    .map(InteractionsEvent::Whole)
            },
        )
    }

    fn decode(
        &mut self,
        event: InteractionsEvent,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let SseEvent {
            event_type,
            fields: event,
        } = match event {
            InteractionsEvent::Sse(event) => event,
            InteractionsEvent::Whole(mut interaction) => {
                let steps = match remove_preserving_order(&mut interaction, "steps") {
                    Some(Value::Array(steps)) => steps,
                    _ => Vec::new(),
                };
                for (index, step) in steps.into_iter().enumerate() {
                    self.start(index, step, &mut out)?;
                    self.stop(index, &mut out)?;
                }
                return self.complete(interaction, out);
            }
        };
        let mut event = Value::Object(event);
        let index = |event: &Value| {
            event
                .u64("index")
                .and_then(|index| usize::try_from(index).ok())
                .ok_or_else(|| {
                    ProviderError::Response(format!(
                        "an Interactions `{event_type}` event names no step index"
                    ))
                })
        };
        let malformed = |field: &str| {
            ProviderError::Response(format!(
                "an Interactions `{event_type}` event carries no `{field}` object"
            ))
        };
        let event_id = event.str("event_id").map(str::to_owned);
        let resumable = event_id.is_some() || event_type == "interaction.created";
        match event_type.as_str() {
            "step.start" => match event.get_mut("step").map(Value::take) {
                // A start that states no step leaves its deltas to open it.
                None => {}
                Some(step @ Value::Object(_)) => self.start(index(&event)?, step, &mut out)?,
                Some(_) => return Err(malformed("step")),
            },
            "step.delta" => match event.get_mut("delta").map(Value::take) {
                Some(Value::Object(delta)) => self.delta(index(&event)?, delta, &mut out)?,
                _ => return Err(malformed("delta")),
            },
            "step.stop" => self.stop(index(&event)?, &mut out)?,
            "interaction.created" => {
                let field = |key: &str| {
                    event
                        .at(&format!("/interaction/{key}"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                };
                self.model = field("model").or_else(|| field("agent"));
                self.status = field("status");
                if let Some(id) = field("id") {
                    self.interaction_id = Some(id);
                }
            }
            "interaction.status_update" => {
                if let Some(status) = event.str("status") {
                    self.status = Some(status.to_owned());
                }
            }
            "interaction.completed" => {
                let interaction = match event.get_mut("interaction").map(Value::take) {
                    Some(Value::Object(interaction)) => interaction,
                    _ => Map::new(),
                };
                return self.complete(interaction, out);
            }
            "error" => {
                let Value::Object(mut body) = event else {
                    return Err(ProviderError::from_provider_body(event_type));
                };
                body.insert("event_type".to_owned(), Value::from(event_type));
                return Err(ProviderError::from_provider_body(
                    Value::Object(body).to_string(),
                ));
            }
            _ => {}
        }
        if resumable {
            let cursor = StreamCursor {
                interaction_id: self.interaction_id.clone(),
                event_id,
            };
            out.unknown(cursor.payload());
        }
        Ok(Flow::More)
    }
}

pub mod document;

#[cfg(test)]
mod tests;
