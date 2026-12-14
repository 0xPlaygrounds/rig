//! Generating an assistant turn. A completion decoder writes its reply one
//! provider item at a time, keyed by the item's wire index: the item opens
//! when its first event arrives and takes the next position in the reply,
//! its fragments grow it, and closing it finalizes its block with the
//! provider's item as the block's native. Nothing regroups: blocks keep the
//! order their items opened in. The provider's end of the reply is a
//! [`Finish`], which the fold needs to produce the response.
//!
//! ```
//! use rig_core::operation::Finish;
//! use rig_core::completion::FinishReason;
//!
//! let finish = Finish {
//!     reason: Some(FinishReason::Stop),
//!     ..Finish::default()
//! };
//! assert_eq!(finish.reason, Some(FinishReason::Stop));
//! ```

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use crate::completion::{CompletionRequest, CompletionResponse, FinishReason, Usage};
use crate::error::ProviderError;
use crate::message::citation;
use crate::message::{
    Api, AssistantContent, CallId, CallIds, Image, Opaque, Origin, Reasoning, Text, ToolCall,
    ToolFunction, ToolName,
};
use crate::streaming::{Item, Part, PartKind, StreamEvent};
use crate::telemetry::{GenAiOperation, SpanBuilder, SpanCombinator};
use crate::wire::reply::Note;
use crate::wire::{
    Assembled, Call, Descriptor, Emit, Fold, Mode, Operation, Out, Reply, State, WireCitation,
};

/// Generating an assistant turn, unary or streamed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Completion;

impl Operation for Completion {
    type Request = CompletionRequest;
    type Event = StreamEvent;
    type End = Finish;
    type Response = CompletionResponse;
    type Fold = ReplyFold;
    type Emit = Assembled;

    /// The call's span names the model the request overrides to, when it
    /// names one: every wire honours the override on encode.
    fn fold(request: &Self::Request, call: &mut Call<'_>) -> Self::Fold {
        let telemetry = call
            .wire
            .telemetry
            .map_or(GenAiOperation::Chat, |telemetry| telemetry(call.mode));
        debug_assert!(telemetry.is_completion());
        let replay = call.wire.replay;
        let model = request
            .model
            .as_deref()
            .or(call.wire.model)
            .or_else(|| replay.map(|target| target.model()))
            .unwrap_or_default();
        let span = if let Some(existing) = call.reused_span() {
            existing
        } else {
            SpanBuilder::new(call.wire.name, model, telemetry)
                .streaming(matches!(call.mode, Mode::Streaming))
                .system_instructions(
                    request.system_instructions(),
                    request.record_telemetry_content,
                )
                .build()
        };
        call.instrument(span.clone());
        let api = replay.map_or_else(
            || Api::from(call.wire.name.to_owned()),
            |target| target.api(),
        );
        let mut origin = Origin::new(api, call.wire.name, model);
        // Only a wire that binds items to the context needs it recorded.
        if replay.is_some_and(|target| target.binds_context(model)) {
            origin.context =
                replay.map(|target| crate::completion::history::context_of(request, target, model));
        }
        ReplyFold {
            span,
            facts: call.wire.facts.cloned().unwrap_or_default(),
            wire: replay.is_some_and(|target| target.states_finish_reason()),
            call_id_slot: replay.and_then(|target| target.call_id_slot()),
            catalog_priced: replay.map(|target| target.catalog_priced()),
            blob_slots: replay.map_or(&[], |target| target.blob_slots()),
            accept_unknown_finish: request.accept_unknown_finish_reasons,
            ..ReplyFold::new(origin)
        }
    }

    /// Resolve the model the request addresses once, as the request's
    /// `model`: the one it names, else the wire's. The history is checked
    /// with [`CompletionRequest::validate_message_content`], then
    /// [`adapt`](crate::completion::adapt)ed for that model on the wire's
    /// replay target and checked again. Encoders, the fold and replay all
    /// read the one resolved model. Each option the routed target refuses
    /// is reported first, through
    /// [`options::check`](crate::completion::options::check).
    fn prepare(
        mut request: Self::Request,
        wire: &Descriptor<'_>,
    ) -> Result<Self::Request, ProviderError> {
        let Some(target) = wire.replay else {
            return Err(ProviderError::request(format!(
                "completion wire `{}` names no replay target",
                wire.name
            )));
        };
        // The caller's history is checked as written, so a rejection names
        // its own messages; adapting never empties a message it keeps.
        request.validate_message_content()?;
        // A wire that addresses no model (an interaction read back) leaves
        // it to the reply, which names the model the turn is from.
        request.model = request
            .model
            .take()
            .filter(|model| !model.is_empty())
            .or_else(|| Some(target.model().to_owned()).filter(|model| !model.is_empty()));
        // Every option the wire cannot honour is reported here, before
        // any wire encodes, whatever its encoder does.
        crate::completion::options::check(target, &mut request)?;
        // Message cache points name the history as written; they are moved
        // with it once it is adapted.
        let has_message_cache_points = request.cache_points.iter().any(|point| {
            matches!(
                point,
                crate::completion::CachePoint::Messages(_)
                    | crate::completion::CachePoint::Within { .. }
            )
        });
        let mut documents = (!target.takes_documents())
            .then(|| request.normalized_documents())
            .flatten();
        let written = has_message_cache_points.then(|| request.chat_history.clone());
        let stored = target.continues_stored(&request);
        let model = request.model.as_deref().unwrap_or(target.model());
        // Only a target that binds items to the context reads it.
        let binds = target.binds_context(model) && !target.drops_unbound_items(&request);
        let shape = crate::completion::history::Request {
            model: request.model.as_deref(),
            stored,
            foreign_reasoning: request.foreign_reasoning,
            // A conversation the provider stores holds its own tools, so a
            // continuation that declares none still calls them.
            tools: stored || target.declares_tools(&request),
            context: binds.then(|| crate::completion::history::context_of(&request, target, model)),
        };
        // The history moves into the adapter. Documents join it first, so
        // the adapter's rules apply to them, unless the encoder sends them
        // itself.
        let mut history = std::mem::take(&mut request.chat_history);
        if !target.takes_documents() {
            let docs = if has_message_cache_points {
                documents.clone()
            } else {
                documents.take()
            };
            if let Some(docs) = docs {
                crate::completion::request::insert_after_leading_system(&mut history, docs);
            }
            request.documents.clear();
        }
        // What the model's last request left; another request waits for it.
        let mut kept = wire.prepared.and_then(|prepared| prepared.0.lock().ok());
        let mut fresh = Default::default();
        let memo = kept.as_deref_mut().unwrap_or(&mut fresh);
        let adapted = crate::completion::history::adapt_for(history, target, &shape, memo);
        drop(kept);
        if let Some(written) = written {
            request.cache_points = crate::completion::history::cache_points(
                &request.cache_points,
                &written,
                documents.as_ref(),
                &adapted,
                target,
                &shape,
            );
        }
        request.chat_history = adapted;
        request.validate_message_content()?;
        Ok(request)
    }

    fn clone_request(request: &Self::Request) -> Option<Self::Request> {
        Some(request.clone())
    }

    fn with_model_override(request: &Self::Request, model: &str) -> Option<Self::Request> {
        let mut next = request.clone();
        next.model = Some(model.to_owned());
        Some(next)
    }

    fn request_model(request: &Self::Request) -> Option<&str> {
        request.model.as_deref().filter(|m| !m.is_empty())
    }

    fn request_telemetry(request: &Self::Request) -> crate::telemetry::RequestTelemetry {
        crate::telemetry::RequestTelemetry {
            operation: "chat",
            requested_tier: request.options.service_tier.map(|tier| tier.as_str()),
            question_count: None,
        }
    }

    fn response_telemetry(state: &State<Self>) -> crate::telemetry::ResponseTelemetry {
        let doc = state.document.as_ref().or(state.raw.as_ref());
        let served_tier = doc
            .and_then(|value| {
                value
                    .get("service_tier")
                    .or_else(|| value.pointer("/response/service_tier"))
                    .or_else(|| value.pointer("/usage/service_tier"))
                    .and_then(serde_json::Value::as_str)
            })
            .and_then(crate::telemetry::sanitize_served_tier);
        let usage = state
            .end
            .as_ref()
            .map(|end| &end.usage)
            .or(state.usage.as_ref());
        crate::telemetry::ResponseTelemetry {
            served_tier,
            input_tokens: usage.and_then(|u| u.input_tokens),
            output_tokens: usage.and_then(|u| u.output_tokens),
            cache_read_tokens: usage.and_then(|u| u.cached_input_tokens),
            cache_write_tokens: usage.and_then(|u| u.cache_creation_input_tokens),
        }
    }
}

impl crate::wire::reply::Closing<Completion> for Assembled {
    fn close(
        state: &mut State<Completion>,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
    ) {
        let State {
            fold, end, notes, ..
        } = state;
        notes.extend(end.as_ref().and_then(|end| fold.unknown_finish(end)));
        let cut = end
            .as_ref()
            .and_then(|end| end.reason.as_ref())
            .is_some_and(crate::completion::FinishReason::truncated_output);
        fold.close_open(items, notes, cut);
    }
}

impl Emit<Completion> for Assembled {}

/// What the provider sends when it ends a completion reply.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Finish {
    /// Token usage the provider reported. A counter it did not report is
    /// `None`. A cost the provider reported goes in `usage.cost` and is
    /// kept; without one the fold prices the counters at the catalog's
    /// [`Pricing`](crate::catalog::Pricing) for the request's model, and
    /// leaves the cost `None` when the catalog has no price for it.
    pub usage: Usage,
    /// Why the model stopped, when the provider said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<FinishReason>,
    /// The response id.
    pub response_id: Option<String>,
    /// The model the provider reports.
    pub model: Option<String>,
    /// The provider's report that the turn failed, such as a refusal's
    /// explanation. The turn is then never replayed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// What a provider item becomes when it opens.
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    /// Answer text.
    Text,
    /// Reasoning, possibly withheld by the provider.
    Reasoning {
        /// Whether the provider withheld the text.
        redacted: bool,
    },
    /// An image, its canonical fields stated at open; fragments append
    /// base64 data.
    Image(Image),
    /// A tool call with its id and name.
    Call {
        /// The call's id.
        id: CallId,
        /// The tool's name.
        name: ToolName,
    },
    /// An item with no canonical meaning.
    Opaque {
        /// Whether the item goes back to the model that produced it.
        replay: bool,
    },
}

/// The completion fold. The driver and the handler writer build it; no other
/// code can feed one.
///
/// It is both sides of one reply: the writer state a decoder writes through
/// (the open items by wire index) and the blocks the consumer has taken, in
/// their position.
pub struct ReplyFold {
    span: tracing::Span,
    /// Who the reply is from; the end adds the provider's model and id.
    origin: Origin,
    /// The facts of the wire that answers, which price the reply.
    facts: crate::catalog::ModelFacts,
    // The writer.
    open: BTreeMap<usize, Draft>,
    /// The calls closed as never stated complete, with their wire indices
    /// (which a later item may reuse), held until the reply ends so that
    /// their ends come with it. A reply that never ends leaves them out of
    /// its partial reply, as it does the items still open.
    held: Vec<(usize, Draft)>,
    /// The position of the block each wire index last closed, whose item
    /// [`Out::edit`] may still amend until the reply ends.
    ended: HashMap<usize, usize>,
    next_part: u32,
    call_ids: HashSet<CallId>,
    /// Where the ids rig issues for this reply's calls come from.
    ids: CallIds,
    /// Whether the reply's end must name a finish reason: a wire's fold
    /// whose target states one (a relayed or written reply states its own).
    wire: bool,
    /// Where the wire's call items hold their id ([`ReplayTarget::call_id_slot`]).
    ///
    /// [`ReplayTarget::call_id_slot`]: crate::completion::ReplayTarget::call_id_slot
    call_id_slot: Option<&'static str>,
    /// Whether the catalog prices the reply, as its wire's target answers
    /// ([`ReplayTarget::catalog_priced`]). `None` for a relayed or written
    /// reply, which the registered dialect of its origin's provider answers.
    ///
    /// [`ReplayTarget::catalog_priced`]: crate::completion::ReplayTarget::catalog_priced
    catalog_priced: Option<bool>,
    /// Where the wire's items keep a reasoning blob ([`ReplayTarget::blob_slots`]).
    ///
    /// [`ReplayTarget::blob_slots`]: crate::completion::ReplayTarget::blob_slots
    blob_slots: &'static [&'static str],
    /// Whether the request accepts an unknown finish reason as a normal stop
    /// ([`CompletionRequest::accept_unknown_finish_reasons`]).
    ///
    /// [`CompletionRequest::accept_unknown_finish_reasons`]: field@CompletionRequest::accept_unknown_finish_reasons
    accept_unknown_finish: bool,
    /// The first position whose item closed without the provider stating it
    /// complete. An item there may be the partner a later one needs, so
    /// blocks from it on replay from their canonical fields.
    first_incomplete: Option<usize>,
    /// The calls still open when the provider ended the reply, and those
    /// closed early when the reply was cut, in the order they opened
    /// ([`CompletionResponse::unfinished_calls`]).
    unfinished: Vec<CallId>,
    /// The call the last index-less fragment went to.
    last_call: Option<usize>,
    /// The index of the block a boundary-less wire is streaming.
    run: Option<usize>,
    next_auto: usize,
    /// The wire index of each position, for a wire whose choice follows
    /// its indices ([`Out::order_by_index`]).
    by_index: Option<BTreeMap<usize, usize>>,
    /// The position of the block the choice holds first ([`Out::lead`]).
    lead: Option<usize>,
    // The fold.
    choice: Vec<Option<AssistantContent>>,
    /// The text the consumer took of text and reasoning parts still open,
    /// by position.
    open_text: BTreeMap<usize, AssistantContent>,
}

/// One open provider item.
struct Draft {
    part: Part,
    /// Whether its start was emitted.
    started: bool,
    /// The provider's item as assembled so far; `Null` for none.
    item: serde_json::Value,
    body: Body,
    /// The citations of a text item, resolved when it closes.
    citations: Vec<WireCitation>,
}

/// Whether a closing item keeps its provider item as the block's native.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Closing {
    /// The provider stated the item complete: it becomes the native.
    Complete,
    /// The item never completed: the block has no native, and an opaque
    /// item does not replay.
    Incomplete,
}

enum Body {
    Text(String),
    Image(Image),
    Reasoning {
        text: String,
        redacted: bool,
    },
    Call {
        id: Option<CallId>,
        name: String,
        arguments: Arguments,
    },
    Opaque {
        replay: bool,
    },
}

impl Body {
    fn kind(&self) -> PartKind {
        match self {
            Self::Text(_) => PartKind::Text,
            Self::Reasoning { .. } => PartKind::Reasoning,
            Self::Image(_) => PartKind::Image,
            Self::Call { .. } => PartKind::ToolCall,
            Self::Opaque { .. } => PartKind::Opaque,
        }
    }
}

/// A tool call's argument text as it arrives.
struct Arguments {
    text: String,
    /// How many bytes of `text` the stream has carried.
    streamed: usize,
    overflowed: bool,
    /// False once `text` can no longer be a prefix of a gateway's literal
    /// `null` placeholder, avoiding repeated full-buffer `.trim()` scans.
    maybe_null: bool,
    completeness: crate::json_utils::ObjectCompleteness,
    /// Arguments the provider announced when the call opened, used only
    /// when no fragment arrives.
    announced: Option<serde_json::Value>,
}

impl Default for Arguments {
    fn default() -> Self {
        Self {
            text: String::new(),
            streamed: 0,
            overflowed: false,
            maybe_null: true,
            completeness: crate::json_utils::ObjectCompleteness::default(),
            announced: None,
        }
    }
}

/// The most argument bytes one call accumulates.
const MAX_TOOL_INPUT_BYTES: usize = 32 * 1024 * 1024;

impl Arguments {
    /// Whether this fragment was the first to pass the accumulation bound.
    fn push(&mut self, fragment: &str) -> bool {
        // Some OpenAI-compatible gateways send a literal `null` before the
        // real fragments; a non-blank fragment supersedes it.
        if self.maybe_null && self.text.trim() == "null" && !fragment.trim().is_empty() {
            self.text.clear();
            self.completeness = crate::json_utils::ObjectCompleteness::default();
        }
        if self.text.len().saturating_add(fragment.len()) > MAX_TOOL_INPUT_BYTES {
            return !std::mem::replace(&mut self.overflowed, true);
        }
        self.text.push_str(fragment);
        self.completeness.push(fragment);
        if self.maybe_null && !"null".starts_with(self.text.trim()) {
            self.maybe_null = false;
        }
        false
    }

    /// Replace the accumulated argument text with a provider-restated value.
    fn restate(&mut self, text: &str, started: bool) {
        text.clone_into(&mut self.text);
        // A call not yet started streams the restated text whole.
        self.streamed = if started { text.len() } else { 0 };
        self.maybe_null = "null".starts_with(self.text.trim());
        self.completeness.reset(&self.text);
    }

    /// The call to `name` these arguments make: the announced ones when no
    /// fragment arrived, else the text, read by [`ToolFunction::parse`].
    fn function(&self, name: ToolName) -> ToolFunction {
        if self.text.is_empty()
            && let Some(announced) = &self.announced
        {
            return ToolFunction::new(name, announced.clone());
        }
        let mut function = ToolFunction::parse(name, &self.text);
        if self.overflowed {
            function.invalid_arguments = Some(self.text.clone());
        }
        function
    }

    /// The text the stream has not carried yet, now marked carried. A text
    /// that may still be a gateway's placeholder `null` waits, since the
    /// first real fragment replaces it.
    fn unstreamed(&mut self) -> Option<String> {
        if self.maybe_null && "null".starts_with(self.text.trim()) {
            return None;
        }
        let fragment = self.text.get(self.streamed..)?;
        if fragment.is_empty() {
            return None;
        }
        let fragment = fragment.to_owned();
        self.streamed = self.text.len();
        Some(fragment)
    }

    /// Whether the text is a complete JSON object.
    fn complete(&self) -> bool {
        !self.overflowed
            && self.completeness.is_candidate()
            && crate::json_utils::is_whole_object(&self.text)
    }
}

/// Whether `id` names a call: some providers send `""` or `"null"` for a
/// call they gave no id.
fn stated(id: &str) -> bool {
    !id.is_empty() && id != "null"
}

/// What one fragment of a buffered tool call carries.
#[derive(Debug, Clone, Copy, Default)]
pub struct CallFragment<'a> {
    /// The provider's id for the call.
    pub id: Option<&'a str>,
    /// The tool's name.
    pub name: Option<&'a str>,
    /// A fragment of the argument JSON.
    pub arguments: Option<&'a str>,
}

/// The first index the writer hands out itself ([`Out::fresh_index`]); a
/// provider's wire indices stay below it.
pub const AUTO_INDEX: usize = 1 << 30;

fn not_open(index: usize) -> ProviderError {
    ProviderError::Response(format!(
        "the reply wrote to item {index}, which is not open"
    ))
}

/// Carry what the open call `draft` has not streamed yet: its start once it
/// names a tool, then the argument text since the last fragment. A call
/// that never names a tool stays unseen, as its close drops it.
fn stream_call(items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>, draft: &mut Draft) {
    let Body::Call {
        name, arguments, ..
    } = &mut draft.body
    else {
        return;
    };
    let part = draft.part;
    if !draft.started {
        let Ok(name) = ToolName::new(name.clone()) else {
            return;
        };
        draft.started = true;
        start(items, part, PartKind::ToolCall, Some(name));
    }
    if let Some(json) = arguments.unstreamed() {
        emit(items, StreamEvent::Arguments { part, json });
    }
}

impl ReplyFold {
    /// This fold, issuing its call ids from `seed`.
    #[cfg(test)]
    pub(crate) fn seeded(mut self, seed: u128) -> Self {
        self.ids = CallIds::seeded(seed);
        self
    }

    /// This fold, pricing and validating against `facts`.
    #[cfg(test)]
    pub(crate) fn with_facts(mut self, facts: crate::catalog::ModelFacts) -> Self {
        self.facts = facts;
        self
    }

    /// The writer of a reply from `origin`. The seed of the ids it issues
    /// is drawn here, before the reply's first step.
    pub(crate) fn new(origin: Origin) -> Self {
        Self {
            span: tracing::Span::none(),
            origin,
            facts: crate::catalog::ModelFacts::default(),
            open: BTreeMap::new(),
            held: Vec::new(),
            ended: HashMap::new(),
            next_part: 0,
            call_ids: HashSet::new(),
            ids: CallIds::random(),
            wire: false,
            call_id_slot: None,
            catalog_priced: None,
            blob_slots: &[],
            accept_unknown_finish: false,
            first_incomplete: None,
            unfinished: Vec::new(),
            last_call: None,
            run: None,
            next_auto: AUTO_INDEX,
            by_index: None,
            lead: None,
            choice: Vec::new(),
            open_text: BTreeMap::new(),
        }
    }

    /// The fold of a stream relayed from another fold, which built its
    /// events: it only collects them, and takes its origin from the relay
    /// ([`Self::set_origin`]). Until then it names the relay `label`.
    pub(crate) fn relayed(label: impl Into<String>) -> Self {
        let label = label.into();
        Self::new(Origin::new(label.clone(), label.clone(), label))
    }

    /// Who the reply is from, as the relay or the writer's owner states it.
    pub(crate) fn set_origin(&mut self, origin: Origin) {
        self.origin = origin;
    }

    /// The pricing `facts` give `origin`'s model (the spec the wire was
    /// connected to, else its catalog's entry), or `None` when they list
    /// none or the catalog does not price the wire.
    fn pricing(&self, origin: &Origin) -> Option<crate::catalog::Pricing> {
        let priced = self.catalog_priced.unwrap_or_else(|| {
            crate::providers::registry::ProviderId::catalog(&origin.provider)
                .is_none_or(|id| id.catalog_priced())
        });
        if !priced {
            return None;
        }
        self.facts
            .for_model(&origin.provider, &origin.model)?
            .pricing
            .clone()
    }

    /// The next position in the choice.
    fn next(&mut self) -> Part {
        let part = Part::new(self.next_part);
        self.next_part += 1;
        part
    }

    fn fresh_index(&mut self) -> usize {
        let index = self.next_auto;
        self.next_auto += 1;
        index
    }

    fn draft(&mut self, index: usize) -> Result<&mut Draft, ProviderError> {
        self.open.get_mut(&index).ok_or_else(|| not_open(index))
    }

    pub(crate) fn open_item(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        index: usize,
        block: Block,
        item: serde_json::Value,
    ) -> Result<(), ProviderError> {
        if self.open.contains_key(&index) {
            return Err(ProviderError::Response(format!(
                "the reply opened item {index} twice"
            )));
        }
        let body = match block {
            Block::Text => Body::Text(String::new()),
            Block::Image(image) => Body::Image(image),
            Block::Reasoning { redacted } => Body::Reasoning {
                text: String::new(),
                redacted,
            },
            Block::Call { id, name } => Body::Call {
                id: Some(id),
                name: name.into(),
                arguments: Arguments::default(),
            },
            Block::Opaque { replay } => Body::Opaque { replay },
        };
        self.insert(index, body, item);
        stream_call(items, self.draft(index)?);
        Ok(())
    }

    fn insert(&mut self, index: usize, body: Body, item: serde_json::Value) {
        self.ended.remove(&index);
        let part = self.next();
        if let Some(by_index) = &mut self.by_index {
            by_index.insert(part.index(), index);
        }
        let started = false;
        self.open.insert(
            index,
            Draft {
                part,
                started,
                item,
                body,
                citations: Vec::new(),
            },
        );
    }

    pub(crate) fn push_item(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        notes: &mut Vec<Note>,
        index: usize,
        fragment: &str,
    ) -> Result<(), ProviderError> {
        if fragment.is_empty() {
            return Ok(());
        }
        let draft = self.draft(index)?;
        let part = draft.part;
        let event = match &mut draft.body {
            Body::Text(body) => {
                body.push_str(fragment);
                let text = fragment.to_owned();
                StreamEvent::Text { part, text }
            }
            Body::Reasoning { text: body, .. } => {
                body.push_str(fragment);
                let text = fragment.to_owned();
                StreamEvent::Reasoning { part, text }
            }
            Body::Call {
                name, arguments, ..
            } => {
                let overflowed = arguments.push(fragment).then(|| name.clone());
                stream_call(items, draft);
                notes.extend(overflowed.map(Note::Overflow));
                return Ok(());
            }
            Body::Image(image) => {
                if let crate::message::DocumentSourceKind::Base64(data) = &mut image.data {
                    data.push_str(fragment);
                    return Ok(());
                }
                return Err(ProviderError::Response(format!(
                    "the reply wrote data to the image item {index}, which holds no base64 data"
                )));
            }
            Body::Opaque { .. } => {
                return Err(ProviderError::Response(format!(
                    "the reply wrote text to the opaque item {index}"
                )));
            }
        };
        if !draft.started {
            draft.started = true;
            start(items, part, draft.body.kind(), None);
        }
        emit(items, event);
        Ok(())
    }

    /// The id a call closing now takes, and the provider item it keeps:
    /// `id`, or, when the provider sent none or one an earlier call of the
    /// reply holds, a fresh rig-issued id. A renamed call
    /// keeps no item, since the item names the id it lost; a call sent with
    /// no id keeps its item only on a wire whose items have an id slot,
    /// which replay then fills with the id its result gets.
    fn distinct_call_id(
        &mut self,
        notes: &mut Vec<Note>,
        id: Option<CallId>,
        item: serde_json::Value,
    ) -> (CallId, serde_json::Value) {
        let (id, item) = match id {
            Some(id) if !self.call_ids.contains(&id) => (id, item),
            Some(id) => {
                notes.push(Note::Renamed(id));
                (CallId::Local(self.ids.issue()), serde_json::Value::Null)
            }
            None if self.call_id_slot.is_some() => (CallId::Local(self.ids.issue()), item),
            None => (CallId::Local(self.ids.issue()), serde_json::Value::Null),
        };
        self.call_ids.insert(id.clone());
        (id, item)
    }

    /// Close the item at `index`: its block becomes visible, holding the
    /// provider's item as its native when `closing` says it is complete. A
    /// call the provider never stated complete is held until the reply ends
    /// ([`Self::close_open`]), whichever path closed it: its end comes in the
    /// same step as the reply's, so whoever reads the call's end can read the
    /// reply's, and it is one of the reply's unfinished calls when the reply
    /// was cut.
    fn close_item(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        notes: &mut Vec<Note>,
        index: usize,
        closing: Closing,
    ) -> Result<(), ProviderError> {
        let mut draft = self.open.remove(&index).ok_or_else(|| not_open(index))?;
        // A call streams what it has not yet: its start, if it names a tool,
        // and the argument text since its last fragment.
        stream_call(items, &mut draft);
        if self.run == Some(index) {
            self.run = None;
        }
        if closing == Closing::Incomplete && matches!(draft.body, Body::Call { .. }) {
            self.held.push((index, draft));
        } else {
            self.settle(items, notes, index, draft, (closing, false));
        }
        Ok(())
    }

    /// Make the closed `draft` at `index` a block of the reply.
    fn settle(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        notes: &mut Vec<Note>,
        index: usize,
        draft: Draft,
        (closing, unfinished): (Closing, bool),
    ) {
        self.ended.insert(index, draft.part.index());
        let Draft {
            part,
            started,
            item,
            body,
            citations,
        } = draft;
        let item = match (closing, &body) {
            (Closing::Complete, _) | (Closing::Incomplete, Body::Opaque { .. }) => item,
            (Closing::Incomplete, _) => {
                self.cut_at(part.index());
                serde_json::Value::Null
            }
        };
        let content = match body {
            Body::Text(text) => {
                if text.is_empty() && item.is_null() {
                    return;
                }
                // Resolved at close: a provider may cite a text before its
                // last fragment arrives.
                let mut text = Text::new(text);
                let provider = &self.origin.provider;
                let dropped = citation::attach_in_place(&mut text, true, citations);
                notes.extend(dropped.into_iter().map(|reason| {
                    Note::Citation("dropped a citation", provider.clone(), index, Some(reason))
                }));
                self.with_item(AssistantContent::Text(text), item)
            }
            Body::Reasoning { text, redacted } => {
                if text.is_empty() && !redacted && item.is_null() {
                    return;
                }
                let reasoning = Reasoning {
                    text,
                    redacted,
                    native: None,
                };
                self.with_item(AssistantContent::Reasoning(reasoning), item)
            }
            Body::Image(image) => self.with_item(AssistantContent::Image(image), item),
            Body::Opaque { replay } => AssistantContent::Opaque(Opaque {
                item,
                replay: replay && closing == Closing::Complete,
            }),
            Body::Call {
                id,
                name,
                arguments,
            } => {
                let Ok(name) = ToolName::new(name) else {
                    notes.push(Note::Item(
                        "the provider closed a tool call without a name; nothing can answer it",
                        index,
                    ));
                    return;
                };
                let function = arguments.function(name);
                let (id, item) = self.distinct_call_id(notes, id, item);
                if unfinished {
                    self.unfinished.push(id.clone());
                }
                let call = ToolCall::new(id, function);
                let content = self.with_item(AssistantContent::ToolCall(call), item);
                // A call that streamed no text (none arrived, or only a
                // prefix of a placeholder `null`) states the arguments it
                // ends with, as a whole call would.
                if arguments.streamed == 0
                    && let Some(fragment) = StreamEvent::fragment(part, &content)
                {
                    emit(items, fragment);
                }
                emit(items, StreamEvent::End { part, content });
                return;
            }
        };
        if !started {
            start(items, part, PartKind::of(&content), None);
        }
        emit(items, StreamEvent::End { part, content });
    }

    /// `block` holding `item` as its native, with where it keeps its blob,
    /// unless there is no item.
    fn with_item(&self, block: AssistantContent, item: serde_json::Value) -> AssistantContent {
        if item.is_null() {
            return block;
        }
        let mut block = block.with_native(item);
        if let Some(Some(native)) = block.native_slot() {
            native.find_blob(self.blob_slots);
        }
        block
    }

    /// Edit the item of the block the wire index `index` last closed, while
    /// its end event waits to be taken or once the fold holds it.
    fn edit_ended(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        index: usize,
        edit: impl FnOnce(&mut serde_json::Value),
    ) -> Result<(), ProviderError> {
        let position = *self.ended.get(&index).ok_or_else(|| not_open(index))?;
        let slots = self.blob_slots;
        let content = ended_content(&mut self.choice, items, position);
        if let Some(content) = content {
            if let Some(item) = item_of(content) {
                edit(item);
            }
            if let Some(Some(native)) = content.native_slot() {
                native.find_blob(slots);
            }
        }
        Ok(())
    }

    /// Add `citations` to the text item at `index`, or with `replace` put
    /// them in place of its own. An open item resolves them when it closes;
    /// a closed one, against its final text now, while its end event waits
    /// to be taken or once the fold holds it. Citations for any other item
    /// are dropped with a warning.
    fn cite_item(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        notes: &mut Vec<Note>,
        index: usize,
        citations: Vec<WireCitation>,
        replace: bool,
    ) {
        let provider = &self.origin.provider;
        let dropped = |what, reason| Note::Citation(what, provider.clone(), index, reason);
        const NOT_TEXT: &str = "dropped citations of an item that is not text";
        if let Some(draft) = self.open.get_mut(&index) {
            if !matches!(draft.body, Body::Text(_)) {
                notes.push(dropped(NOT_TEXT, None));
            } else if replace {
                draft.citations = citations;
            } else {
                draft.citations.extend(citations);
            }
            return;
        }
        let Some(position) = self.ended.get(&index).copied() else {
            let what = "dropped citations of an item the reply never opened";
            notes.push(dropped(what, None));
            return;
        };
        let content = ended_content(&mut self.choice, items, position);
        match content {
            Some(AssistantContent::Text(text)) => {
                let reasons = citation::attach_in_place(text, replace, citations);
                let reasons = reasons.into_iter().map(Some);
                notes.extend(reasons.map(|reason| dropped("dropped a citation", reason)));
            }
            _ => notes.push(dropped(NOT_TEXT, None)),
        }
    }

    pub(crate) fn run_item(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        notes: &mut Vec<Note>,
        block: Block,
        fragment: &str,
    ) -> Result<usize, ProviderError> {
        let current = self.run.filter(|index| {
            self.open.get(index).is_some_and(|draft| {
                matches!(
                    (&draft.body, &block),
                    (Body::Text(_), Block::Text)
                        | (
                            Body::Reasoning {
                                redacted: false,
                                ..
                            },
                            Block::Reasoning { redacted: false }
                        )
                )
            })
        });
        let index = match current {
            Some(index) => index,
            None => {
                self.end_run(items, notes)?;
                let index = self.fresh_index();
                self.open_item(items, index, block, serde_json::Value::Null)?;
                self.run = Some(index);
                index
            }
        };
        self.push_item(items, notes, index, fragment)?;
        Ok(index)
    }

    pub(crate) fn end_run(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        notes: &mut Vec<Note>,
    ) -> Result<(), ProviderError> {
        match self.run.take() {
            Some(index) => self.close_item(items, notes, index, Closing::Complete),
            None => Ok(()),
        }
    }

    /// One whole block at the next position, its native kept as given.
    pub(crate) fn write_content(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        notes: &mut Vec<Note>,
        content: AssistantContent,
    ) -> Result<(), ProviderError> {
        let content = match content {
            AssistantContent::ToolCall(mut call) => {
                let (id, _) =
                    self.distinct_call_id(notes, Some(call.id.clone()), serde_json::Value::Null);
                if id != call.id {
                    call.native = None;
                }
                call.id = id;
                AssistantContent::ToolCall(call)
            }
            content => content,
        };
        for event in StreamEvent::whole(self.next(), &content) {
            emit(items, event);
        }
        Ok(())
    }

    /// Close every item still open when the provider ends the reply, and
    /// end the calls held, all in the order they opened. The block a
    /// boundary-less wire was streaming is complete; any other item was
    /// never stated complete, so its block has no native. Calls keep what
    /// their arguments state. A call still open is unfinished; a held call
    /// is unfinished only when the reply was `cut` (its finish truncated
    /// the output), since a finish that did not cut it leaves it a call
    /// the provider sent as it is.
    pub(crate) fn close_open(
        &mut self,
        items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
        notes: &mut Vec<Note>,
        cut: bool,
    ) {
        let mut closing: Vec<(usize, Draft, (Closing, bool))> = std::mem::take(&mut self.held)
            .into_iter()
            .map(|(index, draft)| (index, draft, (Closing::Incomplete, cut)))
            .collect();
        for (index, draft) in std::mem::take(&mut self.open) {
            let complete = self.run.take_if(|run| *run == index).is_some();
            let how = if complete {
                (Closing::Complete, false)
            } else {
                (Closing::Incomplete, true)
            };
            closing.push((index, draft, how));
        }
        closing.sort_by_key(|(_, draft, _)| draft.part);
        for (index, mut draft, how) in closing {
            // A call streams what it has not yet, as when it closes.
            stream_call(items, &mut draft);
            self.settle(items, notes, index, draft, how);
        }
    }

    /// What the log is told of an end whose finish reason rig does not know.
    pub(crate) fn unknown_finish(&self, end: &Finish) -> Option<Note> {
        let Some(FinishReason::Other(reason)) = &end.reason else {
            return None;
        };
        let provider = self.origin.provider.clone();
        Some(Note::UnknownFinish(
            provider,
            reason.clone(),
            self.accept_unknown_finish,
        ))
    }

    /// Record that the item at `position` never completed.
    fn cut_at(&mut self, position: usize) {
        self.first_incomplete = Some(
            self.first_incomplete
                .map_or(position, |first| first.min(position)),
        );
    }

    /// Who the reply is from.
    pub fn origin(&self) -> &Origin {
        &self.origin
    }

    /// What arrived so far as a response: every part that ended, the text
    /// the consumer already took of a text or reasoning part still open,
    /// and the provider's end when it arrived. A reply the provider did not
    /// end is a failed turn: `failure` is the error that ended it, and
    /// without one the caller stopped reading. Unless the provider ended the
    /// reply and the consumer took every part, no block keeps its provider
    /// item.
    pub(crate) fn partial(
        &self,
        end: Option<&Finish>,
        reply: &Reply,
        failure: Option<&ProviderError>,
    ) -> CompletionResponse {
        let mut response =
            self.response(end.cloned().unwrap_or_default(), reply.clone(), Vec::new());
        if end.is_none() {
            // No end arrived to state an error, so the one the fold gives a
            // wire's end with no finish reason does not stand.
            response.error = failure.map(ToString::to_string);
            if failure.is_none() {
                response.aborted = Some(
                    "the caller stopped reading before the provider ended the reply".to_owned(),
                );
            }
        }
        // A turn the consumer has not wholly taken replays only its canonical
        // fields, as pi drops an unfinished turn's provider data: no item of
        // it can then need a partner that never arrived.
        let unfinished =
            end.is_none() || !self.open.is_empty() || self.choice.iter().any(Option::is_none);
        let canonical_from = if unfinished {
            Some(0)
        } else {
            self.first_incomplete
        };
        let parts = self
            .choice
            .iter()
            .enumerate()
            .map(|(index, part)| {
                let part = part.clone().or_else(|| self.open_text.get(&index).cloned());
                (index, part)
            })
            .collect();
        response.choice = self.ordered(parts, canonical_from);
        response
    }

    /// `parts` by position, in wire-index order on a wire that asked for
    /// it and after the lead block, each from position `canonical_from` on
    /// with no provider item.
    fn ordered(
        &self,
        parts: Vec<(usize, Option<AssistantContent>)>,
        canonical_from: Option<usize>,
    ) -> Vec<AssistantContent> {
        let mut parts: Vec<(usize, AssistantContent)> = parts
            .into_iter()
            .filter_map(|(position, part)| {
                let part = part?;
                Some(match canonical_from {
                    Some(first) if position >= first => (position, canonical(part)),
                    _ => (position, part),
                })
            })
            .collect();
        if let Some(by_index) = &self.by_index {
            parts.sort_by_key(|(position, _)| {
                (
                    by_index.get(position).copied().unwrap_or(usize::MAX),
                    *position,
                )
            });
        }
        if let Some(lead) = self.lead {
            parts.sort_by_key(|(position, _)| *position != lead);
        }
        parts.into_iter().map(|(_, part)| part).collect()
    }

    /// The response of `choice`, the reply's parts, ended by `end`.
    fn response(
        &self,
        end: Finish,
        reply: Reply,
        choice: Vec<AssistantContent>,
    ) -> CompletionResponse {
        let Finish {
            usage,
            reason,
            response_id,
            model,
            error,
        } = end;
        use crate::provider_response::reported;
        let mut origin = self.origin.clone();
        let response_model = reported(model);
        named_by_reply(&mut origin, response_model.as_deref());
        origin.response_model = response_model;
        origin.response_id = reported(response_id);
        let usage = match usage.cost {
            Some(_) => usage,
            None => usage.cost(
                self.pricing(&origin)
                    .and_then(|pricing| pricing.cost(&usage)),
            ),
        };
        let error = error.or_else(|| {
            if !self.wire {
                return None;
            }
            match &reason {
                None => Some("the provider ended the reply without a finish reason".to_owned()),
                Some(FinishReason::Length) => None,
                Some(_) if !self.unfinished.is_empty() => Some(
                    "the provider ended the reply with a tool call it never finished".to_owned(),
                ),
                Some(_) => None,
            }
        });
        let mut response = CompletionResponse::new(choice, usage, origin, reply.raw)
            .with_optional_finish_reason(reason)
            .accept_unknown_finish_reasons(self.accept_unknown_finish)
            .with_unfinished_calls(self.unfinished.clone());
        response.error = error;
        response.provider_request_id = reported(reply.provider_request_id);
        response
    }
}

/// `origin` with the model the reply names, `reported`, when the request
/// named none.
fn named_by_reply(origin: &mut Origin, reported: Option<&str>) {
    if origin.model.is_empty()
        && let Some(model) = reported
    {
        model.clone_into(&mut origin.model);
    }
}

/// `block` with no provider item: an opaque item no longer replays.
pub(crate) fn canonical(block: AssistantContent) -> AssistantContent {
    match block {
        AssistantContent::Opaque(opaque) => AssistantContent::Opaque(Opaque {
            replay: false,
            ..opaque
        }),
        block => block.into_canonical(),
    }
}

/// The content of the part at `position` after it ended: its end event
/// while that waits in `items` to be taken, else what the fold holds.
fn ended_content<'a>(
    choice: &'a mut [Option<AssistantContent>],
    items: &'a mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
    position: usize,
) -> Option<&'a mut AssistantContent> {
    items
        .iter_mut()
        .find_map(|item| match item {
            Ok(Item::Event(StreamEvent::End { part, content })) if part.index() == position => {
                Some(content)
            }
            _ => None,
        })
        .or_else(|| choice.get_mut(position).and_then(Option::as_mut))
}

/// The provider item `content` holds, if any.
fn item_of(content: &mut AssistantContent) -> Option<&mut serde_json::Value> {
    let native = match content {
        AssistantContent::Text(text) => text.native.as_mut(),
        AssistantContent::ToolCall(call) => call.native.as_mut(),
        AssistantContent::Reasoning(reasoning) => reasoning.native.as_mut(),
        AssistantContent::Image(image) => image.native.as_mut(),
        AssistantContent::Opaque(opaque) => return Some(&mut opaque.item),
    };
    native.map(|native| &mut native.item)
}

fn emit(items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>, event: StreamEvent) {
    items.push_back(Ok(Item::Event(event)));
}

/// Carry the start of `part`, a tool call's with the tool it names.
fn start(
    items: &mut VecDeque<Result<Item<StreamEvent>, ProviderError>>,
    part: Part,
    kind: PartKind,
    name: Option<ToolName>,
) {
    emit(items, StreamEvent::Start { part, kind, name });
}

/// Merge `delta` into `item`: each string field but `type` appends to the
/// item's string of that key, an array extends the item's array, and any
/// other value replaces the key. A delta kind rig has never seen still
/// lands in the item.
pub fn merge(item: &mut serde_json::Value, delta: &serde_json::Map<String, serde_json::Value>) {
    use serde_json::Value;
    if !item.is_object() {
        *item = Value::Object(serde_json::Map::new());
    }
    let Value::Object(item) = item else {
        return;
    };
    for (key, value) in delta {
        if key == "type" {
            continue;
        }
        match (item.get_mut(key), value) {
            (Some(Value::String(existing)), Value::String(fragment)) => {
                existing.push_str(fragment);
            }
            (Some(Value::Array(existing)), Value::Array(more)) => {
                existing.extend(more.iter().cloned());
            }
            _ => {
                item.insert(key.clone(), value.clone());
            }
        }
    }
}

impl Fold<Completion> for ReplyFold {
    fn absorb(&mut self, event: &StreamEvent) -> Result<(), ProviderError> {
        match event {
            StreamEvent::Start { part, .. } => {
                if self.choice.len() <= part.index() {
                    self.choice.resize(part.index() + 1, None);
                }
            }
            StreamEvent::End { part, content } => {
                if self.choice.len() <= part.index() {
                    self.choice.resize(part.index() + 1, None);
                }
                if let Some(slot) = self.choice.get_mut(part.index()) {
                    *slot = Some(content.clone());
                }
                self.open_text.remove(&part.index());
            }
            StreamEvent::Text { part, text } => {
                if let AssistantContent::Text(open) = self
                    .open_text
                    .entry(part.index())
                    .or_insert_with(|| AssistantContent::text(""))
                {
                    open.text.push_str(text);
                }
            }
            StreamEvent::Reasoning { part, text } => {
                if let AssistantContent::Reasoning(open) = self
                    .open_text
                    .entry(part.index())
                    .or_insert_with(|| AssistantContent::reasoning(""))
                {
                    open.text.push_str(text);
                }
            }
            StreamEvent::Arguments { .. } => {}
        }
        Ok(())
    }

    fn finish(mut self, end: Finish, reply: Reply) -> Result<CompletionResponse, ProviderError> {
        // The parts taken, in their position (in wire-index order on a wire
        // that asked for it, after the lead block); parts from the first
        // incomplete one on keep no provider item.
        let parts = std::mem::take(&mut self.choice).into_iter().enumerate();
        let choice = self.ordered(parts.collect(), self.first_incomplete);
        let response = self.response(end, reply, choice);
        self.span
            .record_response(response.response_id(), response.model(), &response.usage);
        Ok(response)
    }
}

impl<'id> Out<'id, Completion> {
    /// The pricing in the wire's facts for the requested model, else for
    /// `reported`, the model the reply names, for a decoder that prices its
    /// reply itself: its provider bills other counters than the ones it
    /// reports as usage, or splits a price the catalog lists once.
    pub(crate) fn catalog_pricing(
        &self,
        reported: Option<&str>,
    ) -> Option<crate::catalog::Pricing> {
        let shared = &*self.state;
        let mut origin = shared.fold.origin.clone();
        named_by_reply(&mut origin, reported);
        shared.fold.pricing(&origin)
    }

    /// The id of a call the provider named `id`: the provider's, or the
    /// reply's next rig-issued id when `id` is empty. The reply's ids come
    /// from one source seeded when the reply's fold is created, before its
    /// first step, so a step draws no entropy.
    pub fn call_id(&mut self, id: &str) -> CallId {
        let issue = || CallId::Local(self.state.fold.ids.issue());
        crate::message::ProviderCallId::new(id).map_or_else(issue, CallId::Provider)
    }

    /// Open the provider item at wire `index` as `block`: it takes the next
    /// position in the reply. `item` is the item as its first event states
    /// it, the base its deltas merge into; `Null` when the block keeps no
    /// provider item. An index already open is an error.
    pub fn open(
        &mut self,
        index: usize,
        block: Block,
        item: serde_json::Value,
    ) -> Result<(), ProviderError> {
        let (State { fold, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.open_item(items, index, block, item)
    }

    /// Append a fragment to the open item at `index`: text, reasoning, or a
    /// call's argument JSON, by the item's block.
    pub fn push(&mut self, index: usize, fragment: &str) -> Result<(), ProviderError> {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.push_item(items, notes, index, fragment)
    }

    /// Edit the item at `index` in place: apply a delta with [`merge`], or
    /// replace the whole item a provider restates when it finishes.
    /// Until the reply ends, an index whose block already closed edits that
    /// block's item: the terminal backfill of a field the provider states
    /// only at its end.
    pub fn edit(
        &mut self,
        index: usize,
        edit: impl FnOnce(&mut serde_json::Value),
    ) -> Result<(), ProviderError> {
        let (State { fold, .. }, items) = (&mut *self.state, &mut *self.items);
        // A call held at a reused index is the latest closed there.
        let held = fold.held.iter_mut().rev().find(|(at, _)| *at == index);
        match fold.open.get_mut(&index).or(held.map(|(_, draft)| draft)) {
            Some(draft) => {
                edit(&mut draft.item);
                Ok(())
            }
            None => fold.edit_ended(items, index, edit),
        }
    }

    /// Close the item at `index` the provider never stated complete: its
    /// block becomes visible with no native, and an opaque item is kept but
    /// does not replay. Empty text and reasoning are dropped, and so is a
    /// call with no name. A call's arguments are read by
    /// [`ToolFunction::parse`], so malformed ones never fail the reply; a
    /// call that never got an id, or reuses one an earlier call took, gets
    /// one rig issues.
    pub fn close(&mut self, index: usize) -> Result<(), ProviderError> {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.close_item(items, notes, index, Closing::Incomplete)
    }

    /// Close the item at `index` the provider stated complete: [`Self::close`],
    /// with the item as assembled becoming the block's native.
    pub fn finish(&mut self, index: usize) -> Result<(), ProviderError> {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.close_item(items, notes, index, Closing::Complete)
    }

    /// End every item still open as stated complete, for a wire whose end
    /// of reply is the provider's statement that its items are done.
    pub fn finish_open(&mut self) -> Result<(), ProviderError> {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        let mut open: Vec<(Part, usize)> = fold
            .open
            .iter()
            .map(|(index, draft)| (draft.part, *index))
            .collect();
        open.sort();
        for (_, index) in open {
            fold.close_item(items, notes, index, Closing::Complete)?;
        }
        Ok(())
    }

    /// Open and finish the item at `index` in one step: a whole block a
    /// provider states in one piece, `item` its provider item and `text`
    /// its text, reasoning, argument JSON or base64 image data.
    pub fn whole(
        &mut self,
        index: usize,
        block: Block,
        item: serde_json::Value,
        text: &str,
    ) -> Result<(), ProviderError> {
        self.open(index, block, item)?;
        self.push(index, text)?;
        self.finish(index)
    }

    /// Order the response's blocks by wire index rather than by when they
    /// opened, for a wire whose indices are the provider's item order and
    /// whose end may state items it never streamed. Call it before the
    /// first item opens; blocks with no wire index go last.
    pub fn order_by_index(&mut self) {
        let shared = &mut *self.state;
        if shared.fold.by_index.is_none() {
            shared.fold.by_index = Some(BTreeMap::new());
        }
    }

    /// Hold the open item at `index` first in the response whenever it
    /// opened, for a wire that states one block of the turn apart from its
    /// order. Its events keep their arrival order. A turn leads with the
    /// first item named.
    pub fn lead(&mut self, index: usize) -> Result<(), ProviderError> {
        let shared = &mut *self.state;
        let position = shared.fold.draft(index)?.part.index();
        shared.fold.lead.get_or_insert(position);
        Ok(())
    }

    /// Replace the text, reasoning or argument JSON of the open item at
    /// `index` with `text`, the whole of it as the provider restates it at
    /// its end. The fragments already streamed stand and nothing more
    /// streams for them; the block ends holding `text`.
    pub fn restate(&mut self, index: usize, text: &str) -> Result<(), ProviderError> {
        let shared = &mut *self.state;
        let draft = shared.fold.draft(index)?;
        match &mut draft.body {
            Body::Text(body) | Body::Reasoning { text: body, .. } => text.clone_into(body),
            Body::Call { arguments, .. } => {
                arguments.restate(text, draft.started);
            }
            Body::Image(_) | Body::Opaque { .. } => {}
        }
        Ok(())
    }

    /// Write one fragment of a tool call the provider streams, opening the
    /// call at its first fragment. Its id and name may arrive in any
    /// fragment, and the first name it is given stays: the call starts
    /// streaming once it names a tool, carrying
    /// the argument text held until then, and its end states its id. Calls
    /// are told apart by `index` when the wire gives one. A new id under an
    /// index starts a new call once the held call's arguments are a complete
    /// object or when it names a tool: some providers send a fresh id, and
    /// no name, with every chunk of one call. Without an index (`None`, or
    /// the wire's `null`), a fragment with an unseen id opens a call, and one
    /// with no id continues the latest call while its arguments are
    /// incomplete.
    pub fn fragment(
        &mut self,
        index: Option<usize>,
        fragment: CallFragment<'_>,
    ) -> Result<(), ProviderError> {
        let (
            State {
                fold: turn, notes, ..
            },
            items,
        ) = (&mut *self.state, &mut *self.items);
        let new_id = fragment.id.filter(|id| stated(id));
        let index = match index {
            Some(index) => {
                let names = fragment.name.is_some_and(|name| !name.is_empty());
                let held = turn.open.get(&index).and_then(|draft| match &draft.body {
                    Body::Call {
                        id: Some(id),
                        arguments,
                        ..
                    } if new_id.is_some_and(|new| id.wire() != new) => Some(arguments.complete()),
                    _ => None,
                });
                if let Some(complete) = held.filter(|complete| *complete || names) {
                    // Another call took over the index: the one it held ends.
                    let moved = turn.fresh_index();
                    if let Some(draft) = turn.open.remove(&index) {
                        turn.open.insert(moved, draft);
                    }
                    let closing = if complete {
                        Closing::Complete
                    } else {
                        Closing::Incomplete
                    };
                    turn.close_item(items, notes, moved, closing)?;
                }
                index
            }
            None => {
                let owner = new_id.and_then(|new| {
                    turn.open
                        .iter()
                        .find_map(|(index, draft)| match &draft.body {
                            Body::Call { id: Some(id), .. } if id.wire() == new => Some(*index),
                            _ => None,
                        })
                });
                let continues = |last: &usize| {
                    turn.open.get(last).is_some_and(|draft| {
                        matches!(&draft.body, Body::Call { arguments, .. } if !arguments.complete())
                    })
                };
                match (owner, new_id, turn.last_call) {
                    (Some(index), _, _) => index,
                    (None, None, Some(last)) if continues(&last) => last,
                    _ => turn.fresh_index(),
                }
            }
        };
        turn.last_call = Some(index);
        if !turn.open.contains_key(&index) {
            let body = Body::Call {
                id: None,
                name: String::new(),
                arguments: Arguments::default(),
            };
            turn.insert(index, body, serde_json::Value::Null);
        }
        let Body::Call {
            id,
            name,
            arguments,
        } = &mut turn.draft(index)?.body
        else {
            return Err(ProviderError::Response(format!(
                "the reply sent a call fragment for item {index}, which is not a call"
            )));
        };
        if let Some(call_id) = fragment.id.filter(|id| stated(id))
            && id.as_ref().map(CallId::wire).as_deref() != Some(call_id)
        {
            *id = Some(CallId::from_wire(call_id));
        }
        // A call keeps the first name it is given, so the tool its start
        // names is the tool its end names.
        if name.is_empty()
            && let Some(fragment) = fragment.name.filter(|name| !name.is_empty())
        {
            fragment.clone_into(name);
        }
        let overflowed = fragment
            .arguments
            .is_some_and(|fragment| arguments.push(fragment))
            .then(|| name.clone());
        notes.extend(overflowed.map(Note::Overflow));
        stream_call(items, turn.draft(index)?);
        Ok(())
    }

    /// Arguments the provider announced for the call at `index`, used only
    /// if no fragment arrives.
    pub fn announce(
        &mut self,
        index: usize,
        announced: serde_json::Value,
    ) -> Result<(), ProviderError> {
        if let Body::Call { arguments, .. } = &mut self.state.fold.draft(index)?.body {
            arguments.announced = Some(announced);
        }
        Ok(())
    }

    /// An index no provider item uses, for a wire that indexes nothing.
    pub fn fresh_index(&mut self) -> usize {
        self.state.fold.fresh_index()
    }

    /// A fragment on a wire that marks no item boundaries: it continues the
    /// block the last fragment went to while `block` is the same kind, and
    /// otherwise closes that block and opens a new one. Returns the block's
    /// index, for merging its provider item.
    pub fn run(&mut self, block: Block, fragment: &str) -> Result<usize, ProviderError> {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.run_item(items, notes, block, fragment)
    }

    /// Close the block [`Self::run`] is extending, if any: output of
    /// another kind interleaved it.
    pub fn end_run(&mut self) -> Result<(), ProviderError> {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.end_run(items, notes)
    }

    /// Add `citation` to the text item at wire `index`, open or ended. Its
    /// span is resolved to bytes of the text when the item closes, or at
    /// once for an item already closed. A span that does not resolve, or
    /// covers other text than its `quoted`, drops the citation with a
    /// warning, as do citations of an item that is not text: a citation
    /// never fails a reply.
    pub fn cite(&mut self, index: usize, citation: WireCitation) {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.cite_item(items, notes, index, vec![citation], false);
    }

    /// Put `citations` in place of the text item's own, for a provider that
    /// restates them; [`Self::cite`] otherwise.
    pub fn set_citations(&mut self, index: usize, citations: Vec<WireCitation>) {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.cite_item(items, notes, index, citations, true);
    }

    /// A whole block of an already assembled response, at the next
    /// position, its native kept as given.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn content(&mut self, content: AssistantContent) -> Result<(), ProviderError> {
        let (State { fold, notes, .. }, items) = (&mut *self.state, &mut *self.items);
        fold.write_content(items, notes, content)
    }
}

/// The events a stream of `response` would have carried: each part whole,
/// in order, holding the content the response holds.
pub(crate) fn events_of(response: &CompletionResponse) -> Vec<Item<StreamEvent>> {
    let parts = (0..).zip(&response.choice);
    let events = parts.flat_map(|(at, content)| StreamEvent::whole(Part::new(at), content));
    events.map(Item::Event).collect()
}

#[cfg(test)]
mod tests;
