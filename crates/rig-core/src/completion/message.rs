use serde::{Deserialize, Serialize};
use std::{borrow::Cow, convert::Infallible, str::FromStr};

/// A provider-agnostic chat message.
///
/// Messages are role-tagged and may contain one or many content items, including
/// text, images, audio, documents, tool calls, and tool results. Provider modules
/// are responsible for translating these generic messages into provider-native
/// request bodies. That conversion may be lossy when a provider does not support
/// a particular content type.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    /// System message containing instruction text.
    System { content: String },

    /// User message containing one or more content types defined by `UserContent`.
    User { content: Vec<UserContent> },

    /// An assistant turn: its blocks in the order the provider produced
    /// them, and where they came from.
    Assistant(AssistantMessage),
}

pub mod citation;
mod identity;
mod native;

pub use citation::{Citation, DocumentRange, Source, SourceLocation, Span};

pub(crate) use identity::CallIds;
pub use identity::{CallId, EmptyCallId, EmptyToolName, LocalCallId, ProviderCallId, ToolName};
pub(crate) use native::Canonical;
pub use native::{Api, Blob, Fingerprint, Native, Opaque, Origin, StopReason};

/// One assistant turn.
///
/// `content` holds one block per provider output item, in the order the
/// provider produced them. `origin` names the wire, provider and model that
/// produced the turn; a hand-built turn has none and always replays from its
/// canonical fields.
#[non_exhaustive]
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct AssistantMessage {
    /// The blocks, in provider order.
    pub content: Vec<AssistantContent>,
    /// Who produced the turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<Origin>,
    /// How the turn ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopReason>,
}

impl AssistantMessage {
    /// A hand-built turn of `content`: no origin or stop.
    pub fn new(content: Vec<AssistantContent>) -> Self {
        Self {
            content,
            ..Self::default()
        }
    }

    /// The turn a runtime rolls back over: what arrived of a reply from
    /// `origin`, stopped to call tools, since the runtime answers its calls.
    /// `content` keeps only the provider items its fold kept.
    pub fn rolled_back(origin: Option<Origin>, content: Vec<AssistantContent>) -> Self {
        Self {
            content,
            origin,
            stop: Some(StopReason::ToolUse),
        }
    }

    /// The turn a run stopped before the reply ended: kept in history as no
    /// answer, replayed as its text alone.
    pub fn aborted(
        origin: Option<Origin>,
        content: Vec<AssistantContent>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            content,
            origin,
            stop: Some(StopReason::Aborted(reason.into())),
        }
    }

    /// This turn holding `content` in place of its blocks.
    pub fn with_content(mut self, content: Vec<AssistantContent>) -> Self {
        self.content = content;
        self
    }

    /// This turn with `origin` as who produced it.
    pub fn with_origin(mut self, origin: impl Into<Option<Origin>>) -> Self {
        self.origin = origin.into();
        self
    }

    /// This turn with `stop` as how it ended.
    pub fn with_stop(mut self, stop: impl Into<Option<StopReason>>) -> Self {
        self.stop = stop.into();
        self
    }

    /// The tool calls, in order.
    pub fn tool_calls(&self) -> impl Iterator<Item = &ToolCall> {
        self.content
            .iter()
            .filter_map(AssistantContent::as_tool_call)
    }

    /// The text parts, concatenated.
    pub fn text(&self) -> String {
        AssistantContent::concat_text(&self.content)
    }

    /// Whether this generated turn is empty: every part is blank
    /// ([`AssistantContent::is_blank`], the rule replay drops parts by). An
    /// empty turn must not enter history.
    pub fn is_empty_turn(&self) -> bool {
        self.content.iter().all(AssistantContent::is_blank)
    }
}

/// Whether no block of the choice is an answer
/// ([`AssistantContent::is_answer`]): reasoning, provider-only items and
/// blank text are not, even when retained in history.
pub fn turn_delivered_no_answer(choice: &[AssistantContent]) -> bool {
    !choice.iter().any(AssistantContent::is_answer)
}

/// Why a run fails on a turn, or `None` when it goes on. A turn that failed
/// or was stopped ([`StopReason::is_failure`]) runs none of its tool calls.
/// A turn the provider failed ([`StopReason::Error`]) fails even when it
/// holds an answer, so the caller
/// never takes as a success a turn the next request leaves out. A turn that
/// delivered no answer ([`turn_delivered_no_answer`]) also fails when the
/// output budget or a filter cut it (`finish` is truncating). A turn that
/// ended at the token limit with a call is finished, so its call runs.
/// Every runtime reads this one rule.
pub fn turn_failure(
    choice: &[AssistantContent],
    stop: Option<&StopReason>,
    finish: Option<&crate::completion::FinishReason>,
) -> Option<String> {
    if let Some(StopReason::Error(reason) | StopReason::Aborted(reason)) = stop
        && choice.iter().any(|block| block.as_tool_call().is_some())
    {
        return Some(format!(
            "the turn failed, so none of its tool calls ran: {reason}"
        ));
    }
    let answered = !turn_delivered_no_answer(choice);
    if !answered && let Some(finish) = finish.filter(|finish| finish.truncated_output()) {
        return Some(finish.no_answer_message());
    }
    match stop {
        Some(StopReason::Error(reason)) if answered => {
            Some(format!("the provider failed the turn: {reason}"))
        }
        Some(StopReason::Error(reason)) => Some(format!(
            "the provider failed the turn without an answer: {reason}"
        )),
        _ => None,
    }
}

/// User text, tool results, or media. Supported source kinds and media types
/// depend on the target provider.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum UserContent {
    /// Plain text user content.
    Text(Text),
    /// Result of a tool call returned as user-visible context to the model.
    ToolResult(ToolResult),
    /// Image content.
    Image(Image),
    /// Audio content.
    Audio(Audio),
    /// Video content.
    Video(Video),
    /// Document content.
    Document(DocumentContent),
}

/// One block of an assistant turn: one provider output item.
/// Deserialization requires the lowercase `type` tag.
#[non_exhaustive]
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum AssistantContent {
    /// Answer text.
    Text(Text),
    /// A tool call requested by the assistant.
    ToolCall(ToolCall),
    /// Reasoning the model showed.
    Reasoning(Reasoning),
    /// An image the assistant produced.
    Image(Image),
    /// A provider item with no canonical meaning.
    Opaque(Opaque),
}

impl AssistantContent {
    /// Borrow the text of a text block.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(&text.text),
            _ => None,
        }
    }

    /// Borrow the call of a tool-call block.
    pub fn as_tool_call(&self) -> Option<&ToolCall> {
        match self {
            Self::ToolCall(call) => Some(call),
            _ => None,
        }
    }

    /// The text blocks of `parts`, concatenated in order.
    pub fn concat_text(parts: &[Self]) -> String {
        parts.iter().filter_map(Self::as_text).collect()
    }

    /// This block without its provider item: what a different provider can
    /// use, and what its fingerprint covers. For typed blocks, copies the
    /// canonical fields without copying the native provider item; opaque
    /// blocks are cloned unchanged.
    pub fn canonical(&self) -> Self {
        match self {
            Self::Text(text) => Self::Text(Text {
                text: text.text.clone(),
                citations: text.citations.clone(),
                native: None,
            }),
            Self::ToolCall(call) => {
                Self::ToolCall(ToolCall::new(call.id.clone(), call.function.clone()))
            }
            Self::Reasoning(reasoning) => Self::Reasoning(Reasoning {
                text: reasoning.text.clone(),
                redacted: reasoning.redacted,
                native: None,
            }),
            Self::Image(image) => Self::Image(Image {
                data: image.data.clone(),
                media_type: image.media_type.clone(),
                detail: image.detail.clone(),
                native: None,
            }),
            Self::Opaque(opaque) => Self::Opaque(opaque.clone()),
        }
    }

    /// [`Self::canonical`], taking the block.
    pub fn into_canonical(mut self) -> Self {
        if let Some(native) = self.native_slot() {
            *native = None;
        }
        self
    }

    /// Whether the block answers the user: text that is not blank, a call
    /// or an image. Reasoning and provider-only items are not an answer.
    pub fn is_answer(&self) -> bool {
        match self {
            Self::Text(text) => !text.text.trim().is_empty(),
            Self::ToolCall(_) | Self::Image(_) => true,
            Self::Reasoning(_) | Self::Opaque(_) => false,
        }
    }

    /// Whether the block has nothing to send, so replay drops it: blank text
    /// or reasoning, and redacted reasoning, without a provider item that is
    /// still current (with one, its identity pairs it with what follows, so
    /// it replays whatever its text), and an opaque item that does not
    /// replay.
    pub fn is_blank(&self) -> bool {
        match self {
            Self::Opaque(opaque) => !opaque.replay,
            _ => self.canonical_blank() && self.native_item().is_none(),
        }
    }

    /// Whether the block has nothing to send outside its native wire.
    pub(super) fn canonical_blank(&self) -> bool {
        match self {
            Self::Text(text) => text.text.trim().is_empty(),
            Self::Reasoning(reasoning) => reasoning.redacted || reasoning.text.trim().is_empty(),
            Self::Opaque(_) => true,
            Self::ToolCall(_) | Self::Image(_) => false,
        }
    }

    /// The fingerprint of the block's canonical fields, through a fixed,
    /// versioned projection rather than the block's serde layout, so a field
    /// added to a canonical type never stales stored items. A rig-issued
    /// call id counts as one placeholder: rig issues a fresh id each time it
    /// decodes a call the provider sent without one.
    pub fn fingerprint(&self) -> Fingerprint {
        // Projection v1 of the canonical fields, as a JSON array. An image's
        // media type and detail serialize as strings and its data as
        // `{"type", "value"}` (keys in order, no floats), so only call
        // arguments need `Canonical`.
        match self {
            Self::Text(text) => Fingerprint::of_canonical(&("v1", "text", &text.text)),
            Self::Reasoning(reasoning) => {
                Fingerprint::of_canonical(&("v1", "reasoning", &reasoning.text, reasoning.redacted))
            }
            Self::ToolCall(call) => call.fingerprint(),
            Self::Image(image) => Fingerprint::of_canonical(&(
                "v1",
                "image",
                &image.media_type,
                &image.detail,
                &image.data,
            )),
            Self::Opaque(_) => Fingerprint::of_canonical(&("v1", "opaque")),
        }
    }

    pub(crate) fn native_slot(&mut self) -> Option<&mut Option<Native>> {
        match self {
            Self::Text(text) => Some(&mut text.native),
            Self::ToolCall(call) => Some(&mut call.native),
            Self::Reasoning(reasoning) => Some(&mut reasoning.native),
            Self::Image(image) => Some(&mut image.native),
            Self::Opaque(_) => None,
        }
    }

    /// The provider item this block was decoded from, held for its current
    /// canonical form. An [`Opaque`] block has no separate item.
    pub fn with_native(mut self, item: serde_json::Value) -> Self {
        let fingerprint = self.fingerprint();
        let baseline = match &self {
            Self::ToolCall(call) => call.baseline(),
            _ => None,
        };
        if let Some(native) = self.native_slot() {
            *native = Some(Native {
                item,
                fingerprint,
                baseline,
                edited: false,
                blob_slot: None,
            });
        }
        self
    }

    /// The provider item, including stale data that must not cross wires.
    pub(super) fn provider_item(&self) -> Option<&Native> {
        match self {
            Self::Text(text) => text.native.as_ref(),
            Self::ToolCall(call) => call.native.as_ref(),
            Self::Reasoning(reasoning) => reasoning.native.as_ref(),
            Self::Image(image) => image.native.as_ref(),
            Self::Opaque(_) => None,
        }
    }

    /// The provider item the block holds, and whether it is still current
    /// (the block is what it was decoded from).
    pub(crate) fn native(&self) -> Option<(&serde_json::Value, bool)> {
        let native = self.provider_item()?;
        let current = match self {
            Self::ToolCall(call) => call.native_is_current(native),
            _ => !native.edited && native.fingerprint == self.fingerprint(),
        };
        Some((&native.item, current))
    }

    /// The provider item, while the block is still what it was decoded
    /// from. An edited block has none: encoders rebuild it.
    pub fn native_item(&self) -> Option<&serde_json::Value> {
        self.native()
            .and_then(|(item, current)| current.then_some(item))
    }
}

/// Reasoning the model showed: its text, or a redacted block with none.
/// Signatures, encrypted payloads and ids are provider data and live in
/// `native`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct Reasoning {
    /// The reasoning text, summaries included.
    pub text: String,
    /// Whether the provider withheld the text.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub redacted: bool,
    /// The provider item this block was decoded from.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lenient"
    )]
    pub native: Option<Native>,
}

impl Reasoning {
    /// Reasoning text with no provider item.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }
}

/// The result of a tool call, sent back to the model.
///
/// Build it from the call it answers with [`ToolCall::result`], so its id
/// and name match the call.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ToolResult {
    /// The id of the answered call.
    pub call: CallId,
    /// Executed tool name, which may differ from the model-requested name after
    /// hook repair. Required for provider replay independently of call identity.
    pub name: ToolName,
    /// One or more content items produced by the tool.
    pub content: Vec<ToolResultContent>,
    /// Whether the tool failed, was refused, or never ran: `content` then
    /// says why.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_error: bool,
}

/// Describes one typed item in a tool result.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ToolResultContent {
    /// Literal text. Providers must not reinterpret it as structured JSON.
    Text(Text),
    /// An image supplied explicitly by the tool.
    Image(Image),
    /// Structured JSON supplied explicitly by the tool runtime.
    Json {
        /// The structured value.
        value: serde_json::Value,
    },
}

impl ToolResultContent {
    /// Borrow literal text content.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(&text.text),
            Self::Image(_) | Self::Json { .. } => None,
        }
    }

    /// Borrow structured JSON content.
    pub fn as_json(&self) -> Option<&serde_json::Value> {
        match self {
            Self::Json { value } => Some(value),
            Self::Text(_) | Self::Image(_) => None,
        }
    }

    /// The content as text: literal text, JSON as its compact text, and an
    /// image as `image`.
    pub fn to_text(&self, image: &str) -> String {
        match self {
            Self::Text(text) => text.text.clone(),
            Self::Json { value } => value.to_string(),
            Self::Image(_) => image.to_owned(),
        }
    }

    /// Decodes the content as `T`: structured JSON directly, and text parsed
    /// as JSON, since many tools return JSON as text. An image, or text that
    /// is not `T`'s JSON, is an error. The content itself is unchanged.
    ///
    /// ```
    /// use rig_core::message::ToolResultContent;
    ///
    /// let text = ToolResultContent::text(r#"{"count": 3}"#);
    /// let json = ToolResultContent::Json { value: serde_json::json!({"count": 3}) };
    /// for content in [text, json] {
    ///     let value: serde_json::Value = content.deserialize_json()?;
    ///     assert_eq!(value["count"], 3);
    /// }
    /// # Ok::<(), serde_json::Error>(())
    /// ```
    pub fn deserialize_json<T>(&self) -> Result<T, serde_json::Error>
    where
        T: serde::de::DeserializeOwned,
    {
        match self {
            Self::Json { value } => crate::json_utils::from_value(value),
            Self::Text(text) => serde_json::from_str(&text.text),
            Self::Image(_) => Err(<serde_json::Error as serde::de::Error>::custom(
                "an image tool result is not JSON",
            )),
        }
    }
}

/// A tool call: its id, and the function and arguments requested.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ToolCall {
    /// The call's one identity: the provider's id, or one rig issued when
    /// the provider sent none.
    pub id: CallId,
    /// Function name and JSON arguments requested by the model.
    pub function: ToolFunction,
    /// The provider item this call was decoded from.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lenient"
    )]
    pub native: Option<Native>,
}

impl ToolCall {
    /// The id the fingerprint and the projection see: every local id is one
    /// placeholder.
    fn fingerprint_id(&self) -> &str {
        match &self.id {
            CallId::Provider(id) => id.as_str(),
            CallId::Local(_) => "~local",
        }
    }

    fn fingerprint(&self) -> Fingerprint {
        Fingerprint::of_canonical(&(
            "v1",
            "call",
            self.fingerprint_id(),
            self.function.name.as_str(),
            native::Canonical(&self.function.arguments),
            &self.function.invalid_arguments,
        ))
    }

    fn native_is_current(&self, native: &Native) -> bool {
        !native.edited
            && match &native.baseline {
                Some(baseline) => native::matches_baseline(baseline, &self.projection()),
                None => native.fingerprint == self.fingerprint(),
            }
    }

    fn baseline(&self) -> Option<serde_json::Value> {
        fn has_float(value: &serde_json::Value) -> bool {
            match value {
                serde_json::Value::Number(number) => number.is_f64(),
                serde_json::Value::Array(values) => values.iter().any(has_float),
                serde_json::Value::Object(fields) => fields.values().any(has_float),
                _ => false,
            }
        }
        self.function
            .arguments
            .values()
            .any(has_float)
            .then(|| native::baseline(self.projection()))
    }

    fn projection(&self) -> serde_json::Value {
        serde_json::json!([
            "v1",
            "call",
            self.fingerprint_id(),
            self.function.name.as_str(),
            self.function.arguments,
            self.function.invalid_arguments,
        ])
    }

    /// Rename a replayed call. Only a current item with a rewritable id slot
    /// can remain current under the new id.
    pub(crate) fn renamed(&self, id: CallId, rewritable: bool) -> Self {
        let mut call = Self::new(id, self.function.clone());
        call.native = self.native.clone().map(|mut native| {
            if rewritable && self.native_is_current(&native) {
                native.fingerprint = call.fingerprint();
                native.baseline = call.baseline();
            } else {
                native.edited = true;
            }
            native
        });
        call
    }

    /// A call with `id` and no provider item.
    pub fn new(id: CallId, function: ToolFunction) -> Self {
        Self {
            id,
            function,
            native: None,
        }
    }

    /// A call the provider identified by `wire_id`; rig issues an id when it
    /// is empty.
    pub fn from_wire(wire_id: impl Into<String>, function: ToolFunction) -> Self {
        Self::new(CallId::from_wire(wire_id), function)
    }

    /// The result answering this call: its id and name, and `content`.
    pub fn result(&self, content: Vec<ToolResultContent>) -> ToolResult {
        ToolResult {
            call: self.id.clone(),
            name: self.function.name.clone(),
            content,
            is_error: false,
        }
    }

    /// The result answering this call with what its tool did: the output
    /// the model reads, an error result for anything but a success.
    pub fn answer(&self, result: &crate::tool::ToolResult) -> ToolResult {
        ToolResult {
            is_error: !result.is_success(),
            ..self.result(result.output().clone().into_content())
        }
    }
}

impl Serialize for ToolCall {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Stored<'a> {
            id: &'a CallId,
            function: &'a ToolFunction,
            #[serde(skip_serializing_if = "Option::is_none")]
            native: Option<std::borrow::Cow<'a, Native>>,
        }

        let native = self.native.as_ref().map(|native| {
            // Record staleness before parsing can collapse adjacent floats.
            // The attachment baseline itself is never regenerated on save.
            if self.native_is_current(native) {
                std::borrow::Cow::Borrowed(native)
            } else {
                let mut stale = native.clone();
                stale.edited = true;
                std::borrow::Cow::Owned(stale)
            }
        });
        Stored {
            id: &self.id,
            function: &self.function,
            native,
        }
        .serialize(serializer)
    }
}

/// A tool function to call: its name and its arguments, always a JSON
/// object.
///
/// Arguments the model sent that are not an object are kept as text in
/// `invalid_arguments`, with `arguments` holding what could be read of them
/// (`{}` when nothing could), so a malformed call never fails a reply and
/// every wire receives an object.
///
/// ```
/// use rig_core::message::{ToolFunction, ToolName};
///
/// let name = ToolName::new("search")?;
/// let call = ToolFunction::parse(name.clone(), r#"{"q": "ab"#);
/// assert_eq!(call.arguments["q"], "ab");
/// assert_eq!(call.invalid_arguments.as_deref(), Some(r#"{"q": "ab"#));
///
/// let call = ToolFunction::new(name, serde_json::json!("{\"q\":1}"));
/// assert_eq!(call.arguments["q"], 1);
/// assert!(call.invalid_arguments.is_none());
/// # Ok::<(), rig_core::message::EmptyToolName>(())
/// ```
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ToolFunction {
    /// Tool/function name to invoke.
    pub name: ToolName,
    /// The arguments.
    pub arguments: serde_json::Map<String, serde_json::Value>,
    /// The arguments as the model sent them, when they were not a JSON
    /// object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_arguments: Option<String>,
}

impl ToolFunction {
    /// A call to `name` with `arguments`. An object is kept; a string
    /// holding an object is unwrapped once; `null` is `{}`; anything else is
    /// `{}` with its JSON text in `invalid_arguments`.
    pub fn new(name: ToolName, arguments: serde_json::Value) -> Self {
        use serde_json::Value;
        let (arguments, invalid_arguments) = match arguments {
            Value::Object(arguments) => (arguments, None),
            Value::Null => (serde_json::Map::new(), None),
            Value::String(text) => {
                return Self::parse(name, &text);
            }
            other => (serde_json::Map::new(), Some(other.to_string())),
        };
        Self {
            name,
            arguments,
            invalid_arguments,
        }
    }

    /// A call to `name` with the argument JSON `text`. Blank text is `{}`.
    /// Text that is not an object keeps what a cut-off object still states,
    /// or `{}`, and is kept in `invalid_arguments`. A string holding an
    /// object is unwrapped once.
    pub fn parse(name: ToolName, text: &str) -> Self {
        use serde_json::Value;
        let parsed = crate::json_utils::parse_tool_arguments(text);
        let (arguments, invalid) = match parsed {
            Ok(Value::Object(arguments)) => (arguments, false),
            Ok(Value::Null) => (serde_json::Map::new(), false),
            Ok(Value::String(inner)) => match serde_json::from_str(&inner) {
                Ok(Value::Object(arguments)) => (arguments, false),
                _ => (serde_json::Map::new(), true),
            },
            Ok(_) => (serde_json::Map::new(), true),
            Err(_) => (
                crate::json_utils::parse_partial_object(text).unwrap_or_default(),
                true,
            ),
        };
        Self {
            name,
            arguments,
            invalid_arguments: invalid.then(|| text.to_owned()),
        }
    }

    /// The arguments as a JSON value.
    pub fn arguments_value(&self) -> serde_json::Value {
        serde_json::Value::Object(self.arguments.clone())
    }

    /// The arguments object as JSON text, as [`Self::arguments_value`]
    /// prints, without copying it.
    pub fn arguments_json(&self) -> String {
        serde_json::to_string(&self.arguments).unwrap_or_default()
    }

    /// The arguments as JSON text: what the model sent when it was not an
    /// object, else the object.
    pub fn raw_arguments(&self) -> String {
        self.invalid_arguments
            .clone()
            .unwrap_or_else(|| self.arguments_json())
    }
}

impl<'de> Deserialize<'de> for ToolFunction {
    /// Arguments stored in any JSON shape are read through
    /// [`ToolFunction::new`], so a history saved before arguments were
    /// always objects still loads.
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Repr {
            name: ToolName,
            #[serde(default)]
            arguments: serde_json::Value,
            #[serde(default)]
            invalid_arguments: Option<String>,
        }
        let Repr {
            name,
            arguments,
            invalid_arguments,
        } = Repr::deserialize(deserializer)?;
        let mut function = Self::new(name, arguments);
        if invalid_arguments.is_some() {
            function.invalid_arguments = invalid_arguments;
        }
        Ok(function)
    }
}

/// Text. On an assistant turn, `native` holds the provider item the block
/// was decoded from, and [`Text::citations`] what the provider says supports
/// it; user and tool-result text leave both empty.
#[non_exhaustive]
#[derive(Default, Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(from = "TextRepr")]
pub struct Text {
    /// Text content.
    pub text: String,
    /// The citations and the fingerprint of the text they fit; read through
    /// [`Text::citations`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    citations: Option<citation::Citations>,
    /// The provider item this block was decoded from.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lenient"
    )]
    pub native: Option<Native>,
}

/// A stored field, or `None` when it cannot be read, such as a `native`
/// fingerprinted by an earlier projection: the item then loads with its
/// canonical fields and replays from them.
fn lenient<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(value.and_then(|value| crate::json_utils::from_value(&value).ok()))
}

/// A stored [`Text`], read leniently: unreadable citations or native load
/// as none.
#[derive(Deserialize)]
struct TextRepr {
    text: String,
    #[serde(default, deserialize_with = "lenient")]
    citations: Option<citation::Citations>,
    #[serde(default, deserialize_with = "lenient")]
    native: Option<Native>,
}

impl From<TextRepr> for Text {
    fn from(repr: TextRepr) -> Self {
        let TextRepr {
            text,
            citations,
            native,
        } = repr;
        Self {
            text,
            citations,
            native,
        }
        .checked()
    }
}

impl Text {
    /// Text with no provider item and no citations.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            citations: None,
            native: None,
        }
    }

    /// Returns the inner text string.
    pub fn text(&self) -> &str {
        &self.text
    }
}

impl std::fmt::Display for Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { text, .. } = self;
        write!(f, "{text}")
    }
}

/// Image content containing image data and metadata about it. On an
/// assistant turn, `native` holds the provider item it was decoded from.
#[derive(Default, Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Image {
    /// Image source data.
    pub data: DocumentSourceKind,
    /// Image media type, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<ImageMediaType>,
    /// Provider-specific image detail preference.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<ImageDetail>,
    /// The provider item this image was decoded from.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lenient"
    )]
    pub native: Option<Native>,
}

impl Image {
    pub(crate) fn link(&self) -> Option<MediaLink<'_>> {
        self.data.link(self.media_type.as_ref())
    }
}

/// Where a file's bytes are; never the content as text.
#[derive(Debug, Deserialize, Serialize, Clone, PartialEq, Default)]
#[serde(tag = "type", content = "value", rename_all = "camelCase")]
pub enum DocumentSourceKind {
    /// A file URL/URI.
    Url(String),
    /// A base-64 encoded string.
    #[serde(alias = "string")]
    Base64(String),
    /// A provider-side uploaded file identifier.
    FileId(String),
    /// Raw bytes
    Raw(Vec<u8>),
    #[default]
    /// An unknown file source (there's nothing there).
    Unknown,
}

impl DocumentSourceKind {
    /// Create a URL-backed source.
    pub fn url(url: impl Into<String>) -> Self {
        Self::Url(url.into())
    }

    /// Create a base64-backed source.
    pub fn base64(base64_string: impl Into<String>) -> Self {
        Self::Base64(base64_string.into())
    }

    /// Create a provider file ID-backed source.
    pub fn file_id(file_id: impl Into<String>) -> Self {
        Self::FileId(file_id.into())
    }

    pub(crate) fn link(&self, media_type: Option<&impl MimeType>) -> Option<MediaLink<'_>> {
        match self {
            Self::Url(url) => Some(MediaLink::Url(url)),
            Self::Base64(data) => Some(MediaLink::Inline(data, media_type?.to_mime_type())),
            _ => None,
        }
    }
}

/// A URL or typed inline data. Checking a link never builds the data URI.
pub(crate) enum MediaLink<'a> {
    Url(&'a str),
    Inline(&'a str, &'static str),
}

impl MediaLink<'_> {
    pub(crate) fn url(self) -> String {
        match self {
            Self::Url(url) => url.to_owned(),
            Self::Inline(data, mime) => format!("data:{mime};base64,{data}"),
        }
    }
}

impl std::fmt::Display for DocumentSourceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Url(string) | Self::Base64(string) | Self::FileId(string) => f.write_str(string),
            Self::Raw(_) => f.write_str("<binary data>"),
            Self::Unknown => f.write_str("<unknown>"),
        }
    }
}

/// Audio content containing audio data and metadata about it.
#[derive(Default, Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Audio {
    /// Audio source data.
    pub data: DocumentSourceKind,
    /// Audio media type, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<AudioMediaType>,
}

/// Video content containing video data and metadata about it.
#[derive(Default, Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Video {
    /// Video source data.
    pub data: DocumentSourceKind,
    /// Video media type, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<VideoMediaType>,
    /// Provider-specific video fields, a JSON object (Gemini's
    /// `video_metadata`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additional_params: Option<serde_json::Value>,
}

/// A document's content: its own text, or where its file's bytes are.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "camelCase")]
pub enum DocumentData {
    /// The document's own UTF-8 text; every wire sends it as text.
    #[serde(alias = "string")]
    Text(String),
    /// Where the document's bytes are.
    #[serde(untagged)]
    File(DocumentSourceKind),
}

impl Default for DocumentData {
    fn default() -> Self {
        Self::File(DocumentSourceKind::Unknown)
    }
}

impl From<DocumentSourceKind> for DocumentData {
    fn from(source: DocumentSourceKind) -> Self {
        Self::File(source)
    }
}

/// Document content containing document data and metadata about it.
#[derive(Default, Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DocumentContent {
    /// Document content.
    pub data: DocumentData,
    /// Document media type, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_type: Option<DocumentMediaType>,
    /// Provider-specific document fields, a JSON object (Anthropic's
    /// `title`, `context` and `citations`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additional_params: Option<serde_json::Value>,
}

/// A wire attachment, borrowing its payload unless it needed decoding.
pub(crate) enum Attachment<'a> {
    Text(Cow<'a, str>),
    Id(&'a str),
    Link(MediaLink<'a>),
}

impl DocumentContent {
    /// Explicit text, file IDs and PDFs. A wire that can infer the file type
    /// from a URL may also admit URLs not declared as PDFs.
    pub(crate) fn attachment(&self, infer_url: bool) -> Option<Attachment<'_>> {
        use DocumentSourceKind::{FileId, Url};
        match &self.data {
            DocumentData::Text(text) => Some(Attachment::Text(Cow::Borrowed(text))),
            DocumentData::File(FileId(id)) => Some(Attachment::Id(id)),
            DocumentData::File(Url(url)) if infer_url => {
                Some(Attachment::Link(MediaLink::Url(url)))
            }
            DocumentData::File(source) if self.media_type == Some(DocumentMediaType::PDF) => {
                source.link(self.media_type.as_ref()).map(Attachment::Link)
            }
            DocumentData::File(_) => None,
        }
    }

    /// Explicit text or typed non-PDF data that decodes as UTF-8.
    pub(crate) fn text(&self) -> Option<Cow<'_, str>> {
        use base64::{Engine as _, prelude::BASE64_STANDARD};
        match &self.data {
            DocumentData::Text(text) => Some(Cow::Borrowed(text)),
            DocumentData::File(DocumentSourceKind::Base64(data))
                if !matches!(self.media_type, None | Some(DocumentMediaType::PDF)) =>
            {
                let bytes = BASE64_STANDARD.decode(data).ok()?;
                String::from_utf8(bytes).ok().map(Cow::Owned)
            }
            DocumentData::File(_) => None,
        }
    }
}

/// Describes the image media type of the content. Not every provider supports every media type.
/// Convertible to and from MIME type strings.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ImageMediaType {
    JPEG,
    PNG,
    GIF,
    WEBP,
    HEIC,
    HEIF,
    SVG,
}

/// Describes the document media type of the content. Not every provider supports every media type.
/// Includes also programming languages as document types for providers who support code running.
/// Convertible to and from MIME type strings.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum DocumentMediaType {
    PDF,
    TXT,
    RTF,
    HTML,
    CSS,
    MARKDOWN,
    CSV,
    XML,
    Javascript,
    Python,
}

impl ImageMediaType {
    /// The image type encoded `bytes` start with, by their magic bytes:
    /// PNG, JPEG, GIF or WebP, the formats every image-taking provider
    /// reads. `None` for anything else.
    ///
    /// ```
    /// use rig_core::message::ImageMediaType;
    ///
    /// assert_eq!(ImageMediaType::sniff(b"GIF89a..."), Some(ImageMediaType::GIF));
    /// assert_eq!(ImageMediaType::sniff(b"plain text"), None);
    /// ```
    pub fn sniff(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some(Self::PNG)
        } else if bytes.starts_with(b"\xff\xd8\xff") {
            Some(Self::JPEG)
        } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            Some(Self::GIF)
        } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP".as_slice()) {
            Some(Self::WEBP)
        } else {
            None
        }
    }

    /// The usual file extension of the type, without the dot.
    pub fn extension(&self) -> &'static str {
        match self {
            Self::JPEG => "jpg",
            Self::PNG => "png",
            Self::GIF => "gif",
            Self::WEBP => "webp",
            Self::HEIC => "heic",
            Self::HEIF => "heif",
            Self::SVG => "svg",
        }
    }
}

/// Describes the audio media type of the content. Not every provider supports every media type.
/// Convertible to and from MIME type strings.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum AudioMediaType {
    WAV,
    MP3,
    AIFF,
    AAC,
    OGG,
    FLAC,
    M4A,
    PCM16,
    PCM24,
}

/// Describes the video media type of the content. Not every provider supports every media type.
/// Convertible to and from MIME type strings.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum VideoMediaType {
    AVI,
    MP4,
    MPEG,
    MOV,
    WEBM,
}

/// The resolution a wire that takes one reads an image at. Wires without the
/// setting ignore it.
#[derive(Default, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ImageDetail {
    Low,
    High,
    #[default]
    Auto,
    Original,
    /// Any provider-specific resolution string not listed above.
    Other(String),
}

impl ImageDetail {
    /// Wire string representation of this detail level.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Auto => "auto",
            Self::Original => "original",
            Self::Other(value) => value.as_str(),
        }
    }
}

impl Serialize for ImageDetail {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ImageDetail {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        if raw.trim().is_empty() {
            return Err(serde::de::Error::custom(
                "image detail must not be empty or whitespace",
            ));
        }
        Ok(match raw.as_str() {
            "low" => Self::Low,
            "high" => Self::High,
            "auto" => Self::Auto,
            "original" => Self::Original,
            _ => Self::Other(raw),
        })
    }
}

impl Message {
    /// The text of a final answer: the text parts of the model's message,
    /// joined by blank lines and trimmed. `None` when this is not the
    /// model's message, still asks for tool calls, or has no text.
    ///
    /// ```
    /// use rig_core::message::Message;
    ///
    /// assert_eq!(Message::assistant(" Done. ").final_answer().as_deref(), Some("Done."));
    /// assert_eq!(Message::user("Done.").final_answer(), None);
    /// ```
    pub fn final_answer(&self) -> Option<String> {
        let Message::Assistant(reply) = self else {
            return None;
        };
        if reply.tool_calls().next().is_some() {
            return None;
        }
        let parts: Vec<&str> = reply
            .content
            .iter()
            .filter_map(AssistantContent::as_text)
            .collect();
        let text = parts.join("\n\n");
        let text = text.trim();
        (!text.is_empty()).then(|| text.to_owned())
    }

    /// Clones the first text block of a user message, or returns `None`.
    pub fn rag_text(&self) -> Option<String> {
        match self {
            Message::User { content } => content
                .iter()
                .find_map(UserContent::as_text)
                .map(str::to_owned),
            Message::System { .. } | Message::Assistant(_) => None,
        }
    }

    /// Creates a system instruction message.
    pub fn system(text: impl Into<String>) -> Self {
        Message::System {
            content: text.into(),
        }
    }

    /// Creates a user message containing one text block.
    pub fn user(text: impl Into<String>) -> Self {
        Message::User {
            content: vec![UserContent::text(text)],
        }
    }

    /// Creates a hand-built assistant message containing one text block.
    pub fn assistant(text: impl Into<String>) -> Self {
        Message::Assistant(AssistantMessage::new(vec![AssistantContent::text(text)]))
    }

    /// Creates a user message containing a text tool result answering the
    /// call `call` to the tool `name`. To answer a call you hold, prefer
    /// [`ToolCall::result`] with [`Self::tool_results`].
    pub fn tool_result(call: CallId, name: ToolName, content: impl Into<String>) -> Self {
        Message::User {
            content: vec![UserContent::tool_result(
                call,
                name,
                vec![ToolResultContent::text(content)],
            )],
        }
    }

    /// Creates a user message carrying `results`, in order.
    pub fn tool_results(results: Vec<ToolResult>) -> Self {
        Message::User {
            content: results.into_iter().map(UserContent::ToolResult).collect(),
        }
    }

    /// The tool results a user message carries, in order; none for other
    /// roles.
    pub fn results(&self) -> impl Iterator<Item = &ToolResult> {
        let content = match self {
            Message::User { content } => content.as_slice(),
            _ => &[],
        };
        content.iter().filter_map(UserContent::as_tool_result)
    }

    /// The images of this message, in order: a user message's own and
    /// those of its tool results, or an assistant turn's.
    pub fn images(&self) -> impl Iterator<Item = &Image> {
        let (user, turn): (&[UserContent], &[AssistantContent]) = match self {
            Message::User { content } => (content, &[]),
            Message::Assistant(turn) => (&[], &turn.content),
            Message::System { .. } => (&[], &[]),
        };
        let user = user.iter().flat_map(|item| {
            let (image, results): (_, &[ToolResultContent]) = match item {
                UserContent::Image(image) => (Some(image), &[]),
                UserContent::ToolResult(result) => (None, &result.content),
                _ => (None, &[]),
            };
            let results = results.iter().filter_map(|part| match part {
                ToolResultContent::Image(image) => Some(image),
                _ => None,
            });
            image.into_iter().chain(results)
        });
        let turn = turn.iter().filter_map(|block| match block {
            AssistantContent::Image(image) => Some(image),
            _ => None,
        });
        user.chain(turn)
    }

    /// The images of this message, as [`Self::images`], to change in place.
    pub fn images_mut(&mut self) -> impl Iterator<Item = &mut Image> {
        let (user, turn): (&mut [UserContent], &mut [AssistantContent]) = match self {
            Message::User { content } => (content, Default::default()),
            Message::Assistant(turn) => (Default::default(), &mut turn.content),
            Message::System { .. } => Default::default(),
        };
        let user = user.iter_mut().flat_map(|item| {
            let (image, results): (_, &mut [ToolResultContent]) = match item {
                UserContent::Image(image) => (Some(image), Default::default()),
                UserContent::ToolResult(result) => (None, &mut result.content),
                _ => Default::default(),
            };
            let results = results.iter_mut().filter_map(|part| match part {
                ToolResultContent::Image(image) => Some(image),
                _ => None,
            });
            image.into_iter().chain(results)
        });
        let turn = turn.iter_mut().filter_map(|block| match block {
            AssistantContent::Image(image) => Some(image),
            _ => None,
        });
        user.chain(turn)
    }
}

/// Generates media constructors without fetching or decoding source data.
macro_rules! media_ctors {
    () => {};
    (
        $(#[$meta:meta])* $name:ident => Image($kind:ident: $data:ty);
        $($rest:tt)*
    ) => {
        $(#[$meta])*
        pub fn $name(
            data: impl Into<$data>,
            media_type: Option<ImageMediaType>,
            detail: Option<ImageDetail>,
        ) -> Self {
            Self::Image(Image {
                data: DocumentSourceKind::$kind(data.into()),
                media_type,
                detail,
                native: None,
            })
        }
        media_ctors! { $($rest)* }
    };
    (
        $(#[$meta:meta])* $name:ident => $variant:ident($content:ident, params $mt:ty, $kind:path: $data:ty);
        $($rest:tt)*
    ) => {
        $(#[$meta])*
        pub fn $name(data: impl Into<$data>, media_type: Option<$mt>) -> Self {
            Self::$variant($content {
                data: $kind(data.into()).into(),
                media_type,
                additional_params: None,
            })
        }
        media_ctors! { $($rest)* }
    };
    (
        $(#[$meta:meta])* $name:ident => $variant:ident($mt:ty, $kind:ident: $data:ty);
        $($rest:tt)*
    ) => {
        $(#[$meta])*
        pub fn $name(data: impl Into<$data>, media_type: Option<$mt>) -> Self {
            Self::$variant($variant {
                data: DocumentSourceKind::$kind(data.into()),
                media_type,
            })
        }
        media_ctors! { $($rest)* }
    };
}

impl UserContent {
    /// Borrow the text of a text block.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(&text.text),
            _ => None,
        }
    }

    /// Borrow the result of a tool-result block.
    pub fn as_tool_result(&self) -> Option<&ToolResult> {
        match self {
            Self::ToolResult(result) => Some(result),
            _ => None,
        }
    }

    /// Creates user text content.
    pub fn text(text: impl Into<String>) -> Self {
        UserContent::Text(text.into().into())
    }

    media_ctors! {
        /// Creates user image content from base64-encoded data.
        image_base64 => Image(Base64: String);
        /// Creates user image content from unencoded bytes.
        image_raw => Image(Raw: Vec<u8>);
        /// Creates user image content referencing a URL.
        image_url => Image(Url: String);
        /// Creates user audio content from base64-encoded data.
        audio_base64 => Audio(AudioMediaType, Base64: String);
        /// Creates user audio content from unencoded bytes.
        audio_raw => Audio(AudioMediaType, Raw: Vec<u8>);
        /// Creates user audio content referencing a URL.
        audio_url => Audio(AudioMediaType, Url: String);
        /// Creates user video content from base64-encoded data.
        video_base64 => Video(Video, params VideoMediaType, DocumentSourceKind::Base64: String);
        /// Creates user video content from unencoded bytes.
        video_raw => Video(Video, params VideoMediaType, DocumentSourceKind::Raw: Vec<u8>);
        /// Creates user video content referencing a URL.
        video_url => Video(Video, params VideoMediaType, DocumentSourceKind::Url: String);
        /// Creates user document content from base64-encoded data.
        document_base64 => Document(DocumentContent, params DocumentMediaType, DocumentSourceKind::Base64: String);
        /// Creates user document content from unencoded bytes.
        document_raw => Document(DocumentContent, params DocumentMediaType, DocumentSourceKind::Raw: Vec<u8>);
        /// Creates user document content referencing a URL.
        document_url => Document(DocumentContent, params DocumentMediaType, DocumentSourceKind::Url: String);
        /// Creates user document content from literal text, such as a plain
        /// text or Markdown file. Binary formats belong in
        /// [`Self::document_base64`] or [`Self::document_raw`].
        document_text => Document(DocumentContent, params DocumentMediaType, DocumentData::Text: String);
    }

    /// Creates a tool result answering the call `call` to the tool `name`.
    pub fn tool_result(call: CallId, name: ToolName, content: Vec<ToolResultContent>) -> Self {
        UserContent::ToolResult(ToolResult {
            call,
            name,
            content,
            is_error: false,
        })
    }
}

impl AssistantContent {
    /// Creates assistant text content.
    pub fn text(text: impl Into<String>) -> Self {
        AssistantContent::Text(text.into().into())
    }

    media_ctors! {
        /// Creates assistant image content from base64-encoded data.
        image_base64 => Image(Base64: String);
    }

    /// Creates a tool call from a provider-issued ID, name, and arguments.
    /// Rig issues an id when `id` is empty.
    pub fn tool_call(id: impl Into<String>, name: ToolName, arguments: serde_json::Value) -> Self {
        AssistantContent::ToolCall(ToolCall::from_wire(id, ToolFunction::new(name, arguments)))
    }

    /// Creates reasoning text with no provider item.
    pub fn reasoning(reasoning: impl Into<String>) -> Self {
        AssistantContent::Reasoning(Reasoning::new(reasoning))
    }
}

impl ToolResultContent {
    /// Creates literal text tool-result content.
    pub fn text(text: impl Into<String>) -> Self {
        ToolResultContent::Text(text.into().into())
    }

    /// Creates structured JSON tool-result content.
    pub fn json(value: serde_json::Value) -> Self {
        ToolResultContent::Json { value }
    }

    media_ctors! {
        /// Creates tool-result image content from base64-encoded data.
        image_base64 => Image(Base64: String);
        /// Creates tool-result image content from raw, unencoded bytes.
        image_raw => Image(Raw: Vec<u8>);
        /// Creates tool-result image content referencing a URL.
        image_url => Image(Url: String);
    }
}

/// Trait for converting between MIME types and media types.
pub trait MimeType {
    fn from_mime_type(mime_type: &str) -> Option<Self>
    where
        Self: Sized;
    fn to_mime_type(&self) -> &'static str;
}

// Emits both directions of a [`MimeType`] impl from a single pair list, so a
// variant's parse and emit spellings cannot drift apart. Extra `| "alias"`
// spellings parse to the same variant; only the first (canonical) string is
// emitted by `to_mime_type`.
macro_rules! impl_mime_type {
    ($ty:ident { $($variant:ident => $canonical:literal $(| $alias:literal)*),+ $(,)? }) => {
        impl MimeType for $ty {
            fn from_mime_type(mime_type: &str) -> Option<Self> {
                match mime_type {
                    $($canonical $(| $alias)* => Some($ty::$variant),)+
                    _ => None,
                }
            }

            fn to_mime_type(&self) -> &'static str {
                match self {
                    $($ty::$variant => $canonical,)+
                }
            }
        }
    };
}

impl_mime_type!(ImageMediaType {
    JPEG => "image/jpeg",
    PNG => "image/png",
    GIF => "image/gif",
    WEBP => "image/webp",
    HEIC => "image/heic",
    HEIF => "image/heif",
    SVG => "image/svg+xml",
});

impl_mime_type!(DocumentMediaType {
    PDF => "application/pdf",
    TXT => "text/plain",
    RTF => "text/rtf",
    HTML => "text/html",
    CSS => "text/css",
    MARKDOWN => "text/markdown" | "text/md",
    CSV => "text/csv",
    XML => "text/xml",
    Javascript => "application/x-javascript" | "text/x-javascript",
    Python => "application/x-python" | "text/x-python",
});

impl_mime_type!(AudioMediaType {
    WAV => "audio/wav",
    MP3 => "audio/mp3",
    AIFF => "audio/aiff",
    AAC => "audio/aac",
    OGG => "audio/ogg",
    FLAC => "audio/flac",
    M4A => "audio/m4a",
    PCM16 => "audio/pcm16",
    PCM24 => "audio/pcm24",
});

impl_mime_type!(VideoMediaType {
    AVI => "video/avi",
    MP4 => "video/mp4",
    MPEG => "video/mpeg",
    MOV => "video/mov",
    WEBM => "video/webm",
});

/// `From` impls for [`Text`] from string-like types.
macro_rules! text_from {
    ($($src:ty),+ $(,)?) => {$(
        impl From<$src> for Text {
            fn from(text: $src) -> Self {
                Text::new(text)
            }
        }
    )+};
}

text_from!(String, &String, &str);

/// `From<String>` impls that forward into a content type's `text` constructor.
macro_rules! text_content_from_string {
    ($($ty:ident),+ $(,)?) => {$(
        impl From<String> for $ty {
            fn from(text: String) -> Self {
                $ty::text(text)
            }
        }
    )+};
}

text_content_from_string!(ToolResultContent, AssistantContent, UserContent);

/// One-line `From<T> for Message` forwards: convert the value, wrap it in the
/// named content variant, and build a single-content message.
macro_rules! single_content_message_from {
    (User { $($src:ty => $variant:ident),+ $(,)? }) => {$(
        impl From<$src> for Message {
            fn from(value: $src) -> Self {
                Message::User {
                    content: vec![UserContent::$variant(value.into())],
                }
            }
        }
    )+};
    (Assistant { $($src:ty => $variant:ident),+ $(,)? }) => {$(
        impl From<$src> for Message {
            fn from(value: $src) -> Self {
                Message::Assistant(AssistantMessage::new(vec![AssistantContent::$variant(
                    value.into(),
                )]))
            }
        }
    )+};
}

single_content_message_from!(User {
    String => Text,
    &str => Text,
    &String => Text,
    Text => Text,
    Image => Image,
    Audio => Audio,
    DocumentContent => Document,
    ToolResult => ToolResult,
});

single_content_message_from!(Assistant {
    ToolCall => ToolCall,
});

impl FromStr for Text {
    type Err = Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(s.into())
    }
}

impl From<&Message> for Message {
    fn from(msg: &Message) -> Self {
        msg.clone()
    }
}

/// A shared message, such as a conversation's, taken out of its `Arc`:
/// moved when nothing else holds it, else copied.
impl From<std::sync::Arc<Message>> for Message {
    fn from(msg: std::sync::Arc<Message>) -> Self {
        std::sync::Arc::unwrap_or_clone(msg)
    }
}

impl From<AssistantContent> for Message {
    fn from(content: AssistantContent) -> Self {
        Message::Assistant(AssistantMessage::new(vec![content]))
    }
}

impl From<AssistantMessage> for Message {
    fn from(message: AssistantMessage) -> Self {
        Message::Assistant(message)
    }
}

impl From<UserContent> for Message {
    fn from(content: UserContent) -> Self {
        Message::User {
            content: vec![content],
        }
    }
}

impl From<Vec<AssistantContent>> for Message {
    fn from(content: Vec<AssistantContent>) -> Self {
        Message::Assistant(AssistantMessage::new(content))
    }
}

impl From<Vec<UserContent>> for Message {
    fn from(content: Vec<UserContent>) -> Self {
        Message::User { content }
    }
}

/// Which tools a model may call: any (`Auto`), none, at least one, or only the named ones.
#[derive(Default, Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// The model decides.
    #[default]
    Auto,
    /// No tool.
    None,
    /// At least one tool.
    Required,
    /// Only these tools.
    Specific {
        /// The tools' names.
        function_names: Vec<ToolName>,
    },
}

#[cfg(test)]
mod tests;
