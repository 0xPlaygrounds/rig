//! Live session setup types, pre-connect validation errors, and declared
//! provider capabilities.

use serde_json::{Map, Value};

use crate::completion::ToolDefinition;

use super::{AudioFormat, AudioRoute, LiveWire};

/// Speaker voice identity for a live session.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VoiceId {
    /// A built-in named voice (for example `"marin"` or `"Kore"`).
    Named(String),
    /// A provider custom voice referenced by id (for example `"voice_..."`).
    Custom {
        /// Provider custom voice identifier.
        id: String,
    },
}

impl VoiceId {
    /// Built-in named voice.
    #[must_use]
    pub fn named(name: impl Into<String>) -> Self {
        Self::Named(name.into())
    }

    /// Provider custom voice by identifier.
    #[must_use]
    pub fn custom(id: impl Into<String>) -> Self {
        Self::Custom { id: id.into() }
    }

    /// The string value of a built-in named voice, or `None` for a custom id.
    #[must_use]
    pub fn as_named(&self) -> Option<&str> {
        match self {
            Self::Named(name) => Some(name.as_str()),
            Self::Custom { .. } => None,
        }
    }
}

impl From<&str> for VoiceId {
    fn from(name: &str) -> Self {
        Self::Named(name.to_owned())
    }
}

impl From<String> for VoiceId {
    fn from(name: String) -> Self {
        Self::Named(name)
    }
}

/// Failure discovered while validating a [`LiveSetup`](super::LiveSetup)
/// before opening a transport connection.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("invalid live setup field `{field}` ({value}): {reason}")]
pub struct SetupError {
    /// Setup field that failed validation.
    pub field: &'static str,
    /// Offending value (scrubbed, single-line, bounded non-secret summary).
    pub value: String,
    /// Why the value is invalid.
    pub reason: String,
}

impl SetupError {
    /// Construct a new pre-connect setup validation error.
    ///
    /// `value` is scrubbed for secrets and truncated to a bounded single-line
    /// summary so accidental credentials cannot leak into logs.
    #[must_use]
    pub fn new(field: &'static str, value: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            field,
            value: scrub_setup_value(&value.into()),
            reason: reason.into(),
        }
    }
}

fn scrub_setup_value(raw: &str) -> String {
    const MAX_CHARS: usize = 32;
    let lower = raw.to_ascii_lowercase();
    let looks_like_secret = [
        "sk-", "pk-", "rk-", "xai-", "bearer ", "aiza", "ghp_", "gho_", "xoxb-", "xoxp-", "eyj",
    ]
    .iter()
    .any(|prefix| lower.contains(prefix));
    if looks_like_secret {
        return "<redacted>".to_owned();
    }
    let mut chars = raw.chars();
    let mut out: String = chars
        .by_ref()
        .take(MAX_CHARS)
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    if chars.next().is_some() {
        out.push_str("...");
    }
    out
}

/// One retained conversation turn supplied at session start.
#[derive(Clone, Debug, PartialEq)]
pub enum HistoryItem {
    /// Application-authored context in dialogue order. GPT Live accepts this
    /// role; providers without a developer role reject it before connecting.
    Developer(String),
    /// Spoken or typed person message.
    Person(String),
    /// Prior assistant reply.
    Assistant(String),
    /// Prior tool call made by the assistant.
    ToolCall {
        /// Tool call identifier matching a subsequent [`Self::ToolResult`].
        id: String,
        /// Tool name invoked.
        name: String,
        /// JSON arguments object passed to the tool.
        arguments: Value,
    },
    /// Prior tool result returned for a [`Self::ToolCall`].
    ToolResult {
        /// Tool call identifier being answered.
        id: String,
        /// Tool name that produced the result.
        name: String,
        /// Tool result payload.
        output: Value,
    },
    /// Pre-encoded backend conversation item (for example a Responses tool call
    /// or result item).
    Backend(Value),
}

impl HistoryItem {
    pub(crate) fn validate_tool(&self) -> Result<(), SetupError> {
        let invalid = |why| SetupError::new("history", "tool_history", why);
        if let Self::ToolCall { id, name, .. } | Self::ToolResult { id, name, .. } = self
            && (id.trim().is_empty() || name.trim().is_empty())
        {
            return Err(invalid("tool history items require non-empty id and name"));
        }
        if let Self::ToolCall { arguments, .. } = self
            && !arguments.is_object()
        {
            return Err(invalid("tool call history arguments must be a JSON object"));
        }
        Ok(())
    }
}

impl super::LiveSetup {
    pub(crate) fn validate_named_voice(&self, provider: &str) -> Result<(), SetupError> {
        match &self.voice {
            None => Ok(()),
            Some(VoiceId::Named(name)) => validate_named_voice(name),
            Some(VoiceId::Custom { id }) => Err(SetupError::new(
                "voice",
                id,
                format!("{provider} does not support custom voice ids"),
            )),
        }
    }
}

/// How a live provider supports cutting an in-progress reply.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum CutSupport {
    /// Wire carries no audio playback and refuses cuts.
    None,
    /// Provider accepts an explicit truncate/cut command.
    Provider,
    /// Provider takes no cut; the machine suppresses remaining audio locally.
    #[default]
    LocalOnly,
}

/// Protocol limits published alongside [`LiveCapabilities`].
///
/// Rig does not count tokens; token limits are exposed as data so applications
/// can run their own pre-flight checks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LiveLimits {
    /// Provider's maximum instruction token budget, when documented.
    pub max_instruction_tokens: Option<u32>,
    /// Provider's maximum single context-append token budget, when documented.
    pub max_append_tokens: Option<u32>,
    /// Maximum startup history items accepted in one setup, when bounded.
    pub max_history_items: Option<usize>,
    /// Minimum backend output-token limit, when enforced.
    pub min_output_tokens: Option<u32>,
}

/// Capabilities declared by a live machine.
///
/// Every `false` capability corresponds to a request or setup option the
/// machine refuses with [`LiveError::Unsupported`](super::LiveError::Unsupported)
/// or [`SetupError`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LiveCapabilities {
    /// Whether retained history can be seeded in the startup setup.
    pub history_at_start: bool,
    /// Whether person text input is accepted during a session.
    pub text_input: bool,
    /// Whether reply cuts are sent to the provider or enforced locally.
    pub cut: CutSupport,
    /// Whether transcription/session language can be updated in place via the
    /// provider's native control extension (for example,
    /// `RealtimeControl::SetLanguage`).
    pub language_in_place: bool,
    /// The microphone formats this machine on its wire can be configured
    /// with. Together with [`output_formats`](Self::output_formats) it does
    /// not promise that every pair is valid. The format a session uses is
    /// [`Voice::input_format`](super::Voice::input_format) or the app's own
    /// track setup.
    pub input_formats: Vec<AudioFormat>,
    /// The reply audio formats this machine on its wire can be configured
    /// with, on the same terms.
    pub output_formats: Vec<AudioFormat>,
    /// Protocol limits for application-side pre-flight checks.
    pub limits: LiveLimits,
}

impl LiveCapabilities {
    /// Audio capabilities for wires with the same event formats in both directions.
    pub(crate) fn for_wire<W: LiveWire>(
        cut: CutSupport,
        event_formats: &[AudioFormat],
        track_input: AudioFormat,
        track_output: AudioFormat,
    ) -> Self {
        let (cut, input_formats, output_formats) = match W::AUDIO {
            AudioRoute::Events => (cut, event_formats.to_vec(), event_formats.to_vec()),
            AudioRoute::Track => (cut, vec![track_input], vec![track_output]),
            AudioRoute::Elsewhere => (CutSupport::None, Vec::new(), Vec::new()),
        };
        Self {
            cut,
            input_formats,
            output_formats,
            ..Self::default()
        }
    }
}

/// Validate that an optional `extra` payload is a JSON object.
pub(crate) fn validate_extra_object<'a>(
    extra: &'a Option<Value>,
    field: &'static str,
) -> Result<Option<&'a Map<String, Value>>, SetupError> {
    let Some(value) = extra else {
        return Ok(None);
    };
    value.as_object().map(Some).ok_or_else(|| {
        SetupError::new(
            field,
            json_kind(value),
            "extra overrides must be a JSON object",
        )
    })
}

/// Whether merging `extra` over a payload would set the field at `path` or
/// replace an object on the way to it with something that is not one.
pub(crate) fn extra_overrides(extra: &Map<String, Value>, path: &[&str]) -> bool {
    let Some((last, ancestors)) = path.split_last() else {
        return false;
    };
    let mut level = extra;
    for key in ancestors {
        match level.get(*key) {
            None => return false,
            Some(Value::Object(next)) => level = next,
            Some(_) => return true,
        }
    }
    level.contains_key(*last)
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Validate that each tool definition's `parameters` is a JSON object schema with
/// `"type": "object"`.
pub(crate) fn validate_tools(
    tools: &[ToolDefinition],
    field: &'static str,
    case_insensitive_type: bool,
) -> Result<(), SetupError> {
    tools.iter().try_for_each(|tool| {
        let invalid = |reason: String| SetupError::new(field, tool.name.as_str(), reason);
        let obj = tool
            .parameters
            .as_object()
            .ok_or_else(|| invalid("tool parameters must be a JSON object schema".into()))?;
        let kind = obj
            .get("type")
            .ok_or_else(|| invalid("tool parameters must declare `type: \"object\"`".into()))?;
        let got = match kind.as_str() {
            Some("object") => return Ok(()),
            Some(s) if case_insensitive_type && s.eq_ignore_ascii_case("object") => return Ok(()),
            Some(s) => scrub_setup_value(s),
            None => json_kind(kind).to_owned(),
        };
        Err(invalid(format!(
            "tool parameters `type` must be `object`, got `{got}`"
        )))
    })
}

/// Validate a built-in voice name (non-empty ASCII identifier characters).
pub(crate) fn valid_voice_id(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

pub(crate) fn validate_named_voice(name: &str) -> Result<(), SetupError> {
    if !valid_voice_id(name) {
        return Err(SetupError::new(
            "voice",
            name,
            "voice name must be a non-empty identifier without whitespace",
        ));
    }
    Ok(())
}
