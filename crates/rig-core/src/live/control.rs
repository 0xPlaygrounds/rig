//! Command identities, receipt tracking, error classification, and raw-frame
//! options for live voice sessions.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::completion::{Reasoning, ServiceTier, ToolDefinition, Verbosity};
use crate::message::{ImageDetail, ToolChoice};

use super::{LiveError, OutputTokens};

/// Default timeout waiting for the provider's close acknowledgment after
/// sending a session close request.
pub const DEFAULT_CLOSE_WAIT: Duration = Duration::from_secs(10);

/// Maximum number of unacknowledged receipted commands kept in flight at once.
pub const MAX_PENDING_RECEIPTS: usize = 256;

/// Monotonic identifier assigned to a live control command and correlated with
/// provider acknowledgments (`client_event_id`) and refusals.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CommandId(NonZeroU64);

impl CommandId {
    /// Wrap a non-zero command sequence number.
    #[must_use]
    pub const fn new(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Underlying non-zero sequence number within the session.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for CommandId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Per-machine monotonic command ID allocator with a wire prefix so primary
/// and sideband connections on one session never collide on `client_event_id`.
#[derive(Debug)]
pub(crate) struct CommandIds {
    prefix: &'static str,
    next: AtomicU64,
}

impl CommandIds {
    pub(crate) fn new(prefix: &'static str) -> Self {
        Self {
            prefix,
            next: AtomicU64::new(1),
        }
    }

    pub(crate) fn prefix(&self) -> &'static str {
        self.prefix
    }

    pub(crate) fn next(&self) -> CommandId {
        let raw = self
            .next
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .unwrap_or(u64::MAX);
        let non_zero = NonZeroU64::new(raw).unwrap_or(NonZeroU64::MAX);
        CommandId::new(non_zero)
    }

    pub(crate) fn wire_id(&self, id: CommandId) -> String {
        format!("{}-{}", self.prefix, id.get())
    }

    pub(crate) fn parse_wire_id(&self, wire: &str) -> Option<CommandId> {
        parse_prefixed_wire_id(self.prefix, wire)
    }
}

/// Parse a canonical `"{prefix}-{n}"` wire identifier back into a [`CommandId`].
/// Rejects leading zeros, signs, and non-digit characters.
pub(crate) fn parse_prefixed_wire_id(prefix: &str, wire: &str) -> Option<CommandId> {
    let rest = wire.strip_prefix(prefix)?.strip_prefix('-')?;
    let bytes = rest.as_bytes();
    let first = *bytes.first()?;
    if !first.is_ascii_digit() || first == b'0' || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let raw = rest.parse::<u64>().ok()?;
    NonZeroU64::new(raw).map(CommandId::new)
}

/// Provider acknowledgment metadata carried by [`super::LiveEvent::Accepted`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Receipt {
    /// The provider's own event id, when reported.
    pub event_id: Option<String>,
    /// Start offset on the session audio timeline in milliseconds, when reported.
    pub start_ms: Option<u64>,
    /// End offset on the session audio timeline in milliseconds, when reported.
    pub end_ms: Option<u64>,
}

#[derive(Debug)]
struct PendingReceipt<M> {
    command: CommandId,
    due: Option<Duration>,
    meta: M,
}

/// Bounded table of in-flight receipted commands, matched by [`CommandId`]
/// rather than arrival order, carrying optional per-command metadata `M` that
/// is evicted and drained together with the receipt entry.
#[derive(Debug)]
pub(crate) struct Receipts<M = ()> {
    limit: usize,
    pending: VecDeque<PendingReceipt<M>>,
}

impl<M> Default for Receipts<M> {
    fn default() -> Self {
        Self::with_limit(MAX_PENDING_RECEIPTS)
    }
}

impl<M> Receipts<M> {
    pub(crate) fn with_limit(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            pending: VecDeque::new(),
        }
    }

    /// Check whether `command` can be registered without mutating state.
    pub(crate) fn check_register(
        &self,
        command: CommandId,
        deadline: Option<Duration>,
    ) -> Result<(), LiveError> {
        if self.pending.iter().any(|entry| entry.command == command) {
            return Err(LiveError::Unsupported("duplicate pending command id"));
        }
        if self.pending.len() >= self.limit
            && (deadline.is_some() || !self.pending.iter().any(|entry| entry.due.is_none()))
        {
            return Err(LiveError::TooManyPendingCommands { limit: self.limit });
        }
        Ok(())
    }

    /// Record a command and its metadata waiting for a provider receipt.
    ///
    /// Rejects duplicate in-flight command ids. When a finite `deadline` is
    /// set and the table is full, fails with [`LiveError::TooManyPendingCommands`].
    /// When `deadline` is `None` and the table is full, evicts the oldest
    /// untimed entry (and its metadata) so long sessions whose peer omits an
    /// acknowledgment cannot wedge permanently while memory stays bounded.
    pub(crate) fn register_with(
        &mut self,
        command: CommandId,
        now: Duration,
        deadline: Option<Duration>,
        meta: M,
    ) -> Result<(), LiveError> {
        self.check_register(command, deadline)?;
        if self.pending.len() >= self.limit
            && deadline.is_none()
            && let Some(pos) = self.pending.iter().position(|entry| entry.due.is_none())
        {
            self.pending.remove(pos);
        }
        let due = deadline.map(|timeout| now.saturating_add(timeout));
        self.pending
            .push_back(PendingReceipt { command, due, meta });
        Ok(())
    }

    /// Remove and return the metadata of a pending command by id, regardless
    /// of order.
    pub(crate) fn take_meta(&mut self, command: CommandId) -> Option<M> {
        let pos = self
            .pending
            .iter()
            .position(|entry| entry.command == command)?;
        self.pending.remove(pos).map(|entry| entry.meta)
    }

    /// Remove and return the metadata of a pending command only when `matches`
    /// accepts its metadata.
    pub(crate) fn take_if(
        &mut self,
        command: CommandId,
        matches: impl FnOnce(&M) -> bool,
    ) -> Option<M> {
        let pos = self
            .pending
            .iter()
            .position(|entry| entry.command == command)?;
        if !self
            .pending
            .get(pos)
            .is_some_and(|entry| matches(&entry.meta))
        {
            return None;
        }
        self.pending.remove(pos).map(|entry| entry.meta)
    }

    /// Remove and return the first pending `(CommandId, M)` whose metadata
    /// satisfies `matches`.
    pub(crate) fn take_first_matching(
        &mut self,
        mut matches: impl FnMut(&M) -> bool,
    ) -> Option<(CommandId, M)> {
        let pos = self.pending.iter().position(|entry| matches(&entry.meta))?;
        self.pending
            .remove(pos)
            .map(|entry| (entry.command, entry.meta))
    }

    /// Drain all remaining pending command ids in FIFO order (used on fatal
    /// session termination so callers waiting on receipts get a terminal event).
    pub(crate) fn drain_all(&mut self) -> Vec<CommandId> {
        self.pending.drain(..).map(|entry| entry.command).collect()
    }

    /// Earliest receipt timeout among pending commands, if any.
    pub(crate) fn next_deadline(&self) -> Option<Duration> {
        self.pending.iter().filter_map(|entry| entry.due).min()
    }

    /// Remove and return all pending commands whose deadline has arrived by `now`.
    pub(crate) fn drain_expired(&mut self, now: Duration) -> Vec<CommandId> {
        let mut expired = Vec::new();
        let mut idx = 0;
        while idx < self.pending.len() {
            let is_due = self
                .pending
                .get(idx)
                .and_then(|entry| entry.due)
                .is_some_and(|due| now >= due);
            if is_due {
                if let Some(entry) = self.pending.remove(idx) {
                    expired.push(entry.command);
                }
            } else {
                idx = idx.saturating_add(1);
            }
        }
        expired
    }
}

impl Receipts<()> {
    #[allow(dead_code)]
    pub(crate) fn register(
        &mut self,
        command: CommandId,
        now: Duration,
        deadline: Option<Duration>,
    ) -> Result<(), LiveError> {
        self.register_with(command, now, deadline, ())
    }

    #[allow(dead_code)]
    pub(crate) fn take(&mut self, command: CommandId) -> bool {
        self.take_meta(command).is_some()
    }
}

/// Whether a provider error event leaves the live session open or ends it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErrorClass {
    /// The refused operation failed, and the session continues.
    Survivable,
    /// The refusal is fatal: pending delegations fail and the session closes.
    EndsSession,
}

/// Predicate matching a provider error event inside an [`ErrorPolicy`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ErrorMatch {
    /// Match any error with this exact provider `code`.
    Code(String),
    /// Match an error with this exact `code` and `param`.
    CodeAndParam {
        /// Provider error code.
        code: String,
        /// Provider error parameter name.
        param: String,
    },
    /// Match an error with this exact `code` whose message contains `contains`
    /// (ASCII case-insensitive).
    CodeAndMessage {
        /// Provider error code.
        code: String,
        /// Substring expected in the provider error message.
        contains: String,
    },
}

impl ErrorMatch {
    /// Match any provider error with exact `code`.
    pub fn code(code: impl Into<String>) -> Self {
        Self::Code(code.into())
    }

    /// Match a provider error with exact `code` and `param`.
    pub fn code_and_param(code: impl Into<String>, param: impl Into<String>) -> Self {
        Self::CodeAndParam {
            code: code.into(),
            param: param.into(),
        }
    }

    /// Match a provider error with exact `code` whose message contains `contains`.
    pub fn code_and_message(code: impl Into<String>, contains: impl Into<String>) -> Self {
        Self::CodeAndMessage {
            code: code.into(),
            contains: contains.into(),
        }
    }

    fn matches(&self, code: Option<&str>, param: Option<&str>, message: &str) -> bool {
        let Some(actual_code) = code else {
            return false;
        };
        match self {
            Self::Code(expected) => actual_code == expected,
            Self::CodeAndParam {
                code: expected_code,
                param: expected_param,
            } => actual_code == expected_code && param == Some(expected_param.as_str()),
            Self::CodeAndMessage {
                code: expected_code,
                contains,
            } => {
                actual_code == expected_code
                    && message
                        .to_ascii_lowercase()
                        .contains(&contains.to_ascii_lowercase())
            }
        }
    }
}

/// Rules deciding which provider error events a live session survives.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ErrorPolicy {
    /// Rules whose matching errors are classified as [`ErrorClass::Survivable`].
    pub survivable: Vec<ErrorMatch>,
    /// Fallback class when no rule in [`Self::survivable`] matches.
    pub default_class: ErrorClass,
}

impl Default for ErrorPolicy {
    fn default() -> Self {
        Self::strict()
    }
}

impl ErrorPolicy {
    /// Survive no provider error: every error ends the session.
    #[must_use]
    pub fn strict() -> Self {
        Self {
            survivable: Vec::new(),
            default_class: ErrorClass::EndsSession,
        }
    }

    /// Survive every provider error unless overridden.
    #[must_use]
    pub fn survive_all() -> Self {
        Self {
            survivable: Vec::new(),
            default_class: ErrorClass::Survivable,
        }
    }

    /// Default policy for OpenAI GPT Live: survives audio rate-limit excess,
    /// single native decision failures, append size refusals, and moderation
    /// (`content_filter`) refusals; all other errors end the session.
    #[must_use]
    pub fn gpt_live() -> Self {
        Self {
            survivable: vec![
                ErrorMatch::code("input_audio_rate_limit_exceeded"),
                ErrorMatch::code("decision_failed"),
                ErrorMatch::code("content_filter"),
                ErrorMatch::code("context_length_exceeded"),
                ErrorMatch::code("string_above_max_length"),
                ErrorMatch::code_and_message("invalid_value", "token"),
                ErrorMatch::code_and_message("invalid_value", "too long"),
                ErrorMatch::code_and_message("invalid_value", "length"),
                ErrorMatch::code_and_message("invalid_value", "limit"),
            ],
            default_class: ErrorClass::EndsSession,
        }
    }

    /// Add one survivable match rule to this policy.
    #[must_use]
    pub fn allow(mut self, rule: ErrorMatch) -> Self {
        self.survivable.push(rule);
        self
    }

    /// Classify a provider error event.
    #[must_use]
    pub fn classify(&self, code: Option<&str>, param: Option<&str>, message: &str) -> ErrorClass {
        if self
            .survivable
            .iter()
            .any(|rule| rule.matches(code, param, message))
        {
            ErrorClass::Survivable
        } else {
            self.default_class
        }
    }
}

/// An unrecognized JSON object frame received on a live wire when
/// [`LiveOptions::raw_events`] is enabled.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RawFrame {
    /// The frame's `type` field, empty when absent or not a string.
    pub kind: String,
    /// Verbatim JSON frame text as received on the wire.
    pub body: String,
}

/// Provider-level target of a live session delegation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DelegationTarget {
    /// Delegated directly to the client application.
    Client,
    /// Delegated to a native Decisions model.
    Decisions,
    /// Delegated to a backend Responses model.
    Responses,
    /// Any other provider-reported delegation target.
    Other(String),
}

impl DelegationTarget {
    /// Parse a wire delegation target string.
    #[must_use]
    pub fn from_wire(raw: &str) -> Self {
        match raw {
            "client" => Self::Client,
            "decisions" => Self::Decisions,
            "responses" => Self::Responses,
            other => Self::Other(other.to_owned()),
        }
    }
}

/// Source event that triggered a provider-initiated native decision when no
/// explicit delegation started it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionSource {
    /// Triggered from an input (person) transcript event.
    InputTranscript {
        /// Provider event type or id that triggered the decision.
        event: String,
    },
    /// Triggered from an output (assistant) transcript event.
    OutputTranscript {
        /// Provider event type or id that triggered the decision.
        event: String,
    },
}

/// Identifier of a decision context item managed by the provider.
pub type DecisionItemId = String;

/// Role of a [`DecisionItem`] added to decision context.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecisionItemRole {
    /// System context or instructions for subsequent decisions.
    System,
    /// User / caller context for subsequent decisions.
    User,
    /// Assistant context for subsequent decisions.
    Assistant,
}

impl DecisionItemRole {
    /// Wire role name expected by OpenAI GPT Live (`"system"`, `"user"`, `"assistant"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One content part inside a [`DecisionItem`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionItemPart {
    /// Plain text content.
    Text(String),
    /// Image content by URL or data URI with optional detail level.
    Image {
        /// Image URL or data URI.
        url: String,
        /// Optional vision detail level.
        detail: Option<ImageDetail>,
    },
}

/// A typed context item added to a live session's decision context without
/// triggering a decision or speech.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionItem {
    /// Message role for the context item.
    pub role: DecisionItemRole,
    /// Ordered text or image parts.
    pub content: Vec<DecisionItemPart>,
}

impl DecisionItem {
    /// Construct a single-text user decision context item.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: DecisionItemRole::User,
            content: vec![DecisionItemPart::Text(text.into())],
        }
    }

    /// Construct a single-text system decision context item.
    #[must_use]
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: DecisionItemRole::System,
            content: vec![DecisionItemPart::Text(text.into())],
        }
    }

    /// Construct a single-text assistant decision context item.
    #[must_use]
    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: DecisionItemRole::Assistant,
            content: vec![DecisionItemPart::Text(text.into())],
        }
    }
}

/// Cumulative token usage reported by a live session.
///
/// Every counter is optional so an omitted field remains `None` and is never
/// conflated with a reported `Some(0)`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LiveUsage {
    /// Total input tokens consumed so far, when reported.
    pub input_tokens: Option<u64>,
    /// Total output tokens produced so far, when reported.
    pub output_tokens: Option<u64>,
    /// Input text tokens consumed so far, when reported.
    pub input_text_tokens: Option<u64>,
    /// Input audio tokens consumed so far, when reported.
    pub input_audio_tokens: Option<u64>,
    /// Cached input tokens consumed so far, when reported.
    pub input_cached_tokens: Option<u64>,
    /// Output text tokens produced so far, when reported.
    pub output_text_tokens: Option<u64>,
    /// Output audio tokens produced so far, when reported.
    pub output_audio_tokens: Option<u64>,
}

/// Context-window fill ratio reported alongside [`LiveUsage`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContextFill {
    /// Fraction of the live session's context window currently filled (`0.0..=1.0`).
    pub ratio: f64,
}

/// Tri-state patch for nullable session configuration fields in [`SessionPatch`].
///
/// Distinct from `Option<Option<T>>`: [`Patch::Keep`] omits the field from the
/// update payload, [`Patch::Clear`] writes JSON `null`, and [`Patch::Set`]
/// writes the encoded value.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum Patch<T> {
    /// Leave the provider's current value untouched (omitted on wire).
    #[default]
    Keep,
    /// Explicitly clear the field (`null` on wire).
    Clear,
    /// Replace the field with a new value.
    Set(T),
}

/// Mid-session patch sent via [`super::LiveControl::Update`].
///
/// On OpenAI GPT Live, updates the backend Responses delegation settings (and
/// optional extra fields).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionPatch {
    /// Backend instructions patch.
    pub instructions: Patch<String>,
    /// Backend tool list patch.
    pub tools: Patch<Vec<ToolDefinition>>,
    /// Backend tool choice policy patch.
    pub tool_choice: Patch<ToolChoice>,
    /// Backend parallel tool calls patch.
    pub parallel_tool_calls: Patch<bool>,
    /// Backend output token cap patch.
    pub max_output_tokens: Patch<OutputTokens>,
    /// Backend service tier patch.
    pub service_tier: Patch<ServiceTier>,
    /// Backend reasoning patch.
    pub reasoning: Patch<Reasoning>,
    /// Backend reasoning summary patch.
    pub reasoning_summary: Patch<String>,
    /// Backend verbosity patch.
    pub verbosity: Patch<Verbosity>,
    /// Additional JSON object merged into the `session` update payload.
    pub extra: Option<Value>,
}

/// Validated BCP-47 language tag (for example `"en"`, `"es"`, `"en-US"`) used
/// by [`super::LiveControl::SetLanguage`].
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct LanguageTag(String);

impl LanguageTag {
    /// Validate and construct a BCP-47 language tag (RFC 5646 langtag or
    /// private-use tag).
    ///
    /// # Errors
    /// Returns [`LiveError::Unsupported`] when `tag` is empty, longer than 35
    /// characters, or fails RFC 5646 subtag syntax validation.
    pub fn new(tag: impl Into<String>) -> Result<Self, LiveError> {
        let raw = tag.into();
        if is_valid_bcp47(&raw) {
            Ok(Self(raw))
        } else {
            Err(LiveError::Unsupported("invalid BCP-47 language tag"))
        }
    }

    /// Underlying language tag string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

fn is_valid_bcp47(raw: &str) -> bool {
    if raw.is_empty() || raw.len() > 35 || raw.starts_with('-') || raw.ends_with('-') {
        return false;
    }
    let parts: Vec<&str> = raw.split('-').collect();
    if parts.iter().any(|p| p.is_empty() || !p.is_ascii()) {
        return false;
    }
    let is_alpha = |s: &str| s.bytes().all(|b| b.is_ascii_alphabetic());
    let is_alnum = |s: &str| s.bytes().all(|b| b.is_ascii_alphanumeric());
    let is_digit = |s: &str| s.bytes().all(|b| b.is_ascii_digit());

    let Some((&first, mut rest)) = parts.split_first() else {
        return false;
    };

    // Private-use tag: `x` followed by 1+ subtags of 1..=8 alnum.
    if first.eq_ignore_ascii_case("x") {
        return !rest.is_empty()
            && rest
                .iter()
                .all(|s| (1..=8).contains(&s.len()) && is_alnum(s));
    }

    // Primary language subtag: 2..=3 alpha (ISO 639) or 4..=8 alpha.
    if !(2..=8).contains(&first.len()) || !is_alpha(first) {
        return false;
    }

    // Optional extlang: up to 3 subtags of 3 alpha (only when primary is 2..=3).
    if (2..=3).contains(&first.len()) {
        let mut extlangs = 0usize;
        while extlangs < 3
            && let Some(&sub) = rest.first()
            && sub.len() == 3
            && is_alpha(sub)
        {
            extlangs = extlangs.saturating_add(1);
            rest = rest.get(1..).unwrap_or_default();
        }
    }

    // Optional script: 4 alpha.
    if let Some(&sub) = rest.first()
        && sub.len() == 4
        && is_alpha(sub)
    {
        rest = rest.get(1..).unwrap_or_default();
    }

    // Optional region: 2 alpha or 3 digits.
    if let Some(&sub) = rest.first()
        && ((sub.len() == 2 && is_alpha(sub)) || (sub.len() == 3 && is_digit(sub)))
    {
        rest = rest.get(1..).unwrap_or_default();
    }

    // Optional variants: 5..=8 alnum, or 4 chars starting with digit + 3 alnum.
    while let Some(&sub) = rest.first() {
        let is_variant = ((5..=8).contains(&sub.len()) && is_alnum(sub))
            || (sub.len() == 4
                && sub.as_bytes().first().is_some_and(u8::is_ascii_digit)
                && is_alnum(sub));
        if is_variant {
            rest = rest.get(1..).unwrap_or_default();
        } else {
            break;
        }
    }

    // Optional extensions: singleton (1 alnum, != 'x') + 1+ subtags of 2..=8 alnum.
    let mut seen_singletons = [false; 128];
    while let Some(&singleton) = rest.first() {
        if singleton.len() != 1 || singleton.eq_ignore_ascii_case("x") || !is_alnum(singleton) {
            break;
        }
        let key = usize::from(
            singleton
                .as_bytes()
                .first()
                .copied()
                .unwrap_or(0)
                .to_ascii_lowercase(),
        );
        if seen_singletons.get(key).copied().unwrap_or(true) {
            return false;
        }
        if let Some(slot) = seen_singletons.get_mut(key) {
            *slot = true;
        }
        rest = rest.get(1..).unwrap_or_default();
        let mut ext_count = 0usize;
        while let Some(&sub) = rest.first()
            && (2..=8).contains(&sub.len())
            && is_alnum(sub)
        {
            ext_count = ext_count.saturating_add(1);
            rest = rest.get(1..).unwrap_or_default();
        }
        if ext_count == 0 {
            return false;
        }
    }

    // Optional trailing private-use: `x` + 1+ subtags of 1..=8 alnum.
    if let Some(&sub) = rest.first()
        && sub.eq_ignore_ascii_case("x")
    {
        rest = rest.get(1..).unwrap_or_default();
        if rest.is_empty() {
            return false;
        }
        return rest
            .iter()
            .all(|s| (1..=8).contains(&s.len()) && is_alnum(s));
    }

    rest.is_empty()
}

impl AsRef<str> for LanguageTag {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for LanguageTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<LanguageTag> for String {
    fn from(tag: LanguageTag) -> Self {
        tag.0
    }
}

impl TryFrom<String> for LanguageTag {
    type Error = LiveError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Decoded telephony/transport event received on a live session
/// ([`super::LiveEvent::Transport`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TransportEvent {
    /// Outbound or inbound call is ringing (`transport.ringing`).
    Ringing {
        /// Provider call identifier, when reported.
        call_id: Option<String>,
    },
    /// Call was answered (`transport.answered`).
    Answered {
        /// Provider call identifier, when reported.
        call_id: Option<String>,
    },
    /// DTMF tone received from the remote caller (`transport.dtmf.received`).
    DtmfReceived {
        /// DTMF digit (`"0"`–`"9"`, `"*"`, `"#"`, `"A"`–`"D"`).
        digit: String,
        /// Tone duration in milliseconds, when reported.
        duration_ms: Option<u64>,
    },
    /// DTMF tone sent toward the remote peer (`transport.dtmf.send`).
    DtmfSend {
        /// DTMF digit.
        digit: String,
        /// Tone duration in milliseconds, when reported.
        duration_ms: Option<u64>,
    },
    /// Transport-level failure reported by the provider (`transport.failed`).
    Failed {
        /// Provider error code, when reported.
        code: Option<String>,
        /// Human-readable failure description.
        message: String,
    },
}

/// Decoded Responses backend stream event received inside a live session
/// (`response.event` -> [`super::LiveEvent::Backend`]).
#[derive(Clone, Debug, PartialEq)]
pub enum BackendEvent {
    /// Backend response lifecycle event (`response.created`,
    /// `response.in_progress`, `response.completed`, `response.failed`,
    /// `response.incomplete`).
    Lifecycle {
        /// Responses event type (for example `"response.completed"`).
        kind: String,
        /// Resolved response status string, when reported.
        status: Option<String>,
        /// Error description on failure, when reported.
        error: Option<String>,
    },
    /// Incremental text output delta from the backend response.
    TextDelta(String),
    /// Incremental reasoning text or summary delta from the backend response.
    ReasoningDelta(String),
    /// Completed backend tool call (also emitted as [`super::LiveEvent::ToolCall`]).
    ToolCall {
        /// Tool call identifier (`call_id`).
        call: String,
        /// Tool name.
        name: String,
        /// JSON arguments string.
        arguments: String,
    },
    /// Any other recognized Responses stream event (`kind` + payload).
    Other {
        /// Responses event type.
        kind: String,
        /// Event payload JSON.
        payload: Value,
    },
}

/// Snapshot of a live session's resolved configuration reported by
/// [`super::LiveEvent::Described`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionSnapshot {
    /// Provider session id, when reported.
    pub id: Option<String>,
    /// Resolved session model id, when reported.
    pub model: Option<String>,
    /// Resolved session instructions, when reported.
    pub instructions: Option<String>,
    /// Provider session status string (for example `"active"` or `"closed"`).
    pub status: Option<String>,
    /// Whether input audio is currently muted, when reported.
    pub muted: Option<bool>,
    /// Any additional provider fields not mapped to typed fields above.
    pub extra: BTreeMap<String, Value>,
}

/// Split `text` into ordered chunks of at most `max_bytes` UTF-8 bytes each,
/// preferring newline boundaries.
///
/// - Never splits inside a multi-byte UTF-8 character.
/// - When a single line exceeds `max_bytes`, splits that line on the largest
///   UTF-8 character boundary `<= max_bytes` (or advances by one character if a
///   single character is wider than `max_bytes`).
/// - Returns an empty `Vec` when `text` is empty or `max_bytes == 0`.
#[must_use]
pub fn split_at_lines(text: &str, max_bytes: usize) -> Vec<String> {
    if text.is_empty() || max_bytes == 0 {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut current = String::new();

    for line in text.split_inclusive('\n') {
        if !current.is_empty() && current.len().saturating_add(line.len()) > max_bytes {
            parts.push(std::mem::take(&mut current));
        }
        if line.len() <= max_bytes {
            current.push_str(line);
        } else {
            if !current.is_empty() {
                parts.push(std::mem::take(&mut current));
            }
            let mut rest = line;
            while !rest.is_empty() {
                if rest.len() <= max_bytes {
                    current.push_str(rest);
                    break;
                }
                let mut cut = 0usize;
                for (idx, ch) in rest.char_indices() {
                    let end = idx.saturating_add(ch.len_utf8());
                    if end > max_bytes {
                        if cut == 0 {
                            cut = end;
                        }
                        break;
                    }
                    cut = end;
                }
                if let Some((head, tail)) = rest.split_at_checked(cut) {
                    parts.push(head.to_owned());
                    rest = tail;
                } else {
                    break;
                }
            }
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

/// Per-session options shared across live voice machines.
///
/// Providers apply the options supported by their wire protocol: `raw_events`
/// applies to all JSON live wires; `error_policy` applies to OpenAI GPT Live
/// and Realtime; `receipt_deadline` and `close_wait` apply to wires that wait
/// for provider receipts and orderly close acknowledgments (OpenAI GPT Live).
/// A deadline of `Some(Duration::ZERO)` becomes due immediately on the next
/// eligible tick.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiveOptions {
    /// Emit unrecognized provider JSON frames as [`super::LiveEvent::Raw`].
    pub raw_events: bool,
    /// Timeout waiting for a command receipt before emitting
    /// [`LiveError::ReceiptTimedOut`]. `None` disables receipt timeouts.
    pub receipt_deadline: Option<Duration>,
    /// Policy deciding which provider errors the session survives.
    pub error_policy: ErrorPolicy,
    /// Timeout waiting for the provider's close confirmation after sending
    /// [`super::LiveControl::Close`] (default 10 s).
    pub close_wait: Duration,
}

impl Default for LiveOptions {
    fn default() -> Self {
        Self {
            raw_events: false,
            receipt_deadline: None,
            error_policy: ErrorPolicy::survive_all(),
            close_wait: DEFAULT_CLOSE_WAIT,
        }
    }
}

impl LiveOptions {
    /// Default options for OpenAI GPT Live (`raw_events: false`,
    /// `receipt_deadline: None`, [`ErrorPolicy::gpt_live`], `close_wait: 10 s`).
    #[must_use]
    pub fn gpt_live() -> Self {
        Self {
            raw_events: false,
            receipt_deadline: None,
            error_policy: ErrorPolicy::gpt_live(),
            close_wait: DEFAULT_CLOSE_WAIT,
        }
    }
}
