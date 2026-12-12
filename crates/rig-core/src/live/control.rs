//! Command identities, receipt tracking, error classification, and raw-frame
//! options for live voice sessions.

use std::collections::VecDeque;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::{LiveError, SetupError};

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
            return Err(LiveError::Invalid(SetupError::new(
                "client_event_id",
                command.to_string(),
                "duplicate pending command id",
            )));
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
/// [`LiveOptions::raw_events`] is enabled, or a typed frame a machine's
/// documentation says it also mirrors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RawFrame {
    /// The frame's `type` field, empty when absent or not a string.
    pub kind: String,
    /// Verbatim JSON frame text as received on the wire.
    pub body: String,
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

/// Validated BCP-47 language tag (for example `"en"`, `"es"`, `"en-US"`).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct LanguageTag(String);

impl LanguageTag {
    /// Validate and construct a BCP-47 language tag (RFC 5646 langtag or
    /// private-use tag).
    ///
    /// # Errors
    /// Returns [`LiveError::Invalid`] when `tag` is empty, longer than 35
    /// characters, or fails RFC 5646 subtag syntax validation.
    pub fn new(tag: impl Into<String>) -> Result<Self, LiveError> {
        let raw = tag.into();
        if is_valid_bcp47(&raw) {
            Ok(Self(raw))
        } else {
            Err(LiveError::Invalid(SetupError::new(
                "language",
                format!("<invalid {} bytes>", raw.len()),
                "invalid BCP-47 language tag",
            )))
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
    /// Realtime also mirrors three transcript frames it types as
    /// [`super::LiveEvent::Heard`] and [`super::LiveEvent::Said`]:
    /// `conversation.item.input_audio_transcription.delta`,
    /// `response.output_audio_transcript.done` and
    /// `response.audio_transcript.done`. It mirrors no other typed frame.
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
