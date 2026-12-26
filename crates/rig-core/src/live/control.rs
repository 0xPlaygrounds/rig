//! Command identities, receipt tracking, error classification, and raw-frame
//! options for live voice sessions.

use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::{LiveError, LiveEvent, LiveWire, SetupError};
use crate::error::ProviderError;
use crate::session::Tx;

/// Default timeout waiting for the provider's close acknowledgment after
/// sending a session close request.
pub const DEFAULT_CLOSE_WAIT: Duration = Duration::from_secs(10);

/// Maximum number of unacknowledged receipted commands kept in flight at once.
pub const MAX_PENDING_RECEIPTS: usize = 256;

/// Monotonic identifier for a live control command. A provider acknowledgment
/// can identify the command only when the provider echoes its wire id.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CommandId(NonZeroU64);

impl CommandId {
    /// Wrap a non-zero command sequence number.
    ///
    /// Built-in machines refuse receipted controls unless their ids strictly
    /// increase in send-queue order, even after receipt settlement or eviction.
    /// Queuing a raw id advances automatic allocation past it. Queuing the
    /// maximum id exhausts the session's receipted commands. GPT Live
    /// includes error-only Responses items in this same sequence.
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
    last_receipted: Option<CommandId>,
}

impl CommandIds {
    pub(crate) fn new(prefix: &'static str) -> Self {
        Self {
            prefix,
            next: AtomicU64::new(1),
            last_receipted: None,
        }
    }

    pub(crate) fn prefix(&self) -> &'static str {
        self.prefix
    }

    pub(crate) fn set_prefix(&mut self, prefix: &'static str) {
        self.prefix = prefix;
    }

    pub(crate) fn next(&self) -> CommandId {
        let raw = self
            .next
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .unwrap_or(u64::MAX);
        let non_zero = NonZeroU64::new(raw).unwrap_or(NonZeroU64::MAX);
        CommandId::new(non_zero)
    }
}

/// Parse a canonical `"{prefix}-{n}"` wire identifier back into a [`CommandId`].
/// Rejects leading zeros, signs, and non-digit characters.
pub(crate) fn parse_prefixed_wire_id(prefix: &str, wire: &str) -> Option<CommandId> {
    let rest = wire.strip_prefix(prefix)?.strip_prefix('-')?;
    if !matches!(*rest.as_bytes().first()?, b'1'..=b'9') {
        return None;
    }
    rest.parse().ok().map(CommandId::new)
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
    prefix: &'static str,
    due: Option<Duration>,
    meta: M,
}

/// Pending commands in admission order, with their correlation metadata.
#[derive(Debug)]
pub(crate) struct Receipts<M>(Vec<PendingReceipt<M>>);

impl<M> Default for Receipts<M> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<M> Receipts<M> {
    /// Reserve admission without evicting anything until the caller commits.
    /// Dropping the reservation leaves every pending receipt intact. Use the
    /// same allocator for the lifetime of the table, even across prefix changes.
    pub(crate) fn prepare<'a>(
        &'a mut self,
        ids: &'a mut CommandIds,
        command: CommandId,
        now: Duration,
        deadline: Option<Duration>,
    ) -> Result<(String, impl FnOnce(M) + 'a), LiveError> {
        if Some(command) <= ids.last_receipted {
            let why = if self.0.iter().any(|entry| entry.command == command) {
                "duplicate pending command id"
            } else {
                "receipted command ids must increase"
            };
            return Err(SetupError::new("client_event_id", command.to_string(), why).into());
        }
        // A full table can roll only an untimed entry for another untimed entry.
        let evict = if self.0.len() == MAX_PENDING_RECEIPTS {
            let full = LiveError::TooManyPendingCommands {
                limit: MAX_PENDING_RECEIPTS,
            };
            if deadline.is_some() {
                return Err(full);
            }
            Some(self.0.iter().position(|e| e.due.is_none()).ok_or(full)?)
        } else {
            None
        };
        let due = deadline.map(|timeout| now.saturating_add(timeout));
        let wire = format!("{}-{command}", ids.prefix);
        let register = move |meta| {
            ids.last_receipted = Some(command);
            let next = ids.next.get_mut();
            *next = (*next).max(command.get().saturating_add(1));
            if let Some(pos) = evict {
                self.0.remove(pos);
            }
            self.0.push(PendingReceipt {
                command,
                prefix: ids.prefix,
                due,
                meta,
            });
        };
        Ok((wire, register))
    }

    /// Outstanding commands in increasing id order, without settling them.
    pub(crate) fn pending(&self) -> impl DoubleEndedIterator<Item = (CommandId, &M)> {
        self.0.iter().map(|entry| (entry.command, &entry.meta))
    }

    /// Take the first eligible receipt, leaving mismatches in place.
    pub(crate) fn take(
        &mut self,
        mut matches: impl FnMut((&str, CommandId), &M) -> bool,
    ) -> Option<(CommandId, M)> {
        let pos = self
            .0
            .iter()
            .position(|e| matches((e.prefix, e.command), &e.meta))?;
        let entry = self.0.remove(pos);
        Some((entry.command, entry.meta))
    }

    /// Correlate an acknowledgment without consuming a mismatched receipt.
    pub(crate) fn take_wire(
        &mut self,
        ids: &CommandIds,
        wire: &str,
        matches: impl Fn(&M) -> bool,
    ) -> Option<(CommandId, M)> {
        let id = parse_prefixed_wire_id(ids.prefix, wire)?;
        // Changing the active prefix must not relabel an outstanding command.
        self.take(|key, meta| key == (ids.prefix, id) && matches(meta))
    }

    pub(crate) fn next_deadline(&self) -> Option<Duration> {
        self.0.iter().filter_map(|entry| entry.due).min()
    }

    /// Settle all due receipts in admission order, even with mixed deadlines.
    pub(crate) fn expire<W: LiveWire, E>(
        &mut self,
        now: Duration,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        for entry in self
            .0
            .extract_if(.., |e| e.due.is_some_and(|due| due <= now))
        {
            out.emit(LiveEvent::Refused {
                command: entry.command,
                error: LiveError::ReceiptTimedOut,
            })?;
        }
        Ok(())
    }

    /// Report the correlated refusal or session error after any fatal drain.
    pub(crate) fn report<W: LiveWire, E>(
        &mut self,
        command: Option<CommandId>,
        error: LiveError,
        out: &mut Tx<W, LiveEvent<E>>,
    ) -> Result<(), ProviderError> {
        let fatal = matches!(
            error,
            LiveError::Provider {
                class: ErrorClass::EndsSession,
                ..
            }
        );
        if fatal {
            for entry in self.0.drain(..) {
                out.emit(LiveEvent::Refused {
                    command: entry.command,
                    error: error.clone(),
                })?;
            }
        }
        out.emit(LiveEvent::refusal(command, error))?;
        if fatal {
            out.close(None);
        }
        Ok(())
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
        let Some(actual) = code else { return false };
        match self {
            Self::Code(code) => actual == code,
            Self::CodeAndParam {
                code,
                param: expected,
            } => actual == code && param == Some(expected),
            Self::CodeAndMessage { code, contains } => {
                actual == code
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
    /// Survive no provider error: every error ends the session. On GPT Live an
    /// error that names a pending command does not, unless that is a close: end
    /// the session on its [`Refused`](super::LiveEvent::Refused) if you want that.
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

/// Cumulative usage reported by a live session.
///
/// Every counter is optional so an omitted field remains `None` and is never
/// conflated with a reported `Some(0)`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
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
    /// Session time the provider reports so far, when it reports one.
    pub session_time: Option<Duration>,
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
    if raw.len() > 35 {
        return false;
    }
    let mut parts = raw.split('-');
    // Every subtag, including private use, shares this alphabet and size bound.
    if parts
        .clone()
        .any(|s| !(1..=8).contains(&s.len()) || !s.bytes().all(|b| b.is_ascii_alphanumeric()))
    {
        return false;
    }
    let Some(language) = parts.next() else {
        return false;
    };
    if language.eq_ignore_ascii_case("x") {
        return parts.next().is_some();
    }
    let alpha = |s: &str| s.bytes().all(|b| b.is_ascii_alphabetic());
    if language.len() < 2 || !alpha(language) {
        return false;
    }

    let mut rest = parts.peekable();
    if language.len() <= 3 {
        for _ in 0..3 {
            if rest.next_if(|s| s.len() == 3 && alpha(s)).is_none() {
                break;
            }
        }
    }
    // Script and region each occur at most once, in that order.
    rest.next_if(|s| s.len() == 4 && alpha(s));
    rest.next_if(|s| {
        (s.len() == 2 && alpha(s)) || (s.len() == 3 && s.bytes().all(|b| b.is_ascii_digit()))
    });
    let variant = |s: &&str| {
        s.len() >= 5 || (s.len() == 4 && s.as_bytes().first().is_some_and(u8::is_ascii_digit))
    };
    while rest.next_if(variant).is_some() {}

    let extension_part = |s: &&str| s.len() >= 2;
    let mut seen = std::collections::BTreeSet::new();
    while let Some(singleton) = rest.next() {
        let [key] = singleton.as_bytes() else {
            return false;
        };
        if key.eq_ignore_ascii_case(&b'x') {
            return rest.next().is_some();
        }
        if !seen.insert(key.to_ascii_lowercase()) || rest.next_if(extension_part).is_none() {
            return false;
        }
        while rest.next_if(extension_part).is_some() {}
    }
    true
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
    if max_bytes == 0 {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut rest = text;
    while rest.len() > max_bytes {
        // A single wide character must still advance the cursor.
        let limit = rest
            .floor_char_boundary(max_bytes)
            .max(rest.ceil_char_boundary(1));
        let (prefix, _) = rest.split_at(limit);
        let cut = prefix.rfind('\n').map_or(limit, |newline| newline + 1);
        let (head, tail) = rest.split_at(cut);
        parts.push(head.to_owned());
        rest = tail;
    }
    if !rest.is_empty() {
        parts.push(rest.to_owned());
    }
    parts
}

/// Per-session options shared across live voice machines.
///
/// Providers apply the options supported by their wire protocol: `raw_events`
/// applies to all JSON live wires. OpenAI GPT Live and Realtime apply
/// `error_policy` and `receipt_deadline`. GPT Live also uses `close_wait`
/// while waiting for an orderly close acknowledgment.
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
    /// [`LiveError::ReceiptTimedOut`]. Timed commands refuse admission at
    /// capacity. `None` is best effort: at capacity the oldest untimed
    /// receipt is forgotten without notification. Timed entries never roll off.
    /// Deadlines apply only while the session is running. A fatal provider
    /// error refuses outstanding commands. On orderly close or link failure,
    /// stop waiting for receipts when the session ends. A timeout does not
    /// establish whether the provider processed the command.
    pub receipt_deadline: Option<Duration>,
    /// Policy deciding which provider errors the session survives.
    pub error_policy: ErrorPolicy,
    /// Timeout waiting for the provider's close confirmation after sending
    /// [`super::LiveControl::Close`] (default 10 s).
    pub close_wait: Duration,
    /// Skip a frame that is not JSON, and audio that is not base64, and tell
    /// it as [`LiveError::Unreadable`]. By default either ends the session.
    /// What the skipped frame said is lost, such as the end of a reply. An OpenAI Realtime
    /// reply whose start was skipped begins at its next frame.
    pub skip_unreadable: bool,
}

impl Default for LiveOptions {
    fn default() -> Self {
        Self {
            raw_events: false,
            receipt_deadline: None,
            error_policy: ErrorPolicy::survive_all(),
            close_wait: DEFAULT_CLOSE_WAIT,
            skip_unreadable: false,
        }
    }
}
