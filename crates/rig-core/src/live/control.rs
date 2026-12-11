//! Command identities, receipt tracking, error classification, and raw-frame
//! options for live voice sessions.

use std::collections::VecDeque;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::LiveError;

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
struct PendingReceipt {
    command: CommandId,
    due: Option<Duration>,
}

/// Bounded table of in-flight receipted commands, matched by [`CommandId`]
/// rather than arrival order.
#[derive(Debug)]
pub(crate) struct Receipts {
    limit: usize,
    pending: VecDeque<PendingReceipt>,
}

impl Default for Receipts {
    fn default() -> Self {
        Self::with_limit(MAX_PENDING_RECEIPTS)
    }
}

impl Receipts {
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

    /// Record a command waiting for a provider receipt.
    ///
    /// Rejects duplicate in-flight command ids. When a finite `deadline` is
    /// set and the table is full, fails with [`LiveError::TooManyPendingCommands`].
    /// When `deadline` is `None` and the table is full, evicts the oldest
    /// untimed entry so long sessions whose peer omits an acknowledgment cannot
    /// wedge permanently while memory stays bounded.
    pub(crate) fn register(
        &mut self,
        command: CommandId,
        now: Duration,
        deadline: Option<Duration>,
    ) -> Result<(), LiveError> {
        self.check_register(command, deadline)?;
        if self.pending.len() >= self.limit
            && deadline.is_none()
            && let Some(pos) = self.pending.iter().position(|entry| entry.due.is_none())
        {
            self.pending.remove(pos);
        }
        let due = deadline.map(|timeout| now.saturating_add(timeout));
        self.pending.push_back(PendingReceipt { command, due });
        Ok(())
    }

    /// Remove and confirm a pending command by id, regardless of order.
    pub(crate) fn take(&mut self, command: CommandId) -> bool {
        let Some(pos) = self
            .pending
            .iter()
            .position(|entry| entry.command == command)
        else {
            return false;
        };
        self.pending.remove(pos);
        true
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

/// Per-session options shared across live voice machines.
///
/// Providers apply the options supported by their wire protocol: `raw_events`
/// applies to all JSON live wires; `error_policy` applies to OpenAI GPT Live
/// and Realtime; `receipt_deadline` applies to wires that correlate commands
/// with `client_event_id` receipts (currently OpenAI GPT Live). A deadline of
/// `Some(Duration::ZERO)` becomes due immediately on the next eligible tick.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiveOptions {
    /// Emit unrecognized provider JSON frames as [`super::LiveEvent::Raw`].
    pub raw_events: bool,
    /// Timeout waiting for a command receipt before emitting
    /// [`LiveError::ReceiptTimedOut`]. `None` disables receipt timeouts.
    pub receipt_deadline: Option<Duration>,
    /// Policy deciding which provider errors the session survives.
    pub error_policy: ErrorPolicy,
}

impl Default for LiveOptions {
    fn default() -> Self {
        Self {
            raw_events: false,
            receipt_deadline: None,
            error_policy: ErrorPolicy::survive_all(),
        }
    }
}

impl LiveOptions {
    /// Default options for OpenAI GPT Live (`raw_events: false`,
    /// `receipt_deadline: None`, [`ErrorPolicy::gpt_live`]).
    #[must_use]
    pub fn gpt_live() -> Self {
        Self {
            raw_events: false,
            receipt_deadline: None,
            error_policy: ErrorPolicy::gpt_live(),
        }
    }
}
