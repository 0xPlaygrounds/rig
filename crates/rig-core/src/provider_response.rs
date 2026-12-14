//! Preserved provider error responses and their machine codes.
//!
//! ```
//! use rig_core::ProviderResponseError;
//!
//! let reply = ProviderResponseError::new(http::StatusCode::TOO_MANY_REQUESTS, "slow down");
//! assert!(reply.is_retryable());
//! ```
use std::time::{Duration, SystemTime};

use http::StatusCode;

use crate::error::FailureClass;

/// A raw provider error body with captured transport metadata.
/// Callers must supply the provider's actual payload, not a generated diagnostic.
/// Serialization omits headers and route; deserialization restores them as `None`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields, rename = "ProviderResponseErrorWire")]
pub struct ProviderResponseError {
    /// HTTP status of the provider response, when it was captured alongside the body.
    #[serde(default, with = "status_u16")]
    pub status: Option<StatusCode>,
    /// Raw response body as returned by the provider.
    pub body: String,
    /// Transport request ID from response headers or SDK metadata, when captured.
    pub provider_request_id: Option<String>,
    /// Captured response headers, including rate-limit metadata. `None` means
    /// not captured, rather than an empty header set. Volatile transport
    /// headers are excluded from serialization to keep replay records stable.
    #[serde(skip)]
    pub headers: Option<http::HeaderMap>,
    /// The provider's own machine-readable code for the failure, when the
    /// transport reported one apart from the body: a gRPC status code name
    /// (`UNAVAILABLE`), an AWS exception type (`ThrottlingException`).
    /// `None` when the reply carried only a status and a body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Transport retry hint, used when neither a non-success status nor a
    /// known provider code decides; refusals are never retryable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transient: Option<bool>,
    /// Whether the decoder marked this error a content refusal.
    /// [`Self::is_refusal`] also inspects the preserved body for provider
    /// content-refusal verdicts. Refusal content in a successful model answer
    /// is separate.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub refusal: bool,
    /// The provider and request path the reply answered, when the operation
    /// records them for diagnostics (model listing does). Omitted during
    /// serialization.
    #[serde(skip)]
    pub route: Option<String>,
    /// Pre-classified failure class preserved when `body` was scrubbed so
    /// status-only re-classification cannot promote a final 429 to retryable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scrubbed_class: Option<FailureClass>,
    /// Scrubbed server wait, rounded up to milliseconds so a fractional
    /// wait equal to the remaining budget cannot admit an early retry.
    #[serde(skip)]
    pub(crate) retry_after_hint: CompactRetryAfter,
}

/// 3-byte compact representation of `Option<Duration>` that fits inside
/// `ProviderResponseError`'s existing alignment padding.
///
/// - `0` => `None`
/// - `1..=0xFF_FF_FE` => `Some(Duration::from_millis(raw - 1))` (exact ms up to ~4.66 h)
/// - `0xFF_FF_FF` => `Some(LONGEST_TIMER)` (capped sentinel for waits > ~4.66 h)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CompactRetryAfter([u8; 3]);

impl CompactRetryAfter {
    const SENTINEL: u32 = 0x00FF_FFFF;

    fn from_duration(duration: Option<Duration>) -> Self {
        let encoded = duration.map_or(0, |wait| {
            let millis = wait.as_nanos().div_ceil(1_000_000);
            millis.saturating_add(1).min(Self::SENTINEL.into())
        });
        let [b0, b1, b2, ..] = encoded.to_le_bytes();
        Self([b0, b1, b2])
    }

    pub(crate) fn to_duration(self) -> Option<Duration> {
        let [a, b, c] = self.0;
        match u32::from_le_bytes([a, b, c, 0]) {
            Self::SENTINEL => Some(crate::driver::LONGEST_TIMER),
            raw => Some(Duration::from_millis(raw.checked_sub(1)?.into())),
        }
    }
}

impl ProviderResponseError {
    /// Preserve a provider error response captured with its HTTP status.
    pub fn new(status: StatusCode, body: impl Into<String>) -> Self {
        let status = Some(status);
        Self {
            status,
            ..Self::without_status(body)
        }
    }

    /// Preserve a provider error body that has no HTTP status (gRPC / SDK
    /// transports).
    pub fn without_status(body: impl Into<String>) -> Self {
        Self {
            status: None,
            body: body.into(),
            provider_request_id: None,
            headers: None,
            code: None,
            transient: None,
            refusal: false,
            route: None,
            scrubbed_class: None,
            retry_after_hint: CompactRetryAfter::default(),
        }
    }

    /// Keep only the status, verdict and bounded wait. New transport fields
    /// must not pass through scrubbing by default.
    pub(crate) fn scrubbed(self, now: impl FnOnce() -> SystemTime) -> Self {
        let class = self.failure_class();
        let body = match self.status {
            Some(code) => format!("HTTP {} ({class})", code.as_u16()),
            None => format!("provider error ({class})"),
        };
        Self {
            status: self.status,
            scrubbed_class: Some(class),
            transient: Some(class.is_transient()),
            refusal: class == FailureClass::Refusal,
            retry_after_hint: CompactRetryAfter::from_duration(self.retry_after(now)),
            ..Self::without_status(body)
        }
    }

    /// Preserve a provider error body delivered with no HTTP status of its
    /// own: an error event inside a stream, or a non-HTTP transport's reply.
    /// An error envelope that nests an HTTP status as its numeric code
    /// (`{"error":{"code":503}}`) records it as the status, as the same
    /// envelope on a non-success response would carry it.
    pub fn from_body(body: impl Into<String>) -> Self {
        let mut reply = Self::without_status(body);
        let status = reply.located(|envelope| envelope.http_status().filter(|_| envelope.nested));
        reply.status = status.and_then(|status| StatusCode::from_u16(status).ok());
        reply
    }

    /// Mark the reply as the provider's verdict on the content: a refusal,
    /// final, never retried.
    pub fn with_refusal(mut self, refusal: bool) -> Self {
        self.refusal = refusal;
        self
    }

    /// Attach the HTTP status a transport reported beside a reply that was
    /// first preserved without one (an SDK that hands back the raw HTTP
    /// response next to its typed exception). A status already set is kept.
    pub fn with_status(mut self, status: Option<StatusCode>) -> Self {
        if self.status.is_none() {
            self.status = status;
        }
        self
    }

    /// Attach the provider's own machine-readable code for the failure.
    pub fn with_code(mut self, code: Option<String>) -> Self {
        self.code = code.filter(|code| !code.is_empty());
        self
    }

    /// Replaces the transport retry hint. A refusal, a provider code the
    /// table knows and a non-success HTTP status each outrank it.
    pub fn with_transient(mut self, transient: Option<bool>) -> Self {
        self.transient = transient;
        self
    }

    /// Whether the same request may reasonably be sent again: whether its
    /// [`failure_class`](Self::failure_class) is transient.
    pub fn is_retryable(&self) -> bool {
        self.failure_class().is_transient()
    }

    /// Whether the provider declined the content, so retrying the same request
    /// fails the same way: either the decoder marked it via
    /// [`Self::with_refusal`], the scrubbed class is [`FailureClass::Refusal`],
    /// the explicit [`Self::code`] is a refusal code, or the preserved error
    /// body carries a provider content-refusal code, OpenRouter `error_type`,
    /// Z.AI filter code `1301` alongside `contentFilter`, or known refusal
    /// wording when no structured non-refusal code already classifies it.
    pub fn is_refusal(&self) -> bool {
        if let Some(class) = self.scrubbed_class {
            return class == FailureClass::Refusal;
        }
        if self.refusal {
            return true;
        }
        if let Some(code) = self.code.as_deref() {
            if is_refusal_code(code) {
                return true;
            }
            if is_non_refusal_code(code) {
                return false;
            }
        }
        serde_json::from_str::<serde_json::Value>(&self.body).is_ok_and(|doc| refused(&doc))
    }

    /// What this reply means, decided in this order: a refusal is
    /// [`FailureClass::Refusal`]; a provider code the one table (`CODES`)
    /// classes as final or an overflow decides whatever the status, as a
    /// spent quota answers 429 (the explicit [`Self::code`], else the code
    /// the body's error envelope names, which also outranks an explicit
    /// transient code); a non-success HTTP status decides, named more closely
    /// by a code on the same side of retrying; then a code; then the number
    /// the envelope names, read as a status; then a `transient` hint is
    /// [`FailureClass::Transport`]; otherwise [`FailureClass::Final`]. A class
    /// that is not transient is [`FailureClass::ContextOverflow`] when the
    /// status is 413 or the body says the context is full.
    ///
    /// The body is read on every call, so the same envelope gets the same
    /// verdict from every decoder and transport, streamed or unary.
    pub fn failure_class(&self) -> FailureClass {
        if let Some(class) = self.scrubbed_class {
            return class;
        }
        if self.is_refusal() {
            return FailureClass::Refusal;
        }
        let envelope = self
            .located(|envelope| Some((envelope.class(), envelope.http_status())))
            .unwrap_or_default();
        let (named, number) = match self.code.as_deref().map(classify_code) {
            // A transport's own label, such as Codex's `server_error` beside
            // a spent quota, yields to a final code the body names.
            Some(explicit) => {
                let mut named = [explicit, envelope.0].into_iter().flatten();
                let decisive = named.find(|class| outranks_status(*class));
                (decisive.or(explicit), None)
            }
            None => envelope,
        };
        let class = match (named, self.status.filter(|status| !status.is_success())) {
            (Some(class), _) if outranks_status(class) => class,
            (named, Some(status)) => {
                let by_status = classify_status(status.as_u16()).unwrap_or(FailureClass::Final);
                named
                    .filter(|class| class.is_transient() == by_status.is_transient())
                    .unwrap_or(by_status)
            }
            (named, None) => named
                .or_else(|| number.and_then(classify_status))
                .or_else(|| (self.transient == Some(true)).then_some(FailureClass::Transport))
                .unwrap_or(FailureClass::Final),
        };
        let overflow = || {
            self.status == Some(StatusCode::PAYLOAD_TOO_LARGE)
                || crate::error::says_context_overflow(&self.body)
        };
        if !class.is_transient() && overflow() {
            return FailureClass::ContextOverflow;
        }
        class
    }

    /// Returns the explicit code, else the code the body's error envelope
    /// names: its first nonempty string `code`, `status` or `type`, or else
    /// its numeric code in decimal (`"429"`).
    pub fn machine_code(&self) -> Option<String> {
        self.code
            .clone()
            .or_else(|| self.located(|envelope| envelope.code()))
    }

    /// The error the body's envelope holds, as `{"error": ...}`, or the
    /// error event itself; `None` when the body carries no envelope.
    pub fn envelope_json(&self) -> Option<serde_json::Value> {
        let doc: serde_json::Value = serde_json::from_str(&self.body).ok()?;
        let envelope = envelope(&doc)?;
        let error = envelope.error?.clone();
        Some(match envelope.nested {
            true => serde_json::json!({ "error": error }),
            false => error,
        })
    }

    /// `f` applied to the error the body carries, as [`delivered`] finds it.
    fn located<T>(&self, f: impl FnOnce(Envelope<'_>) -> Option<T>) -> Option<T> {
        let doc: serde_json::Value = serde_json::from_str(&self.body).ok()?;
        delivered(&doc).and_then(f)
    }

    /// Attach the transport request id the failed response reported.
    pub fn with_provider_request_id(mut self, request_id: Option<String>) -> Self {
        self.provider_request_id = request_id.filter(|id| !id.is_empty());
        self
    }

    /// Replaces captured response headers, including rate-limit metadata.
    pub fn with_headers(mut self, headers: Option<http::HeaderMap>) -> Self {
        self.headers = headers;
        self
    }
}

impl std::fmt::Display for ProviderResponseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.status {
            Some(status) => write!(f, "status {status}: {}", self.body)?,
            None => write!(f, "{}", self.body)?,
        }
        // The id support asks for belongs in the message a caller logs.
        if let Some(request_id) = &self.provider_request_id {
            write!(f, " (request id: {request_id})")?;
        }
        if let Some(route) = &self.route {
            write!(f, " [{route}]")?;
        }
        Ok(())
    }
}

impl std::error::Error for ProviderResponseError {}

mod status_u16 {
    use http::StatusCode;
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

    pub(super) fn serialize<S: Serializer>(
        status: &Option<StatusCode>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        status.map(|status| status.as_u16()).serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<StatusCode>, D::Error> {
        Option::<u16>::deserialize(deserializer)?
            .map(StatusCode::from_u16)
            .transpose()
            .map_err(D::Error::custom)
    }
}

/// Where a provider put its error, and the code it gave it: the first
/// nonempty string and the first integer among its code fields.
#[derive(Default)]
struct Envelope<'a> {
    /// The error value itself: an object, a message string, or the event.
    error: Option<&'a serde_json::Value>,
    name: Option<&'a str>,
    number: Option<i64>,
    /// The error nests in the document (`error`, `response.error`) rather
    /// than being the document itself, an `error` event.
    nested: bool,
}

/// The one provider code → failure class table, matched in any case, for
/// every transport: HTTP envelopes, gRPC status names, AWS exception types.
/// gRPC `INTERNAL` stays out, as its transports have always left it.
const CODES: &[(&str, FailureClass)] = &[
    ("overloaded", FailureClass::Overloaded),
    ("overloaded_error", FailureClass::Overloaded),
    ("api_error", FailureClass::Overloaded),
    ("server_error", FailureClass::Overloaded),
    ("server_is_overloaded", FailureClass::Overloaded),
    ("unavailable", FailureClass::Overloaded),
    ("ServiceUnavailableException", FailureClass::Overloaded),
    ("InternalServerException", FailureClass::Overloaded),
    ("ModelNotReadyException", FailureClass::Overloaded),
    ("rate_limit_error", FailureClass::RateLimited),
    ("rate_limit_exceeded", FailureClass::RateLimited),
    ("too_many_requests", FailureClass::RateLimited),
    ("slow_down", FailureClass::RateLimited),
    ("resource_exhausted", FailureClass::RateLimited),
    ("ThrottlingException", FailureClass::RateLimited),
    ("deadline_exceeded", FailureClass::Timeout),
    ("ModelTimeoutException", FailureClass::Timeout),
    ("aborted", FailureClass::Transport),
    ("ModelStreamErrorException", FailureClass::Transport),
    ("insufficient_quota", FailureClass::Final),
    ("quota_exceeded", FailureClass::Final),
    ("billing_hard_limit_reached", FailureClass::Final),
    ("invalid_prompt", FailureClass::Final),
    ("context_length_exceeded", FailureClass::ContextOverflow),
    ("authentication_error", FailureClass::Auth),
    ("permission_error", FailureClass::Auth),
    ("invalid_api_key", FailureClass::Auth),
    ("unauthenticated", FailureClass::Auth),
    ("permission_denied", FailureClass::Auth),
    // Rig's own code for a context cache that is gone, whatever its reply says.
    (CACHE_EXPIRED, FailureClass::Final),
];

/// The code a report of an expired context cache carries.
pub(crate) const CACHE_EXPIRED: &str = "cached_content_expired";

/// Whether a code of `class` decides whatever the HTTP status says: a
/// final failure or an overflow, which no retry or new credentials cure.
const fn outranks_status(class: FailureClass) -> bool {
    matches!(class, FailureClass::Final | FailureClass::ContextOverflow)
}

/// Provider error codes denoting a content-safety refusal (OpenAI, Azure
/// OpenAI, Moonshot, Alibaba Model Studio, OpenRouter).
const REFUSAL_CODES: &[&str] = &[
    "content_filter",
    "content_policy_violation",
    "cyber_policy",
    "data_inspection_failed",
    "refusal",
];

/// Lowercase refusal phrases emitted by providers that omit a dedicated
/// refusal code (DeepSeek, Anthropic, OpenAI reasoning models).
const REFUSAL_PHRASES: &[&str] = &[
    "content exists risk",
    "output blocked by content filtering policy",
    "flagged as potentially violating our usage policy",
];

fn is_refusal_code(name: &str) -> bool {
    REFUSAL_CODES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(name))
}

/// Known structured codes that rule out free-text refusal phrase heuristics
/// (everything in [`CODES`] except `invalid_prompt`, which OpenAI reuses for
/// reasoning-model policy refusals).
fn is_non_refusal_code(name: &str) -> bool {
    classify_code(name).is_some() && !name.eq_ignore_ascii_case("invalid_prompt")
}

/// Whether `doc` carries a provider HTTP content-refusal verdict.
fn refused(doc: &serde_json::Value) -> bool {
    let has_zai_filter = doc.get("contentFilter").is_some();
    delivered(doc).is_some_and(|env| {
        env.is_refusal() || (has_zai_filter && env.code().as_deref() == Some("1301"))
    })
}

/// The class [`CODES`] gives `code`, whatever its case.
pub(crate) fn classify_code(code: &str) -> Option<FailureClass> {
    CODES
        .iter()
        .find(|(known, _)| known.eq_ignore_ascii_case(code))
        .map(|&(_, class)| class)
}

/// The class of a non-success HTTP status, `None` outside 400..=599. The
/// transient ones are those [`crate::error::retryable_status`] retries.
pub(crate) const fn classify_status(status: u16) -> Option<FailureClass> {
    Some(match status {
        401 | 403 => FailureClass::Auth,
        408 | 504 => FailureClass::Timeout,
        413 => FailureClass::ContextOverflow,
        425 => FailureClass::Transport,
        429 => FailureClass::RateLimited,
        500..=599 => FailureClass::Overloaded,
        400..=499 => FailureClass::Final,
        _ => return None,
    })
}

/// The one reader of where a provider puts its error. In order: the
/// Responses `response.failed` nesting (`response.error`); a top-level
/// `error` object, or a nonempty `error` string (a message, no code); a
/// document that is itself an `error` event, whose code is its `code`
/// alone, since its `type` is the event tag. `null`, `{}` and `""` are no
/// envelope. Whether a frame is an error at all stays its decoder's call.
fn envelope(doc: &serde_json::Value) -> Option<Envelope<'_>> {
    use serde_json::Value;
    const FIELDS: &[&str] = &["code", "status", "type"];
    let object = |value: &&Value| value.as_object().is_some_and(|fields| !fields.is_empty());
    if let Some(error) = doc.pointer("/response/error").filter(object) {
        return Some(Envelope::of(error, FIELDS, true));
    }
    match doc.get("error") {
        Some(error) if object(&error) => Some(Envelope::of(error, FIELDS, true)),
        Some(error @ Value::String(message)) if !message.is_empty() => {
            Some(Envelope::of(error, &[], true))
        }
        _ => (doc.get("type").and_then(Value::as_str) == Some("error"))
            .then(|| Envelope::of(doc, &["code"], false)),
    }
}

/// The error a body already known to be one carries, for its verdict and
/// code: where [`envelope`] locates it; in a JSON array (Gemini's non-SSE
/// stream), the first element that carries one; else the document read as
/// a bare error object, as a decoder that handed over the inner error
/// (`{"type":"overloaded_error","message":".."}`) leaves it. A bare error
/// has a nonempty string `message` and no `error` or `response` of its own,
/// and its code is its `code`, `status` or `type`.
fn delivered(doc: &serde_json::Value) -> Option<Envelope<'_>> {
    if let Some(items) = doc.as_array() {
        return items.iter().find_map(delivered);
    }
    let message = doc.get("message").and_then(serde_json::Value::as_str);
    let bare = message.is_some_and(|message| !message.is_empty())
        && doc.get("error").is_none()
        && doc.get("response").is_none();
    envelope(doc).or_else(|| bare.then(|| Envelope::of(doc, &["code", "status", "type"], false)))
}

impl<'a> Envelope<'a> {
    fn of(error: &'a serde_json::Value, fields: &[&str], nested: bool) -> Self {
        let values = || fields.iter().filter_map(|field| error.get(field));
        Self {
            error: Some(error),
            name: values().find_map(|value| value.as_str().filter(|name| !name.is_empty())),
            number: values().find_map(serde_json::Value::as_i64),
            nested,
        }
    }

    /// The name when there is one, as it says more than a number.
    fn code(&self) -> Option<String> {
        let number = || self.number.map(|number| number.to_string());
        self.name.map(str::to_owned).or_else(number)
    }

    /// The class [`CODES`] gives the name.
    fn class(&self) -> Option<FailureClass> {
        self.name.and_then(classify_code)
    }

    /// Whether the envelope's code, OpenRouter `error_type`, or message text
    /// denotes a content-policy refusal.
    fn is_refusal(&self) -> bool {
        if let Some(name) = self.name {
            if is_refusal_code(name) {
                return true;
            }
            if is_non_refusal_code(name) {
                return false;
            }
        }
        let Some(error) = self.error else {
            return false;
        };
        let extra_type = ["/error_type", "/metadata/error_type"]
            .iter()
            .find_map(|path| error.pointer(path)?.as_str());
        if extra_type.is_some_and(is_refusal_code) {
            return true;
        }
        error
            .as_str()
            .or_else(|| error.get("message")?.as_str())
            .is_some_and(|msg| {
                let lower = msg.to_ascii_lowercase();
                REFUSAL_PHRASES.iter().any(|phrase| lower.contains(phrase))
            })
    }

    fn http_status(&self) -> Option<u16> {
        let number = u16::try_from(self.number?).ok();
        number.filter(|number| (400..=599).contains(number))
    }
}

/// An id or model name as a response carries it: an empty one is none.
pub(crate) fn reported(id: Option<String>) -> Option<String> {
    id.filter(|id| !id.is_empty())
}

/// Parses an optional response body as JSON.
///
/// Returns:
/// - `Ok(Some(value))` when a body is present and valid JSON.
/// - `Ok(None)` when the body is absent or empty.
/// - `Err(error)` when a body is present but isn't valid JSON.
pub(crate) fn json(body: Option<&str>) -> Result<Option<serde_json::Value>, serde_json::Error> {
    body.filter(|body| !body.is_empty())
        .map(serde_json::from_str)
        .transpose()
}

#[cfg(test)]
mod tests;
