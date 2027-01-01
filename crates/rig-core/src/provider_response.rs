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
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{
    FailureClass, context_overflow_lower, is_not_found_signal, model_unavailable_lower,
};

/// A raw provider error body with captured transport metadata.
/// Callers must supply the provider's actual payload, not a generated diagnostic.
/// Serialization omits headers, route and scrubbed retry hints. Deserialization
/// restores them as `None`.
/// If body redaction changes the verdict recoverable from these fields, the
/// wire freezes it as scrubbed, also suppressing later transport ID stamping.
/// `Display` shows only the operational summary; read the fields for the
/// full diagnostic. `Debug` and serialization still contain sensitive data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderResponseError {
    /// HTTP status of the provider response, when it was captured alongside the body.
    pub status: Option<StatusCode>,
    /// Raw response body as returned by the provider.
    pub body: String,
    /// The driver's idle bound expired while reading a non-success HTTP body.
    /// No body bytes are retained in that case. False does not guarantee a
    /// complete read: truncation and read errors do not set this flag, and
    /// serialization omits it.
    pub body_stalled: bool,
    /// Transport request ID from response headers or SDK metadata, when captured.
    pub provider_request_id: Option<String>,
    /// Captured response headers, including rate-limit metadata. `None` means
    /// not captured, rather than an empty header set. Volatile transport
    /// headers are excluded from serialization to keep replay records stable.
    pub headers: Option<http::HeaderMap>,
    /// The explicit transport code, or the machine code captured from the
    /// original envelope. Clearing `body` does not discard it. Construct a new
    /// reply for a different payload and use [`Self::with_code`] for overrides.
    pub code: Option<String>,
    /// Transport retry hint, used when neither a non-success status nor a
    /// known provider code decides; refusals are never retryable.
    pub transient: Option<bool>,
    /// Whether the decoder marked this error a content refusal.
    /// [`Self::is_refusal`] also inspects the preserved body for provider
    /// content-refusal verdicts. Refusal content in a successful model answer
    /// is separate.
    pub refusal: bool,
    /// The provider and request path the reply answered, when the operation
    /// records them for diagnostics (model listing does). Omitted during
    /// serialization.
    pub route: Option<Box<str>>,
    facts: Facts,
    /// Only scrubbed replies need separate storage for a parsed hint.
    pub(crate) retry_after_hint: Option<Box<RetryAfter>>,
}

// Keep the envelope's independent signals even when a transport supplies
// another label. Three bytes fit alongside the public fields without padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Facts {
    Captured {
        named: Option<FailureClass>,
        number: Option<FailureClass>,
        flags: u8,
    },
    Scrubbed(FailureClass),
}

const EXPLICIT: u8 = 1;
const REFUSED: u8 = 2;
const NOT_FOUND: u8 = 4;
const OVERFLOW: u8 = 8;
const MODEL_UNAVAILABLE: u8 = 16;
const MENTIONS_MODEL: u8 = 32;

/// An HTTP date keeps aging while the response body is pending.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetryAfter {
    Delay(Duration),
    At(SystemTime),
}

impl ProviderResponseError {
    /// Preserve a provider error response captured with its HTTP status.
    pub fn new(status: StatusCode, body: impl Into<String>) -> Self {
        Self::without_status(body).with_status(Some(status))
    }

    /// Preserve a provider error body that has no HTTP status (gRPC / SDK
    /// transports).
    pub fn without_status(body: impl Into<String>) -> Self {
        Self::capture(body.into(), None, false)
    }

    fn capture(body: String, code: Option<String>, infer_status: bool) -> Self {
        let doc = serde_json::from_str(&body).unwrap_or_default();
        let env = Envelope::read(&doc);
        let status = env
            .http_status()
            .filter(|_| infer_status && env.nested)
            .and_then(|s| StatusCode::from_u16(s).ok());
        let facts = env.facts(&body, code.is_some());
        let code = code.or_else(|| env.code());
        Self {
            status,
            body,
            body_stalled: false,
            provider_request_id: None,
            headers: None,
            code,
            facts,
            transient: None,
            refusal: false,
            route: None,
            retry_after_hint: None,
        }
    }

    pub(crate) fn is_scrubbed(&self) -> bool {
        matches!(self.facts, Facts::Scrubbed(_))
    }

    /// Keep only the status, stall flag, verdict and typed retry hint. New transport
    /// fields must not pass through scrubbing by default.
    pub(crate) fn scrubbed(self) -> Self {
        let class = self.failure_class();
        let body = match self.status {
            Some(code) => format!("HTTP {} ({class})", code.as_u16()),
            None => format!("provider error ({class})"),
        };
        Self {
            status: self.status,
            body_stalled: self.body_stalled,
            facts: Facts::Scrubbed(class),
            retry_after_hint: self.retry_hint().map(Box::new),
            transient: Some(class.is_transient()),
            refusal: class == FailureClass::Refusal,
            ..Self::without_status(body)
        }
    }

    /// Preserve a provider error body delivered with no HTTP status of its
    /// own: an error event inside a stream, or a non-HTTP transport's reply.
    /// An error envelope that nests an HTTP status as its numeric code
    /// (`{"error":{"code":503}}`) records it as the status, as the same
    /// envelope on a non-success response would carry it.
    pub fn from_body(body: impl Into<String>) -> Self {
        Self::capture(body.into(), None, true)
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
        self.status = self.status.or(status);
        self
    }

    /// Set the transport code. `None` removes an override and recovers the
    /// envelope label if the original body is still present.
    pub fn with_code(mut self, code: Option<String>) -> Self {
        let code = reported(code);
        match (&mut self.facts, code) {
            (Facts::Captured { flags, .. }, None) if *flags & EXPLICIT != 0 => {
                *flags &= !EXPLICIT;
                let doc = serde_json::from_str(&self.body).unwrap_or_default();
                self.code = Envelope::read(&doc).code();
            }
            (Facts::Captured { flags, .. }, Some(label)) => {
                *flags |= EXPLICIT;
                self.code = Some(label);
            }
            (Facts::Captured { .. }, None) => {}
            (Facts::Scrubbed(_), code) => self.code = code,
        }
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
        self.failure_class() == FailureClass::Refusal
    }

    /// What this reply means, decided in this order: a refusal is
    /// [`FailureClass::Refusal`]; a provider code the one table (`CODES`)
    /// classes as final or an overflow decides whatever the status, as a
    /// spent quota answers 429 (the explicit [`Self::code`], else the code
    /// the body's error envelope names, which also outranks an explicit
    /// transient code); a non-success HTTP status decides, named more closely
    /// by a code on the same side of retrying; then a code; then the number
    /// the envelope names, read as a status. A nested `internal_server_error`
    /// with a three-digit `5xx` string code contributes the same class
    /// unless a non-transient envelope `status` rules it out. The string
    /// never supplies an HTTP status. Then a `transient` hint is
    /// [`FailureClass::Transport`]; otherwise [`FailureClass::Final`]. A class
    /// that is not transient is [`FailureClass::ContextOverflow`] when the
    /// status is 413 or the body says the context is full.
    ///
    /// Codes and wording signals are captured at construction. Clearing the
    /// original body does not discard them or freeze transport decisions.
    pub fn failure_class(&self) -> FailureClass {
        self.classify(self.facts)
    }

    fn classify(&self, facts: Facts) -> FailureClass {
        let (body, number, flags) = match facts {
            Facts::Scrubbed(class) => return class,
            Facts::Captured {
                named,
                number,
                flags,
            } => (named, number, flags),
        };
        let code = self.code.as_deref();
        if self.refusal || code.and_then(refusal_code).unwrap_or(flags & REFUSED != 0) {
            return FailureClass::Refusal;
        }
        // Even an unknown transport label hides the envelope code, except
        // that a spent quota or overflow wins over a transient label.
        let named = code.map_or(body, classify_code);
        let decisive = [named, body]
            .into_iter()
            .flatten()
            .find(|class| matches!(class, FailureClass::Final | FailureClass::ContextOverflow));
        let class = if let Some(class) = decisive {
            class
        } else if let Some(status) = self.status.filter(|status| !status.is_success()) {
            let by_status = classify_status(status.as_u16()).unwrap_or(FailureClass::Final);
            named
                .filter(|class| class.is_transient() == by_status.is_transient())
                .unwrap_or(by_status)
        } else {
            named
                .or_else(|| number.filter(|_| flags & EXPLICIT == 0))
                .or_else(|| (self.transient == Some(true)).then_some(FailureClass::Transport))
                .unwrap_or(FailureClass::Final)
        };
        let overflow = self.status == Some(StatusCode::PAYLOAD_TOO_LARGE) || flags & OVERFLOW != 0;
        if !class.is_transient() && overflow {
            return FailureClass::ContextOverflow;
        }
        let not_found = is_not_found_signal(self.status.map(|s| s.as_u16()), code)
            || (self.status.is_none() && flags & NOT_FOUND != 0);
        if matches!(class, FailureClass::Final | FailureClass::Auth)
            && code != Some(CACHE_EXPIRED)
            && (flags & MODEL_UNAVAILABLE != 0 || (not_found && flags & MENTIONS_MODEL != 0))
        {
            return FailureClass::ModelUnavailable;
        }
        class
    }

    /// Returns the explicit code, else the code the body's error envelope
    /// names: its first nonempty string `code`, `status` or `type`, or else
    /// its numeric code in decimal (`"429"`).
    pub fn machine_code(&self) -> Option<String> {
        self.code.clone()
    }

    /// The error the body's envelope holds, as `{"error": ...}`, or the
    /// error event itself; `None` when the body carries no envelope.
    pub fn envelope_json(&self) -> Option<Value> {
        let doc = serde_json::from_str(&self.body).ok()?;
        if let Some(error) = nested_error(&doc) {
            return Some(serde_json::json!({ "error": error }));
        }
        is_error_event(&doc).then_some(doc)
    }

    /// Attach the transport request id the failed response reported.
    pub fn with_provider_request_id(mut self, request_id: Option<String>) -> Self {
        self.provider_request_id = reported(request_id);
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
        crate::error::OperationalError::from(self).fmt(f)
    }
}

impl std::error::Error for ProviderResponseError {}

// Preserve the existing wire shape: an envelope code travels in its body,
// not as an explicit override. After removal carry the code separately.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderResponseErrorWire<S> {
    status: Option<u16>,
    body: S,
    provider_request_id: Option<S>,
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<S>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transient: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    refusal: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    scrubbed_class: Option<FailureClass>,
}

impl Serialize for ProviderResponseError {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Both fields are publicly mutable. Elide a code only when the
        // body on the wire can still supply it.
        let doc = serde_json::from_str(&self.body).unwrap_or_default();
        let env = Envelope::read(&doc);
        let explicit = matches!(self.facts, Facts::Captured { flags, .. } if flags & EXPLICIT != 0);
        let code = self
            .code
            .as_deref()
            .filter(|_| explicit || env.code() != self.code);
        // If redaction erased decisive evidence, only a scrubbed verdict can
        // represent the loss on the old wire. This also withholds future IDs.
        let wire = env.facts(&self.body, code.is_some());
        let scrubbed_class = match self.facts {
            Facts::Scrubbed(class) => Some(class),
            _ if self.facts != wire => {
                Some(self.failure_class()).filter(|&class| class != self.classify(wire))
            }
            _ => None,
        };
        ProviderResponseErrorWire {
            status: self.status.map(|s| s.as_u16()),
            body: self.body.as_str(),
            provider_request_id: self.provider_request_id.as_deref(),
            code,
            transient: self.transient,
            refusal: self.refusal,
            scrubbed_class,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ProviderResponseError {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = ProviderResponseErrorWire::deserialize(deserializer)?;
        let mut reply = Self::capture(wire.body, wire.code, false);
        if let Some(class) = wire.scrubbed_class {
            reply.facts = Facts::Scrubbed(class);
        }
        Ok(Self {
            status: wire
                .status
                .map(StatusCode::from_u16)
                .transpose()
                .map_err(serde::de::Error::custom)?,
            provider_request_id: wire.provider_request_id,
            transient: wire.transient,
            refusal: wire.refusal,
            ..reply
        })
    }
}

/// Where a provider put its error, and the code it gave it: the first
/// nonempty string and the first integer among its code fields.
#[derive(Default)]
struct Envelope<'a> {
    /// The error value itself: an object, a message string, or the event.
    error: Option<&'a Value>,
    name: Option<&'a str>,
    number: Option<i64>,
    /// The error nests in the document (`error`, `response.error`) rather
    /// than being the document itself, an `error` event.
    nested: bool,
    content_filter: bool,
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
    (
        crate::error::CONTEXT_OVERFLOW,
        FailureClass::ContextOverflow,
    ),
    ("authentication_error", FailureClass::Auth),
    ("permission_error", FailureClass::Auth),
    ("invalid_api_key", FailureClass::Auth),
    ("unauthenticated", FailureClass::Auth),
    ("permission_denied", FailureClass::Auth),
    ("model_not_found", FailureClass::ModelUnavailable),
    ("invalid_model", FailureClass::ModelUnavailable),
    ("ModelNotFoundException", FailureClass::ModelUnavailable),
    ("DeploymentNotFound", FailureClass::ModelUnavailable),
    // Rig's own code for a context cache that is gone, whatever its reply says.
    (CACHE_EXPIRED, FailureClass::Final),
];

/// The code a report of an expired context cache carries.
pub(crate) const CACHE_EXPIRED: &str = "cached_content_expired";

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

/// Known codes rule out refusal wording except for `invalid_prompt`,
/// which OpenAI also uses for policy refusals.
fn refusal_code(name: &str) -> Option<bool> {
    if is_refusal_code(name) {
        return Some(true);
    }
    (classify_code(name).is_some() && !name.eq_ignore_ascii_case("invalid_prompt")).then_some(false)
}

/// The class [`CODES`] gives `code`, whatever its case.
pub(crate) fn classify_code(code: &str) -> Option<FailureClass> {
    CODES
        .iter()
        .find(|(known, _)| known.eq_ignore_ascii_case(code))
        .map(|&(_, class)| class)
}

/// Classifies a provider machine code using Rig's built-in code tables,
/// independent of HTTP status or response body wording.
///
/// Matching is ASCII case-insensitive. Returns `None` for unknown codes;
/// `None` does not imply retryability.
pub fn classify_provider_code(code: &str) -> Option<FailureClass> {
    if is_refusal_code(code) {
        return Some(FailureClass::Refusal);
    }
    classify_code(code)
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

/// A nonempty `response.error` object outranks a nonempty `error` object
/// or message. Only the top-level field accepts a string.
fn nested_error(doc: &Value) -> Option<&Value> {
    let object = |value: &&Value| value.as_object().is_some_and(|fields| !fields.is_empty());
    doc.get("response")
        .and_then(|response| response.get("error"))
        .filter(object)
        .or_else(|| {
            doc.get("error")
                .filter(|value| object(value) || value.as_str().is_some_and(|s| !s.is_empty()))
        })
}

fn is_error_event(doc: &Value) -> bool {
    doc.get("type").and_then(Value::as_str) == Some("error")
}

/// The error a body already known to be one carries, for its verdict and
/// code: a nested error or error event; in a JSON array (Gemini's non-SSE
/// stream), the first element that carries one; else the document read as
/// a bare error object, as a decoder that handed over the inner error
/// (`{"type":"overloaded_error","message":".."}`) leaves it. A bare error
/// has a nonempty string `message` and no `error` or `response` of its own,
/// and its code is its `code`, `status` or `type`.
fn delivered(doc: &Value) -> Option<Envelope<'_>> {
    const FIELDS: &[&str] = &["code", "status", "type"];
    if let Some(items) = doc.as_array() {
        return items.iter().find_map(delivered);
    }
    if let Some(error) = nested_error(doc) {
        return Some(Envelope::of(error, FIELDS, true));
    }
    if is_error_event(doc) {
        // The type is the event tag, not the provider's code.
        return Some(Envelope::of(doc, &["code"], false));
    }
    let bare = !doc.get("message")?.as_str()?.is_empty()
        && doc.get("error").is_none()
        && doc.get("response").is_none();
    bare.then(|| Envelope::of(doc, FIELDS, false))
}

impl<'a> Envelope<'a> {
    fn read(doc: &'a Value) -> Self {
        let mut env = delivered(doc).unwrap_or_default();
        env.content_filter = doc.get("contentFilter").is_some();
        env
    }

    fn facts(&self, body: &str, explicit: bool) -> Facts {
        let number = self.http_status();
        let lower = body
            .bytes()
            .any(|b| b.is_ascii_uppercase())
            .then(|| body.to_ascii_lowercase());
        let text = lower.as_deref().unwrap_or(body);
        let flags = [
            (EXPLICIT, explicit),
            (REFUSED, self.is_refusal()),
            (NOT_FOUND, is_not_found_signal(number, None)),
            (OVERFLOW, context_overflow_lower(text)),
            (MODEL_UNAVAILABLE, model_unavailable_lower(text, false)),
            (MENTIONS_MODEL, text.contains("model")),
        ]
        .into_iter()
        .fold(0, |bits, (flag, set)| if set { bits | flag } else { bits });
        Facts::Captured {
            named: self.name.and_then(classify_code),
            number: number
                .or_else(|| self.server_error_code())
                .and_then(classify_status),
            flags,
        }
    }

    fn of(error: &'a Value, fields: &[&str], nested: bool) -> Self {
        let values = || fields.iter().filter_map(|field| error.get(field));
        Self {
            error: Some(error),
            name: values().find_map(|value| value.as_str().filter(|name| !name.is_empty())),
            number: values().find_map(Value::as_i64),
            nested,
            content_filter: false,
        }
    }

    /// The name when there is one, as it says more than a number.
    fn code(&self) -> Option<String> {
        let number = || self.number.map(|number| number.to_string());
        self.name.map(str::to_owned).or_else(number)
    }

    /// Whether the envelope's code, OpenRouter `error_type`, or message text
    /// denotes a content-policy refusal.
    fn is_refusal(&self) -> bool {
        if self.content_filter
            && self
                .name
                .map_or(self.number == Some(1301), |name| name == "1301")
        {
            return true;
        }
        if let Some(refused) = self.name.and_then(refusal_code) {
            return refused;
        }
        let Some(error) = self.error else {
            return false;
        };
        let extra_type = error
            .get("error_type")
            .and_then(Value::as_str)
            .or_else(|| error.get("metadata")?.get("error_type")?.as_str());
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

    // LiteLLM sends string codes in mid-stream errors. Only the matching
    // error type makes a 5xx string a retry signal, not a transport status.
    fn server_error_code(&self) -> Option<u16> {
        let error = self.error?;
        let code = error.get("code")?.as_str()?;
        if self.nested
            && code.len() == 3
            && code.starts_with('5')
            && error
                .get("type")?
                .as_str()?
                .eq_ignore_ascii_case("internal_server_error")
        {
            // The string code hides a sibling status such as UNAUTHENTICATED.
            // Do not infer a retry when that status rules one out.
            if let Some(status) = error.get("status").and_then(Value::as_str)
                && classify_provider_code(status)
                    .or_else(|| classify_status(status.parse().ok()?))
                    .is_some_and(|class| !class.is_transient())
            {
                return None;
            }
            return code.parse().ok();
        }
        None
    }

    fn http_status(&self) -> Option<u16> {
        let number = u16::try_from(self.number?).ok();
        number.filter(|number| (400..=599).contains(number))
    }
}

/// An empty response identifier, model name or machine code is absent.
pub(crate) fn reported(value: Option<String>) -> Option<String> {
    value.filter(|value| !value.is_empty())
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
