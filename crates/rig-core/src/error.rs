//! The provider error type, serializable error reports, and shared retry
//! classifications for the effect protocol. Reports preserve classifications,
//! available provider metadata, and textual source chains.
//!
//! ```
//! use rig_core::error::{ErrorKind, ProviderError};
//!
//! let error = ProviderError::from_http_response(http::StatusCode::TOO_MANY_REQUESTS, "slow down");
//! assert!(error.is_retryable());
//! assert_eq!(error.report().kind, ErrorKind::ProviderResponse);
//! ```

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{
    completion::UnsupportedOption,
    http_client,
    provider_response::ProviderResponseError,
    tool::{ToolErrorKind, ToolExecutionError},
    vector_store::VectorStoreError,
    wasm_compat::{WasmCompatSend, WasmCompatSync},
};

mod rate_limits;
mod retry;

pub(crate) use rate_limits::rfc3339;
pub use rate_limits::{Allowance, RateLimits};
pub(crate) use retry::{
    CONTEXT_OVERFLOW, context_overflow_lower, is_not_found_signal, model_unavailable_lower,
    says_context_overflow, says_model_unavailable,
};

/// What a failure means for whoever decides what to do next: retry, wait,
/// compact, sign in, or give up. A transient class
/// ([`is_transient`](Self::is_transient)) is exactly a retryable failure.
///
/// Match `FailureClass` for retry and UX decisions; match [`ErrorKind`] when
/// diagnosing which layer failed (for example, a 429 reply carries
/// [`ErrorKind::ProviderResponse`] alongside [`FailureClass::RateLimited`],
/// while a transient HTTP transport error carries [`ErrorKind::Http`]
/// alongside [`FailureClass::Transport`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureClass {
    /// The same request meets the same failure again, such as a spent quota
    /// or a request the provider rejects.
    Final,
    /// The request does not fit the model's context window.
    ContextOverflow,
    /// The provider asks the caller to slow down.
    RateLimited,
    /// The provider is overloaded or failed on its side.
    Overloaded,
    /// The connection or the stream broke before the provider answered.
    Transport,
    /// The request or the stream timed out.
    Timeout,
    /// The credentials were rejected.
    Auth,
    /// The model or the provider refused the content.
    Refusal,
    /// The requested model does not exist, is invalid, or is not available
    /// to this account or endpoint.
    ModelUnavailable,
    /// The operation was cancelled.
    Cancelled,
}

impl FailureClass {
    /// Stable snake-case name, as serialized.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Final => "final",
            Self::ContextOverflow => "context_overflow",
            Self::RateLimited => "rate_limited",
            Self::Overloaded => "overloaded",
            Self::Transport => "transport",
            Self::Timeout => "timeout",
            Self::Auth => "auth",
            Self::Refusal => "refusal",
            Self::ModelUnavailable => "model_unavailable",
            Self::Cancelled => "cancelled",
        }
    }

    /// Whether the same request may pass if sent again later.
    pub const fn is_transient(self) -> bool {
        matches!(
            self,
            Self::RateLimited | Self::Overloaded | Self::Transport | Self::Timeout
        )
    }
}

impl fmt::Display for FailureClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structural origin of an [`ErrorReport`]: which layer failed (for example,
/// HTTP transport, JSON codec, provider reply, tool, timeout, or cancellation).
/// For retry, compaction, auth, or user-facing recovery policy, match
/// [`FailureClass`] instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// A transport failure that produced no provider reply: a reset
    /// connection, a timeout, a protocol error, an unreadable response. It
    /// never carries a status; a reply the server made, whatever its status,
    /// is [`Self::ProviderResponse`].
    Http,
    /// JSON serialization or deserialization failed.
    Json,
    /// A URL could not be parsed.
    Url,
    /// The request could not be built.
    Request,
    /// The response could not be parsed.
    Response,
    /// The provider reported a failure without a preserved raw response.
    Provider,
    /// The provider replied and its raw response was preserved: a non-2xx
    /// status with a body, a 2xx error envelope, or a non-HTTP transport's
    /// error payload. Status, body, request id and headers are on the report.
    ProviderResponse,
    /// A tool failed; the inner kind is the tool's own classification.
    Tool(ToolErrorKind),
    /// An internal invariant was violated.
    Internal,
    /// The operation was cancelled.
    Cancelled,
    /// The operation exceeded its deadline.
    Timeout,
    /// No handler serves the requested key and effect family.
    /// The message identifies the key.
    HandlerUnavailable,
    /// Replay requested a different effect or exhausted the log.
    /// The run fails without retry rather than inventing a recorded answer.
    Divergence,
    /// Policy denied dispatch before handler execution. Not retryable under
    /// the same policy; distinct from program cancellation.
    Denied,
    /// Anything else.
    Other,
}

impl ErrorKind {
    /// Stable snake-case classification code, excluding variant payloads.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Json => "json",
            Self::Url => "url",
            Self::Request => "request",
            Self::Response => "response",
            Self::Provider => "provider",
            Self::ProviderResponse => "provider_response",
            Self::Tool(_) => "tool",
            Self::Internal => "internal",
            Self::Cancelled => "cancelled",
            Self::Timeout => "timeout",
            Self::HandlerUnavailable => "handler_unavailable",
            Self::Divergence => "divergence",
            Self::Denied => "denied",
            Self::Other => "other",
        }
    }
}

/// Content-free operational summary of a failure for metrics, alerts, and
/// structured logs.
///
/// Carries only closed classifications and the numeric HTTP status, omitting
/// response bodies, messages, request IDs, provider codes, routes, schema
/// paths, tool names, and source chains.
///
/// ```
/// use rig_core::error::{FailureClass, OperationalError, ProviderError};
/// use rig_core::http_client::StatusCode;
///
/// let err = ProviderError::from_http_response(
///     StatusCode::TOO_MANY_REQUESTS,
///     r#"{"error":{"code":"insufficient_quota","message":"secret"}}"#,
/// );
/// let summary = OperationalError::from(&err);
/// assert_eq!(summary.class, FailureClass::Final);
/// assert!(!summary.to_string().contains("secret"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct OperationalError {
    /// Structural layer that failed.
    pub kind: ErrorKind,
    /// Canonical retry and recovery classification.
    pub class: FailureClass,
    /// Numeric HTTP status when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
}

impl fmt::Display for OperationalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.kind.code(), self.class)?;
        if let Some(status) = self.http_status {
            write!(f, " [HTTP {status}]")?;
        }
        Ok(())
    }
}

impl std::error::Error for OperationalError {}

impl From<&ErrorReport> for OperationalError {
    fn from(report: &ErrorReport) -> Self {
        Self {
            kind: report.kind,
            class: report.failure_class(),
            http_status: report.http_status,
        }
    }
}

impl From<&ProviderError> for OperationalError {
    fn from(error: &ProviderError) -> Self {
        if let ProviderError::Relayed(report) = error {
            return Self::from(report.as_ref());
        }
        Self {
            kind: error.kind(),
            class: error.failure_class(),
            http_status: error
                .provider_response_status()
                .map(|status| status.as_u16()),
        }
    }
}

impl From<&ProviderResponseError> for OperationalError {
    fn from(response: &ProviderResponseError) -> Self {
        Self {
            kind: ErrorKind::ProviderResponse,
            class: response.failure_class(),
            http_status: response.status.map(|status| status.as_u16()),
        }
    }
}

impl From<&http_client::Error> for OperationalError {
    fn from(error: &http_client::Error) -> Self {
        match error {
            http_client::Error::InvalidStatusCodeWithDetails { status, body, .. } => {
                Self::from(&ProviderResponseError::new(*status, body))
            }
            other => Self {
                kind: ErrorKind::Http,
                class: if other.is_transient() {
                    FailureClass::Transport
                } else {
                    FailureClass::Final
                },
                http_status: None,
            },
        }
    }
}

/// A serde-able error crossing a wire boundary.
///
/// `Display` summarizes provider replies, even for legacy reports whose
/// `message` includes a raw body. Use [`OperationalError`] for untrusted
/// reports of other kinds. Fields, `Debug` and serialization are not redacted.
///
/// Field semantics:
/// - `retryable` is the one policy signal; it is decided at conversion time
///   from the source's own classification (see [`retryable_status`]).
/// - `message` is the source's `Display`; `source_chain` is the `Display` of
///   each `source()` link, outermost first, excluding `message` itself.
/// - `code`, `http_status`, `refusal` are copied when the source had them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorReport {
    /// Structural origin of the failure (see [`ErrorKind`]).
    pub kind: ErrorKind,
    /// Whether the same operation may reasonably be retried.
    pub retryable: bool,
    /// Human-readable description (the source's `Display`).
    pub message: String,
    /// A provider- or tool-specific machine code, when one was reported:
    /// for a provider's reply, the transport's own code when it gave one
    /// apart from the body, else the code the body names
    /// ([`ProviderResponseError::machine_code`]).
    pub code: Option<String>,
    /// The HTTP status, when the failure had one.
    pub http_status: Option<u16>,
    /// The failure was an intentional refusal rather than a fault.
    pub refusal: bool,
    /// `Display` of each `source()` link, outermost first.
    pub source_chain: Vec<String>,
    /// The provider's request id, when the failure had a response that
    /// carried one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// Preserved provider failure response, including available status, body,
    /// headers, and request ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_response: Option<crate::provider_response::ProviderResponseError>,
}

impl ErrorReport {
    /// Build a report of `kind` with `message` and no other metadata.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            retryable: false,
            message: message.into(),
            code: None,
            http_status: None,
            refusal: false,
            source_chain: Vec::new(),
            request_id: None,
            provider_response: None,
        }
    }

    /// Set `retryable`.
    pub fn with_retryable(mut self, retryable: bool) -> Self {
        self.retryable = retryable;
        self
    }

    /// Set the machine code.
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    /// Set the HTTP status.
    pub fn with_http_status(mut self, status: u16) -> Self {
        self.http_status = Some(status);
        self
    }

    /// Mark the report as an intentional refusal.
    pub fn refused(mut self) -> Self {
        self.refusal = true;
        self
    }

    /// Attach the provider's request id.
    pub fn with_request_id(mut self, request_id: impl Into<String>) -> Self {
        self.request_id = Some(request_id.into());
        self
    }

    /// Whether the same operation may reasonably be retried.
    pub const fn is_retryable(&self) -> bool {
        self.retryable
    }

    /// What this failure means, read from the report's own fields: a
    /// refusal, a cancellation and a context overflow first; then, among
    /// the classes on the side of `retryable`, a final code of its own (as
    /// rejected credentials or an expired cache stamp it), the class of the
    /// provider reply it preserves
    /// ([`ProviderResponseError::failure_class`]), and the class its code or
    /// its status (else a status its code spells) names; else
    /// [`FailureClass::Timeout`] or [`FailureClass::Transport`] when
    /// retryable and [`FailureClass::Final`] when not. So a retryable report
    /// is never [`FailureClass::Final`], past those first three only a
    /// retryable one is transient, and the report of a [`ProviderError`]
    /// has its class.
    pub fn failure_class(&self) -> FailureClass {
        if self.refusal {
            return FailureClass::Refusal;
        }
        if self.kind == ErrorKind::Cancelled {
            return FailureClass::Cancelled;
        }
        let reply = self.provider_response.as_ref();
        let code = self.code.as_deref();
        let named = code.and_then(crate::provider_response::classify_code);
        let fits = |class: &FailureClass| class.is_transient() == self.retryable;
        // A final code stamped over a reply outranks even overflow wording.
        if let Some(class) = named.filter(fits)
            && !self.retryable
            && (code == Some(crate::provider_response::CACHE_EXPIRED)
                || reply.is_some_and(|r| r.code != self.code))
        {
            return class;
        }
        if named == Some(FailureClass::ContextOverflow)
            || (!self.retryable && self.has_overflow_signal())
        {
            return FailureClass::ContextOverflow;
        }
        let by_status = || {
            self.http_status
                .or_else(|| code?.parse().ok())
                .and_then(crate::provider_response::classify_status)
        };
        let class = reply
            .map(ProviderResponseError::failure_class)
            .filter(fits)
            .or_else(|| named.filter(fits))
            .or_else(|| by_status().filter(fits))
            .unwrap_or(match (self.retryable, self.kind) {
                (true, ErrorKind::Timeout) => FailureClass::Timeout,
                (true, _) => FailureClass::Transport,
                (false, _) => FailureClass::Final,
            });
        if matches!(class, FailureClass::Final | FailureClass::Auth)
            && !self.retryable
            && self.has_model_unavailable_signal()
        {
            return FailureClass::ModelUnavailable;
        }
        class
    }

    /// The provider response body preserved on this report, if any.
    pub fn provider_response_body(&self) -> Option<&str> {
        self.provider_response
            .as_ref()
            .map(|response| response.body.as_str())
    }

    /// The preserved provider response body parsed as JSON, when present.
    pub fn provider_response_json(&self) -> Result<Option<serde_json::Value>, serde_json::Error> {
        crate::provider_response::json(self.provider_response_body())
    }

    /// The preserved provider response headers, if any.
    pub fn provider_response_headers(&self) -> Option<&http::HeaderMap> {
        self.provider_response
            .as_ref()
            .and_then(|response| response.headers.as_ref())
    }

    /// The HTTP status this report carries, as a status code.
    pub fn provider_response_status(&self) -> Option<http::StatusCode> {
        self.http_status
            .and_then(|status| http::StatusCode::from_u16(status).ok())
    }

    /// The provider's transport request id, if the failure carried one.
    pub fn provider_request_id(&self) -> Option<&str> {
        self.request_id.as_deref()
    }
}

impl fmt::Display for ErrorReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.kind == ErrorKind::ProviderResponse || self.provider_response.is_some() {
            return OperationalError::from(self).fmt(f);
        }
        f.write_str(&self.message)
    }
}

impl std::error::Error for ErrorReport {}

pub use crate::http_client::retryable_status;
pub use crate::provider_response::classify_provider_code;

/// Collect the `Display` of each `source()` link below `error`, outermost
/// first.
pub(crate) fn source_chain(error: &(dyn std::error::Error + 'static)) -> Vec<String> {
    std::iter::successors(error.source(), |source| source.source())
        .map(ToString::to_string)
        .collect()
}

/// A failed provider operation: completion, embedding, reranking,
/// transcription, image or audio generation, verification, model listing, or
/// context caching.
///
/// The variant is the classification, and each variant maps to one
/// [`ErrorKind`]. A provider's reply is preserved as a
/// [`ProviderResponseError`] with its status, body, headers, and request ID;
/// read it through [`Self::provider_response`] or the accessors below.
///
/// ```
/// use rig_core::error::ProviderError;
///
/// fn log(error: &ProviderError) {
///     if let Some(status) = error.provider_response_status() {
///         // Error envelopes can arrive with successful HTTP statuses.
///         eprintln!("provider returned HTTP {status}");
///     }
///     match error.provider_response_json() {
///         Ok(Some(json)) => eprintln!("provider error payload: {json}"),
///         Ok(None) => eprintln!("no provider response body: {error}"),
///         Err(_) => eprintln!("non-JSON body: {:?}", error.provider_response_body()),
///     }
/// }
/// ```
///
/// Errors are `Clone`: sources are shared, so a stream that already yielded
/// an error can hand the same error to a later caller.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum ProviderError {
    /// A transport failure that produced no provider reply: a reset
    /// connection, a timeout, an unreadable response. A reply the server
    /// made is [`Self::ProviderResponse`].
    Http(Arc<http_client::Error>),
    /// JSON serialization or deserialization failed.
    Json(Arc<serde_json::Error>),
    /// A URL could not be parsed.
    Url(url::ParseError),
    /// The request could not be built.
    Request(
        #[cfg(not(target_family = "wasm"))] Arc<dyn std::error::Error + Send + Sync>,
        #[cfg(target_family = "wasm")] Arc<dyn std::error::Error>,
    ),
    /// The reply arrived but does not answer the request.
    Response(ResponseError),
    /// The provider failed and left no reply to preserve, as an engine that
    /// runs in this process does. Never classified as retryable. A provider's
    /// own error payload belongs in [`Self::ProviderResponse`], whose envelope
    /// decides its code and retry verdict.
    Provider(
        #[cfg(not(target_family = "wasm"))] Arc<dyn std::error::Error + Send + Sync>,
        #[cfg(target_family = "wasm")] Arc<dyn std::error::Error>,
    ),
    /// The provider's reply, preserved: a non-success status with its body, a
    /// 2xx error envelope, or a non-HTTP transport's error payload.
    ProviderResponse(ProviderResponseError),
    /// The provider rejected the configured credentials with 401 or 403.
    InvalidAuthentication(ProviderResponseError),
    /// A request for an existing context-cache handle answered 403 or 404.
    /// The reply's body is the provider's explanation, which can name a
    /// cause other than expiry, such as a credential or quota failure.
    CacheExpired {
        /// The cache handle the request named.
        name: String,
        /// The provider's reply.
        response: ProviderResponseError,
    },
    /// The provider returned vectors of a width other than the one the caller
    /// declared through an embedding wire's `ndims` argument. Raised only
    /// when the width was set explicitly.
    MismatchedDimensions {
        /// Provider whose response disagreed with the declared width.
        provider: String,
        /// Width the caller declared.
        requested: usize,
        /// Width the provider actually returned.
        returned: usize,
    },
    /// A failure a relay delivered as its report, such as a relayed
    /// stream. It reports as the relayed report, unchanged.
    Relayed(Box<ErrorReport>),
    /// The reply stopped before the provider ended it: its frames ran out,
    /// or the runtime stopped, without the provider's end.
    Truncated,
    /// A streamed reply sent no frame for this long, from when it was sent
    /// to its first frame or between two, and was dropped. Bytes that are
    /// no frame, such as an event stream's comments, do not count. Or it
    /// delivered nothing for this long, where a
    /// [`StallPolicy`](crate::driver::StallPolicy::output) bounds that.
    /// Retryable.
    Stalled(std::time::Duration),
    /// The operation exceeded its configured total deadline (including any
    /// permit wait, retries, or hedges).
    TimedOut(std::time::Duration),
    /// The response body exceeded the configured `max_response_bytes` limit
    /// and reading stopped before consuming the rest of the reply.
    TooLarge {
        /// Configured response size limit in bytes.
        limit: usize,
    },
    /// A [`GenerationOptions`](crate::completion::GenerationOptions) field
    /// the wire or model cannot honour, under
    /// [`OnUnsupported::Error`](crate::completion::OnUnsupported::Error).
    UnsupportedOption(UnsupportedOption),
    /// A link could not do what a session asked of it.
    Link(LinkError),
}

/// The class of a failure known only by its text, without the prefix
/// [`ProviderError`]'s `Display` adds: some wordings count only at the start.
fn class_of_words(text: &str) -> FailureClass {
    if says_context_overflow(text) {
        FailureClass::ContextOverflow
    } else if says_model_unavailable(text, false) {
        FailureClass::ModelUnavailable
    } else {
        FailureClass::Final
    }
}

/// What is wrong with a reply that arrived but does not answer the request.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResponseFault {
    /// A part the request asked for is not there.
    Missing,
    /// A part cannot be read, such as an image that is not base64.
    Malformed,
    /// It answers something other than what was asked: more or fewer answers,
    /// or a choice the request did not offer.
    Mismatch,
    /// Its events came in an order the protocol does not allow.
    OutOfOrder,
    /// It exceeds a bound Rig sets on what it holds.
    TooMuch,
    /// The provider or the model declined to answer.
    Refused,
}

/// A reply that arrived but does not answer the request: match
/// [`fault`](Self::fault), show `Display`.
#[derive(Clone, Debug)]
pub struct ResponseError {
    /// What is wrong with the reply.
    pub fault: ResponseFault,
    /// The same for a person, without the cause.
    pub detail: Cow<'static, str>,
    #[cfg(not(target_family = "wasm"))]
    cause: Option<Arc<dyn std::error::Error + Send + Sync>>,
    #[cfg(target_family = "wasm")]
    cause: Option<Arc<dyn std::error::Error>>,
}

impl ResponseError {
    /// A reply with `fault`, described by `detail`.
    pub fn new(fault: ResponseFault, detail: impl Into<Cow<'static, str>>) -> Self {
        Self {
            fault,
            detail: detail.into(),
            cause: None,
        }
    }

    /// The same, found by `cause`, which `Display` adds and
    /// [`source`](std::error::Error::source) returns.
    #[must_use]
    pub fn caused_by<E>(mut self, cause: E) -> Self
    where
        E: std::error::Error + WasmCompatSend + WasmCompatSync + 'static,
    {
        self.cause = Some(Arc::new(cause));
        self
    }
}

impl fmt::Display for ResponseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)?;
        match &self.cause {
            Some(cause) => write!(f, ": {cause}"),
            None => Ok(()),
        }
    }
}

impl std::error::Error for ResponseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause.as_ref().map(|cause| &**cause as _)
    }
}

impl From<ResponseError> for ProviderError {
    fn from(error: ResponseError) -> Self {
        Self::Response(error)
    }
}

/// What a session's link could not do.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LinkError {
    /// A send was refused by a limit of the session. A send that would open
    /// a lane met the lane limit: the lanes held and the lane ends not
    /// handed over yet were together
    /// [`Limits::lanes`](crate::session::Limits::lanes) or more. Or the
    /// frame of a `send` would take the unsent reliable frames past
    /// [`Limits::reliable_frames`](crate::session::Limits::reliable_frames)
    /// or [`Limits::reliable_bytes`](crate::session::Limits::reliable_bytes),
    /// as one larger than the byte limit does with none held. Both may
    /// hold, and only the lane limit refuses a `send_until`. `frames` and
    /// `bytes` are the unsent reliable frames the session held before the
    /// send, whichever limit refused.
    #[non_exhaustive]
    #[error(
        "a send on the lane {lane} was refused by a limit of the session: the lanes it holds and the lane ends not handed over yet leave no room for a new lane, or the frame would exceed the reliable frame or byte limit; the session holds {frames} unsent reliable frames ({bytes} bytes)"
    )]
    Full {
        lane: String,
        frames: usize,
        bytes: usize,
    },
    /// A send was refused on a lane whose sending half this side finished
    /// or reset, or the peer stopped: `by` says which. A finish counts from
    /// its call, before the edge is handed it.
    #[non_exhaustive]
    #[error("a send on the lane {lane} was refused: {by}")]
    Ended { lane: String, by: EndedBy },
    /// A call on a half the lane does not have at this endpoint: a send, a
    /// finish or a reset on a lane only the peer sends on, a stop on a lane
    /// only this side sends on.
    #[non_exhaustive]
    #[error("the lane {lane} has no half that goes that way here")]
    WrongWay { lane: String },
    /// A finish, a reset or a stop of a half that is not open: it never
    /// opened, or it is already over.
    #[non_exhaustive]
    #[error("the half of the lane {lane} to end is not open")]
    NotOpen { lane: String },
    /// A lane with queued reliable frames had none of its frames taken by
    /// the edge for `idle`. Retryable.
    #[non_exhaustive]
    #[error("the lane {lane} took none of its queued frames for {}s", .idle.as_secs_f64())]
    Stuck {
        lane: String,
        idle: std::time::Duration,
    },
    /// `close` did not settle in this long. The link was aborted. The peer
    /// may already have received a close status or a finish.
    #[error("the link's close did not settle in {}s and it was aborted", .0.as_secs_f64())]
    CloseTimedOut(std::time::Duration),
    /// The link cannot do what was asked: `what` names it. An edge says so,
    /// and the session itself for what no edge of that link could take: a
    /// close status, a frame or a lane end on a plain reply, or a close of
    /// a link that was dropped unsettled, or that never opened with
    /// something owed.
    #[non_exhaustive]
    #[error("the link cannot do this{}: {what}", on_lane(.lane.as_deref()))]
    Unsupported {
        lane: Option<String>,
        what: &'static str,
    },
}

/// What ended the sending half of a lane that a send was refused on.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EndedBy {
    /// This side finished it.
    #[error("this side finished it")]
    Finished,
    /// This side reset it.
    #[error("this side reset it")]
    Reset,
    /// The peer stopped it.
    #[error("the peer stopped it")]
    PeerStopped,
}

impl LinkError {
    /// The link as a whole cannot do `what`.
    pub fn unsupported(what: &'static str) -> Self {
        Self::Unsupported { lane: None, what }
    }

    /// The link cannot do `what` on `lane`.
    pub fn unsupported_on(lane: impl fmt::Debug, what: &'static str) -> Self {
        let lane = Some(format!("{lane:?}"));
        Self::Unsupported { lane, what }
    }
}

fn on_lane(lane: Option<&str>) -> String {
    lane.map(|lane| format!(" on the lane {lane}"))
        .unwrap_or_default()
}

impl From<LinkError> for ProviderError {
    fn from(error: LinkError) -> Self {
        Self::Link(error)
    }
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(error) => write!(f, "HttpError: {error}"),
            Self::Json(error) => write!(f, "JsonError: {error}"),
            Self::Url(error) => write!(f, "UrlError: {error}"),
            Self::Request(error) => write!(f, "RequestError: {error}"),
            Self::Response(error) => write!(f, "ResponseError: {error}"),
            Self::Provider(error) => write!(f, "ProviderError: {error}"),
            Self::ProviderResponse(_)
            | Self::InvalidAuthentication(_)
            | Self::CacheExpired { .. } => OperationalError::from(self).fmt(f),
            Self::MismatchedDimensions {
                provider,
                requested,
                returned,
            } => write!(
                f,
                "{provider} embedding response returned {returned}-dimension vectors, but the \
                 model was created with {requested} dimensions; this provider does not resize \
                 embeddings"
            ),
            Self::Relayed(report) => report.fmt(f),
            Self::Truncated => {
                f.write_str("ResponseError: the reply ended before the provider ended it")
            }
            Self::Stalled(idle) => write!(
                f,
                "TimeoutError: the streamed reply sent nothing new for {}s",
                idle.as_secs_f64()
            ),
            Self::TimedOut(total) => write!(
                f,
                "TimeoutError: the operation exceeded its {}s deadline",
                total.as_secs_f64()
            ),
            Self::TooLarge { limit } => {
                write!(f, "ResponseError: response exceeded the {limit}-byte limit")
            }
            Self::UnsupportedOption(option) => write!(f, "RequestError: {option}"),
            Self::Link(error @ (LinkError::Stuck { .. } | LinkError::CloseTimedOut(_))) => {
                write!(f, "TimeoutError: {error}")
            }
            Self::Link(error) => write!(f, "RequestError: {error}"),
        }
    }
}

/// The source is the shared error itself, not its `Arc`, so callers can
/// downcast it.
impl std::error::Error for ProviderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Http(error) => Some(&**error),
            Self::Json(error) => Some(&**error),
            Self::Url(error) => Some(error),
            Self::Request(error) | Self::Provider(error) => Some(&**error),
            Self::Response(error) => error.source(),
            _ => None,
        }
    }
}

impl From<url::ParseError> for ProviderError {
    fn from(error: url::ParseError) -> Self {
        Self::Url(error)
    }
}

impl ProviderError {
    /// A request that could not be built, for the given reason.
    pub fn request(
        #[cfg(not(target_family = "wasm"))] reason: impl Into<Box<dyn std::error::Error + Send + Sync>>,
        #[cfg(target_family = "wasm")] reason: impl Into<Box<dyn std::error::Error>>,
    ) -> Self {
        Self::Request(Arc::from(reason.into()))
    }

    /// A provider that failed with `cause` and left no reply.
    pub fn provider<E>(cause: E) -> Self
    where
        E: std::error::Error + WasmCompatSend + WasmCompatSync + 'static,
    {
        Self::Provider(Arc::new(cause))
    }

    /// A reply with `fault`, described by `detail`. To keep the cause, build
    /// a [`ResponseError`].
    pub fn response(fault: ResponseFault, detail: impl Into<Cow<'static, str>>) -> Self {
        Self::Response(ResponseError::new(fault, detail))
    }

    /// Preserves the status and verbatim body as [`Self::ProviderResponse`],
    /// including error envelopes returned with 2xx statuses.
    pub fn from_http_response(status: http::StatusCode, body: impl Into<String>) -> Self {
        Self::ProviderResponse(ProviderResponseError::new(status, body))
    }

    /// Preserves a verbatim provider error body with no HTTP status as
    /// [`Self::ProviderResponse`] (see [`ProviderResponseError::from_body`]).
    pub fn from_provider_body(body: impl Into<String>) -> Self {
        Self::ProviderResponse(ProviderResponseError::from_body(body))
    }

    /// Converts a non-success reply the transport reported as an error to
    /// [`Self::ProviderResponse`], keeping its status, body, and headers.
    /// Other transport errors become [`Self::Http`].
    pub fn from_transport_error(error: http_client::Error) -> Self {
        match error {
            http_client::Error::InvalidStatusCodeWithDetails {
                status,
                body,
                headers,
            } => Self::from_http_response(status, body).with_response_headers(Some(headers)),
            other => Self::Http(Arc::new(other)),
        }
    }

    /// The classification this error reports as.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Http(_) => ErrorKind::Http,
            Self::Json(_) => ErrorKind::Json,
            Self::Url(_) => ErrorKind::Url,
            Self::Request(_) | Self::UnsupportedOption(_) => ErrorKind::Request,
            Self::Response(_)
            | Self::MismatchedDimensions { .. }
            | Self::Truncated
            | Self::TooLarge { .. } => ErrorKind::Response,
            Self::Provider(_) => ErrorKind::Provider,
            Self::Stalled(_) | Self::TimedOut(_) => ErrorKind::Timeout,
            Self::Link(LinkError::Stuck { .. } | LinkError::CloseTimedOut(_)) => ErrorKind::Timeout,
            Self::Link(_) => ErrorKind::Request,
            Self::ProviderResponse(_)
            | Self::InvalidAuthentication(_)
            | Self::CacheExpired { .. } => ErrorKind::ProviderResponse,
            Self::Relayed(report) => report.kind,
        }
    }

    /// Whether its [`failure_class`](Self::failure_class) is transient; a
    /// relayed report keeps its own verdict.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Relayed(report) => report.retryable,
            other => other.failure_class().is_transient(),
        }
    }

    /// What this failure means. A transport failure the transport called
    /// [transient](http_client::Error::is_transient) is
    /// [`FailureClass::Transport`]; a preserved reply is classified by
    /// [`ProviderResponseError::failure_class`]; rejected credentials are
    /// [`FailureClass::Auth`]; a truncated reply is a transport failure and a
    /// stalled stream or a stuck lane a timeout, as the next attempt starts
    /// afresh. Every other failure, expired caches included, is final.
    pub fn failure_class(&self) -> FailureClass {
        match self {
            Self::Http(error) if error.is_transient() => FailureClass::Transport,
            Self::ProviderResponse(response) => response.failure_class(),
            Self::InvalidAuthentication(_) => FailureClass::Auth,
            Self::Relayed(report) => report.failure_class(),
            Self::Truncated => FailureClass::Transport,
            Self::Stalled(_) | Self::TimedOut(_) | Self::Link(LinkError::Stuck { .. }) => {
                FailureClass::Timeout
            }
            Self::Provider(error) => class_of_words(&error.to_string()),
            Self::Response(error) => class_of_words(&error.to_string()),
            Self::Request(error) if says_model_unavailable(&error.to_string(), false) => {
                FailureClass::ModelUnavailable
            }
            _ => FailureClass::Final,
        }
    }

    /// The provider's preserved reply, when this error carries one.
    pub fn provider_response(&self) -> Option<&ProviderResponseError> {
        match self {
            Self::ProviderResponse(response)
            | Self::InvalidAuthentication(response)
            | Self::CacheExpired { response, .. } => Some(response),
            Self::Relayed(report) => report.provider_response.as_ref(),
            _ => None,
        }
    }

    /// The preserved reply's body. An empty body returns `Some("")`, while
    /// [`Self::provider_response_json`] maps it to `Ok(None)`.
    pub fn provider_response_body(&self) -> Option<&str> {
        self.provider_response()
            .map(|response| response.body.as_str())
    }

    /// Parses the preserved reply's body as JSON: `Ok(None)` when there is no
    /// body or it is empty, `Err` when it is not valid JSON.
    pub fn provider_response_json(&self) -> Result<Option<serde_json::Value>, serde_json::Error> {
        crate::provider_response::json(self.provider_response_body())
    }

    /// The preserved reply's HTTP status. It may be 2xx for an error envelope.
    pub fn provider_response_status(&self) -> Option<http::StatusCode> {
        self.provider_response()
            .and_then(|response| response.status)
    }

    /// The provider's transport request ID, when the reply carried one.
    pub fn provider_request_id(&self) -> Option<&str> {
        self.provider_response()
            .and_then(|response| response.provider_request_id.as_deref())
    }

    /// The preserved reply's headers. `None` means not captured, as for
    /// non-HTTP transports and replies built from only a status and body.
    /// For the wait a provider asked for, use
    /// [`ErrorReport::retry_after`], which reads every form it sends:
    ///
    /// ```
    /// # use rig_core::error::ProviderError;
    /// # use std::time::{Duration, SystemTime};
    /// fn backoff(error: &ProviderError) -> Option<Duration> {
    ///     error.report().retry_after(SystemTime::now())
    /// }
    /// ```
    pub fn provider_response_headers(&self) -> Option<&http::HeaderMap> {
        self.provider_response()
            .and_then(|response| response.headers.as_ref())
    }

    /// Fills an absent request ID on the preserved reply, ignoring empty
    /// strings.
    pub fn with_provider_request_id(self, request_id: Option<String>) -> Self {
        self.map_response(|response| match response.provider_request_id {
            Some(_) => response,
            None => response.with_provider_request_id(request_id),
        })
    }

    /// Fills absent headers on the preserved reply.
    pub fn with_response_headers(self, headers: Option<http::HeaderMap>) -> Self {
        self.map_response(|response| match (&response.headers, headers) {
            (None, Some(headers)) => response.with_headers(Some(headers)),
            _ => response,
        })
    }

    /// Attaches the HTTP status a transport reported beside a reply preserved
    /// without one, so it classifies by status. A captured status is kept.
    pub fn with_provider_status(self, status: Option<http::StatusCode>) -> Self {
        self.map_response(|response| response.with_status(status))
    }

    /// Attaches the provider's machine-readable code for the failure, such as
    /// a gRPC status name or an AWS exception type.
    pub fn with_provider_code(self, code: Option<String>) -> Self {
        self.map_response(|response| response.with_code(code))
    }

    /// Replaces the preserved reply's transport retry verdict, used when its
    /// status is absent or successful.
    pub fn with_transient(self, transient: Option<bool>) -> Self {
        self.map_response(|response| response.with_transient(transient))
    }

    /// The wire form of this error.
    pub fn report(&self) -> ErrorReport {
        ErrorReport::from(self)
    }

    fn map_response(
        self,
        map: impl FnOnce(ProviderResponseError) -> ProviderResponseError,
    ) -> Self {
        match self {
            Self::ProviderResponse(response) => Self::ProviderResponse(map(response)),
            Self::InvalidAuthentication(response) => Self::InvalidAuthentication(map(response)),
            Self::CacheExpired { name, response } => Self::CacheExpired {
                name,
                response: map(response),
            },
            // The report restates what it read from the reply it preserves,
            // so what the map fills reaches both. What it held is kept.
            Self::Relayed(mut report) => {
                if let Some(response) = report.provider_response.take() {
                    report.attach(map(response));
                }
                Self::Relayed(report)
            }
            other => other,
        }
    }
}

impl From<serde_json::Error> for ProviderError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(Arc::new(error))
    }
}

#[cfg(not(target_family = "wasm"))]
impl From<Box<dyn std::error::Error + Send + Sync>> for ProviderError {
    fn from(error: Box<dyn std::error::Error + Send + Sync>) -> Self {
        Self::Request(Arc::from(error))
    }
}

#[cfg(target_family = "wasm")]
impl From<Box<dyn std::error::Error>> for ProviderError {
    fn from(error: Box<dyn std::error::Error>) -> Self {
        Self::Request(Arc::from(error))
    }
}

impl From<http_client::Error> for ProviderError {
    fn from(error: http_client::Error) -> Self {
        Self::from_transport_error(error)
    }
}

/// A failure to build a provider request, returned by
/// [`Wire::encode`](crate::wire::Wire::encode). It converts only into
/// [`ProviderError::Request`] or [`ProviderError::UnsupportedOption`], both
/// of kind [`ErrorKind::Request`], so every provider classifies its encode
/// failures alike.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct EncodeError(ProviderError);

impl EncodeError {
    /// A request that could not be built, for the given reason.
    pub fn request(
        #[cfg(not(target_family = "wasm"))] reason: impl Into<Box<dyn std::error::Error + Send + Sync>>,
        #[cfg(target_family = "wasm")] reason: impl Into<Box<dyn std::error::Error>>,
    ) -> Self {
        Self(ProviderError::request(reason))
    }

    /// A request that sets an option the wire or model cannot honour.
    pub fn unsupported(option: UnsupportedOption) -> Self {
        Self(ProviderError::UnsupportedOption(option))
    }

    /// The refused option, when this error is a refusal.
    pub fn unsupported_option(&self) -> Option<&UnsupportedOption> {
        match &self.0 {
            ProviderError::UnsupportedOption(option) => Some(option),
            _ => None,
        }
    }
}

impl From<EncodeError> for ProviderError {
    fn from(error: EncodeError) -> Self {
        debug_assert_eq!(error.0.kind(), ErrorKind::Request);
        error.0
    }
}

impl From<http::Error> for EncodeError {
    fn from(error: http::Error) -> Self {
        Self::request(error)
    }
}

impl From<serde_json::Error> for EncodeError {
    fn from(error: serde_json::Error) -> Self {
        Self::request(error)
    }
}

#[cfg(not(target_family = "wasm"))]
impl From<Box<dyn std::error::Error + Send + Sync>> for EncodeError {
    fn from(error: Box<dyn std::error::Error + Send + Sync>) -> Self {
        Self(ProviderError::from(error))
    }
}

#[cfg(target_family = "wasm")]
impl From<Box<dyn std::error::Error>> for EncodeError {
    fn from(error: Box<dyn std::error::Error>) -> Self {
        Self(ProviderError::from(error))
    }
}

impl From<http::Error> for ProviderError {
    fn from(error: http::Error) -> Self {
        Self::request(error)
    }
}

impl From<&ProviderError> for ErrorReport {
    fn from(error: &ProviderError) -> Self {
        if let ProviderError::Relayed(report) = error {
            return (**report).clone();
        }
        let mut report = Self::of(error.kind(), error);
        let Some(response) = error.provider_response() else {
            return report.with_retryable(error.is_retryable());
        };
        let class = report.attach(response.clone());
        // The variant outranks what its reply says, so its report says so too.
        match error {
            ProviderError::InvalidAuthentication(_) => {
                report.refusal = false;
                if report.failure_class() != FailureClass::Auth {
                    let stamp = match report.code.as_deref() {
                        Some(code) if code.eq_ignore_ascii_case("authentication_error") => {
                            "invalid_api_key"
                        }
                        _ => "authentication_error",
                    };
                    report.code = Some(stamp.to_owned());
                }
            }
            ProviderError::CacheExpired { .. } => {
                report.refusal = false;
                report.code = Some(crate::provider_response::CACHE_EXPIRED.to_owned());
            }
            _ => report.retryable = class.is_transient(),
        }
        report
    }
}

impl ErrorReport {
    fn of(kind: ErrorKind, error: &(dyn std::error::Error + 'static)) -> Self {
        Self {
            source_chain: source_chain(error),
            ..Self::new(kind, error.to_string())
        }
    }

    /// Fill missing fields without replacing a relayed report's own verdict.
    fn attach(&mut self, response: ProviderResponseError) -> FailureClass {
        let class = response.failure_class();
        if self.code.is_none() {
            self.code.clone_from(&response.code);
        }
        self.refusal |= class == FailureClass::Refusal;
        if self.http_status.is_none() {
            self.http_status = response.status.map(|status| status.as_u16());
        }
        if self.request_id.is_none() {
            self.request_id.clone_from(&response.provider_request_id);
        }
        self.provider_response = Some(response);
        class
    }
}

impl From<ProviderError> for ErrorReport {
    fn from(error: ProviderError) -> Self {
        match error {
            ProviderError::Relayed(report) => *report,
            error => Self::from(&error),
        }
    }
}

impl ToolExecutionError {
    /// The wire form of this error.
    pub fn report(&self) -> ErrorReport {
        ErrorReport::from(self)
    }

    /// Whether the tool may reasonably be re-run: the explicit override when
    /// one was set, else the kind's own default
    /// ([`ToolErrorKind::default_retryable`]); a kind that leaves it to the
    /// tool (`None`) is not retryable on the wire.
    pub fn is_retryable(&self) -> bool {
        self.retryable()
            .or_else(|| self.kind().default_retryable())
            .unwrap_or(false)
    }
}

impl From<&ToolExecutionError> for ErrorReport {
    fn from(error: &ToolExecutionError) -> Self {
        ErrorReport {
            kind: ErrorKind::Tool(error.kind()),
            retryable: error.is_retryable(),
            message: error.message().to_string(),
            code: error.code().map(str::to_string),
            http_status: error.http_status(),
            refusal: error.is_refusal(),
            source_chain: source_chain(error),
            request_id: None,
            provider_response: None,
        }
    }
}

impl From<ToolExecutionError> for ErrorReport {
    fn from(error: ToolExecutionError) -> Self {
        Self::from(&error)
    }
}

/// Rebuilds a tool failure from a dispatch report.
///
/// An [`ErrorKind::Tool`] report keeps its tool kind; other kinds map to the
/// closest [`ToolErrorKind`]. Retryability, code, HTTP status, and refusal are
/// copied, the report's `Display` is model-visible, and the original report
/// is the `source()` on native targets.
impl From<ErrorReport> for ToolExecutionError {
    fn from(report: ErrorReport) -> Self {
        let kind = match report.kind {
            ErrorKind::Tool(kind) => kind,
            ErrorKind::Timeout => ToolErrorKind::Timeout,
            ErrorKind::Cancelled => ToolErrorKind::Cancelled,
            ErrorKind::Denied => ToolErrorKind::PermissionDenied,
            ErrorKind::HandlerUnavailable => ToolErrorKind::NotFound,
            ErrorKind::Http => ToolErrorKind::Network,
            ErrorKind::Provider | ErrorKind::ProviderResponse => ToolErrorKind::Provider,
            ErrorKind::Json
            | ErrorKind::Url
            | ErrorKind::Request
            | ErrorKind::Response
            | ErrorKind::Internal
            | ErrorKind::Divergence
            | ErrorKind::Other => ToolErrorKind::Other,
        };
        let mut error = if report.refusal {
            ToolExecutionError::refused(report.to_string())
        } else {
            ToolExecutionError::new(kind, report.to_string())
        }
        .with_retryable(report.retryable);
        if let Some(code) = &report.code {
            error = error.with_code(code.clone());
        }
        if let Some(status) = report.http_status {
            error = error.with_http_status(status);
        }
        error.with_source(report)
    }
}

impl From<&VectorStoreError> for ErrorReport {
    fn from(error: &VectorStoreError) -> Self {
        let (kind, provider_response) = match error {
            VectorStoreError::EmbeddingError(inner) => {
                return Self {
                    message: error.to_string(),
                    source_chain: source_chain(error),
                    ..Self::from(inner)
                };
            }
            VectorStoreError::JsonError(_) => (ErrorKind::Json, None),
            VectorStoreError::DatastoreError(_) => (ErrorKind::Provider, None),
            VectorStoreError::FilterError(_) | VectorStoreError::SamplesOutOfRange { .. } => {
                (ErrorKind::Request, None)
            }
            VectorStoreError::MissingIdError(_) => (ErrorKind::Response, None),
            VectorStoreError::Http(http_client::Error::InvalidStatusCodeWithDetails {
                status,
                body,
                headers,
            }) => (
                ErrorKind::ProviderResponse,
                Some(ProviderResponseError::new(*status, body).with_headers(Some(headers.clone()))),
            ),
            VectorStoreError::Http(_) => (ErrorKind::Http, None),
            // A store's own non-2xx reply: the server answered, so the status
            // classifies it and its retryability, like any provider reply.
            VectorStoreError::ExternalAPIError(status, body) => (
                ErrorKind::ProviderResponse,
                Some(ProviderResponseError::new(*status, body)),
            ),
        };
        let mut report = Self::of(kind, error);
        report.retryable = match provider_response {
            Some(response) => report.attach(response).is_transient(),
            None => matches!(error, VectorStoreError::Http(inner) if inner.is_transient()),
        };
        report
    }
}

impl From<VectorStoreError> for ErrorReport {
    fn from(error: VectorStoreError) -> Self {
        Self::from(&error)
    }
}

// The report is the wire error of the effect protocol: it must cross threads
// and serialize on every target, browser wasm included.
const _: fn() = || {
    fn assert_wire<T: Send + Sync + 'static + Serialize + serde::de::DeserializeOwned>() {}
    fn assert_log<T: Send + Sync + 'static + Copy + Serialize>() {}
    assert_wire::<ErrorReport>();
    assert_wire::<ErrorKind>();
    assert_wire::<FailureClass>();
    assert_log::<OperationalError>();
};

#[cfg(test)]
mod encode_tests;
#[cfg(test)]
mod tests;
