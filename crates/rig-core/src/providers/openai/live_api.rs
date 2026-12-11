//! HTTP request builders and single-attempt decoders for OpenAI GPT Live
//! control-plane operations (media sessions, SIP accept/reject, refer, hangup,
//! forks, and recordings).
//!
//! Each builder produces one authenticated HTTP request and leaves sending to
//! the caller's transport. [`send_bytes_once`] and [`send_empty_once`] execute
//! at most one attempt without retrying (an uncertain SIP creation or transfer
//! can already have placed a call). Error `Display` and `Debug` values carry
//! only the HTTP status and scrubbed error class, never response bodies.
//!
//! ```no_run
//! use rig_core::providers::openai::OpenAIConfig;
//! use rig_core::providers::openai::live_api::ForkOverrides;
//!
//! # fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let config = OpenAIConfig::new("sk-example");
//! let req = config.live_fork("live_123", &ForkOverrides::default())?;
//! # let _ = req;
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;
use std::fmt;

use bytes::Bytes;
use http::StatusCode;
use serde_json::{Map, Value, json};

use super::OpenAIConfig;
use super::gpt_live::validate_live_segment;
use crate::error::EncodeError;
use crate::http_client::{NoBody, NoRedirects, Request};
use crate::json_utils::remove_preserving_order;
pub use crate::live::{LiveHttpError, RedactedBytes, VoiceId, send_bytes_once, send_empty_once};
use crate::wire::Secret;

/// SIP authentication credentials.
///
/// Intentionally implements neither [`fmt::Debug`] nor [`fmt::Display`] so
/// credentials can never be printed in logs or diagnostics.
#[derive(Clone)]
pub struct SipCredentials {
    username: Secret,
    password: Secret,
}

impl SipCredentials {
    /// Construct SIP credentials wrapped in redacted [`Secret`]s.
    #[must_use]
    pub fn new(username: impl Into<String>, password: impl Into<String>) -> Self {
        Self {
            username: Secret::from(username.into()),
            password: Secret::from(password.into()),
        }
    }

    pub(crate) fn username(&self) -> &str {
        self.username.expose()
    }

    pub(crate) fn password(&self) -> &str {
        self.password.expose()
    }
}

/// Transport description for [`OpenAIConfig::live_media_session`].
///
/// `Debug` omits SIP credentials and custom SIP header values.
#[derive(Clone)]
pub enum MediaTransport {
    /// Outbound SIP session transport (`type: "sip"`).
    Sip {
        /// Destination phone number or SIP URI (for example `"+14155550123"`
        /// or `"sip:alice@example.com"`).
        destination: String,
        /// Optional SIP digest credentials (never printed in `Debug`).
        credentials: Option<SipCredentials>,
        /// Optional custom SIP headers.
        headers: BTreeMap<String, String>,
        /// Optional extra JSON object merged into the `transport` payload.
        extra: Option<Value>,
    },
    /// WebRTC media transport (`type: "webrtc"`).
    WebRtc {
        /// Session Description Protocol offer.
        sdp: String,
    },
    /// Arbitrary JSON transport object for forward-compatible transport types.
    Custom(Value),
}

impl fmt::Debug for MediaTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sip {
                destination: _,
                credentials,
                headers,
                extra,
            } => {
                let header_names: Vec<&str> = headers.keys().map(String::as_str).collect();
                f.debug_struct("MediaTransport::Sip")
                    .field("destination", &"<redacted>")
                    .field("has_credentials", &credentials.is_some())
                    .field("header_names", &header_names)
                    .field("has_extra", &extra.is_some())
                    .finish()
            }
            Self::WebRtc { .. } => f
                .debug_struct("MediaTransport::WebRtc")
                .finish_non_exhaustive(),
            Self::Custom(_) => f
                .debug_struct("MediaTransport::Custom")
                .finish_non_exhaustive(),
        }
    }
}

/// Request payload for [`OpenAIConfig::live_media_session`].
///
/// `Debug` omits the session payload so instructions and prompts are not logged.
#[derive(Clone)]
pub struct MediaSession {
    /// Prepared GPT Live session object (for example from
    /// [`super::gpt_live::GptLive::startup`]).
    pub session: Value,
    /// Media transport configuration.
    pub transport: MediaTransport,
}

impl fmt::Debug for MediaSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MediaSession")
            .field("has_session", &self.session.is_object())
            .field("transport", &self.transport)
            .finish()
    }
}

/// Restricted overrides accepted by [`OpenAIConfig::live_fork`].
///
/// When [`store`](Self::store) is `None`, the request writes `"store": false`
/// so session storage remains strictly opt-in. `Debug` omits `instructions` and
/// `extra` so prompt text is never printed.
#[derive(Clone, Default, PartialEq)]
pub struct ForkOverrides {
    /// Optional replacement instructions for the forked session.
    pub instructions: Option<String>,
    /// Optional replacement voice for the forked session.
    pub voice: Option<VoiceId>,
    /// Optional storage override (`None` serializes as `"store": false`).
    pub store: Option<bool>,
    /// Optional extra JSON object merged into the fork payload (must not
    /// collide with reserved `store` when `self.store` is explicitly set).
    pub extra: Option<Value>,
}

impl fmt::Debug for ForkOverrides {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForkOverrides")
            .field("has_instructions", &self.instructions.is_some())
            .field("voice", &self.voice)
            .field("store", &self.store)
            .field("has_extra", &self.extra.is_some())
            .finish()
    }
}

/// Scrubbed HTTP error classification for Live HTTP control-plane operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LiveApiErrorClass {
    /// HTTP 401 or 403.
    Auth,
    /// HTTP 404.
    NotFound,
    /// HTTP 409.
    Conflict,
    /// HTTP 429.
    RateLimit,
    /// Other 4xx status.
    InvalidRequest,
    /// 5xx server failure.
    Server,
    /// Non-2xx status outside 4xx/5xx.
    Other,
}

impl LiveApiErrorClass {
    fn from_status(status: StatusCode) -> Self {
        match status.as_u16() {
            401 | 403 => Self::Auth,
            404 => Self::NotFound,
            409 => Self::Conflict,
            429 => Self::RateLimit,
            400..=499 => Self::InvalidRequest,
            500..=599 => Self::Server,
            _ => Self::Other,
        }
    }
}

/// Failure returned by a GPT Live HTTP control-plane call.
///
/// Neither [`fmt::Display`] nor [`fmt::Debug`] ever includes raw HTTP response
/// body text or credentials.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum LiveApiError {
    /// Provider rejected the request with a non-2xx HTTP status.
    Http {
        /// HTTP status code returned by the provider.
        status: StatusCode,
        /// Scrubbed error class derived from `status`.
        class: LiveApiErrorClass,
    },
    /// Response body failed JSON or schema decoding.
    Decode {
        /// Short static decode failure category (never includes payload text).
        category: &'static str,
    },
    /// Transport-level failure before a valid HTTP reply was received.
    Transport {
        /// Whether the transport marked the error retryable.
        retryable: bool,
    },
}

impl LiveApiError {
    /// Construct a scrubbed HTTP refusal error from `status`.
    #[must_use]
    pub fn from_status(status: StatusCode) -> Self {
        Self::Http {
            status,
            class: LiveApiErrorClass::from_status(status),
        }
    }
}

impl From<LiveHttpError> for LiveApiError {
    fn from(err: LiveHttpError) -> Self {
        match err {
            LiveHttpError::Http { status } => Self::from_status(status),
            LiveHttpError::Transport { retryable } => Self::Transport { retryable },
        }
    }
}

impl fmt::Debug for LiveApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http { status, class } => f
                .debug_struct("LiveApiError::Http")
                .field("status", &status.as_u16())
                .field("class", class)
                .finish(),
            Self::Decode { category } => f
                .debug_struct("LiveApiError::Decode")
                .field("category", category)
                .finish(),
            Self::Transport { retryable } => f
                .debug_struct("LiveApiError::Transport")
                .field("retryable", retryable)
                .finish(),
        }
    }
}

impl fmt::Display for LiveApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http { status, class } => {
                write!(
                    f,
                    "live API refused request with HTTP {} ({class:?})",
                    status.as_u16()
                )
            }
            Self::Decode { category } => write!(f, "live API response decode failed: {category}"),
            Self::Transport { retryable } => {
                write!(f, "live API transport failed (retryable={retryable})")
            }
        }
    }
}

impl std::error::Error for LiveApiError {}

/// Decoded reply from [`OpenAIConfig::live_media_session`].
#[derive(Clone, Debug, PartialEq)]
pub struct MediaSessionReply {
    /// Created session id (`/session/id` or top-level `/id`).
    pub session_id: String,
    /// Optional transport status string.
    pub status: Option<String>,
    /// Optional SDP answer for WebRTC media sessions.
    pub sdp: Option<String>,
    /// Any additional fields returned by the provider.
    pub extra: BTreeMap<String, Value>,
}

/// Decoded reply from [`OpenAIConfig::live_fork`].
#[derive(Clone, Debug, PartialEq)]
pub struct ForkReply {
    /// Newly forked session id (`/session/id` or top-level `/id`).
    pub session_id: String,
    /// Any additional fields returned by the provider.
    pub extra: BTreeMap<String, Value>,
}

/// Decoded reply from [`OpenAIConfig::live_recording`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingReply {
    /// Associated session id, when reported.
    pub session_id: Option<String>,
    /// Recording URL, when reported.
    pub url: Option<String>,
    /// Recording status, when reported.
    pub status: Option<String>,
    /// Any additional fields returned by the provider.
    pub extra: BTreeMap<String, Value>,
}

fn non_empty_str(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn parse_json_object(body: &[u8]) -> Result<Map<String, Value>, LiveApiError> {
    let parsed: Value = serde_json::from_slice(body).map_err(|_| LiveApiError::Decode {
        category: "invalid_json",
    })?;
    match parsed {
        Value::Object(map) => Ok(map),
        _ => Err(LiveApiError::Decode {
            category: "expected_object",
        }),
    }
}

/// Decode a media-session creation reply (rejecting non-2xx with scrubbed status).
pub fn decode_media_session(
    status: StatusCode,
    body: &[u8],
) -> Result<MediaSessionReply, LiveApiError> {
    if !status.is_success() {
        return Err(LiveApiError::from_status(status));
    }
    let map = parse_json_object(body)?;
    let session_id = non_empty_str(map.get("session").and_then(|s| s.get("id")))
        .or_else(|| non_empty_str(map.get("id")))
        .ok_or(LiveApiError::Decode {
            category: "missing_session_id",
        })?;
    let status_str = non_empty_str(map.get("status"))
        .or_else(|| non_empty_str(map.get("session").and_then(|s| s.get("status"))));
    let sdp = non_empty_str(map.get("transport").and_then(|t| t.get("sdp")));
    let extra = map.into_iter().collect();
    Ok(MediaSessionReply {
        session_id,
        status: status_str,
        sdp,
        extra,
    })
}

/// Decode a fork reply (rejecting non-2xx with scrubbed status).
pub fn decode_fork_reply(status: StatusCode, body: &[u8]) -> Result<ForkReply, LiveApiError> {
    if !status.is_success() {
        return Err(LiveApiError::from_status(status));
    }
    let map = parse_json_object(body)?;
    let session_id = non_empty_str(map.get("session").and_then(|s| s.get("id")))
        .or_else(|| non_empty_str(map.get("id")))
        .ok_or(LiveApiError::Decode {
            category: "missing_session_id",
        })?;
    let extra = map.into_iter().collect();
    Ok(ForkReply { session_id, extra })
}

/// Decode a recording reply (rejecting non-2xx with scrubbed status).
pub fn decode_recording_reply(
    status: StatusCode,
    body: &[u8],
) -> Result<RecordingReply, LiveApiError> {
    if !status.is_success() {
        return Err(LiveApiError::from_status(status));
    }
    let mut map = parse_json_object(body)?;
    let session_id = remove_preserving_order(&mut map, "session_id")
        .as_ref()
        .and_then(|v| non_empty_str(Some(v)));
    let url = remove_preserving_order(&mut map, "url")
        .or_else(|| remove_preserving_order(&mut map, "recording_url"))
        .as_ref()
        .and_then(|v| non_empty_str(Some(v)));
    let status_str = remove_preserving_order(&mut map, "status")
        .as_ref()
        .and_then(|v| non_empty_str(Some(v)));
    let extra = map.into_iter().collect();
    Ok(RecordingReply {
        session_id,
        url,
        status: status_str,
        extra,
    })
}

/// Check an empty/acknowledged control-plane reply (for SIP accept/reject,
/// refer, or hangup).
pub fn decode_ack_reply(status: StatusCode) -> Result<(), LiveApiError> {
    if status.is_success() {
        Ok(())
    } else {
        Err(LiveApiError::from_status(status))
    }
}

fn json_request(
    config: &OpenAIConfig,
    method: http::Method,
    path: &str,
    body: &Value,
) -> Result<Request<RedactedBytes>, EncodeError> {
    let url = format!("{}/{}", config.base_url.trim_end_matches('/'), path);
    let builder = Request::builder()
        .method(method)
        .uri(url)
        .header(http::header::CONTENT_TYPE, "application/json");
    let bytes = RedactedBytes::new(Bytes::from(serde_json::to_vec(body)?));
    let mut req = config.headers_in_session(builder, None).body(bytes)?;
    req.extensions_mut().insert(NoRedirects);
    Ok(req)
}

fn empty_request(
    config: &OpenAIConfig,
    method: http::Method,
    path: &str,
) -> Result<Request<NoBody>, EncodeError> {
    let url = format!("{}/{}", config.base_url.trim_end_matches('/'), path);
    let builder = Request::builder().method(method).uri(url);
    let mut req = config.headers_in_session(builder, None).body(NoBody)?;
    req.extensions_mut().insert(NoRedirects);
    Ok(req)
}

impl OpenAIConfig {
    /// Build a single-attempt `POST /live/sessions` request creating a media
    /// session (SIP or WebRTC).
    pub fn live_media_session(
        &self,
        config: &MediaSession,
    ) -> Result<Request<RedactedBytes>, EncodeError> {
        if !config.session.is_object() {
            return Err(EncodeError::request(
                "live media session payload must be a JSON object",
            ));
        }
        let transport = match &config.transport {
            MediaTransport::Sip {
                destination,
                credentials,
                headers,
                extra,
            } => {
                if destination.trim().is_empty() {
                    return Err(EncodeError::request(
                        "SIP transport destination must not be empty",
                    ));
                }
                let mut obj = Map::new();
                obj.insert("type".to_owned(), Value::String("sip".to_owned()));
                obj.insert("destination".to_owned(), Value::String(destination.clone()));
                if let Some(creds) = credentials {
                    obj.insert(
                        "credentials".to_owned(),
                        json!({
                            "username": creds.username(),
                            "password": creds.password(),
                        }),
                    );
                }
                if !headers.is_empty() {
                    let hdrs: Map<String, Value> = headers
                        .iter()
                        .map(|(k, v)| (k.clone(), Value::String(v.clone())))
                        .collect();
                    obj.insert("headers".to_owned(), Value::Object(hdrs));
                }
                if let Some(extra) = extra {
                    let Value::Object(extra_map) = extra else {
                        return Err(EncodeError::request(
                            "SIP transport extra must be a JSON object",
                        ));
                    };
                    crate::json_utils::deep_merge(&mut obj, extra_map.clone());
                }
                Value::Object(obj)
            }
            MediaTransport::WebRtc { sdp } => {
                if sdp.trim().is_empty() {
                    return Err(EncodeError::request("WebRTC SDP offer must not be empty"));
                }
                json!({"type": "webrtc", "sdp": sdp})
            }
            MediaTransport::Custom(value) => {
                if !value.is_object() {
                    return Err(EncodeError::request(
                        "custom media transport must be a JSON object",
                    ));
                }
                value.clone()
            }
        };
        let body = json!({
            "session": config.session,
            "transport": transport,
        });
        json_request(self, http::Method::POST, "live/sessions", &body)
    }

    /// Build a single-attempt `POST /live/calls/{call}/accept` request
    /// accepting an incoming SIP call with `session`.
    pub fn live_sip_accept(
        &self,
        call: &str,
        session: &Value,
    ) -> Result<Request<RedactedBytes>, EncodeError> {
        validate_live_segment("call", call)?;
        if !session.is_object() {
            return Err(EncodeError::request(
                "SIP accept session must be a JSON object",
            ));
        }
        let body = json!({"session": session});
        json_request(
            self,
            http::Method::POST,
            &format!("live/calls/{call}/accept"),
            &body,
        )
    }

    /// Build a single-attempt `POST /live/calls/{call}/reject` request
    /// rejecting an incoming SIP call with SIP response `status` (`400..=699`).
    pub fn live_sip_reject(
        &self,
        call: &str,
        status: u16,
    ) -> Result<Request<RedactedBytes>, EncodeError> {
        validate_live_segment("call", call)?;
        if !(400..=699).contains(&status) {
            return Err(EncodeError::request(
                "SIP reject status must be a 4xx–6xx SIP response code",
            ));
        }
        let body = json!({"status_code": status});
        json_request(
            self,
            http::Method::POST,
            &format!("live/calls/{call}/reject"),
            &body,
        )
    }

    /// Build a single-attempt `POST /live/sessions/{session}/refer` request
    /// transferring an active call to `target`.
    pub fn live_refer(
        &self,
        session: &str,
        target: &str,
    ) -> Result<Request<RedactedBytes>, EncodeError> {
        validate_live_segment("session", session)?;
        if target.trim().is_empty() {
            return Err(EncodeError::request("SIP refer target must not be empty"));
        }
        let body = json!({"target_uri": target});
        json_request(
            self,
            http::Method::POST,
            &format!("live/sessions/{session}/refer"),
            &body,
        )
    }

    /// Build a single-attempt `POST /live/sessions/{session}/hangup` request
    /// hanging up an active live session.
    pub fn live_hangup(&self, session: &str) -> Result<Request<NoBody>, EncodeError> {
        validate_live_segment("session", session)?;
        empty_request(
            self,
            http::Method::POST,
            &format!("live/sessions/{session}/hangup"),
        )
    }

    /// Build a single-attempt `POST /live/sessions/{session}/fork` request
    /// forking a stored session with restricted `overrides` (defaulting
    /// `store: false` when `overrides.store` is `None`).
    pub fn live_fork(
        &self,
        session: &str,
        overrides: &ForkOverrides,
    ) -> Result<Request<RedactedBytes>, EncodeError> {
        validate_live_segment("session", session)?;
        let mut body = Map::new();
        let store = overrides.store.unwrap_or(false);
        body.insert("store".to_owned(), Value::Bool(store));
        if let Some(ref instructions) = overrides.instructions {
            body.insert(
                "instructions".to_owned(),
                Value::String(instructions.clone()),
            );
        }
        if let Some(ref voice) = overrides.voice {
            let v = match voice {
                VoiceId::Named(name) => Value::String(name.clone()),
                VoiceId::Custom { id } => json!({"id": id}),
            };
            body.insert("voice".to_owned(), v);
        }
        if let Some(ref extra) = overrides.extra {
            let Value::Object(extra_map) = extra else {
                return Err(EncodeError::request(
                    "fork overrides extra must be a JSON object",
                ));
            };
            if extra_map.contains_key("store") {
                return Err(EncodeError::request(
                    "fork overrides extra must not set `store`; use `ForkOverrides::store`",
                ));
            }
            crate::json_utils::deep_merge(&mut body, extra_map.clone());
        }
        json_request(
            self,
            http::Method::POST,
            &format!("live/sessions/{session}/fork"),
            &Value::Object(body),
        )
    }

    /// Build a single-attempt `GET /live/sessions/{session}/recording` request
    /// reading metadata or URL for a stored session recording.
    pub fn live_recording(&self, session: &str) -> Result<Request<NoBody>, EncodeError> {
        validate_live_segment("session", session)?;
        empty_request(
            self,
            http::Method::GET,
            &format!("live/sessions/{session}/recording"),
        )
    }
}

#[cfg(test)]
mod tests;
