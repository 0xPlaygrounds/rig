//! Gemini Live as a live voice machine. [`GeminiLive`] speaks the
//! bidirectional `BidiGenerateContent` messages on one WebSocket. The
//! provider detects the person's turns and interrupts its own reply, which
//! is the one time it reports the person. It takes no cut from the client,
//! so a cut holds the rest of its audio back on this side. A model turn is
//! one reply, with its tool calls: a call takes no result once its turn
//! was interrupted, completed or cut, or the provider took it back.
//!
//! ```no_run
//! use rig_core::link::socket::Sockets;
//! use rig_core::live::LiveSetup;
//! use rig_core::providers::gemini::{GeminiConfig, live::GeminiLive};
//! use rig_core::session::LinkSession;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let config = GeminiConfig::from_env()?;
//! let model = "gemini-2.5-flash-native-audio-latest";
//! let setup = LiveSetup { model: model.into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
//! let session = LinkSession::open(GeminiLive::new(setup), &Sockets::new(backend), config.live_socket()?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::collections::VecDeque;
use std::convert::Infallible;
use std::ops::ControlFlow;
use std::time::Duration;

use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};

use super::GeminiConfig;
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{NoBody, Request};
#[cfg(test)]
use crate::live::encode;
use crate::live::{
    AudioFormat, AudioRoute, CallClosed, CommandId, CommandIds, CutSupport, ErrorClass,
    HistoryItem, InlineList, LiveCapabilities, LiveControl, LiveError, LiveEvent, LiveExtension,
    LiveInput, LiveLane, LiveLimits, LiveMachine, LiveMedia, LiveOptions, LiveSetup, LiveSocket,
    OptBool, OptObj, OptStr, RawFrame, Replies, ReplyEndReason, ReplyStatus, SetupError, Voice,
    VoiceId, admitted, closed, decode, encode_audio_frame, merged, parse_object, send,
    send_mic_frame, send_typed, text, validate_extra_object, validate_named_voice,
    validate_tool_object_schema,
};
use crate::session::{Input, Machine, Turn, Tx};

/// Gemini Live–specific events emitted inside [`LiveEvent::Native`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GeminiLiveEvent {
    /// The provider issued a session-resumption handle usable in
    /// [`GeminiLive::with_resume`].
    ///
    /// Treat resumption handles as session-bearing tokens: avoid logging them
    /// to untrusted destinations.
    Resumable {
        /// Opaque resumption handle.
        handle: String,
    },
    /// The provider warned that the live connection will soon close (`goAway`).
    GoAway {
        /// Remaining time reported before disconnect, when provided.
        time_left: Option<Duration>,
    },
}

/// The path of the live endpoint, under the base URL.
const PATH: &str = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

impl GeminiConfig {
    /// The handshake request of a Gemini Live WebSocket, with the key in its
    /// header. The model is named in the session's setup.
    pub fn live_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        let url =
            crate::ws_client::websocket_url(&self.base_url, PATH).map_err(EncodeError::request)?;
        let request = Request::builder().method(http::Method::GET).uri(url);
        let key = self.api_key.expose();
        let request =
            crate::providers::internal::credential_header(request, Self::API_KEY_HEADER, key);
        Ok(request.body(NoBody)?)
    }

    /// The handshake request of a Gemini Live WebSocket without an API key
    /// header, intended for transports wrapped in [`crate::driver::Signed`]
    /// with an [`crate::driver::HttpCredentialSource`] (such as Google ADC).
    pub fn live_socket_unsigned(&self) -> Result<Request<NoBody>, EncodeError> {
        let url =
            crate::ws_client::websocket_url(&self.base_url, PATH).map_err(EncodeError::request)?;
        let request = Request::builder().method(http::Method::GET).uri(url);
        Ok(request.body(NoBody)?)
    }
}

/// Gemini Live context-window compression configuration
/// (`setup.contextWindowCompression`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContextWindowCompression {
    /// Token count that triggers sliding-window compression (`triggerTokens`).
    pub trigger_tokens: u64,
    /// Target token count retained after compression
    /// (`slidingWindow.targetTokens`).
    pub target_tokens: u64,
}

impl ContextWindowCompression {
    /// Construct a sliding-window compression setting.
    #[must_use]
    pub const fn new(trigger_tokens: u64, target_tokens: u64) -> Self {
        Self {
            trigger_tokens,
            target_tokens,
        }
    }
}

/// Exact setup lifecycle phase so at most one recovery setup can ever be sent
/// and a refused initial setup is never sent again on reconnect.
#[derive(Clone)]
enum SetupPhase {
    Initial {
        setup: LiveSetup,
        recovery: Option<LiveSetup>,
    },
    AwaitingInitial {
        sent: LiveSetup,
        recovery: Option<LiveSetup>,
    },
    AwaitingRecovered {
        sent: LiveSetup,
    },
    Accepted {
        active: LiveSetup,
    },
}

impl SetupPhase {
    fn current_setup(&self) -> &LiveSetup {
        match self {
            Self::Initial { setup, .. } => setup,
            Self::AwaitingInitial { sent, .. } | Self::AwaitingRecovered { sent } => sent,
            Self::Accepted { active } => active,
        }
    }

    fn pending_recovery(&self) -> Option<&LiveSetup> {
        match self {
            Self::Initial { recovery, .. } | Self::AwaitingInitial { recovery, .. } => {
                recovery.as_ref()
            }
            Self::AwaitingRecovered { .. } | Self::Accepted { .. } => None,
        }
    }
}

/// The Gemini Live machine.
pub struct GeminiLive {
    phase: SetupPhase,
    options: LiveOptions,
    ids: CommandIds,
    resumption: bool,
    resume: Option<String>,
    last_resumption_handle: Option<String>,
    context_compression: Option<ContextWindowCompression>,
    pre_roll_cap: usize,
    pre_roll_buf: VecDeque<u8>,
    silent_timeout: Option<Duration>,
    last_activity: Option<Duration>,
    /// The model the setup named on the wire, once it was sent.
    model: String,
    ready: bool,
    replies: Replies,
}

impl GeminiLive {
    /// A machine that sets its session up with `setup` when the link opens.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self {
            phase: SetupPhase::Initial {
                setup,
                recovery: None,
            },
            options: LiveOptions::default(),
            ids: CommandIds::new("gm"),
            resumption: false,
            resume: None,
            last_resumption_handle: None,
            context_compression: None,
            pre_roll_cap: 0,
            pre_roll_buf: VecDeque::new(),
            silent_timeout: None,
            last_activity: None,
            model: String::new(),
            ready: false,
            replies: Replies::new(AudioFormat::PCM_24K),
        }
    }

    /// Build an unsigned WebSocket handshake request for an explicit Gemini
    /// Live or Vertex AI `BidiGenerateContent` URL, preserving its exact path
    /// and query string (mapping `http`/`https` to `ws`/`wss`), intended for
    /// transports wrapped in [`crate::driver::Signed`].
    pub fn dial_url(url: &str) -> Result<Request<NoBody>, EncodeError> {
        let mut parsed = url::Url::parse(url)
            .map_err(|err| EncodeError::request(format!("invalid Gemini Live URL: {err}")))?;
        let new_scheme = match parsed.scheme() {
            "ws" => "ws",
            "wss" => "wss",
            "http" => "ws",
            "https" => "wss",
            other => {
                return Err(EncodeError::request(format!(
                    "unsupported Gemini Live URL scheme `{other}`"
                )));
            }
        };
        if parsed.host_str().is_none() {
            return Err(EncodeError::request("Gemini Live URL must include a host"));
        }
        parsed
            .set_scheme(new_scheme)
            .map_err(|()| EncodeError::request("failed to set WebSocket scheme"))?;
        let request = Request::builder()
            .method(http::Method::GET)
            .uri(parsed.as_str());
        Ok(request.body(NoBody)?)
    }

    /// Replace per-session [`LiveOptions`].
    #[must_use]
    pub fn with_options(mut self, options: LiveOptions) -> Self {
        self.options = options;
        self
    }

    /// Enable or disable emitting unrecognized JSON frames as [`LiveEvent::Raw`].
    #[must_use]
    pub fn with_raw_events(mut self, enabled: bool) -> Self {
        self.options.raw_events = enabled;
        self
    }

    /// Configure a one-shot fallback [`LiveSetup`] sent if the server refuses
    /// the initial setup before `setupComplete`. Must be called before the
    /// socket opens (no-op once the initial setup has been sent). When
    /// triggered, recovery clears any configured `resume` handle so a stale or
    /// rejected handle cannot stall the fallback session.
    #[must_use]
    pub fn with_setup_recovery(mut self, fallback: LiveSetup) -> Self {
        if let SetupPhase::Initial {
            recovery: ref mut slot,
            ..
        } = self.phase
        {
            *slot = Some(fallback);
        }
        self
    }

    /// Request Gemini Live session resumption handles (`setup.sessionResumption`)
    /// even when starting a fresh session without a prior handle.
    #[must_use]
    pub fn with_resumption(mut self, enabled: bool) -> Self {
        self.resumption = enabled;
        self
    }

    /// Resume a prior Gemini Live session from a handle previously emitted by
    /// [`GeminiLiveEvent::Resumable`].
    #[must_use]
    pub fn with_resume(mut self, handle: impl Into<String>) -> Self {
        self.resume = Some(handle.into());
        self
    }

    /// Configure Gemini Live sliding-window context compression
    /// (`setup.contextWindowCompression`).
    #[must_use]
    pub fn with_context_compression(mut self, compression: ContextWindowCompression) -> Self {
        self.context_compression = Some(compression);
        self
    }

    /// Buffer up to `duration` of 16 kHz PCM16 microphone audio sent before
    /// `setupComplete`, flushing it in order as soon as the session becomes
    /// ready. `Duration::ZERO` disables pre-roll buffering.
    #[must_use]
    pub fn with_pre_roll(mut self, duration: Duration) -> Self {
        // Keep 2-byte PCM16 sample alignment.
        self.pre_roll_cap = AudioFormat::PCM_16K.bytes_for(duration) & !1;
        self
    }

    /// Fail the session with [`ProviderError::Stalled`] if no inbound server
    /// frame arrives within `timeout` after the socket opens or after the last
    /// inbound frame. `Duration::ZERO` disables the silent-socket timeout.
    #[must_use]
    pub fn with_silent_timeout(mut self, timeout: Duration) -> Self {
        self.silent_timeout = (!timeout.is_zero()).then_some(timeout);
        self
    }

    /// The currently active (or recovered) setup retained by this machine.
    #[must_use]
    pub fn active_setup(&self) -> &LiveSetup {
        self.phase.current_setup()
    }

    /// Latest session-resumption handle emitted by Gemini Live, if any.
    #[must_use]
    pub fn resumption_handle(&self) -> Option<&str> {
        self.last_resumption_handle.as_deref()
    }

    /// Configured session-resumption handle to send on startup, if any.
    #[must_use]
    pub fn configured_resume(&self) -> Option<&str> {
        self.resume.as_deref()
    }

    /// Build a fresh [`GeminiLive`] for reconnecting after a recovery or
    /// disconnect: retains the accepted/recovered setup (never resending a
    /// refused initial setup and never triggering a third setup), preserves an
    /// unused recovery fallback if the first dial never received a refusal,
    /// carries the latest post-ready resumption handle when one was received,
    /// and preserves options.
    #[must_use]
    pub fn for_reconnect(&self) -> Self {
        let next_setup = self.phase.current_setup().clone();
        let next_resume = self
            .last_resumption_handle
            .clone()
            .or_else(|| self.resume.clone());
        let recovery = self.phase.pending_recovery().cloned();
        Self {
            phase: SetupPhase::Initial {
                setup: next_setup,
                recovery,
            },
            options: self.options.clone(),
            ids: CommandIds::new("gm"),
            resumption: self.resumption,
            resume: next_resume,
            last_resumption_handle: None,
            context_compression: self.context_compression,
            pre_roll_cap: self.pre_roll_cap,
            pre_roll_buf: VecDeque::new(),
            silent_timeout: self.silent_timeout,
            last_activity: None,
            model: String::new(),
            ready: false,
            replies: Replies::new(AudioFormat::PCM_24K),
        }
    }

    /// How many chunks of audio came for a reply after it was cut.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }

    /// The reply in progress, begun now if none is.
    fn reply(
        &mut self,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<u64, crate::ProviderError> {
        if let Some(reply) = self.replies.open() {
            return Ok(reply);
        }
        let reply = self.replies.start()?;
        out.emit(LiveEvent::ReplyStarted { reply })?;
        Ok(reply)
    }

    /// End the reply in progress, if one is, and with it the wait of its
    /// calls. It ends as cut when the provider `interrupted` it.
    fn end(
        &mut self,
        interrupted: bool,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<(), crate::ProviderError> {
        let (status, why) = match interrupted {
            true => (ReplyStatus::Cut, ReplyEndReason::Cut),
            false => (ReplyStatus::Completed, ReplyEndReason::Provider),
        };
        if let Some(reply) = self.replies.open()
            && let Some(ended) = self.replies.end(reply, status, why)
        {
            self.replies.retire(reply, CallClosed::ReplyEnded, out)?;
            out.emit(ended)?;
        }
        Ok(())
    }

    fn validate_all(&self) -> Result<(), SetupError> {
        validate_gemini_live_setup(self.phase.current_setup())?;
        if let Some(recovery) = self.phase.pending_recovery() {
            validate_gemini_live_setup(recovery)?;
        }
        if let Some(ref handle) = self.resume
            && handle.trim().is_empty()
        {
            return Err(SetupError::new(
                "resume",
                "empty",
                "session resumption handle must not be empty",
            ));
        }
        if let Some(compression) = self.context_compression
            && (compression.target_tokens == 0
                || compression.trigger_tokens < compression.target_tokens)
        {
            return Err(SetupError::new(
                "context_compression",
                format!(
                    "trigger={} target={}",
                    compression.trigger_tokens, compression.target_tokens
                ),
                "context window compression requires target_tokens > 0 and trigger_tokens >= target_tokens",
            ));
        }
        Ok(())
    }

    fn send_setup(
        &mut self,
        setup: &LiveSetup,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<(), ProviderError> {
        validate_gemini_live_setup(setup).map_err(|err| ProviderError::request(err.to_string()))?;
        let message = setup_message(
            setup,
            self.resumption,
            self.resume.as_deref(),
            self.context_compression,
        );
        text(&message, "/setup/model").clone_into(&mut self.model);
        send(out, message)
    }

    fn buffer_pre_roll(&mut self, samples: &[u8]) -> Result<(), LiveError> {
        if self.pre_roll_cap == 0 || samples.is_empty() {
            return Ok(());
        }
        if !samples.len().is_multiple_of(2) {
            return Err(LiveError::Invalid(SetupError::new(
                "audio",
                format!("{} bytes", samples.len()),
                "PCM16 pre-roll audio chunk must have an even byte length",
            )));
        }
        // Copy only the retained tail into owned storage bounded by `pre_roll_cap`
        // so oversized caller buffers are never pinned.
        let slice = if samples.len() >= self.pre_roll_cap {
            self.pre_roll_buf.clear();
            let start = samples.len().saturating_sub(self.pre_roll_cap);
            samples.get(start..).unwrap_or_default()
        } else {
            let total = self.pre_roll_buf.len().saturating_add(samples.len());
            if total > self.pre_roll_cap {
                let drop_bytes = total.saturating_sub(self.pre_roll_cap);
                let _ = self
                    .pre_roll_buf
                    .drain(..drop_bytes.min(self.pre_roll_buf.len()));
            }
            samples
        };
        self.pre_roll_buf.extend(slice.iter().copied());
        Ok(())
    }

    fn flush_pre_roll(
        &mut self,
        now: Duration,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if self.pre_roll_buf.is_empty() {
            return Ok(());
        }
        let samples = self.pre_roll_buf.make_contiguous();
        let frame = encode_audio_frame(
            r#"{"realtimeInput":{"audio":{"data":""#,
            samples,
            r#"","mimeType":"audio/pcm;rate=16000"}}}"#,
        );
        self.pre_roll_buf.clear();
        send_mic_frame(out, now, frame)
    }
}

/// Format a Gemini Live model name, preserving fully qualified Vertex AI
/// resource names (`projects/.../models/...`) and `models/...` prefixes while
/// qualifying bare Gemini model identifiers with `models/`.
fn format_gemini_model_name(model: &str) -> String {
    let trimmed = model.trim();
    if trimmed.starts_with("projects/") || trimmed.starts_with("models/") {
        trimmed.to_owned()
    } else {
        format!("models/{trimmed}")
    }
}

/// Build the `setup` message for `setup`.
fn setup_message(
    setup: &LiveSetup,
    resumption: bool,
    resume: Option<&str>,
    context_compression: Option<ContextWindowCompression>,
) -> Value {
    let voice = setup.voice.as_ref().and_then(VoiceId::as_named).map(|voice| {
        json!({"speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}})
    });
    let message = json!({
        "model": format_gemini_model_name(&setup.model),
        "generationConfig": merged(json!({"responseModalities": ["AUDIO"]}), voice),
        "systemInstruction": {"parts": [{"text": setup.instructions}]},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    });
    let declared = setup.tools.iter().map(|tool| {
        json!({"name": &*tool.name, "description": tool.description, "parameters": tool.parameters})
    });
    let declared: Vec<_> = declared.collect();
    let tools =
        (!declared.is_empty()).then(|| json!({"tools": [{"functionDeclarations": declared}]}));
    let message = merged(message, tools);

    let resumption_field = match resume {
        Some(handle) => Some(json!({"sessionResumption": {"handle": handle}})),
        None if resumption => Some(json!({"sessionResumption": {}})),
        None => None,
    };
    let message = merged(message, resumption_field);

    let history_config = (resume.is_none() && !setup.history.is_empty())
        .then(|| json!({"historyConfig": {"initialHistoryInClientContent": true}}));
    let message = merged(message, history_config);

    let compression_field = context_compression.map(|c| {
        json!({
            "contextWindowCompression": {
                "triggerTokens": c.trigger_tokens.to_string(),
                "slidingWindow": {
                    "targetTokens": c.target_tokens.to_string()
                }
            }
        })
    });
    let message = merged(message, compression_field);

    let message = merged(message, setup.extra.clone());
    json!({"setup": message})
}

/// Group startup `HistoryItem`s into Gemini `clientContent.turns`, merging
/// adjacent same-role items into a single turn while preserving tool calls
/// (`functionCall`) and tool results (`functionResponse`).
fn encode_initial_history_turns(history: &[HistoryItem]) -> Vec<Value> {
    let mut turns: Vec<(String, Vec<Value>)> = Vec::new();
    let push_part = |turns: &mut Vec<(String, Vec<Value>)>, role: &str, part: Value| {
        if let Some((last_role, parts)) = turns.last_mut()
            && last_role == role
        {
            parts.push(part);
        } else {
            turns.push((role.to_owned(), vec![part]));
        }
    };

    for item in history {
        match item {
            HistoryItem::Person(text) => push_part(&mut turns, "user", json!({"text": text})),
            HistoryItem::Assistant(text) => push_part(&mut turns, "model", json!({"text": text})),
            HistoryItem::ToolCall {
                id,
                name,
                arguments,
            } => {
                let args = if arguments.is_object() {
                    arguments.clone()
                } else {
                    json!({})
                };
                push_part(
                    &mut turns,
                    "model",
                    json!({
                        "functionCall": {
                            "id": id,
                            "name": name,
                            "args": args,
                        }
                    }),
                );
            }
            HistoryItem::ToolResult { id, name, output } => {
                let response = if output.is_object() {
                    output.clone()
                } else {
                    json!({"output": output})
                };
                push_part(
                    &mut turns,
                    "user",
                    json!({
                        "functionResponse": {
                            "id": id,
                            "name": name,
                            "response": response,
                        }
                    }),
                );
            }
            HistoryItem::Backend(val) => {
                if let Some(obj) = val.as_object()
                    && let Some(role) = obj.get("role").and_then(Value::as_str)
                    && let Some(parts) = obj.get("parts").and_then(Value::as_array)
                {
                    for part in parts {
                        push_part(&mut turns, role, part.clone());
                    }
                }
            }
        }
    }

    turns
        .into_iter()
        .map(|(role, parts)| json!({"role": role, "parts": parts}))
        .collect()
}

/// Parse a Google protobuf JSON duration (for example `"30s"`, `"1.5s"`,
/// `"0.250s"`) into a [`Duration`] without panicking, enforcing the protobuf
/// maximum seconds bound (`315_576_000_000`).
fn parse_proto_duration(raw: &str) -> Option<Duration> {
    const MAX_PROTO_SECONDS: u64 = 315_576_000_000;
    let trimmed = raw.trim();
    let body = trimmed.strip_suffix('s')?;
    if body.is_empty() || body.starts_with('-') || body.starts_with('+') {
        return None;
    }
    let (secs_str, frac_str) = match body.split_once('.') {
        Some((s, f)) => (s, Some(f)),
        None => (body, None),
    };
    if secs_str.is_empty() || !secs_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let secs: u64 = secs_str.parse().ok()?;
    if secs > MAX_PROTO_SECONDS {
        return None;
    }
    let nanos: u32 = match frac_str {
        None | Some("") => 0,
        Some(frac) => {
            if frac.len() > 9 || !frac.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let mut padded = [b'0'; 9];
            for (dst, src) in padded.iter_mut().zip(frac.as_bytes()) {
                *dst = *src;
            }
            let s = std::str::from_utf8(&padded).ok()?;
            s.parse().ok()?
        }
    };
    Some(Duration::new(secs, nanos))
}

/// Whether an in-band pre-ready error represents a setup refusal (triggering
/// one-shot [`SetupRecovery`]) rather than an auth, quota, or transient
/// service failure.
fn is_setup_refusal_error(err: &GeminiError<'_>) -> bool {
    if let Some(status) = err.status.as_option().filter(|s| !s.is_empty()) {
        return matches!(
            status,
            "INVALID_ARGUMENT" | "FAILED_PRECONDITION" | "UNIMPLEMENTED"
        );
    }
    matches!(err.code, Some(3 | 9 | 12 | 400 | 422))
}

/// Whether a WebSocket close code before `setupComplete` indicates a refused
/// setup rather than a normal close or network drop.
fn is_setup_refusal_close(close: Option<&crate::link::Close>) -> bool {
    matches!(close.map(|c| c.code), Some(1003 | 1007 | 1008))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiFrame<'a> {
    #[serde(default)]
    setup_complete: Option<IgnoredAny>,
    #[serde(default, borrow)]
    tool_call: OptObj<GeminiToolCall<'a>>,
    #[serde(default, borrow)]
    tool_call_cancellation: OptObj<GeminiToolCancel<'a>>,
    #[serde(default, borrow)]
    server_content: OptObj<GeminiServerContent<'a>>,
    #[serde(default, borrow)]
    session_resumption_update: OptObj<GeminiResumptionUpdate<'a>>,
    #[serde(default, borrow)]
    go_away: OptObj<GeminiGoAway<'a>>,
    #[serde(default, borrow)]
    error: OptObj<GeminiError<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiResumptionUpdate<'a> {
    #[serde(default, borrow)]
    new_handle: OptStr<'a>,
    #[serde(default)]
    resumable: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiGoAway<'a> {
    #[serde(default, borrow)]
    time_left: OptStr<'a>,
}

#[derive(Deserialize)]
struct GeminiError<'a> {
    #[serde(default)]
    code: Option<i64>,
    #[serde(default, borrow)]
    status: OptStr<'a>,
    #[serde(default, borrow)]
    message: OptStr<'a>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiToolCall<'a> {
    #[serde(default, borrow)]
    function_calls: InlineList<GeminiFunctionCall<'a>>,
}

#[derive(Deserialize)]
struct GeminiFunctionCall<'a> {
    #[serde(default, borrow)]
    id: OptStr<'a>,
    #[serde(default, borrow)]
    name: OptStr<'a>,
    #[serde(default, borrow)]
    args: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct GeminiToolCancel<'a> {
    #[serde(default, borrow)]
    ids: InlineList<OptStr<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiServerContent<'a> {
    #[serde(default, borrow)]
    input_transcription: OptObj<GeminiTranscription<'a>>,
    #[serde(default, borrow)]
    output_transcription: OptObj<GeminiTranscription<'a>>,
    #[serde(default, borrow)]
    model_turn: OptObj<GeminiModelTurn<'a>>,
    #[serde(default)]
    interrupted: OptBool,
    #[serde(default)]
    generation_complete: OptBool,
    #[serde(default)]
    turn_complete: OptBool,
}

#[derive(Deserialize)]
struct GeminiTranscription<'a> {
    #[serde(default, borrow)]
    text: OptStr<'a>,
}

#[derive(Deserialize)]
struct GeminiModelTurn<'a> {
    #[serde(default, borrow)]
    parts: InlineList<OptObj<GeminiPart<'a>>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiPart<'a> {
    #[serde(default, borrow)]
    inline_data: OptObj<GeminiInlineData<'a>>,
}

#[derive(Deserialize)]
struct GeminiInlineData<'a> {
    #[serde(default, borrow)]
    data: OptStr<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ClientContentFrame<'a> {
    client_content: ClientContent<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ClientContent<'a> {
    turns: [ClientTurn<'a>; 1],
    turn_complete: bool,
}

#[derive(Serialize)]
struct ClientTurn<'a> {
    role: &'static str,
    parts: [ClientTextPart<'a>; 1],
}

#[derive(Serialize)]
struct ClientTextPart<'a> {
    text: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolResponseFrame<'a, R: Serialize> {
    tool_response: ToolResponseBody<'a, R>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolResponseBody<'a, R: Serialize> {
    function_responses: [FunctionResponse<'a, R>; 1],
}

#[derive(Serialize)]
struct FunctionResponse<'a, R: Serialize> {
    id: &'a str,
    name: &'a str,
    response: R,
}

#[derive(Serialize)]
struct OutputObject<'a> {
    output: &'a str,
}

impl LiveExtension for GeminiLive {
    type NativeControl = Infallible;
    type NativeEvent = GeminiLiveEvent;
}

impl LiveMachine for GeminiLive {
    fn next_command_id(&self) -> CommandId {
        self.ids.next()
    }

    fn command_id_prefix(&self) -> &'static str {
        self.ids.prefix()
    }

    fn capabilities(&self) -> LiveCapabilities {
        LiveCapabilities {
            history_at_start: true,
            text_input: true,
            cut: CutSupport::LocalOnly,
            language_in_place: false,
            input_formats: vec![AudioFormat::PCM_16K],
            output_formats: vec![AudioFormat::PCM_24K],
            limits: LiveLimits::default(),
        }
    }

    fn validate_setup(&self) -> Result<(), SetupError> {
        self.validate_all()
    }

    fn is_audio_wire_frame(obj: &serde_json::Map<String, Value>) -> bool {
        let realtime_audio = obj
            .get("realtimeInput")
            .and_then(Value::as_object)
            .is_some_and(|ri| {
                ri.contains_key("audio")
                    || ri.contains_key("mediaChunks")
                    || ri.contains_key("media_chunks")
            });
        if realtime_audio {
            return true;
        }
        obj.get("serverContent")
            .and_then(|sc| sc.get("modelTurn"))
            .and_then(|mt| mt.get("parts"))
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|part| {
                    part.as_object().is_some_and(|item| {
                        item.contains_key("inlineData") || item.contains_key("inline_data")
                    })
                })
            })
    }

    fn is_startup_wire_frame(obj: &serde_json::Map<String, Value>) -> bool {
        obj.contains_key("setup")
    }
}

fn validate_gemini_live_setup(setup: &LiveSetup) -> Result<(), SetupError> {
    let trimmed = setup.model.trim();
    let model_ok = if let Some(rest) = trimmed.strip_prefix("projects/") {
        rest.rsplit_once("/models/")
            .is_some_and(|(prefix, name)| !prefix.is_empty() && !name.is_empty())
    } else {
        let bare = trimmed.strip_prefix("models/").unwrap_or(trimmed);
        !bare.is_empty()
    };
    if !model_ok {
        return Err(SetupError::new(
            "model",
            &setup.model,
            "model must not be empty",
        ));
    }
    if let Some(language) = &setup.input_language {
        return Err(SetupError::new(
            "input_language",
            language.as_str(),
            "Gemini Live sets no input transcription language at startup",
        ));
    }
    if let Some(voice) = &setup.voice {
        match voice {
            VoiceId::Named(name) => validate_named_voice(name)?,
            VoiceId::Custom { id } => {
                return Err(SetupError::new(
                    "voice",
                    id,
                    "Gemini Live does not support custom voice ids",
                ));
            }
        }
    }
    for tool in &setup.tools {
        validate_tool_object_schema(tool, "tools", true)?;
    }
    for item in &setup.history {
        match item {
            HistoryItem::Person(_) | HistoryItem::Assistant(_) => {}
            HistoryItem::ToolCall {
                id,
                name,
                arguments,
            } => {
                if id.trim().is_empty() || name.trim().is_empty() {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool history items require non-empty id and name",
                    ));
                }
                if !arguments.is_object() {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool call history arguments must be a JSON object",
                    ));
                }
            }
            HistoryItem::ToolResult { id, name, .. } => {
                if id.trim().is_empty() || name.trim().is_empty() {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool history items require non-empty id and name",
                    ));
                }
            }
            HistoryItem::Backend(val) => {
                let ok = val.as_object().is_some_and(|obj| {
                    obj.get("role")
                        .and_then(Value::as_str)
                        .is_some_and(|r| matches!(r, "user" | "model"))
                        && obj
                            .get("parts")
                            .and_then(Value::as_array)
                            .is_some_and(|parts| !parts.is_empty())
                });
                if !ok {
                    return Err(SetupError::new(
                        "history",
                        "backend",
                        "Gemini Live backend history item must be an object with `role` (`user`/`model`) and non-empty `parts`",
                    ));
                }
            }
        }
    }
    if let Some(extra) = validate_extra_object(&setup.extra, "extra")? {
        for reserved in [
            "sessionResumption",
            "historyConfig",
            "contextWindowCompression",
        ] {
            if extra.contains_key(reserved) {
                return Err(SetupError::new(
                    "extra",
                    reserved,
                    "use the typed GeminiLive / LiveSetup option instead of setting this field in `extra`",
                ));
            }
        }
    }
    Ok(())
}

impl Voice for GeminiLive {
    fn validate(setup: &LiveSetup) -> Result<(), SetupError> {
        validate_gemini_live_setup(setup)
    }

    fn input_format(&self) -> AudioFormat {
        AudioFormat::PCM_16K
    }

    fn output_format(&self) -> AudioFormat {
        AudioFormat::PCM_24K
    }
}

impl Machine for GeminiLive {
    type Link = LiveSocket;
    type Command = LiveInput;
    type Event = LiveEvent<GeminiLiveEvent>;

    fn step(
        &mut self,
        now: Duration,
        input: Input<LiveInput, LiveSocket>,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Turn {
        let turn = self.advance(now, input, out);
        if turn.is_err() {
            self.replies.close_calls(CallClosed::MachineFailed, out)?;
        }
        turn
    }

    fn transport_failed(&mut self, out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>) {
        let _ = self.replies.close_calls(CallClosed::MachineFailed, out);
    }

    fn deadline(&self) -> Option<Duration> {
        self.last_activity
            .and_then(|at| self.silent_timeout.map(|limit| at.saturating_add(limit)))
    }
}

impl GeminiLive {
    fn advance(
        &mut self,
        now: Duration,
        input: Input<LiveInput, LiveSocket>,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Turn {
        let frame = match input {
            Input::Frame(_, frame) => {
                self.last_activity = Some(now);
                frame
            }
            Input::Opened(_) => {
                self.last_activity = Some(now);
                // The setup is sent once from `Initial`; repeated `Opened`
                // events leave the active phase untouched. Validate and enqueue
                // before mutating `self.phase` so a failed send never drops the
                // setup.
                if let SetupPhase::Initial { setup, recovery } = &self.phase {
                    let setup = setup.clone();
                    let recovery = recovery.clone();
                    self.validate_all()
                        .map_err(|err| ProviderError::request(err.to_string()))?;
                    self.send_setup(&setup, out)?;
                    self.phase = SetupPhase::AwaitingInitial {
                        sent: setup,
                        recovery,
                    };
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Command(command) => return self.ask(now, command, out),
            Input::Closed(close) => {
                // If the peer closed with a setup-refusal close code before
                // `setupComplete` while a one-shot SetupRecovery fallback is
                // configured, promote the fallback and clear any stale handle
                // so `for_reconnect()` sends the replacement setup.
                if is_setup_refusal_close(close.as_ref())
                    && !self.ready
                    && let SetupPhase::AwaitingInitial {
                        recovery: Some(fallback),
                        ..
                    } = &self.phase
                {
                    let fallback = fallback.clone();
                    self.resume = None;
                    self.last_resumption_handle = None;
                    self.phase = SetupPhase::AwaitingRecovered { sent: fallback };
                }
                let close_err = LiveError::from_close(close.as_ref());
                self.replies
                    .close_calls(CallClosed::Session(close_err), out)?;
                return closed(close, out);
            }
            Input::Failed(error) => {
                let fail_err = LiveError::Closed {
                    code: 1006,
                    reason: "link failed".to_owned(),
                };
                self.replies
                    .close_calls(CallClosed::Session(fail_err), out)?;
                return Err(error);
            }
            Input::Tick => {
                if let Some(limit) = self.silent_timeout
                    && let Some(last) = self.last_activity
                    && now.saturating_sub(last) >= limit
                {
                    let timeout_err = LiveError::Closed {
                        code: 1006,
                        reason: "silent timeout".to_owned(),
                    };
                    self.replies
                        .close_calls(CallClosed::Session(timeout_err), out)?;
                    return Err(ProviderError::Stalled(limit));
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Lane(..) | Input::Datagram(_) => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let Some(event) = parse_object::<GeminiFrame<'_>>(&frame)? else {
            return Ok(ControlFlow::Continue(()));
        };
        let mut recognized = false;

        if let Some(err) = event.error.0 {
            // One-shot SetupRecovery: if the initial setup was refused before
            // `setupComplete` with a setup-refusal error, send the replacement
            // setup once, clear any stale handle, and retain the replacement.
            if !self.ready
                && is_setup_refusal_error(&err)
                && let SetupPhase::AwaitingInitial {
                    recovery: Some(fallback),
                    ..
                } = &self.phase
            {
                let fallback = fallback.clone();
                self.resume = None;
                self.last_resumption_handle = None;
                self.send_setup(&fallback, out)?;
                self.phase = SetupPhase::AwaitingRecovered { sent: fallback };
                return Ok(ControlFlow::Continue(()));
            }
            let code = err
                .status
                .as_option()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| err.code.map(|c| c.to_string()));
            let message = err.message.into_owned();
            let class = if !self.ready {
                ErrorClass::EndsSession
            } else {
                self.options
                    .error_policy
                    .classify(code.as_deref(), None, &message)
            };
            let live_error = LiveError::Provider {
                code,
                message,
                param: None,
                class,
            };
            if class == ErrorClass::EndsSession {
                self.replies
                    .close_calls(CallClosed::Session(live_error.clone()), out)?;
            }
            out.emit(LiveEvent::Error(live_error))?;
            if class == ErrorClass::EndsSession {
                out.close(None);
            }
            return Ok(ControlFlow::Continue(()));
        }

        if event.setup_complete.is_some() {
            recognized = true;
            if !std::mem::replace(&mut self.ready, true) {
                let active = self.phase.current_setup().clone();
                let should_seed_history = self.resume.is_none() && !active.history.is_empty();
                let history_turns = should_seed_history
                    .then(|| encode_initial_history_turns(&active.history))
                    .filter(|turns| !turns.is_empty());
                self.phase = SetupPhase::Accepted { active };

                if let Some(turns) = history_turns {
                    send(
                        out,
                        json!({
                            "clientContent": {
                                "turns": turns,
                                "turnComplete": false,
                            }
                        }),
                    )?;
                }
                self.flush_pre_roll(now, out)?;
                out.emit(LiveEvent::Ready {
                    session: None,
                    model: self.model.clone(),
                    input: None,
                    output: None,
                })?;
            }
        }

        if let Some(update) = event.session_resumption_update.0 {
            recognized = true;
            // Ignore resumption updates before setup acceptance so a refused
            // initial setup can never poison a recovered session's handle.
            if self.ready
                && update.resumable != Some(false)
                && let Some(handle) = update.new_handle.as_option().filter(|h| !h.is_empty())
            {
                let owned = handle.to_owned();
                self.last_resumption_handle = Some(owned.clone());
                out.emit(LiveEvent::Native(GeminiLiveEvent::Resumable {
                    handle: owned,
                }))?;
            }
        }

        if let Some(go_away) = event.go_away.0 {
            recognized = true;
            let time_left = go_away.time_left.as_option().and_then(parse_proto_duration);
            out.emit(LiveEvent::Native(GeminiLiveEvent::GoAway { time_left }))?;
        }

        if let Some(tool_call) = event.tool_call.0 {
            recognized = true;
            // Filter out malformed entries (missing id or name) and deduplicate
            // against both previously known calls and earlier entries in this
            // batch before opening a reply or mutating `Replies`.
            let mut candidates: Vec<(&str, &str, String)> = Vec::new();
            for call in tool_call.function_calls.as_slice() {
                let (id, name) = (call.id.as_str(), call.name.as_str());
                if id.is_empty() || name.is_empty() {
                    continue;
                }
                if self.replies.made(id) || candidates.iter().any(|(seen, _, _)| *seen == id) {
                    continue;
                }
                let arguments = call
                    .args
                    .map(|raw| raw.get().to_owned())
                    .unwrap_or_default();
                candidates.push((id, name, arguments));
            }
            if !candidates.is_empty() {
                let remaining = self
                    .replies
                    .open()
                    .and_then(|reply| self.replies.remaining_call_capacity(reply))
                    .unwrap_or_else(Replies::max_calls_per_reply);
                if candidates.len() > remaining {
                    return Err(ProviderError::Response(
                        "too many tool calls in one reply".to_owned(),
                    ));
                }
                let reply = self.reply(out)?;
                let mut admitted: Vec<LiveEvent<GeminiLiveEvent>> =
                    Vec::with_capacity(candidates.len());
                for (id, name, arguments) in candidates {
                    if let Some(ev) = self.replies.call(reply, (id, name), arguments)? {
                        admitted.push(ev);
                    }
                }
                if !admitted.is_empty() {
                    tracing::info!(
                        target: "live_provider_boundary",
                        live_provider_boundary = true,
                        call_count = admitted.len(),
                        generation_complete = false,
                        turn_complete = false,
                        interrupted = false,
                        "live provider boundary"
                    );
                    for ev in admitted {
                        out.emit(ev)?;
                    }
                }
            }
        }
        // A call the provider took back waits for no result.
        if let Some(cancel) = event.tool_call_cancellation.0 {
            recognized = true;
            for id in cancel.ids.as_slice() {
                if let Some(id) = id.as_option() {
                    self.replies.cancel(id, CallClosed::Withdrawn, out)?;
                }
            }
        }
        let Some(content) = event.server_content.0 else {
            if !recognized && self.options.raw_events {
                out.emit(LiveEvent::Raw(RawFrame {
                    kind: String::new(),
                    body: frame,
                }))?;
            }
            return Ok(ControlFlow::Continue(()));
        };
        if let Some(heard) = content.input_transcription.0.and_then(|t| t.text.0) {
            out.emit(LiveEvent::Heard {
                item: None,
                content_index: None,
                text: heard.into_owned(),
                done: false,
            })?;
        }
        if let Some(turn) = content.model_turn.0 {
            for part in turn.parts.as_slice() {
                let Some(data) = part
                    .0
                    .as_ref()
                    .and_then(|part| part.inline_data.0.as_ref())
                    .and_then(|inline| inline.data.as_option())
                else {
                    continue;
                };
                let (data, reply) = (decode(data)?, self.reply(out)?);
                if let Some(chunk) = self.replies.audio(Some(reply), None, data) {
                    out.emit(LiveEvent::Audio(chunk))?;
                }
            }
        }
        if let Some(said) = content.output_transcription.0.and_then(|t| t.text.0) {
            let reply = self.reply(out)?;
            out.emit(LiveEvent::Said {
                reply,
                item: None,
                content_index: None,
                text: said.into_owned(),
                done: false,
            })?;
        }
        if content.generation_complete.0 || content.turn_complete.0 || content.interrupted.0 {
            tracing::info!(
                target: "live_provider_boundary",
                live_provider_boundary = true,
                call_count = 0usize,
                generation_complete = content.generation_complete.0,
                turn_complete = content.turn_complete.0,
                interrupted = content.interrupted.0,
                "live provider boundary"
            );
        }
        // The provider heard the person over its reply and stopped it.
        if content.interrupted.0 {
            out.emit(LiveEvent::PersonStarted { item: None })?;
            self.end(true, out)?;
        }
        if content.turn_complete.0 {
            self.end(false, out)?;
        }
        Ok(ControlFlow::Continue(()))
    }

    fn ask(
        &mut self,
        now: Duration,
        input: LiveInput,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Turn {
        // When pre-roll buffering is enabled, accept microphone audio before
        // `setupComplete` and retain the newest `pre_roll_cap` bytes until ready.
        if !self.ready
            && self.pre_roll_cap > 0
            && let LiveInput::Media(LiveMedia::Audio(samples)) = input
        {
            if let Err(err) = self.buffer_pre_roll(&samples) {
                out.emit(LiveEvent::Error(err))?;
            }
            return Ok(ControlFlow::Continue(()));
        }
        if !admitted(AudioRoute::Events, self.ready, &input, out)? {
            return Ok(ControlFlow::Continue(()));
        }
        match input {
            LiveInput::Media(LiveMedia::Audio(samples)) => {
                let frame = encode_audio_frame(
                    r#"{"realtimeInput":{"audio":{"data":""#,
                    &samples,
                    r#"","mimeType":"audio/pcm;rate=16000"}}}"#,
                );
                send_mic_frame(out, now, frame)?;
            }
            // A socket has no track: the frame was refused; activity marks are unused here.
            LiveInput::Media(LiveMedia::Track(_) | LiveMedia::Activity(_)) => {}
            // After the audio before it, on its lane.
            LiveInput::Media(LiveMedia::EndOfSpeech) => {
                out.send(
                    LiveLane::Audio,
                    r#"{"realtimeInput":{"audioStreamEnd":true}}"#.to_owned(),
                )?;
            }
            LiveInput::Control(_, LiveControl::Text(said)) => {
                send_typed(
                    out,
                    &ClientContentFrame {
                        client_content: ClientContent {
                            turns: [ClientTurn {
                                role: "user",
                                parts: [ClientTextPart { text: &said }],
                            }],
                            turn_complete: true,
                        },
                    },
                )?;
            }
            // The provider takes no cut: the rest of the reply is held back here.
            LiveInput::Control(command, LiveControl::Cut { reply, played }) => {
                match self.replies.cut(reply, played) {
                    Ok(Some(_)) => {
                        self.replies.cut_calls(reply, out)?;
                        out.emit(LiveEvent::NotTruncated { reply })?;
                    }
                    Ok(None) => {}
                    Err(unknown) => out.emit(LiveEvent::Refused {
                        command,
                        error: unknown,
                    })?,
                }
            }
            LiveInput::Control(
                command,
                LiveControl::ToolResult {
                    reply,
                    call,
                    output,
                },
            ) => {
                match self.replies.name(reply, &call) {
                    Ok(name) => {
                        // The provider takes an object: pass valid JSON objects through
                        // directly as raw JSON without DOM parsing; wrap anything else.
                        let trimmed = output.trim();
                        if trimmed.starts_with('{')
                            && let Ok(raw) = serde_json::from_str::<&RawValue>(trimmed)
                        {
                            send_typed(
                                out,
                                &ToolResponseFrame {
                                    tool_response: ToolResponseBody {
                                        function_responses: [FunctionResponse {
                                            id: &call,
                                            name,
                                            response: raw,
                                        }],
                                    },
                                },
                            )?;
                        } else {
                            send_typed(
                                out,
                                &ToolResponseFrame {
                                    tool_response: ToolResponseBody {
                                        function_responses: [FunctionResponse {
                                            id: &call,
                                            name,
                                            response: OutputObject { output: &output },
                                        }],
                                    },
                                },
                            )?;
                        }
                        self.replies.queued(&call, out)?;
                    }
                    Err(unknown) => out.emit(LiveEvent::Refused {
                        command,
                        error: unknown,
                    })?,
                }
            }
            LiveInput::Control(_, LiveControl::Native(never)) => match never {},
            LiveInput::Control(_, LiveControl::Close) => {
                self.replies.close_calls(CallClosed::LocalClose, out)?;
                out.close(None);
            }
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
