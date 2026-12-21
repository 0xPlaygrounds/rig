//! Gemini Live as a live voice machine. [`GeminiLive`] speaks the
//! bidirectional `BidiGenerateContent` messages on one WebSocket. The
//! provider detects turns by default. If `LiveSetup::extra` sets
//! `realtimeInputConfig.automaticActivityDetection.disabled` to `true`, send
//! [`Activity::Started`] and [`Activity::Ended`] around each stretch of audio
//! after [`LiveEvent::Ready`] instead of sending [`LiveMedia::EndOfSpeech`].
//! The provider takes no cut from the client,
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

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};

use super::GeminiConfig;
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{NoBody, Request};
use crate::live::{
    Activity, AudioFormat, CallClosed, Caller, CommandId, CommandIds, CutSupport, ErrorClass,
    HistoryItem, InlineList, LiveCapabilities, LiveControl, LiveError, LiveEvent, LiveInput,
    LiveLane, LiveLimits, LiveMachine, LiveMedia, LiveOptions, LiveSetup, LiveSocket, OptBool,
    OptObj, OptStr, OptU64, RawFrame, Replies, ReplyStatus, SetupError, Stop, Voice, VoiceId,
    decode, encode_audio_frame, merged, parse_object, readable, send, send_mic_frame, text,
    validate_extra_object, validate_tools,
};
#[cfg(test)]
use crate::live::{ReplyEndReason, encode};
use crate::providers::internal::{object, set_fields};
use crate::session::{Input, Machine, Tx};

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
    /// The provider's `usageMetadata` for this response. Unlike [`LiveEvent::Usage`],
    /// these are not cumulative: the prompt can shrink after context compression.
    Usage {
        /// Prompt tokens, including any cached content.
        prompt_tokens: Option<u64>,
        /// Prompt tokens read from the cache.
        cached_tokens: Option<u64>,
        /// Tokens in the response.
        response_tokens: Option<u64>,
        /// Tokens spent reasoning.
        thought_tokens: Option<u64>,
        /// Total as reported, never inferred from the other fields.
        total_tokens: Option<u64>,
    },
    /// Text of the model's turn, in its order with the turn's audio. Reported
    /// with [`GeminiLive::with_turn_events`].
    Text {
        /// The text.
        text: String,
        /// Whether the provider marked it as reasoning, not as the answer.
        thought: bool,
    },
    /// The provider finished one transcript of the person's speech. Reported
    /// with [`GeminiLive::with_turn_events`].
    HeardFinished,
    /// The provider finished one transcript of its own speech. Reported with
    /// [`GeminiLive::with_turn_events`].
    SaidFinished,
    /// The model generated the last of this turn. More of it may still play.
    /// Reported with [`GeminiLive::with_turn_events`].
    GenerationComplete,
    /// The model ended its turn, also one in which it said nothing and so
    /// began no reply. Reported with [`GeminiLive::with_turn_events`], before
    /// the reply ends.
    TurnComplete {
        /// Why, in the provider's word, where it said.
        reason: Option<String>,
        /// The model ended the turn on purpose, for the person to speak.
        waiting_for_input: bool,
        /// Whether the model will go on unasked, in the provider's word.
        interaction_status: Option<String>,
    },
    /// The provider warned that the live connection will soon close (`goAway`).
    GoAway {
        /// Remaining time reported before disconnect, when provided.
        time_left: Option<Duration>,
    },
}

/// Gemini Live–specific commands sent via
/// [`LinkSession::native`](crate::session::LinkSession::native) or
/// [`LiveControl::Native`].
#[derive(Clone, Debug, PartialEq)]
pub enum GeminiLiveControl {
    /// Answer several calls in one message, so the model goes on once for all
    /// of them. Either every result is sent or, when one names no waiting
    /// call or names it twice, none is.
    ToolResults(Vec<GeminiToolResult>),
    /// Add turns to the conversation without asking for a reply. Needs
    /// [`GeminiLive::with_client_history`].
    Append(Vec<HistoryItem>),
}

/// The call a [`GeminiToolResult`] answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeminiCall {
    /// One this connection announced and still waits for.
    Waiting {
        /// The reply that made it.
        reply: u64,
        /// The call, as [`LiveEvent::ToolCall`] named it.
        call: String,
    },
    /// One made on a connection this session resumed, by the tool's name. It
    /// goes without an id, because this connection issued none.
    Resumed(String),
}

/// One result of a [`GeminiLiveControl::ToolResults`] batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeminiToolResult {
    /// The call it answers.
    pub call: GeminiCall,
    /// Its output: a JSON object as it is, anything else as text.
    pub output: String,
    /// When the model should use it. Not every model takes one.
    pub scheduling: Option<FunctionResponseScheduling>,
}

/// The path of the live endpoint, under the base URL.
const PATH: &str = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

impl GeminiConfig {
    /// The handshake request of a Gemini Live WebSocket, with the key in its
    /// header. The model is named in the session's setup.
    pub fn live_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        let request = self.live_handshake()?;
        let key = self.api_key.expose();
        let request =
            crate::providers::internal::credential_header(request, Self::API_KEY_HEADER, key);
        Ok(request.body(NoBody)?)
    }

    /// The handshake request of a Gemini Live WebSocket without an API key
    /// header, intended for transports wrapped in [`crate::driver::Signed`]
    /// with an [`crate::driver::HttpCredentialSource`] (such as Google ADC).
    pub fn live_socket_unsigned(&self) -> Result<Request<NoBody>, EncodeError> {
        Ok(self.live_handshake()?.body(NoBody)?)
    }

    fn live_handshake(&self) -> Result<http::request::Builder, EncodeError> {
        let url =
            crate::ws_client::websocket_url(&self.base_url, PATH).map_err(EncodeError::request)?;
        Ok(Request::builder().method(http::Method::GET).uri(url))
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

/// Only an unaccepted setup can have a one-shot fallback.
enum SetupPhase {
    Initial(Option<LiveSetup>),
    Awaiting(Option<LiveSetup>),
    Accepted,
}

impl SetupPhase {
    fn pending_recovery(&self) -> Option<&LiveSetup> {
        match self {
            Self::Initial(recovery) | Self::Awaiting(recovery) => recovery.as_ref(),
            Self::Accepted => None,
        }
    }
}

/// The Gemini Live machine.
pub struct GeminiLive {
    setup: LiveSetup,
    phase: SetupPhase,
    options: LiveOptions,
    ids: CommandIds,
    resumption: bool,
    invalidate_on_gap: bool,
    client_history: bool,
    keep_calls: bool,
    unnamed_calls: bool,
    turn_events: bool,
    /// Keys this side gave to waiting calls that came without an id.
    unnamed: Vec<String>,
    unnamed_count: u64,
    resume: Option<String>,
    last_resumption_handle: Option<String>,
    context_compression: Option<ContextWindowCompression>,
    pre_roll_cap: usize,
    pre_roll_buf: VecDeque<u8>,
    silent_timeout: Option<Duration>,
    last_activity: Option<Duration>,
    /// The model the setup named on the wire, once it was sent.
    model: String,
    replies: Replies,
}

impl GeminiLive {
    /// A machine that sets its session up with `setup` when the link opens.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self {
            setup,
            phase: SetupPhase::Initial(None),
            options: LiveOptions::default(),
            ids: CommandIds::new("gm"),
            resumption: false,
            invalidate_on_gap: false,
            client_history: false,
            keep_calls: false,
            unnamed_calls: false,
            turn_events: false,
            unnamed: Vec::new(),
            unnamed_count: 0,
            resume: None,
            last_resumption_handle: None,
            context_compression: None,
            pre_roll_cap: 0,
            pre_roll_buf: VecDeque::new(),
            silent_timeout: None,
            last_activity: None,
            model: String::new(),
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
            "ws" | "http" => "ws",
            "wss" | "https" => "wss",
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
        if let SetupPhase::Initial(slot) = &mut self.phase {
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

    /// Discard both configured and observed handles on an explicit non-resumable
    /// update after setup. Until a new checkpoint arrives, `for_reconnect` would
    /// start fresh. Check `resumption_handle` first if replay is not safe.
    #[must_use]
    pub fn invalidate_on_gap(mut self) -> Self {
        self.invalidate_on_gap = true;
        self
    }

    /// Declare that history can come from this side after setup, which
    /// [`GeminiLiveControl::Append`] needs. A setup that starts with history
    /// declares it by itself.
    #[must_use]
    pub fn with_client_history(mut self) -> Self {
        self.client_history = true;
        self
    }

    /// Take results for a call after its turn completed or was interrupted.
    ///
    /// Gemini often completes the turn right after a call and answers in the
    /// next one, once it has the result. By default the call ends with its
    /// turn and such a result is refused. With this, it waits until it is
    /// answered, the provider withdraws it or the session ends: answer every
    /// call, because replies with waiting calls are kept and their number is
    /// bounded.
    #[must_use]
    pub fn keep_calls_after_turn(mut self) -> Self {
        self.keep_calls = true;
        self
    }

    /// Announce a call that came without an id, under a key of this side, and
    /// send its answer without one. By default such a call is skipped as
    /// malformed, and a model that made it waits for an answer that never
    /// comes. Two of them cannot be told from one that was repeated.
    #[must_use]
    pub fn with_unnamed_calls(mut self) -> Self {
        self.unnamed_calls = true;
        self
    }

    /// Report model text and how each turn ended, as [`GeminiLiveEvent`]s, and
    /// a normal close as [`LiveEvent::Ended`]. Without this, a normal close
    /// and a link that ended with no close frame look the same.
    #[must_use]
    pub fn with_turn_events(mut self) -> Self {
        self.turn_events = true;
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
        &self.setup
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
        Self {
            phase: SetupPhase::Initial(self.phase.pending_recovery().cloned()),
            options: self.options.clone(),
            resumption: self.resumption,
            invalidate_on_gap: self.invalidate_on_gap,
            client_history: self.client_history,
            keep_calls: self.keep_calls,
            unnamed_calls: self.unnamed_calls,
            turn_events: self.turn_events,
            resume: self
                .resumption_handle()
                .or(self.configured_resume())
                .map(str::to_owned),
            context_compression: self.context_compression,
            pre_roll_cap: self.pre_roll_cap,
            silent_timeout: self.silent_timeout,
            ..Self::new(self.setup.clone())
        }
    }

    fn manual_activity(&self) -> bool {
        self.setup
            .extra
            .as_ref()
            .and_then(|extra| {
                extra.pointer("/realtimeInputConfig/automaticActivityDetection/disabled")
            })
            .and_then(Value::as_bool)
            == Some(true)
    }

    fn ready(&self) -> bool {
        matches!(self.phase, SetupPhase::Accepted)
    }

    /// How many chunks of audio came for a reply after it was cut.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }
}

fn mic_frame(samples: &[u8]) -> String {
    encode_audio_frame(
        r#"{"realtimeInput":{"audio":{"data":""#,
        samples,
        r#"","mimeType":"audio/pcm;rate=16000"}}}"#,
    )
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

impl GeminiLive {
    /// Only a setup refusal sends a second setup, using the still-pending fallback.
    fn send_setup(
        &mut self,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<(), ProviderError> {
        let setup = match &self.phase {
            SetupPhase::Awaiting(Some(fallback)) => fallback,
            _ => &self.setup,
        };
        let speech = setup
            .voice
            .as_ref()
            .and_then(VoiceId::as_named)
            .map(|voice| json!({"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}));
        let generation = set_fields([
            ("responseModalities", Some(json!(["AUDIO"]))),
            ("speechConfig", speech),
        ]);
        let tools = (!setup.tools.is_empty()).then(|| {
            let declared: Vec<_> = setup
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "name": &*tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    })
                })
                .collect();
            Value::Array(vec![object! { "functionDeclarations": declared }])
        });
        let session = match self.resume.as_deref() {
            Some(handle) => Some(object! { "handle": handle }),
            None if self.resumption => Some(json!({})),
            None => None,
        };
        let history = (self.client_history || self.resume.is_none() && !setup.history.is_empty())
            .then(|| json!({"initialHistoryInClientContent": true}));
        let compression = self.context_compression.map(|c| {
            object! {
                "triggerTokens": c.trigger_tokens.to_string(),
                "slidingWindow": object! { "targetTokens": c.target_tokens.to_string() },
            }
        });
        let message = Value::Object(set_fields([
            (
                "model",
                Some(Value::String(format_gemini_model_name(&setup.model))),
            ),
            ("generationConfig", Some(Value::Object(generation))),
            (
                "systemInstruction",
                Some(json!({"parts": [{"text": setup.instructions}]})),
            ),
            ("inputAudioTranscription", Some(json!({}))),
            ("outputAudioTranscription", Some(json!({}))),
            ("tools", tools),
            ("sessionResumption", session),
            ("historyConfig", history),
            ("contextWindowCompression", compression),
        ]));
        let frame = object! {"setup": merged(message, setup.extra.clone())};
        text(&frame, "/setup/model").clone_into(&mut self.model);
        send(out, frame)
    }
}

/// Group startup `HistoryItem`s into Gemini `clientContent.turns`, merging
/// adjacent same-role items into a single turn while preserving tool calls
/// (`functionCall`) and tool results (`functionResponse`).
fn encode_initial_history_turns<'a>(history: &'a [HistoryItem]) -> Vec<ClientTurn<'a>> {
    let mut turns: Vec<ClientTurn<'a>> = Vec::new();
    let mut push = |role: &'a str, part: ClientPart<'a>| match turns.last_mut() {
        Some(last) if last.role == role => last.parts.to_mut().push(part),
        _ => turns.push(ClientTurn {
            role,
            parts: Cow::Owned(vec![part]),
        }),
    };
    for item in history {
        match item {
            // Rejected by preflight; never attribute application context to a person.
            HistoryItem::Developer(_) => {}
            HistoryItem::Person(text) => push("user", ClientPart::Text(text)),
            HistoryItem::Assistant(text) => push("model", ClientPart::Text(text)),
            HistoryItem::ToolCall {
                id,
                name,
                arguments,
            } => {
                let args = if arguments.is_object() {
                    Cow::Borrowed(arguments)
                } else {
                    Cow::Owned(json!({}))
                };
                push("model", ClientPart::FunctionCall { id, name, args });
            }
            HistoryItem::ToolResult { id, name, output } => {
                let response = if output.is_object() {
                    ToolOutput::Value(output)
                } else {
                    ToolOutput::Wrapped { output }
                };
                push(
                    "user",
                    ClientPart::FunctionResponse(FunctionResponse {
                        id: Some(id.as_str()),
                        name,
                        response,
                        scheduling: None,
                    }),
                );
            }
            HistoryItem::Backend(value) => {
                if let Some((role, parts)) = history_parts(value) {
                    for part in parts {
                        push(role, ClientPart::Backend(part));
                    }
                }
            }
        }
    }
    turns
}

fn history_parts(value: &Value) -> Option<(&str, &[Value])> {
    Some((
        value.get("role")?.as_str()?,
        value.get("parts")?.as_array()?,
    ))
}

/// Parse a Google protobuf JSON duration (for example `"30s"`, `"1.5s"`,
/// `"0.250s"`) into a [`Duration`] without panicking, enforcing the protobuf
/// maximum seconds bound (`315_576_000_000`).
fn parse_proto_duration(raw: &str) -> Option<Duration> {
    const MAX_PROTO_SECONDS: u64 = 315_576_000_000;
    let body = raw.trim().strip_suffix('s')?;
    let (seconds, fraction) = body.split_once('.').unwrap_or((body, ""));
    if seconds.starts_with('+') || fraction.len() > 9 {
        return None;
    }
    let secs: u64 = seconds.parse().ok()?;
    if secs > MAX_PROTO_SECONDS {
        return None;
    }
    let nanos = match fraction {
        "" => 0,
        digits if digits.starts_with('+') => return None,
        digits => digits.parse::<u32>().ok()? * 10u32.pow(9 - digits.len() as u32),
    };
    Some(Duration::new(secs, nanos))
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct GeminiFrame<'a> {
    setup_complete: OptObj<GeminiSetupComplete<'a>>,
    #[serde(borrow)]
    tool_call: OptObj<GeminiToolCall<'a>>,
    tool_call_cancellation: OptObj<GeminiToolCancel<'a>>,
    server_content: OptObj<GeminiServerContent<'a>>,
    usage_metadata: OptObj<GeminiUsage>,
    session_resumption_update: OptObj<GeminiResumptionUpdate<'a>>,
    go_away: OptObj<GeminiGoAway<'a>>,
    error: OptObj<GeminiError<'a>>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct GeminiSetupComplete<'a> {
    #[serde(borrow)]
    session_id: OptStr<'a>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct GeminiUsage {
    prompt_token_count: OptU64,
    cached_content_token_count: OptU64,
    response_token_count: OptU64,
    thoughts_token_count: OptU64,
    total_token_count: OptU64,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct GeminiResumptionUpdate<'a> {
    #[serde(borrow)]
    new_handle: OptStr<'a>,
    resumable: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiGoAway<'a> {
    #[serde(default, borrow)]
    time_left: OptStr<'a>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct GeminiError<'a> {
    code: Option<i64>,
    #[serde(borrow)]
    status: OptStr<'a>,
    message: OptStr<'a>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiToolCall<'a> {
    #[serde(default, borrow)]
    function_calls: InlineList<GeminiFunctionCall<'a>>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct GeminiFunctionCall<'a> {
    #[serde(borrow)]
    id: OptStr<'a>,
    name: OptStr<'a>,
    args: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct GeminiToolCancel<'a> {
    #[serde(default, borrow)]
    ids: InlineList<OptStr<'a>>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct GeminiServerContent<'a> {
    #[serde(borrow)]
    input_transcription: OptObj<GeminiTranscription<'a>>,
    output_transcription: OptObj<GeminiTranscription<'a>>,
    model_turn: OptObj<GeminiModelTurn<'a>>,
    interrupted: OptBool,
    generation_complete: OptBool,
    turn_complete: OptBool,
    turn_complete_reason: OptStr<'a>,
    waiting_for_input: OptBool,
    interaction_status: OptStr<'a>,
}

#[derive(Deserialize)]
struct GeminiTranscription<'a> {
    #[serde(default, borrow)]
    text: OptStr<'a>,
    #[serde(default)]
    finished: OptBool,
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
    #[serde(default)]
    text: OptStr<'a>,
    #[serde(default)]
    thought: OptBool,
}

#[derive(Deserialize)]
struct GeminiInlineData<'a> {
    #[serde(default, borrow)]
    data: OptStr<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase")]
enum ClientFrame<'a> {
    ClientContent {
        turns: &'a [ClientTurn<'a>],
        turn_complete: bool,
    },
    ToolResponse(ToolResponse<Vec<FunctionResponse<ToolOutput<'a>, &'a str>>>),
}

#[derive(Serialize)]
struct ClientTurn<'a> {
    role: &'a str,
    parts: Cow<'a, [ClientPart<'a>]>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
enum ClientPart<'a> {
    Text(&'a str),
    FunctionCall {
        id: &'a str,
        name: &'a str,
        args: Cow<'a, Value>,
    },
    FunctionResponse(FunctionResponse<ToolOutput<'a>, &'a str>),
    #[serde(untagged)]
    Backend(&'a Value),
}

/// When the provider should use a function result. Absence uses the provider default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FunctionResponseScheduling {
    /// Update context without generating a reply.
    Silent,
    /// Respond after current generation finishes.
    WhenIdle,
    /// Interrupt current generation to respond.
    Interrupt,
}

/// One result on the Gemini wire. Keep local correlation keys off the wire.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionResponse<T, S = String> {
    /// The original provider id, absent when the provider issued none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<S>,
    /// Function name from the call.
    pub name: S,
    /// A JSON object carrying the result.
    pub response: T,
    /// Optional provider scheduling directive.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<FunctionResponseScheduling>,
}

/// An ordered batch of Gemini function responses, borrowed or owned.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResponse<R> {
    /// The function responses in application order.
    pub function_responses: R,
}

#[derive(Clone, Serialize)]
#[serde(untagged)]
enum ToolOutput<'a> {
    Value(&'a Value),
    Wrapped { output: &'a Value },
    Object(&'a RawValue),
    Text { output: &'a str },
}

impl<'a> ToolOutput<'a> {
    /// Preserve JSON objects verbatim. Wrap any other output as a string.
    fn of(output: &'a str) -> Self {
        let trimmed = output.trim();
        if trimmed.starts_with('{')
            && let Ok(raw) = serde_json::from_str::<&RawValue>(trimmed)
        {
            Self::Object(raw)
        } else {
            Self::Text { output }
        }
    }
}

impl LiveMachine for GeminiLive {
    type NativeControl = GeminiLiveControl;
    type NativeEvent = GeminiLiveEvent;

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
        validate_gemini_live_setup(&self.setup)?;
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

    fn is_audio_wire_frame(obj: &serde_json::Map<String, Value>) -> bool {
        use crate::json_utils::Lenient;
        if let Some(input) = obj.get("realtimeInput")
            && ["audio", "mediaChunks", "media_chunks"]
                .iter()
                .any(|&key| input.get(key).is_some())
        {
            return true;
        }
        obj.get("serverContent")
            .and_then(|content| content.get("modelTurn"))
            .is_some_and(|turn| {
                turn.arr("parts").iter().any(|part| {
                    part.get("inlineData").is_some() || part.get("inline_data").is_some()
                })
            })
    }

    fn is_startup_wire_frame(obj: &serde_json::Map<String, Value>) -> bool {
        obj.contains_key("setup")
    }
}

fn validate_gemini_live_setup(setup: &LiveSetup) -> Result<(), SetupError> {
    let invalid = |field, value: &str, reason| Err(SetupError::new(field, value, reason));
    let trimmed = setup.model.trim();
    let model_ok = if let Some(rest) = trimmed.strip_prefix("projects/") {
        rest.rsplit_once("/models/")
            .is_some_and(|(prefix, name)| !prefix.is_empty() && !name.is_empty())
    } else {
        let bare = trimmed.strip_prefix("models/").unwrap_or(trimmed);
        !bare.is_empty()
    };
    if !model_ok {
        return invalid("model", &setup.model, "model must not be empty");
    }
    if let Some(language) = &setup.input_language {
        return invalid(
            "input_language",
            language.as_str(),
            "Gemini Live sets no input transcription language at startup",
        );
    }
    setup.validate_named_voice("Gemini Live")?;
    validate_tools(&setup.tools, "tools", true)?;
    for item in &setup.history {
        if matches!(item, HistoryItem::Developer(_)) {
            return invalid(
                "history",
                "developer",
                "Gemini Live has no developer history role",
            );
        }
        item.validate_tool()?;
        if let HistoryItem::Backend(value) = item
            && !history_parts(value)
                .is_some_and(|(role, parts)| matches!(role, "user" | "model") && !parts.is_empty())
        {
            return invalid(
                "history",
                "backend",
                "Gemini Live backend history item must be an object with `role` (`user`/`model`) and non-empty `parts`",
            );
        }
    }
    if let Some(extra) = validate_extra_object(&setup.extra, "extra")? {
        for reserved in [
            "sessionResumption",
            "historyConfig",
            "contextWindowCompression",
        ] {
            if extra.contains_key(reserved) {
                return invalid(
                    "extra",
                    reserved,
                    "use the typed GeminiLive / LiveSetup option instead of setting this field in `extra`",
                );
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
    type Command = LiveInput<GeminiLiveControl>;
    type Event = LiveEvent<GeminiLiveEvent>;

    fn step(
        &mut self,
        now: Duration,
        input: Input<LiveInput<GeminiLiveControl>, LiveSocket>,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        let turn = self.advance(now, input, out);
        self.replies.finish_turn(turn, out)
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
    // In-band refusals retry immediately. On a refusal close, promote the same
    // one-shot fallback for reconnect without writing to the closed link.
    fn recover(
        &mut self,
        out: Option<&mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>>,
    ) -> Result<bool, ProviderError> {
        if !matches!(self.phase, SetupPhase::Awaiting(Some(_))) {
            return Ok(false);
        }
        self.resume = None;
        self.last_resumption_handle = None;
        if let Some(out) = out {
            self.send_setup(out)?;
        }
        if let SetupPhase::Awaiting(Some(fallback)) = &mut self.phase {
            self.setup = std::mem::take(fallback);
            self.phase = SetupPhase::Awaiting(None);
        }
        Ok(true)
    }

    fn advance(
        &mut self,
        now: Duration,
        input: Input<LiveInput<GeminiLiveControl>, LiveSocket>,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        let frame = match input {
            Input::Frame(_, frame) => {
                self.last_activity = Some(now);
                frame
            }
            Input::Opened(_) => {
                self.last_activity = Some(now);
                if matches!(self.phase, SetupPhase::Initial(_)) {
                    self.validate_setup()
                        .map_err(|err| ProviderError::request(err.to_string()))?;
                    self.send_setup(out)?;
                    if let SetupPhase::Initial(recovery) = &mut self.phase {
                        self.phase = SetupPhase::Awaiting(recovery.take());
                    }
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Command(LiveInput::Media(LiveMedia::Audio(samples)))
                if !self.ready() && self.pre_roll_cap > 0 =>
            {
                if samples.len().is_multiple_of(2) {
                    AudioFormat::PCM_16K.enqueue_bounded(
                        &mut self.pre_roll_buf,
                        &samples,
                        self.pre_roll_cap,
                    );
                } else {
                    let error = SetupError::new(
                        "audio",
                        format!("{} bytes", samples.len()),
                        "PCM16 pre-roll audio chunk must have an even byte length",
                    );
                    out.emit(LiveEvent::Error(LiveError::Invalid(error)))?;
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Command(command) => {
                return command.apply(self.ready(), out, |input, out| self.ask(now, input, out));
            }
            Input::Closed(close) => {
                if matches!(close.as_ref().map(|c| c.code), Some(1003 | 1007 | 1008)) {
                    self.recover(None)?;
                }
                if self.turn_events
                    && let Some(close) = close.as_ref().filter(|close| close.code == 1000)
                {
                    let why = LiveError::from_close(Some(close));
                    self.replies.close_calls(CallClosed::Session(why), out)?;
                    out.emit(LiveEvent::Ended(close.reason.clone()))?;
                }
                return self.replies.link_end(Ok(close), out);
            }
            Input::Failed(error) => return self.replies.link_end(Err(error), out),
            Input::Tick => {
                if let Some(limit) = self.silent_timeout
                    && Machine::deadline(self).is_some_and(|at| now >= at)
                {
                    let timeout_err = LiveError::abnormal("silent timeout");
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
        let event = parse_object::<GeminiFrame<'_>>(&frame);
        let Some(Some(event)) = readable(&self.options, frame.len(), event, out)? else {
            return Ok(ControlFlow::Continue(()));
        };
        let mut recognized = false;

        if let Some(err) = event.error.0 {
            let status = err.status.as_option().filter(|s| !s.is_empty());
            let refusal = match status {
                Some(s) => matches!(
                    s,
                    "INVALID_ARGUMENT" | "FAILED_PRECONDITION" | "UNIMPLEMENTED"
                ),
                None => matches!(err.code, Some(3 | 9 | 12 | 400 | 422)),
            };
            if refusal && self.recover(Some(out))? {
                return Ok(ControlFlow::Continue(()));
            }
            let code = status
                .map(str::to_owned)
                .or_else(|| err.code.map(|c| c.to_string()));
            let message = err.message.into_owned();
            let class = if !self.ready() {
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

        if let Some(complete) = event.setup_complete.0 {
            recognized = true;
            if !self.ready() {
                self.phase = SetupPhase::Accepted;
                let history_turns = self
                    .resume
                    .is_none()
                    .then(|| encode_initial_history_turns(&self.setup.history))
                    .filter(|turns| !turns.is_empty());
                if let Some(turns) = history_turns {
                    send(
                        out,
                        ClientFrame::ClientContent {
                            turns: &turns,
                            turn_complete: false,
                        },
                    )?;
                }
                if !self.pre_roll_buf.is_empty() {
                    let frame = mic_frame(self.pre_roll_buf.make_contiguous());
                    self.pre_roll_buf.clear();
                    send_mic_frame(out, now, frame)?;
                }
                let session = complete.session_id.0.filter(|id| !id.is_empty());
                let model = std::mem::take(&mut self.model);
                out.emit(LiveEvent::ready(session.map(Cow::into_owned), model))?;
            }
        }

        if let Some(update) = event.session_resumption_update.0 {
            recognized = true;
            // Ignore resumption updates before setup acceptance so a refused
            // initial setup can never poison a recovered session's handle.
            if self.ready() && self.invalidate_on_gap && update.resumable == Some(false) {
                self.last_resumption_handle = None;
                self.resume = None;
            } else if self.ready()
                && update.resumable != Some(false)
                && let Some(handle) = update.new_handle.0.filter(|h| !h.is_empty())
            {
                let handle = handle.into_owned();
                self.last_resumption_handle = Some(handle.clone());
                out.emit(LiveEvent::Native(GeminiLiveEvent::Resumable { handle }))?;
            }
        }

        if let Some(usage) = event.usage_metadata.0 {
            recognized = true;
            out.emit(LiveEvent::Native(GeminiLiveEvent::Usage {
                prompt_tokens: usage.prompt_token_count.0,
                cached_tokens: usage.cached_content_token_count.0,
                response_tokens: usage.response_token_count.0,
                thought_tokens: usage.thoughts_token_count.0,
                total_tokens: usage.total_token_count.0,
            }))?;
        }

        if let Some(go_away) = event.go_away.0 {
            recognized = true;
            let time_left = go_away.time_left.as_option().and_then(parse_proto_duration);
            out.emit(LiveEvent::Native(GeminiLiveEvent::GoAway { time_left }))?;
        }

        if let Some(tool_call) = event.tool_call.0 {
            recognized = true;
            // Skip repeats and calls that name no tool before opening a reply
            // or mutating `Replies`: neither can be answered.
            let capacity = self.replies.remaining_call_capacity();
            self.unnamed.retain(|key| self.replies.made(key));
            let mut candidates: Vec<(Cow<'_, str>, _, _)> = Vec::new();
            for call in tool_call.function_calls.as_slice() {
                let (id, name) = (call.id.as_str(), call.name.as_str());
                if name.is_empty()
                    || id.is_empty() && !self.unnamed_calls
                    || self.replies.made(id)
                    || !id.is_empty() && candidates.iter().any(|(seen, _, _)| *seen == id)
                {
                    continue;
                }
                if candidates.len() == capacity {
                    return Err(ProviderError::Response(
                        "too many tool calls in one reply".to_owned(),
                    ));
                }
                let id = match id {
                    "" => Cow::Owned(self.name_call()),
                    id => Cow::Borrowed(id),
                };
                candidates.push((id, name, call.args.map_or("", RawValue::get)));
            }
            if !candidates.is_empty() {
                let reply = self.replies.current(out)?;
                let mut admitted: Vec<LiveEvent<GeminiLiveEvent>> =
                    Vec::with_capacity(candidates.len());
                for (id, name, arguments) in candidates {
                    if let Some(ev) = self.replies.announce(
                        reply,
                        &id,
                        Caller::Client(name),
                        arguments.to_owned(),
                    )? {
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
            for id in cancel.ids.as_slice().iter().filter_map(OptStr::as_option) {
                self.replies.cancel(id, CallClosed::Withdrawn, out)?;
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
        if let Some(heard) = content.input_transcription.0 {
            if let Some(text) = heard.text.0 {
                out.emit(LiveEvent::heard_delta(text.into_owned()))?;
            }
            if heard.finished.0 {
                self.turn_event(GeminiLiveEvent::HeardFinished, out)?;
            }
        }
        if let Some(turn) = content.model_turn.0 {
            for part in turn.parts.as_slice().iter().filter_map(|p| p.0.as_ref()) {
                if let Some(data) = part.inline_data.0.as_ref().and_then(|d| d.data.as_option())
                    && let Some(data) = readable(&self.options, frame.len(), decode(data), out)?
                {
                    let reply = self.replies.current(out)?;
                    if let Some(chunk) = self.replies.audio(Some(reply), None, data) {
                        out.emit(LiveEvent::Audio(chunk))?;
                    }
                }
                if let Some(text) = part.text.as_option().filter(|text| !text.is_empty()) {
                    let (text, thought) = (text.to_owned(), part.thought.0);
                    self.turn_event(GeminiLiveEvent::Text { text, thought }, out)?;
                }
            }
        }
        if let Some(said) = content.output_transcription.0 {
            if let Some(text) = said.text.0 {
                let reply = self.replies.current(out)?;
                out.emit(LiveEvent::said_delta(reply, text.into_owned()))?;
            }
            if said.finished.0 {
                self.turn_event(GeminiLiveEvent::SaidFinished, out)?;
            }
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
        }
        if content.generation_complete.0 {
            self.turn_event(GeminiLiveEvent::GenerationComplete, out)?;
        }
        if content.turn_complete.0 {
            let word = |word: OptStr<'_>| word.0.filter(|w| !w.is_empty()).map(Cow::into_owned);
            let complete = GeminiLiveEvent::TurnComplete {
                reason: word(content.turn_complete_reason),
                waiting_for_input: content.waiting_for_input.0,
                interaction_status: word(content.interaction_status),
            };
            self.turn_event(complete, out)?;
        }
        if (content.interrupted.0 || content.turn_complete.0)
            && let Some(reply) = self.replies.open()
        {
            let status = if content.interrupted.0 {
                ReplyStatus::Cut
            } else {
                ReplyStatus::Completed
            };
            self.replies
                .provider_end(reply, status, !self.keep_calls, out)?;
        }
        Ok(ControlFlow::Continue(()))
    }

    fn turn_event(
        &self,
        event: GeminiLiveEvent,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<(), ProviderError> {
        match self.turn_events {
            true => out.emit(LiveEvent::Native(event)),
            false => Ok(()),
        }
    }

    /// A key for a call the provider sent without an id. No tracked call has it.
    fn name_call(&mut self) -> String {
        loop {
            self.unnamed_count = self.unnamed_count.wrapping_add(1);
            let key = format!("unnamed-{}", self.unnamed_count);
            if !self.replies.made(&key) {
                self.unnamed.push(key.clone());
                return key;
            }
        }
    }

    /// Send `results` in one message, or refuse them all.
    fn answer(
        &mut self,
        results: &[GeminiToolResult],
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<(), Stop> {
        if results.is_empty() {
            return Err(LiveError::Unsupported("a batch of tool results needs one").into());
        }
        let mut calls = Vec::with_capacity(results.len());
        for (at, result) in results.iter().enumerate() {
            calls.push(match &result.call {
                GeminiCall::Resumed(name) => (None, name.clone()),
                GeminiCall::Waiting { reply, call } => {
                    let name = self.replies.name(*reply, call)?.to_owned();
                    if results.iter().take(at).any(|r| r.call == result.call) {
                        return Err(LiveError::UnknownCall(call.clone()).into());
                    }
                    (Some(call.as_str()), name)
                }
            });
        }
        let responses = results.iter().zip(&calls).map(|(result, (call, name))| {
            let id = call.filter(|call| !self.unnamed.iter().any(|key| key == call));
            FunctionResponse {
                id,
                name: name.as_str(),
                response: ToolOutput::of(&result.output),
                scheduling: result.scheduling,
            }
        });
        let function_responses = responses.collect();
        send(
            out,
            ClientFrame::ToolResponse(ToolResponse { function_responses }),
        )?;
        for call in calls.iter().filter_map(|(call, _)| *call) {
            self.replies.queued(call, out)?;
        }
        Ok(())
    }

    fn ask(
        &mut self,
        now: Duration,
        input: LiveInput<GeminiLiveControl>,
        out: &mut Tx<LiveSocket, LiveEvent<GeminiLiveEvent>>,
    ) -> Result<(), Stop> {
        match input {
            LiveInput::Media(LiveMedia::Audio(samples)) => {
                send_mic_frame(out, now, mic_frame(&samples))?;
            }
            // Speech boundaries must not overtake audio queued on a blocked socket.
            LiveInput::Media(LiveMedia::Activity(mark)) if self.manual_activity() => {
                let frame = match mark {
                    Activity::Started => r#"{"realtimeInput":{"activityStart":{}}}"#,
                    Activity::Ended | Activity::EndedAt(_) => {
                        r#"{"realtimeInput":{"activityEnd":{}}}"#
                    }
                    Activity::Lagging { .. } | Activity::Stopped => return Ok(()),
                };
                if !self.ready() {
                    return Err(LiveError::NotReady.into());
                }
                out.send(LiveLane::Audio, frame.to_owned())?;
            }
            LiveInput::Media(LiveMedia::Track(_) | LiveMedia::Activity(_)) => {}
            LiveInput::Media(LiveMedia::EndOfSpeech) if self.manual_activity() => {}
            LiveInput::Media(LiveMedia::EndOfSpeech) => {
                out.send(
                    LiveLane::Audio,
                    r#"{"realtimeInput":{"audioStreamEnd":true}}"#.to_owned(),
                )?;
            }
            LiveInput::Control(_, LiveControl::Text(said)) => {
                send(
                    out,
                    ClientFrame::ClientContent {
                        turns: &[ClientTurn {
                            role: "user",
                            parts: Cow::Borrowed(&[ClientPart::Text(&said)]),
                        }],
                        turn_complete: true,
                    },
                )?;
            }
            LiveInput::Control(_, LiveControl::Cut { reply, played }) => {
                self.replies.local_cut(reply, played, out)?
            }
            LiveInput::Control(
                _,
                LiveControl::ToolResult {
                    reply,
                    call,
                    output,
                },
            ) => {
                let result = GeminiToolResult {
                    call: GeminiCall::Waiting { reply, call },
                    output,
                    scheduling: None,
                };
                self.answer(&[result], out)?;
            }
            LiveInput::Control(_, LiveControl::Native(GeminiLiveControl::ToolResults(results))) => {
                self.answer(&results, out)?;
            }
            LiveInput::Control(_, LiveControl::Native(GeminiLiveControl::Append(history))) => {
                let history = LiveSetup {
                    model: self.setup.model.clone(),
                    history,
                    ..LiveSetup::default()
                };
                validate_gemini_live_setup(&history).map_err(LiveError::Invalid)?;
                let turns = encode_initial_history_turns(&history.history);
                if turns.is_empty() {
                    return Err(LiveError::Unsupported("history to append needs a turn").into());
                }
                let turn_complete = false;
                send(
                    out,
                    ClientFrame::ClientContent {
                        turns: &turns,
                        turn_complete,
                    },
                )?;
            }
            LiveInput::Control(_, LiveControl::Close) => self.replies.local_close(out)?,
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
