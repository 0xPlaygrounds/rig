//! GPT Live as a live voice machine. [`GptLive`] speaks the live-sessions
//! events over a WebSocket ([`GptLive::new`]) or over the data channel of a
//! session whose audio is on tracks ([`GptLive::for_call`]), where the
//! offer starts the session and the machine sends no start. The provider
//! owns the turns and the interruption: its audio is one continuous stream
//! with no reply ids, in its events or on its track, so the machine starts
//! a reply at the first sound, transcript or delegation after silence and
//! ends it after one second of silence, also a reply that never sounded.
//! Silence before a reply first sounds is no reply's audio and is not
//! counted as held back. On a track, silence is a frame with no sample
//! louder than 64. A client delegation is a tool call answered as
//! commentary: it belongs to the reply in progress, or begins one, which
//! says its answer if that comes before the silence ends it. It takes a
//! result after that end, unless the reply was cut before it. Text is taken
//! only by a session with a Responses backend: any other answers it with an
//! error event.
//!
//! The provider takes no cut. A call from the Responses backend outlives
//! a cut of the reply that announced it. The backend still waits for the
//! result, so the client must answer the call even after the cut. Such a
//! call stays tracked under its reply's number after that reply is no
//! longer kept, at most 256 of them at once. On the wire a result names
//! only the call id, so a backend call and a client delegation that wait
//! under one id fail the session. The same kind repeating an id is ignored.
//! At most 256 receipted standalone backend responses may be outstanding.
//! A new one beyond that limit fails the session rather than losing ownership.
//! A cut holds the reply's audio back until the
//! provider falls silent, sounds or speaks again after it heard the person,
//! or delegates, whichever comes first; the reply ends there and the next
//! begins. A close before the session is ready closes the link. After
//! that it is the provider's to confirm with its last event: with none in
//! ten seconds the session fails as a close that timed out.
//!
//! ```no_run
//! use rig_core::link::socket::Sockets;
//! use rig_core::live::LiveSetup;
//! use rig_core::providers::openai::{OpenAIConfig, gpt_live::GptLive};
//! use rig_core::session::LinkSession;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let config = OpenAIConfig::from_env()?;
//! let setup = LiveSetup { model: "gpt-live-1".into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
//! let session = LinkSession::open(GptLive::new(setup), &Sockets::new(backend), config.live_socket()?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::collections::{HashSet, VecDeque};
use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::time::Duration;

use serde_json::{Value, json};

use super::OpenAIConfig;
use super::realtime::parse_provider_error;
use crate::error::{EncodeError, LinkError, ProviderError};
use crate::http_client::{NoBody, Request};
#[cfg(test)]
use crate::live::encode;
use crate::live::{
    Answer, AudioFormat, AudioRoute, CallClosed, CommandId, CommandIds, CutSupport,
    DEFAULT_CLOSE_WAIT, ErrorClass, ErrorMatch, ErrorPolicy, InputTrack, InputTrackState,
    LiveCapabilities, LiveChannel, LiveControl, LiveError, LiveEvent, LiveExtension, LiveInput,
    LiveLane, LiveLimits, LiveMachine, LiveMedia, LiveOptions, LiveSetup, LiveSideband, LiveSocket,
    LiveWire, Offer, RawFrame, Receipt, Receipts, Replies, ReplyBoundary, ReplyEndReason,
    ReplyStatus, SetupError, SilenceLevel, TrackAt, TranscriptFilter, UtteranceTracker, Utterances,
    Voice, admitted, closed, contains_token, decode, encode_audio_frame, filter_fragment,
    parse_object, send, send_mic_frame_until, send_typed, text,
};
use crate::session::{Input, Machine, Turn, Tx};

mod types;
pub use types::{
    BackendEvent, ClientPermissions, ContextChannel, DecisionItem, DecisionItemPart,
    DecisionItemRole, DecisionSource, Delegation, DelegationTarget, GptLiveControl, GptLiveEvent,
    OutputTokens, Patch, Permissions, ResponsesBackend, SessionPatch, SessionSnapshot,
    TransportEvent,
};

/// Default audio format of a GPT Live WebSocket session: PCM at 24 kHz.
const DEFAULT_FORMAT: AudioFormat = AudioFormat::PCM_24K;

/// Maximum number of in-flight native Decisions delegations tracked at once.
const MAX_PENDING_DECISIONS: usize = 256;

/// Kind of in-flight receipted command, stored inside the bounded [`Receipts`]
/// table so eviction, timeout, refusal, and ack-kind matching stay unified.
#[derive(Clone, Debug, Eq, PartialEq)]
enum PendingKind {
    Text,
    Context,
    AddDecisionItem,
    RemoveDecisionItem(String),
    Mute(bool),
    Update,
    Describe,
    BackendItem,
    RunBackend,
}

/// An admitted control was refused or the session failed.
enum Stop {
    Refused(LiveError),
    Failed(ProviderError),
}

impl From<LiveError> for Stop {
    fn from(error: LiveError) -> Self {
        Self::Refused(error)
    }
}

impl From<ProviderError> for Stop {
    fn from(error: ProviderError) -> Self {
        Self::Failed(error)
    }
}

/// Validate a single GPT Live URL resource identifier (`session_id`, `call`).
pub(super) fn validate_live_segment(field: &'static str, value: &str) -> Result<(), EncodeError> {
    let valid = !value.is_empty()
        && value != "."
        && value != ".."
        && !value.contains("..")
        && value.bytes().all(|b| {
            b.is_ascii_graphic() && !matches!(b, b'/' | b'\\' | b'?' | b'#' | b'%' | b'&')
        });
    if valid {
        Ok(())
    } else {
        Err(EncodeError::request(format!(
            "invalid GPT Live {field} identifier"
        )))
    }
}

impl OpenAIConfig {
    /// The handshake request of a GPT Live WebSocket. The model is named in
    /// the session's setup.
    pub fn live_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        let url = crate::ws_client::websocket_url(&self.base_url, "live/sessions")
            .map_err(EncodeError::request)?;
        let request = Request::builder().method(http::Method::GET).uri(url);
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The handshake request of a GPT Live sideband WebSocket attached to an
    /// existing session (`GET /v1/live/sessions/{session_id}/attach`).
    ///
    /// # Errors
    /// Returns [`EncodeError`] when `session_id` is empty or contains invalid
    /// URI path characters.
    pub fn live_sideband(&self, session_id: &str) -> Result<Request<NoBody>, EncodeError> {
        validate_live_segment("session_id", session_id)?;
        let path = format!("live/sessions/{session_id}/attach");
        let url =
            crate::ws_client::websocket_url(&self.base_url, &path).map_err(EncodeError::request)?;
        let request = Request::builder().method(http::Method::GET).uri(url);
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The request that begins a GPT Live session with an offer, without
    /// its body: `POST` to the sessions endpoint, authenticated.
    pub fn live_sessions(&self) -> Result<Request<NoBody>, EncodeError> {
        let url = format!("{}/live/sessions", self.base_url.trim_end_matches('/'));
        let request = Request::builder().method(http::Method::POST).uri(url);
        let request = request.header(http::header::CONTENT_TYPE, "application/json");
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The offer that begins a GPT Live session over a peer connection:
    /// the session description `offer` with `session`, the setup
    /// [`GptLive::for_call`] returned. The answer's id is the session's.
    pub fn live_offer(&self, session: &Value, offer: String) -> Result<Offer, EncodeError> {
        let (parts, NoBody) = self.live_sessions()?.into_parts();
        let body = json!({"session": session, "transport": {"type": "webrtc", "sdp": offer}});
        let request = Request::from_parts(parts, body.to_string().into());
        Ok(Offer::json(request, |_, body| {
            let reply: Value = serde_json::from_slice(body)?;
            let sdp = text(&reply, "/transport/sdp").to_owned();
            let id = Some(text(&reply, "/session/id").to_owned()).filter(|id| !id.is_empty());
            Ok(Answer { sdp, id })
        }))
    }
}

/// Tracked ownership of one active Responses-backend delegation so concurrent
/// delegations, tool rounds, failures, and resumed turns settle independently.
#[derive(Clone, Debug, Default)]
struct BackendDelegation {
    id: String,
    response_ids: Vec<String>,
    tool_round_responses: Vec<String>,
    waiting_calls: Vec<String>,
    settled_calls: Vec<String>,
}

struct BackendCall {
    id: String,
    response: Option<String>,
}

enum BackendTarget {
    Delegation(usize),
    Standalone,
    Retired,
}

/// The GPT Live machine.
pub struct GptLive<W = LiveSocket> {
    setup: Option<LiveSetup>,
    config: GptConfig,
    configured_model: String,
    backend_history: Vec<Value>,
    options: LiveOptions,
    input_track: InputTrackState,
    boundary: ReplyBoundary,
    utterances: Option<UtteranceTracker>,
    input_filter: TranscriptFilter,
    output_filter: TranscriptFilter,
    ids: CommandIds,
    receipts: Receipts<PendingKind>,
    pending_decisions: VecDeque<String>,
    pending_backend_delegations: VecDeque<BackendDelegation>,
    retired_responses: VecDeque<String>,
    /// Responses a receipted `RunBackend` began outside every delegation.
    standalone_responses: VecDeque<String>,
    standalone_backend_calls: VecDeque<BackendCall>,
    settled_backend_calls: VecDeque<BackendCall>,
    ready: bool,
    replies: Replies,
    /// Bytes of silence since the reply in progress last sounded, or since
    /// it began, and whether it has sounded.
    quiet: u64,
    sounded: bool,
    /// Non-silent output bytes emitted in the active reply (drives
    /// `boundary.substantive_after` without counting trailing silence).
    sounded_bytes: u64,
    /// Whether the last sounded reply crossed `boundary.substantive_after`.
    substantive_fired: bool,
    /// Whether silence already reached `silence_ends_after` while holding for a
    /// pending delegation (`boundary.hold_for_backend`).
    held_for_backend: bool,
    /// The provider transcribed the person since the reply in progress was cut.
    heard: bool,
    /// When the provider's last event is due, once a close was sent.
    closing: Option<Duration>,
    wire: PhantomData<fn() -> W>,
}

impl GptLive {
    /// Input audio formats supported by OpenAI GPT Live.
    pub const SUPPORTED_INPUT_FORMATS: &'static [AudioFormat] = &[
        AudioFormat::PCM_24K,
        AudioFormat::PCM_16K,
        AudioFormat::G711Mu,
        AudioFormat::G711A,
    ];

    /// Validate `setup` against OpenAI GPT Live's default pre-connect rules
    /// (with default delegation, permissions, and `store` settings). Callers
    /// configuring GPT Live options via builders such as
    /// [`GptLive::with_delegation`] should validate the configured machine
    /// with [`LiveMachine::validate_setup`].
    ///
    /// # Errors
    /// Returns [`SetupError`] naming the offending field and a scrubbed value.
    pub fn validate(setup: &LiveSetup) -> Result<(), SetupError> {
        validate_setup(setup, &GptConfig::default())
    }

    /// A machine for a WebSocket that starts its session with `setup`.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        let model = setup.model.clone();
        Self::on_wire(
            Some(setup),
            GptConfig::default(),
            model,
            Vec::new(),
            DEFAULT_FORMAT,
            "c",
        )
    }

    /// Validate `setup` and construct a WebSocket [`GptLive`] machine.
    ///
    /// # Errors
    /// Returns [`SetupError`] when `setup` fails pre-connect validation for a
    /// WebSocket session.
    pub fn try_new(setup: LiveSetup) -> Result<Self, SetupError> {
        let machine = Self::new(setup);
        machine.validate_setup()?;
        Ok(machine)
    }

    /// Validate `setup` and construct a WebRTC data-channel [`GptLive`] machine
    /// together with the session object for [`OpenAIConfig::live_offer`].
    /// The machine sends no `session.start`. `heard` is the format the app
    /// decodes the session's track to.
    ///
    /// To attach GPT Live–specific options (delegation, client data-channel
    /// permissions, or `store`) to a WebRTC call, configure them on
    /// [`GptLive::new`] and call [`GptLive::into_call`].
    ///
    /// # Errors
    /// Returns [`SetupError`] when `setup` fails pre-connect validation.
    pub fn for_call(
        setup: LiveSetup,
        heard: AudioFormat,
    ) -> Result<(GptLive<LiveChannel>, Value), SetupError> {
        Self::new(setup).into_call(heard)
    }

    /// Configure where GPT Live delegates work it does not answer directly
    /// (client, Decisions model, or Responses backend).
    #[must_use]
    pub fn with_delegation(mut self, delegation: Delegation) -> Self {
        self.config.delegation = delegation;
        self
    }

    /// Configure WebRTC client data-channel event allowlists (for use with
    /// [`GptLive::into_call`]).
    #[must_use]
    pub fn with_client_permissions(mut self, permissions: ClientPermissions) -> Self {
        self.config.client = Some(permissions);
        self
    }

    /// Configure whether OpenAI may store/record the session (`false` by
    /// default on the wire).
    #[must_use]
    pub fn with_store(mut self, store: bool) -> Self {
        self.config.store = Some(store);
        self
    }

    /// Convert this configured WebSocket [`GptLive`] machine into a WebRTC
    /// data-channel machine together with the session object for
    /// [`OpenAIConfig::live_offer`]. The returned machine sends no
    /// `session.start` and preserves options, command-ID prefix and counter,
    /// input track, reply boundary, utterances, and transcript filters.
    ///
    /// # Errors
    /// Returns [`SetupError`] when the configured setup fails pre-connect
    /// validation for [`LiveChannel`].
    pub fn into_call(
        self,
        heard: AudioFormat,
    ) -> Result<(GptLive<LiveChannel>, Value), SetupError> {
        let setup = self.setup.ok_or_else(|| {
            SetupError::new(
                "setup",
                "missing",
                "GptLive::into_call requires an unstarted setup",
            )
        })?;
        validate_setup_for_wire::<LiveChannel>(&setup, &self.config, DEFAULT_FORMAT)?;
        let (session, backend_history) =
            start_with_history::<LiveChannel>(&setup, &self.config, DEFAULT_FORMAT)?;
        let mut machine = GptLive::on_wire(
            None,
            self.config,
            self.configured_model,
            backend_history,
            heard,
            "c",
        );
        machine.ids = self.ids;
        machine.options = self.options;
        machine.input_track = self.input_track;
        machine.boundary = self.boundary;
        machine.utterances = self.utterances;
        machine.input_filter = self.input_filter;
        machine.output_filter = self.output_filter;
        Ok((machine, session))
    }

    /// The default policy survives audio rate limits, decision failures,
    /// moderation, size errors and selected `invalid_value` messages. A
    /// survivable error need not mean a context append was too long.
    #[must_use]
    pub fn default_error_policy() -> ErrorPolicy {
        let codes = [
            "input_audio_rate_limit_exceeded",
            "decision_failed",
            "content_filter",
        ];
        let codes = codes
            .into_iter()
            .chain(wire::SIZE_CODES)
            .map(ErrorMatch::code);
        let invalid = ["token", "too long", "length", "limit"]
            .map(|phrase| ErrorMatch::code_and_message("invalid_value", phrase));
        ErrorPolicy {
            survivable: codes.chain(invalid).collect(),
            default_class: ErrorClass::EndsSession,
        }
    }

    /// Default [`LiveOptions`] for OpenAI GPT Live (`raw_events: false`,
    /// `receipt_deadline: None`, [`GptLive::default_error_policy`],
    /// `close_wait: 10 s`).
    #[must_use]
    pub fn default_options() -> LiveOptions {
        LiveOptions {
            raw_events: false,
            receipt_deadline: None,
            error_policy: Self::default_error_policy(),
            close_wait: DEFAULT_CLOSE_WAIT,
        }
    }

    /// A sideband machine attached to an already-started GPT Live session via
    /// [`OpenAIConfig::live_sideband`].
    ///
    /// A sideband sends no `session.start` and refuses audio (`LiveMedia::Audio`
    /// and `LiveMedia::Track`). It becomes ready as soon as the socket opens so
    /// the caller can immediately issue [`GptLiveControl::Describe`] or other
    /// control commands. Dropping the sideband closes only the sideband socket;
    /// an explicit [`LiveControl::Close`] sends `session.close`.
    #[must_use]
    pub fn sideband(options: LiveOptions) -> GptLive<LiveSideband> {
        GptLive::on_wire(
            None,
            GptConfig::default(),
            String::new(),
            Vec::new(),
            DEFAULT_FORMAT,
            "sb",
        )
        .with_options(options)
    }
}

impl<W: LiveWire> GptLive<W> {
    fn on_wire(
        setup: Option<LiveSetup>,
        config: GptConfig,
        configured_model: String,
        backend_history: Vec<Value>,
        output_format: AudioFormat,
        prefix: &'static str,
    ) -> Self {
        Self {
            setup,
            config,
            configured_model,
            backend_history,
            options: GptLive::default_options(),
            input_track: InputTrackState::new(InputTrack::as_received(DEFAULT_FORMAT)),
            boundary: ReplyBoundary::default(),
            utterances: None,
            input_filter: TranscriptFilter::None,
            output_filter: TranscriptFilter::None,
            ids: CommandIds::new(prefix),
            receipts: Receipts::default(),
            pending_decisions: VecDeque::new(),
            pending_backend_delegations: VecDeque::new(),
            standalone_responses: VecDeque::new(),
            retired_responses: VecDeque::new(),
            standalone_backend_calls: VecDeque::new(),
            settled_backend_calls: VecDeque::new(),
            ready: false,
            replies: Replies::new(output_format),
            quiet: 0,
            sounded: false,
            sounded_bytes: 0,
            substantive_fired: false,
            held_for_backend: false,
            heard: false,
            closing: None,
            wire: PhantomData,
        }
    }

    /// Build the prepared startup `session` payload for this machine's
    /// configured setup and input audio format on wire `W2`, without opening a
    /// connection or including conversation history.
    ///
    /// # Errors
    /// Returns [`SetupError`] when the setup or input format fails pre-connect
    /// validation for wire `W2`.
    pub fn startup_for<W2: LiveWire>(&self) -> Result<Value, SetupError> {
        let setup = self.setup.as_ref().ok_or_else(|| {
            SetupError::new(
                "setup",
                "missing",
                "startup payload is unavailable after the session starts",
            )
        })?;
        let input_format = self.input_track.format();
        validate_setup_for_wire::<W2>(setup, &self.config, input_format)?;
        startup_session::<W2>(setup, &self.config, input_format)
    }

    /// Build the prepared startup `session` payload for this machine's own
    /// wire `W` without opening a connection or including conversation history.
    ///
    /// # Errors
    /// Returns [`SetupError`] when the setup or input format fails pre-connect
    /// validation.
    pub fn startup(&self) -> Result<Value, SetupError> {
        self.startup_for::<W>()
    }

    /// Configure microphone [`InputTrack`] format, pacing, staleness, and
    /// backlog reporting. Refuses formats outside
    /// [`GptLive::SUPPORTED_INPUT_FORMATS`] before dialing.
    pub fn with_input_track(mut self, track: InputTrack) -> Result<Self, LiveError> {
        if !GptLive::SUPPORTED_INPUT_FORMATS.contains(&track.format) {
            return Err(LiveError::Unsupported(
                "unsupported GPT Live input audio format",
            ));
        }
        track.validate()?;
        if W::AUDIO == AudioRoute::Events {
            self.replies.format = track.format;
        }
        self.input_track = InputTrackState::new(track);
        Ok(self)
    }

    /// Current input track position (including bytes still queued in pacing).
    #[must_use]
    pub fn input_track_position(&self) -> TrackAt {
        self.input_track.position()
    }

    /// Configure [`ReplyBoundary`] rules (silence duration, silence floor,
    /// caption-cut, substantive reply threshold, and backend holding).
    #[must_use]
    pub fn with_reply_boundary(mut self, boundary: ReplyBoundary) -> Self {
        self.boundary = boundary;
        self
    }

    /// Enable provider-neutral caller [`Utterances`] assembly and caption
    /// admission.
    #[must_use]
    pub fn with_utterances(mut self, utterances: Utterances) -> Self {
        self.utterances = Some(UtteranceTracker::new(utterances));
        self
    }

    /// Configure an opt-in [`TranscriptFilter`] for inbound person captions (`Heard`).
    #[must_use]
    pub fn with_input_transcript_filter(mut self, filter: TranscriptFilter) -> Self {
        self.input_filter = filter;
        self
    }

    /// Configure an opt-in [`TranscriptFilter`] for outbound assistant transcripts (`Said`).
    #[must_use]
    pub fn with_output_transcript_filter(mut self, filter: TranscriptFilter) -> Self {
        self.output_filter = filter;
        self
    }

    /// Whether the most recently sounded reply crossed [`ReplyBoundary::substantive_after`].
    #[must_use]
    pub fn last_reply_substantive(&self) -> bool {
        self.substantive_fired
    }

    /// Replace all per-session [`LiveOptions`].
    #[must_use]
    pub fn with_options(mut self, options: LiveOptions) -> Self {
        self.options = options;
        self
    }

    /// Override the [`ErrorPolicy`] classifying provider error events.
    #[must_use]
    pub fn with_error_policy(mut self, policy: ErrorPolicy) -> Self {
        self.options.error_policy = policy;
        self
    }

    /// Set the deadline for command receipts before emitting
    /// [`LiveError::ReceiptTimedOut`]. `None` disables receipt timeouts.
    #[must_use]
    pub fn with_receipt_deadline(mut self, deadline: Option<Duration>) -> Self {
        self.options.receipt_deadline = deadline;
        self
    }

    /// Set how long to wait for the provider's close confirmation after
    /// sending [`LiveControl::Close`] (default 10 s).
    #[must_use]
    pub fn with_close_wait(mut self, wait: Duration) -> Self {
        self.options.close_wait = wait;
        self
    }

    /// Enable or disable emitting unrecognized JSON frames as [`LiveEvent::Raw`].
    #[must_use]
    pub fn with_raw_events(mut self, enabled: bool) -> Self {
        self.options.raw_events = enabled;
        self
    }

    /// Override the `client_event_id` prefix for this machine so primary and
    /// sideband connections on one session never collide.
    #[must_use]
    pub fn with_command_prefix(mut self, prefix: &'static str) -> Self {
        self.ids = CommandIds::new(prefix);
        self
    }

    /// How many chunks of audio came for a reply after it was cut.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.replies.held()
    }
}

mod wire;

use crate::providers::openai::wire::backend::{BackendTerminal, decode_backend_response_event};
use wire::{
    CommentaryAppend, ContextAppend, DecisionItemDelete, DecodedDecision, FunctionCallOutputCreate,
    FunctionCallOutputItem, GptConfig, GptLiveFrame, GptLiveSession, MAX_APPEND_TOKENS,
    MAX_HISTORY_ITEMS, MAX_INSTRUCTION_TOKENS, RawItemCreate, SimpleCommand, TextItem,
    TextItemCreate, TextPart, context_channel_event, decode_decision_frame,
    decode_session_snapshot, decode_transport_event, decode_usage_event, encode_decision_item,
    encode_session_patch, is_size_refusal, parse_size_limit, start_with_history, startup_session,
    validate_setup, validate_setup_for_wire,
};

impl<W: LiveWire> LiveExtension for GptLive<W> {
    type NativeControl = GptLiveControl;
    type NativeEvent = GptLiveEvent;
}

impl<W: LiveWire> LiveMachine for GptLive<W> {
    fn next_command_id(&self) -> CommandId {
        self.ids.next()
    }

    fn command_id_prefix(&self) -> &'static str {
        self.ids.prefix()
    }

    fn capabilities(&self) -> LiveCapabilities {
        let (cut, input_formats, output_formats) = match W::AUDIO {
            // The socket names one format for both directions.
            AudioRoute::Events => (
                CutSupport::LocalOnly,
                GptLive::SUPPORTED_INPUT_FORMATS.to_vec(),
                GptLive::SUPPORTED_INPUT_FORMATS.to_vec(),
            ),
            AudioRoute::Track => (
                CutSupport::LocalOnly,
                vec![self.replies.format],
                vec![self.replies.format],
            ),
            AudioRoute::Elsewhere => (CutSupport::None, Vec::new(), Vec::new()),
        };
        LiveCapabilities {
            history_at_start: true,
            text_input: true,
            cut,
            language_in_place: false,
            input_formats,
            output_formats,
            limits: LiveLimits {
                max_instruction_tokens: Some(MAX_INSTRUCTION_TOKENS),
                max_append_tokens: Some(MAX_APPEND_TOKENS),
                max_history_items: Some(MAX_HISTORY_ITEMS),
                min_output_tokens: Some(OutputTokens::MIN),
            },
        }
    }

    fn validate_setup(&self) -> Result<(), SetupError> {
        if let Some(setup) = &self.setup {
            validate_setup_for_wire::<W>(setup, &self.config, self.input_track.format())?;
        }
        Ok(())
    }

    fn is_audio_wire_frame(obj: &serde_json::Map<String, Value>) -> bool {
        let kind = obj.get("type").and_then(Value::as_str);
        if matches!(
            kind,
            Some("session.input_audio.append" | "session.output_audio.delta")
        ) {
            return true;
        }
        // Withhold audio payloads embedded inside outbound or inbound backend
        // item envelopes and nested `response.event` frames.
        if matches!(kind, Some("response.item.create" | "response.item.created")) {
            return item_envelope_has_audio(obj);
        }
        if kind == Some("response.event")
            && let Some(nested) = obj.get("event").and_then(Value::as_object)
        {
            let nested_kind = nested.get("type").and_then(Value::as_str);
            return matches!(
                nested_kind,
                Some("response.output_audio.delta" | "response.audio.delta")
            ) || item_envelope_has_audio(nested);
        }
        false
    }

    fn is_startup_wire_frame(obj: &serde_json::Map<String, Value>) -> bool {
        obj.get("type").and_then(Value::as_str) == Some("session.start")
    }
}

impl Voice for GptLive {
    fn validate(setup: &LiveSetup) -> Result<(), SetupError> {
        validate_setup(setup, &GptConfig::default())
    }

    fn input_format(&self) -> AudioFormat {
        self.input_track.format()
    }

    fn output_format(&self) -> AudioFormat {
        self.replies.format
    }
}

impl<W: LiveWire> Machine for GptLive<W> {
    type Link = W;
    type Command = LiveInput<GptLiveControl>;
    type Event = LiveEvent<GptLiveEvent>;

    fn step(
        &mut self,
        now: Duration,
        input: Input<LiveInput<GptLiveControl>, W>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Turn {
        let turn = self.advance(now, input, out);
        if turn.is_err() {
            self.replies.close_calls(CallClosed::MachineFailed, out)?;
        }
        turn
    }

    fn transport_failed(&mut self, out: &mut Tx<W, LiveEvent<GptLiveEvent>>) {
        let _ = self.replies.close_calls(CallClosed::MachineFailed, out);
    }

    fn deadline(&self) -> Option<Duration> {
        let track_due = (self.ready && self.closing.is_none() && W::AUDIO == AudioRoute::Events)
            .then(|| self.input_track.deadline())
            .flatten();
        let utterance_due = self
            .utterances
            .as_ref()
            .and_then(UtteranceTracker::next_deadline);
        [
            self.closing,
            self.receipts.next_deadline(),
            track_due,
            utterance_due,
        ]
        .into_iter()
        .flatten()
        .min()
    }
}

impl<W: LiveWire> GptLive<W> {
    fn advance(
        &mut self,
        now: Duration,
        input: Input<LiveInput<GptLiveControl>, W>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Turn {
        let frame = match input {
            Input::Frame(_, frame) => frame,
            Input::Opened(_) => {
                // A sideband attaches to an already-running session: it sends no
                // `session.start` and becomes ready immediately so the caller
                // can request a receipt/snapshot via `Describe` or send controls.
                if W::AUDIO == AudioRoute::Elsewhere {
                    if !std::mem::replace(&mut self.ready, true) {
                        out.emit(LiveEvent::Ready {
                            session: None,
                            model: self.configured_model.clone(),
                            input: None,
                            output: None,
                        })?;
                    }
                    return Ok(ControlFlow::Continue(()));
                }
                // The setup is the first frame, unless an offer carried it. A
                // request before the session started is refused.
                if let Some(setup) = self.setup.take() {
                    validate_setup_for_wire::<W>(&setup, &self.config, self.input_track.format())
                        .map_err(|err| ProviderError::request(err.to_string()))?;
                    let (session, backend_history) =
                        start_with_history::<W>(&setup, &self.config, self.input_track.format())
                            .map_err(|err| ProviderError::request(err.to_string()))?;
                    self.backend_history = backend_history;
                    send(out, json!({"type": "session.start", "session": session}))?;
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Command(command) => return self.ask(now, command, out),
            Input::Closed(close) => {
                self.flush_utterance_on_close(out)?;
                let close_err = LiveError::from_close(close.as_ref());
                self.fail_all_pending_delegations(&close_err, out)?;
                return closed(close, out);
            }
            Input::Failed(error) => {
                self.flush_utterance_on_close(out)?;
                let fail_err = LiveError::Closed {
                    code: 1006,
                    reason: "link failed".to_owned(),
                };
                self.fail_all_pending_delegations(&fail_err, out)?;
                return Err(error);
            }
            Input::Tick => {
                for command in self.receipts.drain_expired(now) {
                    out.emit(LiveEvent::Refused {
                        command,
                        error: LiveError::ReceiptTimedOut,
                    })?;
                }
                if self.ready
                    && self.closing.is_none()
                    && W::AUDIO == AudioRoute::Events
                    && let Some((chunk, stale_until)) = self.input_track.on_tick(now)
                {
                    let append = encode_audio_frame(
                        r#"{"audio":""#,
                        &chunk,
                        r#"","type":"session.input_audio.append"}"#,
                    );
                    send_mic_frame_until(out, stale_until, append)?;
                }
                if let Some(tracker) = self.utterances.as_mut()
                    && let Some((text, why)) = tracker.on_tick(now)
                {
                    out.emit(LiveEvent::PersonSaid { text, why })?;
                }
                if self.closing.is_some_and(|due| now >= due) {
                    self.flush_utterance_on_close(out)?;
                    let timeout_err = LiveError::Closed {
                        code: 1006,
                        reason: "close timed out".to_owned(),
                    };
                    self.fail_all_pending_delegations(&timeout_err, out)?;
                    return Err(LinkError::CloseTimedOut(self.options.close_wait).into());
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Lane(..) | Input::Datagram(_) => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let Some(event) = parse_object::<GptLiveFrame<'_>>(&frame)? else {
            return Ok(ControlFlow::Continue(()));
        };
        match event.kind.as_str() {
            "session.started" if !std::mem::replace(&mut self.ready, true) => {
                self.input_track.on_ready(now);
                for item in std::mem::take(&mut self.backend_history) {
                    send(out, json!({"type": "response.item.create", "item": item}))?;
                }
                let parsed_session = event
                    .session
                    .and_then(|raw| serde_json::from_str::<GptLiveSession<'_>>(raw.get()).ok());
                let (session, model) = match parsed_session {
                    Some(info) => {
                        let model = info.model.into_owned();
                        let model = if model.is_empty() {
                            self.configured_model.clone()
                        } else {
                            model
                        };
                        (
                            Some(info.id.into_owned()).filter(|id| !id.is_empty()),
                            model,
                        )
                    }
                    None => (None, self.configured_model.clone()),
                };
                out.emit(LiveEvent::Ready {
                    session,
                    model,
                    input: None,
                    output: None,
                })?;
            }
            "session.output_audio.delta" if W::AUDIO == AudioRoute::Events => {
                self.hear(decode(event.delta.as_str())?, out)?;
            }
            // Reflected input audio (e.g. on a sideband or SIP session) is never
            // assistant output audio.
            "session.input_audio.append" => {}
            "session.input_transcript.delta" => {
                let Some((text, has_spoken_words)) =
                    Self::caption(self.input_filter, "input", event.delta.as_str(), out)
                else {
                    return Ok(ControlFlow::Continue(()));
                };
                if let Some(tracker) = self.utterances.as_mut() {
                    let track_at = self.input_track.position();
                    let outcome = tracker.on_caption(now, track_at, &text);
                    if let Some((text, why)) = outcome.closed_before {
                        out.emit(LiveEvent::PersonSaid { text, why })?;
                    }
                    out.note("caption_admission", outcome.note);
                    if !outcome.admitted {
                        return Ok(ControlFlow::Continue(()));
                    }
                }
                if has_spoken_words {
                    let mut cut_now = false;
                    if self.boundary.cut_on_caption
                        && let Some(open) = self.replies.open()
                        && !self.replies.is_cut(open)
                    {
                        let played = self.replies.reply_audio_duration(open);
                        let _ = self.replies.cut(open, played);
                        self.replies.cut_calls(open, out)?;
                        cut_now = true;
                    }
                    // A caption that itself triggered `cut_on_caption` must not
                    // immediately qualify the next in-flight audio frame of the
                    // same sentence as a new reply; wait for silence or a later
                    // caption after the cut.
                    if !cut_now {
                        self.heard |= self
                            .replies
                            .open()
                            .is_some_and(|reply| self.replies.is_cut(reply));
                    }
                }
                out.emit(LiveEvent::Heard {
                    item: None,
                    content_index: None,
                    text,
                    done: false,
                })?;
            }
            "session.output_transcript.delta" => {
                let Some((text, _)) =
                    Self::caption(self.output_filter, "output", event.delta.as_str(), out)
                else {
                    return Ok(ControlFlow::Continue(()));
                };
                let reply = self.speaking(self.heard, out)?;
                out.emit(LiveEvent::Said {
                    reply,
                    item: None,
                    content_index: None,
                    text,
                    done: false,
                })?;
            }
            "session.delegation.created" => {
                let Some(delegation) = event.delegation.0 else {
                    return Ok(ControlFlow::Continue(()));
                };
                let call = delegation.id.as_str();
                if call.is_empty() {
                    return Ok(ControlFlow::Continue(()));
                }
                let target = DelegationTarget::from_wire(delegation.target.as_str());
                let response = delegation
                    .response_id
                    .as_option()
                    .or_else(|| event.response_id.as_option())
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned);
                match target {
                    DelegationTarget::Client => {
                        // A delegation named again is no new one, and begins no reply.
                        if self.settled_backend_call(call)
                            || (self.replies.made(call) && !self.replies.awaits_backend(call))
                        {
                            return Ok(ControlFlow::Continue(()));
                        }
                        // A reply that was cut delegates nothing: the next one does.
                        let reply = self.speaking(true, out)?;
                        out.emit(LiveEvent::Native(GptLiveEvent::Delegated {
                            delegation: call.to_owned(),
                            target,
                            reply: Some(reply),
                            response,
                        }))?;
                        if let Some(called) = self.replies.call(reply, (call, ""), String::new())? {
                            out.emit(called)?;
                        }
                    }
                    DelegationTarget::Decisions => {
                        if self.pending_decisions.iter().any(|id| id == call) {
                            return Ok(ControlFlow::Continue(()));
                        }
                        if self.pending_decisions.len() >= MAX_PENDING_DECISIONS
                            && let Some(evicted) = self.pending_decisions.pop_front()
                        {
                            out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                                delegation: Some(evicted),
                                error: LiveError::TooManyPendingCommands {
                                    limit: MAX_PENDING_DECISIONS,
                                },
                            }))?;
                        }
                        self.pending_decisions.push_back(call.to_owned());
                        out.emit(LiveEvent::Native(GptLiveEvent::Delegated {
                            delegation: call.to_owned(),
                            target,
                            reply: self.replies.open(),
                            response,
                        }))?;
                    }
                    DelegationTarget::Responses => {
                        if !self
                            .pending_backend_delegations
                            .iter()
                            .any(|d| d.id == call)
                        {
                            if self.pending_backend_delegations.len() >= MAX_PENDING_DECISIONS
                                && let Some(evicted) =
                                    self.retire_backend(0, CallClosed::Evicted, out)?
                            {
                                out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                                    delegation: Some(evicted),
                                    error: LiveError::TooManyPendingCommands {
                                        limit: MAX_PENDING_DECISIONS,
                                    },
                                }))?;
                            }
                            let mut entry = BackendDelegation {
                                id: call.to_owned(),
                                ..BackendDelegation::default()
                            };
                            if let Some(ref rid) = response {
                                entry.response_ids.push(rid.clone());
                            }
                            self.pending_backend_delegations.push_back(entry);
                        }
                        out.emit(LiveEvent::Native(GptLiveEvent::Delegated {
                            delegation: call.to_owned(),
                            target,
                            reply: self.replies.open(),
                            response,
                        }))?;
                    }
                    DelegationTarget::Other(_) => {
                        out.emit(LiveEvent::Native(GptLiveEvent::Delegated {
                            delegation: call.to_owned(),
                            target,
                            reply: self.replies.open(),
                            response,
                        }))?;
                    }
                }
            }
            "response.event" => {
                let delegation = event
                    .delegation_id
                    .as_option()
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned);
                let top_response = event
                    .response_id
                    .as_option()
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned);
                if let Some(raw_event) = event.event
                    && let Some(decoded) =
                        decode_backend_response_event(delegation, top_response, raw_event)
                {
                    let backend_call = match &decoded.event {
                        BackendEvent::ToolCall {
                            call,
                            name,
                            arguments,
                        } if !call.is_empty() => {
                            Some((call.clone(), name.clone(), arguments.clone()))
                        }
                        _ => None,
                    };
                    if let BackendEvent::Lifecycle { kind, .. } = &decoded.event
                        && kind == "response.created"
                        && self
                            .accept(&event, out, |k| matches!(k, PendingKind::RunBackend))?
                            .is_some()
                        && decoded.delegation.is_none()
                        && let Some(id) = &decoded.response
                    {
                        self.own_standalone_response(id)?;
                    }
                    let response_id = decoded.response.clone();
                    let terminal = decoded.terminal;
                    let target = self.backend_target(
                        decoded.delegation.as_deref(),
                        response_id.as_deref(),
                        terminal,
                    );
                    out.emit(LiveEvent::Native(GptLiveEvent::Backend {
                        delegation: decoded.delegation,
                        response: decoded.response,
                        event: decoded.event,
                    }))?;
                    // Reject replays before binding their response or starting a reply.
                    if let Some((call, ..)) = &backend_call
                        && (self.settled_backend_call(call)
                            || (self.replies.made(call)
                                && !self.replies.waiting_clients().any(|id| id == call)))
                    {
                        return Ok(ControlFlow::Continue(()));
                    }
                    let target_idx = match target {
                        BackendTarget::Retired => return Ok(ControlFlow::Continue(())),
                        BackendTarget::Standalone => None,
                        BackendTarget::Delegation(idx) => Some(idx),
                    };
                    if let Some(idx) = target_idx
                        && let Some(ref rid) = response_id
                        && let Some(entry) = self.pending_backend_delegations.get_mut(idx)
                        && !entry.response_ids.iter().any(|r| r == rid)
                    {
                        entry.response_ids.push(rid.clone());
                    }
                    if let Some((call, name, arguments)) = backend_call {
                        let reply = self.speaking(true, out)?;
                        if let Some(called) =
                            self.replies
                                .backend_call(reply, (&call, &name), arguments)?
                        {
                            self.record_backend_call(
                                target_idx,
                                response_id.as_deref(),
                                call,
                                out,
                            )?;
                            out.emit(called)?;
                        }
                    }
                    let finished = match terminal {
                        BackendTerminal::None => None,
                        BackendTerminal::Failed => target_idx,
                        BackendTerminal::Completed => target_idx.filter(|&idx| {
                            self.pending_backend_delegations
                                .get(idx)
                                .is_some_and(|entry| {
                                    let tool_round = response_id
                                        .as_ref()
                                        .is_some_and(|id| entry.tool_round_responses.contains(id));
                                    entry.waiting_calls.is_empty() && !tool_round
                                })
                        }),
                    };
                    if let Some(idx) = finished {
                        self.retire_backend(idx, CallClosed::Withdrawn, out)?;
                    } else if terminal != BackendTerminal::None
                        && let Some(id) = response_id
                    {
                        let owned = self.standalone_responses.iter().position(|r| *r == id);
                        if let Some(pos) = owned {
                            self.standalone_responses.remove(pos);
                        }
                        while terminal == BackendTerminal::Failed
                            && let Some(pos) = self
                                .standalone_backend_calls
                                .iter()
                                .position(|c| c.response.as_ref() == Some(&id))
                            && let Some(call) = self.standalone_backend_calls.remove(pos)
                        {
                            self.replies.cancel(&call.id, CallClosed::Withdrawn, out)?;
                            self.remember_backend_call(call);
                        }
                        // A finished standalone response is retired, so its replay
                        // cannot fall back to the sole pending delegation.
                        if terminal == BackendTerminal::Failed || owned.is_some() {
                            self.retire_response(id);
                        }
                    }
                    if terminal != BackendTerminal::None {
                        self.maybe_release_held_reply(out)?;
                    }
                }
            }
            "response.created" => {
                let accepted =
                    self.accept(&event, out, |k| matches!(k, PendingKind::RunBackend))?;
                if accepted.is_some() && event.delegation_id.as_option().is_none_or(str::is_empty) {
                    let nested = event.response.0.as_ref();
                    if let Some(id) = (event.response_id.as_option())
                        .filter(|id| !id.is_empty())
                        .or_else(|| nested.and_then(|response| response.id.as_option()))
                        .filter(|id| !id.is_empty())
                    {
                        self.own_standalone_response(id)?;
                    }
                }
            }
            "transport.ringing"
            | "transport.answered"
            | "transport.dtmf.received"
            | "transport.dtmf.send"
            | "transport.failed" => {
                if let Some(transport) = decode_transport_event(&event) {
                    out.emit(LiveEvent::Native(GptLiveEvent::Transport(transport)))?;
                }
            }
            "info" => {
                let code = event
                    .code
                    .as_option()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let message = event.message.into_owned();
                out.emit(LiveEvent::Native(GptLiveEvent::Info { code, message }))?;
            }
            "decision.event" | "decision.completed" | "decision.failed" => {
                match decode_decision_frame(event.kind.as_str(), &frame) {
                    DecodedDecision::Completed {
                        delegation,
                        trigger,
                        source,
                        decision,
                    } => {
                        if let Some(ref id) = delegation {
                            self.remove_pending_decision(id);
                        }
                        out.emit(LiveEvent::Native(GptLiveEvent::Decided {
                            delegation: delegation.clone(),
                            trigger,
                            source,
                            decision,
                        }))?;
                        self.finish_decision(delegation.as_deref(), out)?;
                    }
                    DecodedDecision::Failed {
                        delegation,
                        code,
                        message,
                        param,
                    } => {
                        let resolved = match delegation {
                            Some(id) => {
                                self.remove_pending_decision(&id);
                                Some(id)
                            }
                            None => self.fail_named_delegation(param.as_deref(), &message),
                        };
                        let error = LiveError::Provider {
                            code,
                            message,
                            param,
                            class: ErrorClass::Survivable,
                        };
                        out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                            delegation: resolved.clone(),
                            error,
                        }))?;
                        self.finish_decision(resolved.as_deref(), out)?;
                    }
                    DecodedDecision::Ignore => {}
                }
            }
            "session.usage.updated" => {
                if let Some((usage, context)) =
                    decode_usage_event(event.usage, event.context_window)
                {
                    out.emit(LiveEvent::Usage { usage, context })?;
                }
            }
            "session.muted" => {
                self.accept(&event, out, |k| matches!(k, PendingKind::Mute(true)))?;
                out.emit(LiveEvent::Native(GptLiveEvent::Muted(true)))?;
            }
            "session.unmuted" => {
                self.accept(&event, out, |k| matches!(k, PendingKind::Mute(false)))?;
                out.emit(LiveEvent::Native(GptLiveEvent::Muted(false)))?;
            }
            "session.updated" => {
                let command = self
                    .accept(&event, out, |k| {
                        matches!(k, PendingKind::Update | PendingKind::Describe)
                    })?
                    .map(|(command, _)| command);
                let snapshot = event.session.and_then(decode_session_snapshot);
                if command.is_some() || snapshot.is_some() {
                    out.emit(LiveEvent::Native(GptLiveEvent::Described {
                        command,
                        snapshot,
                    }))?;
                }
            }
            "decision.item.created" | "session.decision_item.created" => {
                let item = event
                    .item_id
                    .as_option()
                    .or_else(|| event.item.0.as_ref().and_then(|i| i.id.as_option()))
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned);
                if let Some((command, _)) =
                    self.accept(&event, out, |k| matches!(k, PendingKind::AddDecisionItem))?
                {
                    out.emit(LiveEvent::Native(GptLiveEvent::DecisionItemAdded {
                        command,
                        item,
                    }))?;
                } else if self.options.raw_events {
                    out.emit(LiveEvent::Raw(RawFrame {
                        kind: event.kind.into_owned(),
                        body: frame,
                    }))?;
                }
            }
            "decision.item.deleted" | "session.decision_item.deleted" => {
                let wire_item = event
                    .item_id
                    .as_option()
                    .or_else(|| event.item.0.as_ref().and_then(|i| i.id.as_option()))
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned);
                if let Some((command, PendingKind::RemoveDecisionItem(tracked))) =
                    self.accept(&event, out, |k| {
                        matches!(k, PendingKind::RemoveDecisionItem(_))
                    })?
                {
                    let item = wire_item.unwrap_or(tracked);
                    out.emit(LiveEvent::Native(GptLiveEvent::DecisionItemRemoved {
                        command,
                        item,
                    }))?;
                } else if self.options.raw_events {
                    out.emit(LiveEvent::Raw(RawFrame {
                        kind: event.kind.into_owned(),
                        body: frame,
                    }))?;
                }
            }
            "session.commentary.appended"
            | "session.thinking.appended"
            | "session.instructions.appended"
            | "response.item.created" => {
                self.accept(&event, out, |k| {
                    matches!(
                        k,
                        PendingKind::Context | PendingKind::Text | PendingKind::BackendItem
                    )
                })?;
            }
            "session.closed" => {
                self.flush_utterance_on_close(out)?;
                let reason = event.reason.into_owned();
                let close_err = LiveError::Closed {
                    code: 1000,
                    reason: reason.clone(),
                };
                self.fail_all_pending_delegations(&close_err, out)?;
                if let Some(snapshot) = event.session.and_then(decode_session_snapshot) {
                    out.emit(LiveEvent::Native(GptLiveEvent::Described {
                        command: None,
                        snapshot: Some(snapshot),
                    }))?;
                }
                // The provider sends no close frame: this side's close ends the link.
                out.emit(LiveEvent::Ended(reason))?;
                self.closing = None;
                out.close(None);
            }
            "error" => self.handle_error(event.client_event_id.as_option(), event.error, out)?,
            _ => {
                if self.options.raw_events {
                    out.emit(LiveEvent::Raw(RawFrame {
                        kind: event.kind.into_owned(),
                        body: frame,
                    }))?;
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    /// Report sound tag counts and return nonempty text and whether it contains speech.
    fn caption(
        filter: TranscriptFilter,
        channel: &str,
        delta: &str,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Option<(String, bool)> {
        let filtered = filter_fragment(filter, delta);
        if let TranscriptFilter::SoundTags { report: true, .. } = filter
            && (!filtered.removed_sounds.is_empty() || filtered.other_tags > 0)
        {
            out.note(
                "sound_tags",
                json!({
                    "channel": channel,
                    "removed_sounds": filtered.removed_sounds.len(),
                    "other_tags": filtered.other_tags,
                }),
            );
        }
        (!filtered.text.is_empty()).then_some((filtered.text, filtered.has_spoken_words))
    }

    /// Take a matching receipt and emit acceptance before any provider event.
    fn accept(
        &mut self,
        event: &GptLiveFrame<'_>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
        matches: impl FnOnce(&PendingKind) -> bool,
    ) -> Result<Option<(CommandId, PendingKind)>, ProviderError> {
        let Some(command) = event
            .client_event_id
            .as_option()
            .and_then(|wire| self.ids.parse_wire_id(wire))
        else {
            return Ok(None);
        };
        let Some(kind) = self.receipts.take_if(command, matches) else {
            return Ok(None);
        };
        let receipt = Receipt {
            event_id: event
                .event_id
                .as_option()
                .filter(|id| !id.is_empty())
                .map(str::to_owned),
            start_ms: event.start_ms.0,
            end_ms: event.end_ms.0,
        };
        out.emit(LiveEvent::Accepted { command, receipt })?;
        Ok(Some((command, kind)))
    }

    fn remove_pending_decision(&mut self, id: &str) {
        if let Some(pos) = self.pending_decisions.iter().position(|d| d == id) {
            self.pending_decisions.remove(pos);
        }
    }

    fn backend_target(
        &self,
        delegation: Option<&str>,
        response: Option<&str>,
        terminal: BackendTerminal,
    ) -> BackendTarget {
        if let Some(id) = response {
            if self.retired_responses.iter().any(|r| r == id) {
                // Completion blocks replays but leaves unanswered calls open to withdrawal.
                if terminal == BackendTerminal::Failed
                    && self
                        .standalone_backend_calls
                        .iter()
                        .any(|call| call.response.as_deref() == Some(id))
                {
                    return BackendTarget::Standalone;
                }
                return BackendTarget::Retired;
            }
            if self
                .standalone_backend_calls
                .iter()
                .chain(&self.settled_backend_calls)
                .any(|call| call.response.as_deref() == Some(id))
            {
                return BackendTarget::Standalone;
            }
        }
        let pending = &self.pending_backend_delegations;
        let owner = match delegation {
            Some(id) => pending.iter().position(|d| d.id == id),
            None => response.and_then(|id| {
                pending
                    .iter()
                    .position(|d| d.response_ids.iter().any(|r| r == id))
            }),
        };
        if let Some(idx) = owner {
            BackendTarget::Delegation(idx)
        } else if response.is_some_and(|id| self.standalone_responses.iter().any(|r| r == id)) {
            BackendTarget::Standalone
        } else if delegation.is_none() && pending.len() == 1 && terminal != BackendTerminal::Failed
        {
            // A resumed turn can complete under a fresh id. Never infer a withdrawal.
            BackendTarget::Delegation(0)
        } else {
            BackendTarget::Standalone
        }
    }

    /// Own the response of a receipted `RunBackend` that names no delegation, so
    /// sole-owner inference cannot bind it. The receipt cannot tell a standalone
    /// run from the resumed turn of a delegation, so a sole delegation whose
    /// answered tool round has no call waiting keeps the run as its continuation.
    fn own_standalone_response(&mut self, id: &str) -> Result<(), ProviderError> {
        let pending = &self.pending_backend_delegations;
        let resuming = pending.len() == 1
            && pending
                .front()
                .is_some_and(|d| d.waiting_calls.is_empty() && !d.settled_calls.is_empty());
        let mut known = pending.iter().flat_map(|d| &d.response_ids);
        let mut seen = self
            .retired_responses
            .iter()
            .chain(&self.standalone_responses);
        if resuming || known.any(|r| r == id) || seen.any(|r| r == id) {
            return Ok(());
        }
        if self.standalone_responses.len() >= MAX_PENDING_DECISIONS {
            return Err(ProviderError::Response(
                "too many outstanding standalone backend responses".into(),
            ));
        }
        self.standalone_responses.push_back(id.to_owned());
        Ok(())
    }

    /// Remember retired ids so a replay cannot claim another delegation or start a call.
    fn retire_backend(
        &mut self,
        idx: usize,
        why: CallClosed,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<Option<String>, ProviderError> {
        let Some(entry) = self.pending_backend_delegations.remove(idx) else {
            return Ok(None);
        };
        for call in &entry.waiting_calls {
            self.replies.cancel(call, why.clone(), out)?;
        }
        for id in entry.settled_calls.into_iter().chain(entry.waiting_calls) {
            self.remember_backend_call(BackendCall { id, response: None });
        }
        for id in entry.response_ids {
            self.retire_response(id);
        }
        Ok(Some(entry.id))
    }

    fn retire_response(&mut self, id: String) {
        if self.retired_responses.contains(&id) {
            return;
        }
        if self.retired_responses.len() == MAX_PENDING_DECISIONS {
            self.retired_responses.pop_front();
        }
        self.retired_responses.push_back(id);
    }

    fn remember_backend_call(&mut self, call: BackendCall) {
        if self.settled_backend_calls.len() == MAX_PENDING_DECISIONS {
            self.settled_backend_calls.pop_front();
        }
        self.settled_backend_calls.push_back(call);
    }

    fn settled_backend_call(&self, call: &str) -> bool {
        self.pending_backend_delegations
            .iter()
            .any(|d| d.settled_calls.iter().any(|c| c == call))
            || self.settled_backend_calls.iter().any(|c| c.id == call)
    }

    fn record_backend_call(
        &mut self,
        target_idx: Option<usize>,
        response_id: Option<&str>,
        call: String,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if let Some(idx) = target_idx
            && let Some(entry) = self.pending_backend_delegations.get_mut(idx)
        {
            if !entry.waiting_calls.iter().any(|c| c == &call) {
                entry.waiting_calls.push(call);
            }
            if let Some(rid) = response_id
                && !entry.tool_round_responses.iter().any(|r| r == rid)
            {
                entry.tool_round_responses.push(rid.to_owned());
            }
            return Ok(());
        }
        if self.standalone_backend_calls.len() >= MAX_PENDING_DECISIONS
            && let Some(evicted) = self.standalone_backend_calls.pop_front()
        {
            self.replies.cancel(&evicted.id, CallClosed::Evicted, out)?;
            self.remember_backend_call(evicted);
        }
        self.standalone_backend_calls.push_back(BackendCall {
            id: call,
            response: response_id.map(str::to_owned),
        });
        Ok(())
    }

    fn take_pending_backend_call(&mut self, call: &str) -> bool {
        for entry in &mut self.pending_backend_delegations {
            if let Some(pos) = entry.waiting_calls.iter().position(|c| c == call) {
                let removed = entry.waiting_calls.remove(pos);
                if entry.settled_calls.len() >= MAX_PENDING_DECISIONS {
                    let _ = entry.settled_calls.remove(0);
                }
                entry.settled_calls.push(removed);
                return true;
            }
        }
        if let Some(pos) = self
            .standalone_backend_calls
            .iter()
            .position(|c| c.id == call)
            && let Some(removed) = self.standalone_backend_calls.remove(pos)
        {
            self.remember_backend_call(removed);
            true
        } else {
            false
        }
    }

    fn fail_all_pending_delegations(
        &mut self,
        error: &LiveError,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        let mut delegations = HashSet::new();
        let mut fail = |id: String| -> Result<(), ProviderError> {
            if delegations.insert(id.clone()) {
                out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                    delegation: Some(id),
                    error: error.clone(),
                }))?;
            }
            Ok(())
        };
        while let Some(id) = self.pending_decisions.pop_front() {
            fail(id)?;
        }
        while let Some(entry) = self.pending_backend_delegations.pop_front() {
            fail(entry.id)?;
        }
        self.retired_responses.clear();
        self.standalone_responses.clear();
        self.settled_backend_calls.clear();
        self.standalone_backend_calls.clear();
        self.replies
            .close_calls(CallClosed::Session(error.clone()), out)
    }

    fn finish_decision(
        &mut self,
        id: Option<&str>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if let Some(id) = id.filter(|id| self.replies.waiting_clients().any(|client| client == *id))
        {
            self.replies.cancel(id, CallClosed::Withdrawn, out)?;
        }
        self.maybe_release_held_reply(out)
    }

    /// Resolve a `decision_failed` refusal against the union of distinct
    /// waiting delegation IDs across both native Decisions and client calls
    /// before mutating either store, settling any unique match in both.
    fn fail_named_delegation(&mut self, param: Option<&str>, message: &str) -> Option<String> {
        let mut candidates: Vec<String> = self.pending_decisions.iter().cloned().collect();
        for id in self.replies.waiting_clients() {
            if !candidates.iter().any(|seen| seen == id) {
                candidates.push(id.to_owned());
            }
        }
        if let Some(param) = param.filter(|p| !p.is_empty())
            && candidates.iter().any(|id| id == param)
        {
            self.remove_pending_decision(param);
            return Some(param.to_owned());
        }
        if message.is_empty() {
            return None;
        }
        let mut matched: Option<String> = None;
        for id in candidates {
            if !id.is_empty() && contains_token(message, &id) {
                if matched.is_some() {
                    return None;
                }
                matched = Some(id);
            }
        }
        if let Some(ref id) = matched {
            self.remove_pending_decision(id);
        }
        matched
    }

    fn flush_utterance_on_close(
        &mut self,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if let Some(tracker) = self.utterances.as_mut()
            && let Some((text, why)) = tracker.on_session_close()
        {
            out.emit(LiveEvent::PersonSaid { text, why })?;
        }
        Ok(())
    }

    /// The reply the provider speaks in now. With `next`, a reply that was
    /// cut is not it: that one ends here.
    fn speaking(
        &mut self,
        next: bool,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<u64, ProviderError> {
        let cut = |reply: &u64| next && self.replies.is_cut(*reply);
        if let Some(cut) = self.replies.open().filter(cut) {
            self.end(cut, ReplyEndReason::Cut, out)?;
        }
        if let Some(reply) = self.replies.open() {
            return Ok(reply);
        }
        self.sounded_bytes = 0;
        self.held_for_backend = false;
        let reply = self.replies.start()?;
        out.emit(LiveEvent::ReplyStarted { reply })?;
        Ok(reply)
    }

    fn end(
        &mut self,
        reply: u64,
        why: ReplyEndReason,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        (
            self.quiet,
            self.sounded,
            self.sounded_bytes,
            self.heard,
            self.held_for_backend,
        ) = (0, false, 0, false, false);
        // A delegation outlives the sound of its reply: its answer is said later.
        if let Some(ended) = self.replies.end(reply, ReplyStatus::Completed, why) {
            out.emit(ended)?;
        }
        Ok(())
    }

    fn maybe_release_held_reply(
        &mut self,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if self.held_for_backend
            && self.pending_backend_delegations.is_empty()
            && self.standalone_backend_calls.is_empty()
            && let Some(reply) = self.replies.open()
            && !self.replies.has_waiting_calls(reply)
        {
            self.end(reply, ReplyEndReason::Backend, out)?;
        }
        Ok(())
    }

    /// One frame of the continuous output: sound begins a reply, configurable
    /// silence ends it (unless held for a pending backend delegation), and the
    /// first silence ends one that was cut.
    fn hear(
        &mut self,
        data: bytes::Bytes,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        // A frame of no bytes is neither sound nor silence.
        if data.is_empty() {
            return Ok(());
        }
        let silence_level = self.boundary.silence_level.unwrap_or_else(|| {
            if W::AUDIO == AudioRoute::Track {
                SilenceLevel::TRACK_DEFAULT
            } else {
                self.replies.format.event_silence_floor()
            }
        });
        let silent = self.replies.format.is_silent(&data, silence_level);
        let reply = match (self.replies.open(), silent) {
            (None, true) => return Ok(()),
            (Some(reply), true) => reply,
            // What sounds after the provider heard the person is not the reply that was cut.
            (_, false) => self.speaking(self.heard, out)?,
        };
        let cut = self.replies.is_cut(reply);
        self.quiet = match silent {
            true => self.quiet.saturating_add(data.len() as u64),
            false => {
                self.held_for_backend = false;
                0
            }
        };
        self.sounded |= !silent;
        let mut emitted_non_silent = 0_u64;
        // Silence before a reply first sounds is counted, and is not the reply's audio.
        if self.sounded
            && let Some(chunk) = self.replies.audio(Some(reply), None, data)
        {
            if !silent {
                emitted_non_silent = chunk.data.len() as u64;
            }
            out.emit(LiveEvent::Audio(chunk))?;
        }
        if emitted_non_silent > 0 {
            if self.sounded_bytes == 0 {
                self.substantive_fired = false;
            }
            self.sounded_bytes = self.sounded_bytes.saturating_add(emitted_non_silent);
        }
        if !self.substantive_fired
            && self.sounded_bytes != 0
            && let Some(min_dur) = self.boundary.substantive_after
            && self.replies.format.duration(self.sounded_bytes) >= min_dur
        {
            self.substantive_fired = true;
            if let Some(tracker) = self.utterances.as_mut()
                && let Some((text, why)) = tracker.on_substantive_reply()
            {
                out.emit(LiveEvent::PersonSaid { text, why })?;
            }
        }
        if cut && silent {
            self.end(reply, ReplyEndReason::Cut, out)?;
        } else if self.replies.format.duration(self.quiet) >= self.boundary.silence_ends_after {
            if self.boundary.hold_for_backend
                && (self.replies.has_waiting_calls(reply)
                    || !self.pending_backend_delegations.is_empty()
                    || !self.standalone_backend_calls.is_empty())
            {
                self.held_for_backend = true;
            } else {
                self.end(reply, ReplyEndReason::Silence, out)?;
            }
        }
        Ok(())
    }

    fn handle_error(
        &mut self,
        top_client_event_id: Option<&str>,
        raw_error: Option<&serde_json::value::RawValue>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        let parsed = parse_provider_error(raw_error);
        let wire_id = top_client_event_id
            .or(parsed.client_event_id.as_deref())
            .or(parsed.event_id.as_deref());
        let taken = wire_id
            .and_then(|id| self.ids.parse_wire_id(id))
            .and_then(|cmd| self.receipts.take_meta(cmd).map(|kind| (cmd, kind)));
        let (command, command_kind) = match taken {
            Some((cmd, kind)) => (Some(cmd), Some(kind)),
            None => (None, None),
        };
        let class = self.options.error_policy.classify(
            parsed.code.as_deref(),
            parsed.param.as_deref(),
            &parsed.message,
        );
        let is_decision_failed = parsed.code.as_deref() == Some("decision_failed");
        let error = if class == ErrorClass::Survivable
            && matches!(command_kind, Some(PendingKind::Context))
            && is_size_refusal(parsed.code.as_deref(), &parsed.message)
        {
            LiveError::TooLong {
                limit: parse_size_limit(&parsed.message),
            }
        } else {
            LiveError::Provider {
                code: parsed.code,
                message: parsed.message,
                param: parsed.param,
                class,
            }
        };
        match class {
            ErrorClass::EndsSession => {
                self.flush_utterance_on_close(out)?;
                self.fail_all_pending_delegations(&error, out)?;
                for pending_cmd in self.receipts.drain_all() {
                    out.emit(LiveEvent::Refused {
                        command: pending_cmd,
                        error: error.clone(),
                    })?;
                }
                match command {
                    Some(cmd) => out.emit(LiveEvent::Refused {
                        command: cmd,
                        error,
                    })?,
                    None => out.emit(LiveEvent::Error(error))?,
                }
                self.closing = None;
                out.close(None);
            }
            ErrorClass::Survivable => {
                if is_decision_failed {
                    let matched = match &error {
                        LiveError::Provider { param, message, .. } => {
                            self.fail_named_delegation(param.as_deref(), message)
                        }
                        _ => None,
                    };
                    out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                        delegation: matched.clone(),
                        error: error.clone(),
                    }))?;
                    self.finish_decision(matched.as_deref(), out)?;
                }
                match command {
                    Some(cmd) => out.emit(LiveEvent::Refused {
                        command: cmd,
                        error,
                    })?,
                    None => out.emit(LiveEvent::Error(error))?,
                }
            }
        }
        Ok(())
    }

    fn ask(
        &mut self,
        now: Duration,
        input: LiveInput<GptLiveControl>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Turn {
        if !admitted(W::AUDIO, self.ready, &input, out)? {
            return Ok(ControlFlow::Continue(()));
        }
        match input {
            LiveInput::Media(LiveMedia::Track(data)) if self.ready => self.hear(data, out)?,
            LiveInput::Media(LiveMedia::Audio(samples)) => {
                if self.closing.is_some() {
                    return Ok(ControlFlow::Continue(()));
                }
                let pushed = self.input_track.push(now, samples);
                for queued in pushed.backlogs {
                    out.emit(LiveEvent::InputBacklog { queued })?;
                }
                if let Some((chunk, stale_until)) = pushed.send_now {
                    let append = encode_audio_frame(
                        r#"{"audio":""#,
                        &chunk,
                        r#"","type":"session.input_audio.append"}"#,
                    );
                    send_mic_frame_until(out, stale_until, append)?;
                }
            }
            LiveInput::Media(LiveMedia::Activity(activity)) => {
                if let Some(tracker) = self.utterances.as_mut() {
                    let track_at = self.input_track.position();
                    for (text, why) in tracker.on_activity(now, track_at, activity) {
                        out.emit(LiveEvent::PersonSaid { text, why })?;
                    }
                }
            }
            // A track sounds from the connection's start: what is read before the
            // session is ready is no reply's, and is not counted. The provider
            // decides when the person stopped.
            LiveInput::Media(LiveMedia::Track(_) | LiveMedia::EndOfSpeech) => {}
            LiveInput::Control(command, control) => {
                match self.apply_control(command, now, control, out) {
                    Ok(()) => {}
                    Err(Stop::Refused(error)) => out.emit(LiveEvent::Refused { command, error })?,
                    Err(Stop::Failed(error)) => return Err(error),
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    /// Register the command and its expected acknowledgment before sending.
    fn receipt(
        &mut self,
        command: CommandId,
        now: Duration,
        kind: PendingKind,
    ) -> Result<(), LiveError> {
        self.receipts
            .register_with(command, now, self.options.receipt_deadline, kind)
    }

    /// Apply an admitted control, distinguishing refusal from session failure.
    fn apply_control(
        &mut self,
        command: CommandId,
        now: Duration,
        control: LiveControl<GptLiveControl>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), Stop> {
        match control {
            LiveControl::Text(said) => {
                self.receipt(command, now, PendingKind::Text)?;
                send_typed(
                    out,
                    &TextItemCreate {
                        kind: "response.item.create",
                        client_event_id: &self.ids.wire_id(command),
                        item: TextItem {
                            kind: "message",
                            role: "user",
                            content: [TextPart {
                                kind: "input_text",
                                text: &said,
                            }],
                        },
                    },
                )?;
            }
            // The provider takes no cut: the rest of the reply is held back here.
            LiveControl::Cut { reply, played } => {
                if self.replies.cut(reply, played)?.is_some() {
                    self.replies.cut_calls(reply, out)?;
                    out.emit(LiveEvent::NotTruncated { reply })?;
                }
            }
            LiveControl::ToolResult {
                reply,
                call,
                output,
            } => {
                self.receipts
                    .check_register(command, self.options.receipt_deadline)?;
                self.replies.name(reply, &call)?;
                if self.take_pending_backend_call(&call) {
                    self.receipt(command, now, PendingKind::BackendItem)?;
                    // Responses delegation requires `response.item.create` WITHOUT
                    // `delegation_id`, because the endpoint refuses that field there.
                    send_typed(
                        out,
                        &FunctionCallOutputCreate {
                            kind: "response.item.create",
                            client_event_id: &self.ids.wire_id(command),
                            item: FunctionCallOutputItem {
                                kind: "function_call_output",
                                call_id: &call,
                                output: &output,
                            },
                        },
                    )?;
                } else {
                    self.receipt(command, now, PendingKind::Context)?;
                    send_typed(
                        out,
                        &CommentaryAppend {
                            kind: "session.commentary.append",
                            client_event_id: &self.ids.wire_id(command),
                            delegation_id: Some(&call),
                            content: &output,
                        },
                    )?;
                }
                self.replies.queued(&call, out)?;
                self.maybe_release_held_reply(out)?;
            }
            LiveControl::Native(GptLiveControl::Context {
                channel,
                text,
                about,
            }) => {
                if about.as_deref().is_some_and(|id| id.trim().is_empty()) {
                    return Err(LiveError::Invalid(SetupError::new(
                        "delegation_id",
                        "",
                        "delegation id must not be empty",
                    ))
                    .into());
                }
                self.receipt(command, now, PendingKind::Context)?;
                match channel {
                    ContextChannel::Commentary => {
                        send_typed(
                            out,
                            &CommentaryAppend {
                                kind: context_channel_event(channel),
                                client_event_id: &self.ids.wire_id(command),
                                delegation_id: about.as_deref(),
                                content: &text,
                            },
                        )?;
                        if let Some(ref id) = about
                            && self.replies.waiting_clients().any(|client| client == id)
                        {
                            self.replies.queued(id, out)?;
                            self.maybe_release_held_reply(out)?;
                        }
                    }
                    ContextChannel::Instructions | ContextChannel::Thinking => {
                        send_typed(
                            out,
                            &ContextAppend {
                                kind: context_channel_event(channel),
                                client_event_id: &self.ids.wire_id(command),
                                delegation_id: about.as_deref(),
                                content: &text,
                            },
                        )?;
                    }
                }
            }
            LiveControl::Native(GptLiveControl::AddDecisionItem(item)) => {
                self.receipts
                    .check_register(command, self.options.receipt_deadline)?;
                let wire_id = self.ids.wire_id(command);
                let payload = encode_decision_item(&wire_id, &item)?;
                self.receipt(command, now, PendingKind::AddDecisionItem)?;
                send(out, payload)?;
            }
            LiveControl::Native(GptLiveControl::RemoveDecisionItem(item_id)) => {
                if item_id.trim().is_empty() {
                    return Err(LiveError::Invalid(SetupError::new(
                        "decision_item_id",
                        &item_id,
                        "decision item id must not be empty",
                    ))
                    .into());
                }
                self.receipt(
                    command,
                    now,
                    PendingKind::RemoveDecisionItem(item_id.clone()),
                )?;
                send_typed(
                    out,
                    &DecisionItemDelete {
                        kind: "decision.item.delete",
                        client_event_id: &self.ids.wire_id(command),
                        item_id: &item_id,
                    },
                )?;
            }
            LiveControl::Native(GptLiveControl::Mute(muted)) => {
                self.receipt(command, now, PendingKind::Mute(muted))?;
                send_typed(
                    out,
                    &SimpleCommand {
                        kind: if muted {
                            "session.input_audio.mute"
                        } else {
                            "session.input_audio.unmute"
                        },
                        client_event_id: &self.ids.wire_id(command),
                    },
                )?;
            }
            LiveControl::Native(GptLiveControl::Update(patch)) => {
                self.receipts
                    .check_register(command, self.options.receipt_deadline)?;
                let session = encode_session_patch(&patch)?;
                self.receipt(command, now, PendingKind::Update)?;
                send(
                    out,
                    json!({
                        "type": "session.update",
                        "client_event_id": self.ids.wire_id(command),
                        "session": session,
                    }),
                )?;
            }
            LiveControl::Native(GptLiveControl::Describe) => {
                self.receipt(command, now, PendingKind::Describe)?;
                send(
                    out,
                    json!({
                        "type": "session.update",
                        "client_event_id": self.ids.wire_id(command),
                        "session": {},
                    }),
                )?;
            }
            LiveControl::Native(GptLiveControl::BackendItem(item)) => {
                let valid_item = item
                    .as_object()
                    .and_then(|obj| obj.get("type"))
                    .and_then(Value::as_str)
                    .is_some_and(|kind| !kind.trim().is_empty());
                if !valid_item {
                    let kind = match &item {
                        Value::Object(_) => "object missing non-empty `type`",
                        Value::Null => "null",
                        Value::Bool(_) => "bool",
                        Value::Number(_) => "number",
                        Value::String(_) => "string",
                        Value::Array(_) => "array",
                    };
                    return Err(LiveError::Invalid(SetupError::new(
                        "backend_item",
                        kind,
                        "backend item must be a JSON object with a non-empty string `type`",
                    ))
                    .into());
                }
                self.receipt(command, now, PendingKind::BackendItem)?;
                send_typed(
                    out,
                    &RawItemCreate {
                        kind: "response.item.create",
                        client_event_id: &self.ids.wire_id(command),
                        item: &item,
                    },
                )?;
            }
            LiveControl::Native(GptLiveControl::RunBackend) => {
                self.receipt(command, now, PendingKind::RunBackend)?;
                send_typed(
                    out,
                    &SimpleCommand {
                        kind: "response.create",
                        client_event_id: &self.ids.wire_id(command),
                    },
                )?;
            }
            LiveControl::Close if self.ready => {
                if self.closing.is_some() {
                    return Ok(());
                }
                out.send(LiveLane::Control, r#"{"type":"session.close"}"#.to_owned())?;
                self.closing = Some(now.saturating_add(self.options.close_wait));
            }
            // Before the session started there is none to close: the link is closed.
            LiveControl::Close => {
                self.replies.close_calls(CallClosed::LocalClose, out)?;
                out.close(None);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

pub(super) fn item_envelope_has_audio(obj: &serde_json::Map<String, Value>) -> bool {
    obj.get("item")
        .and_then(|item| item.get("content"))
        .and_then(Value::as_array)
        .is_some_and(|parts| {
            parts.iter().any(|part| {
                part.as_object().is_some_and(|p| {
                    p.get("audio")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty())
                        || matches!(
                            p.get("type").and_then(Value::as_str),
                            Some("input_audio" | "audio" | "output_audio")
                        )
                })
            })
        })
}
