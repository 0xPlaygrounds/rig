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

use indexmap::IndexMap;
use serde_json::{Value, json};

use super::OpenAIConfig;
use super::realtime::{ParsedProviderError, parse_provider_error};
use crate::error::{EncodeError, LinkError, ProviderError};
use crate::http_client::{NoBody, Request};
#[cfg(test)]
use crate::live::encode;
use crate::live::{
    Answer, AudioFormat, AudioRoute, CallClosed, CommandId, CommandIds, CutSupport,
    DEFAULT_CLOSE_WAIT, ErrorClass, ErrorMatch, ErrorPolicy, InputTrack, InputTrackState,
    LiveCapabilities, LiveChannel, LiveControl, LiveError, LiveEvent, LiveInput, LiveLane,
    LiveLimits, LiveMachine, LiveMedia, LiveOptions, LiveSetup, LiveSideband, LiveSocket, LiveWire,
    Offer, RawFrame, Receipt, Receipts, Replies, ReplyBoundary, ReplyEndReason, ReplyStatus,
    SetupError, SilenceLevel, TrackAt, TranscriptFilter, UtteranceTracker, Utterances, Voice,
    admitted, closed, contains_token, decode, encode_audio_frame, filter_fragment, parse_object,
    send, send_mic_frame_until, send_typed, text,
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

fn nonempty(value: Option<&str>) -> Option<String> {
    value.filter(|s| !s.is_empty()).map(str::to_owned)
}

fn remember<T>(recent: &mut VecDeque<T>, entry: T) {
    if recent.len() == MAX_PENDING_DECISIONS {
        recent.pop_front();
    }
    recent.push_back(entry);
}

enum DecisionMatch {
    Fresh,
    CheckedAlias,
    Replay,
}

/// Kind of in-flight receipted command, stored inside the bounded [`Receipts`]
/// table so eviction, timeout, refusal, and ack-kind matching stay unified.
#[derive(Clone, Debug, Eq, PartialEq)]
enum PendingKind {
    Text,
    Context(ContextChannel),
    AddDecisionItem,
    RemoveDecisionItem(String),
    Mute(bool),
    Update,
    BackendItem,
    /// Only a delegation ready to resume at admission can own the run.
    RunBackend(Option<String>),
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
    /// Rounds in binding order for retirement.
    response_ids: IndexMap<String, BackendRound>,
    waiting_calls: Vec<String>,
    settled_calls: VecDeque<String>,
}

#[derive(Clone, Copy, Debug)]
struct BackendRound {
    tools: bool,
    terminal: BackendTerminal,
}

/// A provisional round can still acquire an owner. A standalone completion
/// can only be followed by withdrawal of its outstanding tools.
#[derive(Clone, Copy)]
enum ResponseEnd {
    Provisional {
        through: Option<CommandId>,
        round: BackendRound,
    },
    Standalone,
    Retired,
}

struct BackendCall {
    id: String,
    response: Option<String>,
}

#[derive(Clone, Copy)]
enum BackendTarget {
    Delegation(usize),
    Standalone,
    Provisional,
    Ignore,
}

/// The GPT Live machine.
///
/// A receipt needs the command's canonical wire id and a matching acknowledgment.
/// Text accepts `response.item.created` or `session.thinking.appended`. Backend
/// items accept only the former. Context requires its own channel. Describe and
/// Update both send `session.update`. Decision items accept both `decision.item`
/// and `session.decision_item` prefixes. A mismatch leaves the receipt pending.
/// `session.closed` retires outstanding receipts without refusals. Their
/// deadlines cannot emit timeouts after [`LiveEvent::Ended`].
///
/// Backend response ids must be unique. The last 256 terminal ids suppress
/// replays, with active calls retained independently. Anonymous failures never
/// select a delegation by elimination. A matching receipt for an already
/// outstanding run can establish ownership after the terminal. Without a
/// matching id or a unique eligible delegation, ownership remains unresolved.
/// If an unresolved terminal rolls out of the window, an outstanding run
/// that could have owned it fails the session on receipt of an unknown id.
///
/// The first terminal wins per event and per delegation within the last 256
/// identifiable native decisions, including evictions. A replay may supply a
/// missing id without extending the window. It cannot replace a known id or
/// join two outcomes. An event-only terminal does not answer a pending
/// delegation with configured questions. A later completion naming both ids
/// that passes those checks emits the delegation's first result, using only
/// the checked payload. A failed replay leaves that delegation pending.
/// Diagnostic hints never establish aliases.
/// Conflicting envelope and nested delegations are ignored.
/// The nested event id takes precedence over the envelope id. Trigger and
/// transcript metadata alone do not identify an evaluation.
///
/// Only fresh provider failures apply the session's error policy. A fatal native
/// failure flushes the utterance, reports the triggering decision and remaining
/// delegations, closes calls, refuses pending commands in admission order, then
/// reports the session error and requests link close.
/// Local decision decode failures are survivable and never use diagnostic text
/// to select a delegation.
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
    decision_source_limit: usize,
    pending_decisions: VecDeque<String>,
    settled_decisions: VecDeque<DecisionId>,
    pending_backend_delegations: VecDeque<BackendDelegation>,
    response_ends: IndexMap<String, ResponseEnd>,
    lost_terminal_through: Option<CommandId>,
    /// Responses a receipted `RunBackend` began outside every delegation.
    standalone_responses: VecDeque<String>,
    standalone_backend_calls: Vec<BackendCall>,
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
            decision_source_limit: 0,
            pending_decisions: VecDeque::new(),
            settled_decisions: VecDeque::new(),
            pending_backend_delegations: VecDeque::new(),
            standalone_responses: VecDeque::new(),
            response_ends: IndexMap::new(),
            lost_terminal_through: None,
            standalone_backend_calls: Vec::new(),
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

    /// Retain sensitive original JSON for completed decisions when their answer
    /// tokens total at most `limit` bytes per event. Zero (default) disables this.
    #[must_use]
    pub fn with_decision_source_limit(mut self, limit: usize) -> Self {
        self.decision_source_limit = limit;
        self
    }

    /// Override the [`ErrorPolicy`] for both `error` and `decision.failed`.
    /// Native failures without a provider code use `decision_failed`.
    #[must_use]
    pub fn with_error_policy(mut self, policy: ErrorPolicy) -> Self {
        self.options.error_policy = policy;
        self
    }

    /// Set the deadline for command receipts before emitting
    /// [`LiveError::ReceiptTimedOut`]. `None` uses the best-effort rolling
    /// window described by [`LiveOptions::receipt_deadline`].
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
    ContextAppend, DecisionId, DecisionItemDelete, DecodedDecision, GptConfig, GptLiveFrame,
    GptLiveSession, ItemCreate, MAX_APPEND_TOKENS, MAX_HISTORY_ITEMS, MAX_INSTRUCTION_TOKENS,
    ResponseItem, SimpleCommand, TextPart, context_channel_event, decode_decision_frame,
    decode_session_snapshot, decode_transport_event, decode_usage_event, encode_decision_item,
    encode_session_patch, is_size_refusal, parse_size_limit, start_with_history, startup_session,
    validate_setup, validate_setup_for_wire,
};

impl<W: LiveWire> LiveMachine for GptLive<W> {
    type NativeControl = GptLiveControl;
    type NativeEvent = GptLiveEvent;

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
            limits: LiveLimits {
                max_instruction_tokens: Some(MAX_INSTRUCTION_TOKENS),
                max_append_tokens: Some(MAX_APPEND_TOKENS),
                max_history_items: Some(MAX_HISTORY_ITEMS),
                min_output_tokens: Some(OutputTokens::MIN),
            },
            ..LiveCapabilities::for_wire::<W>(
                CutSupport::LocalOnly,
                GptLive::SUPPORTED_INPUT_FORMATS,
                self.replies.format,
                self.replies.format,
            )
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
        self.replies.finish_turn(turn, out)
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
                let close_err = LiveError::from_close(close.as_ref());
                self.shutdown(&close_err, None, out)?;
                return closed(close, out);
            }
            Input::Failed(error) => {
                let fail_err = LiveError::abnormal("link failed");
                self.shutdown(&fail_err, None, out)?;
                return Err(error);
            }
            Input::Tick => {
                self.receipts.expire(now, out)?;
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
                    let timeout_err = LiveError::abnormal("close timed out");
                    self.shutdown(&timeout_err, None, out)?;
                    return Err(LinkError::CloseTimedOut(self.options.close_wait).into());
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Lane(..) | Input::Datagram(_) => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let Some(event) = parse_object::<GptLiveFrame<'_>>(&frame)
            .or_else(|err| wire::decision_route(&frame).map(Some).ok_or(err))?
        else {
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
                let response = nonempty(
                    delegation
                        .response_id
                        .as_option()
                        .or(event.response_id.as_option()),
                );
                let mut client_reply = None;
                let evicted = match target {
                    DelegationTarget::Client => {
                        if self.settled_backend_call(call)
                            || ((self.replies.made(call) || self.decided(call))
                                && !self.replies.awaits_backend(call))
                        {
                            return Ok(ControlFlow::Continue(()));
                        }
                        client_reply = Some(self.speaking(true, out)?);
                        None
                    }
                    DelegationTarget::Decisions => {
                        if self.pending_decisions.iter().any(|id| id == call) || self.decided(call)
                        {
                            return Ok(ControlFlow::Continue(()));
                        }
                        let evicted = if self.pending_decisions.len() == MAX_PENDING_DECISIONS {
                            let id = self.pending_decisions.pop_front();
                            let terminal = DecisionId {
                                delegation: id.clone(),
                                event: None,
                            };
                            remember(&mut self.settled_decisions, terminal);
                            id
                        } else {
                            None
                        };
                        self.pending_decisions.push_back(call.to_owned());
                        evicted
                    }
                    DelegationTarget::Responses => {
                        if matches!(
                            self.response_owner(
                                Some(call),
                                response.as_deref(),
                                None,
                                BackendTerminal::None,
                            ),
                            Some(BackendTarget::Ignore)
                        ) {
                            return Ok(ControlFlow::Continue(()));
                        }
                        let pending = &self.pending_backend_delegations;
                        let known = pending.iter().position(|d| d.id == call);
                        let evicted = if known.is_none() && pending.len() == MAX_PENDING_DECISIONS {
                            self.retire_backend(0, CallClosed::Evicted, out)?
                        } else {
                            None
                        };
                        let idx = known.unwrap_or_else(|| {
                            let idx = self.pending_backend_delegations.len();
                            self.pending_backend_delegations
                                .push_back(BackendDelegation {
                                    id: call.to_owned(),
                                    ..BackendDelegation::default()
                                });
                            idx
                        });
                        if let Some(id) = response.as_deref() {
                            self.bind_response(idx, id, false, BackendTerminal::None)?;
                        }
                        evicted
                    }
                    _ => None,
                };
                if let Some(id) = evicted {
                    out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                        delegation: Some(id),
                        error: LiveError::TooManyPendingCommands {
                            limit: MAX_PENDING_DECISIONS,
                        },
                    }))?;
                }
                out.emit(LiveEvent::Native(GptLiveEvent::Delegated {
                    delegation: call.to_owned(),
                    target,
                    reply: self.replies.open(),
                    response,
                }))?;
                if let Some(reply) = client_reply
                    && let Some(called) = self.replies.call(reply, (call, ""), String::new())?
                {
                    out.emit(called)?;
                }
            }
            "response.event" => {
                let delegation = nonempty(event.delegation_id.as_option());
                let top_response = nonempty(event.response_id.as_option());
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
                    let run = match &decoded.event {
                        BackendEvent::Lifecycle { kind, .. } if kind == "response.created" => {
                            self.accept_run(&event, out)?
                        }
                        _ => None,
                    };
                    let response_id = decoded.response.clone();
                    let delegation = decoded.delegation.clone();
                    let terminal = decoded.terminal;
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
                    let target_idx = match self.backend_event(
                        delegation.as_deref(),
                        response_id.as_deref(),
                        terminal,
                        run,
                        backend_call.is_some(),
                        out,
                    )? {
                        BackendTarget::Delegation(idx) => Some(idx),
                        BackendTarget::Standalone | BackendTarget::Provisional => None,
                        BackendTarget::Ignore => return Ok(ControlFlow::Continue(())),
                    };
                    if let Some((call, name, arguments)) = backend_call {
                        let reply = self.speaking(true, out)?;
                        if let Some(called) =
                            self.replies
                                .backend_call(reply, (&call, &name), arguments)?
                        {
                            self.record_backend_call(target_idx, response_id, call, out)?;
                            out.emit(called)?;
                        }
                    }
                }
            }
            "response.created" => {
                let outer = event.response_id.as_option().filter(|id| !id.is_empty());
                let body = event
                    .response
                    .0
                    .as_ref()
                    .and_then(|r| r.id.as_option())
                    .filter(|id| !id.is_empty());
                if matches!((outer, body), (Some(a), Some(b)) if a != b) {
                    return Ok(ControlFlow::Continue(()));
                }
                let run = self.accept_run(&event, out)?;
                let delegation = event.delegation_id.as_option().filter(|id| !id.is_empty());
                if run.is_some() || delegation.is_some() {
                    self.backend_event(
                        delegation,
                        outer.or(body),
                        BackendTerminal::None,
                        run,
                        false,
                        out,
                    )?;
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
                let code = nonempty(event.code.as_option());
                let message = event.message.into_owned();
                out.emit(LiveEvent::Native(GptLiveEvent::Info { code, message }))?;
            }
            "decision.event" | "decision.completed" | "decision.failed" => {
                let questions = |id: &str| match &self.config.delegation {
                    Delegation::Decisions { questions, .. }
                        if self.pending_decisions.iter().any(|pending| pending == id) =>
                    {
                        Some(questions.as_slice())
                    }
                    _ => None,
                };
                let decoded = decode_decision_frame(
                    event.kind.as_str(),
                    &frame,
                    self.decision_source_limit,
                    questions,
                );
                match decoded {
                    DecodedDecision::Completed {
                        id,
                        trigger,
                        source,
                        decision,
                    } => {
                        let matched = self.decision_match(&id, true, out)?;
                        if matches!(matched, DecisionMatch::Replay) {
                            return Ok(ControlFlow::Continue(()));
                        }
                        out.emit(LiveEvent::Native(GptLiveEvent::Decided {
                            delegation: id.delegation.clone(),
                            trigger,
                            source,
                            decision,
                        }))?;
                        if matches!(matched, DecisionMatch::Fresh) {
                            self.finish_decision(id, out)?;
                        } else {
                            self.finish_delegation(id.delegation.as_deref(), out)?;
                        }
                    }
                    DecodedDecision::Failed {
                        id,
                        code,
                        message,
                        param,
                    } => {
                        let error = ParsedProviderError {
                            code,
                            message,
                            param,
                            ..Default::default()
                        };
                        self.handle_error(&event, Some(id), error, out)?;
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
            "session.muted" | "session.unmuted" => {
                let muted = event.kind.as_str() == "session.muted";
                self.accept(&event, out, |k| *k == PendingKind::Mute(muted))?;
                out.emit(LiveEvent::Native(GptLiveEvent::Muted(muted)))?;
            }
            "session.updated" => {
                let command = self
                    .accept(&event, out, |k| *k == PendingKind::Update)?
                    .map(|(command, _)| command);
                let snapshot = event.session.and_then(decode_session_snapshot);
                if command.is_some() || snapshot.is_some() {
                    out.emit(LiveEvent::Native(GptLiveEvent::Described {
                        command,
                        snapshot,
                    }))?;
                }
            }
            "decision.item.created"
            | "session.decision_item.created"
            | "decision.item.deleted"
            | "session.decision_item.deleted" => {
                let created = event.kind.as_str().ends_with(".created");
                let item = event
                    .item_id
                    .as_option()
                    .or_else(|| event.item.0.as_ref().and_then(|i| i.id.as_option()))
                    .filter(|id| !id.is_empty());
                if let Some((command, kind)) = self.accept(&event, out, |kind| match kind {
                    PendingKind::AddDecisionItem => created,
                    PendingKind::RemoveDecisionItem(_) => !created,
                    _ => false,
                })? {
                    let item = item.map(str::to_owned);
                    out.emit(LiveEvent::Native(match kind {
                        PendingKind::RemoveDecisionItem(tracked) => {
                            GptLiveEvent::DecisionItemRemoved {
                                command,
                                item: item.unwrap_or(tracked),
                            }
                        }
                        _ => GptLiveEvent::DecisionItemAdded { command, item },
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
                use ContextChannel::{Commentary, Instructions, Thinking};
                use PendingKind::{BackendItem, Context, Text};
                self.accept(&event, out, |kind| {
                    matches!(
                        (event.kind.as_str(), kind),
                        ("session.commentary.appended", Context(Commentary))
                            | ("session.instructions.appended", Context(Instructions))
                            | ("session.thinking.appended", Context(Thinking) | Text)
                            | ("response.item.created", BackendItem | Text)
                    )
                })?;
            }
            "session.closed" => {
                let reason = event.reason.into_owned();
                let close_err = LiveError::Closed {
                    code: 1000,
                    reason: reason.clone(),
                };
                self.shutdown(&close_err, None, out)?;
                self.receipts = Receipts::default();
                if let Some(snapshot) = event.session.and_then(decode_session_snapshot) {
                    out.emit(LiveEvent::Native(GptLiveEvent::Described {
                        command: None,
                        snapshot: Some(snapshot),
                    }))?;
                }
                // The provider sends no close frame: this side's close ends the link.
                out.emit(LiveEvent::Ended(reason))?;
                out.close(None);
            }
            "error" => self.handle_error(&event, None, parse_provider_error(event.error), out)?,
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
        matches: impl Fn(&PendingKind) -> bool,
    ) -> Result<Option<(CommandId, PendingKind)>, ProviderError> {
        let wire = event.client_event_id.as_str();
        let Some((command, kind)) = self
            .ids
            .parse_wire_id(wire)
            .and_then(|id| self.receipts.take(|cmd, kind| cmd == id && matches(kind)))
        else {
            return Ok(None);
        };
        let receipt = Receipt {
            event_id: nonempty(event.event_id.as_option()),
            start_ms: event.start_ms.0,
            end_ms: event.end_ms.0,
        };
        out.emit(LiveEvent::Accepted { command, receipt })?;
        Ok(Some((command, kind)))
    }

    fn accept_run(
        &mut self,
        event: &GptLiveFrame<'_>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<Option<(CommandId, BackendTarget)>, ProviderError> {
        let run = |kind: &PendingKind| matches!(kind, PendingKind::RunBackend(_));
        let Some((cmd, PendingKind::RunBackend(resume))) = self.accept(event, out, run)? else {
            return Ok(None);
        };
        let pending = &self.pending_backend_delegations;
        let owner = resume.and_then(|id| pending.iter().position(|d| d.id == id));
        let target = owner.map_or(BackendTarget::Standalone, BackendTarget::Delegation);
        Ok(Some((cmd, target)))
    }

    /// A terminal cannot start new work. A run already pending when it arrived
    /// can supply the missing owner, as can a declaration for a tool round.
    fn response_owner(
        &self,
        delegation: Option<&str>,
        response: Option<&str>,
        run: Option<(CommandId, BackendTarget)>,
        terminal: BackendTerminal,
    ) -> Option<BackendTarget> {
        use BackendTarget::{Delegation, Ignore, Provisional, Standalone};
        let id = response?;
        let failed = terminal == BackendTerminal::Failed;
        let standalone = if delegation.is_some() {
            Ignore
        } else {
            Standalone
        };
        if let Some(end) = self.response_ends.get(id) {
            return match *end {
                ResponseEnd::Provisional { through, round } => {
                    if let Some((cmd, target)) = run {
                        return Some(if Some(cmd) <= through { target } else { Ignore });
                    }
                    if round.terminal == BackendTerminal::Completed {
                        if delegation.is_some() && round.tools {
                            return None;
                        }
                        if failed && delegation.is_none() {
                            return Some(Provisional);
                        }
                    }
                    Some(Ignore)
                }
                ResponseEnd::Standalone if failed => Some(standalone),
                _ => Some(Ignore),
            };
        }
        if self.standalone_responses.iter().any(|r| r == id) {
            return Some(standalone);
        }
        let (idx, owner) = self
            .pending_backend_delegations
            .iter()
            .enumerate()
            .find(|(_, d)| d.response_ids.contains_key(id))?;
        let round = owner.response_ids.get(id)?;
        if delegation.is_some_and(|name| owner.id != name)
            || (!failed && round.terminal == BackendTerminal::Completed)
        {
            return Some(Ignore);
        }
        Some(Delegation(idx))
    }

    /// Transfer the entire provisional round, including any answered calls.
    fn bind_response(
        &mut self,
        idx: usize,
        id: &str,
        tool: bool,
        terminal: BackendTerminal,
    ) -> Result<BackendRound, ProviderError> {
        let Some(owner) = self.pending_backend_delegations.get_mut(idx) else {
            return Ok(BackendRound {
                tools: tool,
                terminal,
            });
        };
        if let Some(round) = owner.response_ids.get_mut(id) {
            round.tools |= tool;
            round.terminal = terminal;
            return Ok(*round);
        }
        if owner.response_ids.len() >= MAX_PENDING_DECISIONS {
            return Err(ProviderError::Response(
                "too many backend responses for one delegation".into(),
            ));
        }
        let mut round = BackendRound {
            tools: tool,
            terminal,
        };
        if let Some(ResponseEnd::Provisional { round: prior, .. }) =
            self.response_ends.shift_remove(id)
            && terminal != BackendTerminal::Failed
        {
            round = prior;
        }
        let owned = |c: &mut BackendCall| c.response.as_deref() == Some(id);
        for call in self.standalone_backend_calls.extract_if(.., owned) {
            round.tools = true;
            owner.waiting_calls.push(call.id);
        }
        self.settled_backend_calls.retain(|c| {
            if c.response.as_deref() != Some(id) {
                return true;
            }
            round.tools = true;
            remember(&mut owner.settled_calls, c.id.clone());
            false
        });
        owner.response_ids.insert(id.to_owned(), round);
        Ok(round)
    }

    fn pending_runs(&self) -> impl Iterator<Item = (CommandId, Option<&str>)> {
        self.receipts
            .pending()
            .filter_map(|(cmd, kind)| match kind {
                PendingKind::RunBackend(name) => Some((cmd, name.as_deref())),
                _ => None,
            })
    }

    /// Both creation envelopes and streamed events use the same ownership and
    /// settlement rules. Never infer a withdrawal or guess between pending runs.
    fn backend_event(
        &mut self,
        delegation: Option<&str>,
        response: Option<&str>,
        mut terminal: BackendTerminal,
        run: Option<(CommandId, BackendTarget)>,
        tool: bool,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<BackendTarget, ProviderError> {
        use BackendTarget::{Delegation, Ignore, Provisional, Standalone};
        let pending = &self.pending_backend_delegations;
        let owns = |c: &BackendCall| response.is_some() && c.response.as_deref() == response;
        let tools = || {
            self.standalone_backend_calls.iter().any(owns)
                || self.settled_backend_calls.iter().any(owns)
        };
        if let (Some(name), Some((_, target))) = (delegation, run)
            && !matches!(target, Delegation(i) if pending.get(i).is_some_and(|d| d.id == name))
        {
            return Ok(Ignore);
        }
        let target = if let Some(known) = self.response_owner(delegation, response, run, terminal) {
            known
        } else if let Some((cmd, target)) = run {
            if response.is_some() && Some(cmd) <= self.lost_terminal_through {
                return Err(ProviderError::Response(
                    "backend run outlived its response history".into(),
                ));
            }
            target
        } else if let Some(name) = delegation {
            pending
                .iter()
                .position(|d| d.id == name)
                .map_or(Provisional, Delegation)
        } else if terminal != BackendTerminal::Failed
            && pending.len() == 1
            && pending.front().is_some_and(|d| {
                self.pending_runs()
                    .all(|(_, name)| name == Some(d.id.as_str()))
            })
            && !tools()
        {
            Delegation(0)
        } else {
            Provisional
        };
        match target {
            Ignore => return Ok(Ignore),
            Delegation(idx) => {
                let round = match response {
                    Some(id) => self.bind_response(idx, id, tool, terminal)?,
                    None => BackendRound {
                        tools: tool,
                        terminal,
                    },
                };
                terminal = round.terminal;
                if tool && terminal != BackendTerminal::None {
                    return Ok(Ignore);
                }
                let complete = terminal == BackendTerminal::Completed
                    && !round.tools
                    && self
                        .pending_backend_delegations
                        .get(idx)
                        .is_some_and(|d| d.waiting_calls.is_empty());
                if terminal == BackendTerminal::Failed || complete {
                    self.retire_backend(idx, CallClosed::Withdrawn, out)?;
                }
            }
            Standalone | Provisional => {
                let Some(id) = response else {
                    return Ok(target);
                };
                if delegation.is_some() && self.response_ends.contains_key(id) {
                    return Ok(Ignore);
                }
                if terminal == BackendTerminal::None {
                    if matches!(target, Standalone) && run.is_some() {
                        self.confirm_standalone(id)?;
                    }
                    return Ok(target);
                }
                let end = if matches!(target, Standalone) {
                    self.standalone_responses.retain(|r| r != id);
                    if terminal == BackendTerminal::Failed {
                        ResponseEnd::Retired
                    } else {
                        ResponseEnd::Standalone
                    }
                } else if delegation.is_some() {
                    ResponseEnd::Retired
                } else {
                    let through = match self.response_ends.get(id) {
                        Some(ResponseEnd::Provisional { through, .. }) => *through,
                        _ => self.pending_runs().map(|(cmd, _)| cmd).max(),
                    };
                    ResponseEnd::Provisional {
                        through,
                        round: BackendRound {
                            tools: tools(),
                            terminal,
                        },
                    }
                };
                if terminal == BackendTerminal::Failed {
                    for call in self.standalone_backend_calls.extract_if(.., |c| owns(c)) {
                        self.replies.cancel(&call.id, CallClosed::Withdrawn, out)?;
                        remember(&mut self.settled_backend_calls, call);
                    }
                }
                self.end_response(id.to_owned(), end);
            }
        }
        if terminal != BackendTerminal::None {
            self.maybe_release_held_reply(out)?;
        }
        Ok(target)
    }

    fn confirm_standalone(&mut self, id: &str) -> Result<(), ProviderError> {
        if let Some(end) = self.response_ends.get_mut(id) {
            *end = ResponseEnd::Standalone;
        } else if !self.standalone_responses.iter().any(|r| r == id) {
            if self.standalone_responses.len() >= MAX_PENDING_DECISIONS {
                return Err(ProviderError::Response(
                    "too many outstanding standalone backend responses".into(),
                ));
            }
            self.standalone_responses.push_back(id.to_owned());
        }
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
        // Keep the command receiptable, but never resume a later owner of this name.
        for kind in self.receipts.metadata_mut() {
            if let PendingKind::RunBackend(resume) = kind
                && resume.as_ref() == Some(&entry.id)
            {
                *resume = None;
            }
        }
        for call in &entry.waiting_calls {
            self.replies.cancel(call, why.clone(), out)?;
        }
        for id in entry.settled_calls.into_iter().chain(entry.waiting_calls) {
            remember(
                &mut self.settled_backend_calls,
                BackendCall { id, response: None },
            );
        }
        for id in entry.response_ids.into_keys() {
            self.end_response(id, ResponseEnd::Retired);
        }
        Ok(Some(entry.id))
    }

    /// Replacement never refreshes FIFO order. At most one additional entry
    /// per outstanding call survives beyond the replay window.
    fn end_response(&mut self, id: String, end: ResponseEnd) {
        self.response_ends.insert(id, end);
        let old = self
            .response_ends
            .len()
            .saturating_sub(MAX_PENDING_DECISIONS);
        for pos in (0..old).rev() {
            if let Some((id, _)) = self.response_ends.get_index(pos)
                && !self
                    .standalone_backend_calls
                    .iter()
                    .any(|c| c.response.as_ref() == Some(id))
                && let Some((_, ResponseEnd::Provisional { through, .. })) =
                    self.response_ends.shift_remove_index(pos)
            {
                self.lost_terminal_through = self.lost_terminal_through.max(through);
            }
        }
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
        response_id: Option<String>,
        call: String,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if let Some(idx) = target_idx
            && let Some(entry) = self.pending_backend_delegations.get_mut(idx)
        {
            entry.waiting_calls.push(call);
            return Ok(());
        }
        if self.standalone_backend_calls.len() >= MAX_PENDING_DECISIONS {
            let evicted = self.standalone_backend_calls.remove(0);
            self.replies.cancel(&evicted.id, CallClosed::Evicted, out)?;
            remember(&mut self.settled_backend_calls, evicted);
        }
        self.standalone_backend_calls.push(BackendCall {
            id: call,
            response: response_id,
        });
        Ok(())
    }

    fn take_pending_backend_call(&mut self, call: &str) {
        for entry in &mut self.pending_backend_delegations {
            if let Some(pos) = entry.waiting_calls.iter().position(|c| c == call) {
                let removed = entry.waiting_calls.remove(pos);
                remember(&mut entry.settled_calls, removed);
                return;
            }
        }
        if let Some(pos) = self
            .standalone_backend_calls
            .iter()
            .position(|c| c.id == call)
        {
            let removed = self.standalone_backend_calls.remove(pos);
            remember(&mut self.settled_backend_calls, removed);
        }
    }

    fn shutdown(
        &mut self,
        error: &LiveError,
        native: Option<DecisionId>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        self.closing = None;
        if let Some(tracker) = self.utterances.as_mut()
            && let Some((text, why)) = tracker.on_session_close()
        {
            out.emit(LiveEvent::PersonSaid { text, why })?;
        }
        let mut seen = HashSet::new();
        let backend = self.pending_backend_delegations.drain(..).map(|d| d.id);
        let pending = self.pending_decisions.drain(..).chain(backend).map(Some);
        for delegation in native.into_iter().map(|id| id.delegation).chain(pending) {
            if seen.insert(delegation.clone()) {
                out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                    delegation,
                    error: error.clone(),
                }))?;
            }
        }
        self.settled_decisions.clear();
        self.response_ends.clear();
        self.standalone_responses.clear();
        self.settled_backend_calls.clear();
        self.standalone_backend_calls.clear();
        self.replies
            .close_calls(CallClosed::Session(error.clone()), out)
    }

    fn decided(&self, id: &str) -> bool {
        self.settled_decisions
            .iter()
            .any(|d| d.delegation.as_deref() == Some(id))
    }

    fn decision_match(
        &mut self,
        id: &DecisionId,
        checked_completion: bool,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<DecisionMatch, ProviderError> {
        let mut matches = self.settled_decisions.iter_mut().filter(|seen| {
            (id.delegation.is_some() && seen.delegation == id.delegation)
                || (id.event.is_some() && seen.event == id.event)
        });
        let Some(seen) = matches.next() else {
            return Ok(DecisionMatch::Fresh);
        };
        // Two matches would splice together independent terminals.
        if matches.next().is_none() {
            if seen.event.is_none() {
                seen.event.clone_from(&id.event);
            } else if seen.delegation.is_none()
                && let Some(name) = &id.delegation
            {
                // Only the replay could have been checked against this question set.
                if matches!(self.config.delegation, Delegation::Decisions { .. })
                    && self.pending_decisions.contains(name)
                {
                    if !checked_completion {
                        return Ok(DecisionMatch::Replay);
                    }
                    seen.delegation.clone_from(&id.delegation);
                    return Ok(DecisionMatch::CheckedAlias);
                }
                seen.delegation.clone_from(&id.delegation);
                self.finish_delegation(Some(name), out)?;
            }
        }
        Ok(DecisionMatch::Replay)
    }

    fn finish_decision(
        &mut self,
        id: DecisionId,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        self.finish_delegation(id.delegation.as_deref(), out)?;
        if id.delegation.is_some() || id.event.is_some() {
            remember(&mut self.settled_decisions, id);
        }
        Ok(())
    }

    fn finish_delegation(
        &mut self,
        name: Option<&str>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if let Some(name) = name {
            self.pending_decisions.retain(|d| d != name);
            if self.replies.waiting_clients().any(|client| client == name) {
                self.replies.cancel(name, CallClosed::Withdrawn, out)?;
            }
        }
        self.maybe_release_held_reply(out)
    }

    /// Include recent terminals so a late refusal cannot be reassigned to a survivor.
    fn named_delegation(&self, param: Option<&str>, message: &str) -> Option<String> {
        let recent = self
            .settled_decisions
            .iter()
            .filter_map(|d| d.delegation.as_deref());
        let candidates = self
            .pending_decisions
            .iter()
            .map(String::as_str)
            .chain(self.replies.waiting_clients())
            .chain(recent);
        let mut matched = None;
        let mut ambiguous = false;
        for id in candidates {
            if param == Some(id) {
                return Some(id.to_owned());
            }
            if contains_token(message, id) {
                ambiguous |= matched.is_some_and(|previous| previous != id);
                matched = Some(id);
            }
        }
        matched.filter(|_| !ambiguous).map(str::to_owned)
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
        event: &GptLiveFrame<'_>,
        native: Option<DecisionId>,
        parsed: ParsedProviderError,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        let ParsedProviderError {
            code,
            message,
            param,
            client_event_id,
            event_id,
        } = parsed;
        let generic = native.is_none();
        let local = native.is_some() && code.is_none();
        let class = if local {
            ErrorClass::Survivable
        } else {
            self.options
                .error_policy
                .classify(code.as_deref(), param.as_deref(), &message)
        };
        let mut decision = native.or_else(|| {
            (code.as_deref() == Some("decision_failed")).then(|| DecisionId {
                delegation: nonempty(event.delegation_id.as_option()),
                event: nonempty(event.event_id.as_option()),
            })
        });
        if !local
            && let Some(id) = &mut decision
            && id.delegation.is_none()
            && !(id.event.is_some() && self.settled_decisions.iter().any(|d| d.event == id.event))
            && let Some(name) = self.named_delegation(param.as_deref(), &message)
        {
            // A diagnostic may identify a refusal, but cannot link two wire ids.
            id.delegation = Some(name);
            id.event = None;
        }
        let error = LiveError::Provider {
            code: if local {
                Some("decode_error".into())
            } else {
                code
            },
            message,
            param,
            class,
        };
        if let Some(id) = &decision
            && matches!(self.decision_match(id, false, out)?, DecisionMatch::Replay)
        {
            if !generic || class == ErrorClass::EndsSession {
                return Ok(());
            }
            // A generic refusal may independently acknowledge a command.
            decision = None;
        }
        let (command, kind) = event
            .client_event_id
            .as_option()
            .or(client_event_id.as_deref())
            .or(event_id.as_deref())
            .filter(|_| generic)
            .and_then(|wire| self.ids.parse_wire_id(wire))
            .and_then(|id| self.receipts.take(|cmd, _| cmd == id))
            .unzip();
        if class == ErrorClass::EndsSession {
            self.shutdown(&error, decision.filter(|_| !generic), out)?;
        } else if matches!(kind, Some(PendingKind::Context(_)))
            && let LiveError::Provider { code, message, .. } = &error
            && is_size_refusal(code.as_deref(), message)
        {
            let error = LiveError::TooLong {
                limit: parse_size_limit(message),
            };
            return self.receipts.report(command, error, out);
        } else if let Some(id) = decision {
            out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                delegation: id.delegation.clone(),
                error: error.clone(),
            }))?;
            self.finish_decision(id, out)?;
            if !generic {
                return Ok(());
            }
        }
        self.receipts.report(command, error, out)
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

    /// Apply an admitted control, distinguishing refusal from session failure.
    fn apply_control(
        &mut self,
        command: CommandId,
        now: Duration,
        control: LiveControl<GptLiveControl>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), Stop> {
        use GptLiveControl::*;
        use LiveControl::{Close, Cut, Native, Text, ToolResult};

        match &control {
            Cut { reply, played } => {
                if self.replies.cut(*reply, *played)?.is_some() {
                    self.replies.cut_calls(*reply, out)?;
                    out.emit(LiveEvent::NotTruncated { reply: *reply })?;
                }
                return Ok(());
            }
            Close => {
                if !self.ready {
                    self.replies.local_close(out)?;
                } else if self.closing.is_none() {
                    out.send(LiveLane::Control, r#"{"type":"session.close"}"#.to_owned())?;
                    self.closing = Some(now.saturating_add(self.options.close_wait));
                }
                return Ok(());
            }
            Native(Context {
                about: Some(id), ..
            }) if id.trim().is_empty() => {
                return Err(LiveError::Invalid(SetupError::new(
                    "delegation_id",
                    "",
                    "delegation id must not be empty",
                ))
                .into());
            }
            Native(RemoveDecisionItem(id)) if id.trim().is_empty() => {
                return Err(LiveError::Invalid(SetupError::new(
                    "decision_item_id",
                    id,
                    "decision item id must not be empty",
                ))
                .into());
            }
            Native(Update(patch))
                if matches!(self.config.delegation, Delegation::Decisions { .. })
                    && patch
                        .extra
                        .as_ref()
                        .is_some_and(|extra| extra.pointer("/delegation/questions").is_some()) =>
            {
                return Err(LiveError::Invalid(SetupError::new(
                    "session_update.extra.delegation",
                    "questions",
                    "Decisions replies are checked against the questions configured at startup",
                ))
                .into());
            }
            Native(BackendItem(item)) if text(item, "/type").trim().is_empty() => {
                let kind = if item.is_object() {
                    "object missing non-empty `type`"
                } else {
                    wire::json_value_kind(item)
                };
                return Err(LiveError::Invalid(SetupError::new(
                    "backend_item",
                    kind,
                    "backend item must be a JSON object with a non-empty string `type`",
                ))
                .into());
            }
            _ => {}
        }
        let (wire, register) =
            self.receipts
                .prepare(&mut self.ids, command, now, self.options.receipt_deadline)?;
        let client_event_id = &wire;
        let create = |out: &mut _, item: ResponseItem<'_>| {
            let pending = match item {
                ResponseItem::Message { .. } => PendingKind::Text,
                ResponseItem::Backend(_) | ResponseItem::FunctionCallOutput { .. } => {
                    PendingKind::BackendItem
                }
            };
            let event = ItemCreate {
                client_event_id,
                item,
            };
            send_typed(out, &event).map(|()| pending)
        };
        let append = |out: &mut _, channel, content: &str, about: Option<&str>| {
            let event = ContextAppend {
                kind: context_channel_event(channel),
                client_event_id,
                delegation_id: (channel == ContextChannel::Commentary || about.is_some())
                    .then_some(about),
                content,
            };
            send_typed(out, &event).map(|()| PendingKind::Context(channel))
        };
        let simple = |out: &mut _, kind| {
            let event = SimpleCommand {
                kind,
                client_event_id,
            };
            send_typed(out, &event)
        };
        let mut queued = None;
        let pending = match control {
            Text(said) => {
                let item = ResponseItem::Message {
                    role: "user",
                    content: [TextPart { text: &said }],
                };
                create(out, item)?
            }
            ToolResult {
                reply,
                call,
                output,
            } => {
                self.replies.name(reply, &call)?;
                let kind = if self.replies.awaits_backend(&call) {
                    let item = ResponseItem::FunctionCallOutput {
                        call_id: &call,
                        output: &output,
                    };
                    create(out, item)?
                } else {
                    append(out, ContextChannel::Commentary, &output, Some(&call))?
                };
                queued = Some(call);
                kind
            }
            Native(Context {
                channel,
                text,
                about,
            }) => {
                let kind = append(out, channel, &text, about.as_deref())?;
                if channel == ContextChannel::Commentary {
                    queued = about.filter(|id| self.replies.waiting_clients().any(|c| c == id));
                }
                kind
            }
            Native(AddDecisionItem(item)) => {
                send(out, encode_decision_item(client_event_id, &item)?)?;
                PendingKind::AddDecisionItem
            }
            Native(RemoveDecisionItem(item_id)) => {
                let delete = DecisionItemDelete {
                    client_event_id,
                    kind: "decision.item.delete",
                    item_id: &item_id,
                };
                send_typed(out, &delete)?;
                PendingKind::RemoveDecisionItem(item_id)
            }
            Native(Mute(muted)) => {
                let kind = if muted {
                    "session.input_audio.mute"
                } else {
                    "session.input_audio.unmute"
                };
                simple(out, kind)?;
                PendingKind::Mute(muted)
            }
            Native(update @ (Update(_) | Describe)) => {
                let session = if let Update(patch) = update {
                    encode_session_patch(&patch)?
                } else {
                    json!({})
                };
                let update = json!({
                    "type": "session.update",
                    "client_event_id": client_event_id,
                    "session": session,
                });
                send(out, update)?;
                PendingKind::Update
            }
            Native(BackendItem(item)) => create(out, ResponseItem::Backend(&item))?,
            Native(RunBackend) => {
                simple(out, "response.create")?;
                let pending = &self.pending_backend_delegations;
                let resume = pending.front().filter(|owner| {
                    pending.len() == 1
                        && owner.waiting_calls.is_empty()
                        && !owner.settled_calls.is_empty()
                });
                PendingKind::RunBackend(resume.map(|d| d.id.clone()))
            }
            Cut { .. } | Close => return Ok(()),
        };
        register(pending);
        if let Some(call) = queued {
            if self.replies.awaits_backend(&call) {
                self.take_pending_backend_call(&call);
            }
            self.replies.queued(&call, out)?;
            self.maybe_release_held_reply(out)?;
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
