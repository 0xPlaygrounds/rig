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

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::ops::ControlFlow;
use std::sync::{Arc, Weak};
use std::time::Duration;

use indexmap::IndexMap;
use serde_json::{Value, json};

use super::OpenAIConfig;
use super::realtime::{ParsedProviderError, ResponseItem, parse_provider_error, signal};
use crate::error::{EncodeError, LinkError, ProviderError};
use crate::http_client::{NoBody, Request};
#[cfg(test)]
use crate::live::encode;
use crate::live::{
    Activity, Answer, AudioFormat, AudioRoute, CallClosed, Caller, CommandId, CommandIds,
    CutSupport, ErrorClass, ErrorMatch, ErrorPolicy, FilterTranscript, FilteredFragment, Floor,
    InputTrack, InputTrackState, LiveCapabilities, LiveChannel, LiveControl, LiveError, LiveEvent,
    LiveInput, LiveLane, LiveLimits, LiveMachine, LiveMedia, LiveOptions, LiveSetup, LiveSideband,
    LiveSocket, LiveWire, Offer, RawFrame, Receipt, Receipts, Replies, ReplyBoundary,
    ReplyEndReason, ReplyStatus, SetupError, SilenceLevel, Stop, TrackAt, TranscriptFilter,
    UtteranceTracker, Utterances, Voice, closed, contains_token, decode, encode_audio_frame,
    parse_object, readable, remember_bounded, send, send_mic_frame_until, text,
};
use crate::providers::internal::object;
use crate::session::{Input, Machine, Tx};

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
    remember_bounded(recent, MAX_PENDING_DECISIONS, entry);
}

enum DecisionMatch {
    Fresh,
    CheckedAlias,
    Replay,
}

/// Kind of in-flight receipted command, stored inside the bounded [`Receipts`]
/// table so eviction, timeout, refusal, and ack-kind matching stay unified.
enum PendingKind {
    Close,
    Text,
    Context(ContextChannel),
    AddDecisionItem,
    RemoveDecisionItem(String),
    Mute(bool),
    Update,
    BackendItem,
    /// Only a delegation ready to resume at admission can own the run. This is
    /// that very delegation, never a later one of its name.
    RunBackend(Option<Weak<str>>),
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

pub(super) fn webrtc_transport(sdp: &str) -> Value {
    json!({"type": "webrtc", "sdp": sdp})
}

impl OpenAIConfig {
    pub(super) fn live_url(&self, path: &str) -> String {
        format!("{}/live/{path}", self.base_url.trim_end_matches('/'))
    }

    fn live_ws_request(&self, path: &str) -> Result<Request<NoBody>, EncodeError> {
        let url =
            crate::ws_client::websocket_url(&self.base_url, path).map_err(EncodeError::request)?;
        let request = Request::builder().method(http::Method::GET).uri(url);
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The handshake request of a GPT Live WebSocket. The model is named in
    /// the session's setup.
    pub fn live_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        self.live_ws_request("live/sessions")
    }

    /// The handshake request of a GPT Live sideband WebSocket attached to an
    /// existing session (`GET /v1/live/sessions/{session_id}/attach`).
    ///
    /// # Errors
    /// Returns [`EncodeError`] when `session_id` is empty or contains invalid
    /// URI path characters.
    pub fn live_sideband(&self, session_id: &str) -> Result<Request<NoBody>, EncodeError> {
        validate_live_segment("session_id", session_id)?;
        self.live_ws_request(&format!("live/sessions/{session_id}/attach"))
    }

    /// The request that begins a GPT Live session with an offer, without
    /// its body: `POST` to the sessions endpoint, authenticated.
    pub fn live_sessions(&self) -> Result<Request<NoBody>, EncodeError> {
        let request = Request::builder()
            .method(http::Method::POST)
            .uri(self.live_url("sessions"))
            .header(http::header::CONTENT_TYPE, "application/json");
        Ok(self.headers_in_session(request, None).body(NoBody)?)
    }

    /// The offer that begins a GPT Live session over a peer connection:
    /// the session description `offer` with `session`, the setup
    /// [`GptLive::for_call`] returned. The answer's id is the session's.
    pub fn live_offer(&self, session: &Value, offer: String) -> Result<Offer, EncodeError> {
        let (parts, NoBody) = self.live_sessions()?.into_parts();
        let body = json!({"session": session, "transport": webrtc_transport(&offer)});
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
    id: Arc<str>,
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

impl BackendRound {
    const OPEN: Self = Self {
        tools: false,
        terminal: BackendTerminal::None,
    };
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

/// How the reply in progress sounds so far. Its end replaces all of it.
#[derive(Default)]
struct Speech {
    /// Bytes of silence since it last sounded, or since it began.
    quiet: u64,
    /// Bytes of its sound told to the app, once it sounded at all. Sound after
    /// a cut is held back, so this can stay zero.
    sounded: Option<u64>,
    /// Silence already ended it but for a pending delegation
    /// (`boundary.hold_for_backend`).
    held_for_backend: bool,
    /// The provider transcribed the person since it was cut.
    heard: bool,
    /// Where on the session's timeline it began: at its first words, or just
    /// past the last ones heard before it sounded.
    said_from_ms: Option<u64>,
}

/// How far into a reply the question it answers can still be heard: the
/// provider begins to answer over the last word, and transcribes it late.
const QUESTION_TAIL_MS: u64 = 500;

/// The silence that ends a cut reply where [`ReplyBoundary::cut_ends_after`]
/// is zero. The provider pauses for a frame or two in the middle of speech.
const CUT_PAUSE: Duration = Duration::from_millis(500);

impl Speech {
    /// Whether words at `start_ms` are of the question this reply answers.
    /// Words without a place on the timeline are taken for new ones.
    fn answers(&self, start_ms: Option<u64>) -> bool {
        let from = self.said_from_ms.zip(start_ms);
        from.is_some_and(|(said, heard)| heard <= said.saturating_add(QUESTION_TAIL_MS))
    }
}

/// The GPT Live machine.
///
/// A receipt needs the command's canonical wire id and a matching acknowledgment.
/// [Responses items](https://developers.openai.com/api/docs/guides/live-delegation/#run-a-custom-function-and-return-its-result)
/// have no success acknowledgment. Text, backend items and backend tool results
/// therefore never time out or emit [`LiveEvent::Accepted`]. The last 256
/// items without a reported error can receive a correlated refusal. Errors
/// outside that window remain session events. Context requires its own channel.
/// Describe and Update both send `session.update`. Decision items accept `decision.item`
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
    started_id: Option<String>,
    config: GptConfig,
    configured_model: String,
    backend_history: Vec<Value>,
    options: LiveOptions,
    input_track: InputTrackState,
    boundary: ReplyBoundary,
    utterances: Option<UtteranceTracker>,
    input_filter: Box<dyn FilterTranscript>,
    output_filter: Box<dyn FilterTranscript>,
    ids: CommandIds,
    receipts: Receipts<PendingKind>,
    item_errors: Receipts<PendingKind>,
    pending_decisions: IndexMap<String, Arc<Delegation>>,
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
    speech: Speech,
    /// Where on the session's timeline the latest words of the person begin.
    heard_to_ms: Option<u64>,
    /// Whether the last sounded reply crossed `boundary.substantive_after`.
    substantive_fired: bool,
    /// What the person said, where the app marks their speech: this wire tells nothing
    /// of it in time.
    floor: Floor,
    /// Whether the model sounded since they last began or stopped, and whether it said a
    /// word. It breathes before it answers, and that is no answer.
    sounds: bool,
    says: bool,
    /// When the provider's last event is due, once a close was sent.
    closing: Option<Duration>,
    /// How long the provider may send nothing after it was sent sound.
    silent_timeout: Option<Duration>,
    /// Since when it has sent nothing for the sound it was sent.
    silent: Option<Duration>,
    /// The session ended. The link may still be closing.
    over: bool,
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
        startup_session::<LiveChannel>(setup, &GptConfig::default(), DEFAULT_FORMAT).map(drop)
    }

    fn primary() -> Self {
        Self::on_wire(
            GptConfig::default(),
            CommandIds::new("c"),
            Self::default_options(),
        )
    }

    /// A machine for a WebSocket that starts its session with `setup`.
    #[must_use]
    pub fn new(setup: LiveSetup) -> Self {
        Self {
            configured_model: setup.model.clone(),
            setup: Some(setup),
            ..Self::primary()
        }
    }

    /// Take over a primary WebSocket immediately after the caller has read
    /// `session.started`, for example after negotiating a fork. Pass the same
    /// socket to [`LinkSession::from_opened`](crate::session::LinkSession::from_opened).
    /// The first turn emits `Ready` without sending setup again. Configure the
    /// negotiated input track and delegation before that turn. Do not use this
    /// for a sideband or a connection with outstanding commands.
    #[must_use]
    pub fn from_started_socket(session: String, model: String) -> Self {
        Self {
            configured_model: model,
            started_id: Some(session),
            ..Self::primary()
        }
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

    /// Configure delegation before opening the session. On a recovered machine
    /// this changes only local checks for updates and future delegations. It
    /// cannot switch the server's mode or replace questions for pending work.
    #[must_use]
    pub fn with_delegation(mut self, delegation: Delegation) -> Self {
        self.config.delegation = Arc::new(delegation);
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
        self.config.store = store;
        self
    }

    /// Convert this configured WebSocket [`GptLive`] machine into a WebRTC
    /// data-channel machine together with the session object for
    /// [`OpenAIConfig::live_offer`]. The returned machine sends no
    /// `session.start` and preserves options, command-ID prefix and counter,
    /// decision source limit, input track, reply boundary, utterances, and
    /// transcript filters.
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
        let (session, backend_history) =
            startup_session::<LiveChannel>(&setup, &self.config, DEFAULT_FORMAT)?;
        let machine = GptLive {
            configured_model: self.configured_model,
            backend_history,
            input_track: self.input_track,
            boundary: self.boundary,
            utterances: self.utterances,
            input_filter: self.input_filter,
            output_filter: self.output_filter,
            replies: Replies::new(heard),
            ..GptLive::on_wire(self.config, self.ids, self.options)
        };
        Ok((machine, Value::Object(session)))
    }

    /// By default, audio rate limits, decision and Responses validation failures,
    /// immutable field errors, moderation, size errors and selected `invalid_value`
    /// messages are survivable. A survivable error need not be a size error.
    ///
    /// A policy judges the errors that name no pending command. One that names
    /// one never ends the session, under any policy, but for a refused
    /// [`GptLiveControl::CloseWithReceipt`], which always does.
    #[must_use]
    pub fn default_error_policy() -> ErrorPolicy {
        let codes = [
            "input_audio_rate_limit_exceeded",
            "decision_failed",
            "responses_validation_failed",
            "immutable_field_update",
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
            error_policy: Self::default_error_policy(),
            ..LiveOptions::default()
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
        GptLive::on_wire(GptConfig::default(), CommandIds::new("sb"), options)
    }
}

impl<W: LiveWire> GptLive<W> {
    fn on_wire(config: GptConfig, ids: CommandIds, options: LiveOptions) -> Self {
        Self {
            setup: None,
            started_id: None,
            config,
            configured_model: String::new(),
            backend_history: Vec::new(),
            options,
            input_track: InputTrackState::new(InputTrack::as_received(DEFAULT_FORMAT)),
            boundary: ReplyBoundary::default(),
            utterances: None,
            input_filter: Box::new(TranscriptFilter::None),
            output_filter: Box::new(TranscriptFilter::None),
            ids,
            receipts: Receipts::default(),
            item_errors: Receipts::default(),
            pending_decisions: IndexMap::new(),
            settled_decisions: VecDeque::new(),
            pending_backend_delegations: VecDeque::new(),
            standalone_responses: VecDeque::new(),
            response_ends: IndexMap::new(),
            lost_terminal_through: None,
            standalone_backend_calls: Vec::new(),
            settled_backend_calls: VecDeque::new(),
            ready: false,
            replies: Replies::new(DEFAULT_FORMAT),
            speech: Speech::default(),
            heard_to_ms: None,
            substantive_fired: false,
            floor: Floor::default(),
            sounds: false,
            says: false,
            closing: None,
            silent_timeout: None,
            silent: None,
            over: false,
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
        let (mut session, _) = startup_session::<W2>(setup, &self.config, input_format)?;
        session.retain(|key, _| key != "input");
        Ok(Value::Object(session))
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

    /// Current input track position: the audio handed over (including bytes still
    /// queued in pacing) and the silence that filled the gaps between it.
    #[must_use]
    pub fn input_track_position(&self) -> TrackAt {
        self.input_track.position()
    }

    /// Duration still held by the input pacer. Excludes media already queued on the link.
    #[must_use]
    pub fn input_backlog(&self) -> Duration {
        self.input_track.queued_duration()
    }

    /// Cumulative microphone bytes discarded by the current pacing queue at capacity.
    /// This does not count link losses or provider refusals. Replacing the input track
    /// resets the counter.
    #[must_use]
    pub fn input_dropped_bytes(&self) -> u64 {
        self.input_track.dropped_bytes()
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

    /// Configure an opt-in filter for inbound person captions (`Heard`): a
    /// [`TranscriptFilter`] or your own. It is given only captions that
    /// [`Utterances::admission`] admits.
    #[must_use]
    pub fn with_input_transcript_filter(mut self, filter: impl FilterTranscript + 'static) -> Self {
        self.input_filter = Box::new(filter);
        self
    }

    /// Configure an opt-in filter for outbound assistant transcripts (`Said`): a
    /// [`TranscriptFilter`] or your own.
    #[must_use]
    pub fn with_output_transcript_filter(
        mut self,
        filter: impl FilterTranscript + 'static,
    ) -> Self {
        self.output_filter = Box::new(filter);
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
        self.config.decision_source_limit = limit;
        self
    }

    /// Override the [`ErrorPolicy`] for both `error` and `decision.failed`.
    /// Native failures without a provider code use `decision_failed`.
    #[must_use]
    pub fn with_error_policy(mut self, policy: ErrorPolicy) -> Self {
        self.options.error_policy = policy;
        self
    }

    /// Select a custom route that requires flat delegation settings and
    /// outgoing `client_event_id` instead of `event_id`. Such routes can
    /// patch frontend settings and acknowledge backend items through
    /// `response.item.created` (also `session.thinking.appended` for text).
    /// Configure before opening the session. Do not use for OpenAI Live.
    #[must_use]
    pub fn with_legacy_wire(mut self) -> Self {
        self.config.legacy = true;
        self
    }

    /// Set the deadline for acknowledged commands. An expired command emits
    /// [`LiveError::ReceiptTimedOut`]. `None` uses the best-effort rolling
    /// window described by [`LiveOptions::receipt_deadline`]. Responses items
    /// have no deadline except on the [legacy wire](Self::with_legacy_wire).
    #[must_use]
    pub fn with_receipt_deadline(mut self, deadline: Option<Duration>) -> Self {
        self.options.receipt_deadline = deadline;
        self
    }

    /// Fail the session with [`ProviderError::Stalled`] if the provider sends nothing
    /// for `timeout` after it was sent sound. It answers any sound with sound, silence
    /// included, so a healthy session never is. Where the audio is on a track, this
    /// link carries none, and nothing times out. Off by default, and with
    /// `Duration::ZERO`.
    #[must_use]
    pub fn with_silent_timeout(mut self, timeout: Duration) -> Self {
        self.silent_timeout = (!timeout.is_zero()).then_some(timeout);
        self
    }

    /// Set how long to wait for the provider's close confirmation after
    /// sending [`LiveControl::Close`] (default 10 s).
    #[must_use]
    pub fn with_close_wait(mut self, wait: Duration) -> Self {
        self.options.close_wait = wait;
        self
    }

    /// Enable or disable emitting unrecognized JSON frames as [`LiveEvent::Raw`],
    /// including `response.item.created` without a matching legacy receipt.
    #[must_use]
    pub fn with_raw_events(mut self, enabled: bool) -> Self {
        self.options.raw_events = enabled;
        self
    }

    /// Use a fresh prefix or disjoint command id range for each attachment
    /// to the same session, including reconnects. Changing the prefix does
    /// not reset numbering. Outstanding receipts and item errors with the
    /// previous prefix will not match.
    #[must_use]
    pub fn with_command_prefix(mut self, prefix: &'static str) -> Self {
        self.ids.set_prefix(prefix);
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
    context_channel_event, decode_decision_frame, decode_session_snapshot, decode_transport_event,
    decode_usage_event, encode_decision_item, encode_session_patch, is_size_refusal,
    parse_size_limit, startup_session,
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
            startup_session::<W>(setup, &self.config, self.input_track.format())?;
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
        GptLive::validate(setup)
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
    ) -> Result<ControlFlow<()>, ProviderError> {
        let speaks = matches!(input, Input::Command(LiveInput::Media(LiveMedia::Audio(_))));
        if matches!(input, Input::Frame(..)) {
            self.silent = None;
        } else if speaks && self.sends_audio() {
            self.silent.get_or_insert(now);
        }
        let turn = self.advance(now, input, out);
        self.replies.finish_turn(turn, out)
    }

    fn transport_failed(&mut self, out: &mut Tx<W, LiveEvent<GptLiveEvent>>) {
        let _ = self.replies.close(CallClosed::MachineFailed, out);
    }

    fn deadline(&self) -> Option<Duration> {
        [
            self.closing,
            self.floor.until().filter(|_| self.replies.holds()),
            self.stalls(),
            self.receipts.next_deadline(),
            self.input_track.deadline().filter(|_| self.sends_audio()),
            self.utterances
                .as_ref()
                .and_then(UtteranceTracker::next_deadline),
        ]
        .into_iter()
        .flatten()
        .min()
    }
}

impl<W: LiveWire> GptLive<W> {
    /// Send the results that waited, once nothing the person said is unanswered.
    fn give(&mut self, out: &mut Tx<W, LiveEvent<GptLiveEvent>>) -> Result<(), ProviderError> {
        if !self.floor.is_free() {
            return Ok(());
        }
        for (_, call, frame) in self.replies.due(|_| true) {
            out.send(LiveLane::Control, frame)?;
            self.replies.queued(&call, out)?;
            self.maybe_release_held_reply(out)?;
        }
        Ok(())
    }

    /// When the provider will have been silent for too long.
    fn stalls(&self) -> Option<Duration> {
        let silent = self.silent.filter(|_| self.sends_audio())?;
        Some(silent.saturating_add(self.silent_timeout?))
    }

    fn sends_audio(&self) -> bool {
        self.ready && self.closing.is_none() && W::AUDIO == AudioRoute::Events
    }

    fn append_audio(
        (chunk, stale_until): (bytes::Bytes, Option<Duration>),
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        let append = encode_audio_frame(
            r#"{"audio":""#,
            &chunk,
            r#"","type":"session.input_audio.append"}"#,
        );
        send_mic_frame_until(out, stale_until, append)
    }

    fn advance(
        &mut self,
        now: Duration,
        input: Input<LiveInput<GptLiveControl>, W>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        let frame = match input {
            Input::Frame(_, frame) => frame,
            Input::Opened(_) => {
                // Both an attached sideband and an already started primary skip setup.
                if W::AUDIO == AudioRoute::Elsewhere || self.started_id.is_some() {
                    if !std::mem::replace(&mut self.ready, true) {
                        if self.started_id.is_some() {
                            self.input_track.on_ready(now);
                        }
                        out.emit(LiveEvent::ready(
                            self.started_id.take(),
                            self.configured_model.clone(),
                        ))?;
                    }
                    return Ok(ControlFlow::Continue(()));
                }
                // The setup is the first frame, unless an offer carried it. A
                // request before the session started is refused.
                if let Some(setup) = self.setup.take() {
                    let format = self.input_track.format();
                    let (session, backend) = startup_session::<W>(&setup, &self.config, format)
                        .map_err(|err| ProviderError::request(err.to_string()))?;
                    self.backend_history = backend;
                    send(out, object! {"type": "session.start", "session": session})?;
                }
                return Ok(ControlFlow::Continue(()));
            }
            // Sound and marks may still come while the link closes.
            Input::Command(LiveInput::Media(_)) if self.over => {
                return Ok(ControlFlow::Continue(()));
            }
            Input::Command(command) => {
                return command.apply(self.ready, out, |input, out| self.ask(now, input, out));
            }
            Input::Closed(close) => {
                self.shutdown(&LiveError::from_close(close.as_ref()), None, out)?;
                return closed(close, out);
            }
            Input::Failed(error) => {
                self.shutdown(&LiveError::abnormal("link failed"), None, out)?;
                return Err(error);
            }
            Input::Tick => {
                self.receipts.expire(now, out)?;
                if self.floor.until().is_some_and(|at| now >= at) {
                    self.floor.clear();
                    self.give(out)?;
                }
                if self.sends_audio()
                    && let Some(frame) = self.input_track.on_tick(now)
                {
                    Self::append_audio(frame, out)?;
                }
                if let Some(tracker) = self.utterances.as_mut() {
                    while let Some((text, why)) = tracker.on_tick(now, self.input_track.sent()) {
                        out.emit(LiveEvent::PersonSaid { text, why })?;
                    }
                }
                if let Some(limit) = self.silent_timeout
                    && self.stalls().is_some_and(|at| now >= at)
                {
                    self.shutdown(&LiveError::abnormal("silent timeout"), None, out)?;
                    return Err(ProviderError::Stalled(limit));
                }
                if self.closing.is_some_and(|due| now >= due) {
                    self.shutdown(&LiveError::abnormal("close timed out"), None, out)?;
                    return Err(LinkError::CloseTimedOut(self.options.close_wait).into());
                }
                return Ok(ControlFlow::Continue(()));
            }
            Input::Lane(..) | Input::Datagram(_) => {
                return Ok(ControlFlow::Continue(()));
            }
        };
        let event = parse_object::<GptLiveFrame<'_>>(&frame)
            .or_else(|err| wire::decision_route(&frame).map(Some).ok_or(err));
        let Some(Some(event)) = readable(&self.options, frame.len(), event, out)? else {
            return Ok(ControlFlow::Continue(()));
        };
        let mut raw = false;
        let kind = event.kind.as_str();
        let delegation = event.delegation_id.as_option().filter(|id| !id.is_empty());
        match kind {
            "session.started" if !std::mem::replace(&mut self.ready, true) => {
                self.input_track.on_ready(now);
                for item in std::mem::take(&mut self.backend_history) {
                    let item = ResponseItem::Backend(&item);
                    send(out, ItemCreate { item })?;
                }
                let info = event
                    .session
                    .and_then(|raw| serde_json::from_str::<GptLiveSession<'_>>(raw.get()).ok())
                    .unwrap_or_default();
                let session = Some(info.id.into_owned()).filter(|id| !id.is_empty());
                let model = if info.model.as_str().is_empty() {
                    self.configured_model.clone()
                } else {
                    info.model.into_owned()
                };
                out.emit(LiveEvent::ready(session, model))?;
            }
            "session.output_audio.delta" if W::AUDIO == AudioRoute::Events => {
                let data = decode(event.delta.as_str());
                if let Some(data) = readable(&self.options, frame.len(), data, out)? {
                    self.hear(data, out)?;
                }
            }
            // Reflected input audio (e.g. on a sideband or SIP session) is never
            // assistant output audio.
            "session.input_audio.append" => {}
            "session.input_transcript.delta" => {
                let delta = event.delta.0.unwrap_or_default();
                if delta.is_empty() {
                    return Ok(ControlFlow::Continue(()));
                }
                // A filter that keeps state sees only what the app does.
                let mut filter = |out: &mut Tx<W, LiveEvent<GptLiveEvent>>| {
                    Self::caption(&mut *self.input_filter, "input", &delta, out)
                };
                let caption = match self.utterances.as_mut() {
                    Some(said) => said.on_caption(now, self.input_track.sent(), out, filter)?,
                    None => filter(out),
                };
                self.heard_to_ms = event.start_ms.0.or(self.heard_to_ms);
                if caption.text.is_empty() {
                    return Ok(ControlFlow::Continue(()));
                }
                if let Some(open) = self.replies.open()
                    && caption.spoken
                    && !self.speech.answers(event.start_ms.0)
                {
                    // Only a later caption can start a reply after this cut.
                    if self.replies.is_cut(open) {
                        self.speech.heard |= self.boundary.cut_ends_after.is_zero();
                    } else if self.boundary.cut_on_caption {
                        self.replies.interrupt(open, out)?;
                        out.emit(LiveEvent::NotTruncated { reply: open })?;
                    }
                }
                out.emit(LiveEvent::heard_delta(caption.text))?;
            }
            "session.output_transcript.delta" => {
                let delta = event.delta.0.unwrap_or_default();
                let caption = Self::caption(&mut *self.output_filter, "output", &delta, out);
                if caption.text.is_empty() {
                    return Ok(ControlFlow::Continue(()));
                }
                let reply = self.speaking(self.speech.heard, out)?;
                self.says = true;
                if self.sounds {
                    self.floor.answers();
                }
                let from = &mut self.speech.said_from_ms;
                *from = from.or(event.start_ms.0);
                out.emit(LiveEvent::said_delta(reply, caption.text))?;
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
                        // What it says while the tool runs answers nobody who spoke since.
                        self.floor.calls();
                        client_reply = Some(self.speaking(true, out)?);
                        None
                    }
                    DelegationTarget::Decisions => {
                        if self.pending_decisions.contains_key(call) || self.decided(call) {
                            return Ok(ControlFlow::Continue(()));
                        }
                        let evicted = if self.pending_decisions.len() == MAX_PENDING_DECISIONS {
                            self.pending_decisions.shift_remove_index(0).map(|(id, _)| {
                                let terminal = DecisionId {
                                    delegation: Some(id.clone()),
                                    event: None,
                                };
                                remember(&mut self.settled_decisions, terminal);
                                id
                            })
                        } else {
                            None
                        };
                        self.pending_decisions
                            .insert(call.to_owned(), Arc::clone(&self.config.delegation));
                        evicted
                    }
                    DelegationTarget::Responses => {
                        let id = response.as_deref();
                        let owner =
                            self.response_owner(Some(call), id, None, BackendTerminal::None);
                        if matches!(owner, Some(BackendTarget::Ignore)) {
                            return Ok(ControlFlow::Continue(()));
                        }
                        let mut evicted = None;
                        let idx = if let Some(idx) = self.delegation_index(call) {
                            idx
                        } else {
                            if self.pending_backend_delegations.len() == MAX_PENDING_DECISIONS {
                                evicted = self.retire_backend(0, CallClosed::Evicted, out)?;
                            }
                            let pending = &mut self.pending_backend_delegations;
                            let idx = pending.len();
                            pending.push_back(BackendDelegation {
                                id: call.into(),
                                ..BackendDelegation::default()
                            });
                            idx
                        };
                        self.bind_response(idx, id, BackendRound::OPEN)?;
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
                    && let Some(called) =
                        self.replies
                            .announce(reply, call, Caller::Client(""), String::new())?
                {
                    out.emit(called)?;
                }
            }
            "response.event" => {
                if let Some(raw_event) = event.event
                    && let Some(decoded) = decode_backend_response_event(
                        delegation.map(str::to_owned),
                        nonempty(event.response_id.as_option()),
                        raw_event,
                    )
                {
                    let (backend_call, run) = match &decoded.event {
                        BackendEvent::ToolCall {
                            call,
                            name,
                            arguments,
                        } if !call.is_empty() => {
                            (Some((call.clone(), name.clone(), arguments.clone())), None)
                        }
                        BackendEvent::Lifecycle { kind, .. } if kind == "response.created" => {
                            (None, self.accept_run(&event, out)?)
                        }
                        _ => (None, None),
                    };
                    let response_id = decoded.response.clone();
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
                    let round = BackendRound {
                        tools: backend_call.is_some(),
                        terminal,
                    };
                    let target =
                        self.backend_event(delegation, response_id.as_deref(), round, run, out)?;
                    if let Some((call, name, arguments)) = backend_call
                        && !matches!(target, BackendTarget::Ignore)
                    {
                        let reply = self.speaking(true, out)?;
                        if let Some(called) =
                            self.replies
                                .announce(reply, &call, Caller::Backend(name), arguments)?
                        {
                            self.record_backend_call(target, response_id, call, out)?;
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
                if run.is_some() || delegation.is_some() {
                    self.backend_event(delegation, outer.or(body), BackendRound::OPEN, run, out)?;
                }
            }
            "info" => {
                let code = nonempty(event.code.as_option());
                let message = event.message.into_owned();
                out.emit(LiveEvent::Native(GptLiveEvent::Info { code, message }))?;
            }
            "decision.event" | "decision.completed" | "decision.failed" => {
                let decoded = decode_decision_frame(
                    event.kind.as_str(),
                    &frame,
                    self.config.decision_source_limit,
                    |id| self.pending_decisions.get(id)?.questions(),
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
                    DecodedDecision::Failed { id, error } => {
                        self.handle_error(&event, Some(id), error, out)?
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
            "session.input_audio.muted"
            | "session.input_audio.unmuted"
            | "session.muted"
            | "session.unmuted" => {
                let muted = kind.ends_with(".muted");
                self.accept(
                    &event,
                    out,
                    |k| matches!(k, PendingKind::Mute(m) if *m == muted),
                )?;
                out.emit(LiveEvent::Native(GptLiveEvent::Muted(muted)))?;
            }
            "session.updated" => {
                let command = self
                    .accept(&event, out, |k| matches!(k, PendingKind::Update))?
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
                let created = kind.ends_with(".created");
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
                } else {
                    raw = true;
                }
            }
            "session.commentary.appended"
            | "session.thinking.appended"
            | "session.instructions.appended"
            | "response.item.created" => {
                use ContextChannel::{Commentary, Instructions, Thinking};
                use PendingKind::{BackendItem, Context, Text};
                let accepted = self.accept(&event, out, |pending| {
                    matches!(
                        (kind, pending),
                        ("session.commentary.appended", Context(Commentary))
                            | ("session.instructions.appended", Context(Instructions))
                            | ("session.thinking.appended", Context(Thinking) | Text)
                            | ("response.item.created", BackendItem | Text)
                    )
                })?;
                raw = accepted.is_none() && kind == "response.item.created";
            }
            "session.closed" => {
                self.accept(&event, out, |kind| matches!(kind, PendingKind::Close))?;
                let reason = event.reason.into_owned();
                let close_err = LiveError::Closed {
                    code: 1000,
                    reason: reason.clone(),
                };
                self.shutdown(&close_err, None, out)?;
                self.receipts = Receipts::default();
                if let Some((usage, context)) = decode_usage_event(event.usage, None)
                    && usage != crate::live::LiveUsage::default()
                {
                    out.emit(LiveEvent::Usage { usage, context })?;
                }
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
                if let Some(transport) = decode_transport_event(&event) {
                    out.emit(LiveEvent::Native(GptLiveEvent::Transport(transport)))?;
                } else {
                    raw = true;
                }
            }
        }
        if raw && self.options.raw_events {
            out.emit(LiveEvent::Raw(RawFrame {
                kind: event.kind.into_owned(),
                body: frame,
            }))?;
        }
        Ok(ControlFlow::Continue(()))
    }

    /// Filter one fragment and report its sound tag counts.
    fn caption(
        filter: &mut dyn FilterTranscript,
        channel: &str,
        fragment: &str,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> FilteredFragment {
        let filtered = filter.filter(fragment);
        if filtered.removed_sounds > 0 || filtered.other_tags > 0 {
            out.note_with("sound_tags", || {
                json!({
                    "channel": channel,
                    "removed_sounds": filtered.removed_sounds,
                    "other_tags": filtered.other_tags,
                })
            });
        }
        filtered
    }

    /// Take a matching receipt and emit acceptance before any provider event.
    fn accept(
        &mut self,
        event: &GptLiveFrame<'_>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
        matches: impl Fn(&PendingKind) -> bool,
    ) -> Result<Option<(CommandId, PendingKind)>, ProviderError> {
        let wire = event.client_event_id.as_str();
        let Some((command, kind)) = self.receipts.take_wire(&self.ids, wire, matches) else {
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

    fn delegation_index(&self, name: &str) -> Option<usize> {
        self.pending_backend_delegations
            .iter()
            .position(|d| *d.id == *name)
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
        let owner = resume.and_then(|run| run.upgrade()).and_then(|id| {
            let mut pending = self.pending_backend_delegations.iter();
            pending.position(|d| Arc::ptr_eq(&d.id, &id))
        });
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
        let standalone = delegation.map_or(Standalone, |_| Ignore);
        if let Some(end) = self.response_ends.get(id) {
            return match *end {
                ResponseEnd::Standalone if failed => Some(standalone),
                ResponseEnd::Provisional { through, round } => {
                    if let Some((cmd, target)) = run {
                        return Some(if Some(cmd) <= through { target } else { Ignore });
                    }
                    let completed = round.terminal == BackendTerminal::Completed;
                    match delegation {
                        Some(_) if completed && round.tools => None,
                        None if completed && failed => Some(Provisional),
                        _ => Some(Ignore),
                    }
                }
                _ => Some(Ignore),
            };
        }
        if self.standalone_responses.iter().any(|r| r == id) {
            return Some(standalone);
        }
        self.pending_backend_delegations
            .iter()
            .enumerate()
            .find_map(|(idx, owner)| {
                let round = owner.response_ids.get(id)?;
                let conflict = delegation.is_some_and(|name| *owner.id != *name)
                    || (!failed && round.terminal == BackendTerminal::Completed);
                Some(if conflict { Ignore } else { Delegation(idx) })
            })
    }

    /// Transfer the entire provisional round, including any answered calls.
    fn bind_response(
        &mut self,
        idx: usize,
        response: Option<&str>,
        mut round: BackendRound,
    ) -> Result<BackendRound, ProviderError> {
        let (Some(id), Some(owner)) = (response, self.pending_backend_delegations.get_mut(idx))
        else {
            return Ok(round);
        };
        if let Some(current) = owner.response_ids.get_mut(id) {
            round.tools |= current.tools;
            *current = round;
            return Ok(round);
        }
        if owner.response_ids.len() >= MAX_PENDING_DECISIONS {
            return Err(ProviderError::Response(
                "too many backend responses for one delegation".into(),
            ));
        }
        if let Some(ResponseEnd::Provisional { round: prior, .. }) =
            self.response_ends.shift_remove(id)
            && round.terminal != BackendTerminal::Failed
        {
            round = prior;
        }
        let owned = |c: &mut BackendCall| c.response.as_deref() == Some(id);
        for call in self.standalone_backend_calls.extract_if(.., owned) {
            round.tools = true;
            owner.waiting_calls.push(call.id);
        }
        self.settled_backend_calls.retain_mut(|c| {
            if !owned(c) {
                return true;
            }
            round.tools = true;
            remember(&mut owner.settled_calls, std::mem::take(&mut c.id));
            false
        });
        owner.response_ids.insert(id.to_owned(), round);
        Ok(round)
    }

    fn pending_runs(&self) -> impl DoubleEndedIterator<Item = (CommandId, Option<Arc<str>>)> {
        self.receipts
            .pending()
            .filter_map(|(cmd, kind)| match kind {
                PendingKind::RunBackend(run) => Some((cmd, run.as_ref().and_then(Weak::upgrade))),
                _ => None,
            })
    }

    /// Both creation envelopes and streamed events use the same ownership and
    /// settlement rules. Never infer a withdrawal or guess between pending runs.
    fn backend_event(
        &mut self,
        delegation: Option<&str>,
        response: Option<&str>,
        event: BackendRound,
        run: Option<(CommandId, BackendTarget)>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<BackendTarget, ProviderError> {
        use BackendTarget::{Delegation, Ignore, Provisional, Standalone};
        let mut terminal = event.terminal;
        let pending = &self.pending_backend_delegations;
        let owns = |c: &BackendCall| response.is_some() && c.response.as_deref() == response;
        let tools = || {
            self.standalone_backend_calls.iter().any(owns)
                || self.settled_backend_calls.iter().any(owns)
        };
        if let (Some(name), Some((_, target))) = (delegation, run)
            && !matches!(target, Delegation(i) if pending.get(i).is_some_and(|d| *d.id == *name))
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
            self.delegation_index(name).map_or(Provisional, Delegation)
        } else if terminal != BackendTerminal::Failed
            && pending.len() == 1
            && pending.front().is_some_and(|d| {
                self.pending_runs()
                    .all(|(_, owner)| owner.is_some_and(|id| Arc::ptr_eq(&id, &d.id)))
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
                let round = self.bind_response(idx, response, event)?;
                terminal = round.terminal;
                if event.tools && terminal != BackendTerminal::None {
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
                        _ => self.pending_runs().next_back().map(|(cmd, _)| cmd),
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
        for call in &entry.waiting_calls {
            self.replies.cancel(call, why.clone(), out)?;
        }
        for id in entry.settled_calls.into_iter().chain(entry.waiting_calls) {
            let call = BackendCall { id, response: None };
            remember(&mut self.settled_backend_calls, call);
        }
        for id in entry.response_ids.into_keys() {
            self.end_response(id, ResponseEnd::Retired);
        }
        Ok(Some(entry.id.to_string()))
    }

    /// Replacement never refreshes FIFO order. At most one additional entry
    /// per outstanding call survives beyond the replay window.
    fn end_response(&mut self, id: String, end: ResponseEnd) {
        self.response_ends.insert(id, end);
        let ends = &mut self.response_ends;
        let old = ends.len().saturating_sub(MAX_PENDING_DECISIONS);
        for pos in (0..old).rev() {
            if let Some((id, _)) = ends.get_index(pos)
                && !self
                    .standalone_backend_calls
                    .iter()
                    .any(|c| c.response.as_ref() == Some(id))
                && let Some((_, ResponseEnd::Provisional { through, .. })) =
                    ends.shift_remove_index(pos)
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
        target: BackendTarget,
        response: Option<String>,
        id: String,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if let BackendTarget::Delegation(idx) = target
            && let Some(entry) = self.pending_backend_delegations.get_mut(idx)
        {
            entry.waiting_calls.push(id);
            return Ok(());
        }
        if self.standalone_backend_calls.len() >= MAX_PENDING_DECISIONS {
            let evicted = self.standalone_backend_calls.remove(0);
            self.replies.cancel(&evicted.id, CallClosed::Evicted, out)?;
            remember(&mut self.settled_backend_calls, evicted);
        }
        self.standalone_backend_calls
            .push(BackendCall { id, response });
        Ok(())
    }

    fn take_pending_backend_call(&mut self, call: &str) {
        for owner in &mut self.pending_backend_delegations {
            if let Some(pos) = owner.waiting_calls.iter().position(|c| c == call) {
                remember(&mut owner.settled_calls, owner.waiting_calls.remove(pos));
                return;
            }
        }
        let waiting = &mut self.standalone_backend_calls;
        if let Some(pos) = waiting.iter().position(|c| c.id == call) {
            remember(&mut self.settled_backend_calls, waiting.remove(pos));
        }
    }

    fn shutdown(
        &mut self,
        error: &LiveError,
        native: Option<DecisionId>,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        self.closing = None;
        (self.ready, self.over) = (false, true);
        self.item_errors = Receipts::default();
        if let Some(tracker) = self.utterances.as_mut() {
            for (text, why) in tracker.on_session_close() {
                out.emit(LiveEvent::PersonSaid { text, why })?;
            }
        }
        // Each queue has unique names. Keep only the first occurrence across queues.
        self.pending_backend_delegations
            .retain(|d| !self.pending_decisions.contains_key(&*d.id));
        let decisions = self.pending_decisions.drain(..).map(|(id, _)| id);
        let backend = self
            .pending_backend_delegations
            .drain(..)
            .map(|d| d.id.to_string());
        let first = native.map(|id| id.delegation);
        let rest = decisions
            .chain(backend)
            .map(Some)
            .filter(|id| Some(id) != first.as_ref());
        for delegation in first.iter().cloned().chain(rest) {
            out.emit(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                delegation,
                error: error.clone(),
            }))?;
        }
        self.settled_decisions.clear();
        self.response_ends.clear();
        self.standalone_responses.clear();
        self.settled_backend_calls.clear();
        self.standalone_backend_calls.clear();
        self.replies.close(CallClosed::Session(error.clone()), out)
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
        if matches.next().is_some() {
            return Ok(DecisionMatch::Replay);
        }
        if seen.event.is_none() {
            seen.event.clone_from(&id.event);
        } else if seen.delegation.is_none()
            && let Some(name) = &id.delegation
        {
            // Only the replay could have been checked against this question set.
            let checked = self
                .pending_decisions
                .get(name)
                .is_some_and(|d| d.questions().is_some());
            if checked && !checked_completion {
                return Ok(DecisionMatch::Replay);
            }
            seen.delegation.clone_from(&id.delegation);
            if checked {
                return Ok(DecisionMatch::CheckedAlias);
            }
            self.finish_delegation(Some(name), out)?;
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
            self.pending_decisions.shift_remove(name);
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
            .keys()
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
        self.replies.current(out)
    }

    fn end(
        &mut self,
        reply: u64,
        why: ReplyEndReason,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        self.speech = Speech::default();
        // A delegation outlives the sound of its reply: its answer is said later.
        if let Some(ended) = self.replies.end(reply, ReplyStatus::Completed, why) {
            out.emit(ended)?;
        }
        Ok(())
    }

    fn waiting_for_backend(&self, reply: u64) -> bool {
        self.replies.has_waiting_calls(reply)
            || !self.pending_backend_delegations.is_empty()
            || !self.standalone_backend_calls.is_empty()
    }

    fn maybe_release_held_reply(
        &mut self,
        out: &mut Tx<W, LiveEvent<GptLiveEvent>>,
    ) -> Result<(), ProviderError> {
        if self.speech.held_for_backend
            && let Some(reply) = self.replies.open()
            && !self.waiting_for_backend(reply)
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
            (None, true) => {
                self.floor.said();
                return self.give(out);
            }
            (Some(reply), true) => reply,
            // What sounds after the provider heard the person is not the reply that was cut.
            (_, false) => self.speaking(self.speech.heard, out)?,
        };
        let cut = self.replies.is_cut(reply);
        self.speech.quiet = match silent {
            true => self.speech.quiet.saturating_add(data.len() as u64),
            false => {
                self.speech.held_for_backend = false;
                0
            }
        };
        if !silent {
            self.sounds = true;
            if self.says {
                self.floor.answers();
            }
        } else if self.replies.format.duration(self.speech.quiet) >= CUT_PAUSE {
            self.floor.said();
            self.give(out)?;
        }
        if !silent && self.speech.sounded.is_none() {
            self.speech.sounded = Some(0);
            let from = &mut self.speech.said_from_ms;
            let heard = self.heard_to_ms;
            *from = from.or(heard.map(|heard| heard.saturating_add(QUESTION_TAIL_MS)));
            if let Some(tracker) = self.utterances.as_mut() {
                tracker.on_reply_started();
            }
        }
        // Silence before a reply first sounds is counted, and is not the reply's audio.
        if let Some(told) = &mut self.speech.sounded
            && let Some(chunk) = self.replies.audio(Some(reply), None, data)
        {
            if !silent {
                if *told == 0 {
                    self.substantive_fired = false;
                }
                *told = told.saturating_add(chunk.data.len() as u64);
            }
            // The person's words come before the sound that answers them.
            if !self.substantive_fired
                && *told > 0
                && let Some(min_dur) = self.boundary.substantive_after
                && self.replies.format.duration(*told) >= min_dur
            {
                self.substantive_fired = true;
                if let Some(tracker) = self.utterances.as_mut()
                    && let Some((text, why)) = tracker.on_substantive_reply()
                {
                    out.emit(LiveEvent::PersonSaid { text, why })?;
                }
            }
            out.emit(LiveEvent::Audio(chunk))?;
        }
        let quiet = self.replies.format.duration(self.speech.quiet);
        let cut_ends_after = match self.boundary.cut_ends_after {
            Duration::ZERO => CUT_PAUSE,
            chosen => chosen,
        };
        if cut && silent && quiet >= cut_ends_after {
            self.end(reply, ReplyEndReason::Cut, out)?;
        } else if quiet >= self.boundary.silence_ends_after {
            if self.boundary.hold_for_backend && self.waiting_for_backend(reply) {
                self.speech.held_for_backend = true;
            } else {
                self.end(reply, ReplyEndReason::Silence, out)?;
                self.floor.said();
            }
        }
        self.give(out)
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
            ..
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
        let echo = event
            .error_echo(
                parsed.client_event_id.as_deref(),
                parsed.event_id.as_deref().filter(|_| self.config.legacy),
            )
            .filter(|_| generic);
        let (command, kind) = echo
            .and_then(|wire| {
                self.receipts
                    .take_wire(&self.ids, wire, |_| true)
                    .or_else(|| self.item_errors.take_wire(&self.ids, wire, |_| true))
            })
            .unzip();
        // The endpoint refuses a command and keeps the session, whatever the
        // code. One asked to close stays muted and takes no second close.
        let class = match kind {
            Some(PendingKind::Close) => ErrorClass::EndsSession,
            Some(_) => ErrorClass::Survivable,
            None => class,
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
    ) -> Result<(), Stop> {
        use LiveInput::{Control, Media};
        let (command, control) = match input {
            Control(id, control) => (id, control),
            Media(LiveMedia::Track(data)) if self.ready => {
                return self.hear(data, out).map_err(Stop::from);
            }
            Media(LiveMedia::Audio(samples)) => {
                if self.sends_audio()
                    && let Some(frame) = self.input_track.push(now, samples, out)?
                {
                    Self::append_audio(frame, out)?;
                }
                return Ok(());
            }
            Media(LiveMedia::Activity(activity)) => {
                if matches!(
                    activity,
                    Activity::Started | Activity::Ended | Activity::EndedAt(_)
                ) {
                    (self.sounds, self.says) = (false, false);
                }
                match activity {
                    Activity::Started => self.floor.speaks(now),
                    Activity::Ended | Activity::EndedAt(_) => self.floor.stopped(now),
                    // It vouches for nothing any more.
                    Activity::Stopped => {
                        self.floor.clear();
                        self.give(out)?;
                    }
                    Activity::Lagging { .. } => {}
                }
                if let Some(tracker) = self.utterances.as_mut() {
                    tracker.on_activity(self.input_track.position(), activity);
                    while let Some((text, why)) = tracker.pass_marks(now, self.input_track.sent()) {
                        out.emit(LiveEvent::PersonSaid { text, why })?;
                    }
                }
                return Ok(());
            }
            // Ignore track frames before startup. The provider detects end of speech.
            Media(LiveMedia::Track(_) | LiveMedia::EndOfSpeech) => return Ok(()),
        };
        use GptLiveControl::*;
        use LiveControl::{Close, Cut, Native, Text, ToolResult};

        let invalid = |field, value: &str, reason| {
            Err(LiveError::Invalid(SetupError::new(field, value, reason)).into())
        };
        // Whether the command makes a Responses item, which only an error answers.
        let backend = match &control {
            Cut { reply, played } => return self.replies.local_cut(*reply, *played, out),
            Close => {
                if !self.ready {
                    self.replies.local_close(out)?;
                } else if self.closing.is_none() {
                    out.send(LiveLane::Control, r#"{"type":"session.close"}"#.to_owned())?;
                    self.closing = Some(now.saturating_add(self.options.close_wait));
                }
                return Ok(());
            }
            Native(CloseWithReceipt) if self.closing.is_some() => {
                return Err(LiveError::Unsupported("session close already requested").into());
            }
            Native(Context {
                about: Some(id), ..
            }) if id.trim().is_empty() => {
                return invalid("delegation_id", "", "delegation id must not be empty");
            }
            Native(RemoveDecisionItem(id)) if id.trim().is_empty() => {
                return invalid("decision_item_id", id, "decision item id must not be empty");
            }
            Native(Update(patch))
                if self.config.delegation.questions().is_some()
                    && patch.extra.as_ref().is_some_and(|extra| {
                        extra.pointer("/delegation/questions").is_some()
                            || extra.pointer("/delegation/decisions/questions").is_some()
                    }) =>
            {
                return invalid(
                    "session_update.extra.delegation",
                    "questions",
                    "Decisions replies are checked against the questions configured at startup",
                );
            }
            // The provider answers these with an error that ends the session.
            Text(_) | Native(BackendItem(_) | RunBackend)
                if !self.config.legacy
                    && matches!(
                        *self.config.delegation,
                        Delegation::None | Delegation::Client | Delegation::Decisions { .. }
                    ) =>
            {
                return Err(LiveError::Unsupported(
                    "GPT Live takes text and backend items only with Delegation::Responses",
                )
                .into());
            }
            Native(BackendItem(item)) if text(item, "/type").trim().is_empty() => {
                let kind = if item.is_object() {
                    "object missing non-empty `type`"
                } else {
                    wire::json_value_kind(item)
                };
                return invalid(
                    "backend_item",
                    kind,
                    "backend item must be a JSON object with a non-empty string `type`",
                );
            }
            Text(_) | Native(BackendItem(_)) => Ok(true),
            // Defer an unknown-call refusal until after the usual id and capacity checks.
            ToolResult { reply, call, .. } => self.replies.backend_result(*reply, call),
            _ => Ok(false),
        };
        let config = &self.config;
        let item = matches!(backend, Ok(true));
        let holds = matches!(control, ToolResult { .. })
            && matches!(backend, Ok(false))
            && !self.floor.is_free();
        // Error-only ids must never evict commands waiting for an acknowledgment.
        let (table, deadline) = if item && !config.legacy {
            (&mut self.item_errors, None)
        } else {
            // One that is held may wait for longer than its receipt could take.
            let deadline = self.options.receipt_deadline.filter(|_| !holds);
            (&mut self.receipts, deadline)
        };
        let (wire, register) = table.prepare(&mut self.ids, command, now, deadline)?;
        let create = |out: &mut _, item: ResponseItem<'_>, kind| {
            send(out, config.command(&wire, ItemCreate { item })).map(|()| kind)
        };
        let append = |out: &mut _, channel, content: &str, about: Option<&str>| {
            let event = ContextAppend {
                kind: context_channel_event(channel),
                delegation_id: (!config.legacy
                    || channel == ContextChannel::Commentary
                    || about.is_some())
                .then_some(about),
                content,
            };
            send(out, config.command(&wire, event)).map(|()| PendingKind::Context(channel))
        };
        let simple = |out: &mut _, kind| send(out, config.command(&wire, signal(kind)));
        let mut queued = None;
        let pending = match control {
            Text(said) => create(out, ResponseItem::user(said), PendingKind::Text)?,
            Native(BackendItem(item)) => {
                create(out, ResponseItem::Backend(&item), PendingKind::BackendItem)?
            }
            ToolResult {
                reply,
                call,
                output,
            } if holds => {
                let event = ContextAppend {
                    kind: context_channel_event(ContextChannel::Commentary),
                    delegation_id: Some(Some(call.as_str())),
                    content: &output,
                };
                let frame = serde_json::to_string(&config.command(&wire, event));
                let frame = frame.map_err(|error| ProviderError::request(error.to_string()))?;
                self.replies.name(reply, &call)?;
                self.replies.answer(reply, &call, frame, false)?;
                PendingKind::Context(ContextChannel::Commentary)
            }
            ToolResult { call, output, .. } => {
                let kind = if backend? {
                    let item = ResponseItem::FunctionCallOutput {
                        call_id: &call,
                        output: &output,
                    };
                    create(out, item, PendingKind::BackendItem)?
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
                send(out, config.command(&wire, encode_decision_item(item)?))?;
                PendingKind::AddDecisionItem
            }
            Native(RemoveDecisionItem(item_id)) => {
                let delete = DecisionItemDelete { item_id: &item_id };
                send(out, config.command(&wire, delete))?;
                PendingKind::RemoveDecisionItem(item_id)
            }
            Native(CloseWithReceipt) => {
                simple(out, "session.close")?;
                self.closing = Some(now.saturating_add(self.options.close_wait));
                PendingKind::Close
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
                    encode_session_patch(config, &patch)?
                } else {
                    json!({})
                };
                let update = object! {"type": "session.update", "session": session};
                send(out, config.command(&wire, update))?;
                PendingKind::Update
            }
            Native(RunBackend) => {
                simple(out, "response.create")?;
                let pending = &self.pending_backend_delegations;
                let resume = pending.front().filter(|owner| {
                    pending.len() == 1
                        && owner.waiting_calls.is_empty()
                        && !owner.settled_calls.is_empty()
                });
                PendingKind::RunBackend(resume.map(|d| Arc::downgrade(&d.id)))
            }
            Cut { .. } | Close => return Ok(()),
        };
        register(pending);
        if let Some(call) = queued {
            if item {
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
    use crate::json_utils::Lenient;

    obj.get("item").is_some_and(|item| {
        item.arr("content").iter().any(|part| {
            part.str("audio").is_some_and(|s| !s.is_empty())
                || matches!(
                    part.str("type"),
                    Some("input_audio" | "audio" | "output_audio")
                )
        })
    })
}
