//! Stateful Responses WebSocket sessions. [`ResponsesTurns`] is the machine:
//! one turn in flight, chained to the response id the last turn left.
//! [`ResponsesWebSocketSession`] runs it on a [`LinkSession`] over a socket.
//!
//! ```
//! use rig_core::providers::openai::responses_api::websocket::ResponsesWebSocketCreateOptions;
//! let options = ResponsesWebSocketCreateOptions::warmup();
//! assert_eq!(options.generate, Some(false));
//! ```

use crate::completion;
use crate::completion::options::FinalBody;
use crate::driver::{Emitted, Model, Opened, Opening};
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{self, NoBody};
use crate::json_utils::remove_preserving_order;
use crate::link::{Ordered, Protocol, Sole};
use crate::operation::{Completion, ReplyFold};
use crate::providers::openai::responses_api::streaming::{
    ResponsesDecoder, ResponsesEvent, classify_responses_payload, document, is_lifecycle_event,
};
use crate::providers::openai::responses_api::wire::Responses;
use crate::session::{Clock, Input, LinkSession, Machine, Turn, Tx};
use crate::streaming::Item;
use crate::wire::reply::Note;
use crate::wire::{Call, Mode, Operation, Wire, WireFrame};
use crate::ws_client::{ConnectOptions, WebSocketClientExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::ops::ControlFlow;
use std::task::Poll;
use std::time::Duration;

/// The websocket endpoint's path, appended to the client's configured base URL.
const WEBSOCKET_PATH: &str = "responses";

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Request-ID header read from the reply an error preserved.
const REQUEST_ID_HEADER: Option<&'static str> =
    crate::providers::openai::wire::OPENAI.request_id_header;

/// Options for a `response.create` message sent over OpenAI WebSocket mode.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResponsesWebSocketCreateOptions {
    /// When set to `false`, OpenAI prepares request state without generating a model output.
    ///
    /// This is the "warmup" mode described in the OpenAI WebSocket mode guide.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generate: Option<bool>,
}

impl ResponsesWebSocketCreateOptions {
    /// Creates warmup options equivalent to `generate: false`.
    #[must_use]
    pub fn warmup() -> Self {
        Self {
            generate: Some(false),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
enum ClientEvent {
    #[serde(rename = "response.create")]
    Create(FinalBody),
}

/// A protocol error event emitted by OpenAI WebSocket mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesWebSocketErrorEvent {
    /// The event type.
    #[serde(rename = "type")]
    pub kind: ResponsesWebSocketErrorEventKind,
    /// The provider error payload.
    pub error: ResponsesWebSocketErrorPayload,
}

impl std::fmt::Display for ResponsesWebSocketErrorEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}

/// The event kind for an OpenAI WebSocket protocol error.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ResponsesWebSocketErrorEventKind {
    #[serde(rename = "error")]
    Error,
}

/// The payload carried by an OpenAI WebSocket protocol error event.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResponsesWebSocketErrorPayload {
    /// Provider-specific error code when supplied.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Human-readable error message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Any extra fields supplied by the provider.
    #[serde(flatten, default)]
    pub extra: Map<String, Value>,
}

impl std::fmt::Display for ResponsesWebSocketErrorPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (&self.code, &self.message) {
            (Some(code), Some(message)) => write!(f, "{code}: {message}"),
            (None, Some(message)) => f.write_str(message),
            (Some(code), None) => f.write_str(code),
            (None, None) => f.write_str("OpenAI websocket error"),
        }
    }
}

/// The optional `response.done` event emitted by OpenAI WebSocket mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsesWebSocketDoneEvent {
    /// The event type.
    #[serde(rename = "type")]
    pub kind: ResponsesWebSocketDoneEventKind,
    /// The provider payload for the finished response.
    pub response: Value,
}

impl ResponsesWebSocketDoneEvent {
    /// Returns the response ID if the payload includes one.
    #[must_use]
    pub fn response_id(&self) -> Option<&str> {
        self.response.get("id").and_then(Value::as_str)
    }

    fn status(&self) -> Option<&str> {
        self.response.get("status").and_then(Value::as_str)
    }
}

/// The event kind for the terminal websocket event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ResponsesWebSocketDoneEventKind {
    #[serde(rename = "response.done")]
    ResponseDone,
}

/// A server event emitted by OpenAI WebSocket mode.
#[derive(Debug, Clone)]
pub enum ResponsesWebSocketEvent {
    /// A response lifecycle event such as `response.created` or
    /// `response.completed`, with the response object it carries.
    Response {
        /// The event's `type`.
        kind: String,
        /// The response object, as the provider sent it.
        response: Value,
    },
    /// A streaming item or delta event such as `response.output_text.delta`,
    /// as the provider sent it.
    Item(Value),
    /// A protocol-level websocket error event.
    Error(ResponsesWebSocketErrorEvent),
    /// An optional `response.done` event emitted by OpenAI over WebSockets.
    Done(ResponsesWebSocketDoneEvent),
    /// Unrecognized event retained for [`Item::Unknown`] passthrough.
    Unknown(crate::streaming::UnknownPayload),
}

impl ResponsesWebSocketEvent {
    /// Returns the response ID when the event includes one.
    #[must_use]
    pub fn response_id(&self) -> Option<&str> {
        match self {
            Self::Response { response, .. } => response.get("id").and_then(Value::as_str),
            Self::Done(done) => done.response_id(),
            Self::Item(_) | Self::Error(_) | Self::Unknown(_) => None,
        }
    }

    /// Returns `true` when this event ends the current in-flight websocket turn.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        match self {
            Self::Response { kind, .. } => is_terminal_kind(kind),
            Self::Error(_) | Self::Done(_) => true,
            Self::Item(_) | Self::Unknown(_) => false,
        }
    }
}

/// Whether a lifecycle event of `kind` ends the turn.
fn is_terminal_kind(kind: &str) -> bool {
    matches!(
        kind,
        "response.completed" | "response.failed" | "response.incomplete"
    )
}

/// A builder for an OpenAI Responses WebSocket session.
///
/// The default builder applies a 30 second connection timeout and the
/// driver's [`STREAM_IDLE_TIMEOUT`](crate::driver::STREAM_IDLE_TIMEOUT) to
/// each wait for an event.
pub struct ResponsesWebSocketSessionBuilder {
    wire: Responses,
    connect_timeout: Option<Duration>,
    event_timeout: Option<Duration>,
    cache_key: Option<String>,
}

impl ResponsesWebSocketSessionBuilder {
    pub(crate) fn new(wire: Responses) -> Self {
        Self {
            wire,
            connect_timeout: Some(DEFAULT_CONNECT_TIMEOUT),
            event_timeout: Some(crate::driver::STREAM_IDLE_TIMEOUT),
            cache_key: None,
        }
    }

    /// Sets the timeout for establishing the websocket connection.
    #[must_use]
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = Some(timeout);
        self
    }

    /// Waits for the websocket connection with no deadline. The event
    /// timeout is unchanged.
    #[must_use]
    pub fn without_connect_timeout(mut self) -> Self {
        self.connect_timeout = None;
        self
    }

    /// Sets how long the turn in flight may send no event before it fails
    /// as [`ProviderError::Stalled`], counted from when its create was queued
    /// or its last event was read. A ping does not restart it, and neither
    /// does a trailing `response.done` of the turn before.
    #[must_use]
    pub fn event_timeout(mut self, timeout: Duration) -> Self {
        self.event_timeout = Some(timeout);
        self
    }

    /// Waits for each websocket event with no deadline. A create the socket
    /// does not take is still bounded: see [`ResponsesWebSocketSession::send_with_options`].
    #[must_use]
    pub fn without_event_timeout(mut self) -> Self {
        self.event_timeout = None;
        self
    }

    /// Set the prompt-cache routing key, as
    /// [`GenerationOptions::cache_key`](crate::completion::GenerationOptions::cache_key)
    /// does on HTTP: a dialect with a session header sends it as the session
    /// id at the handshake. Without one each connection draws a fresh id.
    #[must_use]
    pub fn cache_key(mut self, key: impl Into<String>) -> Self {
        self.cache_key = Some(key.into());
        self
    }

    /// Open a session over the bundled tungstenite backend with the configured
    /// timeouts. Return handshake construction, transport, or provider errors.
    #[cfg(all(feature = "tungstenite", not(target_family = "wasm")))]
    #[cfg_attr(docsrs, doc(cfg(feature = "tungstenite")))]
    pub async fn connect(self) -> Result<ResponsesWebSocketSession, ProviderError> {
        self.connect_with(&rig_http::tungstenite::TungsteniteClient::new())
            .await
    }

    /// Open a session over `backend` with the configured timeouts, timed by
    /// the wall clock. Return handshake construction, transport, or provider errors.
    pub async fn connect_with<W>(
        self,
        backend: &W,
    ) -> Result<ResponsesWebSocketSession, ProviderError>
    where
        W: WebSocketClientExt,
    {
        self.connect_on(backend, web_time::Instant::now()).await
    }

    /// [`Self::connect_with`], with the session's time read from `clock`:
    /// the event timeout and the bound of its close run on it.
    pub async fn connect_on<W, C>(
        self,
        backend: &W,
        clock: C,
    ) -> Result<ResponsesWebSocketSession<C>, ProviderError>
    where
        W: WebSocketClientExt,
        C: Clock,
    {
        let request = websocket_request(&self.wire, self.cache_key.as_deref())?;
        let options = ConnectOptions::new().with_timeout(self.connect_timeout);
        // The dial is made on `backend` itself, not on a clone of it.
        let socket = backend.connect(request, options).await;
        let opened = socket.map(crate::link::socket::opened);
        let opened = opened.map_err(ProviderError::from_transport_error);
        let opening = Opening::new(std::future::ready(opened));
        let machine = ResponsesTurns::new(self.wire, self.event_timeout);
        let mut session = LinkSession::new(machine, opening);
        // The first input of a link is its opening, or the failure to open.
        if session.turn(&clock).await.map_err(identified)?.is_break() {
            return Err(closed());
        }
        let (session, awaited) = (Some(session), false);
        Ok(ResponsesWebSocketSession {
            session,
            awaited,
            clock,
        })
    }
}

/// The Responses WebSocket wire: JSON text messages on one lane, opened by
/// the handshake request.
pub struct ResponsesSocket;

impl Protocol for ResponsesSocket {
    type Dial = http_client::Request<NoBody>;
    type Up = String;
    type Down = String;
    type Lane = Sole;
    type Mode = Ordered;

    fn size(frame: &String) -> usize {
        frame.len()
    }
}

/// What the owner asks of [`ResponsesTurns`].
pub enum ResponsesAsk {
    /// Send a `response.create` that [`ResponsesTurns::create`] made. One
    /// asked for while a turn is in flight fails the session.
    Create(ResponsesCreate),
    /// Forget the response id kept for chaining: the next turn starts a fresh chain.
    Forget,
}

/// A `response.create` ready to send, with the fold of its reply and the
/// span of its turn.
pub struct ResponsesCreate {
    payload: String,
    fold: ReplyFold,
    span: tracing::Span,
}

/// One server event. The event that ends a turn carries that turn's reply.
pub struct ResponsesTold {
    /// The event, as the provider sent it.
    pub event: ResponsesWebSocketEvent,
    /// The reply of the turn this event ended.
    pub reply: Option<ResponsesReply>,
}

/// The reply of a turn that ended, not folded yet.
pub struct ResponsesReply {
    folding: Result<Folding, ProviderError>,
    ended: bool,
    provider: String,
    span: tracing::Span,
}

impl ResponsesReply {
    /// Fold the turn's events into the normalized response, whose `raw` is
    /// the `Response` they rebuild, as a stream's is. A failed turn, an
    /// error event, a frame the decoder refused and a terminal event with
    /// no response body are each the error.
    pub fn response(self) -> Result<completion::CompletionResponse, ProviderError> {
        let _entered = self.span.enter();
        let (reply, out) = self.folding?;
        let fed = self.ended.then_some(()).ok_or(ProviderError::Truncated);
        crate::driver::settle(reply.state, out.events, fed, &self.provider, Value::Null).outcome
    }

    /// Log what the reply noted, under the turn's span, for a caller who
    /// read the turn by hand and folds no response. A failed turn logged
    /// them when it failed.
    fn log_notes(self) {
        let _entered = self.span.enter();
        if let Ok((mut reply, _)) = self.folding {
            reply.state.notes.drain(..).for_each(Note::log);
        }
    }
}

/// One turn's reply machine, with what it emitted.
type Folding = (
    Box<crate::driver::Reply<Completion, WireFrame, ResponsesDecoder, document::Response>>,
    Emitted<Completion, WireFrame>,
);

/// The turn in flight.
struct Flight {
    /// The turn's reply, until a frame fails it.
    folding: Result<Folding, ProviderError>,
    /// When the create was queued, or the turn's last event was read.
    last_event: Duration,
    /// The turn's span, which every step of its reply runs under.
    span: tracing::Span,
}

impl Flight {
    /// Step the reply with the frame of one event, or fail it with why the
    /// event fails the turn. Returns whether the frame ended the reply.
    fn feed(&mut self, frame: Result<String, ProviderError>) -> bool {
        let _entered = self.span.enter();
        let fed = frame.and_then(|payload| {
            let (reply, out) = self.folding.as_mut().map_err(|error| error.clone())?;
            let frame = Input::Frame(Sole, WireFrame::Text(payload));
            reply.step(Duration::ZERO, frame, out)
        });
        match fed {
            Ok(turn) => turn.is_break(),
            Err(mut error) => {
                // The error replaces the reply, so what the reply noted is
                // logged here and the request id it carried moves over.
                if let Ok((reply, _)) = &mut self.folding {
                    reply.state.notes.drain(..).for_each(Note::log);
                    error = error.with_provider_request_id(reply.state.request_id.take());
                }
                self.folding = Err(error);
                false
            }
        }
    }

    /// Name the turn by the handshake's `request_id` where it has none of
    /// its own, on its reply or its error and on its span.
    fn identify(&mut self, request_id: Option<&String>) {
        match &mut self.folding {
            Ok((reply, _)) if reply.state.request_id.is_none() => {
                reply.state.request_id = request_id.cloned();
            }
            Ok(_) => {}
            Err(error) => *error = error.clone().with_provider_request_id(request_id.cloned()),
        }
        crate::driver::record_request_id(&self.span, request_id.map(String::as_str));
    }
}

/// The state of a Responses WebSocket session: at most one turn in flight,
/// and the response id the next turn chains from. A completed or incomplete
/// response sets it, and a failed one, an error event or
/// [`ResponsesAsk::Forget`] clears it. A `response.done` that ends a turn
/// with status `completed` or `incomplete`, or with none, sets it to its own
/// id and clears it when it has none; with `in_progress` or `queued` it
/// leaves it, and with any other status clears it. A turn in flight that
/// reads no event for the event timeout fails the session as
/// [`ProviderError::Stalled`]. A link that closes or fails under a turn
/// fails the session with that end.
pub struct ResponsesTurns {
    wire: Responses,
    previous_response_id: Option<String>,
    /// The id of the turn whose trailing `response.done` may still arrive,
    /// `Some(None)` when that turn's response had no id: such a done is
    /// awaited until the next turn reads any event.
    pending_done: Option<Option<String>>,
    /// Set by a create and taken only by [`Self::land`], at a terminal event.
    flight: Option<Flight>,
    event_timeout: Option<Duration>,
    /// The request id the handshake gave, which every turn's reply carries.
    request_id: Option<String>,
}

fn in_flight() -> ProviderError {
    ProviderError::Provider(
        "An OpenAI websocket response is already in flight on this session".to_string(),
    )
}

impl ResponsesTurns {
    /// A session's state before its first turn. A turn in flight that reads
    /// no event for `event_timeout` fails; `None`, or a timeout longer than
    /// a browser's timer takes, waits indefinitely.
    pub fn new(wire: Responses, event_timeout: Option<Duration>) -> Self {
        Self {
            wire,
            previous_response_id: None,
            pending_done: None,
            flight: None,
            event_timeout: event_timeout.filter(|idle| *idle <= crate::driver::LONGEST_TIMER),
            request_id: None,
        }
    }

    /// Return the response ID retained for automatic chaining, if any.
    #[must_use]
    pub fn previous_response_id(&self) -> Option<&str> {
        self.previous_response_id.as_deref()
    }

    /// Whether a turn was sent and has not read its terminal event.
    #[must_use]
    pub fn in_flight(&self) -> bool {
        self.flight.is_some()
    }

    /// The `response.create` for a Rig completion request, chained to the
    /// retained response id unless the request names its own. Fails, and
    /// changes nothing, while a turn is in flight or for a request the wire
    /// cannot encode.
    pub fn create(
        &self,
        mut completion_request: crate::completion::CompletionRequest,
        options: ResponsesWebSocketCreateOptions,
    ) -> Result<ResponsesCreate, ProviderError> {
        if self.in_flight() {
            return Err(in_flight());
        }
        // Null params are no params, so the session's own fields can be added.
        let params = &mut completion_request.additional_params;
        params.take_if(|params| params.is_null());
        // A request that names no `previous_response_id` continues the
        // session's chain, so the history is shaped as a stored
        // continuation's.
        let named = params
            .as_ref()
            .and_then(|params| params.get("previous_response_id"));
        let chain = self.previous_response_id.clone();
        let chain = chain.filter(|_| named.is_none_or(Value::is_null));
        let fields = [
            ("generate", options.generate.map(Value::Bool)),
            ("previous_response_id", chain.map(Value::String)),
        ];
        for (name, value) in fields {
            let object = || Value::Object(Map::new());
            if let Some(value) = value
                && let Some(params) = params.get_or_insert_with(object).as_object_mut()
            {
                params.insert(name.to_owned(), value);
            }
        }
        // The session sends without the driver, so it shapes the history
        // for the model the way the driver does.
        let describe = self.wire.describe();
        let completion_request = Completion::prepare(completion_request, &describe)?;
        // The fold opens the turn's span, which the call keeps for the session.
        let mut call = Call::new(&describe, Mode::Streaming);
        let fold = Completion::fold(&completion_request, &mut call);
        // The HTTP body, without the `stream` and `background` flags an
        // event-driven session ignores.
        let payload = ClientEvent::Create(
            self.wire
                .responses_request(&completion_request, super::Delivery::WebSocket)?,
        );
        crate::providers::internal::trace_json(
            crate::providers::internal::LogTarget::Completions,
            "OpenAI websocket request",
            &payload,
        );
        let payload = serde_json::to_string(&payload)?;
        let span = call.span;
        Ok(ResponsesCreate {
            payload,
            fold,
            span,
        })
    }

    /// Read one message. A trailing `response.done` of a turn that already
    /// ended is dropped. Every other event is emitted and, with a turn in flight,
    /// restarts its timeout, is fed to its reply, and ends it when it is terminal.
    /// A message that is no event fails the session: it cannot be told, and
    /// the turn's reply alone would hide it from a caller who reads by hand.
    fn read(
        &mut self,
        now: Duration,
        payload: String,
        out: &mut Tx<ResponsesSocket, ResponsesTold>,
    ) -> Turn {
        let Some(event) = parse_server_event(&payload)? else {
            return Ok(ControlFlow::Continue(()));
        };
        if let ResponsesWebSocketEvent::Done(done) = &event
            && let Some(pending) = &self.pending_done
            && pending.as_deref() == done.response_id()
        {
            self.pending_done = None;
            return Ok(ControlFlow::Continue(()));
        }
        let ended = match &mut self.flight {
            Some(flight) => {
                // A done that names no response is the last turn's only before this turn's first event.
                self.pending_done.take_if(|pending| pending.is_none());
                flight.last_event = now;
                flight.feed(reply_frame(&event, payload))
            }
            None => false,
        };
        let provider = self.wire.describe().name.to_owned();
        let reply = self.land(&event).map(|flight| ResponsesReply {
            folding: flight.folding,
            ended,
            provider,
            span: flight.span,
        });
        out.emit(ResponsesTold { event, reply })?;
        Ok(ControlFlow::Continue(()))
    }

    /// End the turn in flight if `event` is terminal, and set what the next
    /// turn chains from. The only way out of a turn.
    fn land(&mut self, event: &ResponsesWebSocketEvent) -> Option<Flight> {
        if !event.is_terminal() {
            return None;
        }
        let flight = self.flight.take()?;
        match event {
            ResponsesWebSocketEvent::Response { kind, response } => {
                let id = response.get("id").and_then(Value::as_str);
                // An incomplete turn still produced a response the next
                // turn can chain from, like a completed one.
                self.previous_response_id =
                    id.filter(|_| kind != "response.failed").map(str::to_owned);
                self.pending_done = Some(id.map(str::to_owned));
            }
            ResponsesWebSocketEvent::Done(done) => {
                match done.status() {
                    Some("completed" | "incomplete") | None => {
                        self.previous_response_id = done.response_id().map(str::to_owned);
                    }
                    Some("in_progress" | "queued") => {}
                    Some(_) => self.previous_response_id = None,
                }
                self.pending_done = None;
            }
            ResponsesWebSocketEvent::Error(_)
            | ResponsesWebSocketEvent::Item(_)
            | ResponsesWebSocketEvent::Unknown(_) => {
                self.previous_response_id = None;
                self.pending_done = None;
            }
        }
        Some(flight)
    }
}

impl Machine for ResponsesTurns {
    type Link = ResponsesSocket;
    type Command = ResponsesAsk;
    type Event = ResponsesTold;

    fn step(
        &mut self,
        now: Duration,
        input: Input<ResponsesAsk, ResponsesSocket>,
        out: &mut Tx<ResponsesSocket, ResponsesTold>,
    ) -> Turn {
        match input {
            Input::Command(ResponsesAsk::Create(create)) => {
                // One turn at a time: a second create would interleave two replies.
                if self.in_flight() {
                    return Err(in_flight());
                }
                out.send(Sole, create.payload)?;
                let (decoder, document) = (self.wire.decoder(), self.wire.reassembler());
                let reply = crate::driver::Reply::new(create.fold, decoder, Some(document));
                let flight = self.flight.insert(Flight {
                    folding: Ok((Box::new(reply), Default::default())),
                    last_event: now,
                    span: create.span,
                });
                // A turn has no reply of its own to name: the handshake's id names it.
                flight.identify(self.request_id.as_ref());
            }
            Input::Command(ResponsesAsk::Forget) => self.previous_response_id = None,
            Input::Frame(Sole, payload) => return self.read(now, payload, out),
            Input::Closed(_) if !self.in_flight() => return Ok(ControlFlow::Break(())),
            Input::Closed(close) => {
                let reason = close.map(|close| close.reason);
                let reason = reason.filter(|reason| !reason.is_empty());
                let reason = reason.unwrap_or_else(|| "without a close reason".to_string());
                return Err(ProviderError::Provider(format!(
                    "The OpenAI websocket connection closed {reason}"
                )));
            }
            Input::Failed(error) => return Err(error),
            Input::Tick => {
                if let Some(idle) = self.event_timeout
                    && self.deadline().is_some_and(|deadline| now >= deadline)
                {
                    return Err(ProviderError::Stalled(idle));
                }
            }
            Input::Opened(meta) => {
                let header = self.wire.provider.dialect.request_id_header;
                self.request_id = meta.request_id.or_else(|| {
                    let headers = meta.headers.as_ref()?;
                    crate::driver::http_transport::request_id_from(headers, header)
                });
                // A create commanded before the link's opening was read is in flight unnamed.
                if let Some(flight) = &mut self.flight {
                    flight.identify(self.request_id.as_ref());
                }
            }
            Input::Datagram(_) | Input::Lane(..) => {}
        }
        Ok(ControlFlow::Continue(()))
    }

    fn deadline(&self) -> Option<Duration> {
        let last_event = self.flight.as_ref()?.last_event;
        Some(last_event.saturating_add(self.event_timeout?))
    }
}

fn closed() -> ProviderError {
    ProviderError::Provider("The OpenAI websocket session is closed".to_string())
}

/// Sequential Responses session with automatic response-ID chaining: a
/// [`LinkSession`] of [`ResponsesTurns`] and the clock it is timed by.
/// A request's own `previous_response_id` replaces the chain's for that request
/// only. Call [`Self::close`] to perform a close handshake. A session that
/// failed has dropped its socket and its chain, and refuses a send or a read.
/// A turn whose reply is an error leaves the session open.
pub struct ResponsesWebSocketSession<C = web_time::Instant> {
    /// `None` once the session failed or was closed.
    session: Option<LinkSession<ResponsesTurns>>,
    /// A turn was sent, and the caller has not read its terminal event.
    awaited: bool,
    clock: C,
}

impl<C: Clock> ResponsesWebSocketSession<C> {
    /// Build a session over a link that is already open and authenticated,
    /// such as [`socket::opened`](crate::link::socket::opened) of an
    /// accepted socket, timed by `clock`.
    /// A turn in flight that sends no event for `event_timeout` fails as
    /// [`ProviderError::Stalled`]; `None` sets no deadline for an event, and
    /// leaves the bounds of a send and of the close as they are.
    pub fn from_opened(
        wire: Responses,
        opened: Opened<String, String>,
        event_timeout: Option<Duration>,
        clock: C,
    ) -> Self {
        let machine = ResponsesTurns::new(wire, event_timeout);
        let (session, awaited) = (Some(LinkSession::from_opened(machine, opened)), false);
        Self {
            session,
            awaited,
            clock,
        }
    }

    /// Return the response ID retained for automatic chaining, if any.
    #[must_use]
    pub fn previous_response_id(&self) -> Option<&str> {
        self.session.as_ref()?.machine().previous_response_id()
    }

    /// Clears the cached `previous_response_id` so the next turn starts a fresh chain.
    pub fn clear_previous_response_id(&mut self) {
        // A session that is over keeps no chain, so its refusal says nothing new.
        drop(self.command(ResponsesAsk::Forget));
    }

    /// Step the machine with `ask` at the clock's time.
    fn command(&mut self, ask: ResponsesAsk) -> Result<(), ProviderError> {
        let session = self.session.as_mut().ok_or_else(closed)?;
        let turn = session.command(self.clock.now(), ask);
        self.turned(turn)
    }

    /// How a turn or a command went. An error dropped the link, so the
    /// session is let go of; one that is over stays for [`Self::close`].
    fn turned(&mut self, turn: Turn) -> Result<(), ProviderError> {
        match turn {
            Ok(ControlFlow::Continue(())) => Ok(()),
            Ok(ControlFlow::Break(())) => Err(closed()),
            Err(error) => {
                self.session = None;
                Err(identified(error))
            }
        }
    }

    /// Sends a `response.create` event for a Rig completion request.
    pub async fn send(
        &mut self,
        completion_request: crate::completion::CompletionRequest,
    ) -> Result<(), ProviderError> {
        self.send_with_options(
            completion_request,
            ResponsesWebSocketCreateOptions::default(),
        )
        .await
    }

    /// Sends a `response.create` event with explicit websocket-mode options.
    /// Fails while the caller has not read the last turn's terminal event.
    ///
    /// The create is queued, and one poll of the session follows: it hands
    /// the create to the socket when the socket is ready, and may read what
    /// the socket holds. So this call can return a read's error, and a
    /// terminal event it read has already moved
    /// [`Self::previous_response_id`]. `Ok` does not mean the create was
    /// written or flushed. A later [`Self::next_event`] with no event waiting
    /// polls the session again and can hand the create over, and
    /// [`Self::close`] writes and flushes it inside its bound.
    /// [`Self::completion`] and [`Self::warmup`] send first, so they fail
    /// and poll nothing until the turn's terminal event was read. A session
    /// dropped first may have sent nothing.
    ///
    /// A create over 4 MiB as JSON is refused with [`LinkError::Full`](crate::error::LinkError::Full)
    /// before the socket sees it. One the socket does not take within 10
    /// seconds fails the session with [`LinkError::Stuck`](crate::error::LinkError::Stuck),
    /// with or without an event timeout. The event timeout counts from here,
    /// so it can pass before the create was written. Both failures end the session.
    ///
    /// The call does not wait once polled, so dropping it then changes
    /// nothing: the create stays queued and the turn in flight.
    pub async fn send_with_options(
        &mut self,
        completion_request: crate::completion::CompletionRequest,
        options: ResponsesWebSocketCreateOptions,
    ) -> Result<(), ProviderError> {
        let session = self.session.as_mut().ok_or_else(closed)?;
        if self.awaited {
            return Err(in_flight());
        }
        let create = session.machine().create(completion_request, options)?;
        self.command(ResponsesAsk::Create(create))?;
        self.awaited = true;
        let Some(session) = self.session.as_mut() else {
            return Err(closed());
        };
        // One poll of a turn hands over what the socket is ready for.
        let polled =
            std::future::poll_fn(|cx| Poll::Ready(session.poll_turn(cx, &self.clock))).await;
        match polled {
            Poll::Ready(turn) => self.turned(turn),
            Poll::Pending => Ok(()),
        }
    }

    /// Returns the next server event, waiting for one only while a turn is in flight.
    ///
    /// Each event of a turn is also fed to the turn's reply, as
    /// [`Self::completion`] needs, so reading by hand costs the decoding and
    /// keeps the reply's parts until the terminal event. An event of an
    /// unknown kind is reported in the log by that reply, and not once a
    /// frame has failed it. Dropping this call leaves the turn in flight
    /// with its reply: read on with this method, or close.
    pub async fn next_event(&mut self) -> Result<ResponsesWebSocketEvent, ProviderError> {
        let told = self.told().await?;
        if let Some(reply) = told.reply {
            reply.log_notes();
        }
        Ok(told.event)
    }

    /// The next event the machine emitted, turning the session until it has
    /// one. With none waiting and no turn in flight there is nothing to wait for.
    async fn told(&mut self) -> Result<ResponsesTold, ProviderError> {
        loop {
            let session = self.session.as_mut().ok_or_else(closed)?;
            if let Some(told) = session.event() {
                self.awaited &= told.reply.is_none();
                return Ok(told);
            }
            if !self.awaited {
                return Err(ProviderError::Provider(
                    "No OpenAI websocket response is currently in flight on this session"
                        .to_string(),
                ));
            }
            let turn = session.turn(&self.clock).await;
            self.turned(turn)?;
        }
    }

    /// The event that ends the turn in flight, and the turn's reply.
    async fn ended(&mut self) -> Result<(ResponsesWebSocketEvent, ResponsesReply), ProviderError> {
        loop {
            let told = self.told().await?;
            if let Some(reply) = told.reply {
                return Ok((told.event, reply));
            }
        }
    }

    /// Sends a warmup turn (`generate: false`) and returns the resulting response ID.
    pub async fn warmup(
        &mut self,
        completion_request: crate::completion::CompletionRequest,
    ) -> Result<String, ProviderError> {
        self.send_with_options(
            completion_request,
            ResponsesWebSocketCreateOptions::warmup(),
        )
        .await?;
        let (event, reply) = self.ended().await?;
        reply.response()?;
        Ok(event.response_id().unwrap_or_default().to_owned())
    }

    /// Sends a completion turn and collects the final OpenAI response,
    /// normalized; its `raw` is the `Response` the turn's events rebuild.
    /// A frame the reply's decoder refuses fails the turn, not the session:
    /// the error is returned when the turn's terminal event arrives, and
    /// the session then accepts a send. Dropping this call, or
    /// [`Self::warmup`], after its send leaves the turn in flight: no call
    /// resumes it, so read to its terminal event with [`Self::next_event`]
    /// before the next send, or close.
    pub async fn completion(
        &mut self,
        completion_request: crate::completion::CompletionRequest,
    ) -> Result<completion::CompletionResponse, ProviderError> {
        self.send(completion_request).await?;
        self.ended().await?.1.response()
    }

    /// Closes the websocket connection in order: this side's close frame,
    /// unless the peer's was read first, then the peer's close or the
    /// socket's end, bounded by the session's close bound on its clock.
    /// A session that failed or was closed has nothing to close.
    ///
    /// A create still queued is written and flushed first. Frames read while
    /// waiting for the peer are dropped, and a read that fails, such as a
    /// binary message that is not UTF-8, fails the close. The bound, 10
    /// seconds, covers all of it from this call. The call takes the session:
    /// dropped before it ends, it drops the socket with no further
    /// handshake, and a second `close` returns `Ok` having done nothing.
    pub async fn close(&mut self) -> Result<(), ProviderError> {
        match self.session.take() {
            Some(session) => (session.close(&self.clock).await)
                .map(drop)
                .map_err(identified),
            None => Ok(()),
        }
    }
}

impl<C> Drop for ResponsesWebSocketSession<C> {
    fn drop(&mut self) {
        if let Some(session) = &self.session {
            tracing::warn!(
                target: "rig::completions",
                in_flight = session.machine().in_flight(),
                "Dropping an OpenAI websocket session without calling close(); the connection will end without a close handshake"
            );
        }
    }
}

/// What the reply of the turn in flight is fed for `event`, which arrived
/// as `payload`, or why the event fails the turn.
fn reply_frame(event: &ResponsesWebSocketEvent, payload: String) -> Result<String, ProviderError> {
    match event {
        // A failed turn is reported from its own envelope; only a completed
        // or incomplete one reaches the decoder, whose end closes the turn.
        ResponsesWebSocketEvent::Response { kind, response } if is_terminal_kind(kind) => {
            terminal_response_result(response).map(|()| payload)
        }
        // `response.done` carries the response object itself, which is the
        // decoder's whole-body shape: hand it over as the frame it is.
        ResponsesWebSocketEvent::Done(done) if done.response.is_object() => {
            terminal_response_result(&done.response)?;
            Ok(serde_json::to_string(&done.response)?)
        }
        ResponsesWebSocketEvent::Done(done) => {
            let id = done.response_id();
            let id = id.map(|id| format!(" (response_id={id})"));
            Err(ProviderError::Provider(format!(
                "OpenAI websocket turn ended with response.done before a terminal response body was available{}",
                id.unwrap_or_default()
            )))
        }
        // Genuine provider error event: preserve the serialized payload
        // (code + message + any extra fields) so provider_response_json()
        // parses it, matching the response.failed path. No HTTP status on
        // the websocket stream, so status: None.
        ResponsesWebSocketEvent::Error(error) => Err(provider_error_from_event(error)),
        // Unknown frames keep their raw payload.
        ResponsesWebSocketEvent::Response { .. }
        | ResponsesWebSocketEvent::Item(_)
        | ResponsesWebSocketEvent::Unknown(_) => Ok(payload),
    }
}

fn terminal_response_result(response: &Value) -> Result<(), ProviderError> {
    match response.get("status").and_then(Value::as_str) {
        // An incomplete response (e.g. hitting `max_output_tokens`) is a
        // genuine terminal: the partial output and usage are kept, and the
        // decoder maps its status and reason to the finish.
        Some("completed" | "incomplete") | None => Ok(()),
        // Preserve provider error envelopes as reserialized JSON without an HTTP status.
        // Without an error object, return a local diagnostic instead.
        Some("failed") => match response.get("error").filter(|error| !error.is_null()) {
            Some(_) => Err(ProviderError::from_provider_body(response.to_string())),
            None => Err(ProviderError::Provider(
                "OpenAI websocket returned a failed response".to_owned(),
            )),
        },
        Some(other) => Err(ProviderError::Provider(format!(
            "OpenAI websocket response ended in state `{other}`"
        ))),
    }
}

/// Preserve an error event as reserialized provider JSON without an HTTP status.
/// Fall back to its display text if serialization fails.
fn provider_error_from_event(error: &ResponsesWebSocketErrorEvent) -> ProviderError {
    ProviderError::from_provider_body(
        serde_json::to_string(&error).unwrap_or_else(|_| error.to_string()),
    )
}

/// Decode WebSocket error and done events or delegate to Responses classification.
/// Return parsing and classification errors; preserve unknown payloads. An
/// unmodeled payload is reported by the note of the reply it is fed to.
fn parse_server_event(payload: &str) -> Result<Option<ResponsesWebSocketEvent>, ProviderError> {
    #[derive(Deserialize)]
    struct EventType {
        #[serde(rename = "type")]
        kind: String,
    }

    let event_type = serde_json::from_str::<EventType>(payload)?;
    match event_type.kind.as_str() {
        "error" => serde_json::from_str(payload)
            .map(|e| Some(ResponsesWebSocketEvent::Error(e)))
            .map_err(ProviderError::from),
        "response.done" => serde_json::from_str(payload)
            .map(|d| Some(ResponsesWebSocketEvent::Done(d)))
            .map_err(ProviderError::from),
        _ => Ok(
            match crate::driver::triage(classify_responses_payload(payload))? {
                Item::Event(ResponsesEvent::Frame {
                    kind, mut frame, ..
                }) => {
                    if is_lifecycle_event(&kind) {
                        let response = frame
                            .as_object_mut()
                            .and_then(|frame| remove_preserving_order(frame, "response"))
                            .unwrap_or_else(|| Value::Object(Map::new()));
                        Some(ResponsesWebSocketEvent::Response { kind, response })
                    } else {
                        Some(ResponsesWebSocketEvent::Item(frame))
                    }
                }
                // Only the event types above reach here: a frame without a
                // `type` is not a websocket event.
                Item::Event(ResponsesEvent::Whole(value)) => {
                    Some(ResponsesWebSocketEvent::Unknown(value.into()))
                }
                Item::Event(ResponsesEvent::Failure(body)) => {
                    return Err(ProviderError::from_provider_body(body));
                }
                Item::Event(ResponsesEvent::Sentinel) => None,
                Item::Unknown(value) => Some(ResponsesWebSocketEvent::Unknown(value)),
            },
        ),
    }
}

/// Build the handshake request: the websocket URL derived from the client's
/// base URL, carrying the client's own auth headers and the session id
/// `cache_key` gives, or a fresh one.
///
/// The backend supplies the websocket-specific handshake headers; this only
/// states where to connect and who is connecting.
fn websocket_request(
    wire: &Responses,
    cache_key: Option<&str>,
) -> Result<http_client::Request<NoBody>, EncodeError> {
    let url = crate::ws_client::websocket_url(&wire.provider.base_url, WEBSOCKET_PATH)
        .map_err(EncodeError::request)?;

    let request = wire.provider.headers_in_session(
        http_client::Request::builder()
            .method(http::Method::GET)
            .uri(url),
        cache_key,
    );

    request.body(NoBody).map_err(|error| {
        EncodeError::request(format!("Failed to build OpenAI websocket request: {error}"))
    })
}

/// `error` with the request ID of the reply it preserved, if its headers hold
/// one: a rejected upgrade's, or a reply the socket's backend reported later.
fn identified(error: ProviderError) -> ProviderError {
    let provider_request_id = error.provider_response_headers().and_then(|headers| {
        crate::driver::http_transport::request_id_from(headers, REQUEST_ID_HEADER)
    });
    error.with_provider_request_id(provider_request_id)
}

impl<T> Model<Responses, T> {
    /// Start configuring a Responses WebSocket session for this model. Open
    /// it with [`connect_with`](ResponsesWebSocketSessionBuilder::connect_with)
    /// and a backend, or, under the `tungstenite` feature on native targets, with
    /// [`connect`](ResponsesWebSocketSessionBuilder::connect).
    pub fn responses_websocket(&self) -> ResponsesWebSocketSessionBuilder {
        ResponsesWebSocketSessionBuilder::new(self.wire.clone())
    }
}

/// Native sessions and builders are `Send`.
#[cfg(not(target_family = "wasm"))]
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<ResponsesWebSocketSession>();
    assert_send::<ResponsesWebSocketSessionBuilder>();
};

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
