//! Calls a model. A [`Model`] pairs a [`Wire`] (what to send and how to read
//! the reply) with a [`Transport`] (how the payload travels). Its `stream`
//! yields any operation's events as a [`Streamed`], and its `call` is that
//! stream, finished: one decoder, one fold and one response constructor for
//! both.
//!
//! ```no_run
//! use rig_core::completion::CompletionRequest;
//! use rig_core::driver::Model;
//! use rig_core::providers::openai::{self, OpenAIConfig};
//!
//! # async fn example(http: rig_core::http_client::DynHttpClient) -> Result<(), Box<dyn std::error::Error>> {
//! let model = OpenAIConfig::from_env()?.connect(http).responses(openai::GPT_5_2);
//! let response = model.call(CompletionRequest::new("Hello")).await?;
//! # let _ = response;
//! # Ok(())
//! # }
//! ```

use std::convert::Infallible;
use std::future::Future;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use crate::error::{LinkError, ProviderError};
use crate::link::{
    Boxed, DatagramLink, Downlink, Folded, Lane, Link, LinkMode, Ordered, Outgoing, Protocol, Recv,
    Sole,
};
use crate::session::{Input, Machine, Turn, Tx};
use crate::streaming::{Item, Streamed};
use crate::wasm_compat::{WasmBoxedFuture, WasmBoxedStream, WasmCompatSend, WasmCompatSync};
use crate::wire::document::Reassemble;
use crate::wire::reply::{Items, Note};
use crate::wire::{
    Call, Capabilities, Decoder, Descriptor, Flow, Mode, Operation, Out, Request, Response, State,
    Wire, WireEvent,
};
use std::marker::PhantomData;

mod auth;
mod dyn_model;
pub(crate) mod http_transport;
mod local;
mod policy;

pub use auth::{HttpCredentialSource, Signed, StaticBearer};
pub use dyn_model::DynModel;
pub use local::{Local, Step};
pub use policy::{
    AcquirePermit, Backoff, Deadline, Fallback, Hedge, Limits, Permit, PermitPool, Permits,
    PolicyClock, RequestLayer, RequestPlan, Retry, RetryPolicy, StallPolicy, WallClock,
};

/// An endpoint of one provider: a wire bound to a transport.
///
/// The pair holds no invariant, so both halves are public. To share one
/// transport across models, clone it; to send a model's requests another
/// way, replace its transport. The transport defaults to the erased HTTP
/// client, so a model on the default transport is `Model<W>`.
#[derive(Clone, Debug, PartialEq)]
pub struct Model<W, T = crate::http_client::DynHttpClient> {
    /// What to send and how to read the reply.
    pub wire: W,
    /// How the payload travels.
    pub transport: T,
    /// What preparing the last request leaves for the next.
    prepared: crate::wire::Prepared,
    /// How long a streamed reply may send no frame before it fails.
    idle_timeout: Option<Duration>,
    /// Composable request execution plan (permits, deadline, retry, stall,
    /// hedge, fallback, limits).
    plan: RequestPlan,
    /// Monotonic clock driving timers inside [`Self::plan`] and stream stalls.
    clock: policy::SharedClock,
}

/// How long a streamed reply may send no frame, from when it was sent to its
/// first frame or between two, before it fails as
/// [`ProviderError::Stalled`]: five minutes. Only a frame restarts it: any
/// event the wire reads, a provider's ping event included. Bytes that are no
/// frame, such as an event stream's comments, never do. A model that thinks
/// at length is cut only if its provider sends no event for that long.
pub const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(300);

impl<W: Default, T: Default> Default for Model<W, T> {
    fn default() -> Self {
        Self::new(W::default(), T::default())
    }
}

impl<W, T> Model<W, T> {
    /// Pair `wire` with the `transport` that sends it. A streamed reply
    /// that sends no frame for [`STREAM_IDLE_TIMEOUT`] fails.
    pub fn new(wire: W, transport: T) -> Self {
        Self {
            wire,
            transport,
            prepared: crate::wire::Prepared::default(),
            idle_timeout: Some(STREAM_IDLE_TIMEOUT),
            plan: RequestPlan::default(),
            clock: policy::SharedClock::default(),
        }
    }

    /// This model with a streamed reply failing as
    /// [`ProviderError::Stalled`] once it sends no frame for `timeout`, from
    /// when it was sent to its first frame or between two, whatever other
    /// bytes arrive; `None`, or a timeout longer than a browser's timer
    /// takes (about 24.8 days), waits indefinitely. A unary reply is never
    /// timed: it sends nothing until it is whole.
    pub fn with_idle_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.idle_timeout = timeout;
        self
    }

    /// Compose a request [`RequestLayer`] ([`Permits`], [`Deadline`],
    /// [`Retry`], [`StallPolicy`], [`Hedge`], [`Fallback`], or [`Limits`])
    /// onto this model without changing its type.
    #[must_use]
    pub fn layer(mut self, layer: impl RequestLayer) -> Self {
        layer.apply(&mut self.plan);
        self
    }

    /// Apply response [`Limits`] (such as `max_response_bytes`) to this model.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        limits.apply(&mut self.plan);
        self
    }

    /// Replace the [`PolicyClock`] used by request layers and stream stall
    /// timers (for example with a deterministic test clock).
    #[must_use]
    pub fn with_clock(mut self, clock: std::sync::Arc<dyn PolicyClock>) -> Self {
        self.clock = policy::SharedClock(clock);
        self
    }

    /// Read the compiled [`RequestPlan`] attached to this model.
    #[must_use]
    pub fn plan(&self) -> &RequestPlan {
        &self.plan
    }
}

impl<W, T> Model<W, T>
where
    W: Wire<Op = crate::operation::Completion>,
    T: Transport<W>,
{
    /// Every option of `request` this model would refuse, found by preparing
    /// and encoding it as [`Self::call`] does, with nothing sent. It lists
    /// the refusals of the model's catalog entry
    /// ([`ModelSpec::refusals`](crate::catalog::ModelSpec::refusals)) and
    /// those of the wire and its route, all of them rather than the first.
    /// The request's [`OnUnsupported`](crate::completion::OnUnsupported)
    /// policy does not change what is listed, but a request whose
    /// [`GenerationOptions`](crate::completion::GenerationOptions) are
    /// default is not checked against the catalog, as when it is sent.
    ///
    /// The request's messages are not read: its system prompt and a
    /// stand-in prompt take their place, so a check costs the same for any
    /// history. A refusal that depends on what the messages hold, such as
    /// Bedrock's of a cache checkpoint after a reasoning turn, is reported
    /// when the request is sent.
    ///
    /// # Errors
    ///
    /// [`CheckError::Unsupported`](crate::completion::CheckError::Unsupported)
    /// with every refusal, or
    /// [`CheckError::Invalid`](crate::completion::CheckError::Invalid) when the request cannot be built for another
    /// reason.
    pub fn check(
        &self,
        request: &crate::completion::CompletionRequest,
    ) -> Result<(), crate::completion::CheckError> {
        check_with(request, |request| self.dry_run(request))
    }
}

/// The answer of `run`, a dry run of `request` without its messages, for
/// [`Model::check`]. The run goes on past each refusal as under
/// [`OnUnsupported::Ignore`](crate::completion::OnUnsupported::Ignore), so
/// it meets every one; a request whose options are default stays default,
/// so it is not checked against the catalog, as when it is sent.
pub(crate) fn check_with(
    request: &crate::completion::CompletionRequest,
    run: impl FnOnce(crate::completion::CompletionRequest) -> Result<(), ProviderError>,
) -> Result<(), crate::completion::CheckError> {
    use crate::completion::{CheckError, OnUnsupported};
    let mut request = without_messages(request);
    if !request.options.is_default() {
        request.options.on_unsupported = Some(OnUnsupported::Ignore);
    }
    match crate::completion::options::collect_refusals(|| run(request)) {
        (Err(error), _) => Err(CheckError::Invalid(error)),
        (Ok(()), refusals) if refusals.is_empty() => Ok(()),
        (Ok(()), refusals) => Err(CheckError::Unsupported(refusals)),
    }
}

/// `request` with its leading system prompt and a stand-in prompt as its
/// messages, everything else as it is: what [`check_with`] dry-runs.
pub(crate) fn without_messages(
    request: &crate::completion::CompletionRequest,
) -> crate::completion::CompletionRequest {
    use crate::completion::{CompletionRequest, Message};
    let system = request.chat_history.first();
    let system = system.filter(|message| matches!(&***message, Message::System { .. }));
    let stand_in = std::sync::Arc::new(Message::user("check"));
    CompletionRequest {
        chat_history: system.cloned().into_iter().chain([stand_in]).collect(),
        model: request.model.clone(),
        documents: request.documents.clone(),
        tools: request.tools.clone(),
        temperature: request.temperature,
        max_tokens: request.max_tokens,
        tool_choice: request.tool_choice.clone(),
        additional_params: request.additional_params.clone(),
        output_schema: request.output_schema.clone(),
        record_telemetry_content: request.record_telemetry_content,
        accept_unknown_finish_reasons: request.accept_unknown_finish_reasons,
        foreign_reasoning: request.foreign_reasoning,
        options: request.options.clone(),
        provider_options: request.provider_options.clone(),
        cache_points: request.cache_points.clone(),
    }
}

/// An edge: opens links for a protocol over one real transport. For a
/// wire, that is sending its payloads and delivering its replies' frames.
///
/// HTTP clients ([`HttpClientExt`](crate::http_client::HttpClientExt)) are
/// transports for every wire that encodes [`Encoded`](crate::wire::Encoded)
/// requests and reads [`WireFrame`](crate::wire::WireFrame)s. A local
/// runtime, a proxy or a mock is a transport for the wires it serves.
///
/// An edge serves a protocol in the mode its links have. One whose links
/// are a socket's serves an [`Ordered`] protocol:
///
/// ```
/// # use futures::SinkExt;
/// # use rig_core::driver::{Exchange, Opened, Opening, Transport};
/// # use rig_core::link::{Ordered, Protocol, Sole};
/// struct Chat;
/// impl Protocol for Chat {
///     type Dial = ();
///     type Up = ();
///     type Down = ();
///     type Lane = Sole;
///     type Mode = Ordered;
/// }
/// #[derive(Clone)]
/// struct Socket;
/// impl Transport<Chat> for Socket {
///     fn send(&self, _dial: (), _exchange: Exchange) -> Opening<(), ()> {
///         let up = futures::sink::drain().sink_map_err(|never| match never {});
///         Opening::ready(Opened::duplex(up, futures::stream::pending()))
///     }
/// }
/// ```
///
/// and cannot return a socket for a protocol that needs datagrams:
///
/// ```compile_fail,E0308
/// # use futures::SinkExt;
/// # use rig_core::driver::{Exchange, Opened, Opening, Transport};
/// # use rig_core::link::{Datagrams, Protocol, Sole};
/// struct Voice;
/// impl Protocol for Voice {
///     type Dial = ();
///     type Up = ();
///     type Down = ();
///     type Lane = Sole;
///     type Mode = Datagrams;
/// }
/// #[derive(Clone)]
/// struct Socket;
/// impl Transport<Voice> for Socket {
///     fn send(&self, _dial: (), _exchange: Exchange) -> Opening<(), (), Sole, Datagrams> {
///         let up = futures::sink::drain().sink_map_err(|never| match never {});
///         Opening::ready(Opened::duplex(up, futures::stream::pending()))
///     }
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` opens no link for the protocol `{P}`",
    note = "an edge serves a protocol in the mode its links have: compare `{P}`'s `Protocol::Mode` with the protocols `{Self}` implements `Transport` for"
)]
pub trait Transport<P: Protocol>: Clone + WasmCompatSend + WasmCompatSync + 'static {
    /// Open the link for one dial. Nothing is sent until the opening is
    /// first polled. A payload the transport cannot send in the exchange's
    /// mode fails the opening; a failure after the reply opened is its last
    /// frame.
    fn send(&self, dial: P::Dial, exchange: Exchange) -> Opening<P::Down, P::Up, P::Lane, P::Mode>;
}

/// What the driver tells a transport about one send.
#[derive(Clone)]
pub struct Exchange {
    /// How the reply is read.
    pub mode: Mode,
    /// What the HTTP transport puts in the request's extensions, such as
    /// the [`Serving`](crate::serve::Serving) of a dispatched effect.
    pub(crate) extensions: http::Extensions,
}

impl Exchange {
    /// The exchange of a dial that is not a model call: a socket, a stream
    /// session. What [`crate::session::LinkSession::open`] hands an edge.
    pub fn duplex() -> Self {
        let (mode, extensions) = (Mode::Streaming, http::Extensions::new());
        Self { mode, extensions }
    }
}

/// What a caller adds to one send besides the request: the HTTP request's
/// extensions.
#[derive(Default)]
pub(crate) struct Sending {
    pub(crate) extensions: http::Extensions,
}

/// One link that is opening, or was given open. `F` is the frame it delivers, `U`
/// the frame it takes, `L` its lanes and `M` its mode: a plain reply takes
/// none on one, in order.
pub struct Opening<F, U = Infallible, L: Lane = Sole, M: LinkMode = Ordered> {
    open: WasmBoxedFuture<'static, Result<Opened<F, U, L, M>, ProviderError>>,
    /// Whether the link was open when this was made: [`Self::ready`].
    pub(crate) accepted: bool,
}

impl<F: WasmCompatSend + 'static, U: WasmCompatSend + 'static, L: Lane, M: LinkMode>
    Opening<F, U, L, M>
{
    /// The link `open` opens.
    pub fn new(
        open: impl Future<Output = Result<Opened<F, U, L, M>, ProviderError>> + WasmCompatSend + 'static,
    ) -> Self {
        Self {
            open: Box::pin(open),
            accepted: false,
        }
    }

    /// A link that is already open. A session that lets go of it, before
    /// its first turn too, dropped a link that had opened.
    pub fn ready(opened: Opened<F, U, L, M>) -> Self {
        Self {
            accepted: true,
            ..Self::new(std::future::ready(Ok(opened)))
        }
    }

    /// A link that failed to open with `error`.
    pub fn failed(error: ProviderError) -> Self {
        Self::new(std::future::ready(Err(error)))
    }
}

impl<F, U, L: Lane, M: LinkMode> Future for Opening<F, U, L, M> {
    type Output = Result<Opened<F, U, L, M>, ProviderError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.open.as_mut().poll(cx)
    }
}

/// One link a transport opened: its frames, and the facts the transport
/// owns.
pub struct Opened<F, U = Infallible, L: Lane = Sole, M: LinkMode = Ordered> {
    pub(crate) frames: Frames<F, U, L>,
    pub(crate) meta: LinkMeta,
    mode: PhantomData<fn() -> M>,
}

/// The facts a transport owns about a link it opened: what
/// [`Input::Opened`] hands the link's machine.
#[derive(Default)]
#[non_exhaustive]
pub struct LinkMeta {
    /// The provider's transport request id.
    pub request_id: Option<String>,
    /// The reply's HTTP status, when it came over HTTP.
    pub status: Option<http::StatusCode>,
    /// Its HTTP headers.
    pub headers: Option<http::HeaderMap>,
    /// The concrete request path.
    pub route: Option<String>,
    /// The whole reply as one document, when the transport read one.
    pub document: Option<serde_json::Value>,
}

/// A link: one frame already in hand, held inline, a stream of them, or the
/// full shape.
pub(crate) enum Frames<F, U = Infallible, L: Lane = Sole> {
    Once(Option<Result<F, ProviderError>>),
    Stream(WasmBoxedStream<'static, Result<F, ProviderError>>),
    Link(Boxed<F, U, L>),
}

impl<F, U, L: Lane> Unpin for Frames<F, U, L> {}

impl<F: 'static, U: 'static, L: Lane> Frames<F, U, L> {
    /// The next thing the link has: a stream's frames are the main lane's,
    /// and its end is the link's, with no close status.
    pub(crate) fn poll_recv(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Recv<F, L>, ProviderError>> {
        let next = match self {
            Self::Once(frame) => Poll::Ready(frame.take()),
            Self::Stream(frames) => frames.as_mut().poll_next(cx),
            Self::Link(link) => return link.link().poll_recv(cx),
        };
        next.map(|next| match next {
            Some(frame) => frame.map(|frame| Recv::Frame(L::MAIN, frame)),
            None => Ok(Recv::Closed(None)),
        })
    }
}

impl<F: 'static> Frames<F> {
    /// The next frame of a reply, or `None` at its end. Only a link with
    /// the one lane and nothing to send has it.
    pub(crate) async fn next_frame(&mut self) -> Option<Result<F, ProviderError>> {
        loop {
            match std::future::poll_fn(|cx| self.poll_recv(cx)).await {
                Ok(Recv::Frame(_, frame) | Recv::Datagram(frame)) => return Some(Ok(frame)),
                Ok(Recv::Lane(..) | Recv::Pong(_)) => continue,
                Ok(Recv::Closed(_)) => return None,
                Err(error) => return Some(Err(error)),
            }
        }
    }
}

impl<F: WasmCompatSend + 'static> Opened<F> {
    /// A reply of `frames`, in order. A transport failure is the last item.
    pub fn new(
        frames: impl futures::Stream<Item = Result<F, ProviderError>> + WasmCompatSend + 'static,
    ) -> Self {
        Self::of(Frames::Stream(Box::pin(frames)))
    }

    /// A reply that is one `frame`, or the failure that came instead.
    pub fn once(frame: Result<F, ProviderError>) -> Self {
        Self::of(Frames::Once(Some(frame)))
    }

    /// A reply that failed with `error` before any frame.
    pub fn failed(error: ProviderError) -> Self {
        Self::once(Err(error))
    }

    /// The same reply, its frames passed through `frames`: what a transport
    /// that wraps another uses to watch or rewrite a reply in flight. Only a
    /// plain reply has it.
    ///
    /// A reply made by [`Self::new`], [`Self::once`] or [`Self::failed`]
    /// is mapped. One made by `link`, `duplex` or `datagram_link`, which
    /// the type of a plain reply also admits, is refused: its link is
    /// dropped, `frames` is not called, and the reply is the one failure
    /// [`LinkError::Unsupported`].
    ///
    /// ```
    /// # use rig_core::driver::Opened;
    /// fn mapped(reply: Opened<u8>) -> Opened<u8> {
    ///     reply.map_frames(|frames| frames)
    /// }
    /// ```
    ///
    /// A link whose protocol sends frames, names lanes or needs datagrams
    /// is not a stream of frames, so it cannot be mapped into one and keep
    /// its mode:
    ///
    /// ```compile_fail,E0599
    /// # use rig_core::driver::Opened;
    /// # use rig_core::link::{Datagrams, Sole};
    /// fn mapped(link: Opened<u8, u8, Sole, Datagrams>) {
    ///     let _ = link.map_frames(|frames| frames);
    /// }
    /// ```
    pub fn map_frames<G, S>(
        self,
        frames: impl FnOnce(WasmBoxedStream<'static, Result<F, ProviderError>>) -> S,
    ) -> Opened<G>
    where
        G: WasmCompatSend + 'static,
        S: futures::Stream<Item = Result<G, ProviderError>> + WasmCompatSend + 'static,
    {
        let boxed = match self.frames {
            Frames::Stream(frames) => frames,
            Frames::Link(_) => {
                let refused = LinkError::unsupported("map_frames on a link with lane calls");
                return Opened {
                    frames: Frames::Once(Some(Err(refused.into()))),
                    meta: self.meta,
                    mode: PhantomData,
                };
            }
            Frames::Once(frame) => Box::pin(futures::stream::iter(frame)),
        };
        Opened {
            frames: Frames::Stream(Box::pin(frames(boxed))),
            meta: self.meta,
            mode: PhantomData,
        }
    }
}

impl<F: WasmCompatSend + 'static, U: WasmCompatSend + 'static, L: Lane> Opened<F, U, L> {
    /// A folded link: one ordered reliable stream each way. Every lane this
    /// side sends on is folded onto `up`, one frame at a time: the next is
    /// offered only after the flush of the last returned and the sink is
    /// ready, so every other frame is still the session's to expire, clear
    /// or pass. `down` says which lane each frame belongs to (the main lane
    /// unless the edge knows better) and yields the peer's close status. A
    /// lane other than the main one that this side has not opened by
    /// sending on it is announced in `down` with `Lane(lane, Opened)`
    /// before its first frame, or the session drops its frames.
    ///
    /// Its ends: after a finish of the main lane the next flush that
    /// returns begins to close `up`, and `down` is still read. Every other lane end the session hands
    /// it, a reset of the main lane among them, is
    /// [`LinkError::Unsupported`] and fails the session: a socket has no
    /// reset to send, and a machine aborts by failing its step.
    ///
    /// Its close: the status, if one was given, is sent as
    /// [`Outgoing::Close`], then `up` is closed, then `down` is read until
    /// the peer's close or the stream's end. Frames read meanwhile are
    /// discarded, and a read error is the close's error. Once `up` is
    /// closed, by a finish or by a close, a frame the session still hands
    /// over is [`LinkError::Unsupported`]. What counts as the
    /// stream's end after this side's close began (a peer that drops the
    /// socket without answering, say) is the edge's to define in `down`.
    ///
    /// Control waits behind what the sink has already taken. A socket edge
    /// that claims a bound on that wait flushes to the wire: no user-space
    /// write buffer, no delay, and a bounded backlog of unsent bytes in the
    /// kernel. It claims the bound only for a configuration it measured.
    pub fn duplex(
        up: impl futures::Sink<Outgoing<U>, Error = ProviderError> + WasmCompatSend + 'static,
        down: impl futures::Stream<Item = Result<Recv<F, L>, ProviderError>> + WasmCompatSend + 'static,
    ) -> Self {
        Self::link(Folded::new(up, down))
    }

    /// A link with real lanes and no datagrams: each lane is the edge's
    /// own stream, ready and ended on its own.
    pub fn link(link: impl Link<F, U, L>) -> Self {
        Self::of(Frames::Link(Boxed::Lanes(Box::pin(link))))
    }
}

impl<F: WasmCompatSend + 'static, U: WasmCompatSend + 'static, L: Lane, M: LinkMode>
    Opened<F, U, L, M>
{
    fn of(frames: Frames<F, U, L>) -> Self {
        let (meta, mode) = (LinkMeta::default(), PhantomData);
        Self { frames, meta, mode }
    }

    /// A link with real lanes and datagrams. It serves either mode, and is
    /// the only way to make a link in the [`Datagrams`](crate::link::Datagrams) mode.
    pub fn datagram_link(link: impl DatagramLink<F, U, L>) -> Self {
        Self::of(Frames::Link(Boxed::Datagrams(Box::pin(link))))
    }

    /// The provider's transport request id, when the reply carried one. An
    /// empty id is no id.
    pub fn with_request_id(mut self, request_id: Option<String>) -> Self {
        self.meta.request_id = crate::provider_response::reported(request_id);
        self
    }

    /// The reply's HTTP status and headers, which enrich its unary failure.
    pub fn with_http(mut self, status: http::StatusCode, headers: http::HeaderMap) -> Self {
        self.meta.status = Some(status);
        self.meta.headers = Some(headers);
        self
    }

    /// The concrete request path, which a listing's failure names.
    pub fn with_route(mut self, route: impl Into<String>) -> Self {
        self.meta.route = Some(route.into());
        self
    }

    /// The whole reply as one document: the response's `raw`. A reply
    /// with one is not fed to the wire's reassembler.
    pub fn with_document(mut self, document: serde_json::Value) -> Self {
        self.meta.document = Some(document);
        self
    }
}

impl<W, T> Model<W, T>
where
    W: Wire,
    T: Transport<W>,
{
    /// The wire's provider descriptor name (`"anthropic"`).
    pub fn name(&self) -> &str {
        self.wire.describe().name
    }

    /// The model id the wire addresses, when the operation addresses one.
    pub fn id(&self) -> Option<&str> {
        self.wire.describe().model
    }

    /// What a runtime accounts for about this model, such as an embedding
    /// model's width.
    pub fn capabilities(&self) -> Capabilities {
        self.wire.describe().capabilities
    }

    /// Send `request` and fold the whole reply into the operation's
    /// response: [`Self::stream`] of a unary reply, finished. A completion
    /// takes a prompt, a conversation or a
    /// [`CompletionRequest`](crate::completion::CompletionRequest).
    pub fn call(
        &self,
        request: impl Into<Request<W>>,
    ) -> impl Future<Output = Result<Response<W>, ProviderError>> + WasmCompatSend + 'static {
        self.finished(request.into(), Sending::default())
    }

    /// The call opens when first polled, so its span is created under the
    /// caller's instrumented context.
    fn finished(
        &self,
        request: Request<W>,
        sending: Sending,
    ) -> impl Future<Output = Result<Response<W>, ProviderError>> + WasmCompatSend + 'static {
        let model = self.clone();
        async move { model.open(request, Mode::Unary, sending)?.finish().await }
    }

    /// Open a streamed reply. Encoding errors return here; every later
    /// failure arrives in-band, as the stream's last item. Nothing is sent
    /// until the stream is first polled.
    pub fn stream(&self, request: impl Into<Request<W>>) -> Result<Streamed<W::Op>, ProviderError> {
        self.open(request.into(), Mode::Streaming, Sending::default())
    }

    /// [`Self::call`], with a failure paired with the request path of the
    /// reply that failed, for an operation whose errors name their route.
    pub(crate) async fn call_routed(
        &self,
        request: Request<W>,
    ) -> Result<Response<W>, (ProviderError, String)> {
        self.open(request, Mode::Unary, Sending::default())
            .map_err(|error| (error, String::new()))?
            .finish_routed()
            .await
    }

    /// `request` prepared and encoded as [`Self::call`] would, with nothing
    /// sent.
    pub(crate) fn dry_run(&self, request: Request<W>) -> Result<(), ProviderError> {
        let describe = Descriptor {
            prepared: Some(&self.prepared),
            ..self.wire.describe()
        };
        let request = <W::Op as Operation>::prepare(request, &describe)?;
        self.wire.encode(request, Mode::Unary)?;
        Ok(())
    }

    /// The one entry to the driver: the operation's fold for the reply,
    /// the encoded payload, and the transport's reply, in `mode`. A request
    /// the operation rejects fails here, before it is encoded.
    pub(crate) fn open(
        &self,
        request: Request<W>,
        mode: Mode,
        sending: Sending,
    ) -> Result<Streamed<W::Op>, ProviderError> {
        let describe = Descriptor {
            prepared: Some(&self.prepared),
            ..self.wire.describe()
        };
        let raw_request = if self.plan.fallback.is_some() {
            <W::Op as Operation>::clone_request(&request)
        } else {
            None
        };
        let request = <W::Op as Operation>::prepare(request, &describe)?;
        let provider = describe.name.to_owned();
        let primary_model = <W::Op as Operation>::request_model(&request)
            .or(describe.model)
            .unwrap_or_default()
            .to_owned();
        let request_telemetry = <W::Op as Operation>::request_telemetry(&request);
        let prepared_request = if self.plan.needs_request_clone() {
            <W::Op as Operation>::clone_request(&request)
        } else {
            None
        };
        let mut call = Call::new(&describe, mode);
        let fold = <W::Op as Operation>::fold(&request, &mut call);
        let span = call.span;
        let mut placeholder_call = Call::with_span(&describe, mode, span.clone());
        let placeholder_fold = <W::Op as Operation>::fold(&request, &mut placeholder_call);
        let payload = self.wire.encode(request, mode)?;
        let reading = Box::new(policy::PlannedReading::new(policy::PlanLaunch {
            wire: self.wire.clone(),
            transport: self.transport.clone(),
            mode,
            base_extensions: sending.extensions,
            plan: self.plan.clone(),
            idle_timeout: self.idle_timeout,
            clock: self.clock.clone(),
            prepared: self.prepared.clone(),
            call_span: span.clone(),
            first_payload: Some(payload),
            first_state: Some(State::new(fold)),
            placeholder_state: State::new(placeholder_fold),
            raw_request,
            prepared_request,
            request_telemetry,
            provider: provider.clone(),
            primary_model,
        }));
        Ok(Streamed::new(reading, span, provider))
    }
}

/// What a reply's machine emits: its items, in order, an error last.
pub(crate) type Emitted<Op, F> =
    Tx<Downlink<F>, Result<Item<<Op as Operation>::Event>, ProviderError>>;

/// One reply's machine: it classifies each frame, decodes it into the
/// step's writer and ends at the provider's end. When the transport reported
/// no whole document, the reassembler sees every known event before the
/// decoder decodes it, and what it rebuilds, unless that is null, is the
/// reply's `raw` however the reply ends. A call, a relay and frames already in hand all run on it.
pub(crate) struct Reply<Op: Operation, F, D, R, M = fn(bool) -> (Option<R>, Option<D>)> {
    pub(crate) state: State<Op>,
    /// Builds them once the link opened, told whether as a whole document: a whole one needs no reassembler.
    make: Option<M>,
    pub(crate) decoder: Option<D>,
    pub(crate) reassembler: Option<R>,
    /// What the transport reported, for a unary reply's failure: `None` for a stream.
    pub(crate) http: Option<(Option<http::StatusCode>, Option<http::HeaderMap>)>,
    /// How long the reply may send no frame, and when the last one came.
    pub(crate) idle: Option<Duration>,
    last_frame: Duration,
    frame: std::marker::PhantomData<fn(F)>,
}

impl<Op: Operation, F, D, R, M> Reply<Op, F, D, R, M> {
    /// The machine of a streamed reply that is never timed, folding into `fold`.
    fn with(fold: Op::Fold, make: Option<M>, decoder: Option<D>, reassembler: Option<R>) -> Self {
        Self::with_state(State::new(fold), make, decoder, reassembler, Duration::ZERO)
    }

    /// Build a reply machine from an existing [`State`] and attempt start time.
    pub(crate) fn with_state(
        state: State<Op>,
        make: Option<M>,
        decoder: Option<D>,
        reassembler: Option<R>,
        started_at: Duration,
    ) -> Self {
        Self {
            state,
            make,
            decoder,
            reassembler,
            http: None,
            idle: None,
            last_frame: started_at,
            frame: std::marker::PhantomData,
        }
    }
}

impl<Op: Operation, F: WasmCompatSend + 'static, D: Decoder<Op, F>, R: Reassemble<D::Event>>
    Reply<Op, F, D, R>
{
    /// [`Self::with`] a `decoder` and a `reassembler` already built.
    pub(crate) fn new(fold: Op::Fold, decoder: D, reassembler: Option<R>) -> Self {
        Self::with(fold, None, Some(decoder), reassembler)
    }

    /// Step with `frames` already in hand, then with the link's end, up to
    /// the step that ends the reply, and fold it as a stream does. `raw` is the reply's whole document
    /// as a transport reports it; `Null` lets the reassembler's stand.
    pub(crate) fn decode(
        mut self,
        frames: impl IntoIterator<Item = F>,
        provider: &str,
        raw: serde_json::Value,
    ) -> Decoded<Op> {
        let mut out = Emitted::<Op, F>::default();
        let inputs = frames.into_iter().map(|frame| Input::Frame(Sole, frame));
        let mut inputs = inputs.chain([Input::Closed(None)]);
        let fed = inputs.find_map(|input| match self.step(Duration::ZERO, input, &mut out) {
            Ok(ControlFlow::Continue(())) => None,
            ended => Some(ended.map(drop)),
        });
        settle(self.state, out.events, fed.unwrap_or(Ok(())), provider, raw)
    }
}

impl<Op: Operation, F: WasmCompatSend + 'static, D: Decoder<Op, F>, R: Reassemble<D::Event>, M>
    Machine for Reply<Op, F, D, R, M>
where
    M: FnOnce(bool) -> (Option<R>, Option<D>),
{
    type Link = Downlink<F>;
    type Command = Infallible;
    type Event = Result<Item<Op::Event>, ProviderError>;

    fn step(
        &mut self,
        now: Duration,
        input: Input<Infallible, Downlink<F>>,
        out: &mut Emitted<Op, F>,
    ) -> Turn {
        let (state, items) = (&mut self.state, &mut out.events);
        // A link sends nothing before it opens, when the decoder is built.
        let decoder = self.decoder.as_mut().ok_or(ProviderError::Truncated);
        let flow = match input {
            Input::Opened(meta) => {
                state.request_id = meta.request_id;
                state.status = meta.status.map(|status| status.as_u16());
                state.route = meta.route.unwrap_or_default();
                state.document = meta.document;
                self.http = self.http.take().map(|_| (meta.status, meta.headers));
                if let Some(make) = self.make.take() {
                    (self.reassembler, self.decoder) = make(state.document.is_some());
                }
                // A reply that came whole is its own document.
                self.reassembler.take_if(|_| state.document.is_some());
                return Ok(ControlFlow::Continue(()));
            }
            Input::Frame(Sole, frame) => {
                // Only a frame restarts the wait: opening the reply and its first frame share one.
                self.last_frame = now;
                let decoder = decoder?;
                match decoder.classify(frame) {
                    WireEvent::Known(event) => {
                        if let Some(reassembler) = &mut self.reassembler {
                            reassembler.absorb(&event);
                        }
                        decoder.decode(event, Out::new(state, items))
                    }
                    WireEvent::Unknown { event_type, value } => {
                        let size = crate::json_utils::json_len(&value);
                        state.notes.push(Note::Unmodeled(event_type, size));
                        items.push_back(Ok(Item::Unknown(value)));
                        Ok(Flow::More)
                    }
                    WireEvent::Corrupt(error) => Err(error.into()),
                }
            }
            // A decoder that saw the provider's end may end the reply here.
            Input::Closed(_) => match decoder?.eof(Out::new(state, items)) {
                Ok(Flow::More) => Err(ProviderError::Truncated),
                ended => ended,
            },
            Input::Tick => match self.idle {
                Some(idle) if now >= self.last_frame.saturating_add(idle) => {
                    Err(ProviderError::Stalled(idle))
                }
                _ => return Ok(ControlFlow::Continue(())),
            },
            Input::Failed(error) => {
                self.http = None;
                Err(error)
            }
            // One lane that only reads has no lane event, and no edge gives it a datagram.
            Input::Lane(..) | Input::Datagram(_) => return Ok(ControlFlow::Continue(())),
            Input::Command(never) => match never {},
        };
        if matches!(flow, Ok(Flow::More)) {
            return Ok(ControlFlow::Continue(()));
        }
        // The reassembler's document is the reply's `raw`. Only a failure drops the decoder here.
        let rebuilt = self.reassembler.take().map(|document| document.finish());
        if let Some(document) = rebuilt.filter(|document| !document.is_null()) {
            state.raw = Some(document);
        }
        (self.make, self.decoder) = (None, self.decoder.take().filter(|_| flow.is_ok()));
        // A unary reply's failure carries what the transport reported.
        let (code, head) = self.http.take().unwrap_or_default();
        let ended = flow.map(|_| ControlFlow::Break(()));
        ended.map_err(|error| error.with_provider_status(code).with_response_headers(head))
    }

    fn deadline(&self) -> Option<Duration> {
        Some(self.last_frame.saturating_add(self.idle?))
    }
}

/// The longest wait a browser's timer takes, about 24.8 days; past it, the
/// timer fires at once. A longer idle timeout waits indefinitely.
pub(crate) const LONGEST_TIMER: Duration = Duration::from_millis(2_147_483_647);

/// A reply decoded from frames already in hand: its items, then its
/// response or the error that ended it.
pub(crate) struct Decoded<Op: Operation> {
    /// Read only by relays and tests; a websocket session needs the outcome.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) items: Vec<Result<crate::streaming::Item<Op::Event>, ProviderError>>,
    pub(crate) outcome: Result<Op::Response, ProviderError>,
}

/// A classified frame for a reader beside the reply: an event, an unmodeled
/// payload, which the reply it is fed to notes, or a corrupt frame's error.
pub(crate) fn triage<E>(event: WireEvent<E>) -> Result<Item<E>, ProviderError> {
    match event {
        WireEvent::Known(event) => Ok(Item::Event(event)),
        WireEvent::Unknown { value, .. } => Ok(Item::Unknown(value)),
        WireEvent::Corrupt(error) => Err(error.into()),
    }
}

/// Fold a fed reply as a stream does: its items, then its response, or the
/// error that ended it. `raw` stands unless it is null, when the decoder's
/// record does.
pub(crate) fn settle<Op: Operation>(
    mut state: State<Op>,
    mut emitted: Items<Op>,
    fed: Result<(), ProviderError>,
    provider: &str,
    raw: serde_json::Value,
) -> Decoded<Op> {
    emitted.extend(fed.err().map(Err));
    state.document = Some(raw).filter(|raw| !raw.is_null());
    let mut items = Vec::new();
    while !matches!(items.last(), Some(Err(_)))
        && let Some(item) = state.take(&mut emitted)
    {
        items.push(item);
    }
    let outcome = match items.last() {
        Some(Err(error)) => Err(error.clone()),
        _ => state.conclude(provider),
    };
    #[cfg(any(test, feature = "test-utils"))]
    if let Err(error) = &outcome
        && !matches!(items.last(), Some(Err(_)))
    {
        items.push(Err(error.clone()));
    }
    Decoded {
        #[cfg(any(test, feature = "test-utils"))]
        items,
        outcome,
    }
}

/// [`decode_reply`](crate::wire::decode_reply), with `raw` the reply's
/// whole document as a transport reports it (`Null` for none, so the
/// reassembler's stands), for tests that state what the transport read.
pub(crate) fn decode_reply<W: Wire>(
    wire: &W,
    request: &Request<W>,
    mode: Mode,
    frames: impl IntoIterator<Item = W::Frame>,
    raw: serde_json::Value,
) -> Result<Response<W>, ProviderError> {
    let describe = wire.describe();
    let fold = <W::Op as Operation>::fold(request, &mut Call::new(&describe, mode));
    Reply::new(fold, wire.decoder(), Some(wire.reassembler()))
        .decode(frames, describe.name, raw)
        .outcome
}

/// A completion reply decoded from frames already in hand, as a handler
/// relays it: its items, then the response, or the error that ended it.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn relay_frames<W>(
    wire: &W,
    frames: impl IntoIterator<Item = W::Frame>,
) -> crate::wasm_compat::WasmBoxedStream<
    'static,
    Result<crate::streaming::Relayed, crate::error::ErrorReport>,
>
where
    W: Wire<Op = crate::operation::Completion>,
{
    use crate::error::ErrorReport;
    use crate::streaming::Relayed;

    let describe = wire.describe();
    let fold = crate::operation::ReplyFold::relayed(describe.name);
    let decoded = Reply::new(fold, wire.decoder(), Some(wire.reassembler())).decode(
        frames,
        describe.name,
        serde_json::Value::Null,
    );
    let origin = decoded
        .outcome
        .as_ref()
        .map(|response| response.origin.clone())
        .ok();
    let relayed: Vec<Result<Relayed, ErrorReport>> = origin
        .map(|origin| Ok(Relayed::Origin(origin)))
        .into_iter()
        .chain(decoded.items.into_iter().map(|item| match item {
            Ok(item) => Ok(Relayed::Item(item)),
            Err(error) => Err(ErrorReport::from(&error)),
        }))
        // An error that ended the reply is already its last item.
        .chain(
            decoded
                .outcome
                .ok()
                .map(|response| Ok(Relayed::Done(std::sync::Arc::new(response)))),
        )
        .collect();
    Box::pin(futures::stream::iter(relayed))
}

#[cfg(test)]
impl Decoded<crate::operation::Completion> {
    /// The events the reply yielded, without unmodeled payloads.
    pub(crate) fn events(&self) -> Vec<&crate::streaming::StreamEvent> {
        self.items
            .iter()
            .filter_map(|item| match item {
                Ok(crate::streaming::Item::Event(event)) => Some(event),
                _ => None,
            })
            .collect()
    }

    /// What each part ended with, in the order the parts ended.
    pub(crate) fn ended(&self) -> Vec<crate::message::AssistantContent> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                crate::streaming::StreamEvent::End { content, .. } => Some(content.clone()),
                _ => None,
            })
            .collect()
    }
}

/// Decode typed `events` through `decoder` as one completion reply from
/// `provider`, then EOF: a decoder's test harness, without frames.
#[cfg(test)]
macro_rules! decode_events {
    ($decoder:expr, $provider:expr, $events:expr) => {
        $crate::driver::decode_with(
            $crate::operation::ReplyFold::relayed($provider),
            $provider,
            |mut reply| {
                let mut decoder = $decoder;
                for event in $events {
                    if let $crate::wire::Flow::Ended(_) =
                        $crate::wire::Decoder::decode(&mut decoder, event, reply.out())?
                    {
                        return Ok(());
                    }
                }
                match $crate::wire::Decoder::eof(&mut decoder, reply.out())? {
                    $crate::wire::Flow::Ended(_) => Ok(()),
                    $crate::wire::Flow::More => Err($crate::error::ProviderError::Truncated),
                }
            },
        )
    };
}
#[cfg(test)]
pub(crate) use decode_events;

/// Decode `frames` through `decoder`, classifier included, as one
/// completion reply from `provider`: what the driver does with frames it
/// read. A reassembler, when given, sees each known event first and its
/// document is the reply's `raw`.
#[cfg(test)]
macro_rules! feed_frames {
    ($decoder:expr, $provider:expr, $frames:expr) => {
        $crate::driver::feed_frames!(
            $decoder,
            $crate::wire::document::Unreassembled,
            $provider,
            $frames
        )
    };
    ($decoder:expr, $reassembler:expr, $provider:expr, $frames:expr) => {
        $crate::driver::Reply::new(
            $crate::operation::ReplyFold::relayed($provider),
            $decoder,
            Some($reassembler),
        )
        .decode($frames, $provider, serde_json::Value::Null)
    };
}
#[cfg(test)]
pub(crate) use feed_frames;

/// One reply's writer, for a test that drives a decoder by hand.
#[cfg(test)]
pub(crate) struct Replying<'a, Op: Operation>(&'a mut State<Op>, &'a mut Items<Op>);

#[cfg(test)]
impl<Op: Operation> Replying<'_, Op> {
    /// A writer for the next event.
    pub(crate) fn out(&mut self) -> Out<'_, Op> {
        Out::new(self.0, self.1)
    }
}

/// Drive one reply by hand: `run` decodes into it until the reply ends, or
/// fails with what ended it, and the reply folds into `fold` as a stream
/// would.
#[cfg(test)]
pub(crate) fn decode_with<Op: Operation>(
    fold: Op::Fold,
    provider: &str,
    run: impl FnOnce(Replying<'_, Op>) -> Result<(), ProviderError>,
) -> Decoded<Op> {
    let (mut state, mut items) = (State::new(fold), Items::<Op>::new());
    let fed = run(Replying(&mut state, &mut items));
    settle(state, items, fed, provider, serde_json::Value::Null)
}

/// Read pages until one names no cursor, names the cursor it was asked
/// with, or [`MAX_CONTINUATION_PAGES`] were read. `page` reads the page at a
/// cursor (`None` for the first) and returns it with the next cursor.
pub(crate) async fn follow_cursors<P, Fut>(
    provider: &str,
    operation: &str,
    mut page: impl FnMut(Option<String>) -> Fut,
) -> Result<Vec<P>, ProviderError>
where
    Fut: Future<Output = Result<(P, Option<String>), ProviderError>>,
{
    let mut pages = Vec::new();
    let mut cursor = None;
    loop {
        let (read, next) = page(cursor.clone()).await?;
        pages.push(read);
        // Warn only when an offered page is refused: normal exhaustion is
        // not truncation, while repeated or cycling cursors need a bound.
        let Some(next) = next else { break };
        if cursor.as_deref() == Some(next.as_str()) {
            // The next request would be identical to the one just answered,
            // so the page would repeat forever.
            tracing::warn!(
                provider,
                operation,
                pages = pages.len(),
                "listing repeated its pagination cursor; returning the pages fetched so far"
            );
            break;
        }
        if pages.len() >= MAX_CONTINUATION_PAGES {
            tracing::warn!(
                provider,
                operation,
                pages = pages.len(),
                "listing hit its page ceiling with a cursor still advancing; returning the pages \
                 fetched so far"
            );
            break;
        }
        cursor = Some(next);
    }
    Ok(pages)
}

/// Page count after which a listing's cursors are ignored, preventing
/// infinite cursor cycles.
const MAX_CONTINUATION_PAGES: usize = 1000;

/// Record the transport request id on the call's span, success or failure.
pub(crate) fn record_request_id(span: &tracing::Span, request_id: Option<&str>) {
    if let Some(request_id) = request_id
        && !span.is_disabled()
    {
        span.record(crate::telemetry::PROVIDER_REQUEST_ID_FIELD, request_id);
    }
}

#[cfg(test)]
pub(crate) mod tests;
