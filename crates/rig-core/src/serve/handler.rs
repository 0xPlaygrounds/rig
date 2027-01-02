//! Handler dispatch, owned replies, and delivery observation.
//!
//! ```
//! use rig_core::{effect::EffectId, serve::Dispatch};
//!
//! let dispatch = Dispatch::new(EffectId::from_raw(1), false);
//! assert!(!dispatch.is_stream());
//! ```

use std::{
    sync::{Arc, Mutex, OnceLock},
    task::Poll,
};

use futures::StreamExt;

use crate::lock;
use crate::{
    completion::{CompletionRequest, UnsupportedOption},
    effect::{Answered, EffectId, EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey},
    error::{ErrorKind, ErrorReport},
    streaming::Relayed,
    tool::Touches,
    wasm_compat::{WasmBoxedFuture, WasmBoxedStream, WasmCompatSend, WasmCompatSync},
};

#[cfg(test)]
mod tests;

/// Which input to project before sending a completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    /// Continue a live session when available.
    Current,
    /// Require the entire request to fit a fresh session.
    Cold,
}

/// A handler's local admission decision. Remote providers can still refuse a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestFit {
    /// No known local constraint would reject this request.
    Fits,
    /// The first violated constraint in the transport's native unit.
    Over {
        /// Projected input size.
        actual: u64,
        /// Largest accepted value, inclusive.
        limit: u64,
        /// Measurement of both values.
        unit: &'static str,
    },
}

/// A registered effect handler returning an outcome or an owned stream.
///
/// Provider and tool authors do not implement this directly: the adapters
/// in [`crate::serve::adapters`] wrap models, tools and indexes
/// (`Model`, `Tool`, `VectorStoreIndex`). A
/// host implements it for out-of-tree kinds ([`EffectKind::Custom`], typed
/// through [`crate::effect::CustomEffect`]) or for a replayer.
///
/// A handler returns an outcome or an owned stream. The driver adapts that
/// reply to the requested delivery mode. Stream execution continues after
/// this method returns; dropping the reply cancels that work.
///
/// The returned future must be `Send` natively (it runs inside the driver's
/// task; the bound is the crate's `WasmCompatSend` marker, a no-op on
/// browser wasm).
///
/// A handler holding an `Rc` or a `Cell` is refused natively:
///
/// ```compile_fail
/// use std::rc::Rc;
/// use rig_core::{serve::{Dispatch, Reply, Serve}, effect::{EffectKind, HandlerDescriptor}};
///
/// struct Local(Rc<u8>);
/// impl Serve for Local {
///     fn descriptor(&self) -> HandlerDescriptor { unimplemented!() }
///     async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply { unimplemented!() }
/// }
/// ```
///
/// ```compile_fail
/// use std::cell::Cell;
/// use rig_core::{serve::{Dispatch, Reply, Serve}, effect::{EffectKind, HandlerDescriptor}};
///
/// struct Local(Cell<u8>);
/// impl Serve for Local {
///     fn descriptor(&self) -> HandlerDescriptor { unimplemented!() }
///     async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply { unimplemented!() }
/// }
/// ```
pub trait Serve: WasmCompatSend + WasmCompatSync {
    /// What this handler is: the family-keyed description a typed view
    /// checks at bind time and a scene serializes.
    fn descriptor(&self) -> HandlerDescriptor;

    /// The [descriptor](Self::descriptor)'s key. A handler whose
    /// descriptor is costly to build, such as a tool's argument schema,
    /// says it without building one.
    fn key(&self) -> HandlerKey {
        self.descriptor().key
    }

    /// Prepare an outcome or an owned stream for the driver to consume.
    fn serve(
        &self,
        kind: EffectKind,
        dispatch: Dispatch,
    ) -> impl Future<Output = Reply> + WasmCompatSend + use<'_, Self>;

    /// Whether the handler matches continuations against the full history and
    /// projects its own replay. Leave older attachments in place when true.
    fn requires_stable_history(&self) -> bool {
        false
    }

    /// Projects the completion without starting a request or consuming a warm session.
    fn request_fit(&self, _request: &CompletionRequest, _projection: Projection) -> RequestFit {
        RequestFit::Fits
    }

    /// Seeds the transport with an earlier reported window until it learns a newer one.
    /// Returns the effective limit, or `None` when this handler has no runtime window.
    fn restore_window(&self, _limit: u32) -> Option<u32> {
        None
    }

    /// What dispatching `kind` may read and change, for a tool's handler
    /// ([`Tool::footprint`](crate::tool::Tool::footprint)); `None` when it
    /// cannot say, such as for arguments that do not parse.
    fn footprint(&self, kind: &EffectKind) -> Option<Touches> {
        let _ = kind;
        None
    }

    /// The options of `kind` this handler would leave out when it serves
    /// it, with nothing sent: for a model's handler, what its wire or model
    /// cannot honour ([`DynModel::check`](crate::driver::DynModel::check)).
    /// Empty when it leaves nothing out or cannot say, as by default.
    fn check(&self, kind: &EffectKind) -> Vec<UnsupportedOption> {
        let _ = kind;
        Vec::new()
    }

    /// Whether this handler validates incoming requests itself (for example an
    /// effect-log replayer that reports a mismatched custom kind as a
    /// [`ErrorKind::Divergence`]). When `true`, dispatchers forward custom
    /// effects to it even when its descriptor does not advertise their kind;
    /// `false` by default.
    fn checks_requests(&self) -> bool {
        false
    }
}

// Every query sent through the vtable has an inverse forwarding method on
// ErasedHandler. Registration-time properties come from the cache instead.
macro_rules! erase_queries {
    ($($method:ident($($arg:ident: $ty:ty),*) -> $out:ty => $erased:ident;)+) => {
        trait Handler: WasmCompatSend + WasmCompatSync {
            $(fn $erased(&self, $($arg: $ty),*) -> $out;)+
            fn dispatch(&self, kind: EffectKind, dispatch: Dispatch) -> WasmBoxedFuture<'_, Reply>;
        }

        impl<T: Serve> Handler for T {
            $(fn $erased(&self, $($arg: $ty),*) -> $out {
                self.$method($($arg),*)
            })+
            fn dispatch(&self, kind: EffectKind, dispatch: Dispatch) -> WasmBoxedFuture<'_, Reply> {
                dispatch_observed(self, kind, dispatch)
            }
        }

        impl Serve for ErasedHandler {
            $(fn $method(&self, $($arg: $ty),*) -> $out {
                self.inner.handler.$erased($($arg),*)
            })+
            fn key(&self) -> HandlerKey {
                self.inner.key.clone()
            }
            fn requires_stable_history(&self) -> bool {
                self.inner.requires_stable_history
            }
            fn checks_requests(&self) -> bool {
                self.inner.checks_requests
            }
            async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
                self.handle(kind, dispatch).await
            }
        }
    };
}

erase_queries! {
    descriptor() -> HandlerDescriptor => describe;
    footprint(kind: &EffectKind) -> Option<Touches> => touches;
    request_fit(request: &CompletionRequest, projection: Projection) -> RequestFit => project;
    restore_window(limit: u32) -> Option<u32> => restore;
    check(kind: &EffectKind) -> Vec<UnsupportedOption> => unsupported;
}

fn dispatch_observed(
    handler: &impl Serve,
    kind: EffectKind,
    mut dispatch: Dispatch,
) -> WasmBoxedFuture<'_, Reply> {
    let streaming = dispatch.is_stream();
    // Forwarding passes the same dispatch. Only the outermost call claims
    // its reply, unless a layer transfers observation to a fresh slot.
    let observer = if std::mem::replace(&mut dispatch.forwarded, true) {
        None
    } else {
        dispatch.observer.clone()
    };
    Box::pin(async move {
        let reply = handler.serve(kind, dispatch).await;
        let seen = observer.and_then(|slot| lock(&slot).take());
        reply.observed(streaming, seen)
    })
}

/// Erasing only the tail keeps the registration and handler in one shared
/// allocation. A key lookup needs neither the vtable nor a descriptor.
struct Registered<T: ?Sized> {
    key: HandlerKey,
    checks_requests: bool,
    requires_stable_history: bool,
    custom: CustomKind,
    handler: T,
}

enum CustomKind {
    Leaf(OnceLock<Option<String>>),
    Wrapped(ErasedHandler),
}

// A wrapper can change dispatch and its descriptor, never the underlying
// request policy. Use trait calls so inherent methods cannot shadow them.
macro_rules! forward_policy {
    ($this:ident => $inner:expr) => {
        fn key(&$this) -> HandlerKey {
            Serve::key($inner)
        }
        fn footprint(&$this, kind: &EffectKind) -> Option<Touches> {
            Serve::footprint($inner, kind)
        }
        fn request_fit(&$this, request: &CompletionRequest, projection: Projection) -> RequestFit {
            Serve::request_fit($inner, request, projection)
        }
        fn restore_window(&$this, limit: u32) -> Option<u32> {
            Serve::restore_window($inner, limit)
        }
        fn check(&$this, kind: &EffectKind) -> Vec<UnsupportedOption> {
            Serve::check($inner, kind)
        }
        fn requires_stable_history(&$this) -> bool {
            Serve::requires_stable_history($inner)
        }
        fn checks_requests(&$this) -> bool {
            Serve::checks_requests($inner)
        }
    };
}

/// A shared handler is a handler: `Arc<H>` forwards, so one handler can be
/// registered under several keys.
impl<H: Serve + ?Sized> Serve for Arc<H> {
    forward_policy!(self => &**self);

    fn descriptor(&self) -> HandlerDescriptor {
        (**self).descriptor()
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        (**self).serve(kind, dispatch).await
    }
}

impl<P: super::layer::Around> Serve for super::layer::Layer<P> {
    forward_policy!(self => &self.inner);

    fn descriptor(&self) -> HandlerDescriptor {
        let mut descriptor = self.inner.descriptor();
        descriptor.layers.insert(0, self.policy.layer_name());
        descriptor
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        self.policy.around(&self.inner, kind, dispatch).await
    }
}

/// Shared, type-erased handler. Clones retain the same handler allocation.
/// Implements `Send + Sync` on native targets, but not on WASM.
#[derive(Clone)]
pub struct ErasedHandler {
    inner: Arc<Registered<dyn Handler>>,
}

impl ErasedHandler {
    /// Erase `handler`. Caches its key, request checking and history policy.
    /// [`Self::refuses`] reads its descriptor lazily, once if needed.
    pub fn new<H: Serve + 'static>(handler: H) -> Self {
        let any: &dyn std::any::Any = &handler;
        let erased = (any.downcast_ref::<Self>())
            .or_else(|| any.downcast_ref::<Arc<Self>>().map(|shared| &**shared));
        if let Some(erased) = erased {
            return erased.clone();
        }
        Self {
            inner: Arc::new(Registered {
                key: handler.key(),
                checks_requests: handler.checks_requests(),
                requires_stable_history: handler.requires_stable_history(),
                custom: CustomKind::Leaf(OnceLock::new()),
                handler,
            }),
        }
    }

    /// A wrapper shares the base handler's custom-kind lookup.
    fn wrapped(self, policy: impl super::layer::Around) -> Self {
        Self {
            inner: Arc::new(Registered {
                key: self.inner.key.clone(),
                checks_requests: self.inner.checks_requests,
                requires_stable_history: self.inner.requires_stable_history,
                custom: CustomKind::Wrapped(self.clone()),
                handler: super::layer::Layer {
                    inner: self,
                    policy,
                },
            }),
        }
    }

    /// Why this handler is not sent `kind`, for its dispatcher to answer
    /// without running it: `kind` is a custom effect other than the one its
    /// descriptor advertises, and it does not
    /// [check requests](Serve::checks_requests) itself.
    pub fn refuses(&self, kind: &EffectKind) -> Option<ErrorReport> {
        let EffectKind::Custom { kind: wanted, .. } = kind else {
            return None;
        };
        (!self.serves_custom(wanted)).then(|| {
            let key = self.key();
            let why = format!("handler `{key}` does not serve the custom kind `{wanted}`");
            ErrorReport::new(ErrorKind::HandlerUnavailable, why).with_retryable(false)
        })
    }

    fn serves_custom(&self, kind: &str) -> bool {
        if self.inner.checks_requests {
            return true;
        }
        let cache = match &self.inner.custom {
            CustomKind::Leaf(cache) => cache,
            CustomKind::Wrapped(base) => return base.serves_custom(kind),
        };
        let served = cache.get_or_init(|| match self.descriptor().family {
            FamilyDescriptor::Custom { kind } => Some(kind),
            _ => None,
        });
        served.as_deref() == Some(kind)
    }

    /// A handler that serves nothing: it is `descriptor`, and every effect
    /// it gets is answered [`ErrorKind::HandlerUnavailable`] with `why`. For
    /// a model whose calls a plugin answers itself, such as from a batch,
    /// so a call that reaches the handler by mistake fails plainly while
    /// records still name the model.
    ///
    /// ```
    /// use rig_core::completion::ModelRef;
    /// use rig_core::effect::{FamilyDescriptor, HandlerDescriptor, model_key};
    /// use rig_core::serve::ErasedHandler;
    ///
    /// let descriptor = HandlerDescriptor {
    ///     key: model_key("batch/claude"),
    ///     family: FamilyDescriptor::Completion {
    ///         model: ModelRef::from("batch/claude"),
    ///         capabilities: Default::default(),
    ///     },
    ///     layers: Vec::new(),
    /// };
    /// let handler = ErasedHandler::unavailable(descriptor, "answered from the batch API");
    /// assert_eq!(handler.key(), &model_key("batch/claude"));
    /// ```
    pub fn unavailable(descriptor: HandlerDescriptor, why: impl Into<String>) -> Self {
        Self::new(Unavailable {
            descriptor,
            why: why.into(),
        })
    }

    /// Wrap this handler in a layer: `intercept` sees every dispatch before
    /// this handler does and every answer after.
    /// `handler.layered(a).layered(b)` calls `b.before` first and `a.after` first.
    pub fn layered(self, intercept: impl super::Intercept) -> Self {
        self.wrapped(Arc::new(intercept))
    }

    /// Rewrite this handler's completion streams: every item of each reply
    /// passes through a fresh `make(published)` in order, and the items it
    /// returns go on in its place. It sees the [`Relayed::Done`](crate::streaming::Relayed::Done)
    /// too, so a rewrite of the events also rewrites the response the reply
    /// ends with. A unary completion is rewritten as its events, so both
    /// delivery modes answer alike; other outcomes and errors pass as they
    /// are. `name` joins the descriptor's layers.
    ///
    /// `published` is the dispatch's
    /// [`PublishedContext`](crate::tool::PublishedContext): a fact the
    /// rewrite inserts there before it passes the `Done` on, such as that
    /// it split reasoning out of this reply, comes back to the driver beside
    /// the reply and is recorded with it.
    ///
    /// Unlike a layered handler ([`ErasedHandler::layered`]), the rewrite is
    /// recorded: the record of a dispatch is the reply the consumer receives,
    /// so a replay of it does not rewrite twice.
    pub fn map_stream<M, F>(self, name: impl Into<String>, make: M) -> Self
    where
        M: Fn(Arc<crate::tool::PublishedContext>) -> F + WasmCompatSend + WasmCompatSync + 'static,
        F: FnMut(Relayed) -> Vec<Relayed> + WasmCompatSend + 'static,
    {
        self.wrapped(super::map::MapStream {
            name: name.into(),
            make,
        })
    }

    /// What the erased handler is.
    pub fn descriptor(&self) -> HandlerDescriptor {
        self.inner.handler.describe()
    }

    /// The key of its [descriptor](Self::descriptor), without building one.
    pub fn key(&self) -> &HandlerKey {
        &self.inner.key
    }

    /// Serve one effect: the driver's call, straight to the boxed handler.
    pub fn handle(&self, kind: EffectKind, dispatch: Dispatch) -> WasmBoxedFuture<'_, Reply> {
        self.inner.handler.dispatch(kind, dispatch)
    }

    /// What dispatching `kind` to this handler may read and change
    /// ([`Serve::footprint`]).
    pub fn footprint(&self, kind: &EffectKind) -> Option<Touches> {
        self.inner.handler.touches(kind)
    }

    /// The options of `kind` this handler would leave out ([`Serve::check`]).
    pub fn check(&self, kind: &EffectKind) -> Vec<UnsupportedOption> {
        self.inner.handler.unsupported(kind)
    }

    /// Whether two erased handlers are the same allocation.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl std::fmt::Debug for ErasedHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ErasedHandler")
            .field("key", &self.inner.key)
            .finish_non_exhaustive()
    }
}

/// What [`ErasedHandler::unavailable`] erases: it answers every effect
/// `HandlerUnavailable` with `why`.
struct Unavailable {
    descriptor: HandlerDescriptor,
    why: String,
}

impl Serve for Unavailable {
    fn descriptor(&self) -> HandlerDescriptor {
        self.descriptor.clone()
    }

    async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply {
        Reply::Outcome(Err(ErrorReport::new(
            ErrorKind::HandlerUnavailable,
            self.why.clone(),
        )))
    }
}

/// A stream's first response or error, including premature EOF.
pub(super) fn terminal_outcome(
    item: Option<&Result<Relayed, ErrorReport>>,
    decided: bool,
) -> Option<Result<Answered, ErrorReport>> {
    match item {
        _ if decided => None,
        None => Some(Err(stream_truncated())),
        Some(Ok(Relayed::Origin(_) | Relayed::Item(_) | Relayed::Usage(_))) => None,
        Some(Ok(Relayed::Done(response))) => Some(Ok(Answered::Completion(Arc::clone(response)))),
        Some(Err(report)) => Some(Err(report.clone())),
    }
}

/// The retryable report of a reply that ended before the provider ended it
/// ([`ProviderError::Truncated`](crate::error::ProviderError::Truncated)).
/// Retryability does not guarantee a subsequent attempt will succeed.
pub fn stream_truncated() -> ErrorReport {
    ErrorReport::from(&crate::error::ProviderError::Truncated)
}

/// An answer, or an owned stream whose execution belongs to the driver.
pub enum Reply {
    /// The completed unary answer or a setup error.
    Outcome(Result<Answered, ErrorReport>),
    /// Events, including any frames after the first terminal record.
    Stream(WasmBoxedStream<'static, Result<Relayed, ErrorReport>>),
}

impl Reply {
    /// Fold a stream to its first outcome, or return the unary answer.
    pub async fn into_outcome(self) -> Result<Answered, ErrorReport> {
        match self {
            Self::Outcome(outcome) => outcome,
            Self::Stream(mut stream) => loop {
                if let Some(outcome) = terminal_outcome(stream.next().await.as_ref(), false) {
                    return outcome;
                }
            },
        }
    }

    /// Convert a completion into its events, then the response;
    /// incompatible outcomes become errors.
    pub fn into_stream(self) -> WasmBoxedStream<'static, Result<Relayed, ErrorReport>> {
        match self {
            Self::Stream(stream) => stream,
            Self::Outcome(Ok(Answered::Completion(response))) => {
                let items = crate::operation::completion::events_of(&response);
                let events = std::iter::once(Relayed::Origin(response.origin.clone()))
                    .chain(items.into_iter().map(Relayed::Item))
                    .chain(std::iter::once(Relayed::Done(response)));
                Box::pin(futures::stream::iter(events.map(Ok)))
            }
            Self::Outcome(outcome) => {
                let report = match outcome {
                    Ok(other) => wrong_stream_answer(&other),
                    Err(report) => report,
                };
                Box::pin(futures::stream::iter([Err(report)]))
            }
        }
    }

    fn observed(self, streaming: bool, mut seen: Option<Observed>) -> Self {
        if !streaming && let Self::Outcome(outcome) = self {
            if let Some(seen) = &mut seen {
                seen.outcome(outcome.clone());
            }
            return Self::Outcome(outcome);
        }
        let mut stream = self.into_stream();
        let Some(mut seen) = seen else {
            return Self::Stream(stream);
        };
        Self::Stream(Box::pin(futures::stream::poll_fn(move |cx| {
            let item = std::task::ready!(stream.as_mut().poll_next(cx));
            let outcome = terminal_outcome(item.as_ref(), seen.told);
            if streaming && let Some(item) = &item {
                seen.item(item);
            }
            if let Some(outcome) = outcome {
                seen.outcome(outcome);
            }
            Poll::Ready(item)
        })))
    }
}

/// An effect's identity, requested delivery mode, and driver-provided scopes.
/// Reply transport and cancellation remain owned by the driver.
pub struct Dispatch {
    id: EffectId,
    inline: bool,
    streaming: bool,
    scopes: Vec<Arc<dyn std::any::Any + Send + Sync>>,
    observer: Option<Arc<Mutex<Option<Observed>>>>,
    forwarded: bool,
}

impl Dispatch {
    /// Construct the context for one effect.
    pub fn new(id: EffectId, streaming: bool) -> Self {
        Self {
            id,
            inline: false,
            streaming,
            scopes: Vec::new(),
            observer: None,
            forwarded: false,
        }
    }

    /// The effect being served.
    pub const fn id(&self) -> EffectId {
        self.id
    }

    /// Inline calls use a placeholder id that a driver could also issue.
    pub(super) fn tool_effect_id(&self) -> Option<EffectId> {
        (!self.inline).then_some(self.id)
    }

    /// Whether the consumer requested streaming delivery.
    pub const fn is_stream(&self) -> bool {
        self.streaming
    }

    /// Attach a driver scope.
    pub fn with_scope(mut self, scope: Arc<dyn std::any::Any + Send + Sync>) -> Self {
        self.scopes.push(scope);
        self
    }

    /// Find a scope by its concrete type: the one attached last.
    pub fn scope<T: std::any::Any + Send + Sync>(&self) -> Option<Arc<T>> {
        crate::tool::context::find_scope(&self.scopes)
    }

    /// Copy the scope handles for an inline or tool dispatch.
    pub fn scopes(&self) -> Vec<Arc<dyn std::any::Any + Send + Sync>> {
        self.scopes.clone()
    }

    /// This dispatch observed by `recorder` under its id, as a recording
    /// driver installs it after [`begin`](super::Recorder::begin): its
    /// outcome, stream, origin and layer decisions, and the tool output its
    /// handler publishes into a [`PublishedContext`](crate::tool::PublishedContext)
    /// scope, whatever a layer's verdict. Add the scopes first. A handler
    /// that serves the dispatch through an inner one, passing it on, is
    /// recorded once it answered, with what it published by then; a layered
    /// handler ([`ErasedHandler::layered`]) hands the recorder to the handler
    /// it wraps.
    pub fn recorded_by(mut self, recorder: Arc<dyn super::Recorder + Send + Sync>) -> Self {
        let published = self.scope::<crate::tool::PublishedContext>();
        self.forwarded = false;
        self.observer = Some(Arc::new(Mutex::new(Some(Observed {
            recorder,
            id: self.id,
            published,
            streamed: false,
            told: false,
        }))));
        self
    }

    pub(crate) fn patched(&mut self, kind: &EffectKind) {
        if let Some(slot) = &self.observer
            && let Some(seen) = lock(slot).as_mut()
        {
            seen.recorder.patch(seen.id, kind.clone());
        }
    }

    /// A layer decided the dispatch before any handler saw it: the record
    /// is dropped, since replay reruns the layers.
    pub(crate) fn discard(&mut self) {
        if let Some(slot) = &self.observer
            && let Some(mut seen) = lock(slot).take()
        {
            seen.told = true;
            seen.recorder.discard(seen.id);
        }
    }

    pub(crate) fn inner(mut self) -> Self {
        if let Some(slot) = self.observer.take() {
            self.observer = Some(Arc::new(Mutex::new(lock(&slot).take())));
        }
        self.forwarded = false;
        self
    }
}

/// The recorder of one dispatch, told its outcome once.
struct Observed {
    recorder: Arc<dyn super::Recorder + Send + Sync>,
    id: EffectId,
    published: Option<Arc<crate::tool::PublishedContext>>,
    /// Whether an item streamed yet.
    streamed: bool,
    told: bool,
}

impl Observed {
    /// The outcome, after the tool output the handler published, if any.
    fn outcome(&mut self, outcome: Result<Answered, ErrorReport>) {
        if std::mem::replace(&mut self.told, true) {
            return;
        }
        if let Some(output) = self
            .published
            .as_ref()
            .and_then(|published| published.result_context())
        {
            self.recorder.tool_output(self.id, output);
        }
        self.recorder.resolve(self.id, outcome);
    }

    fn item(&mut self, item: &Result<Relayed, ErrorReport>) {
        match item {
            // Past the first, an item matters only to a recorder that keeps them.
            Ok(Relayed::Item(item)) => {
                if !std::mem::replace(&mut self.streamed, true) || self.recorder.keep_events() {
                    self.recorder.event(self.id, item);
                }
            }
            Ok(Relayed::Origin(origin)) if self.recorder.keep_events() => {
                self.recorder.origin(self.id, origin);
            }
            Err(error) if self.recorder.keep_events() => self.recorder.stream_error(self.id, error),
            _ => {}
        }
    }
}

impl Drop for Observed {
    fn drop(&mut self) {
        if !self.told {
            self.outcome(Err(cancelled()));
        }
    }
}

fn wrong_stream_answer(other: &Answered) -> ErrorReport {
    ErrorReport::new(
        ErrorKind::Internal,
        format!(
            "a streaming dispatch was answered with a {} outcome",
            other.family()
        ),
    )
}

/// The consumer stopped listening before an answer was observed.
pub fn cancelled() -> ErrorReport {
    ErrorReport::new(
        ErrorKind::Cancelled,
        "the consumer cancelled the dispatch before it was answered",
    )
    .with_retryable(false)
}

/// The receiver of an external answer or writer has been dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the dispatch's consumer is gone")]
pub struct SinkClosed;

/// Serve an effect inline, using the same reply conversions as a driver.
pub async fn serve_inline(
    handler: &ErasedHandler,
    kind: EffectKind,
) -> Result<Answered, ErrorReport> {
    serve_inline_with(handler, kind, Vec::new()).await
}

/// Serve inline with driver scopes, including tool context and publication.
pub async fn serve_inline_with(
    handler: &ErasedHandler,
    kind: EffectKind,
    scopes: Vec<Arc<dyn std::any::Any + Send + Sync>>,
) -> Result<Answered, ErrorReport> {
    let mut dispatch = Dispatch::new(EffectId::from_raw(0), false);
    dispatch.inline = true;
    dispatch.scopes = scopes;
    handler.handle(kind, dispatch).await.into_outcome().await
}
