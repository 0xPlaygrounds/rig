#![forbid(unsafe_code)]

//! The handler table an agent dispatches its effects through, served inline.
//!
//! [`Handlers`] maps keys to [`ErasedHandler`]s. A dispatch looks its handler
//! up and runs it in the caller's own future or stream, recorded by the
//! table's [`Recorder`] when one is installed; dropping the future or stream
//! cancels it. A handler dispatches nested effects through the [`Handlers`]
//! it is served with ([`Handlers::serving`]), which records them under its
//! own dispatch.
//!
//! ```
//! use rig_agent::handlers::{Handlers, ModelHandle};
//! use rig_core::effect::HandlerKey;
//! let handlers = Handlers::default();
//! let model: Result<ModelHandle, _> = handlers.handle(&HandlerKey::from("model"));
//! assert!(model.is_err());
//! ```

use std::{
    collections::{BTreeMap, VecDeque},
    marker::PhantomData,
    sync::{
        Arc, PoisonError, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    task::Poll,
};

use futures::StreamExt;
use serde::de::DeserializeOwned;
use tracing::Instrument;

use rig_core::{
    completion::{CompletionRequest, CompletionResponse, ModelRef, ProviderCapabilities},
    effect::{
        Answered, EffectId, EffectKind, Family, FamilyDescriptor, HandlerDescriptor, HandlerKey,
        Key, RetrieveQuery, RetrievedDocuments, ToolCallRequest,
    },
    error::{ErrorKind, ErrorReport},
    serve::{Dispatch, DispatchContext, ErasedHandler, Recorder, Serve, catch_panics},
    streaming::{CompletionStream, Relayed},
    tool::{PublishedContext, ToolContext, ToolResult},
    vector_store::{
        VectorSearchIdResult, VectorSearchResult,
        request::{Filter, VectorSearchRequest},
    },
    wasm_compat::{WasmBoxedStream, WasmCompatSend},
};

/// A keyed table of effect handlers, dispatched inline. Clones share the
/// table, its effect ids and its recorder.
///
/// A dispatch runs in the caller's future, so the caller decides what runs
/// at once, and dropping the future cancels the dispatch. A handler that
/// must bound or serialize its calls does it around its own work, as below.
/// A dispatch looks its handler up once, as it begins on its first polls,
/// and runs on that handler to the end: registering a replacement or
/// deregistering the key changes only dispatches that begin later, and a
/// displaced handler is dropped once no running dispatch holds it. An
/// agent's tool calls run on the registration its turn pinned, so a
/// replacement reaches them from the next turn.
///
/// ```
/// use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
/// use rig_agent::handlers::Handlers;
/// use rig_core::effect::{Answered, EffectKind, FamilyDescriptor, HandlerDescriptor};
/// use rig_core::serve::{Dispatch, Reply, Serve};
/// use tokio::sync::{Mutex, Semaphore};
///
/// fn describe(key: &str) -> HandlerDescriptor {
///     let family = FamilyDescriptor::Custom { kind: "demo".into() };
///     HandlerDescriptor { key: key.into(), family, layers: Vec::new() }
/// }
///
/// /// At most two lookups run at once; the others wait for a permit.
/// struct Lookup { permits: Semaphore, running: AtomicUsize, peak: Arc<AtomicUsize> }
///
/// impl Serve for Lookup {
///     fn descriptor(&self) -> HandlerDescriptor { describe("lookup") }
///     async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply {
///         let _permit = self.permits.acquire().await;
///         let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
///         self.peak.fetch_max(now, Ordering::SeqCst);
///         tokio::task::yield_now().await;
///         self.running.fetch_sub(1, Ordering::SeqCst);
///         Reply::Outcome(Ok(Answered::Custom { payload: serde_json::Value::Null }))
///     }
/// }
///
/// /// A counter whose read and write must not interleave across calls.
/// struct Counter { count: Mutex<u64> }
///
/// impl Serve for Counter {
///     fn descriptor(&self) -> HandlerDescriptor { describe("counter") }
///     async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply {
///         let mut count = self.count.lock().await;
///         let next = *count + 1;
///         tokio::task::yield_now().await;
///         *count = next;
///         Reply::Outcome(Ok(Answered::Custom { payload: next.into() }))
///     }
/// }
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), rig_core::error::ErrorReport> {
/// let handlers = Handlers::default();
/// let peak = Arc::new(AtomicUsize::new(0));
/// let lookup = Lookup { permits: Semaphore::new(2), running: AtomicUsize::new(0), peak: peak.clone() };
/// handlers.register("lookup", lookup)?;
/// handlers.register("counter", Counter { count: Mutex::new(0) })?;
///
/// let call = |key| {
///     let kind = EffectKind::Custom { kind: "demo".into(), payload: serde_json::Value::Null };
///     handlers.dispatch(key, kind)
/// };
/// let (lookup, counter) = ("lookup".into(), "counter".into());
/// futures::future::try_join_all((0..6).map(|_| call(&lookup))).await?;
/// assert_eq!(peak.load(Ordering::SeqCst), 2);
///
/// let counts = futures::future::try_join_all((0..3).map(|_| call(&counter))).await?;
/// let counts: Vec<_> = counts.into_iter().map(|answer| match answer {
///     Answered::Custom { payload } => payload,
///     _ => serde_json::Value::Null,
/// }).collect();
/// assert_eq!(counts, [1, 2, 3]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Default)]
pub struct Handlers {
    shared: Arc<Shared>,
    /// The dispatch every dispatch made through this value descends from:
    /// `None` for a host's or an agent's own table, the served dispatch for
    /// the one a handler is served with.
    parent: Option<EffectId>,
}

#[derive(Default)]
struct Shared {
    table: RwLock<Table>,
    next_id: AtomicU64,
}

#[derive(Default)]
struct Table {
    handlers: BTreeMap<HandlerKey, (ErasedHandler, HandlerDescriptor)>,
    recorder: Option<Arc<dyn Recorder + Send + Sync>>,
}

impl std::fmt::Debug for Handlers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handlers")
            .field("keys", &self.keys())
            .field("parent", &self.parent)
            .finish_non_exhaustive()
    }
}

impl Handlers {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, Table> {
        self.shared
            .table
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Table> {
        self.shared
            .table
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Register (or replace) the handler serving `key`. A replacement must
    /// keep the key's family: a family change is refused with
    /// `HandlerUnavailable` and the table is unchanged.
    pub fn register(
        &self,
        key: impl Into<HandlerKey>,
        handler: impl Serve + 'static,
    ) -> Result<(), ErrorReport> {
        self.register_erased(key, ErasedHandler::new(handler))
    }

    /// Register an already-erased handler.
    pub fn register_erased(
        &self,
        key: impl Into<HandlerKey>,
        handler: ErasedHandler,
    ) -> Result<(), ErrorReport> {
        let key = key.into();
        // User code (the descriptor) runs outside the lock.
        let described = handler.descriptor();
        let descriptor = HandlerDescriptor {
            key: key.clone(),
            family: described.family,
            layers: described.layers,
        };
        let mut table = self.write();
        if let Some((_, current)) = table.handlers.get(&key) {
            let (current, family) = (current.family.family(), descriptor.family.family());
            if current != family {
                return Err(ErrorReport::new(
                    ErrorKind::HandlerUnavailable,
                    format!(
                        "key `{key}` serves the {current:?} family; a {family:?} handler cannot replace it"
                    ),
                )
                .with_retryable(false));
            }
        }
        if let Some(recorder) = &table.recorder {
            recorder.handlers(vec![descriptor.clone()]);
        }
        let displaced = table.handlers.insert(key, (handler, descriptor));
        drop(table);
        // A handler's destructor may reenter the table.
        drop(displaced);
        Ok(())
    }

    /// Remove the handler serving `key`: a later dispatch to it answers
    /// `HandlerUnavailable`. Returns whether one was registered.
    pub fn deregister(&self, key: &HandlerKey) -> bool {
        let removed = self.write().handlers.remove(key);
        removed.is_some()
    }

    /// Record every dispatch into `recorder`, in place of any recorder
    /// installed before: the handlers registered now are handed to it first
    /// ([`Recorder::handlers`]), in key order, and each one registered later
    /// as it is registered.
    ///
    /// Effect ids are unique within one table and its clones only: two
    /// tables recording into one recorder issue the same ids, and the
    /// recorder mixes up their records. Programs that write one log
    /// dispatch through one table, such as agents built over it with
    /// [`AgentBuilder::over_handlers`](crate::AgentBuilder::over_handlers).
    pub fn record_to(&self, recorder: impl Recorder + Send + Sync) {
        self.record_with(Arc::new(recorder));
    }

    pub(crate) fn record_with(&self, recorder: Arc<dyn Recorder + Send + Sync>) {
        let mut table = self.write();
        recorder.handlers(table.handlers.values().map(|(_, d)| d.clone()).collect());
        table.recorder = Some(recorder);
    }

    /// The descriptor of the handler serving `key`, if any.
    pub fn descriptor(&self, key: &HandlerKey) -> Option<HandlerDescriptor> {
        self.read().handlers.get(key).map(|(_, d)| d.clone())
    }

    /// Every registered descriptor, in key order.
    pub fn descriptors(&self) -> Vec<HandlerDescriptor> {
        self.read()
            .handlers
            .values()
            .map(|(_, d)| d.clone())
            .collect()
    }

    /// Every registered key, in key order.
    pub fn keys(&self) -> Vec<HandlerKey> {
        self.read().handlers.keys().cloned().collect()
    }

    /// The dispatch every dispatch made through this value descends from:
    /// `Some` for the handlers a handler is served with.
    pub const fn parent(&self) -> Option<EffectId> {
        self.parent
    }

    /// A reference that does not keep the table alive.
    pub(crate) fn downgrade(&self) -> WeakHandlers {
        WeakHandlers(Arc::downgrade(&self.shared))
    }

    /// The handlers `dispatch` is served with: dispatches made through them
    /// are recorded as its children. `None` for a dispatch made elsewhere.
    /// Native targets only: a dispatch's scopes are thread-safe, and browser
    /// handlers are not.
    #[cfg(not(target_family = "wasm"))]
    pub fn serving(dispatch: &Dispatch) -> Option<Self> {
        dispatch.scope::<Self>().map(|handlers| (*handlers).clone())
    }

    /// Number later dispatches after `last`: a host resuming a recorded run
    /// passes the last id its restored state had issued (a cassette
    /// checkpoint's `last`), so its dispatches take the ids the log holds
    /// for them. Ids never go back: an id this table already issued above
    /// `last` keeps the count.
    pub fn resume_ids_after(&self, last: EffectId) {
        self.shared
            .next_id
            .fetch_max(last.as_u64(), Ordering::SeqCst);
    }

    /// The next effect id of this table.
    pub(crate) fn mint_id(&self) -> EffectId {
        EffectId::from_raw(self.shared.next_id.fetch_add(1, Ordering::SeqCst) + 1)
    }

    /// The handler under `key` and the recorder, read under one lock. A
    /// custom `kind` that differs from the registered descriptor (unless the
    /// handler [checks requests](Serve::checks_requests) itself) is refused
    /// here, so a handle bound before a replacement cannot reach a handler of
    /// another kind.
    fn lookup(
        &self,
        key: &HandlerKey,
        kind: &EffectKind,
    ) -> Result<(ErasedHandler, Option<Arc<dyn Recorder + Send + Sync>>), ErrorReport> {
        let table = self.read();
        let (handler, descriptor) = table
            .handlers
            .get(key)
            .ok_or_else(|| handler_unavailable(key))?;
        if let EffectKind::Custom { kind: wanted, .. } = kind
            && !handler.checks_requests()
            && !matches!(&descriptor.family, FamilyDescriptor::Custom { kind } if **kind == **wanted)
        {
            let served = match &descriptor.family {
                FamilyDescriptor::Custom { kind } => format!("the custom kind `{kind}`"),
                other => format!("the {} family", other.family()),
            };
            return Err(ErrorReport::new(
                ErrorKind::HandlerUnavailable,
                format!("handler `{key}` serves {served}, not the custom kind `{wanted}`"),
            )
            .with_retryable(false));
        }
        Ok((handler.clone(), table.recorder.clone()))
    }

    /// The dispatch `id` of `kind`, with the scopes it is served with and,
    /// when the table records, its record begun and the recorder.
    fn open(&self, id: EffectId, key: &HandlerKey, kind: &EffectKind, beside: Beside) -> Opened {
        let (handler, recorder) = match &beside.handler {
            Some(handler) => (handler.clone(), self.read().recorder.clone()),
            None => self.lookup(key, kind)?,
        };
        let mut dispatch = Dispatch::new(id, kind.streams());
        #[cfg(not(target_family = "wasm"))]
        {
            let child = Self {
                shared: Arc::clone(&self.shared),
                parent: Some(id),
            };
            dispatch = dispatch.with_scope(Arc::new(child));
        }
        if let Some(context) = beside.context {
            dispatch = dispatch.with_scope(Arc::new(context));
        }
        if let Some(published) = beside.published {
            dispatch = dispatch.with_scope(published);
        }
        if let Some(recorder) = &recorder {
            let origin = DispatchContext {
                parent: self.parent,
                ..DispatchContext::default()
            };
            recorder.begin(id, key.clone(), kind.clone(), origin);
            dispatch = dispatch.recorded_by(Arc::clone(recorder));
        }
        Ok((handler, dispatch, recorder))
    }

    /// Dispatch a unary effect to the handler under `key`. A streaming
    /// completion dispatched unary resolves to the completion its stream
    /// ends with.
    pub fn dispatch(
        &self,
        key: &HandlerKey,
        kind: EffectKind,
    ) -> impl Future<Output = Result<Answered, ErrorReport>> + WasmCompatSend + 'static {
        let beside = Beside::for_kind(&kind);
        self.serve(self.mint_id(), key.clone(), kind, beside)
    }

    /// Dispatch a streaming effect to the handler under `key`. A unary kind
    /// yields one request error without reaching a handler.
    pub fn dispatch_stream(
        &self,
        key: &HandlerKey,
        kind: EffectKind,
    ) -> WasmBoxedStream<'static, Result<Relayed, ErrorReport>> {
        self.serve_stream(self.mint_id(), key.clone(), kind, None)
    }

    /// Serve `kind` as the effect `id`, in the returned future. A panic in
    /// the handler resolves the effect to an internal error reading
    /// `panicked: <message>`, where panics unwind.
    pub(crate) fn serve(
        &self,
        id: EffectId,
        key: HandlerKey,
        kind: EffectKind,
        beside: Beside,
    ) -> impl Future<Output = Result<Answered, ErrorReport>> + WasmCompatSend + 'static {
        let this = self.clone();
        async move {
            yield_once().await;
            let (handler, dispatch, recorder) = this.open(id, &key, &kind, beside)?;
            let work = async move { handler.handle(kind, dispatch).await.into_outcome().await };
            catch_panics(recorder, id, work).await
        }
        // The handler runs under the span the dispatch was made in.
        .instrument(tracing::Span::current())
    }

    /// Serve the streaming `kind` as the effect `id`, on `handler` when
    /// given, else on the one under `key`. A stream that ends before its
    /// response or error ends with `stream_truncated`.
    pub(crate) fn serve_stream(
        &self,
        id: EffectId,
        key: HandlerKey,
        kind: EffectKind,
        handler: Option<ErasedHandler>,
    ) -> WasmBoxedStream<'static, Result<Relayed, ErrorReport>> {
        if !kind.streams() {
            let report = ErrorReport::new(
                ErrorKind::Request,
                format!(
                    "invalid dispatch: `{}` is a unary effect and cannot be dispatched as a stream",
                    kind.name()
                ),
            );
            return Box::pin(futures::stream::iter([Err(report)]));
        }
        let events = ServeStream {
            state: ServeStreamState::YieldOnce(Some(ServeStreamStart {
                handlers: self.clone(),
                id,
                key,
                kind,
                handler,
            })),
        };
        Box::pin(tracing_futures::Instrument::instrument(
            events,
            tracing::Span::current(),
        ))
    }

    /// Bind a typed view to `key`, checking the handler's family against
    /// `F` now rather than at first dispatch. For a
    /// [`CustomEffect`](rig_core::effect::CustomEffect) the handler must also
    /// serve its kind label.
    pub fn handle<F: Family>(&self, key: &HandlerKey) -> Result<Handle<F>, ErrorReport> {
        let descriptor = self
            .descriptor(key)
            .ok_or_else(|| handler_unavailable(key))?;
        if !F::served_by(&descriptor.family) {
            return Err(family_mismatch::<F>(key, &descriptor.family));
        }
        Ok(Handle {
            handlers: self.clone(),
            descriptor,
            _family: PhantomData,
        })
    }

    /// Bind a typed key, checking that a handler of its family (and, for a
    /// custom effect, its kind) serves it: a key read from a string or a log
    /// asserts its family, and the assertion is checked here. A typed key
    /// of another family does not bind to this family's handle:
    ///
    /// ```compile_fail,E0308
    /// use rig_agent::handlers::{Handlers, ModelHandle};
    /// use rig_core::effect::{Key, ToolCallRequest};
    ///
    /// let key = Key::<ToolCallRequest>::new_unchecked("tool:add".into());
    /// let model: ModelHandle = Handlers::default().bind(&key)?;
    /// # Ok::<(), rig_core::error::ErrorReport>(())
    /// ```
    ///
    /// and a type that is no family is no key:
    ///
    /// ```compile_fail,E0277
    /// use rig_core::effect::Key;
    ///
    /// let key = Key::<String>::new_unchecked("model".into());
    /// ```
    pub fn bind<F: Family>(&self, key: &Key<F>) -> Result<Handle<F>, ErrorReport> {
        self.handle(key.raw())
    }
}

/// A [`Handlers`] that does not keep its table alive.
pub(crate) struct WeakHandlers(std::sync::Weak<Shared>);

impl WeakHandlers {
    pub(crate) fn upgrade(&self) -> Option<Handlers> {
        self.0.upgrade().map(|shared| Handlers {
            shared,
            parent: None,
        })
    }
}

type Opened = Result<
    (
        ErasedHandler,
        Dispatch,
        Option<Arc<dyn Recorder + Send + Sync>>,
    ),
    ErrorReport,
>;

/// How many items of a streamed reply are read ahead of its consumer.
const READ_AHEAD: usize = 64;

struct ServeStreamStart {
    handlers: Handlers,
    id: EffectId,
    key: HandlerKey,
    kind: EffectKind,
    handler: Option<ErasedHandler>,
}

enum ServeStreamState {
    YieldOnce(Option<ServeStreamStart>),
    ReadyToOpen(Option<ServeStreamStart>),
    Opening(rig_core::wasm_compat::WasmBoxedFuture<'static, rig_core::serve::Reply>),
    Streaming {
        events: WasmBoxedStream<'static, Result<Relayed, ErrorReport>>,
        ahead: VecDeque<Result<Relayed, ErrorReport>>,
        drained: bool,
        ended: bool,
    },
    Done,
}

/// Concrete stream powering [`Handlers::serve_stream`] without an extra
/// `async_stream` generator layer per streamed delta.
struct ServeStream {
    state: ServeStreamState,
}

impl futures::Stream for ServeStream {
    type Item = Result<Relayed, ErrorReport>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            match &mut this.state {
                ServeStreamState::YieldOnce(start) => {
                    let start = start.take();
                    this.state = ServeStreamState::ReadyToOpen(start);
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
                ServeStreamState::ReadyToOpen(start) => {
                    let Some(start) = start.take() else {
                        this.state = ServeStreamState::Done;
                        return Poll::Ready(None);
                    };
                    let beside = Beside {
                        handler: start.handler,
                        ..Beside::default()
                    };
                    match start
                        .handlers
                        .open(start.id, &start.key, &start.kind, beside)
                    {
                        Ok((handler, dispatch, _)) => {
                            let kind = start.kind;
                            this.state = ServeStreamState::Opening(Box::pin(async move {
                                handler.handle(kind, dispatch).await
                            }));
                        }
                        Err(report) => {
                            this.state = ServeStreamState::Done;
                            return Poll::Ready(Some(Err(report)));
                        }
                    }
                }
                ServeStreamState::Opening(fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(reply) => {
                        this.state = ServeStreamState::Streaming {
                            events: reply.into_stream(),
                            ahead: VecDeque::with_capacity(READ_AHEAD),
                            drained: false,
                            ended: false,
                        };
                    }
                },
                ServeStreamState::Streaming {
                    events,
                    ahead,
                    drained,
                    ended,
                } => {
                    // What the handler has ready is read, and recorded, before
                    // the next item is handed on, up to `READ_AHEAD` items.
                    while !*drained && ahead.len() < READ_AHEAD {
                        match events.poll_next_unpin(cx) {
                            Poll::Ready(Some(item)) => ahead.push_back(item),
                            Poll::Ready(None) => *drained = true,
                            Poll::Pending => break,
                        }
                    }
                    if let Some(item) = ahead.pop_front() {
                        *ended |= matches!(item, Ok(Relayed::Done(_)) | Err(_));
                        return Poll::Ready(Some(item));
                    }
                    if *drained {
                        let was_ended = *ended;
                        this.state = ServeStreamState::Done;
                        if !was_ended {
                            return Poll::Ready(Some(Err(rig_core::serve::stream_truncated())));
                        }
                        return Poll::Ready(None);
                    }
                    return Poll::Pending;
                }
                ServeStreamState::Done => return Poll::Ready(None),
            }
        }
    }
}

/// Pending once, waking itself: the dispatches a caller makes in one pass
/// all begin, in the order made, before any of them is answered.
async fn yield_once() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if std::mem::replace(&mut yielded, true) {
            return Poll::Ready(());
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    })
    .await;
}

/// What a dispatch is served with beside its effect.
#[derive(Default)]
pub(crate) struct Beside {
    /// The handler to serve it on, in place of the one under its key: a
    /// tool catalog's pinned registration.
    pub(crate) handler: Option<ErasedHandler>,
    /// The context a tool call runs with.
    pub(crate) context: Option<ToolContext>,
    /// Where what the tool publishes lands.
    pub(crate) published: Option<Arc<PublishedContext>>,
}

impl Beside {
    /// A tool call always gets a slot for what it publishes, so the record
    /// keeps it.
    pub(crate) fn for_kind(kind: &EffectKind) -> Self {
        Self {
            published: matches!(kind, EffectKind::ToolCall { .. }).then(PublishedContext::new),
            ..Self::default()
        }
    }
}

fn handler_unavailable(key: &HandlerKey) -> ErrorReport {
    ErrorReport::new(
        ErrorKind::HandlerUnavailable,
        format!("no handler serves key `{key}`"),
    )
    .with_retryable(false)
}

fn family_mismatch<F: Family>(key: &HandlerKey, found: &FamilyDescriptor) -> ErrorReport {
    let message = match (F::CUSTOM_KIND, found) {
        (Some(wanted), FamilyDescriptor::Custom { kind }) => {
            format!("handler `{key}` serves the custom kind `{kind}`, not `{wanted}`")
        }
        _ => format!(
            "handler `{key}` serves the {} family, not {}",
            found.family(),
            F::FAMILY
        ),
    };
    ErrorReport::new(ErrorKind::HandlerUnavailable, message).with_retryable(false)
}

/// A typed view over a [`Handlers`] key for the family `F`.
pub struct Handle<F: Family> {
    handlers: Handlers,
    descriptor: HandlerDescriptor,
    _family: PhantomData<fn() -> F>,
}

// Written by hand: a derive would demand `F: Clone`.
impl<F: Family> Clone for Handle<F> {
    fn clone(&self) -> Self {
        Self {
            handlers: self.handlers.clone(),
            descriptor: self.descriptor.clone(),
            _family: PhantomData,
        }
    }
}

// `Handle<F>` is `Clone` (and `Send + Sync` on native) for every `F: Family`,
// even when `F` is neither `Clone` nor `Sync`.
const _: () = {
    const fn assert_clone<T: Clone + 'static>() {}
    #[cfg(not(target_family = "wasm"))]
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    #[expect(dead_code)]
    const fn check<F: Family>() {
        assert_clone::<Handle<F>>();
        #[cfg(not(target_family = "wasm"))]
        assert_send_sync::<Handle<F>>();
    }
};

/// A completion model: `call`, `stream`, `capabilities`, `label`.
pub type ModelHandle = Handle<CompletionRequest>;
/// A tool: `call`.
pub type ToolHandle = Handle<ToolCallRequest>;
/// A vector-store index: `top_n`, `top_n_ids`.
pub type IndexHandle = Handle<RetrieveQuery>;

impl<F: Family> std::fmt::Debug for Handle<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Handle")
            .field("family", &F::FAMILY)
            .field("key", &self.descriptor.key)
            .finish_non_exhaustive()
    }
}

impl<F: Family> Handle<F> {
    /// The key this handle dispatches to.
    pub fn key(&self) -> &HandlerKey {
        &self.descriptor.key
    }

    /// The descriptor now: a runtime replacement under the same key is
    /// visible. Falls back to the bind-time snapshot when nothing serves the
    /// key any more.
    pub fn descriptor(&self) -> HandlerDescriptor {
        self.handlers
            .descriptor(&self.descriptor.key)
            .unwrap_or_else(|| self.descriptor.clone())
    }

    /// Dispatch a typed request of this family. A request with no wire form
    /// fails without reaching a handler or the recorder.
    pub fn dispatch(
        &self,
        request: F,
    ) -> impl Future<Output = Result<F::Answer, ErrorReport>> + WasmCompatSend + 'static {
        self.dispatch_mapped(request, Ok)
    }

    fn dispatch_mapped<T: 'static>(
        &self,
        request: F,
        map: fn(F::Answer) -> Result<T, ErrorReport>,
    ) -> impl Future<Output = Result<T, ErrorReport>> + WasmCompatSend + 'static {
        let id = self.handlers.mint_id();
        let served = F::wrap(request).map(|kind| {
            let beside = Beside::for_kind(&kind);
            self.handlers
                .serve(id, self.descriptor.key.clone(), kind, beside)
        });
        async move { F::unwrap(served?.await?).and_then(map) }
    }
}

impl ModelHandle {
    fn family(&self) -> Option<(ModelRef, ProviderCapabilities)> {
        match self.descriptor().family {
            FamilyDescriptor::Completion {
                model,
                capabilities,
            } => Some((model, capabilities)),
            _ => None,
        }
    }

    /// The capability snapshot the handler advertises now.
    pub fn capabilities(&self) -> ProviderCapabilities {
        self.family()
            .map(|(_, capabilities)| capabilities)
            .unwrap_or_default()
    }

    /// The model's label as the handler advertises it now.
    pub fn label(&self) -> ModelRef {
        self.family()
            .map_or_else(|| ModelRef::new(self.key().as_str()), |(model, _)| model)
    }

    /// A unary completion.
    pub fn call(
        &self,
        request: CompletionRequest,
    ) -> impl Future<Output = Result<CompletionResponse, ErrorReport>> + WasmCompatSend + 'static
    {
        self.dispatch(request)
    }

    /// A streamed completion, folded by the returned stream.
    pub fn stream(&self, request: CompletionRequest) -> CompletionStream {
        let kind = EffectKind::Completion {
            request: request.into(),
            stream: true,
        };
        let events = self.handlers.serve_stream(
            self.handlers.mint_id(),
            self.descriptor.key.clone(),
            kind,
            None,
        );
        CompletionStream::relay(self.label().to_string(), events)
    }
}

/// A tool result and what the tool published into its context.
#[derive(Debug, Clone)]
pub struct ToolAnswer {
    /// The result.
    pub result: ToolResult,
    /// The context after the tool ran: the inbound values it ran with and
    /// the result metadata it published.
    pub context: ToolContext,
}

impl ToolHandle {
    /// Call the tool with raw JSON `args` under `context`: the context
    /// travels beside the effect to the tool (never on the wire), and the
    /// answer carries what the tool published.
    pub fn call(
        &self,
        name: impl Into<String>,
        args: impl Into<String>,
        context: ToolContext,
    ) -> impl Future<Output = Result<ToolAnswer, ErrorReport>> + WasmCompatSend + 'static {
        let kind = EffectKind::ToolCall {
            name: name.into(),
            args: args.into(),
        };
        // The tool runs on a dispatch snapshot: inbound values, no result
        // metadata a previous call left on `context`.
        let mut inbound = context.for_dispatch();
        let published = PublishedContext::new();
        let beside = Beside {
            handler: None,
            context: Some(inbound.clone()),
            published: Some(Arc::clone(&published)),
        };
        let served = self.handlers.serve(
            self.handlers.mint_id(),
            self.descriptor.key.clone(),
            kind,
            beside,
        );
        async move {
            let result = ToolCallRequest::unwrap(served.await?)?;
            let context = published.take().unwrap_or_else(|| {
                inbound.clear_scope();
                inbound
            });
            Ok(ToolAnswer { result, context })
        }
    }
}

impl IndexHandle {
    /// Scored documents, deserialized as `T`.
    pub fn top_n<T: DeserializeOwned + WasmCompatSend + 'static>(
        &self,
        req: VectorSearchRequest<Filter<serde_json::Value>>,
    ) -> impl Future<Output = Result<Vec<VectorSearchResult<T>>, ErrorReport>> + WasmCompatSend + 'static
    {
        self.dispatch_mapped(RetrieveQuery::TopN { req }, |documents| match documents {
            RetrievedDocuments::Scored(results) => results
                .into_iter()
                .map(
                    |(score, id, document)| match rig_core::json_utils::from_value(&document) {
                        Ok(document) => Ok(VectorSearchResult {
                            score,
                            id,
                            document,
                        }),
                        Err(error) => Err(ErrorReport::new(
                            ErrorKind::Json,
                            format!("retrieved document `{id}` did not deserialize: {error}"),
                        )),
                    },
                )
                .collect(),
            RetrievedDocuments::Ids(_) => Err(wrong_shape("scored documents")),
        })
    }

    /// Scored ids.
    pub fn top_n_ids(
        &self,
        req: VectorSearchRequest<Filter<serde_json::Value>>,
    ) -> impl Future<Output = Result<Vec<VectorSearchIdResult>, ErrorReport>> + WasmCompatSend + 'static
    {
        self.dispatch_mapped(
            RetrieveQuery::TopNIds { req },
            |documents| match documents {
                RetrievedDocuments::Ids(results) => Ok(results
                    .into_iter()
                    .map(|(score, id)| VectorSearchIdResult { score, id })
                    .collect()),
                RetrievedDocuments::Scored(_) => Err(wrong_shape("scored ids")),
            },
        )
    }
}

fn wrong_shape(expected: &'static str) -> ErrorReport {
    ErrorReport::new(
        ErrorKind::Internal,
        format!("expected {expected}, the retrieve handler answered another shape"),
    )
}

#[cfg(test)]
mod tests;
