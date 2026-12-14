//! Completion events, and [`Streamed`], the one stream every reply arrives
//! as.
//!
//! ```
//! use rig_core::streaming::{Item, StreamEvent};
//!
//! fn text(item: &Item<StreamEvent>) -> Option<&str> {
//!     match item {
//!         Item::Event(StreamEvent::Text { text, .. }) => Some(text),
//!         _ => None,
//!     }
//! }
//! # let _ = text;
//! ```

mod event;

use std::ops::ControlFlow;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Duration;

use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};

use crate::completion::CompletionResponse;
use crate::driver::{Reply, record_request_id};
use crate::error::{ErrorReport, ProviderError};
pub use crate::json_utils::parse_partial_arguments;
use crate::operation::{Completion, ReplyFold};
use crate::session::LinkSession;
use crate::wasm_compat::{WasmBoxedStream, WasmCompatSend};
use crate::wire::document::Reassemble;
use crate::wire::{Decoder, Operation, State};
pub use event::{Item, Part, PartKind, SequenceError, StreamEvent, StreamRecord};
use web_time::Instant;

/// Unmodeled JSON payload with content-redacted `Debug` output.
/// Serialization preserves the payload; [`Self::value`] explicitly exposes it.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct UnknownPayload(serde_json::Value);

impl UnknownPayload {
    /// Wrap a raw unmodeled payload.
    pub fn new(value: serde_json::Value) -> Self {
        Self(value)
    }

    /// The raw payload, for consumers who opt in to the content.
    pub fn value(&self) -> &serde_json::Value {
        &self.0
    }
}

impl std::fmt::Debug for UnknownPayload {
    /// Reports serialized size without exposing payload content.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bytes = serde_json::to_vec(&self.0).map_or(0, |json| json.len());
        write!(f, "UnknownPayload({bytes} bytes redacted)")
    }
}

impl From<serde_json::Value> for UnknownPayload {
    fn from(value: serde_json::Value) -> Self {
        Self(value)
    }
}

#[cfg(test)]
mod unknown_payload_tests;

/// One item of a completion stream relayed by a handler: who the reply is
/// from, an item of the reply, the usage the provider reported so far, or
/// the response the origin folded when the provider ended it.
#[derive(Debug, Clone, PartialEq)]
pub enum Relayed {
    /// The wire, provider and model the reply is from. Send this first,
    /// before any usage report or item, so another hop can forward it.
    Origin(crate::message::Origin),
    /// An event, or a payload the origin's decoder did not model.
    Item(Item<StreamEvent>),
    /// What the provider reported the reply used so far, before its end,
    /// such as its input as the reply starts: all of it until now, so a
    /// later report replaces an earlier one.
    Usage(crate::completion::Usage),
    /// The provider ended the reply; the origin's response, shared.
    Done(Arc<CompletionResponse>),
}

/// One reply as it arrives: its events, and the fold that has seen each of
/// them. It is what [`Model::stream`](crate::Model::stream) returns for
/// every operation, and what a call finishes.
///
/// An error is the last item: the stream ends after it. Stop polling to
/// pause; drop the stream to cancel.
pub struct Streamed<Op: Operation> {
    reading: Box<dyn Reading<Op>>,
    /// Started at the first poll, when the request is sent; `None` before.
    clock: Option<Instant>,
    /// Whether the reply's request id was recorded.
    opened: bool,
    progress: Progress,
    span: tracing::Span,
    provider: String,
}

enum Progress {
    /// A relay has no authoritative origin until its first frame.
    AwaitingOrigin,
    Running,
    /// The last turn ran. Its error follows any items that turn queued.
    Draining(Option<ProviderError>),
    Failed(ProviderError),
}

impl Progress {
    fn after_turn(turn: Result<ControlFlow<()>, ProviderError>) -> Self {
        match turn {
            Ok(ControlFlow::Continue(())) => Self::Running,
            Ok(ControlFlow::Break(())) => Self::Draining(None),
            Err(error) => Self::Draining(Some(error)),
        }
    }
}

/// The session of one reply's machine, whatever its wire: what a
/// [`Streamed`] drives and reads.
pub(crate) trait Reading<Op: Operation>: WasmCompatSend {
    /// [`LinkSession::poll_turn`] on the wall clock.
    fn poll_turn(
        &mut self,
        cx: &mut Context<'_>,
        clock: &Instant,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>>;
    /// Take one report or item without advancing the transport.
    fn take(&mut self, usage: bool) -> Option<Taken<Op::Event>>;
    fn state(&self) -> &State<Op>;
    fn omitted_retry_delay(&self) -> Option<Duration> {
        None
    }
    /// Drop the link, the decoder and the items not taken, keeping the state.
    fn abort(&mut self);
    fn into_state(self: Box<Self>) -> State<Op>;
}

impl<Op, F, D, R> Reading<Op> for LinkSession<Reply<Op, F, D, R>>
where
    Op: Operation,
    F: WasmCompatSend + 'static,
    D: Decoder<Op, F> + WasmCompatSend,
    R: Reassemble<D::Event>,
{
    fn poll_turn(
        &mut self,
        cx: &mut Context<'_>,
        clock: &Instant,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        LinkSession::poll_turn(self, cx, clock)
    }

    fn take(&mut self, usage: bool) -> Option<Taken<Op::Event>> {
        self.machine
            .state
            .take_next(usage, || self.tx.events.pop_front())
    }

    fn state(&self) -> &State<Op> {
        &self.machine.state
    }

    fn abort(&mut self) {
        LinkSession::abort(self);
        self.tx.events.clear();
        (self.machine.decoder, self.machine.reassembler) = (None, None);
    }

    fn into_state(self: Box<Self>) -> State<Op> {
        self.into_machine().state
    }
}

/// What [`Streamed`] takes next: an item, or the usage the provider
/// reported since the last one.
pub(crate) enum Taken<E> {
    Item(Result<Item<E>, ProviderError>),
    Usage(crate::completion::Usage),
}

impl<Op: Operation> State<Op> {
    pub(crate) fn take_next(
        &mut self,
        usage: bool,
        next: impl FnOnce() -> Option<Result<Item<Op::Event>, ProviderError>>,
    ) -> Option<Taken<Op::Event>> {
        if usage && let Some(reported) = self.usage.take() {
            return Some(Taken::Usage(reported));
        }
        self.deliver(next()).map(Taken::Item)
    }
}

impl<Op: Operation> Streamed<Op> {
    /// The reply `reading` reads, under `span`.
    pub(crate) fn new(
        reading: Box<dyn Reading<Op>>,
        span: tracing::Span,
        provider: impl Into<String>,
    ) -> Self {
        Self {
            reading,
            clock: None,
            opened: false,
            progress: Progress::Running,
            span,
            provider: provider.into(),
        }
    }

    /// The one place an item is taken: an event is absorbed by the fold
    /// before it leaves, and an error, stamped with the request id, ends the
    /// stream.
    fn poll_item(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Item<Op::Event>, ProviderError>>> {
        self.poll_taken(cx, false).map(|taken| match taken? {
            Taken::Item(item) => Some(item),
            Taken::Usage(_) => None,
        })
    }

    /// [`Self::poll_item`], or with `usage` the usage the provider reported
    /// since the last look, before the items.
    fn poll_taken(&mut self, cx: &mut Context<'_>, usage: bool) -> Poll<Option<Taken<Op::Event>>> {
        loop {
            if matches!(self.progress, Progress::Failed(_)) {
                return Poll::Ready(None);
            }
            // The call's span covers the send, every step and what each logs.
            let _entered = self.span.enter();
            let (error, state) = match (self.reading.take(usage), &mut self.progress) {
                (Some(Taken::Item(Err(error))), _) => (error, self.reading.state()),
                (Some(taken), _) => return Poll::Ready(Some(taken)),
                (None, Progress::Draining(tail)) => {
                    let Some(error) = tail.take() else {
                        // The last items left with the link and the decoder alive.
                        self.reading.abort();
                        return Poll::Ready(None);
                    };
                    let state = self.reading.state();
                    (state.stamp(error), state)
                }
                (None, Progress::Failed(_)) => return Poll::Ready(None),
                (None, Progress::AwaitingOrigin | Progress::Running) => {
                    let clock = self.clock.get_or_insert_with(Instant::now);
                    let turn = ready!(self.reading.poll_turn(cx, clock));
                    if !self.opened
                        && let Some(id) = &self.reading.state().request_id
                    {
                        self.opened = true;
                        record_request_id(&self.span, Some(id));
                    }
                    self.progress = Progress::after_turn(turn);
                    continue;
                }
            };
            let id = error.provider_request_id();
            if !self.opened || id != state.request_id.as_deref() {
                record_request_id(&self.span, id);
            }
            self.progress = Progress::Failed(error.clone());
            self.reading.abort();
            return Poll::Ready(Some(Taken::Item(Err(error))));
        }
    }

    /// Read the rest of the reply, then fold it with the provider's end into
    /// the response: what [`Model::call`](crate::Model::call) returns for
    /// the same reply. An error the stream yielded, now or before, is the
    /// result; a reply the provider did not end is
    /// [`ProviderError::Truncated`].
    pub async fn finish(self) -> Result<Op::Response, ProviderError> {
        self.finish_routed().await.map_err(|(error, _)| error)
    }

    /// Like [`Self::finish`], but pairs the original error with `Some(delay)`
    /// if the driver skipped an allowed retry because its delay would reach
    /// or exceed the total deadline. This includes errors already yielded.
    /// `None` means no such delay was recorded, not necessarily that retries
    /// were exhausted. Relays do not carry this information.
    pub async fn finish_with_omitted_retry_delay(
        self,
    ) -> Result<Op::Response, (ProviderError, Option<Duration>)> {
        self.finish_with(|_, delay| delay).await
    }

    /// [`Self::finish`], with a failure paired with the request path of the
    /// reply that failed.
    pub(crate) async fn finish_routed(self) -> Result<Op::Response, (ProviderError, String)> {
        self.finish_with(|state, _| std::mem::take(&mut state.route))
            .await
    }

    pub(crate) async fn finish_with<T>(
        mut self,
        metadata: impl FnOnce(&mut State<Op>, Option<Duration>) -> T,
    ) -> Result<Op::Response, (ProviderError, T)> {
        while self.next().await.is_some() {}
        self.finish_drained(metadata)
    }

    fn finish_drained<T>(
        self,
        metadata: impl FnOnce(&mut State<Op>, Option<Duration>) -> T,
    ) -> Result<Op::Response, (ProviderError, T)> {
        let delay = self.reading.omitted_retry_delay();
        let mut state = self.reading.into_state();
        let data = metadata(&mut state, delay);
        let ended = match self.progress {
            Progress::Failed(error) => Err(error),
            Progress::AwaitingOrigin | Progress::Running | Progress::Draining(_) => {
                state.conclude(&self.provider)
            }
        };
        ended.map_err(|error| (error, data))
    }
}

/// The assistant content a stream's `items` delivered, as its partial reply
/// holds it: every part that ended, in start order, and the text of a text
/// or reasoning part still open. The items hold no provider end, so no
/// block keeps its provider item and the content replays canonically.
pub fn delivered(items: &[Item<StreamEvent>]) -> Vec<crate::message::AssistantContent> {
    use crate::wire::Fold;
    let mut turn = ReplyFold::relayed("delivered");
    for item in items {
        if let Item::Event(event) = item
            && turn.absorb(event).is_err()
        {
            break;
        }
    }
    let reply = crate::wire::Reply {
        provider: String::new(),
        raw: serde_json::Value::Null,
        provider_request_id: None,
    };
    turn.partial(None, &reply, None).choice
}

impl Streamed<Completion> {
    /// A stream relayed under `label`: its events, then the response the
    /// origin folded. A relay that ends without one was cut short. Send
    /// [`Relayed::Origin`] first if known. A later origin can update the
    /// local fold but cannot replace a header already forwarded.
    pub fn relay(
        label: impl Into<String>,
        events: WasmBoxedStream<'static, Result<Relayed, ErrorReport>>,
    ) -> Self {
        let label = label.into();
        let reading = RelayedReading {
            events: Some(events),
            state: State::new(ReplyFold::relayed(&*label)),
            item: None,
        };
        let mut stream = Self::new(Box::new(reading), tracing::Span::none(), label);
        stream.progress = Progress::AwaitingOrigin;
        stream
    }

    /// This stream as a handler relays it: its items and the usage its
    /// provider reported before the end, then the response it folds into,
    /// or the error that ended it. A reply cut short closes the
    /// relay without a response, as its transport closed. Forwarding a
    /// fresh relay waits for its first frame. Its label supplies the origin
    /// only when that frame does not supply one.
    pub fn into_relay(self) -> WasmBoxedStream<'static, Result<Relayed, ErrorReport>> {
        Box::pin(RelayStream {
            send_origin: true,
            stream: Some(self),
        })
    }

    /// What arrived so far: every part that ended, and the provider's end
    /// once it arrived. Until then, usage is the latest cumulative report
    /// published to this stream. Reports from uncommitted attempts stay
    /// private. Valid after an error or when polling has paused.
    pub fn partial(&self) -> CompletionResponse {
        let shared = self.reading.state();
        if let Some(response) = &shared.response {
            return response.clone();
        }
        let mut partial = shared.fold.partial(
            shared.end.as_ref(),
            &shared.reply(&self.provider),
            match &self.progress {
                Progress::Failed(error) => Some(error),
                Progress::AwaitingOrigin | Progress::Running | Progress::Draining(_) => None,
            },
        );
        if shared.end.is_none()
            && let Some(usage) = shared.usage
        {
            partial.usage = usage;
        }
        partial
    }
}

/// Direct [`Reading`] over a relayed completion stream, avoiding a nested
/// [`LinkSession`] and decoder round-trip per streamed item.
struct RelayedReading {
    events: Option<WasmBoxedStream<'static, Result<Relayed, ErrorReport>>>,
    state: State<Completion>,
    item: Option<Item<StreamEvent>>,
}

impl Reading<Completion> for RelayedReading {
    fn poll_turn(
        &mut self,
        cx: &mut Context<'_>,
        _clock: &Instant,
    ) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        let Some(events) = self.events.as_mut() else {
            return Poll::Ready(Ok(ControlFlow::Break(())));
        };
        let turn = match ready!(events.as_mut().poll_next(cx)) {
            Some(Ok(Relayed::Origin(origin))) => {
                self.state.fold.set_origin(origin);
                Ok(ControlFlow::Continue(()))
            }
            Some(Ok(Relayed::Usage(usage))) => {
                self.state.usage = Some(usage);
                Ok(ControlFlow::Continue(()))
            }
            Some(Ok(Relayed::Item(item))) => {
                self.item = Some(item);
                Ok(ControlFlow::Continue(()))
            }
            Some(Ok(Relayed::Done(response))) => {
                self.state.response = Some(Arc::unwrap_or_clone(response));
                Ok(ControlFlow::Break(()))
            }
            Some(Err(why)) => Err(ProviderError::Relayed(Box::new(why))),
            None => Ok(ControlFlow::Break(())),
        };
        if !matches!(turn, Ok(ControlFlow::Continue(()))) {
            self.events = None;
        }
        Poll::Ready(turn)
    }

    fn take(&mut self, usage: bool) -> Option<Taken<StreamEvent>> {
        self.state.take_next(usage, || self.item.take().map(Ok))
    }

    fn state(&self) -> &State<Completion> {
        &self.state
    }

    fn abort(&mut self) {
        self.events = None;
        self.item = None;
    }

    fn into_state(self: Box<Self>) -> State<Completion> {
        self.state
    }
}

/// Concrete stream powering [`Streamed::into_relay`] without `async_stream`
/// yield-slot overhead on every delta.
struct RelayStream {
    send_origin: bool,
    stream: Option<Streamed<Completion>>,
}

impl Stream for RelayStream {
    type Item = Result<Relayed, ErrorReport>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let Some(stream) = this.stream.as_mut() else {
            return Poll::Ready(None);
        };
        if this.send_origin {
            if matches!(stream.progress, Progress::AwaitingOrigin) {
                // Take only the header. A headerless first item stays in the reading.
                let clock = stream.clock.get_or_insert_with(Instant::now);
                stream.progress = Progress::after_turn(ready!(stream.reading.poll_turn(cx, clock)));
            }
            this.send_origin = false;
            let state = stream.reading.state();
            let origin = state
                .response
                .as_ref()
                .map_or_else(|| state.fold.origin(), |reply| &reply.origin);
            return Poll::Ready(Some(Ok(Relayed::Origin(origin.clone()))));
        }
        match ready!(stream.poll_taken(cx, true)) {
            Some(Taken::Usage(usage)) => Poll::Ready(Some(Ok(Relayed::Usage(usage)))),
            Some(Taken::Item(Ok(item))) => Poll::Ready(Some(Ok(Relayed::Item(item)))),
            Some(Taken::Item(Err(ProviderError::Truncated))) => {
                this.stream = None;
                Poll::Ready(None)
            }
            Some(Taken::Item(Err(error))) => {
                this.stream = None;
                Poll::Ready(Some(Err(ErrorReport::from(&error))))
            }
            None => {
                let Some(stream) = this.stream.take() else {
                    return Poll::Ready(None);
                };
                match stream
                    .finish_drained(|_, _| ())
                    .map_err(|(error, ())| error)
                {
                    Ok(response) => Poll::Ready(Some(Ok(Relayed::Done(Arc::new(response))))),
                    Err(ProviderError::Truncated) => Poll::Ready(None),
                    Err(error) => Poll::Ready(Some(Err(ErrorReport::from(&error)))),
                }
            }
        }
    }
}

impl<Op: Operation> Stream for Streamed<Op> {
    type Item = Result<Item<Op::Event>, ProviderError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut().poll_item(cx)
    }
}

#[cfg(test)]
mod tests;
