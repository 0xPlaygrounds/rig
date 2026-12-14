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
use crate::providers::internal::{LogTarget, trace_json};
use crate::session::{LinkSession, Turn};
use crate::wasm_compat::{WasmBoxedStream, WasmCompatSend};
use crate::wire::document::Reassemble;
use crate::wire::reply::Items;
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
    /// The wire, provider and model the reply is from, sent before its
    /// first item, so a reply cut short still knows its origin.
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
    /// Whether the reply's request id was recorded, and whether its last turn ran.
    opened: bool,
    ended: bool,
    span: tracing::Span,
    provider: String,
    /// The error the stream yielded, which ends it.
    failed: Option<ProviderError>,
}

/// The session of one reply's machine, whatever its wire: what a
/// [`Streamed`] drives and reads.
pub(crate) trait Reading<Op: Operation>: WasmCompatSend {
    /// [`LinkSession::poll_turn`] on the wall clock.
    fn poll_turn(&mut self, cx: &mut Context<'_>, clock: &Instant) -> Poll<Turn>;
    /// The reply's state and the items not taken yet.
    fn reply(&mut self) -> (&mut State<Op>, &mut Items<Op>);
    fn state(&self) -> &State<Op>;
    fn omitted_retry_delay(&self) -> Option<Duration> {
        None
    }
    /// Drop the link, the decoder and the items not taken, keeping the state.
    fn abort(&mut self);
    fn into_state(self: Box<Self>) -> State<Op>;
}

impl<Op, F, D, R, M> Reading<Op> for LinkSession<Reply<Op, F, D, R, M>>
where
    Op: Operation,
    F: WasmCompatSend + 'static,
    D: Decoder<Op, F> + WasmCompatSend,
    R: Reassemble<D::Event>,
    M: FnOnce(bool) -> (Option<R>, Option<D>) + WasmCompatSend,
{
    fn poll_turn(&mut self, cx: &mut Context<'_>, clock: &Instant) -> Poll<Turn> {
        LinkSession::poll_turn(self, cx, clock)
    }

    fn reply(&mut self) -> (&mut State<Op>, &mut Items<Op>) {
        (&mut self.machine.state, &mut self.tx.events)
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
enum Taken<E> {
    Item(Result<Item<E>, ProviderError>),
    Usage(crate::completion::Usage),
}

/// A streamed completion.
pub type CompletionStream = Streamed<Completion>;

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
            ended: false,
            span,
            provider: provider.into(),
            failed: None,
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
            if self.failed.is_some() {
                return Poll::Ready(None);
            }
            // The call's span covers the send, every step and what each logs.
            let _entered = self.span.enter();
            let (state, items) = self.reading.reply();
            if usage && let Some(reported) = state.usage.take() {
                return Poll::Ready(Some(Taken::Usage(reported)));
            }
            if let Some(item) = state.take(items) {
                if let Err(error) = &item {
                    // The error can carry the opening id or a distinct provider id.
                    let id = error.provider_request_id();
                    if !self.opened || id != state.request_id.as_deref() {
                        record_request_id(&self.span, id);
                    }
                    self.failed = Some(error.clone());
                    self.reading.abort();
                }
                return Poll::Ready(Some(Taken::Item(item)));
            }
            if self.ended {
                // The last items left with the link and the decoder alive.
                self.reading.abort();
                return Poll::Ready(None);
            }
            let clock = self.clock.get_or_insert_with(Instant::now);
            let turn = ready!(self.reading.poll_turn(cx, clock));
            let (state, items) = self.reading.reply();
            // A turn before the link opened, a tick say, has no id to record yet.
            if !self.opened && state.request_id.is_some() {
                self.opened = true;
                record_request_id(&self.span, state.request_id.as_deref());
            }
            self.ended = !matches!(turn, Ok(ControlFlow::Continue(())));
            let whole = state.raw.as_ref().or(state.document.as_ref());
            if let (Ok(ControlFlow::Break(())), Some(document)) = (&turn, whole) {
                trace_json(LogTarget::Completions, "reply", document);
            }
            // The error is the reply's last item.
            items.extend(turn.err().map(Err));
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
        mut self,
    ) -> Result<Op::Response, (ProviderError, Option<Duration>)> {
        while self.next().await.is_some() {}
        let delay = self.reading.omitted_retry_delay();
        self.finish_drained_routed()
            .map_err(|(error, _)| (error, delay))
    }

    /// [`Self::finish`], with a failure paired with the request path of the
    /// reply that failed.
    pub(crate) async fn finish_routed(mut self) -> Result<Op::Response, (ProviderError, String)> {
        while self.next().await.is_some() {}
        self.finish_drained_routed()
    }

    fn finish_drained_routed(self) -> Result<Op::Response, (ProviderError, String)> {
        let mut state = self.reading.into_state();
        let path = std::mem::take(&mut state.route);
        let ended = self
            .failed
            .map_or_else(|| state.conclude(&self.provider), Err);
        ended.map_err(|error| (error, path))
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
    /// A stream relayed under `label`: its events, then the
    /// response the origin folded. A relay that ends without one was cut
    /// short.
    pub fn relay(
        label: impl Into<String>,
        events: WasmBoxedStream<'static, Result<Relayed, ErrorReport>>,
    ) -> Self {
        let label = label.into();
        let reading = RelayedReading {
            events: Some(events),
            state: State::new(ReplyFold::relayed(&*label)),
            items: Items::<Completion>::default(),
        };
        Self::new(Box::new(reading), tracing::Span::none(), label)
    }

    /// This stream as a handler relays it: its items and the usage its
    /// provider reported before the end, then the response it folds into,
    /// or the error that ended it. A reply cut short closes the
    /// relay without a response, as its transport closed.
    pub fn into_relay(self) -> WasmBoxedStream<'static, Result<Relayed, ErrorReport>> {
        let origin = self.reading.state().fold.origin().clone();
        Box::pin(RelayStream {
            origin: Some(origin),
            stream: Some(self),
        })
    }

    /// What arrived so far: every part that ended, and the provider's end
    /// once it arrived. Valid after an error, and after the caller stopped
    /// polling.
    pub fn partial(&self) -> CompletionResponse {
        let shared = self.reading.state();
        if let Some(response) = &shared.response {
            return response.clone();
        }
        shared.fold.partial(
            shared.end.as_ref(),
            &shared.reply(&self.provider),
            self.failed.as_ref(),
        )
    }
}

/// Direct [`Reading`] over a relayed completion stream, avoiding a nested
/// [`LinkSession`] and decoder round-trip per streamed item.
struct RelayedReading {
    events: Option<WasmBoxedStream<'static, Result<Relayed, ErrorReport>>>,
    state: State<Completion>,
    items: Items<Completion>,
}

impl Reading<Completion> for RelayedReading {
    fn poll_turn(&mut self, cx: &mut Context<'_>, _clock: &Instant) -> Poll<Turn> {
        loop {
            let Some(events) = self.events.as_mut() else {
                return Poll::Ready(Ok(ControlFlow::Break(())));
            };
            match ready!(events.as_mut().poll_next(cx)) {
                Some(Ok(Relayed::Origin(origin))) => {
                    ReplyFold::set_origin(&mut self.state.fold, origin);
                }
                Some(Ok(Relayed::Usage(usage))) => {
                    self.state.usage = Some(usage);
                    return Poll::Ready(Ok(ControlFlow::Continue(())));
                }
                Some(Ok(Relayed::Item(item))) => {
                    self.items.push_back(Ok(item));
                    return Poll::Ready(Ok(ControlFlow::Continue(())));
                }
                Some(Ok(Relayed::Done(response))) => {
                    self.state.response = Some(Arc::unwrap_or_clone(response));
                    self.events = None;
                    return Poll::Ready(Ok(ControlFlow::Break(())));
                }
                Some(Err(why)) => {
                    self.events = None;
                    return Poll::Ready(Err(ProviderError::Relayed(Box::new(why))));
                }
                None => {
                    self.events = None;
                    return Poll::Ready(Ok(ControlFlow::Break(())));
                }
            }
        }
    }

    fn reply(&mut self) -> (&mut State<Completion>, &mut Items<Completion>) {
        (&mut self.state, &mut self.items)
    }

    fn state(&self) -> &State<Completion> {
        &self.state
    }

    fn abort(&mut self) {
        self.events = None;
        self.items.clear();
    }

    fn into_state(self: Box<Self>) -> State<Completion> {
        self.state
    }
}

/// Concrete stream powering [`Streamed::into_relay`] without `async_stream`
/// yield-slot overhead on every delta.
struct RelayStream {
    origin: Option<crate::message::Origin>,
    stream: Option<CompletionStream>,
}

impl Stream for RelayStream {
    type Item = Result<Relayed, ErrorReport>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(origin) = this.origin.take() {
            return Poll::Ready(Some(Ok(Relayed::Origin(origin))));
        }
        let Some(stream) = this.stream.as_mut() else {
            return Poll::Ready(None);
        };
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
                match stream.finish_drained_routed().map_err(|(error, _)| error) {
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
