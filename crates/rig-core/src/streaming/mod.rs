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

use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::completion::CompletionResponse;
use crate::driver::record_request_id;
use crate::error::{ErrorReport, ProviderError};
pub use crate::json_utils::parse_partial_arguments;
pub use crate::operation::completion::delivered;
use crate::operation::{Completion, ReplyFold};
use crate::wasm_compat::{WasmBoxedStream, WasmCompatSend};
use crate::wire::reply::{Disposition, Note};
use crate::wire::{Operation, State};
pub use event::{Item, Part, PartKind, SequenceError, StreamEvent, StreamRecord};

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
        let bytes = crate::json_utils::json_len(&self.0);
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
    /// Advance the source, leaving any queued items ahead of the result.
    fn poll_turn(&mut self, cx: &mut Context<'_>) -> Poll<Result<ControlFlow<()>, ProviderError>>;
    /// Take one report or item without advancing the transport.
    fn take(&mut self, how: Disposition) -> Option<Taken<Op::Event>>;
    /// A relay's authoritative reply stays shared until an owner needs it.
    fn done(&self) -> Option<&Arc<Op::Response>> {
        None
    }
    fn state(&self) -> &State<Op>;
    /// Provider name of the currently active candidate, when it may differ
    /// from the initial one (for example after a cross-provider fallback).
    fn provider(&self) -> Option<&str> {
        None
    }
    /// Drop the link, the decoder and the items not taken, keeping the state.
    fn abort(&mut self);
    /// The selected reply and any omitted retry delay, after the drain.
    fn into_state(self: Box<Self>) -> (State<Op>, Option<Duration>);
}

/// What [`Streamed`] takes next: an item, or the usage the provider
/// reported since the last one.
pub(crate) enum Taken<E> {
    Item(Result<Item<E>, ProviderError>),
    /// The fold kept this item. Its poll still ends here.
    Consumed,
    Usage(crate::completion::Usage),
}

impl<Op: Operation> State<Op> {
    pub(crate) fn take_next(
        &mut self,
        how: Disposition,
        next: impl FnOnce() -> Option<Result<Item<Op::Event>, ProviderError>>,
    ) -> Option<Taken<Op::Event>> {
        if how == Disposition::Forward
            && let Some(reported) = self.usage.take()
        {
            return Some(Taken::Usage(reported));
        }
        self.notes.drain(..).for_each(Note::log);
        Some(
            self.deliver(how, next()?)
                .transpose()
                .map_or(Taken::Consumed, Taken::Item),
        )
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
            opened: false,
            progress: Progress::Running,
            span,
            provider: provider.into(),
        }
    }

    /// Defer emitting `Relayed::Origin` in [`Self::into_relay`] until the
    /// reading commits its first turn (so fallback switches publish the
    /// winning candidate's origin rather than the primary's).
    pub(crate) fn await_origin(&mut self) {
        self.progress = Progress::AwaitingOrigin;
    }

    /// The prefix reader absorbs each event before exposing it.
    fn poll_item(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Item<Op::Event>, ProviderError>>> {
        self.poll_taken(cx, Disposition::Observe)
            .map(|taken| match taken? {
                Taken::Item(item) => Some(item),
                Taken::Usage(_) | Taken::Consumed => None,
            })
    }

    /// Forwarding consumes the stream and also publishes usage before items.
    fn poll_taken(
        &mut self,
        cx: &mut Context<'_>,
        how: Disposition,
    ) -> Poll<Option<Taken<Op::Event>>> {
        if matches!(self.progress, Progress::Failed(_)) {
            return Poll::Ready(None);
        }
        let _entered = self.span.enter();
        let error = loop {
            match self.reading.take(how) {
                Some(Taken::Item(Err(error))) => break Some(error),
                Some(taken) => return Poll::Ready(Some(taken)),
                None => {}
            }
            if let Progress::Draining(tail) = &mut self.progress {
                break tail.take().map(|error| self.reading.state().stamp(error));
            }
            self.progress = Progress::after_turn(ready!(self.reading.poll_turn(cx)));
            if !self.opened
                && let Some(id) = &self.reading.state().request_id
            {
                self.opened = true;
                record_request_id(&self.span, Some(id));
            }
        };
        if let Some(error) = &error {
            let id = error.provider_request_id();
            if !self.opened || id != self.reading.state().request_id.as_deref() {
                record_request_id(&self.span, id);
            }
            self.progress = Progress::Failed(error.clone());
        }
        self.reading.abort();
        Poll::Ready(error.map(|error| Taken::Item(Err(error))))
    }

    /// Read the rest of the reply, then fold it with the provider's end into
    /// the response: what [`Model::call`](crate::Model::call) returns for
    /// the same reply. An error the stream yielded, now or before, is the
    /// result; a reply the provider did not end is
    /// [`ProviderError::Truncated`].
    pub async fn finish(self) -> Result<Op::Response, ProviderError> {
        self.settle().await.map_err(|(error, ..)| error)
    }

    /// Like [`Self::finish`], but pairs the original error with `Some(delay)`
    /// if the driver skipped an allowed retry because its delay would reach
    /// or exceed the total deadline. This includes errors already yielded.
    /// `None` means no such delay was recorded, not necessarily that retries
    /// were exhausted. Relays do not carry this information.
    pub async fn finish_with_omitted_retry_delay(
        self,
    ) -> Result<Op::Response, (ProviderError, Option<Duration>)> {
        self.settle()
            .await
            .map_err(|(error, _, delay)| (error, delay))
    }

    /// [`Self::finish`], with a failure paired with the request path of the
    /// reply that failed.
    pub(crate) async fn finish_routed(self) -> Result<Op::Response, (ProviderError, String)> {
        self.settle()
            .await
            .map_err(|(error, path, _)| (error, path))
    }

    async fn settle(mut self) -> Result<Op::Response, (ProviderError, String, Option<Duration>)> {
        while std::future::poll_fn(|cx| self.poll_taken(cx, Disposition::Consume))
            .await
            .is_some()
        {}
        self.finish_drained()
    }

    fn finish_drained(self) -> Result<Op::Response, (ProviderError, String, Option<Duration>)> {
        let provider = self
            .reading
            .provider()
            .map(str::to_owned)
            .unwrap_or(self.provider);
        let (mut state, delay) = self.reading.into_state();
        let path = std::mem::take(&mut state.route);
        let prior = match self.progress {
            Progress::Failed(error) => Err(error),
            _ => Ok(()),
        };
        state
            .conclude(&provider, prior)
            .map_err(|error| (error, path, delay))
    }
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
            done: None,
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
        let mut source = Some(self);
        let mut send_origin = true;
        Box::pin(futures::stream::poll_fn(move |cx| {
            let Some(stream) = source.as_mut() else {
                return Poll::Ready(None);
            };
            if send_origin {
                if matches!(stream.progress, Progress::AwaitingOrigin) {
                    // A headerless first item stays queued for the next poll.
                    stream.progress = Progress::after_turn(ready!(stream.reading.poll_turn(cx)));
                }
                send_origin = false;
                let state = stream.reading.state();
                let origin = stream
                    .reading
                    .done()
                    .map(Arc::as_ref)
                    .or(state.response.as_ref())
                    .map_or_else(|| state.fold.origin(), |reply| &reply.origin);
                return Poll::Ready(Some(Ok(Relayed::Origin(origin.clone()))));
            }
            match ready!(stream.poll_taken(cx, Disposition::Forward)) {
                Some(Taken::Usage(usage)) => return Poll::Ready(Some(Ok(Relayed::Usage(usage)))),
                Some(Taken::Item(Ok(item))) => return Poll::Ready(Some(Ok(Relayed::Item(item)))),
                // A yielded error is already the stream's terminal result.
                Some(Taken::Item(Err(_)) | Taken::Consumed) | None => {}
            }
            let Some(done) = source.take() else {
                return Poll::Ready(None);
            };
            if let Some(response) = done.reading.done() {
                return Poll::Ready(Some(Ok(Relayed::Done(Arc::clone(response)))));
            }
            let result = done.finish_drained();
            Poll::Ready(match result {
                Ok(response) => Some(Ok(Relayed::Done(Arc::new(response)))),
                Err((ProviderError::Truncated, ..)) => None,
                Err((error, ..)) => Some(Err(ErrorReport::from(&error))),
            })
        }))
    }

    /// What arrived so far: every part that ended, and the provider's end
    /// once it arrived. Until then, usage is the latest cumulative report
    /// published to this stream. Reports from uncommitted attempts stay
    /// private. Valid after an error or when polling has paused.
    pub fn partial(&self) -> CompletionResponse {
        let shared = self.reading.state();
        if let Some(response) = self
            .reading
            .done()
            .map(Arc::as_ref)
            .or(shared.response.as_ref())
        {
            return response.clone();
        }
        let provider = self.reading.provider().unwrap_or(&self.provider);
        let mut partial = shared.fold.partial(
            shared.end.as_ref(),
            shared.reply(provider),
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
/// [`crate::session::LinkSession`] and decoder round-trip per streamed item.
struct RelayedReading {
    events: Option<WasmBoxedStream<'static, Result<Relayed, ErrorReport>>>,
    state: State<Completion>,
    item: Option<Item<StreamEvent>>,
    done: Option<Arc<CompletionResponse>>,
}

impl Reading<Completion> for RelayedReading {
    fn poll_turn(&mut self, cx: &mut Context<'_>) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        let Some(events) = self.events.as_mut() else {
            return Poll::Ready(Ok(ControlFlow::Break(())));
        };
        match ready!(events.as_mut().poll_next(cx)) {
            Some(Ok(Relayed::Origin(origin))) => self.state.fold.set_origin(origin),
            Some(Ok(Relayed::Usage(usage))) => self.state.usage = Some(usage),
            Some(Ok(Relayed::Item(item))) => self.item = Some(item),
            Some(Ok(Relayed::Done(response))) => {
                self.done = Some(response);
                self.events = None;
            }
            Some(Err(why)) => {
                self.events = None;
                return Poll::Ready(Err(ProviderError::Relayed(Box::new(why))));
            }
            None => self.events = None,
        }
        Poll::Ready(Ok(if self.events.is_some() {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }))
    }

    fn take(&mut self, how: Disposition) -> Option<Taken<StreamEvent>> {
        if how == Disposition::Observe && self.done.is_none() {
            return self.state.take_next(how, || self.item.take().map(Ok));
        }
        // Only the origin's Done can supply the final response.
        self.state.fold.discard_delivery();
        self.state
            .take_next(how, || None)
            .or_else(|| self.item.take().map(|item| Taken::Item(Ok(item))))
    }

    fn done(&self) -> Option<&Arc<CompletionResponse>> {
        self.done.as_ref()
    }

    fn state(&self) -> &State<Completion> {
        &self.state
    }

    fn abort(&mut self) {
        self.events = None;
        self.item = None;
    }

    fn into_state(mut self: Box<Self>) -> (State<Completion>, Option<Duration>) {
        self.state.response = self.done.map(Arc::unwrap_or_clone);
        (self.state, None)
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
