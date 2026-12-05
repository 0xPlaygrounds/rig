//! Co-polled streaming replies written part by part, closed when the reply
//! ends.
//!
//! ```
//! use rig_core::message::Origin;
//! use rig_core::serve::Reply;
//!
//! let origin = Origin::new("example.api", "example", "example-1");
//! let reply = Reply::written(origin, |mut writer| async move {
//!     let _ = writer.text("hello").await;
//! });
//! # let _ = reply;
//! ```

use futures::{SinkExt, StreamExt, channel::mpsc};

use crate::{
    error::{ErrorReport, ProviderError},
    message::{AssistantContent, CallId, LocalCallId, Origin, ToolCall, ToolFunction, ToolName},
    operation::{Block, Finish, ReplyFold},
    streaming::{Item, Relayed, StreamEvent},
    wire::{Fold, Reply as WireReply},
};

use super::{Reply, SinkClosed};
use crate::wasm_compat::WasmCompatSend;

/// A streaming answer under construction, a handler's completion writer.
/// Obtained by [`Reply::written`]; [`finish`](Self::finish) ends the reply
/// with the response it folds into, while a writer dropped without it
/// leaves a truncated stream.
pub struct StreamWriter {
    events: mpsc::Sender<Result<Relayed, ErrorReport>>,
    origin: Origin,
    turn: ReplyFold,
    items: std::collections::VecDeque<Result<Item<StreamEvent>, ProviderError>>,
    /// What the fold reported for the log, until the next flush.
    notes: Vec<crate::wire::reply::Note>,
    raw: serde_json::Value,
    request_id: Option<String>,
}

impl Reply {
    /// Return a stream that owns and polls the writing future alongside its
    /// private receiver. No task is spawned. The bridge has zero shared
    /// capacity and one sender-reserved slot; it is not a rendezvous channel.
    /// Dropping the returned stream drops the writing future and receiver.
    /// `origin` names what the reply comes from; it is the stream's first
    /// item, so a consumer that stops early still knows it.
    pub fn written<F, Fut>(origin: Origin, write: F) -> Self
    where
        F: FnOnce(StreamWriter) -> Fut,
        Fut: Future<Output = ()> + WasmCompatSend + 'static,
    {
        let (mut events, mut receiver) = mpsc::channel(0);
        // The sender's reserved slot holds the origin until the consumer
        // polls.
        let _ = events.try_send(Ok(Relayed::Origin(origin.clone())));
        let writer = StreamWriter {
            events,
            turn: ReplyFold::new(origin.clone()),
            origin,
            items: std::collections::VecDeque::new(),
            notes: Vec::new(),
            raw: serde_json::Value::Null,
            request_id: None,
        };
        let mut writing = Some(Box::pin(write(writer)));
        Self::Stream(Box::pin(futures::stream::poll_fn(move |cx| {
            if let Some(future) = &mut writing
                && future.as_mut().poll(cx).is_ready()
            {
                writing = None;
            }
            match receiver.poll_next_unpin(cx) {
                std::task::Poll::Ready(None) if writing.is_some() => std::task::Poll::Pending,
                next => next,
            }
        })))
    }
}

impl StreamWriter {
    /// A text fragment: extends the open text part, or opens one after
    /// closing an open reasoning part.
    pub async fn text(&mut self, text: impl Into<String>) -> Result<(), SinkClosed> {
        self.write(Block::Text, &text.into()).await
    }

    /// A reasoning fragment: extends the open reasoning part, or opens one
    /// after closing an open text part.
    pub async fn reasoning(&mut self, text: impl Into<String>) -> Result<(), SinkClosed> {
        self.write(Block::Reasoning { redacted: false }, &text.into())
            .await
    }

    async fn write(&mut self, block: Block, fragment: &str) -> Result<(), SinkClosed> {
        let run = (&mut self.items, &mut self.notes);
        if let Err(error) = self.turn.run_item(run.0, run.1, block, fragment) {
            return self.error(ErrorReport::from(&error)).await;
        }
        self.flush().await
    }

    /// A whole tool call, under an id rig issues.
    pub async fn tool_call(
        &mut self,
        name: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Result<(), SinkClosed> {
        let Ok(name) = ToolName::new(name) else {
            return self
                .error(ErrorReport::from(&ProviderError::Response(
                    "a tool call needs a name".to_owned(),
                )))
                .await;
        };
        let call = ToolCall::new(
            CallId::Local(LocalCallId::new()),
            ToolFunction::new(name, arguments),
        );
        let (turn, items, notes) = (&mut self.turn, &mut self.items, &mut self.notes);
        let written = turn
            .end_run(items, notes)
            .and_then(|()| turn.write_content(items, notes, AssistantContent::ToolCall(call)));
        if let Err(error) = written {
            return self.error(ErrorReport::from(&error)).await;
        }
        self.flush().await
    }

    /// The reply's provider document, the response's `raw`.
    pub fn raw(&mut self, raw: serde_json::Value) {
        self.raw = raw;
    }

    /// The provider's transport request id, the response's
    /// `provider_request_id`: what a writer relaying a provider's reply
    /// reports in place of a transport. An empty id is no id.
    pub fn request_id(&mut self, request_id: impl Into<String>) {
        self.request_id = Some(request_id.into());
    }

    /// An in-band error: the consumer's last item.
    pub async fn error(&mut self, report: ErrorReport) -> Result<(), SinkClosed> {
        self.flush().await.map_err(|_| SinkClosed)?;
        self.events.send(Err(report)).await.map_err(|_| SinkClosed)
    }

    /// End the reply: closes the parts still open, then sends the response
    /// the reply folds into, under the writer's origin. The returned stream
    /// ends when the writing future also finishes.
    pub async fn finish(mut self, finish: Finish) -> Result<(), SinkClosed> {
        let cut = finish
            .reason
            .as_ref()
            .is_some_and(crate::completion::FinishReason::truncated_output);
        self.notes.extend(self.turn.unknown_finish(&finish));
        self.turn.close_open(&mut self.items, &mut self.notes, cut);
        self.flush().await?;
        let reply = WireReply {
            provider: self.origin.provider.clone(),
            raw: std::mem::take(&mut self.raw),
            provider_request_id: self.request_id.take(),
        };
        let turn = std::mem::replace(&mut self.turn, ReplyFold::new(self.origin.clone()));
        let item = match turn.finish(finish, reply) {
            Ok(response) => Ok(Relayed::Done(std::sync::Arc::new(response))),
            Err(error) => Err(ErrorReport::from(&error)),
        };
        self.events.send(item).await.map_err(|_| SinkClosed)
    }

    /// Whether the consumer has closed the receiving side.
    pub fn is_closed(&self) -> bool {
        self.events.is_closed()
    }

    /// Send what the writer emitted, folding each event as it leaves.
    async fn flush(&mut self) -> Result<(), SinkClosed> {
        let notes = self.notes.drain(..);
        notes.for_each(crate::wire::reply::Note::log);
        while let Some(item) = self.items.pop_front() {
            let item = match item {
                Ok(item) => {
                    if let Item::Event(event) = &item {
                        let _ = self.turn.absorb(event);
                    }
                    Ok(Relayed::Item(item))
                }
                Err(error) => Err(ErrorReport::from(&error)),
            };
            self.events.send(item).await.map_err(|_| SinkClosed)?;
        }
        Ok(())
    }
}
