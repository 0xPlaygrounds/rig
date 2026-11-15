//! Streamed agent events, bounded event feeds, and terminal response shaping.
//!
//! ```no_run
//! # fn example(agent: &rig_agent::Agent) {
//! let stream = agent.prompt("Explain ownership.").stream();
//! # }
//! ```

use rig_core::{
    message::AssistantContent,
    wasm_compat::{WasmBoxedStream, WasmCompatSend},
};

use crate::{
    agent::engine::{DriveItem, LiveTool, StreamingTurnSource, Surfaced, TurnSource, drive_agent},
    agent::runner::AgentRunner,
    streaming::{Item, StreamEvent},
};
use futures::{SinkExt, Stream, StreamExt, channel::mpsc, stream::FusedStream};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::pin::Pin;
use tracing_futures::Instrument;

use crate::completion::PromptError;
use crate::run::response::{CompletionCall, PromptResponse};

/// The stream a streamed run yields: its items, then its ending.
pub type StreamingResult = WasmBoxedStream<'static, Result<MultiTurnStreamItem, PromptError>>;

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "camelCase")]
/// One item of a streamed run: a provider stream event, a committed tool
/// call, a lifecycle marker, or the run's final response. An item reads back
/// from its serialized form on its own, without checking its order against
/// the items around it; [`StreamRecord::parse`](rig_core::streaming::StreamRecord::parse)
/// checks a run's provider stream items.
#[non_exhaustive]
pub enum MultiTurnStreamItem {
    /// A provider stream item containing model-emitted content: part
    /// starts and ends, text and reasoning fragments, a tool call's
    /// argument fragments as they stream (a call to a tool the turn does not
    /// allow is held for its resolution), and unmodeled passthrough
    /// payloads. A call's end carries the validated call; the same call id
    /// is reported again as [`ToolCall`](Self::ToolCall) once history holds it.
    StreamAssistantItem(Item<StreamEvent>),
    /// A tool call **committed to the run's history**, in commit order.
    ///
    /// The stream's tool items are a projection of committed history
    /// ([`project`](crate::run::project)): every call history holds is
    /// reported, and later answered by a [`ToolResult`](Self::ToolResult),
    /// whether it ran, a hook skipped it, or invalid-call recovery or an
    /// output reprompt answered it; a run resumed mid-batch reports the batch's
    /// calls again ([`projection_start`](crate::run::AgentRun::projection_start)).
    /// It is **not** an execution-lifecycle event
    /// (see [`ToolExecutionCommitted`](Self::ToolExecutionCommitted)). A
    /// structured-output Tool-mode output-tool call that finalizes the run is
    /// committed as text, so it is reported in the
    /// [`FinalResponse`](Self::FinalResponse) instead.
    ToolCall {
        /// The call as the model emitted it. Its id is equal on its
        /// execution commit and its result.
        tool_call: rig_core::message::ToolCall,
    },
    /// A tool call **starts**: Rig dispatches it now, before its dispatch
    /// hooks and its body run. The call goes on only once the stream's
    /// consumer has taken this item, so a slow consumer delays the call. A
    /// [`RunEvents`] feed takes it into its buffer, so there the call may run
    /// before the feed's reader sees it.
    ///
    /// One item per dispatched call, after the turn's
    /// [`ToolCall`](Self::ToolCall) items and before the batch's commits and
    /// results: in call order when calls run one at a time, in start order
    /// under `tool_concurrency`. A call a dispatch hook skips still starts.
    /// A call answered by invalid-call recovery, or dropped because a
    /// sibling ended the run, never starts. A start is not a commit: a
    /// batch that fails surfaces its starts but no commits or results.
    ToolExecutionStarted {
        /// The call as the model emitted it, before any hook rewrite. Its
        /// id is the one its [`ToolCall`](Self::ToolCall), execution commit
        /// and result carry.
        tool_call: rig_core::message::ToolCall,
    },
    /// One item of a tool's **accepted output**, reported as soon as the
    /// call's outcome hooks accept it, without waiting for the rest of the
    /// batch. The call goes on only once the stream's consumer has taken the
    /// item, as for [`ToolExecutionStarted`](Self::ToolExecutionStarted).
    ///
    /// An output that is exactly one JSON array is reported one element at a
    /// time, each as one JSON block (an empty array reports nothing); any
    /// other output is one item holding all its blocks. Text is never
    /// reparsed as JSON. Items come in completion order under
    /// `tool_concurrency`, so items of different calls may interleave: group
    /// them by `tool_result.call`. Every started call that answers reports its items,
    /// a hook-skipped one included; a call answered by invalid-call recovery
    /// reports none. An item is not a commit: items stay reported when a
    /// sibling later fails the batch, a call already running when a sibling
    /// fails still reports its items as it finishes, and the committed
    /// [`ToolResult`](Self::ToolResult) still follows a batch that settles.
    /// Show these for progress; record only the `ToolResult`.
    ToolResultItem {
        /// This item's content, with the call id, name and error flag of the
        /// result the batch commits for the call.
        tool_result: rig_core::message::ToolResult,
        /// The item's position in the output, from zero.
        index: usize,
        /// How many items the output has.
        count: usize,
    },
    /// Confirmation that Rig **executed and committed** a tool call. It is
    /// surfaced together with its `ToolResult` only after the whole batch
    /// settles successfully; the live start is
    /// [`ToolExecutionStarted`](Self::ToolExecutionStarted).
    ///
    /// This item is emitted only for a tool whose body actually ran (it passed
    /// its `ToolCall` hook checks), never for a call dropped by a sibling's
    /// termination, skipped by a hook, or resolved by invalid-call recovery.
    /// Correlate it with the model call and result through the call's id.
    ToolExecutionCommitted {
        /// The tool call as **executed**: the model's call with any
        /// [`DispatchAction::Patch`](crate::agent::DispatchAction::Patch) hook rewrite
        /// applied (so a redaction rewrite is reflected here, not leaked). The
        /// model's *original* call is reported via
        /// [`StreamAssistantItem`](Self::StreamAssistantItem).
        tool_call: rig_core::message::ToolCall,
    },
    /// A tool result **committed to the run's history**, answering a reported
    /// [`ToolCall`](Self::ToolCall). The tool
    /// batch commits and surfaces atomically at every `tool_concurrency`
    /// (including the sequential default): results are surfaced in call order
    /// only after the whole batch settles successfully; a run that terminates
    /// mid-batch surfaces no successful tool results. The live output is
    /// [`ToolResultItem`](Self::ToolResultItem).
    ToolResult {
        /// The result; `tool_result.call` is the id of the call it answers.
        tool_result: rig_core::message::ToolResult,
    },
    /// Details for one successfully completed completion request made by this agent stream.
    ///
    /// This is emitted when a provider call finishes. Usage is the provider's
    /// final usage for that completion request when available; it is not
    /// incremental per streamed token. Origin identifies that response, before
    /// outcome hooks and model-turn acceptance or retry.
    ///
    /// ```
    /// use rig_agent::agent::MultiTurnStreamItem;
    /// fn input_tokens(item: &MultiTurnStreamItem) -> Option<u64> {
    ///     match item {
    ///         MultiTurnStreamItem::CompletionCall(call) => call.usage.input_tokens,
    ///         _ => None,
    ///     }
    /// }
    /// ```
    CompletionCall(CompletionCall),
    /// The completed model turn was rejected by a hook for retry.
    ///
    /// Text and reasoning deltas emitted for this turn were provisional. A
    /// consumer should discard or visually reset output associated with `turn`.
    /// A subsequent attempt is made only if the run's total model-call budget
    /// permits it.
    ModelTurnRetried {
        /// One-based model-call index of the rejected turn.
        turn: usize,
    },
    /// The final result from the stream: the unified [`PromptResponse`] shared
    /// with the blocking surface.
    ///
    /// Terminal for the run: no retry, further turn, or tool execution follows.
    /// This item is the stream-side
    /// counterpart of the `on_run_settled` hook's success outcome. Error
    /// termination surfaces as the stream's `Err` item instead, which is
    /// equally terminal.
    FinalResponse(PromptResponse),
}

/// The one mapping from what the engine surfaces directly; tool items are
/// built only from committed history.
impl From<Surfaced> for MultiTurnStreamItem {
    fn from(surfaced: Surfaced) -> Self {
        match surfaced {
            Surfaced::Provider(item) => Self::StreamAssistantItem(item),
            Surfaced::CompletionCall(call) => Self::CompletionCall(call),
            Surfaced::ModelTurnRetried { turn } => Self::ModelTurnRetried { turn },
            Surfaced::Final(response) => Self::FinalResponse(response),
        }
    }
}

impl From<LiveTool> for MultiTurnStreamItem {
    fn from(live: LiveTool) -> Self {
        match live {
            LiveTool::Started(tool_call) => Self::ToolExecutionStarted { tool_call },
            LiveTool::Output {
                tool_result,
                index,
                count,
            } => Self::ToolResultItem {
                tool_result,
                index,
                count,
            },
        }
    }
}

impl AgentRunner {
    /// Drive the agent loop as a stream of assistant content, tool activity
    /// and, last, the [`FinalResponse`](MultiTurnStreamItem::FinalResponse).
    /// Hooks fire at every observable point, including streamed text and
    /// tool-call deltas.
    ///
    /// Like [`run`](AgentRunner::run), this is lazy: agent span creation
    /// begins only when the stream is first polled, and a stream that is
    /// dropped unpolled has done nothing. The stream is `Send` on
    /// native targets, so it can be built in synchronous code and handed to
    /// whatever polls it; it runs under the span it was built in (a caller's
    /// enabled span is adopted, otherwise a root `invoke_agent` is created),
    /// not under whichever span first polls it.
    ///
    /// ```rust,no_run
    /// # use rig_agent::{Agent, agent::StreamingResult};
    /// fn start(agent: &Agent, prompt: &str) -> StreamingResult {
    ///     // Nothing runs until whoever holds this polls it.
    ///     agent.prompt(prompt).stream()
    /// }
    /// ```
    ///
    /// Shares the drive loop, run construction, tool execution and fail-closed
    /// hook handling with the blocking [`run`](AgentRunner::run) via
    /// `drive_agent`, so the two behave identically apart from the streamed
    /// delta events.
    #[must_use = "a stream does nothing until polled"]
    pub fn stream(self) -> StreamingResult {
        // The span the stream is built under is the one it runs under, not
        // whichever span first polls it: a host may build the stream in a
        // request span and hand it to a task of its own.
        self.stream_under(tracing::Span::current())
    }

    /// Build a lazy stream under an explicitly captured ambient span.
    fn stream_under(self, ambient: tracing::Span) -> StreamingResult {
        let run_under = ambient.clone();
        Box::pin(
            AgentStream {
                state: AgentStreamState::Pending(Some((self, run_under))),
            }
            .instrument(ambient),
        )
    }
}

enum AgentStreamState {
    Pending(Option<(AgentRunner, tracing::Span)>),
    Active {
        driver: WasmBoxedStream<'static, Result<DriveItem, PromptError>>,
        projected: std::vec::IntoIter<MultiTurnStreamItem>,
    },
}

/// Concrete lazy stream replacing `stream_under`'s `async_stream` and
/// `start_stream`'s `flat_map(futures::stream::iter(...))`.
struct AgentStream {
    state: AgentStreamState,
}

impl Stream for AgentStream {
    type Item = Result<MultiTurnStreamItem, PromptError>;

    fn poll_next(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            match &mut this.state {
                AgentStreamState::Pending(pending) => {
                    let Some((runner, ambient)) = pending.take() else {
                        return std::task::Poll::Ready(None);
                    };
                    let source = StreamingTurnSource::new(
                        &runner.config.hooks,
                        runner.agent_name_or_default().to_string(),
                        runner.config.record_telemetry_content,
                    );
                    let driver = drive_agent(runner, TurnSource::Streaming(source), ambient);
                    this.state = AgentStreamState::Active {
                        driver: Box::pin(driver),
                        projected: Vec::new().into_iter(),
                    };
                }
                AgentStreamState::Active { driver, projected } => {
                    if let Some(item) = projected.next() {
                        return std::task::Poll::Ready(Some(Ok(item)));
                    }
                    match driver.as_mut().poll_next(cx) {
                        std::task::Poll::Pending => return std::task::Poll::Pending,
                        std::task::Poll::Ready(None) => return std::task::Poll::Ready(None),
                        std::task::Poll::Ready(Some(Err(err))) => {
                            return std::task::Poll::Ready(Some(Err(err)));
                        }
                        std::task::Poll::Ready(Some(Ok(DriveItem::Surfaced(item)))) => {
                            return std::task::Poll::Ready(Some(Ok(item.into())));
                        }
                        std::task::Poll::Ready(Some(Ok(DriveItem::Live(live)))) => {
                            return std::task::Poll::Ready(Some(Ok(live.into())));
                        }
                        std::task::Poll::Ready(Some(Ok(DriveItem::Projected(items)))) => {
                            *projected = items.into_iter().collect::<Vec<_>>().into_iter();
                        }
                        std::task::Poll::Ready(Some(Ok(DriveItem::Done(_)))) => {}
                    }
                }
            }
        }
    }
}

/// Capacity of the event queue behind [`AgentRunner::run_channel`]: the number
/// of [`MultiTurnStreamItem`]s the run may buffer ahead of the consumer before
/// it parks on back-pressure.
pub const RUN_EVENTS_CAPACITY: usize = 32;

/// Event feed of an agent run started with [`AgentRunner::run_channel`].
///
/// Every [`MultiTurnStreamItem`] the run would have streamed is delivered here
/// in order, ending with [`MultiTurnStreamItem::FinalResponse`]. The feed is a
/// bounded queue ([`RUN_EVENTS_CAPACITY`]): a slow consumer applies
/// back-pressure to the run instead of losing events. Poll it as a
/// [`Stream`] from async code, or drain it with the non-blocking
/// [`try_next`](RunEvents::try_next) from a synchronous tick, such as a game loop,
/// UI frame, an ECS system.
///
/// Dropping the feed does not cancel the run; it simply stops receiving events
/// and the run future still resolves with the final
/// [`PromptResponse`].
#[derive(Debug)]
pub struct RunEvents {
    receiver: mpsc::Receiver<MultiTurnStreamItem>,
}

impl RunEvents {
    /// Take the next buffered event without waiting.
    ///
    /// Returns `None` both when no event is queued yet and once the run has
    /// finished and the feed is drained; use [`is_done`](RunEvents::is_done)
    /// to tell the two apart.
    pub fn try_next(&mut self) -> Option<MultiTurnStreamItem> {
        self.receiver.try_recv().ok()
    }

    /// Whether the run has finished and every event has been taken.
    pub fn is_done(&self) -> bool {
        self.receiver.is_terminated()
    }
}

impl Stream for RunEvents {
    type Item = MultiTurnStreamItem;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.receiver.size_hint()
    }
}

impl FusedStream for RunEvents {
    fn is_terminated(&self) -> bool {
        self.receiver.is_terminated()
    }
}

impl AgentRunner {
    /// Split the run into a driving future and a [`RunEvents`] feed.
    ///
    /// The future performs the same agent loop as
    /// [`run`](AgentRunner::run) and [`stream`](AgentRunner::stream), and
    /// resolves with the final [`PromptResponse`]; the
    /// feed receives each intermediate [`MultiTurnStreamItem`] as it happens.
    /// Spawn the future on any executor and poll the feed from wherever the
    /// events are consumed; neither side assumes a runtime.
    ///
    /// The feed is bounded ([`RUN_EVENTS_CAPACITY`]); when it is full the run
    /// waits for the consumer rather than dropping events. Dropping the feed
    /// lets the run continue to completion unobserved. Like
    /// [`stream`](Self::stream), the run belongs to the span this method was
    /// called in, wherever the future is later polled.
    #[must_use = "the run does nothing until the future is driven"]
    pub fn run_channel(
        self,
    ) -> (
        impl Future<Output = Result<PromptResponse, PromptError>> + WasmCompatSend,
        RunEvents,
    ) {
        let (mut sender, receiver) = mpsc::channel(RUN_EVENTS_CAPACITY);
        // Captured here, not when the future is first polled: the doc above
        // says to spawn the future, and the run must still belong to the span
        // that split it.
        let ambient = tracing::Span::current();
        let future = async move {
            let mut stream = self.stream_under(ambient);
            let mut response = None;
            let mut forward = true;
            while let Some(item) = stream.next().await {
                let item = match item {
                    Ok(item) => item,
                    Err(err) => {
                        // Drain after the terminal error so span and lineage teardown
                        // completes instead of being dropped at the yield.
                        while stream.next().await.is_some() {}
                        return Err(err);
                    }
                };
                match item {
                    MultiTurnStreamItem::FinalResponse(done) => {
                        if forward {
                            let _ = sender
                                .send(MultiTurnStreamItem::FinalResponse(done.clone()))
                                .await;
                        }
                        response = Some(done);
                    }
                    item => {
                        if forward && sender.send(item).await.is_err() {
                            forward = false;
                        }
                    }
                }
            }
            response.ok_or_else(super::runner::no_final_response)
        };
        (future, RunEvents { receiver })
    }
}

/// Why [`stream_to_stdout`] returned no response, or why
/// [`ChatBot::run`](crate::integrations::cli_chatbot::ChatBot::run) stopped.
#[derive(Debug, thiserror::Error)]
pub enum StreamToStdoutError {
    /// The run failed.
    #[error(transparent)]
    Run(#[from] PromptError),
    /// Writing to stdout failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The stream ended without a final response.
    #[error("the stream ended without a final response")]
    Incomplete,
}

/// Print a streamed run's assistant text and reasoning to stdout and return
/// its final response.
///
/// Streaming metadata events, such as `MultiTurnStreamItem::CompletionCall`,
/// are not printed; metadata is returned on the [`PromptResponse`] via
/// accessors such as [`PromptResponse::completion_calls`]. A model-turn retry
/// prints a visible boundary because text already written to stdout cannot be
/// retracted. Fails with the run's error as soon as the stream yields it, a
/// stdout write failure, or [`StreamToStdoutError::Incomplete`] when the
/// stream ends without a final response.
pub async fn stream_to_stdout(
    stream: &mut StreamingResult,
) -> Result<PromptResponse, StreamToStdoutError> {
    stream_to(&mut std::io::stdout(), stream).await
}

/// [`stream_to_stdout`], written to `out` instead of stdout.
pub(crate) async fn stream_to(
    out: &mut impl Write,
    stream: &mut StreamingResult,
) -> Result<PromptResponse, StreamToStdoutError> {
    write!(out, "Response: ")?;
    while let Some(content) = stream.next().await {
        match content? {
            MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Text {
                text,
                ..
            })) => {
                write!(out, "{text}")?;
                out.flush()?;
            }
            MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::End {
                content: AssistantContent::Reasoning(reasoning),
                ..
            })) => {
                write!(out, "{}", reasoning.text)?;
                out.flush()?;
            }
            MultiTurnStreamItem::FinalResponse(response) => return Ok(response),
            MultiTurnStreamItem::ModelTurnRetried { turn } => {
                write!(
                    out,
                    "\n[model turn {turn} rejected; retry requested]\nResponse: "
                )?;
                out.flush()?;
            }
            _ => {}
        }
    }
    Err(StreamToStdoutError::Incomplete)
}

#[cfg(test)]
mod cut_off_tool_call_tests;
#[cfg(test)]
mod malformed_tool_args_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tool_result_item_tests;
#[cfg(test)]
mod tool_started_tests;
