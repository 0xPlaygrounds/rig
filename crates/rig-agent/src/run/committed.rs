//! The one pure projection of a run's committed tool calls and results that
//! the engine and a foreign host both stream.

use std::sync::Arc;

use rig_core::completion::Message;
use rig_core::message::{AssistantContent, ToolCall, ToolResult, UserContent};

/// A tool call or result committed to a run's history, in commit order.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CommittedItem<'a> {
    /// An assistant tool call.
    ToolCall(&'a ToolCall),
    /// A user tool result answering a call.
    ToolResult(&'a ToolResult),
}

/// Every tool call and tool result in `committed`, in message order; all
/// other content yields nothing.
///
/// Pure and sans-IO. A driver keeps a cursor, starting at
/// [`AgentRun::projection_start`](super::AgentRun::projection_start), and
/// after each protocol call projects the messages past it and moves it to the
/// end. Outside a pending
/// [`CallTools`](super::AgentRunStep::CallTools) batch every projected call
/// has a projected result: a final output-tool turn is committed without its
/// call, and an output reprompt commits the call with its feedback result.
///
/// ```
/// use rig_agent::run::{AgentRun, CommittedItem, project};
/// let run = AgentRun::new("hi");
/// let cursor = run.projection_start(); // then drive one protocol call
/// for item in project(&run.messages()[cursor..]) {
///     if let CommittedItem::ToolResult(result) = item {
///         println!("result for {}", result.call);
///     }
/// }
/// ```
pub fn project(committed: &[Arc<Message>]) -> impl Iterator<Item = CommittedItem<'_>> {
    committed.iter().flat_map(|message| {
        let (calls, results): (&[AssistantContent], &[UserContent]) = match &**message {
            Message::Assistant(assistant) => (&assistant.content, &[]),
            Message::User { content } => (&[], content),
            Message::System { .. } => (&[], &[]),
        };
        let calls = calls
            .iter()
            .filter_map(AssistantContent::as_tool_call)
            .map(CommittedItem::ToolCall);
        let results = results.iter().filter_map(UserContent::as_tool_result);
        calls.chain(results.map(CommittedItem::ToolResult))
    })
}

#[cfg(test)]
mod tests;
