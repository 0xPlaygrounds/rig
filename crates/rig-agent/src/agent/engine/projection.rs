//! The engine's tool stream items, built only here from committed history.

use super::ExecutionArgs;
use crate::agent::MultiTurnStreamItem;
use crate::run::{CommittedItem, project};
use rig_core::message::{CallId, Message, ToolCall, ToolFunction};
use std::sync::Arc;

/// Only this module can announce a commit.
pub(crate) struct ProjectedItem(MultiTurnStreamItem);

impl From<ProjectedItem> for MultiTurnStreamItem {
    fn from(item: ProjectedItem) -> Self {
        item.0
    }
}

/// Original positions count previously answered calls too. IDs may repeat.
#[derive(Default)]
pub(crate) struct Executions {
    pub(super) slots: usize,
    pub(super) ran: Vec<(usize, Arc<ToolCall>, ExecutionArgs)>,
}

/// Where a batch does not line up with its committed results.
#[derive(Debug, thiserror::Error)]
pub(super) enum Misaligned {
    /// The result of a call that has no slot, or that did not run there.
    #[error("{0}")]
    Result(CallId),
    #[error("a slot with no result")]
    Slot,
}

/// Check both surfaces before exposing the first event. Only a stream
/// pulls events, consuming a proposal when it reports its execution.
pub(super) fn committed_stream_items(
    committed: &[Arc<Message>],
    Executions { slots, ran }: Executions,
) -> Result<impl Iterator<Item = ProjectedItem> + '_, Misaligned> {
    use MultiTurnStreamItem::{ToolCall, ToolExecutionCommitted, ToolResult};
    if slots != 0 || !ran.is_empty() {
        let mut executions = ran.iter().peekable();
        let mut n = 0;
        for result in committed.iter().flat_map(|m| m.results()) {
            if n == slots
                || executions
                    .next_if(|(i, ..)| *i == n)
                    .is_some_and(|(_, call, _)| call.id != result.call)
            {
                return Err(Misaligned::Result(result.call.clone()));
            }
            n += 1;
        }
        if n != slots || executions.next().is_some() {
            return Err(Misaligned::Slot);
        }
    }
    let mut executions = ran.into_iter().peekable();
    let mut items = project(committed).peekable();
    let mut n = 0;
    Ok(std::iter::from_fn(move || {
        if matches!(items.peek(), Some(CommittedItem::ToolResult(_)))
            && let Some((_, call, args)) = executions.next_if(|(i, ..)| *i == n)
        {
            let mut tool_call = Arc::unwrap_or_clone(call);
            // A native item can still contain the original arguments, even when stale.
            if args.rewritten {
                tool_call.native = None;
            }
            tool_call.function = ToolFunction::parse(tool_call.function.name, &args.text);
            return Some(ProjectedItem(ToolExecutionCommitted { tool_call }));
        }
        Some(ProjectedItem(match items.next()? {
            CommittedItem::ToolCall(call) => ToolCall {
                tool_call: call.clone(),
            },
            CommittedItem::ToolResult(result) => {
                n += 1;
                ToolResult {
                    tool_result: result.clone(),
                }
            }
        }))
    }))
}

#[cfg(test)]
mod tests;
