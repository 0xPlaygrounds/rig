//! The tool calls of one assistant turn and the answers fed for them.

use std::sync::Arc;

use rig_core::message::{Message, ToolCall, UserContent};
use rig_core::tool::feedback::{output_limit_feedback, tool_result_message};
use serde::{Deserialize, Serialize};

use super::TurnState;
use super::calls::{ExecCall, MalformedCall, PendingToolCall, Ticket};

/// What one tool call of the current batch requires, decided at batch creation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) enum ToolSlot {
    /// The driver executes the call.
    Execute(Arc<ToolCall>),
    /// The call's arguments are not a JSON object; it is answered, never run.
    Malformed(Arc<ToolCall>),
    /// The call's result content is settled.
    Answered(UserContent),
}

/// One assistant turn's tool calls, each answered once its result is settled.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ToolBatch {
    pub(super) slots: Vec<ToolSlot>,
}

impl ToolBatch {
    /// A synthetic answer takes precedence over truncation, and truncation
    /// over malformed arguments. Only unanswered calls need a second owner.
    pub(super) fn for_turn(turn: &mut TurnState) -> Self {
        let slots = turn
            .items
            .iter()
            .enumerate()
            .filter_map(|(at, item)| {
                let call = item.as_tool_call()?;
                let function = &call.function;
                Some(match turn.skipped.remove(&at) {
                    Some(answer) => ToolSlot::Answered(answer),
                    None if turn.cut_off.contains(&at) => {
                        let name = &function.name;
                        let why = output_limit_feedback(name.as_str(), &function.raw_arguments());
                        ToolSlot::Answered(tool_result_message(call.id.clone(), name.clone(), why))
                    }
                    None if function.invalid_arguments.is_some() => {
                        ToolSlot::Malformed(Arc::new(call.clone()))
                    }
                    None => ToolSlot::Execute(Arc::new(call.clone())),
                })
            })
            .collect();
        Self { slots }
    }

    /// The calls of turn `turn`'s batch a driver must still answer, in call order.
    pub(super) fn pending(&self, turn: usize) -> Vec<PendingToolCall> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                let ticket = |call| Ticket {
                    turn,
                    index,
                    tool_call: Arc::clone(call),
                };
                Some(match slot {
                    ToolSlot::Execute(call) => PendingToolCall::Execute(ExecCall(ticket(call))),
                    ToolSlot::Malformed(call) => {
                        PendingToolCall::Malformed(MalformedCall(ticket(call)))
                    }
                    ToolSlot::Answered(_) => return None,
                })
            })
            .collect()
    }

    pub(super) fn complete(&self) -> bool {
        self.slots
            .iter()
            .all(|slot| matches!(slot, ToolSlot::Answered(_)))
    }

    /// Preview an interruption without consuming the batch.
    pub(super) fn close(&self) -> Message {
        Message::User {
            content: self.slots.iter().map(ToolSlot::closed).collect(),
        }
    }

    /// Move settled results into history once the batch ends.
    pub(super) fn take_results(&mut self) -> Message {
        let content = self
            .slots
            .drain(..)
            .map(|slot| match slot {
                ToolSlot::Answered(content) => content,
                pending => pending.closed(),
            })
            .collect();
        Message::User { content }
    }
}

impl ToolSlot {
    /// An interrupted slot gets the same error as
    /// [`close_pending`](rig_core::conversation::pairing::close_pending).
    fn closed(&self) -> UserContent {
        match self {
            Self::Answered(content) => content.clone(),
            Self::Execute(call) | Self::Malformed(call) => tool_result_message(
                call.id.clone(),
                call.function.name.clone(),
                rig_core::conversation::pairing::NO_RESULT_PROVIDED.to_owned(),
            ),
        }
    }
}
