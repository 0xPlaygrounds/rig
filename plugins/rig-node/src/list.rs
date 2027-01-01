//! The agents of a session as a list, from what Rig itself keeps of them.

use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::{Conversation, TurnEnd};
use rig_harness::rig_core::message::Message;
use rig_nodes::{AgentRow, AgentState, CallStatus};

use crate::rows::{result_text, status};

/// The most of a name that is sent.
const LONGEST: usize = 256;

fn short(text: &str) -> String {
    let (text, _) = text.split_at(text.floor_char_boundary(LONGEST));
    text.to_owned()
}

/// How the last turn of `conversation` ended.
fn ended(conversation: &Conversation) -> AgentState {
    let Some((_, turn)) = conversation.turns().next_back() else {
        return AgentState::Idle;
    };
    let state = match turn.end {
        Some(TurnEnd::Answered { .. }) => return AgentState::Done,
        Some(TurnEnd::Failed { .. }) => AgentState::Failed,
        Some(TurnEnd::Stopped { .. }) => AgentState::Stopped,
        None => return AgentState::Uncertain,
    };
    let entries = conversation
        .entries()
        .skip(conversation.start_of(turn.start));
    let mut results = entries
        .map(|entry| entry.message)
        .flat_map(Message::results);
    let lost = results
        .any(|result| status(result.is_error, &result_text(result)) == CallStatus::Uncertain);
    if lost { AgentState::Uncertain } else { state }
}

/// The row of the agent `id`.
pub(crate) fn listed(
    id: &AgentId,
    (title, name): (Option<&AgentTitle>, Option<&Name>),
    activity: &Activity,
    conversation: &Conversation,
) -> AgentRow {
    let title = title
        .map(|title| title.0.trim())
        .filter(|title| !title.is_empty());
    let state = match &activity.status {
        ActivityStatus::Idle => ended(conversation),
        ActivityStatus::Asking(_) => AgentState::Asking,
        _ => AgentState::Working,
    };
    let mut tools = activity.tools.iter();
    let tool = tools.find(|tool| !tool.waiting && tool.held_by.is_empty());
    AgentRow {
        agent: id.0.clone(),
        title: short(title.or(name.map(Name::as_str)).unwrap_or(&id.0)),
        state,
        tool: tool.map(|tool| short(&tool.name)),
    }
}
