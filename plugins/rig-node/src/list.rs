//! The agents of a session as a list, from what Rig itself keeps of them.

use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::{Conversation, TurnEnd};
use rig_nodes::{AgentRow, AgentState};

use crate::rows::{Ended, is_said, kept, published};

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
    let start = conversation.start_of(turn.start);
    let entries = conversation.entries().skip(start);
    let next = conversation.entries().skip(start + 1);
    let lost = entries.zip(next).any(|(reply, next)| {
        let facts = published(reply.id, reply.message, next.facts);
        let mut ends = facts.into_iter().flatten().map(Ended::of);
        ends.any(|end| end == Some(Ended::Uncertain))
    });
    if lost { AgentState::Uncertain } else { state }
}

/// Whether someone's message is at the end of `conversation` that no turn took.
fn keeps(conversation: &Conversation) -> bool {
    kept(conversation).is_some_and(|from| {
        let mut entries = conversation.entries().skip(from);
        entries.any(|entry| is_said(entry.message, entry.author))
    })
}

/// The row of the agent `id`.
pub(crate) fn listed(
    id: &AgentId,
    (title, name): (Option<&AgentTitle>, Option<&Name>),
    activity: &Activity,
    conversation: &Conversation,
    coming: Option<&str>,
) -> AgentRow {
    let title = title
        .map(|title| title.0.trim())
        .filter(|title| !title.is_empty());
    let state = match &activity.status {
        ActivityStatus::Idle => ended(conversation),
        ActivityStatus::Asking(_) => AgentState::Asking,
        _ => AgentState::Working,
    };
    let state = coming.map_or(state, |_| AgentState::Starting);
    let mut tools = activity.tools.iter();
    let tool = tools.find(|tool| !tool.waiting && tool.held_by.is_empty());
    AgentRow {
        agent: id.0.clone(),
        title: short(title.or(name.map(Name::as_str)).unwrap_or(&id.0)),
        kept: state != AgentState::Working && keeps(conversation),
        state,
        tool: coming.or(tool.map(|tool| tool.name.as_str())).map(short),
    }
}
