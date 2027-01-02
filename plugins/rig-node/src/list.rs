//! The agents of a session as a list, from what Rig itself keeps of them.

use std::collections::HashMap;

use bevy_ecs::system::SystemParam;
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::Reasoning;
use rig_harness::rig_core::conversation::{Conversation, TurnEnd};
use rig_harness::rig_core::message::{Message, UserContent};
use rig_harness::rig_ecs::turn::BackgroundWork;
use rig_nodes::{About, AgentRow, AgentState};

use crate::rows::{is_said, kept, loses_a_call};

/// The most of a name that is sent.
const LONGEST: usize = 256;

/// How the id of an agent begins that was made from a page. It says nothing.
pub(crate) const FRESH: &str = "fresh-";

/// The start of the first thing that the person said, for an agent without a name.
fn asked(conversation: &Conversation) -> String {
    let said = (conversation.entries()).filter(|entry| is_said(entry.message, entry.author));
    let first = said.into_iter().find_map(|entry| {
        let Message::User { content } = entry.message else {
            return None;
        };
        content.iter().find_map(|part| match part {
            UserContent::Text(text) => Some(rig_memory::title_of(&text.text)),
            _ => None,
        })
    });
    let first = first.filter(|text| !text.is_empty());
    first.unwrap_or_else(|| "new agent".to_owned())
}

fn short(text: &str) -> String {
    let (text, _) = text.split_at(text.floor_char_boundary(LONGEST));
    text.to_owned()
}

/// What the status line of an agent says.
#[derive(SystemParam)]
pub(crate) struct Lines<'w, 's> {
    agents: Query<
        'w,
        's,
        (
            Option<&'static ModelChoice>,
            Option<&'static ReasoningSetting>,
            Option<&'static LastUsage>,
            Has<ContextStale>,
            Option<&'static Connection>,
        ),
    >,
    background: BackgroundWork<'w, 's>,
    /// What each did when last asked, and since when.
    clock: Local<'s, HashMap<Entity, (String, u64)>>,
}

impl Lines<'_, '_> {
    /// Whether it has no turn, and yet something it began still runs.
    pub(crate) fn behind(&self, agent: Entity, activity: &Activity) -> bool {
        matches!(activity.status, ActivityStatus::Idle) && self.background.for_agent(agent)
    }

    pub(crate) fn of(&mut self, agent: Entity, activity: &Activity) -> Option<About> {
        let (model, effort, usage, stale, connection) = self.agents.get(agent).ok()?;
        let doing = match self.behind(agent, activity) {
            true => "working in the background".to_owned(),
            false => activity.status.to_string(),
        };
        let now = now_ms();
        let begun = self
            .clock
            .entry(agent)
            .or_insert_with(|| (String::new(), now));
        if begun.0 != doing {
            *begun = (doing.clone(), now);
        }
        let effort = effort.and_then(|it| match it.0? {
            Reasoning::Off => Some("no reasoning".to_owned()),
            Reasoning::Effort(effort) => Some(effort.as_str().to_owned()),
            Reasoning::Budget { tokens } => Some(format!("{tokens} tokens")),
            _ => None,
        });
        let used = usage.filter(|_| !stale).and_then(LastUsage::context);
        let limit = connection
            .and_then(|it| it.spec.input_limit())
            .filter(|limit| *limit > 0);
        let context = (used.zip(limit))
            .and_then(|(used, limit)| u8::try_from(used * 100 / u64::from(limit)).ok());
        Some(About {
            model: model.map(|it| it.0.clone()),
            effort,
            doing,
            since: begun.1,
            context,
        })
    }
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
    if loses_a_call(conversation, start) {
        AgentState::Uncertain
    } else {
        state
    }
}

/// Whether someone's message is at the end of `conversation` that no turn took.
fn keeps(conversation: &Conversation) -> bool {
    kept(conversation).is_some_and(|from| {
        let mut entries = conversation.entries().skip(from);
        entries.any(|entry| is_said(entry.message, entry.author))
    })
}

/// The row of the agent `id`. `waits` says that it has something in its inbox that goes
/// along with its next turn, and `behind` that it works in the background.
pub(crate) fn listed(
    id: &AgentId,
    (title, name): (Option<&AgentTitle>, Option<&Name>),
    (activity, behind): (&Activity, bool),
    (conversation, waits): (&Conversation, bool),
    coming: Option<&str>,
    about: Option<About>,
) -> AgentRow {
    let title = title
        .map(|title| title.0.trim())
        .filter(|title| !title.is_empty());
    let state = match &activity.status {
        ActivityStatus::Idle if behind => AgentState::Working,
        ActivityStatus::Idle => ended(conversation),
        ActivityStatus::Asking(_) => AgentState::Asking,
        _ => AgentState::Working,
    };
    let state = coming.map_or(state, |_| AgentState::Starting);
    let mut tools = activity.tools.iter();
    let tool = tools.find(|tool| !tool.waiting && tool.held_by.is_empty());
    AgentRow {
        agent: id.0.clone(),
        title: match title {
            Some(title) => short(title),
            // Its name is that of every other one.
            None if id.0.starts_with(FRESH) => asked(conversation),
            None => short(name.map_or(&id.0, Name::as_str)),
        },
        kept: state != AgentState::Working && (waits || keeps(conversation)),
        state,
        tool: coming.or(tool.map(|tool| tool.name.as_str())).map(short),
        about,
    }
}
