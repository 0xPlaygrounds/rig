//! Notices have slots in the transcript but are never messages to the model.
use super::*;
use rig_harness::rig_core::message::Message;
use rig_harness::rig_ecs::agent::NoticeLevel;

const FILE: &str = "node/notices.json";

#[derive(Resource, Default, Serialize, Deserialize)]
pub(crate) struct Notices {
    next: u64,
    shown: VecDeque<Placed>,
}

#[derive(Serialize, Deserialize)]
struct Placed {
    id: u64,
    agent: Option<AgentId>,
    after: Vec<(AgentId, (MessageId, usize))>,
    level: NoticeLevel,
    text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Line {
    pub id: String,
    pub after: Option<(MessageId, usize)>,
    pub by: String,
    pub text: String,
}

impl Notices {
    pub(crate) fn lines(&self, agent: &AgentId) -> Vec<Line> {
        self.shown
            .iter()
            .filter(|n| n.agent.as_ref().is_none_or(|a| a == agent))
            .map(|n| {
                let scope = if n.agent.is_some() {
                    "agent"
                } else {
                    "session"
                };
                let level = match n.level {
                    NoticeLevel::Warn => "warning",
                    NoticeLevel::Error => "error",
                    NoticeLevel::Info => "notice",
                };
                Line {
                    id: format!("notice {}", n.id),
                    after: n.after.iter().find(|(a, _)| a == agent).map(|(_, id)| *id),
                    by: format!("{scope} {level}"),
                    text: n.text.clone(),
                }
            })
            .collect()
    }
}

pub(super) fn install(app: &mut App) {
    app.init_resource::<Notices>()
        .add_systems(Startup, load)
        .add_systems(Persist, (collect, keep).chain().after(WriteLogs));
}

fn load(data: Res<PluginData>, mut kept: ResMut<Notices>) {
    if let Ok(bytes) = data.session.read_file(FILE) {
        if let Ok(notices) = serde_json::from_slice(&bytes) {
            *kept = notices;
        }
        data.session.remove_file(FILE).ok();
    }
}

fn keep(data: Res<PluginData>, reason: Option<Res<ExitReason>>, kept: Res<Notices>) {
    if reason.as_deref() == Some(&ExitReason::Reload)
        && !kept.shown.is_empty()
        && let Ok(bytes) = serde_json::to_vec(&*kept)
        && let Err(error) = data.session.write_file(FILE, &bytes)
    {
        eprintln!("Cannot save session notices: {error}");
    }
}

fn collect(
    mut messages: MessageReader<Notice>,
    agents: Query<(&AgentId, &Conversation)>,
    mut kept: ResMut<Notices>,
) {
    if messages.is_empty() {
        return;
    }
    for note in messages.read() {
        let Ok(agent) = note
            .agent
            .map(|e| agents.get(e).map(|(a, _)| a.clone()))
            .transpose()
        else {
            continue;
        };
        let after = agents
            .iter()
            .filter(|(a, _)| agent.as_ref().is_none_or(|id| id == *a))
            .filter_map(|(a, c)| {
                let last = c.entries().next_back()?;
                let items = match last.message {
                    Message::User { content } => content.len(),
                    Message::Assistant(reply) => reply.content.len(),
                    Message::System { .. } => 0,
                };
                Some((a.clone(), (last.id, items)))
            })
            .collect();
        let id = kept.next;
        kept.next += 1;
        kept.shown.push_back(Placed {
            id,
            agent,
            after,
            level: note.level,
            text: note.text.clone(),
        });
        if kept.shown.len() > 200 {
            kept.shown.pop_front();
        }
    }
}
