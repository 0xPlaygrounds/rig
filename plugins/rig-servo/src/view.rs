//! What the page is told of the agents: the difference between what it was
//! told last and what is so now. A page that is slow is told less often,
//! never something old.

use std::hash::{DefaultHasher, Hash, Hasher};

use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::message::{Message as Said, ToolResultContent};
use rig_harness::rig_core::conversation::Conversation as Log;

use crate::wire::{self, Item, Message};

/// The most of a tool's output a page gets.
const OUTPUT: usize = 20_000;
/// The most of a call's arguments a page gets.
const ARGUMENTS: usize = 4_000;

/// What a page was told.
#[derive(Default)]
pub(crate) struct Told {
    shown: Option<String>,
    agents: Vec<wire::Agent>,
    /// The conversation's revision, and each item's hash.
    revision: Option<(Entity, u64)>,
    items: Vec<u64>,
    live: Live,
}

/// The reply being written, as far as the page has it.
#[derive(Default, PartialEq)]
struct Live {
    call: Option<Entity>,
    thought: usize,
    text: usize,
    tools: Vec<String>,
}

/// The agents as a view reads them.
#[derive(SystemParam)]
pub(crate) struct Agents<'w, 's> {
    shown: Res<'w, ShownAgent>,
    seats: Option<Res<'w, rig_harness::roster::Seats>>,
    agents: Query<
        'w,
        's,
        (
            Entity,
            &'static AgentId,
            &'static Name,
            &'static Activity,
            Option<&'static SpawnedBy>,
            Option<&'static ModelChoice>,
        ),
        With<Agent>,
    >,
    logs: Query<'w, 's, (&'static Conversation, Option<&'static ActiveTurn>)>,
    calls: Query<'w, 's, &'static Calls>,
    partials: Query<'w, 's, &'static Partial, (Without<Settled>, Without<SupersededBy>)>,
}

impl Agents<'_, '_> {
    /// The live agent with this id.
    pub(crate) fn find(&self, id: &str) -> Option<Entity> {
        let mut agents = self.agents.iter();
        agents.find(|agent| agent.1.0 == id).map(|agent| agent.0)
    }

    fn id(&self, agent: Entity) -> Option<String> {
        self.agents.get(agent).ok().map(|agent| agent.1.0.clone())
    }

    /// Adds to `out` what `told` does not say yet, and notes it there.
    pub(crate) fn news(&self, told: &mut Told, out: &mut Vec<Message>) {
        let shown = self.shown.0.and_then(|agent| self.id(agent));
        let agents = self.list();
        if shown != told.shown || agents != told.agents {
            told.shown.clone_from(&shown);
            told.agents.clone_from(&agents);
            out.push(Message::Agents {
                shown: shown.clone(),
                agents,
            });
        }
        if let (Some(agent), Some(id)) = (self.shown.0, shown)
            && let Ok((log, turn)) = self.logs.get(agent)
        {
            let revision = Some((agent, log.revision()));
            if told.revision != revision {
                told.revision = revision;
                tell_items(told, id, items(log), out);
            }
            self.tell_live(&mut told.live, turn, out);
        }
    }

    /// Every agent, each root before those below it.
    fn list(&self) -> Vec<wire::Agent> {
        let mut agents: Vec<_> = self
            .agents
            .iter()
            .map(|(entity, id, name, activity, parent, model)| {
                let above = parent.map(SpawnedBy::parent);
                let root = std::iter::successors(Some(entity), |at| {
                    self.agents.get(*at).ok()?.4.map(SpawnedBy::parent)
                });
                let root = root.last().and_then(|root| self.id(root));
                let seat = root
                    .as_ref()
                    .and_then(|root| self.seats.as_ref()?.number(&AgentId(root.clone())));
                let agent = wire::Agent {
                    id: id.0.clone(),
                    name: name.as_str().to_owned(),
                    parent: above.and_then(|above| self.id(above)),
                    model: model.map(|model| model.0.clone()),
                    status: activity.to_string(),
                    busy: activity.is_busy(),
                };
                let order = (seat.unwrap_or(usize::MAX), root, above.is_some(), entity);
                (order, agent)
            })
            .collect();
        agents.sort_by(|a, b| a.0.cmp(&b.0));
        agents.into_iter().map(|(_, agent)| agent).collect()
    }

    fn tell_live(&self, told: &mut Live, turn: Option<&ActiveTurn>, out: &mut Vec<Message>) {
        let calls = turn.and_then(|turn| self.calls.get(turn.turn()).ok());
        let written = calls
            .into_iter()
            .flat_map(Calls::iter)
            .find_map(|call| Some((call, self.partials.get(call).ok()?)));
        let Some((call, partial)) = written else {
            if *told != Live::default() {
                *told = Live::default();
                out.push(Message::Live {
                    fresh: true,
                    thought: String::new(),
                    text: String::new(),
                    tools: Vec::new(),
                });
            }
            return;
        };
        let now = Live {
            call: Some(call),
            thought: partial.reasoning.len(),
            text: partial.text.len(),
            tools: partial
                .calls
                .iter()
                .map(|call| call.call.function.name.to_string())
                .collect(),
        };
        if *told == now {
            return;
        }
        let rest = (told.call == now.call)
            .then(|| {
                let thought = partial.reasoning.get(told.thought..)?;
                Some((thought, partial.text.get(told.text..)?))
            })
            .flatten();
        let (thought, text) = rest.unwrap_or((partial.reasoning.as_str(), partial.text.as_str()));
        out.push(Message::Live {
            fresh: rest.is_none(),
            thought: thought.to_owned(),
            text: text.to_owned(),
            tools: now.tools.clone(),
        });
        *told = now;
    }
}

/// Tells of `items` from the first the page does not have.
fn tell_items(told: &mut Told, agent: String, mut items: Vec<Item>, out: &mut Vec<Message>) {
    let hashes: Vec<u64> = items
        .iter()
        .map(|item| {
            let mut hasher = DefaultHasher::new();
            item.hash(&mut hasher);
            hasher.finish()
        })
        .collect();
    let same = told.items.iter().zip(&hashes);
    let at = same.take_while(|(told, now)| told == now).count();
    if at < told.items.len() || at < hashes.len() {
        out.push(Message::Items {
            agent,
            at,
            items: items.split_off(at),
        });
    }
    told.items = hashes;
}

/// A conversation as a page shows it: each tool call holds its result.
pub(crate) fn items(log: &Log) -> Vec<Item> {
    let mut items = Vec::new();
    let mut waiting = Vec::new();
    for entry in log.entries() {
        match entry.message {
            Said::System { .. } => {}
            Said::User { content } => {
                let from = entry.author.filter(|_| !entry.is_users_own());
                let from = from.map(Author::label);
                for part in content {
                    let text = match part {
                        UserContent::Text(text) => text.text.clone(),
                        UserContent::ToolResult(result) => {
                            let at = waiting.iter().position(|(id, _)| *id == &result.call);
                            let call = at.map(|at| waiting.remove(at).1);
                            if let Some(Item::Tool { output, failed, .. }) =
                                call.and_then(|call: usize| items.get_mut(call))
                            {
                                *output = Some(cut(said(&result.content), OUTPUT));
                                *failed = result.is_error;
                            }
                            continue;
                        }
                        UserContent::Image(_) => "[image]".to_owned(),
                        _ => "[attachment]".to_owned(),
                    };
                    let from = from.clone();
                    items.push(Item::User { text, from });
                }
            }
            Said::Assistant(reply) => {
                for part in &reply.content {
                    items.push(match part {
                        AssistantContent::Text(text) if !text.text.trim().is_empty() => {
                            Item::Text {
                                text: text.text.clone(),
                            }
                        }
                        AssistantContent::Reasoning(thought) if !thought.text.trim().is_empty() => {
                            Item::Thought {
                                text: thought.text.clone(),
                            }
                        }
                        AssistantContent::ToolCall(call) => {
                            waiting.push((&call.id, items.len()));
                            Item::Tool {
                                name: call.function.name.to_string(),
                                args: cut(call.function.arguments_json(), ARGUMENTS),
                                output: None,
                                failed: false,
                            }
                        }
                        AssistantContent::Image(_) => Item::Text {
                            text: "[image]".to_owned(),
                        },
                        _ => continue,
                    });
                }
            }
        }
    }
    items
}

fn said(content: &[ToolResultContent]) -> String {
    let parts: Vec<_> = content.iter().map(|part| part.to_text("[image]")).collect();
    parts.join("\n")
}

/// `text`, or its start and how much more there was.
fn cut(mut text: String, most: usize) -> String {
    if text.len() > most {
        let end = text.floor_char_boundary(most);
        let more = text.len() - end;
        text.truncate(end);
        text.push_str(&format!("\n… {more} more bytes"));
    }
    text
}

#[cfg(test)]
mod tests;
