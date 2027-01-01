//! A single owner for an already configured Rig app. Call `tick` on wakes even
//! when no client is attached. Only dispatch requests authorized by the node.
//!
//! ```no_run
//! # fn run(mut owner: rig_nodes_session::Session) -> std::io::Result<()> {
//! owner.tick()?;
//! # Ok(()) }
//! ```

mod journal;
mod owner;
pub mod terminal;
pub use owner::{Client, Owner, channel};

use std::collections::HashMap;
use std::io;
use std::path::Path;

use journal::Journal;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::tools::ToolBinding;
use rig_nodes_transport::{Op, Reject, Reply, Request};
use uuid::Uuid;

#[derive(Resource, Default)]
struct Finished(Vec<(String, &'static str, String)>);

fn finished(
    settled: On<Add<Settled>>,
    turns: Query<(&ForAgent, &TurnOutcome)>,
    agents: Query<&AgentId>,
    mut out: ResMut<Finished>,
) {
    let Ok((agent, result)) = turns.get(settled.entity) else {
        return;
    };
    let Ok(id) = agents.get(agent.0) else { return };
    let (kind, text) = match result {
        TurnOutcome::Answered(message) => ("answer", message.final_answer().unwrap_or_default()),
        TurnOutcome::Failed(_) => ("failed", String::new()),
        TurnOutcome::Stopped(_) => ("cancelled", String::new()),
    };
    out.0.push((id.0.clone(), kind, text));
}

fn tool_finished(
    settled: On<Add<Settled>>,
    calls: Query<(&ForAgent, &ToolRequest, &Outcome)>,
    agents: Query<&AgentId>,
    mut out: ResMut<Finished>,
) {
    let Ok((agent, request, outcome)) = calls.get(settled.entity) else {
        return;
    };
    let Ok(id) = agents.get(agent.0) else { return };
    let result = outcome.tool_result();
    let text = serde_json::json!({
        "call": request.call.id.wire(), "tool": request.call.function.name.as_str(),
        "arguments_json": serde_json::Value::Object(request.call.function.arguments.clone()).to_string(),
        "status": if result.is_success() { "done" } else { "uncertain" },
        "output": result.output().render(),
    });
    out.0.push((id.0.clone(), "tool_result", text.to_string()));
}

struct Challenge {
    agent: Entity,
    ask: Ask,
    held: Entity,
    binding: ToolBinding,
    call: ToolCall,
    arguments_json: String,
    token: String,
}

/// Rights are set by the session owner, never by the requesting client.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rights {
    pub submit: bool,
    pub approve: bool,
    pub cancel: bool,
}

/// Owns one session. Receipts are independent of the connection that sent them.
pub struct Session {
    app: App,
    log: Journal,
    pending: HashMap<Entity, Challenge>,
    grants: HashMap<(String, String), (Entity, Rights)>,
}

impl Session {
    /// Attach to a started app, using a private journal path in its session directory.
    /// An exclusive lock prevents two owners. A damaged journal fails closed.
    pub fn open(mut app: App, path: &Path, node: String, session: String) -> io::Result<Self> {
        let log = Journal::open(path, node, session)?;
        app.init_resource::<Finished>()
            .add_observer(finished)
            .add_observer(tool_finished);
        app.world_mut().spawn(Answerer::default());
        Ok(Self {
            app,
            log,
            pending: HashMap::new(),
            grants: HashMap::new(),
        })
    }

    /// Set access to an agent, or revoke it. Rights are not restored from disk.
    pub fn grant(&mut self, peer: String, agent: String, rights: Option<Rights>) {
        let key = (peer, agent);
        self.grants.remove(&key);
        let Some(rights) = rights else { return };
        let world = self.app.world_mut();
        let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
        let mut matching = agents.iter(world).filter(|(_, id)| id.0 == key.1);
        if let Some((entity, _)) = matching.next()
            && matching.next().is_none()
        {
            self.grants.insert(key, (entity, rights));
        }
    }

    /// Advance the app without requiring a connected client. Stop on storage failure.
    pub fn tick(&mut self) -> io::Result<()> {
        self.app.update();
        let world = self.app.world_mut();
        for (agent, kind, text) in std::mem::take(&mut world.resource_mut::<Finished>().0) {
            if self.log.active(&agent).is_some() {
                self.log.append(&agent, None, kind, text)?;
            }
        }
        self.pending.retain(|e, _| {
            world.get::<Decision>(*e).is_some_and(|d| !d.is_decided())
                && world.get::<Outcome>(*e).is_none()
        });
        let mut registrations = world.query::<(Entity, &ToolDef)>();
        let mut questions = world.query_filtered::<(Entity, &Ask, &ForAgent, &Decision), (Without<Outcome>, Without<Settled>)>();
        for (entity, ask, agent, decision) in questions.iter(world) {
            if decision.is_decided()
                || !ask.choices.iter().any(|choice| choice.id == "allow")
                || self.pending.contains_key(&entity)
            {
                continue;
            }
            let Some(id) = world.get::<AgentId>(agent.0) else {
                continue;
            };
            if self.log.active(&id.0).is_none() {
                continue;
            }
            let Some(&HoldOf(held)) = world.get::<HoldOf>(entity) else {
                continue;
            };
            let Some(request) = world.get::<ToolRequest>(held) else {
                continue;
            };
            if request.call.function.invalid_arguments.is_some() {
                continue;
            }
            if world.get::<ForAgent>(held).is_none_or(|a| a.0 != agent.0) {
                continue;
            }
            let Some((tool, _)) = registrations
                .iter(world)
                .find(|(_, def)| def.0.name == request.call.function.name)
            else {
                continue;
            };
            let Some(binding) = ToolBinding::capture(world, held, tool) else {
                continue;
            };
            let arguments_json = serde_json::to_string(&request.call.function.arguments)?;
            let token = Uuid::new_v4().to_string();
            let text = serde_json::json!({"pending":token,"title":ask.title,"body":ask.body,
                "call": request.call.id.wire(), "tool":request.call.function.name.as_str(),
                "arguments_json":arguments_json})
            .to_string();
            self.log.append(&id.0, None, "approval", text)?;
            self.pending.insert(
                entity,
                Challenge {
                    agent: agent.0,
                    ask: ask.clone(),
                    held,
                    binding,
                    call: request.call.clone(),
                    arguments_json,
                    token,
                },
            );
        }
        Ok(())
    }

    /// Apply a request from an authenticated and authorized peer. A storage
    /// failure returns `Uncertain` and prevents further dispatch.
    pub fn request(&mut self, peer: String, request: Request) -> Reply {
        let Request { target, op } = request;
        let Some(&(agent, rights)) = self.grants.get(&(peer.clone(), target.agent.clone())) else {
            return Reply::Rejected(Reject::Denied);
        };
        let allowed = match &op {
            Op::Read { .. } => true,
            Op::Submit { .. } => rights.submit,
            Op::Approve { .. } => rights.approve,
            Op::Cancel { .. } => rights.cancel,
        };
        if !allowed {
            return Reply::Rejected(Reject::Denied);
        }
        let world = self.app.world_mut();
        // Retiring an agent and reusing its name must not transfer an existing grant.
        let mut tools = world.query::<&ToolDef>();
        let Some(access) = world.get::<ToolAccess>(agent) else {
            return Reply::Rejected(Reject::Missing);
        };
        if world
            .get::<AgentId>(agent)
            .is_none_or(|id| id.0 != target.agent)
            || world.get::<Agent>(agent).is_none()
        {
            return Reply::Rejected(Reject::Missing);
        }
        let mut plugins = Vec::new();
        if matches!(op, Op::Read { after: None }) {
            plugins.extend(
                tools
                    .iter(world)
                    .map(|t| t.0.name.as_str())
                    .filter(|name| access.allows(name))
                    .map(str::to_owned),
            );
            plugins.sort();
        }
        if let Some(reply) = self.log.check(&peer, &target, &op, plugins) {
            return reply;
        }
        let active = self.log.active(&target.agent);
        let record = |kind, text| {
            self.log
                .append(&target.agent, Some((peer, op.clone())), kind, text)
        };
        let accepted = match &op {
            Op::Read { .. } => return Reply::Rejected(Reject::Invalid),
            Op::Submit { text, .. } => {
                if text.trim().is_empty() || text.trim_start().starts_with('/') {
                    return Reply::Rejected(Reject::Invalid);
                }
                if active.is_some() || world.get::<ActiveTurn>(agent).is_some() {
                    return Reply::Rejected(Reject::Busy);
                }
                record("prompt", text.clone()).map(|seq| {
                    world.trigger(
                        Deliver::new(agent, text.clone(), DeliveryMode::Steer)
                            .literal()
                            .with_author(Author::plugin("remote-chat")),
                    );
                    seq
                })
            }
            Op::Approve { pending, .. } => {
                let Some((&entity, _)) = self.pending.iter().find(|(e, c)| {
                    c.agent == agent
                        && c.token == *pending
                        && world.get::<Ask>(**e) == Some(&c.ask)
                        && world.get::<HoldOf>(**e).is_some_and(|h| h.0 == c.held)
                        && world.get::<ToolRequest>(c.held).is_some_and(|t| {
                            t.call == c.call
                                && serde_json::to_string(&t.call.function.arguments)
                                    .is_ok_and(|text| text == c.arguments_json)
                        })
                        && world.get::<ForAgent>(c.held).is_some_and(|a| a.0 == agent)
                        && world.get::<ForAgent>(**e).is_some_and(|a| a.0 == agent)
                }) else {
                    return Reply::Rejected(Reject::Stale);
                };
                let Some(mut decision) = world.get_mut::<Decision>(entity) else {
                    return Reply::Rejected(Reject::Stale);
                };
                if active.is_none() || decision.is_decided() {
                    return Reply::Rejected(Reject::Stale);
                }
                let receipt = record("approved", pending.clone());
                if receipt.is_ok()
                    && let Some(challenge) = self.pending.remove(&entity)
                {
                    decision.decide(Decider::Person, Answer::choice("allow").outcome());
                    world.entity_mut(challenge.held).insert(challenge.binding);
                }
                receipt
            }
            Op::Cancel { turn, .. } => {
                if !active.is_some_and(|seq| seq.to_string() == *turn) {
                    return Reply::Rejected(Reject::Stale);
                }
                record("cancelling", turn.clone()).map(|seq| {
                    self.pending.retain(|_, c| c.agent != agent);
                    world.trigger(StopTurn::new(agent));
                    seq
                })
            }
        };
        match accepted {
            Ok(through) => Reply::Accepted { through },
            Err(_) => Reply::Rejected(Reject::Uncertain),
        }
    }
}

#[cfg(test)]
mod tests;
