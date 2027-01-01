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
use std::sync::mpsc::{Receiver, Sender};

use journal::Journal;
use rig_harness::prelude::*;
use rig_harness::rig_core::tool::feedback::not_finished;
use rig_harness::rig_core::tool::{ToolErrorKind, ToolOutput};
use rig_harness::rig_ecs::tools::ToolBinding;
use rig_nodes_transport::{Op, Reject, Reply, Request, Target};
use uuid::Uuid;

/// The code of a result nobody knows the truth of ([`lost`]).
const UNCERTAIN: &str = "uncertain";

/// How a tool call ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallEnd {
    Done,
    /// The tool says that it failed.
    Failed,
    /// It never ran.
    Refused,
    /// It started, and nobody knows what came of it.
    Uncertain,
}

impl CallEnd {
    /// The end of a call that `started` or not, by its `result`. A call that
    /// was cut off while it ran is uncertain too.
    pub fn of(started: bool, result: &ToolResult) -> Self {
        let code = result.error().and_then(|error| error.code());
        let cut = [
            ToolErrorKind::Cancelled,
            ToolErrorKind::Timeout,
            ToolErrorKind::Network,
        ];
        if !started {
            Self::Refused
        } else if result.is_success() {
            Self::Done
        } else if code == Some(UNCERTAIN) || cut.iter().any(|kind| result.is_error_kind(*kind)) {
            Self::Uncertain
        } else {
            Self::Failed
        }
    }
}

/// The result of a write whose answer was lost: [`CallEnd::Uncertain`], in
/// words that tell the model so.
///
/// ```
/// use rig_nodes_session::{CallEnd, lost};
/// assert_eq!(CallEnd::of(true, &lost()), CallEnd::Uncertain);
/// ```
pub fn lost() -> ToolResult {
    let why = "the result was lost, so the effect is uncertain";
    let text = not_finished(why, true, &Touches::Independent);
    ToolResult::failed(
        ToolExecutionError::new(ToolErrorKind::Other, text.clone())
            .with_code(UNCERTAIN)
            .with_model_output(ToolOutput::text(text)),
    )
}

/// Has the model read that the effect of a call is uncertain when it is, also
/// when the kernel or the tool only says that the call was cut off.
fn say_uncertain(
    answered: On<Add<Outcome>>,
    mut calls: Query<(&mut Outcome, Has<Started>), (With<ToolRequest>, With<Run>)>,
) {
    let Ok((mut outcome, started)) = calls.get_mut(answered.entity) else {
        return;
    };
    let result = outcome.tool_result();
    let text = result.output().render();
    if CallEnd::of(started, &result) != CallEnd::Uncertain || text.contains(UNCERTAIN) {
        return;
    }
    if let Some(answer) = outcome.review() {
        let text = format!("{text} The effect is uncertain; check before running it again.");
        *answer = result.with_output(ToolOutput::text(text)).into();
    }
}

/// The id the journal names a call by. Provider ids can repeat.
#[derive(Component, Clone)]
struct Run(String);

/// On a call whose start is in the journal.
#[derive(Component)]
struct Recorded;

/// The hold on a call until its start is in the journal.
#[derive(Component)]
struct Recording;

/// Holds each call of a journaled turn that every gate let through.
fn hold_unrecorded(
    calls: Query<(Entity, &CallOf, &Decision), (ReadyToStart, ToolCalls, Without<Recorded>)>,
    turns: Query<(), With<Prompt>>,
    mut commands: Commands,
) {
    for (call, of, decision) in &calls {
        if !decision.is_decided() && turns.contains(of.0) {
            commands.spawn((Recording, HoldOf(call)));
        }
    }
}

/// Puts the start of `call` in the journal. Whether its hold can go.
fn record_start(world: &mut World, log: &mut Journal, call: Entity) -> io::Result<bool> {
    let over = world.get::<Outcome>(call).is_some()
        || world.get::<Settled>(call).is_some()
        || world.get::<Decision>(call).is_none_or(|d| d.is_decided());
    if over {
        return Ok(true);
    }
    let turn = world.get::<CallOf>(call).map(|of| of.0);
    let prompt = turn.and_then(|turn| world.get::<Prompt>(turn)).copied();
    let Some(prompt) = prompt else {
        return Ok(false);
    };
    if world
        .get::<ForAgent>(call)
        .is_none_or(|agent| agent.0 != prompt.agent)
    {
        if let Some(mut decision) = world.get_mut::<Decision>(call) {
            let why = "The call is not its turn's agent's any more.";
            decision.decide(Decider::plugin("nodes"), Resolution::refused(why));
        }
        return Ok(true);
    }
    let (Some(id), Some(request)) = (
        world.get::<AgentId>(prompt.agent),
        world.get::<ToolRequest>(call),
    ) else {
        return Ok(false);
    };
    if log.active(&id.0) != Some(prompt.seq) {
        return Ok(false);
    }
    let run = world.get::<Run>(call).cloned();
    let run = run.unwrap_or_else(|| Run(Uuid::new_v4().to_string()));
    let text = serde_json::json!({
        "run": run.0, "call": request.call.id.wire(),
        "tool": request.call.function.name.as_str(),
        "arguments_json": serde_json::to_string(&request.call.function.arguments)?,
    });
    log.append(&id.0, None, "started", text.to_string())?;
    world.entity_mut(call).insert((run, Recorded));
    Ok(true)
}

#[derive(Resource, Default)]
struct Finished(Vec<(String, u64, &'static str, String)>);

#[derive(Component, Clone, Copy)]
struct Prompt {
    agent: Entity,
    seq: u64,
}

fn delivered(
    event: On<Add<DeliveredIn>>,
    messages: Query<(&Prompt, &ForAgent, &DeliveredIn)>,
    mut commands: Commands,
) {
    if let Ok((prompt, agent, delivered)) = messages.get(event.entity)
        && prompt.agent == agent.0
    {
        commands.entity(delivered.0).try_insert(*prompt);
    }
}

fn undelivered(
    event: On<Add<Settled>>,
    messages: Query<&Prompt, (With<Incoming>, Without<DeliveredIn>)>,
    agents: Query<&AgentId>,
    mut out: ResMut<Finished>,
) {
    if let Ok(prompt) = messages.get(event.entity)
        && let Ok(id) = agents.get(prompt.agent)
    {
        out.0.push((
            id.0.clone(),
            prompt.seq,
            "failed",
            "Message did not reach a turn".into(),
        ));
    }
}

fn finished(
    settled: On<Add<Settled>>,
    turns: Query<(&ForAgent, &TurnOutcome, &Prompt)>,
    agents: Query<&AgentId>,
    mut out: ResMut<Finished>,
) {
    let Ok((agent, result, prompt)) = turns.get(settled.entity) else {
        return;
    };
    let Ok(id) = agents.get(agent.0) else { return };
    if prompt.agent != agent.0 {
        return;
    }
    let (kind, text) = match result {
        TurnOutcome::Answered(message) => ("answer", message.final_answer().unwrap_or_default()),
        TurnOutcome::Failed(_) => ("failed", String::new()),
        TurnOutcome::Stopped(_) => ("cancelled", String::new()),
    };
    out.0.push((id.0.clone(), prompt.seq, kind, text));
}

fn tool_finished(
    settled: On<Add<Settled>>,
    calls: Query<(
        &ForAgent,
        &ToolRequest,
        &Outcome,
        &CallOf,
        Has<Started>,
        Option<&Run>,
    )>,
    turns: Query<&Prompt>,
    agents: Query<&AgentId>,
    mut out: ResMut<Finished>,
) {
    let Ok((agent, request, outcome, of, started, run)) = calls.get(settled.entity) else {
        return;
    };
    let Ok(id) = agents.get(agent.0) else { return };
    let Ok(prompt) = turns.get(of.0) else { return };
    if prompt.agent != agent.0 {
        return;
    }
    let result = outcome.tool_result();
    let text = serde_json::json!({
        "call": request.call.id.wire(), "tool": request.call.function.name.as_str(),
        "arguments_json": serde_json::Value::Object(request.call.function.arguments.clone()).to_string(),
        "run": run.map(|run| &run.0),
        "status": CallEnd::of(started, &result),
        "output": result.output().render(),
    });
    out.0
        .push((id.0.clone(), prompt.seq, "tool_result", text.to_string()));
}

struct Challenge {
    agent: Entity,
    ask: Ask,
    held: Entity,
    turn: Entity,
    seq: u64,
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

/// The frames the kernel gets to stop a restored turn.
const RESTORE_FRAMES: usize = 64;

/// Tells the model of agent `id`, with its next input, that its turn was cut
/// short. It starts nothing.
fn tell_interrupted(world: &mut World, id: &str, tools: &[String]) {
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let agent = agents.iter(world).find(|(_, agent)| agent.0 == id);
    let Some((agent, _)) = agent else { return };
    let ran = match tools {
        [] => "No tool call was running.".to_owned(),
        tools => format!(
            "Of these tool calls the effect is uncertain: {}. Each may have partly run; check \
             before running it again.",
            tools.join(", ")
        ),
    };
    let text = format!("The session restarted and your last turn ended there. {ran}");
    world.spawn((
        Incoming::new(text, DeliveryMode::Inform)
            .literal()
            .with_author(Author::plugin("remote-chat")),
        ForAgent(agent),
    ));
}

/// What the supervisor has the session do, between two frames.
pub type Order = Box<dyn FnOnce(&mut Session) + Send>;

/// Gives a running session orders. Reads may be answered without the session,
/// so an order alone would wait for the next message to take effect.
#[derive(Clone)]
pub struct Supervisor {
    orders: Sender<Order>,
    client: Client,
}

impl Supervisor {
    /// Of the session that `client` reaches, by its [`Session::orders`]. It
    /// keeps the session running, as the client does.
    pub fn new(orders: Sender<Order>, client: Client) -> Self {
        Self { orders, client }
    }

    /// Has the session do `order`. Once this returns, every read sees what it
    /// changed. Needs a Tokio runtime with its clock.
    ///
    /// # Errors
    ///
    /// When the session ended. The order may have been done.
    pub async fn order(&self, order: Order) -> io::Result<()> {
        let ended = || io::Error::other("the session ended");
        self.orders.send(order).map_err(|_| ended())?;
        loop {
            // Of nobody, so it is refused, by the session itself.
            let nobody = Target {
                node: String::new(),
                session: String::new(),
                agent: String::new(),
            };
            let op = Op::Submit {
                id: String::new(),
                text: String::new(),
            };
            let wake = Request { target: nobody, op };
            match self.client.request(String::new(), wake).await {
                Reply::Rejected(Reject::Denied) => return Ok(()),
                Reply::Rejected(Reject::Busy) => {
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
                _ => return Err(ended()),
            }
        }
    }
}

/// Owns one session. Receipts are independent of the connection that sent them.
pub struct Session {
    app: App,
    log: Journal,
    pending: HashMap<Entity, Challenge>,
    grants: HashMap<(String, String), (Entity, Rights)>,
    orders: (Sender<Order>, Receiver<Order>),
}

impl Session {
    /// Where a [`Supervisor`] puts its orders.
    pub fn orders(&self) -> Sender<Order> {
        self.orders.0.clone()
    }

    /// The app's world, such as to start another agent.
    pub fn world_mut(&mut self) -> &mut World {
        self.app.world_mut()
    }

    fn take_orders(&mut self) {
        while let Ok(order) = self.orders.1.try_recv() {
            order(self);
        }
    }

    /// Attach to a started app, using a private journal path in its session directory.
    /// An exclusive lock prevents two owners. A journal cut off in its last
    /// record is repaired, and each conversation says so. Any other damage
    /// fails closed.
    pub fn open(mut app: App, path: &Path, node: String, session: String) -> io::Result<Self> {
        let mut log = Journal::open(path, node, session)?;
        app.init_resource::<Finished>()
            .add_observer(delivered)
            .add_observer(undelivered)
            .add_observer(finished)
            .add_observer(say_uncertain)
            .add_observer(tool_finished)
            .add_systems(
                AgentPass,
                hold_unrecorded
                    .after(GateSystems::Fallback)
                    .before(Stage::Start),
            );
        app.world_mut().spawn(Answerer::default());
        // The kernel stops the turns a crash left, without running anything.
        for _ in 0..RESTORE_FRAMES {
            let mut turns = app.world_mut().query::<&ActiveTurn>();
            if turns.iter(app.world()).next().is_none() {
                break;
            }
            app.update();
        }
        if log.dropped {
            let mut agents = app.world_mut().query_filtered::<&AgentId, With<Agent>>();
            for id in agents.iter(app.world()) {
                log.append(&id.0, None, "repaired", String::new())?;
            }
        }
        for (id, tools) in std::mem::take(&mut log.interrupted) {
            tell_interrupted(app.world_mut(), &id, &tools);
        }
        Ok(Self {
            app,
            log,
            pending: HashMap::new(),
            grants: HashMap::new(),
            orders: std::sync::mpsc::channel(),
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
        for (agent, seq, kind, text) in std::mem::take(&mut world.resource_mut::<Finished>().0) {
            if self.log.active(&agent) == Some(seq) {
                self.log.append(&agent, None, kind, text)?;
            }
        }
        self.pending.retain(|e, _| {
            world.get::<Decision>(*e).is_some_and(|d| !d.is_decided())
                && world.get::<Outcome>(*e).is_none()
        });
        let mut holds = world.query_filtered::<(Entity, &HoldOf), With<Recording>>();
        let holds: Vec<_> = holds.iter(world).map(|(hold, of)| (hold, of.0)).collect();
        for (hold, call) in holds {
            if record_start(world, &mut self.log, call)? {
                world.despawn(hold);
            }
        }
        let mut asked = Vec::new();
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
            let Some(seq) = self.log.active(&id.0) else {
                continue;
            };
            let Some(&HoldOf(held)) = world.get::<HoldOf>(entity) else {
                continue;
            };
            let Some(of) = world.get::<CallOf>(held) else {
                continue;
            };
            if world.get::<ForAgent>(held).is_none_or(|a| a.0 != agent.0)
                || world
                    .get::<Prompt>(of.0)
                    .is_none_or(|p| p.agent != agent.0 || seq != p.seq)
            {
                continue;
            }
            let Some(request) = world.get::<ToolRequest>(held) else {
                continue;
            };
            if request.call.function.invalid_arguments.is_some() {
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
            asked.push((held, Run(token.clone())));
            self.pending.insert(
                entity,
                Challenge {
                    agent: agent.0,
                    ask: ask.clone(),
                    held,
                    turn: of.0,
                    seq,
                    binding,
                    call: request.call.clone(),
                    arguments_json,
                    token,
                },
            );
        }
        for (held, run) in asked {
            world.entity_mut(held).insert(run);
        }
        Ok(())
    }

    /// Apply a request from an authenticated and authorized peer. A storage
    /// failure returns `Uncertain` and prevents further dispatch.
    pub fn request(&mut self, peer: String, request: Request) -> Reply {
        self.take_orders();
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
                    world.spawn((
                        Incoming::new(text.clone(), DeliveryMode::Steer)
                            .literal()
                            .with_author(Author::plugin("remote-chat")),
                        ForAgent(agent),
                        Prompt { agent, seq },
                    ));
                    seq
                })
            }
            Op::Approve { pending, .. } => {
                let Some((&entity, _)) = self.pending.iter().find(|(e, c)| {
                    c.agent == agent
                        && c.token == *pending
                        && active == Some(c.seq)
                        && world.get::<CallOf>(c.held).is_some_and(|of| of.0 == c.turn)
                        && world
                            .get::<Prompt>(c.turn)
                            .is_some_and(|p| p.agent == agent && p.seq == c.seq)
                        && world.get::<Outcome>(c.held).is_none()
                        && world
                            .get::<Decision>(c.held)
                            .is_some_and(|decision| !decision.is_decided())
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
                let current = world
                    .get::<ActiveTurn>(agent)
                    .and_then(|live| world.get::<Prompt>(live.turn()));
                if !current.is_some_and(|p| {
                    p.agent == agent && Some(p.seq) == active && p.seq.to_string() == *turn
                }) {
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
