//! Driving the agents from async code. [`AgentCaller`] is a cloneable resource
//! every [`AgentPlugin`](crate::AgentPlugin) app has from `PreStartup` on: a
//! code mode keeps a clone and spawns agents, sends them requests, awaits
//! their replies and calls their tools. Each call is a job sent into the
//! world, which runs it in the next frame (the call asks for one through
//! [`Wake`]) and answers on a oneshot channel, so awaiting one never blocks
//! the app's loop, in a browser too. Tool calls made through it are tool
//! call effects ([`ToolRequest`]), like the model's own: gated, started and
//! recorded the same way. Made for a call ([`AgentCaller::within`]), they are
//! that call's children (`ChildOf`): they end with it, so an interrupt that
//! ends the call ends a tool call it held too, and whatever held it.
//!
//! Each request it sends has a receipt, an entity that holds the reply
//! until it is read, [`RequestOf`] the call it was sent for and
//! [`ForAgent`] the agent it went to, so it goes when either goes.
//!
//! ```no_run
//! use rig_ecs::caller::AgentCaller;
//! use rig_ecs::prelude::*;
//!
//! fn start(caller: Res<AgentCaller>, agents: Query<&AgentId>) {
//!     let caller = caller.clone();
//!     let Some(agent) = agents.iter().next().cloned() else {
//!         return;
//!     };
//!     let _read = async move {
//!         caller
//!             .call_tool(agent, "read", serde_json::json!({ "path": "README.md" }))
//!             .await
//!     };
//! }
//! ```

use async_channel::{Receiver, Sender};
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use futures::channel::oneshot;
use rig_core::conversation::{Author, RequestId};
use rig_core::message::{ToolCall, ToolFunction, ToolName};
use rig_core::tool::ToolResult;

use crate::agent::{Agent, AgentId, TurnOutcome};
use crate::inbox::{Deliver, DeliveryMode};
use crate::requests::RequestOf;
use crate::spawn::{AgentSpec, Origin, SpawnRefused, spawn};
use crate::stage::{
    AgentLoop, AgentWork, Effect, ForAgent, Outcome, Settled, despawn_open_children,
    follow_successor,
};
use crate::tasks::{PollTasks, Wake};
use crate::tools::{NoProgramTools, ToolRequest};

/// Adds the [`AgentCaller`] resource and the jobs, replies and tool calls
/// behind it. [`AgentPlugin`](crate::AgentPlugin) calls this.
pub(crate) fn build(app: &mut App) {
    app.init_resource::<Jobs>()
        .add_systems(PreStartup, insert_caller)
        .add_systems(Update, run_jobs.before(PollTasks).before(AgentLoop))
        .add_observer(end_replies)
        .add_observer(answer_call)
        .add_observer(follow_successor::<CallerCall>)
        .add_observer(despawn_open_children::<CallerCall>);
}

/// Why an [`AgentCaller`] call failed. A tool that refuses or fails is not an
/// error here: it answers with an error [`ToolResult`], and an agent's
/// failed or stopped turn is its [`TurnOutcome`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CallerError {
    /// The app stopped, or dropped the job, before it answered.
    #[error("the app stopped before it answered")]
    Closed,
    /// The call the handle works for ([`AgentCaller::within`]) ended first.
    #[error("the call it was made for ended")]
    CallEnded,
    /// No agent has this id.
    #[error("no agent has the id `{}`", .0.0)]
    AgentNotFound(AgentId),
    /// The message to send is empty or only whitespace.
    #[error("the message is empty")]
    EmptyMessage,
    /// No receipt holds this request: it was never sent, its reply was
    /// already read, or the call it was sent for ended.
    #[error("no request `{}` was sent", .0.0)]
    RequestNotFound(RequestId),
    /// The agent was not spawned.
    #[error(transparent)]
    Spawn(#[from] SpawnRefused),
    /// The tool name cannot name a tool, the reason given.
    #[error("invalid tool name: {0}")]
    InvalidToolName(String),
}

/// A job the world runs for an [`AgentCaller`] call.
type Job = Box<dyn FnOnce(&mut World) + Send>;

/// Where a call's answer goes: its value, or why it failed.
type Answer<T> = oneshot::Sender<Result<T, CallerError>>;

/// A handle that drives the agents from async code. Clone it out of the
/// world; every call is answered in a later frame, so awaiting one never
/// blocks the app's loop. Available from `PreStartup` on.
#[derive(Resource, Clone)]
pub struct AgentCaller {
    jobs: Sender<Job>,
    wake: Wake,
    call: Option<Entity>,
}

impl AgentCaller {
    /// This handle doing the work of `call`, such as an open tool call:
    /// tool calls through it are its children, recorded under it and ended
    /// with it, and the model calls of agents it spawns are recorded under
    /// it. Once `call` ended, every call through it fails with
    /// [`CallerError::CallEnded`] and does nothing.
    pub fn within(&self, call: Entity) -> Self {
        Self {
            call: Some(call),
            ..self.clone()
        }
    }

    /// Spawns an agent from `spec`, a child of the agent `parent` when
    /// given, as a [`Spawner`](crate::spawn::Spawner) does, and returns its
    /// id. It is idle until a message is sent to it. Refused for a tool in
    /// `spec.tools` the parent may not call.
    pub async fn spawn_agent(
        &self,
        spec: AgentSpec,
        parent: Option<AgentId>,
    ) -> Result<AgentId, CallerError> {
        let call = self.call;
        self.ask(move |world, answer: Answer<AgentId>| {
            answer.send(spawn_agent(world, spec, parent, call)).ok();
        })
        .await
    }

    /// Delivers `text` to the agent `to` as a request from `author`, queued
    /// behind its current work when it is busy, and returns the request's
    /// id: `author.request` when given, a new one otherwise. A request id
    /// already sent is not delivered again until its reply is read, so it
    /// doubles as an idempotency key until then.
    pub async fn send(
        &self,
        to: AgentId,
        text: String,
        author: Author,
    ) -> Result<RequestId, CallerError> {
        let call = self.call;
        self.ask(move |world, answer: Answer<RequestId>| {
            answer.send(send(world, &to, text, author, call)).ok();
        })
        .await
    }

    /// How the turn that answered `request` ended: the first turn of its
    /// agent to end once the request was sent, which reads it before it
    /// ends. Resolves at once when that turn already ended. The outcome is
    /// kept for one `reply`; another for the same request fails.
    pub async fn reply(&self, request: RequestId) -> Result<TurnOutcome, CallerError> {
        self.ask(move |world, answer: Answer<TurnOutcome>| {
            await_reply(world, request, answer);
        })
        .await
    }

    /// Calls the tool `name` with `args` as the agent `agent`, which must be
    /// allowed it, on the one dispatch path, and returns its result. A tool
    /// that is unknown or refuses the arguments answers with an error
    /// result, as a model's call would get.
    pub async fn call_tool(
        &self,
        agent: AgentId,
        name: &str,
        args: serde_json::Value,
    ) -> Result<ToolResult, CallerError> {
        let call = self.call;
        let name = name.to_owned();
        self.ask(move |world, answer: Answer<ToolResult>| {
            call_tool(world, &agent, name, args, call, answer);
        })
        .await
    }

    /// Sends `job` into the world and wakes its loop; the job answers on
    /// the channel it is given. It does not run once the call this handle
    /// works for ended.
    async fn ask<T: Send + 'static>(
        &self,
        job: impl FnOnce(&mut World, Answer<T>) + Send + 'static,
    ) -> Result<T, CallerError> {
        let (answer, answered) = oneshot::channel();
        let call = self.call;
        let job = move |world: &mut World| match call {
            Some(call) if !open(world, call) => {
                answer.send(Err(CallerError::CallEnded)).ok();
            }
            _ => job(world, answer),
        };
        let sent = self.jobs.try_send(Box::new(job)).is_ok();
        self.wake.wake();
        if !sent {
            return Err(CallerError::Closed);
        }
        answered.await.unwrap_or(Err(CallerError::Closed))
    }
}

/// The channel [`AgentCaller`] calls come in on.
#[derive(Resource)]
struct Jobs {
    sender: Sender<Job>,
    receiver: Receiver<Job>,
}

impl Default for Jobs {
    fn default() -> Self {
        let (sender, receiver) = async_channel::unbounded();
        Self { sender, receiver }
    }
}

impl Drop for Jobs {
    /// Drops the jobs still queued, and with them their answers, so every
    /// caller is told [`CallerError::Closed`] while [`AgentCaller`] clones live on.
    fn drop(&mut self) {
        self.receiver.close();
        while self.receiver.try_recv().is_ok() {}
    }
}

/// Inserts the [`AgentCaller`], once the loop's [`Wake`] is set.
fn insert_caller(jobs: Res<Jobs>, wake: Res<Wake>, mut commands: Commands) {
    commands.insert_resource(AgentCaller {
        jobs: jobs.sender.clone(),
        wake: wake.clone(),
        call: None,
    });
}

/// Runs the jobs [`AgentCaller`] calls sent since the last frame.
fn run_jobs(world: &mut World) {
    let Some(jobs) = world
        .get_resource::<Jobs>()
        .map(|jobs| jobs.receiver.clone())
    else {
        return;
    };
    while let Ok(job) = jobs.try_recv() {
        job(world);
    }
}

/// Whether `call` is there and not settled.
fn open(world: &World, call: Entity) -> bool {
    world
        .get_entity(call)
        .is_ok_and(|call| !call.contains::<Settled>())
}

/// The agent with the id `id`.
fn find(world: &mut World, id: &AgentId) -> Result<Entity, CallerError> {
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    id.find_in(agents.iter(world))
        .ok_or_else(|| CallerError::AgentNotFound(id.clone()))
}

fn spawn_agent(
    world: &mut World,
    spec: AgentSpec,
    parent: Option<AgentId>,
    call: Option<Entity>,
) -> Result<AgentId, CallerError> {
    let under = call
        .and_then(|call| world.get::<Effect>(call))
        .map(Effect::id);
    let origin = match parent {
        Some(parent) => Origin::ChildOf(find(world, &parent)?),
        None => Origin::Root,
    };
    let id = spec.id.clone().unwrap_or_default();
    let spec = AgentSpec {
        id: Some(id.clone()),
        under: under.or(spec.under),
        ..spec
    };
    let entity = spawn(world, origin, spec)?;
    if call.is_some()
        && let Ok(mut spawned) = world.get_entity_mut(entity)
    {
        spawned.insert_if_new(NoProgramTools);
    }
    Ok(id)
}

/// A request sent through an [`AgentCaller`], [`ForAgent`] the agent it went to:
/// its [`AgentCaller::reply`], until read.
#[derive(Component)]
struct Receipt {
    request: RequestId,
    state: ReplyState,
}

/// A request's outcome, or who waits for it.
enum ReplyState {
    Waiting(Vec<Answer<TurnOutcome>>),
    Ended(TurnOutcome),
}

fn send(
    world: &mut World,
    to: &AgentId,
    text: String,
    author: Author,
    call: Option<Entity>,
) -> Result<RequestId, CallerError> {
    let agent = find(world, to)?;
    if text.trim().is_empty() {
        return Err(CallerError::EmptyMessage);
    }
    let request = author
        .request
        .clone()
        .unwrap_or_else(|| RequestId(uuid::Uuid::new_v4().to_string()));
    let mut receipts = world.query::<&Receipt>();
    if receipts
        .iter(world)
        .any(|receipt| receipt.request == request)
    {
        return Ok(request);
    }
    let receipt = Receipt {
        request: request.clone(),
        state: ReplyState::Waiting(Vec::new()),
    };
    let mut receipt = world.spawn((receipt, ForAgent(agent)));
    if let Some(call) = call {
        receipt.insert(RequestOf(call));
    }
    let author = Author {
        request: Some(request.clone()),
        ..author
    };
    world.trigger(Deliver::new(agent, text, DeliveryMode::Queue).with_author(author));
    Ok(request)
}

fn await_reply(world: &mut World, request: RequestId, answer: Answer<TurnOutcome>) {
    let mut receipts = world.query::<(Entity, &mut Receipt)>();
    let found = receipts
        .iter_mut(world)
        .find(|(_, receipt)| receipt.request == request);
    let Some((entity, mut receipt)) = found else {
        answer.send(Err(CallerError::RequestNotFound(request))).ok();
        return;
    };
    if let ReplyState::Waiting(waiting) = &mut receipt.state {
        waiting.push(answer);
        return;
    }
    // Read once: the receipt goes with its reply.
    let Ok(mut entity) = world.get_entity_mut(entity) else {
        return;
    };
    if let Some(Receipt {
        state: ReplyState::Ended(outcome),
        ..
    }) = entity.take::<Receipt>()
    {
        answer.send(Ok(outcome)).ok();
    }
    entity.despawn();
}

/// Ends every request waiting on the agent whose turn ended with that
/// turn's outcome: a turn reads every message queued for it before it
/// ends, so it answers them all. Whoever waits for a receipt that goes
/// first is told the app stopped before it answered.
fn end_replies(
    settled: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent)>,
    work: Query<&AgentWork>,
    mut receipts: Query<&mut Receipt>,
) {
    let Ok((outcome, &ForAgent(agent))) = turns.get(settled.entity) else {
        return;
    };
    let Ok(work) = work.get(agent) else {
        return;
    };
    for receipt in work.iter() {
        let Ok(mut receipt) = receipts.get_mut(receipt) else {
            continue;
        };
        if let ReplyState::Waiting(waiting) = &mut receipt.state {
            for answer in waiting.drain(..) {
                answer.send(Ok(outcome.clone())).ok();
            }
            receipt.state = ReplyState::Ended(outcome.clone());
        }
    }
}

/// On a tool call made through an [`AgentCaller`]: where its result goes.
#[derive(Component)]
pub(crate) struct CallerCall(Option<Answer<ToolResult>>);

fn call_tool(
    world: &mut World,
    agent: &AgentId,
    name: String,
    args: serde_json::Value,
    within: Option<Entity>,
    answer: Answer<ToolResult>,
) {
    let found = find(world, agent).and_then(|agent| {
        let name =
            ToolName::new(name).map_err(|error| CallerError::InvalidToolName(error.to_string()))?;
        Ok((agent, name))
    });
    let (agent, name) = match found {
        Ok(found) => found,
        Err(error) => {
            answer.send(Err(error)).ok();
            return;
        }
    };
    let call = ToolCall::from_wire("", ToolFunction::new(name, args));
    let call = (
        ToolRequest { call },
        ForAgent(agent),
        CallerCall(Some(answer)),
    );
    // Spawned with its parent, which its effect takes its parent from.
    match within {
        Some(within) => world.spawn((call, ChildOf(within))),
        None => world.spawn(call),
    };
}

/// Answers an [`AgentCaller`] tool call with its result once it settled.
fn answer_call(settled: On<Add<Settled>>, mut calls: Query<(&Outcome, &mut CallerCall)>) {
    let Ok((outcome, mut call)) = calls.get_mut(settled.entity) else {
        return;
    };
    if let Some(answer) = call.0.take() {
        answer.send(Ok(outcome.tool_result())).ok();
    }
}

#[cfg(test)]
mod tests;
