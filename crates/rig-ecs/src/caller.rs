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

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use futures::channel::{mpsc, oneshot};
use rig_core::conversation::{Author, RequestId};
use rig_core::effect::EffectId;
use rig_core::message::{ToolCall, ToolFunction, ToolName};
use rig_core::tool::ToolResult;

use crate::agent::{Agent, AgentId, TurnOutcome};
use crate::inbox::{Deliver, DeliveryMode};
use crate::requests::RequestOf;
use crate::spawn::{AgentSpec, Origin, SpawnRefused, Spawner};
use crate::stage::{
    AgentLoop, AgentWork, Effect, ForAgent, Outcome, Settled, despawn_open_children,
    follow_successor,
};
use crate::tasks::{PollTasks, Wake};
use crate::tools::ToolRequest;

/// Adds the [`AgentCaller`] resource and the jobs, replies and tool calls
/// behind it. [`AgentPlugin`](crate::AgentPlugin) calls this.
pub(crate) fn build(app: &mut App) {
    let (jobs, mut pending) = mpsc::unbounded();
    let insert_caller = move |wake: Res<Wake>, mut commands: Commands| {
        commands.insert_resource(AgentCaller {
            jobs: jobs.clone(),
            wake: wake.clone(),
            call: None,
        });
    };
    // Apply each job's commands before the next job looks up an agent or receipt.
    let run_jobs = move |world: &mut World| {
        while let Ok((within, job)) = pending.try_recv() {
            let scope = within.map(|call| Owner::open(world, call)).transpose();
            if let Err(error) = world.run_system_cached_with(dispatch, (scope, job)) {
                bevy_log::warn!("could not dispatch an agent caller request: {error}");
            }
        }
    };
    app.add_systems(PreStartup, insert_caller)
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

/// A handle that drives the agents from async code. Clone it out of the
/// world; every call is answered in a later frame, so awaiting one never
/// blocks the app's loop. Available from `PreStartup` on.
#[derive(Resource, Clone)]
pub struct AgentCaller {
    jobs: mpsc::UnboundedSender<(Option<Entity>, Job)>,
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
    /// given, as a [`Spawner`] does, and returns its
    /// id. It is idle until a message is sent to it. Refused for a tool in
    /// `spec.tools` the parent may not call.
    pub async fn spawn_agent(
        &self,
        spec: AgentSpec,
        parent: Option<AgentId>,
    ) -> Result<AgentId, CallerError> {
        self.ask(|answer| Job::Spawn(spec, parent, answer)).await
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
        self.ask(|answer| Job::Send(to, text, author, answer)).await
    }

    /// How the turn that answered `request` ended: the first turn of its
    /// agent to end once the request was sent, which reads it before it
    /// ends. Resolves at once when that turn already ended. The outcome is
    /// kept for one `reply`; another for the same request fails with
    /// [`CallerError::RequestNotFound`]. Pending calls get the first chance
    /// in dispatch order. A dropped receiver skips its chance. After the
    /// turn ends, dispatching a read consumes the stored outcome even if
    /// the receiver was dropped.
    pub async fn reply(&self, request: RequestId) -> Result<TurnOutcome, CallerError> {
        self.ask(|answer| Job::Reply(request, answer)).await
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
        self.ask(|answer| Job::Tool(agent, name.to_owned(), args, answer))
            .await
    }

    async fn ask<T>(
        &self,
        job: impl FnOnce(oneshot::Sender<Result<T, CallerError>>) -> Job,
    ) -> Result<T, CallerError> {
        let (answer, answered) = oneshot::channel();
        // Dropping the receiving system drops queued answers even if handles live on.
        self.jobs.unbounded_send((self.call, job(answer))).ok();
        self.wake.wake();
        answered.await.unwrap_or(Err(CallerError::Closed))
    }
}

/// The four requests async code can make. Each carries its own typed return address.
enum Job {
    Spawn(
        AgentSpec,
        Option<AgentId>,
        oneshot::Sender<Result<AgentId, CallerError>>,
    ),
    Send(
        AgentId,
        String,
        Author,
        oneshot::Sender<Result<RequestId, CallerError>>,
    ),
    Reply(RequestId, oneshot::Sender<Result<TurnOutcome, CallerError>>),
    Tool(
        AgentId,
        String,
        serde_json::Value,
        oneshot::Sender<Result<ToolResult, CallerError>>,
    ),
}

/// A live owner, which need not be an effect.
struct Owner {
    call: Entity,
    effect: Option<EffectId>,
}

impl Owner {
    fn open(world: &World, call: Entity) -> Result<Self, CallerError> {
        // A plugin's default query filter can hide a still-open owner.
        let entity = world.get_entity(call).map_err(|_| CallerError::CallEnded)?;
        if entity.contains::<Settled>() {
            return Err(CallerError::CallEnded);
        }
        Ok(Self {
            call,
            effect: entity.get::<Effect>().map(Effect::id),
        })
    }
}

fn dispatch(
    In((scope, job)): In<(Result<Option<Owner>, CallerError>, Job)>,
    agents: Query<(Entity, &AgentId), With<Agent>>,
    mut receipts: Query<(Entity, &mut Receipt)>,
    // Apply spawns before the acknowledgements queued below.
    mut spawner: Spawner,
    mut commands: Commands,
) {
    let find = |id: AgentId| id.find_in(agents).ok_or(CallerError::AgentNotFound(id));
    match job {
        Job::Spawn(mut spec, parent, answer) => {
            let result = scope.and_then(|scope| {
                let origin = parent
                    .map(find)
                    .transpose()?
                    .map_or(Origin::Root, Origin::ChildOf);
                let id = spec.id.get_or_insert_default().clone();
                spec.under = scope.as_ref().and_then(|owner| owner.effect).or(spec.under);
                spawner.spawn_scoped(origin, spec, scope.is_some())?;
                Ok(id)
            });
            commands.queue(move |_: &mut World| {
                answer.send(result).ok();
            });
        }
        Job::Send(to, text, mut author, answer) => {
            let result = scope.and_then(|owner| {
                let agent = find(to)?;
                if text.trim().is_empty() {
                    return Err(CallerError::EmptyMessage);
                }
                let request = author
                    .request
                    .get_or_insert_with(|| RequestId(uuid::Uuid::new_v4().to_string()))
                    .clone();
                if !receipts
                    .iter()
                    .any(|(_, receipt)| receipt.request == request)
                {
                    let receipt = Receipt {
                        request: request.clone(),
                        state: ReplyState::Waiting(Vec::new()),
                    };
                    let mut receipt = commands.spawn((receipt, ForAgent(agent)));
                    if let Some(owner) = owner {
                        receipt.insert(RequestOf(owner.call));
                    }
                    commands.trigger(
                        Deliver::new(agent, text, DeliveryMode::Queue).with_author(author),
                    );
                }
                Ok(request)
            });
            commands.queue(move |_: &mut World| {
                answer.send(result).ok();
            });
        }
        Job::Reply(request, answer) => {
            let found = scope.and_then(|_| {
                receipts
                    .iter_mut()
                    .find(|(_, receipt)| receipt.request == request)
                    .ok_or(CallerError::RequestNotFound(request))
            });
            match found {
                Err(error) => {
                    answer.send(Err(error)).ok();
                }
                Ok((entity, mut receipt)) => {
                    let empty = ReplyState::Waiting(Vec::new());
                    match std::mem::replace(&mut receipt.state, empty) {
                        ReplyState::Waiting(mut waiting) => {
                            waiting.push(answer);
                            receipt.state = ReplyState::Waiting(waiting);
                        }
                        ReplyState::Ended(outcome) => {
                            answer.send(Ok(outcome)).ok();
                            commands.entity(entity).despawn();
                        }
                    }
                }
            }
        }
        Job::Tool(agent, name, args, answer) => {
            let found = scope.and_then(|owner| {
                let agent = find(agent)?;
                let name = ToolName::new(name)
                    .map_err(|error| CallerError::InvalidToolName(error.to_string()))?;
                Ok((agent, name, owner))
            });
            match found {
                Err(error) => {
                    answer.send(Err(error)).ok();
                }
                Ok((agent, name, owner)) => {
                    let call = ToolCall::from_wire("", ToolFunction::new(name, args));
                    let call = (
                        ToolRequest { call },
                        ForAgent(agent),
                        CallerCall(Some(answer)),
                    );
                    // Spawn with the parent so the effect inherits its id.
                    if let Some(owner) = owner {
                        commands.spawn((call, ChildOf(owner.call)));
                    } else {
                        commands.spawn(call);
                    }
                }
            }
        }
    }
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
    Waiting(Vec<oneshot::Sender<Result<TurnOutcome, CallerError>>>),
    Ended(TurnOutcome),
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
    mut commands: Commands,
) {
    let Ok((outcome, &ForAgent(agent))) = turns.get(settled.entity) else {
        return;
    };
    let Ok(work) = work.get(agent) else {
        return;
    };
    for entity in work.iter() {
        let Ok(mut receipt) = receipts.get_mut(entity) else {
            continue;
        };
        let ReplyState::Waiting(waiting) = &mut receipt.state else {
            continue;
        };
        // Skipping canceled calls saves the clone. Only send can decide the race.
        let mut waiting = std::mem::take(waiting)
            .into_iter()
            .filter(|answer| !answer.is_canceled());
        if waiting.any(|answer| answer.send(Ok(outcome.clone())).is_ok()) {
            commands.entity(entity).try_despawn();
            for answer in waiting {
                answer
                    .send(Err(CallerError::RequestNotFound(receipt.request.clone())))
                    .ok();
            }
        } else {
            receipt.state = ReplyState::Ended(outcome.clone());
        }
    }
}

/// On a tool call made through an [`AgentCaller`]: where its result goes.
#[derive(Component)]
pub(crate) struct CallerCall(Option<oneshot::Sender<Result<ToolResult, CallerError>>>);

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
