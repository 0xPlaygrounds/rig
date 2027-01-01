//! The tool registry and tool calls. A tool is an entity holding its
//! definition and its default [`Footprint`], and, for an
//! ordinary tool, its effect handler; plugins add tools with
//! [`AppToolsExt::add_tool`]. A tool call is an effect entity with a
//! [`ToolRequest`]. An ordinary tool's handler answers it; an open tool's
//! call triggers [`ToolCalled`] and stays open until any system decides it
//! ([`Decision`]).

use bevy_app::App;
use bevy_ecs::prelude::*;
use bevy_ecs::system::{IntoObserverSystem, SystemParam};
use bevy_log::warn;
use bevy_reflect::prelude::*;
use rig_core::completion::ToolDefinition;
use rig_core::conversation::CallRef;
use rig_core::effect::{EffectId, EffectKind};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::{CallId, ToolCall, ToolName};
use rig_core::serve::ErasedHandler;
use rig_core::serve::adapters::ToolAdapter;
use rig_core::tool::feedback::{arguments_refusal, unknown_tool_feedback};
use rig_core::tool::{Tool, ToolErrorKind, Touches, args_schema, decode_args, tool_definition};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use super::agent::{AgentId, CallOf, Notice, RunTools, SpawnedBy, ToolAccess, TurnFailure};
use super::effects::Handler;
use super::restore::Interrupted;
use super::stage::{
    Admitted, CallCancel, Decision, Effect, ForAgent, Outcome, Resolution, Settled, Started,
    SupersededBy,
};
use super::tasks::Wake;
use super::turn::fail;

/// What the model is told about a tool. A call naming an argument its
/// parameters do not declare is refused before the tool runs. Another
/// plugin may edit it, in `finish` or later, such as to add a property to
/// `parameters`; that plugin then takes the property out of the call's
/// `ToolRequest` in Prepare if the tool's own arguments would refuse it.
#[derive(Component, Reflect, Clone, Serialize, Deserialize)]
#[reflect(opaque, Component, Clone, Serialize, Deserialize)]
#[require(Footprint)]
#[serde(transparent)]
pub struct ToolDef(pub Arc<ToolDefinition>);

/// How a tool's calls run, on the tool's entity.
#[derive(Component, Clone)]
pub(crate) enum Serves {
    /// An ordinary tool: its effect handler runs each call.
    Handler(Handler),
    /// An open tool: starts its calls with [`open`].
    Open(fn(&mut World, Entity, Entity, Started) -> Result<(), ErrorReport>),
}

/// Parses the arguments of `call` as `A`, marks it [`Started`] and triggers
/// [`ToolCalled`] for `tool`. Invalid arguments fail before the call starts.
/// A call gone, or no longer a tool call, is left alone.
fn open<A: DeserializeOwned + Send + Sync + 'static>(
    world: &mut World,
    tool: Entity,
    call: Entity,
    started: Started,
) -> Result<(), ErrorReport> {
    let tool_error = |kind, why| ErrorReport::new(ErrorKind::Tool(kind), why);
    let Ok(entity) = world.get_entity(call) else {
        return Ok(());
    };
    let (Some(ToolRequest { call: tool_call }), Some(effect)) =
        (entity.get::<ToolRequest>(), entity.get::<Effect>())
    else {
        return Ok(());
    };
    let agent = entity.get::<ForAgent>().map(|agent| agent.0);
    let caller = agent.and_then(|agent| world.get::<AgentId>(agent));
    let (Some(agent), Some(caller)) = (agent, caller) else {
        let why = "a tool call needs an agent".to_owned();
        return Err(tool_error(ToolErrorKind::NotFound, why));
    };
    let arguments = serde_json::Value::Object(tool_call.function.arguments.clone());
    let args = decode_args::<A>(&arguments).map_err(|error| {
        let why = format!(
            "The arguments do not fit: {error}. Nothing ran; fix the call and send it again."
        );
        tool_error(ToolErrorKind::InvalidArgs, why)
    })?;
    let called = ToolCalled {
        entity: tool,
        call,
        agent,
        agent_id: caller.clone(),
        effect: effect.id(),
        parent: effect.parent,
        tool_call: tool_call.clone(),
        args,
    };
    let cancel = CallCancel::new(world.get_resource::<Wake>());
    world.entity_mut(call).insert((started, cancel));
    world.trigger(called);
    Ok(())
}

/// A tool call: an effect entity, spawned by the model's reply or a plugin as
/// `(ToolRequest { call }, ForAgent(agent))`, often [`CallOf`] a turn. Its
/// [`Outcome`] is its result.
///
/// When admitted it gets its tool's [`CallHandler`] unless it has one;
/// Prepare may change the call or the handler, once. Each time Gate opens the
/// kernel gives it the [`Footprint`] of the call as it stands, so a held call
/// edited meanwhile is gated again. After the answers from a record and
/// before every gate, the kernel refuses a call no record decided whose tool
/// is unregistered or not the agent's to use, or whose arguments its tool
/// does not declare; no gate sees it and no later answer replaces it. Start
/// runs the handler, or opens the call for an open tool.
///
/// An unavailable name gets feedback listing the agent's allowed tools.
/// Calling the same unavailable name [`UnavailableCalls`] times in one turn
/// (three by default) fails that turn, even when successful calls occur
/// between them.
///
/// [`CallOf`]: super::agent::CallOf
#[derive(Component, Clone, Debug)]
#[require(Effect)]
pub struct ToolRequest {
    /// The call as the model sent it.
    pub call: ToolCall,
}

/// Which call of its reply a tool call is, on each call a reply asked for.
/// It tells apart calls that share a provider's id. A call that supersedes
/// one keeps it. Only the kernel makes one:
///
/// ```compile_fail,E0423
/// # use rig_ecs::prelude::*;
/// fn forge(at: CallRef) -> InReply {
///     InReply(at)
/// }
/// ```
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct InReply(CallRef);

/// The debt to the model, independent of edits to the request. Only the
/// original has it. Successors inherit `InReply` for attribution, not this.
#[derive(Component, Clone)]
#[component(immutable, clone_behavior = Ignore)]
pub(crate) struct OriginalCall {
    pub at: CallRef,
    pub id: CallId,
}

/// What the kernel passes a tool call's answer through when it commits it
/// though the call never settled, as a stop or the exit does: an answer
/// that came this pass, a gate's decision not yet applied, or what the call
/// says it answers if stopped, in the conversation and on the call as it
/// settles. A settled call's answer is its [`Outcome`], which plugins change
/// in Review. `None` keeps the answer. One per app; a redaction plugin sets
/// it.
#[derive(Resource, Clone)]
pub struct ResultFilter(pub Arc<dyn Fn(&Resolution) -> Option<Resolution> + Send + Sync>);

impl ToolRequest {
    /// A call in a live or restored reply, identified by position even
    /// when the provider reused a call id.
    pub(crate) fn in_reply(
        self,
        at: CallRef,
        reply: EffectId,
        turn: Entity,
        agent: Entity,
    ) -> impl Bundle {
        (
            OriginalCall {
                at,
                id: self.call.id.clone(),
            },
            self,
            InReply(at),
            Effect::with_parent_id(Some(reply)),
            CallOf(turn),
            ForAgent(agent),
        )
    }
}

impl InReply {
    /// The call it is.
    pub fn at(&self) -> CallRef {
        self.0
    }
}

/// The handler that answers a tool call, on the call: its tool's, which a
/// Prepare system may wrap (rig-core's `ErasedHandler::layered`) or
/// replace. A call without one is opened for its open tool.
#[derive(Component, Clone)]
pub struct CallHandler(pub Handler);

/// An approval for one model call. Insert on the held call before releasing
/// it. Start refuses a changed invocation, owner, tool, handler or payload.
#[derive(Component, Clone)]
#[component(immutable, clone_behavior = Ignore)]
pub struct ToolBinding {
    entity: Entity,
    effect: EffectId,
    parent: Option<EffectId>,
    slot: InReply,
    turn: Entity,
    agent: Entity,
    owner: AgentId,
    tool: Entity,
    call: ToolCall,
    arguments: String,
    handler: Option<Handler>,
}

impl ToolBinding {
    /// Snapshot the call and the registered tool it names for presentation.
    /// Returns `None` for an incomplete call or a mismatched registration.
    pub fn capture(world: &World, entity: Entity, tool: Entity) -> Option<Self> {
        let effect = world.get::<Effect>(entity)?;
        let agent = world.get::<ForAgent>(entity)?.0;
        let turn = world.get::<CallOf>(entity)?.0;
        let request = world.get::<ToolRequest>(entity)?;
        let handler = world.get::<CallHandler>(entity).map(|h| h.0.clone());
        if world.get::<super::agent::TurnOf>(turn)?.0 != agent
            || world.get::<ToolDef>(tool)?.0.name != request.call.function.name
            || request.call.function.invalid_arguments.is_some()
            || (handler.is_none() && !matches!(world.get::<Serves>(tool)?, Serves::Open(_)))
        {
            return None;
        }
        Some(Self {
            entity,
            effect: effect.id(),
            parent: effect.parent,
            slot: *world.get::<InReply>(entity)?,
            turn,
            agent,
            owner: world.get::<AgentId>(agent)?.clone(),
            tool,
            call: request.call.clone(),
            arguments: serde_json::to_string(&request.call.function.arguments).ok()?,
            handler,
        })
    }

    pub(crate) fn agrees(
        &self,
        invocation: (Entity, &Effect, Option<&InReply>, Option<&CallOf>),
        owner: (Option<Entity>, Option<&AgentId>),
        tool: Entity,
        request: &ToolRequest,
        handler: Option<&CallHandler>,
    ) -> bool {
        let (entity, effect, slot, turn) = invocation;
        self.entity == entity
            && self.effect == effect.id()
            && self.parent == effect.parent
            && slot == Some(&self.slot)
            && turn.map(|of| of.0) == Some(self.turn)
            && owner == (Some(self.agent), Some(&self.owner))
            && self.tool == tool
            && self.call == request.call
            && serde_json::to_string(&request.call.function.arguments)
                .is_ok_and(|text| text == self.arguments)
            && match (&self.handler, handler) {
                (None, None) => true,
                (Some(expected), Some(CallHandler(actual))) => expected.0.ptr_eq(&actual.0),
                _ => false,
            }
    }

    // Open tools decode from the world in a deferred command, not from Start's borrowed request.
    pub(crate) fn still_open(&self, world: &World, entity: Entity, tool: Entity) -> bool {
        let Some(effect) = world.get::<Effect>(entity) else {
            return false;
        };
        let Some(request) = world.get::<ToolRequest>(entity) else {
            return false;
        };
        let agent = world.get::<ForAgent>(entity).map(|a| a.0);
        world
            .get::<super::agent::TurnOf>(self.turn)
            .is_some_and(|of| of.0 == self.agent)
            && world
                .get::<ToolAccess>(self.agent)
                .is_some_and(|a| a.allows(self.call.function.name.as_str()))
            && world
                .get::<ToolDef>(tool)
                .is_some_and(|d| d.0.name == self.call.function.name)
            && self.agrees(
                (entity, effect, world.get(entity), world.get(entity)),
                (agent, agent.and_then(|a| world.get(a))),
                tool,
                request,
                world.get(entity),
            )
    }
}

/// A call of an open tool started, its arguments parsed into `A`: triggered
/// on the tool's entity, so the observer [`AppToolsExt::add_open_tool`]
/// registered handles it. The call stays open until its
/// [`Decision`] is decided, such as with
/// `Resolution::from(ToolResult::success("Done.".into()))`; despawning it, as
/// a [`StopTurn`](super::agent::StopTurn) does, cancels it. The call
/// carries its [`CallCancel`] by then, for the work to observe.
#[derive(EntityEvent, Clone)]
pub struct ToolCalled<A: Send + Sync + 'static> {
    /// The tool.
    pub entity: Entity,
    pub call: Entity,
    /// The calling agent.
    pub agent: Entity,
    /// The calling agent's id.
    pub agent_id: AgentId,
    /// The call's effect, which work done for it is recorded under.
    pub effect: EffectId,
    /// The effect that asked for the call, such as the model call whose
    /// reply it is.
    pub parent: Option<EffectId>,
    /// The call as the model sent it.
    pub tool_call: ToolCall,
    /// The call's arguments.
    pub args: A,
}

/// What a tool call may read and change ([`Touches`]), so the calls of one
/// reply that touch different things run side by side. On a tool's entity,
/// what its calls touch when they cannot say more; on a call, what it
/// touches as Gate sees it, computed by the kernel when Gate opens: what
/// its handler says of its final arguments, else its tool's, its paths
/// [`normalized`](Touches::normalized), unless a plugin [`DeclaredFootprint`] it on
/// the call. A call waits
/// while an earlier call of its reply that conflicts with it is not
/// settled ([`Waiting`](super::stage::Waiting)). On a plugin's own effect,
/// what it may change: one that may change something does not start once
/// the session can no longer be saved, as a tool call that may does not.
/// Its default is [`Touches::default`]: a tool that does not say may
/// change anything.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[reflect(opaque, Component, Clone, Debug, Default, PartialEq)]
#[serde(transparent)]
pub struct Footprint(pub Touches);

/// A [`Footprint`] that stands. On a tool registered with a
/// [`ToolOptions::footprint`]: that footprint is each of its calls',
/// whatever its handler says. On a call, inserted with its `Footprint` in
/// Prepare: the kernel keeps that footprint (made
/// [`normalized`](Touches::normalized)) instead of asking the call's
/// handler, so a plugin that knows what a call touches, such as a shell
/// command that only reads, lets the reply's other calls run beside it.
///
/// ```
/// use std::path::PathBuf;
///
/// use rig_ecs::prelude::*;
///
/// /// A `touch /work/build.stamp` call writes only that file, so a held
/// /// one does not hold back a read of `/work/docs`.
/// fn stamps(calls: Query<(Entity, &ToolRequest), (Added<Admitted>, ToolCalls)>, mut commands: Commands) {
///     for (call, request) in &calls {
///         let command = request.call.function.arguments.get("command").and_then(|c| c.as_str());
///         if command == Some("touch /work/build.stamp") {
///             let stamp = Touches::Writes(Scope::Paths(vec![PathBuf::from("/work/build.stamp")]));
///             commands.entity(call).insert((Footprint(stamp), DeclaredFootprint));
///         }
///     }
/// }
///
/// App::new().add_systems(AgentPass, stamps.in_set(PrepareSystems::Edit));
/// ```
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct DeclaredFootprint;

/// How a tool is registered with [`AppToolsExt::add_tool_with`].
#[derive(Clone, Debug, Default)]
pub struct ToolOptions {
    /// What every call of it touches, whatever its handler says: a local
    /// declaration, which stands, such as one that trusts a remote tool to
    /// only read. `None` asks each call's handler
    /// (rig-core's `Tool::footprint`), and for a call it cannot say, such
    /// as an open tool's, takes it from the tool's annotations: those of a
    /// typed tool ([`AppToolsExt::add_tool_with`]) as its code declares
    /// them (`Touches::from_annotations`), any other's as hints that never
    /// make a call read only (`Touches::from_hints`).
    pub footprint: Option<Touches>,
}

/// Registers tools on an [`App`].
pub trait AppToolsExt {
    /// Makes `tool` available to every agent whose [`ToolAccess`] allows its
    /// name. A name already registered is refused with a warning; to replace
    /// another plugin's tool, insert Bevy's `Disabled` on its entity first, in
    /// `Plugin::finish`.
    ///
    /// Tool futures run on Bevy's async compute pool, a few threads every
    /// agent's calls share, so a tool that blocks (`std::fs`,
    /// `std::process::Command`, a long computation) runs that work on a thread
    /// of its own, such as with rig-tools' `blocking`.
    fn add_tool<T: Tool + 'static>(&mut self, tool: T) -> &mut Self {
        self.add_tool_with(tool, ToolOptions::default())
    }

    /// [`add_tool`](Self::add_tool), with what its calls touch.
    fn add_tool_with<T: Tool + 'static>(&mut self, tool: T, options: ToolOptions) -> &mut Self;

    /// Make the open tool `name` available, its parameters derived from
    /// `A` ([`args_schema`]): each call whose arguments parse into `A`
    /// triggers [`ToolCalled<A>`] on the tool's entity, where `observer`
    /// watches, and ends when the call's
    /// [`Decision`] is decided, at once or much
    /// later; any other is refused.
    /// Its calls are recorded like any other.
    fn add_open_tool<A, M>(
        &mut self,
        name: &str,
        description: &str,
        options: ToolOptions,
        observer: impl IntoObserverSystem<ToolCalled<A>, M>,
    ) -> &mut Self
    where
        A: DeserializeOwned + JsonSchema + Send + Sync + 'static;
}

impl AppToolsExt for App {
    fn add_tool_with<T: Tool + 'static>(&mut self, tool: T, options: ToolOptions) -> &mut Self {
        let definition = tool_definition(&tool);
        let declared = Touches::from_annotations(&definition.annotations);
        let handler = Handler(ErasedHandler::new(ToolAdapter::new(tool)));
        let serves = Serves::Handler(handler);
        register_tool(self.world_mut(), definition, serves, options, declared);
        self
    }

    fn add_open_tool<A, M>(
        &mut self,
        name: &str,
        description: &str,
        options: ToolOptions,
        observer: impl IntoObserverSystem<ToolCalled<A>, M>,
    ) -> &mut Self
    where
        A: DeserializeOwned + JsonSchema + Send + Sync + 'static,
    {
        let Ok(tool_name) = ToolName::new(name) else {
            warn!("tool not registered: `{name}` is not a valid tool name");
            return self;
        };
        let definition = ToolDefinition::new(tool_name, description, args_schema::<A>());
        let serves = Serves::Open(open::<A>);
        let changes = Touches::default();
        let world = self.world_mut();
        if let Some(tool) = register_tool(world, definition, serves, options, changes) {
            world.entity_mut(tool).observe(observer);
        }
        self
    }
}

/// Registers tools while the app runs, such as those an MCP server lists
/// once it answers, from a system:
/// `commands.queue(move |world: &mut World| { world.spawn_tool(..); })`.
/// Each request reads the registered tools again, so the next one offers
/// it; despawning its entity removes it. A tool list that changes misses
/// the provider's prompt cache once.
pub trait WorldToolsExt {
    /// Make the tool `definition` describes available as
    /// [`AppToolsExt::add_tool_with`] does, its calls answered by `handler`
    /// on the one dispatch path (a rig-core `Serve` of the tool family,
    /// such as a `ToolAdapter`), its footprint the one `options` names, else
    /// its handler's for each call, else what its annotations hint
    /// (`Touches::from_hints`): they may be a remote server's, so a tool
    /// that says it only reads is never run again after a restart. Its
    /// entity, or `None`, with a warning, when its name is taken.
    fn spawn_tool(
        &mut self,
        definition: ToolDefinition,
        handler: ErasedHandler,
        options: ToolOptions,
    ) -> Option<Entity>;
}

impl WorldToolsExt for World {
    fn spawn_tool(
        &mut self,
        definition: ToolDefinition,
        handler: ErasedHandler,
        options: ToolOptions,
    ) -> Option<Entity> {
        let serves = Serves::Handler(Handler(handler));
        let hinted = Touches::from_hints(&definition.annotations);
        register_tool(self, definition, serves, options, hinted)
    }
}

/// Spawns the entity of the tool `definition` names, whose calls run as
/// `serves` says, touching what `options` declares, else `default`, and
/// returns it; `None`, with a warning, when the name is taken.
fn register_tool(
    world: &mut World,
    definition: ToolDefinition,
    serves: Serves,
    options: ToolOptions,
    default: Touches,
) -> Option<Entity> {
    let name = definition.name.as_str();
    if world
        .query::<&ToolDef>()
        .iter(world)
        .any(|def| def.0.name == definition.name)
    {
        warn!("tool not registered: `{name}` exists; insert `Disabled` on it to replace it");
        return None;
    }
    let declared = options.footprint.is_some();
    let footprint = options.footprint.unwrap_or(default);
    let mut entity = world.spawn((
        Name::new(format!("tool:{name}")),
        ToolDef(definition.into()),
        Footprint(footprint),
        serves,
    ));
    if declared {
        entity.insert(DeclaredFootprint);
    }
    Some(entity.id())
}

/// What `call` touches, run by `handler`, of the tool `tool` (its default
/// footprint, and whether that was declared): the declared one, else what
/// the handler says of the call, else the tool's default, made
/// [`normalized`](Touches::normalized) so no `..` climbs past a guard. A
/// call of a tool that is not registered may change anything.
pub(crate) fn footprint_of(
    call: &ToolCall,
    handler: Option<&Handler>,
    tool: Option<(&Footprint, bool)>,
) -> Footprint {
    let Footprint(touches) = match tool {
        Some((footprint, true)) => footprint.clone(),
        _ => handler
            .and_then(|handler| handler.0.footprint(&EffectKind::from(call)))
            .map(Footprint)
            .or_else(|| tool.map(|(footprint, _)| footprint.clone()))
            .unwrap_or_default(),
    };
    Footprint(touches.normalized())
}

/// Completes each tool call about to be admitted with its tool's
/// [`CallHandler`], and a [`Name`], where it has none of its own.
pub(crate) fn complete_calls(
    calls: Query<(Entity, &ToolRequest), (Without<Admitted>, Without<Settled>)>,
    tools: Query<(&ToolDef, &Serves)>,
    mut commands: Commands,
) {
    for (entity, ToolRequest { call }) in &calls {
        let name = call.function.name.as_str();
        let tool = tools.iter().find(|(def, _)| def.0.name.as_str() == name);
        let mut completed = commands.entity(entity);
        completed.try_insert_if_new(Name::new(format!("tool call {name}")));
        if let Some((_, Serves::Handler(handler))) = tool {
            completed.try_insert_if_new(CallHandler(handler.clone()));
        }
    }
}

/// Gives each admitted tool call that has not started the [`Footprint`]
/// of the call as it stands, when Gate opens: after every Prepare edit of
/// its arguments or handler; one a plugin [`DeclaredFootprint`] on the call stands.
pub(crate) fn compute_footprints(
    calls: Query<
        (
            Entity,
            &ToolRequest,
            Option<&CallHandler>,
            Option<&Footprint>,
            Has<DeclaredFootprint>,
        ),
        (With<Admitted>, Without<Started>, Without<Settled>),
    >,
    tools: Query<(&ToolDef, &Footprint, Has<DeclaredFootprint>)>,
    mut commands: Commands,
) {
    for (entity, ToolRequest { call }, handler, had, declared) in &calls {
        let footprint = match had {
            Some(Footprint(touches)) if declared => Footprint(touches.clone().normalized()),
            _ => {
                let name = call.function.name.as_str();
                let tool = tools
                    .iter()
                    .find(|(def, ..)| def.0.name.as_str() == name)
                    .map(|(_, footprint, declared)| (footprint, declared));
                footprint_of(call, handler.map(|handler| &handler.0), tool)
            }
        };
        if had != Some(&footprint) {
            commands.entity(entity).try_insert(footprint);
        }
    }
}

/// Every allowed definition. Requests and refusal feedback each sort their
/// own projection by name.
pub(crate) fn offered<'a>(
    tools: impl Iterator<Item = &'a ToolDef>,
    access: &'a ToolAccess,
) -> impl Iterator<Item = &'a ToolDef> {
    tools.filter(move |def| access.allows(def.0.name.as_str()))
}

/// Keeps each agent's access within this run's tools ([`RunTools`]) and
/// the access of every agent above it, before anything is admitted: a
/// child never calls or is offered a tool its parent or the run may not,
/// however its access was made or restored. An agent that so loses a
/// registered tool gets a warning naming it, but for the run's tools as
/// the run started, which the user gave. Looks only when an access, a
/// parent or the run's tools changed, or the run's tools were removed.
pub(crate) fn keep_within_parents(
    agents: Query<(Entity, Ref<ToolAccess>, Option<Ref<SpawnedBy>>)>,
    tools: Query<&ToolDef>,
    run: Option<Res<RunTools>>,
    mut had_run: Local<bool>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let changed = (agents.iter())
        .any(|(_, access, parent)| access.is_changed() || parent.is_some_and(|it| it.is_changed()));
    let removed = std::mem::replace(&mut *had_run, run.is_some()) && run.is_none();
    if !changed && !removed && !run.as_ref().is_some_and(Res::is_changed) {
        return;
    }
    // Writes are deferred, so the query itself is the snapshot for every walk.
    let limit = agents.iter().len();
    let run_changed = run
        .as_ref()
        .is_some_and(|run| run.is_changed() && !run.is_added());
    let names: Vec<&str> = tools.iter().map(|def| def.0.name.as_str()).collect();
    for (agent, access, parent) in &agents {
        let mut within = access.for_run(run.as_deref());
        let mut next = parent;
        // A cycle of parents ends once every agent was passed.
        for _ in 0..limit {
            let Some((_, upper, parent)) = next.and_then(|up| agents.get(up.parent()).ok()) else {
                break;
            };
            within.inherit(&upper);
            next = parent;
        }
        // Inserted, so what follows an agent's access sees it change.
        if within != *access {
            let lost = |from: &ToolAccess, to: &ToolAccess| {
                let mut lost: Vec<&str> = (names.iter().copied())
                    .filter(|name| from.allows(name) && !to.allows(name))
                    .collect();
                lost.sort_unstable();
                lost
            };
            let mut warn = |lost: Vec<&str>, one: &str, many: &str| {
                if !lost.is_empty() {
                    let why = if lost.len() == 1 { one } else { many };
                    let lost = lost.join("`, `");
                    notices.write(Notice::warn(agent, format!("Lost `{lost}`: {why}.")));
                }
            };
            // The run's tools as it started were the user's to give.
            let in_run = access.for_run(run.as_deref());
            if run_changed {
                warn(
                    lost(&access, &in_run),
                    "this run's tools leave it out",
                    "this run's tools leave them out",
                );
            }
            warn(
                lost(&in_run, &within),
                "an agent above it does not have it",
                "an agent above it does not have them",
            );
            commands.entity(agent).insert(within);
        }
    }
}

/// What starting a tool call reads: the registered tools and the agents'
/// access to them.
#[derive(SystemParam)]
pub(crate) struct ToolStarts<'w, 's> {
    tools: Query<'w, 's, (Entity, &'static ToolDef, &'static Serves)>,
    defs: Query<'w, 's, &'static ToolDef>,
    agents: Query<'w, 's, Option<&'static ToolAccess>, With<AgentId>>,
}

impl ToolStarts<'_, '_> {
    /// The tool that runs `call` for `agent`, or why the kernel refuses
    /// it: no agent, no tool of its name is registered, the agent may not
    /// use it (a refusal, `Denied`), or its arguments do not fit the tool's
    /// parameters; with the refusal, whether the agent's request offers a
    /// tool of that name, served or not.
    pub(crate) fn tool(
        &self,
        call: &ToolCall,
        agent: Option<Entity>,
    ) -> Result<(Entity, &Serves), (ErrorReport, bool)> {
        let name = call.function.name.as_str();
        let tool_error = |kind, why| ErrorReport::new(ErrorKind::Tool(kind), why);
        let Some(access) = agent.and_then(|agent| self.agents.get(agent).ok()) else {
            let why = "a tool call needs an agent".to_owned();
            return Err((tool_error(ToolErrorKind::NotFound, why), false));
        };
        let missing = |kind| {
            let names: Vec<_> = access
                .into_iter()
                .flat_map(|access| offered(self.defs.iter(), access))
                .map(|def| def.0.name.as_str())
                .collect();
            let named = names.contains(&name);
            let why = unknown_tool_feedback(name, names);
            (ErrorReport::new(kind, why), named)
        };
        let Some((tool, def, serves)) = self
            .tools
            .iter()
            .find(|(_, def, _)| def.0.name.as_str() == name)
        else {
            return Err(missing(ErrorKind::Tool(ToolErrorKind::NotFound)));
        };
        if !access.is_some_and(|access| access.allows(name)) {
            let (report, named) = missing(ErrorKind::Denied);
            return Err((report.refused(), named));
        }
        if let Some(why) = arguments_refusal(&def.0.parameters, call) {
            return Err((tool_error(ToolErrorKind::InvalidArgs, why), false));
        }
        Ok((tool, serves))
    }
}

/// How many calls of one unavailable tool name in a turn fail that turn:
/// rig's `[tools] max_unavailable_calls`, three by default, so a model that
/// keeps calling a tool it does not have stops rather than looping.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnavailableCalls(pub NonZeroU32);

impl Default for UnavailableCalls {
    fn default() -> Self {
        Self(NonZeroU32::new(3).unwrap_or(NonZeroU32::MIN))
    }
}

/// Unavailable names called during this turn, including calls between successes.
#[derive(Component, Default)]
pub(crate) struct MissingTools(HashMap<String, u32>);

/// Answers each admitted tool call that has not started, held or not,
/// that the kernel refuses ([`ToolStarts`]), unless it is decided: after
/// the answers from a record and before every gate, so no gate sees it,
/// and one after the gates reads its [`Outcome`]. Run on every pass, so
/// what changed since, such as the agent's [`ToolAccess`], counts. A call a
/// restart [`Interrupted`] is not one to start: it is answered as cut short,
/// whatever tools there are now.
pub(crate) fn refuse_calls(
    calls: Query<
        (
            Entity,
            &ToolRequest,
            &Decision,
            Option<&ForAgent>,
            Option<&CallOf>,
        ),
        (
            With<Admitted>,
            Without<Started>,
            Without<Outcome>,
            Without<Settled>,
            Without<SupersededBy>,
            Without<Interrupted>,
        ),
    >,
    tools: ToolStarts,
    most: Res<UnavailableCalls>,
    mut turns: Query<&mut MissingTools>,
    mut commands: Commands,
) {
    for (entity, ToolRequest { call }, decision, agent, turn) in &calls {
        if decision.is_decided() {
            continue;
        }
        if let Err((report, offered)) = tools.tool(call, agent.map(|agent| agent.0)) {
            if matches!(
                report.kind,
                ErrorKind::Tool(ToolErrorKind::NotFound) | ErrorKind::Denied
            ) && let Some(&CallOf(turn)) = turn
                && agent.is_some()
                // A name the request offers is the kernel's to answer for.
                && !offered
                && let Ok(mut missing) = turns.get_mut(turn)
            {
                let name = call.function.name.as_str();
                let count = missing.0.entry(name.to_owned()).or_default();
                *count += 1;
                // It fails only this turn, so the agent's subagents go on.
                if *count >= most.0.get() {
                    let why = format!(
                        "the model kept calling `{name}`, which is not one of its tools \
                         (`[tools] max_unavailable_calls` is {})",
                        most.0
                    );
                    fail(&mut commands, turn, TurnFailure::final_failure(why));
                }
            }
            commands
                .entity(entity)
                .try_insert_if_new(Outcome::new(Err(report)));
        }
    }
}
