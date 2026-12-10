//! The one way an agent is made. A [`Spawner`], or [`spawn`] with the world,
//! makes it from an [`Origin`] and an [`AgentSpec`]: what the spec leaves out
//! is the origin's. [`spawn_root`] makes a root from a bundle and cannot fail.
//!
//! ```
//! use rig_ecs::prelude::*;
//! use rig_ecs::spawn::{AgentSpec, Origin, Spawner};
//!
//! /// Each agent whose turn ended gets a reviewer below it.
//! fn add_reviewer(
//!     settled: On<Add<Settled>>,
//!     turns: Query<&ForAgent, With<TurnOutcome>>,
//!     mut spawner: Spawner,
//! ) {
//!     if let Ok(&ForAgent(agent)) = turns.get(settled.entity) {
//!         let spec = AgentSpec { name: "reviewer".into(), ..AgentSpec::default() };
//!         spawner.spawn(Origin::ChildOf(agent), spec).ok();
//!     }
//! }
//! # let _ = add_reviewer;
//! ```

use std::collections::HashSet;

use bevy_ecs::prelude::*;
use bevy_ecs::query::QueryData;
use bevy_ecs::system::{EntityCommands, SystemParam, SystemState};
use rig_core::effect::EffectId;
use rig_memory::{check_new_log_name, same_log_name};

use super::agent::{Agent, AgentId, EffectParent, NotYours, SpawnedBy, SystemPrompt, ToolAccess};
use super::caller::CallerCall;
use super::model::{Connection, ModelChoice, Models, ReasoningSetting};
use super::stage::Effect;
use super::tools::{HostsProgram, NoProgramTools, ToolDef, ToolRequest};

/// Where a new agent comes from: whose settings it takes, and where it goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// An agent nothing spawned, with the defaults.
    Root,
    /// A child of the agent: below it ([`SpawnedBy`]).
    ChildOf(Entity),
    /// Beside the agent, under its parent if any, such as its successor.
    Like(Entity),
}

/// What a new agent is given; each setting left out is its origin's, the
/// connection and reasoning setting with the model.
#[derive(Clone, Debug, Default)]
pub struct AgentSpec {
    /// Its name, shown in views; `agent` when empty.
    pub name: String,
    /// Its id, a fresh one when `None`.
    pub id: Option<AgentId>,
    /// A catalog model that calls tools, as `vendor/model`.
    pub model: Option<String>,
    /// An effort, such as `low`, which becomes its reasoning setting.
    /// Without one it has its origin's on its origin's model, and its
    /// model's default on another.
    pub effort: Option<String>,
    /// Its tools, by name: each a registered tool its origin keeps.
    pub tools: Option<Vec<String>>,
    /// Its own part of its system prompt.
    pub system_prompt: Option<String>,
    /// The effect its model calls are recorded under ([`EffectParent`]).
    pub under: Option<EffectId>,
}

/// Present when a plugin lets agents start agents of their own and talk to
/// them, as subagents do. A plugin that spawns agents for an agent, such as
/// a code mode, offers that only when it is here. The marker holds no data.
#[derive(Resource, Default, Debug)]
pub struct Subagents;

/// Why no agent was made.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SpawnRefused {
    /// The origin is not an agent.
    #[error("the agent to spawn from is gone")]
    NotAnAgent,
    /// An agent has the id asked for, or one differing only in letter case
    /// ([`same_log_name`]), or a spawn not applied yet asked for it first:
    /// on a disk that ignores case, the two would share one log.
    #[error("an agent with the id `{}` exists", .0.0)]
    IdTaken(AgentId),
    /// The id asked for cannot name a new agent log
    /// ([`check_new_log_name`]): it is empty, holds a `/` or `\`, is `.` or
    /// `..`, is longer than [`MAX_NEW_LOG_NAME`](rig_memory::MAX_NEW_LOG_NAME)
    /// bytes, or is the session's own log's name in any letter case.
    #[error("`{}` cannot name an agent's log", .0.0)]
    NotALogName(AgentId),
    /// A tool asked for is not one its origin keeps.
    #[error(transparent)]
    Tool(NotYours),
    /// The model or effort asked for cannot be used, for the reason given.
    #[error("{0}")]
    Model(String),
}

/// What a new agent takes from its origin.
#[derive(QueryData)]
struct Settings {
    model: Option<&'static ModelChoice>,
    effort: &'static ReasoningSetting,
    prompt: &'static SystemPrompt,
    access: &'static ToolAccess,
    connection: Option<&'static Connection>,
    under: Option<&'static EffectParent>,
    no_program_tools: Has<NoProgramTools>,
}

/// The ids of the agents whose spawn is queued and not applied yet, so a
/// second spawn asking for one is refused.
#[derive(Resource, Default)]
pub(crate) struct PendingIds(HashSet<AgentId>);

/// Makes agents from a system, by the rule of the [module](self).
#[derive(SystemParam)]
pub struct Spawner<'w, 's> {
    origins: Query<'w, 's, Settings, With<Agent>>,
    lineage: Query<'w, 's, &'static SpawnedBy>,
    ids: Query<'w, 's, &'static AgentId>,
    pending: ResMut<'w, PendingIds>,
    tools: Query<'w, 's, (&'static ToolDef, Has<HostsProgram>)>,
    effects: Query<
        'w,
        's,
        (
            &'static Effect,
            Has<CallerCall>,
            Option<&'static ToolRequest>,
        ),
    >,
    models: Option<Res<'w, Models>>,
    commands: Commands<'w, 's>,
}

impl Spawner<'_, '_> {
    /// Spawns an agent from `origin` with `spec`, and returns it to insert
    /// more; or why it may not be made. `On<Add<Agent>>` observers run
    /// before what is inserted on it afterwards, so what they must see,
    /// such as the id or model, goes in `spec`. The kernel sets no limit on
    /// how deep agents nest.
    pub fn spawn(
        &mut self,
        origin: Origin,
        spec: AgentSpec,
    ) -> Result<EntityCommands<'_>, SpawnRefused> {
        let (from, parent) = match origin {
            Origin::Root => (None, None),
            Origin::ChildOf(agent) => (Some(agent), Some(agent)),
            Origin::Like(agent) => (
                Some(agent),
                self.lineage.get(agent).ok().map(SpawnedBy::parent),
            ),
        };
        let from = from.map(|agent| self.origins.get(agent)).transpose();
        let from = from.map_err(|_| SpawnRefused::NotAnAgent)?;
        let id = spec.id.unwrap_or_default();
        if check_new_log_name(&id.0).is_err() {
            return Err(SpawnRefused::NotALogName(id));
        }
        let taken = |other: &AgentId| same_log_name(&other.0, &id.0);
        if self.pending.0.iter().any(taken) || self.ids.iter().any(taken) {
            return Err(SpawnRefused::IdTaken(id));
        }
        let model = from.as_ref().and_then(|from| from.model);
        let effort = from.as_ref().map(|from| *from.effort).unwrap_or_default();
        let fallback = Models::default();
        let models = self.models.as_deref().unwrap_or(&fallback);
        let (choice, effort) = ModelChoice::inherit(
            &models.0,
            (model, effort),
            spec.model.as_deref(),
            spec.effort.as_deref(),
        )
        .map_err(SpawnRefused::Model)?;
        let access = from
            .as_ref()
            .map(|from| from.access.clone())
            .unwrap_or_default();
        let access = match &spec.tools {
            None => access,
            Some(asked) => {
                let registered = self.tools.iter().map(|(def, _)| def.0.name.as_str());
                access
                    .grant(asked, registered)
                    .map_err(SpawnRefused::Tool)?
            }
        };
        let prompt = spec.system_prompt.map(SystemPrompt);
        let prompt = prompt.or_else(|| from.as_ref().map(|from| from.prompt.clone()));
        let same = choice.is_some() && choice.as_ref() == model;
        let connection = from
            .as_ref()
            .and_then(|from| from.connection)
            .filter(|_| same)
            .cloned();
        let inherited_no_program = from.as_ref().is_some_and(|from| from.no_program_tools);
        let under = spec
            .under
            .or(from.and_then(|from| from.under).map(|under| under.0));
        let no_program_tools = inherited_no_program || self.in_program_context(under);
        let name = match spec.name.is_empty() {
            true => "agent".to_owned(),
            false => spec.name,
        };
        // Each before `Agent`, so what observes a new agent sees it: the
        // connection before the model choice, so connecting keeps it, and
        // the parent after the id, so the agent's log opens naming it.
        self.pending.0.insert(id.clone());
        let mut agent = self.commands.spawn(id.clone());
        if let Some(connection) = connection {
            agent.insert(connection);
        }
        if let Some(choice) = choice {
            agent.insert(choice);
        }
        if let Some(parent) = parent {
            agent.insert(SpawnedBy::new(parent));
        }
        if let Some(under) = under {
            agent.insert(EffectParent(under));
        }
        if no_program_tools {
            agent.insert(NoProgramTools);
        }
        let prompt = prompt.unwrap_or_default();
        agent.insert((Agent::new(), Name::new(name), prompt, access, effort));
        let entity = agent.id();
        // Once the agent has its id, the world holds it.
        self.commands.queue(move |world: &mut World| {
            if let Some(mut pending) = world.get_resource_mut::<PendingIds>() {
                pending.0.remove(&id);
            }
        });
        Ok(self.commands.entity(entity))
    }

    /// Whether `under` lies inside a [`CallerCall`] or a [`HostsProgram`] tool
    /// effect in the current effect tree. The walk goes to the root however
    /// deep the tree is; a cycle, which no tree has, counts as inside, so a
    /// walk that cannot finish never grants program tools.
    fn in_program_context(&self, mut current: Option<EffectId>) -> bool {
        let mut seen = HashSet::new();
        while let Some(id) = current {
            if !seen.insert(id) {
                return true;
            }
            let Some((effect, is_caller, request)) =
                self.effects.iter().find(|(effect, _, _)| effect.id() == id)
            else {
                break;
            };
            if is_caller {
                return true;
            }
            if let Some(request) = request {
                let name = request.call.function.name.as_str();
                if self
                    .tools
                    .iter()
                    .any(|(def, hosts_program)| hosts_program && def.0.name.as_str() == name)
                {
                    return true;
                }
            }
            current = effect.parent;
        }
        false
    }
}

/// Spawns an agent from `origin` with `spec`, as a [`Spawner`] does, and
/// returns it; or why it may not be made.
pub fn spawn(world: &mut World, origin: Origin, spec: AgentSpec) -> Result<Entity, SpawnRefused> {
    world.init_resource::<PendingIds>();
    let mut state = SystemState::<Spawner>::new(world);
    let mut spawner = state.get_mut(world).map_err(|_| SpawnRefused::NotAnAgent)?;
    let spawned = spawner.spawn(origin, spec).map(|agent| agent.id());
    state.apply(world);
    spawned
}

/// Spawns a root agent (one nothing spawned) with `bundle`, such as its
/// [`AgentId`], [`ToolAccess`] or a plugin's own components, and returns it.
///
/// The bundle and [`Agent`] arrive in one insert, so every observer of it,
/// such as an `Insert<Name>` or an `Add<Agent>` one, sees the whole agent.
/// What the bundle leaves out has its default: the name `agent`, a fresh
/// id, and every tool, those registered later too. Pass `()` for an agent
/// with only the defaults. An `Add<Agent>` observer runs after the bundle
/// is on, so what it inserts replaces the bundle's.
///
/// ```
/// use rig_ecs::prelude::*;
/// use rig_ecs::spawn::spawn_root;
///
/// let mut world = World::new();
/// let agent = spawn_root(&mut world, AgentId("main".into())).id();
/// assert_eq!(world.get::<AgentId>(agent), Some(&AgentId("main".into())));
/// ```
pub fn spawn_root(world: &mut World, bundle: impl Bundle) -> EntityWorldMut<'_> {
    world.spawn((bundle, Agent::new()))
}

#[cfg(test)]
mod tests;
