//! Restoring a session from its agent logs at startup, then one reconcile
//! pass that settles what a crash left half done, with ordinary records, so
//! the next restore finds nothing left to fix. The session is read as
//! [`open_session`] reads it: strictly, refused whole before anything is
//! written when it cannot be read, a torn last line set aside; a retired
//! agent and the agents it spawned are not restored.
//!
//! An exit stops every running turn, so only a crash, or a turn a plugin
//! lets [`CarryOn`], leaves one unfinished. Its work is spawned as ordinary
//! stage entities marked [`Restored`], gated like any, and once every gate
//! had its say the kernel stops it as the user's stop does: nothing of it
//! runs and the model is told the request was stopped. A tool call that
//! had started or settled carries [`Interrupted`], which says how it is
//! answered. A plugin that carries the turn on, or asks someone first,
//! puts [`CarryOn`] on it again; it re-arms its own obligations from
//! observers of the saved components the restore inserts
//! (`On<Insert<MyWait>>`, before [`SessionRestored`] exists):
//!
//! ```
//! use rig_ecs::prelude::*;
//!
//! #[derive(Component)]
//! struct Unattended;
//!
//! // An unattended agent carries its work on after a crash.
//! fn carry_on(
//!     turns: Query<(Entity, &TurnOf), (With<Restored>, Without<CarryOn>)>,
//!     unattended: Query<(), With<Unattended>>,
//!     mut commands: Commands,
//! ) {
//!     for (turn, &TurnOf(agent)) in &turns {
//!         if unattended.contains(agent) {
//!             commands.entity(turn).insert(CarryOn);
//!         }
//!     }
//! }
//!
//! App::new().add_systems(AgentPass, carry_on.in_set(Stage::Gate));
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap};

use bevy_ecs::prelude::*;
use bevy_ecs::reflect::{AppTypeRegistry, ReflectComponent};
use bevy_log::{info, warn};
use bevy_reflect::prelude::ReflectDefault;
use bevy_reflect::serde::TypedReflectDeserializer;
use bevy_reflect::{Reflect, ReflectFromReflect, TypeRegistration, TypeRegistry};
use rig_core::conversation::pairing::placed;
use rig_core::conversation::{Aside, AsideId, Author, CallRef, Entry, StopCause};
use rig_core::effect::Decider;
use rig_core::message::{CallId, ToolCall};
use rig_core::tool::{ToolResult, ToolResultContext};
use rig_memory::Session;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use web_time::SystemTime;

use super::agent::{
    Agent, AgentId, CallOf, Calls, Conversation, Notice, SpawnedBy, Turn, TurnOf, TurnOutcome,
};
use super::effects::Effects;
use super::inbox::{Unsent, kept};
use super::session_log::{
    Opened, ReflectSaved, SessionLog, SessionRestored, SessionStore, open_session,
};
use super::stage::{Admitted, Decision, Effect, ForAgent, Holds, Outcome, Settled, Started};
use super::tools::{Footprint, InReply, ToolRequest};
use super::turn::{Stopper, TurnCall, not_finished};

/// The kind of the aside that marks a call that may change something from
/// its start, and any call once it settled, until its reply's results are
/// in.
const CALL_MARK: &str = "rig.call";

/// A `rig.call` aside's value. `at` is the call's place in its reply; a
/// mark saved without one is paired with a call by [`answered_by`].
///
/// [`answered_by`]: rig_core::conversation::pairing::answered_by
#[derive(Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum CallMark {
    /// The call started.
    Started {
        call: CallId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<CallRef>,
    },
    /// The call settled with `result`, having published `facts` (as a
    /// conversation keeps them), while its reply still ran.
    Settled {
        call: CallId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<CallRef>,
        result: ToolResult,
        #[serde(default, skip_serializing_if = "ToolResultContext::is_empty")]
        facts: ToolResultContext,
    },
}

/// On a restored call that had settled: what it published, as its mark
/// kept it, for its results' entry.
#[derive(Component, Clone, Debug)]
pub(crate) struct KeptFacts(pub(crate) ToolResultContext);

impl CallMark {
    fn call(&self) -> &CallId {
        match self {
            Self::Started { call, .. } | Self::Settled { call, .. } => call,
        }
    }

    fn at(&self) -> Option<CallRef> {
        match self {
            Self::Started { at, .. } | Self::Settled { at, .. } => *at,
        }
    }
}

/// The `rig.call` marks of `conversation`.
fn marks(conversation: &rig_core::conversation::Conversation) -> Vec<(AsideId, CallMark)> {
    conversation
        .asides()
        .filter_map(|(id, aside)| Some((id, aside.read(CALL_MARK)?)))
        .collect()
}

/// The mark of each of `calls`, the calls a reply still owes with their
/// places, among `marks`, in call order: the mark saved at its place for
/// its id, else, among the rest, the one [`placed`] pairs with it.
fn marked<'m>(
    calls: &[(CallRef, ToolCall)],
    marks: &'m [(AsideId, CallMark)],
) -> Vec<Option<&'m (AsideId, CallMark)>> {
    let calls: Vec<_> = calls.iter().map(|(at, call)| (*at, &call.id)).collect();
    let marks: Vec<_> = marks
        .iter()
        .map(|mark| (mark.1.call(), mark.1.at(), mark))
        .collect();
    placed(&calls, &marks)
}

/// Marks the call `call`, at its place `at`, started on `conversation`,
/// after its last entry, in place of a mark it had, such as one a restart
/// let run again.
pub(crate) fn mark_started(
    conversation: &mut rig_core::conversation::Conversation,
    (call, at): (&CallId, CallRef),
) {
    let after = conversation.entries().next_back().map(|entry| entry.id);
    let mark = CallMark::Started {
        call: call.clone(),
        at: Some(at),
    };
    let value = serde_json::to_value(mark).unwrap_or_default();
    let aside = Aside::new(CALL_MARK, Author::rig(), value).after(after);
    let had = marks(conversation)
        .into_iter()
        .find(|(_, mark)| mark.at() == Some(at));
    if let Some((id, _)) = had {
        conversation.replace_aside(id, aside);
    } else {
        conversation.add_aside(aside);
    }
}

/// Marks the call `call`, at its place `at`, settled with `result` and the
/// facts it published (`facts`, asked only for a new mark) on
/// `conversation`: in place of its started mark, else after its last
/// entry; a call marked settled already is left as it is.
pub(crate) fn mark_settled(
    conversation: &mut rig_core::conversation::Conversation,
    (call, at): (&CallId, CallRef),
    result: &ToolResult,
    facts: impl FnOnce() -> ToolResultContext,
) {
    let had = marks(conversation)
        .into_iter()
        .find(|(_, mark)| mark.at() == Some(at));
    if matches!(had, Some((_, CallMark::Settled { .. }))) {
        return;
    }
    let mark = CallMark::Settled {
        call: call.clone(),
        at: Some(at),
        result: result.clone(),
        facts: facts(),
    };
    let value = serde_json::to_value(mark).unwrap_or_default();
    match had {
        Some((id, _)) => {
            if let Some(aside) = conversation.aside(id).cloned() {
                conversation.replace_aside(id, Aside { value, ..aside });
            }
        }
        None => {
            let after = conversation.entries().next_back().map(|entry| entry.id);
            conversation.add_aside(Aside::new(CALL_MARK, Author::rig(), value).after(after));
        }
    }
}

/// Pushes `results`, an entry of tool results with what their calls
/// published, to `conversation`, and removes the marks of the calls no
/// longer owed a result.
pub(crate) fn commit_results(
    conversation: &mut rig_core::conversation::Conversation,
    results: impl Into<Entry>,
) {
    conversation.push(results.into());
    let pending = conversation.pending_calls();
    let marks = marks(conversation);
    let owed = marked(&pending, &marks);
    let owed: Vec<AsideId> = owed.into_iter().flatten().map(|(id, _)| *id).collect();
    for (id, _) in marks {
        if !owed.contains(&id) {
            conversation.remove_aside(id);
        }
    }
}

/// On a restored call that had started, or had finished, when the session
/// stopped: what its mark said. A stop answers it with its result
/// ([`Settled`](Self::Settled)) or as cut short after it started
/// ([`Started`](Self::Started)). In a turn a plugin lets [`CarryOn`], the
/// kernel answers it so after every gate, unless a plugin decided it
/// first, in Gate, or removed this, in Prepare, to let it run again as
/// ordinary work every gate sees. A plugin that must ask someone first
/// holds it ([`HoldOf`](super::stage::HoldOf)) and answers it later; the
/// kernel answers it once no hold is left and no plugin decided it. Not
/// [`ReadyToStart`](super::stage::ReadyToStart): no gate that holds or
/// asks for ordinary work sees it.
///
/// ```
/// use rig_ecs::prelude::*;
///
/// // Answers a restored call itself, with what the call left behind.
/// fn answer(mut calls: Query<(&ToolRequest, &Interrupted, &mut Decision), Without<Outcome>>) {
///     for (request, interrupted, mut decision) in &mut calls {
///         let answer = match interrupted {
///             Interrupted::Settled(result) => result.clone(),
///             Interrupted::Started => ToolResult::skipped("rerun it if it is still needed"),
///         };
///         decision.decide(Decider::plugin("crash-resume"), answer);
///     }
/// }
///
/// App::new().add_systems(AgentPass, answer.in_set(Stage::Gate));
/// ```
#[derive(Component, Clone, Debug)]
pub enum Interrupted {
    /// It started and had no result.
    Started,
    /// It settled with this result while its reply still ran.
    Settled(ToolResult),
}

/// On a turn that carries on across a restart, such as one whose model
/// call waits on a batch for hours, or a [`Restored`] one a plugin decides
/// about itself, such as by asking the user: an exit leaves it unended, for
/// the restart to spawn again as [`Restored`] work, and the kernel does not
/// stop it once restored. It is not saved: a plugin puts it on the
/// restored turn again, in Gate at the latest, in the pass the turn's work
/// is admitted. The kernel then takes it off, with [`Restored`], and the
/// turn goes on as any other, which the next exit stops unless a plugin
/// puts it on again.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CarryOn;

/// Decides each [`Restored`] turn in the pass its restored work is
/// admitted, once every gate had its say, before
/// [`GateSystems::After`](super::stage::GateSystems::After), so no one is
/// asked to approve its calls: one a plugin lets [`CarryOn`] goes on as an
/// ordinary turn, both taken off it; any other is stopped as the user's
/// stop does, for [`StopCause::Restarted`], but for its agent alone, so a
/// turn a plugin carries on below it is left to that plugin. Nothing of a
/// stopped turn runs and no model is called; each call keeps the result
/// the session kept, if it settled, and is otherwise answered as not run
/// or cut short.
pub(crate) fn stop_restored(
    turns: Query<(Entity, &TurnOf, &Calls, Has<CarryOn>), (With<Restored>, Without<TurnOutcome>)>,
    admitted: Query<(), (With<Restored>, Added<Admitted>)>,
    mut stopper: Stopper,
    mut commands: Commands,
) {
    let mut stopping = Vec::new();
    for (turn, &TurnOf(agent), calls, carried) in &turns {
        if !calls.iter().any(|call| admitted.contains(call)) {
            continue;
        }
        match carried {
            true => {
                commands.entity(turn).try_remove::<(Restored, CarryOn)>();
            }
            false => stopping.push(agent),
        }
    }
    stopper.stop_each(stopping, &StopCause::Restarted);
}

/// Answers each restored call still [`Interrupted`], undecided and unheld,
/// once every gate ran, as `rig-ecs`.
pub(crate) fn answer_interrupted(
    mut calls: Query<
        (&Interrupted, Option<&Footprint>, &mut Decision),
        (
            With<Admitted>,
            Without<Outcome>,
            Without<Started>,
            Without<Settled>,
            Without<Holds>,
        ),
    >,
) {
    for (interrupted, footprint, mut decision) in &mut calls {
        if decision.is_decided() {
            continue;
        }
        let result = match interrupted {
            Interrupted::Settled(result) => result.clone(),
            Interrupted::Started => {
                not_finished(&StopCause::Restarted.to_string(), true, footprint)
            }
        };
        decision.decide(Decider::plugin("rig-ecs"), result);
    }
}

/// The agents [`restore_session`] spawned, each with its depth, until
/// [`reconcile`] took them.
#[derive(Resource)]
pub(crate) struct RestoredAgents(Vec<(usize, Entity)>);

/// On the work a restore spawns for an agent a crash left mid-turn: its
/// turn, the turn's calls left without a result and its model calls, and
/// the messages in its inbox. Gate sees each call as it sees new work; then
/// the kernel stops the turn unless a plugin opted in with [`CarryOn`], and
/// takes this off a turn that goes on. A message is accepted already
/// ([`Started`]): it goes with the agent's next model call, not a restored
/// one, or, to an idle agent, is [`Unsent`].
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Default)]
pub struct Restored;

/// Spawns the agents of the session's logs, with their conversations and
/// saved components, links each agent to the agent that spawned it,
/// restores the saved resources, and starts logging. The session is the
/// one [`open_session`] read, or, when only a [`SessionStore`] was
/// inserted, the one this opens; a session it refuses is not restored nor
/// logged to, with a notice. A saved value that does not load is skipped
/// with a notice, and its next save replaces it; one of a type no plugin of
/// this build saves stays in the session for a build that does, which only
/// the log says. What reading repaired is shown as a notice too.
pub(crate) fn restore_session(world: &mut World) {
    let session = match world.remove_resource::<Opened>() {
        Some(Opened(session)) => session,
        None => {
            let Some(SessionStore(store)) = world.remove_resource::<SessionStore>() else {
                return;
            };
            if let Err(failure) = open_session(world, store) {
                let refused = format!(
                    "The session cannot be resumed, so nothing of it is changed and this run is \
                     not saved: {failure}."
                );
                world.write_message(Notice::error(None, refused));
                return;
            }
            match world.remove_resource::<Opened>() {
                Some(Opened(session)) => session,
                None => return,
            }
        }
    };
    let Some(SessionLog(log)) = world.get_resource::<SessionLog>().cloned() else {
        return;
    };
    let mut notices: Vec<Notice> = session
        .repairs
        .iter()
        .map(|repair| Notice::warn(None, format!("While resuming the session: {repair}.")))
        .collect();
    let agents = populate_world(world, &session, &mut notices);
    let mut parents = world.query::<&SpawnedBy>();
    let parents = parents.query(world);
    let bound = agents.len();
    let restored = agents
        .into_iter()
        .map(|entity| {
            // A loop cannot happen, but a bound costs nothing.
            let depth = parents.iter_ancestors(entity).take(bound).count();
            (depth, entity)
        })
        .collect();
    // What restoring set off, such as connecting each model, is not logged.
    world.flush();
    log.start();
    world.insert_resource(RestoredAgents(restored));
    world.insert_resource(SessionRestored {
        repairs: session.repairs,
    });
    for notice in notices {
        world.write_message(notice);
    }
}

/// Projects active agents, conversations, saved components and resources into
/// an inert inspection `World`. Register the saved types and keys there, but
/// do not install `AgentPlugin` or other effectful insert observers.
/// Unreadable saved values are skipped with a warning. No store is attached,
/// no logger is started and no interrupted work is reconciled.
///
/// ```
/// use rig_ecs::{prelude::World, restore::project_session};
/// use rig_memory::{MemoryStore, Session};
///
/// let snapshot = Session::as_of(&MemoryStore::default(), 10)?;
/// let agents = project_session(&mut World::new(), &snapshot);
/// assert!(agents.is_empty());
/// # Ok::<(), rig_memory::SessionError>(())
/// ```
pub fn project_session(world: &mut World, session: &Session) -> Vec<Entity> {
    let mut notices = Vec::new();
    let agents = populate_world(world, session, &mut notices);
    for notice in notices {
        warn!("{}", notice.text);
    }
    agents
}

fn populate_world(world: &mut World, session: &Session, notices: &mut Vec<Notice>) -> Vec<Entity> {
    let registry = world.get_resource::<AppTypeRegistry>().cloned();
    let registry = registry.unwrap_or_default();
    let registry = registry.read();
    let keys = world.get_resource::<SavedKeys>().cloned();
    let keys = keys.unwrap_or_default();
    let skipped = |what: &str, key: &str, unread: Unread| match unread {
        Unread::Unsaved => {
            info!("kept saved {what} `{key}` unread: no plugin saves it in this build");
            None
        }
        Unread::Failed(failure) => Some(Notice::error(
            None,
            format!("Skipped saved {what} `{key}`: {failure}; its next save replaces it."),
        )),
    };
    for (key, value) in &session.saved {
        let restored = read_saved(&keys, &registry, key, value).and_then(|(component, value)| {
            let mut resource = resource_entity(world, component).map_err(Unread::Failed)?;
            component.insert(&mut resource, value.as_partial_reflect(), &registry);
            Ok(())
        });
        if let Err(unread) = restored {
            notices.extend(skipped("resource", key, unread));
        }
    }
    let mut entities = HashMap::new();
    let mut links = Vec::new();
    for agent in session.active_agents() {
        let conversation = Conversation(agent.conversation.clone());
        let id = AgentId(agent.id.clone());
        let mut read = Vec::new();
        for (key, value) in &agent.saved {
            match read_saved(&keys, &registry, key, value) {
                Ok(value) => read.push(value),
                Err(unread) => notices.extend(skipped("component", key, unread)),
            }
        }
        let mut spawned = world.spawn((Agent::new(), id.clone(), conversation));
        for (component, value) in read {
            component.insert(&mut spawned, value.as_partial_reflect(), &registry);
        }
        let entity = spawned.id();
        entities.insert(id.0, entity);
        links.push((entity, agent.parent.as_deref()));
    }
    for (child, parent) in &links {
        if let Some(&parent) = parent.and_then(|parent| entities.get(parent))
            && let Ok(mut child) = world.get_entity_mut(*child)
        {
            child.insert(SpawnedBy::new(parent));
        }
    }
    links.into_iter().map(|(entity, _)| entity).collect()
}

/// The stable keys saved types are logged and restored under instead of
/// their type paths, such as `goals.goal` (rig-harness
/// `AppKeepsExt::saved_as`), and which of them are listed: copied into the
/// session's listing (rig-memory's `SessionMeta::listed`) as they change.
#[derive(Resource, Default, Debug, Clone, PartialEq, Eq)]
pub struct SavedKeys {
    /// Each key by type path.
    keys: BTreeMap<String, String>,
    /// Each type path by key.
    paths: BTreeMap<String, String>,
    /// The listed keys.
    listed: BTreeSet<String>,
}

impl SavedKeys {
    /// Saves the type of path `path` under `key`; again for the same pair
    /// it does nothing.
    ///
    /// # Errors
    ///
    /// Recording nothing, when another type has `key` or the type has
    /// another key.
    pub fn add(&mut self, path: &str, key: &str) -> Result<(), String> {
        match (self.paths.get(key), self.keys.get(path)) {
            (Some(taken), _) if taken != path => {
                Err(format!("the saved key `{key}` is taken by `{taken}`"))
            }
            (_, Some(other)) if other != key => {
                Err(format!("`{path}` is saved under `{other}` already"))
            }
            _ => {
                self.keys.insert(path.to_owned(), key.to_owned());
                self.paths.insert(key.to_owned(), path.to_owned());
                Ok(())
            }
        }
    }

    /// Lists `key`'s values in the session's listing.
    pub fn list(&mut self, key: &str) {
        self.listed.insert(key.to_owned());
    }

    /// The key the type of path `path` is saved under, when it has one.
    pub fn key(&self, path: &str) -> Option<&str> {
        self.keys.get(path).map(String::as_str)
    }

    /// The path of the type saved under `key`, when one is.
    pub fn path(&self, key: &str) -> Option<&str> {
        self.paths.get(key).map(String::as_str)
    }

    /// Whether `key`'s values are listed.
    pub fn is_listed(&self, key: &str) -> bool {
        self.listed.contains(key)
    }

    /// The listed keys.
    pub fn listed(&self) -> &BTreeSet<String> {
        &self.listed
    }
}

/// The saved value `saved` of `key` (a stable key of `keys`, or a type
/// path), reflected as its type, with the reflection that inserts it.
///
/// # Errors
///
/// Why it is not read ([`Unread`]).
fn read_saved<'r>(
    keys: &SavedKeys,
    registry: &'r TypeRegistry,
    key: &str,
    saved: &Value,
) -> Result<(&'r ReflectComponent, Box<dyn Reflect>), Unread> {
    let path = keys.path(key).unwrap_or(key);
    let (registration, component) = saved_type(path, registry)?;
    let value = reflected(registration, saved, registry).map_err(Unread::Failed)?;
    Ok((component, value))
}

/// `value` reflected as the type of `registration`.
fn reflected(
    registration: &TypeRegistration,
    value: &Value,
    registry: &TypeRegistry,
) -> Result<Box<dyn Reflect>, String> {
    let reflected = rig_core::json_utils::from_value_seed(
        TypedReflectDeserializer::new(registration, registry),
        value,
    )
    .map_err(|failure| format!("its saved value no longer fits: {failure}"))?;
    registration
        .data::<ReflectFromReflect>()
        .and_then(|from| from.from_reflect(&*reflected))
        .ok_or_else(|| "its saved value no longer fits".to_owned())
}

/// Why a saved value is not restored.
#[derive(Debug)]
pub(crate) enum Unread {
    /// No plugin of this build saves its type, such as one turned off.
    Unsaved,
    /// It does not load as its type, with why.
    Failed(String),
}

/// The registration of the saved component of the type path
/// `path`, with the reflection that inserts and removes it.
pub(crate) fn saved_type<'r>(
    path: &str,
    registry: &'r TypeRegistry,
) -> Result<(&'r TypeRegistration, &'r ReflectComponent), Unread> {
    let registration = registry
        .get_with_type_path(path)
        .filter(|registration| registration.data::<ReflectSaved>().is_some())
        .ok_or(Unread::Unsaved)?;
    let component = registration.data::<ReflectComponent>();
    let component =
        component.ok_or_else(|| Unread::Failed("it is not a reflected component".to_owned()))?;
    Ok((registration, component))
}

/// The entity of the resource `component` reflects: the one its plugin
/// inserted, else a new one, which the resource's insert makes its own.
pub(crate) fn resource_entity<'w>(
    world: &'w mut World,
    component: &ReflectComponent,
) -> Result<EntityWorldMut<'w>, String> {
    let id = component.register_component(world);
    let entity = match world.resource_entities().get(id) {
        Some(entity) => entity,
        None => world.spawn_empty().id(),
    };
    world
        .get_entity_mut(entity)
        .map_err(|failure| failure.to_string())
}

/// Spawns what the restored agents left half done, parents before the
/// agents they spawned, as [`Restored`] work: a turn whose reply is every
/// tool call without a result, each marked [`Interrupted`] as its mark
/// says, or that calls the model when the conversation ends in the user's
/// message that was not halted, or in a full set of tool results.
pub(crate) fn reconcile(world: &mut World) {
    let Some(RestoredAgents(mut agents)) = world.remove_resource::<RestoredAgents>() else {
        return;
    };
    agents.sort_by_key(|&(depth, _)| depth);
    for (_, agent) in agents {
        if let Err(error) = world.run_system_cached_with(carry_on_restored, agent) {
            warn!("could not reconcile a restored agent: {error}");
        }
    }
}

/// Spawns one restored agent's work, as [`reconcile`] says, removes the
/// marks of calls that have a result, and puts back the messages its inbox
/// kept. The calls are a reply of a fresh effect id, as the model call
/// that asked for them is gone.
fn carry_on_restored(
    In(agent): In<Entity>,
    mut agents: Query<&mut Conversation>,
    effects: Res<Effects>,
    mut commands: Commands,
) {
    let Ok(mut conversation) = agents.get_mut(agent) else {
        return;
    };
    let pending = conversation.pending_calls();
    let idle = pending.is_empty() && !conversation.awaits_model();
    let marks = marks(&conversation);
    let owed = marked(&pending, &marks);
    for (id, _) in &marks {
        if !owed.iter().flatten().any(|(owed, _)| owed == id) {
            conversation.remove_aside(*id);
        }
    }
    if !pending.is_empty() {
        let reply = effects.next_id();
        let state = Turn {
            reply: Some(reply),
            ..Turn::default()
        };
        let turn = commands.spawn((TurnOf(agent), state, Restored)).id();
        for ((at, call), mark) in pending.into_iter().zip(owed) {
            let interrupted = mark.map(|(_, mark)| match mark {
                CallMark::Started { .. } => (Interrupted::Started, None),
                CallMark::Settled { result, facts, .. } => (
                    Interrupted::Settled(result.clone()),
                    Some(KeptFacts(facts.clone())),
                ),
            });
            let mut restored = commands.spawn((
                ToolRequest { call },
                InReply::new(at),
                Effect::with_parent_id(Some(reply)),
                CallOf(turn),
                ForAgent(agent),
                Restored,
            ));
            if let Some((interrupted, facts)) = interrupted {
                restored.insert(interrupted);
                if let Some(facts) = facts {
                    restored.insert(facts);
                }
            }
        }
    } else if conversation.awaits_model() {
        let turn = commands.spawn((TurnOf(agent), Restored)).id();
        commands.spawn((TurnCall, CallOf(turn), ForAgent(agent), Restored));
    }
    let at = SystemTime::now();
    for (mark, message) in kept(&conversation) {
        let mut message =
            commands.spawn((message, ForAgent(agent), Started { at }, Restored, mark));
        if idle {
            message.insert(Unsent { ended: None });
        }
    }
}

#[cfg(test)]
mod tests;
