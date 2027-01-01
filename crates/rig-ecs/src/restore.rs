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
//! had settled comes back [`Settled`], with the result it has; one that had
//! only started carries [`Interrupted`]. A plugin that carries the turn on, or asks someone first,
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
use bevy_ecs::world::error::EntityMutableFetchError;
use bevy_log::{info, warn};
use bevy_reflect::prelude::ReflectDefault;
use bevy_reflect::serde::TypedReflectDeserializer;
use bevy_reflect::{Reflect, ReflectFromReflect, TypeRegistration, TypeRegistry};
use rig_core::conversation::pairing::placed;
use rig_core::conversation::{Aside, AsideId, Author, CallRef, Entry, StopCause};
use rig_core::effect::Decider;
use rig_core::message::{CallId, ToolCall};
use rig_core::tool::{ToolResult, ToolResultContext};
use rig_memory::{SavedAgent, Session};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use web_time::SystemTime;

use super::agent::{Agent, AgentId, Conversation, Notice, SpawnedBy, Turn, TurnOf, TurnOutcome};
use super::effects::Effects;
use super::inbox::{InboxGate, Unanswered, finish_moves, kept};
use super::session_log::{
    Opened, ReflectSaved, SessionLog, SessionRestored, SessionStore, open_session,
};
use super::stage::{
    Decision, ForAgent, Outcome, PendingDecision, Published, Resolution, Settled, Started,
};
use super::tools::{OriginalCall, ResultFilter, ToolRequest};
use super::turn::{Stopper, lost_in_background, not_finished, turn_call};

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

impl CallMark {
    fn slot(&self) -> (&CallId, Option<CallRef>) {
        match self {
            Self::Started { call, at } | Self::Settled { call, at, .. } => (call, *at),
        }
    }
}

/// The `rig.call` marks of `conversation`.
fn marks(
    conversation: &rig_core::conversation::Conversation,
) -> impl Iterator<Item = (AsideId, CallMark)> {
    conversation
        .asides()
        .filter_map(|(id, aside)| Some((id, aside.read(CALL_MARK)?)))
}

/// Pairs pending calls with marks in reply order and removes marks no
/// longer owed. An old mark without a position still pairs by call id.
fn reconcile_marks(
    conversation: &mut rig_core::conversation::Conversation,
    pending: &[(CallRef, ToolCall)],
) -> impl Iterator<Item = Option<CallMark>> + use<> {
    let mut marks: Vec<_> = marks(conversation).map(Some).collect();
    let calls: Vec<_> = pending.iter().map(|(at, call)| (*at, &call.id)).collect();
    let mut items = Vec::with_capacity(marks.len());
    for (i, (_, mark)) in marks.iter().flatten().enumerate() {
        let (id, at) = mark.slot();
        items.push((id, at, i));
    }
    let owed = placed(&calls, &items);
    for (i, (id, _)) in marks.iter().flatten().enumerate() {
        if !owed.contains(&Some(i)) {
            conversation.remove_aside(*id);
        }
    }
    // Each position is unique, so the restored entity can take its result and facts.
    owed.into_iter()
        .map(move |i| Some(marks.get_mut(i?)?.take()?.1))
}

/// Position, aside and settlement status of each valid positioned mark.
fn positions(conversation: &Conversation) -> impl Iterator<Item = (CallRef, AsideId, bool)> {
    marks(conversation).filter_map(|(id, mark)| {
        Some((mark.slot().1?, id, matches!(mark, CallMark::Settled { .. })))
    })
}

/// Writes starts or lazy settlements in caller order. For a batch, select the
/// first valid mark per requested position before writing any new ones.
pub(crate) fn mark_calls<'a, F: Fn() -> (ToolResult, ToolResultContext)>(
    agents: &mut Query<&mut Conversation>,
    calls: impl Iterator<Item = (Entity, &'a OriginalCall, Option<F>)> + Clone,
) {
    let mut probe = calls.clone();
    if probe.next().is_none() {
        return;
    }
    let mut selected = HashMap::<Entity, HashMap<CallRef, _>>::new();
    if probe.next().is_some() {
        for (agent, call, _) in calls.clone() {
            selected.entry(agent).or_default().insert(call.at, None);
        }
        for (&agent, slots) in &mut selected {
            let Ok(conversation) = agents.get(agent) else {
                continue;
            };
            let mut missing = slots.len();
            for (at, id, settled) in positions(conversation) {
                if let Some(slot) = slots.get_mut(&at).filter(|slot| slot.is_none()) {
                    *slot = Some((id, settled));
                    missing -= 1;
                    if missing == 0 {
                        break;
                    }
                }
            }
        }
    }
    for (agent, original, answer) in calls {
        let Ok(conversation) = agents.get_mut(agent) else {
            continue;
        };
        let conversation = conversation.into_inner();
        // Singles need no index. At saturation an earlier addition can
        // overwrite the selected aside, so look it up live as well.
        let had = selected
            .get_mut(&agent)
            .and_then(|slots| slots.remove(&original.at))
            .filter(|had| had.is_none_or(|(id, _)| id.get() != u64::MAX))
            .unwrap_or_else(|| {
                positions(conversation)
                    .find_map(|(at, id, done)| (at == original.at).then_some((id, done)))
            });
        if answer.is_some() && matches!(had, Some((_, true))) {
            continue;
        }
        write_mark(conversation, original, answer, had.map(|(id, _)| id));
    }
}

fn write_mark(
    conversation: &mut rig_core::conversation::Conversation,
    original: &OriginalCall,
    settled: Option<impl Fn() -> (ToolResult, ToolResultContext)>,
    had: Option<AsideId>,
) {
    let call = original.id.clone();
    let at = Some(original.at);
    let mark = match &settled {
        Some(answer) => {
            let (result, facts) = answer();
            CallMark::Settled {
                call,
                at,
                result,
                facts,
            }
        }
        None => CallMark::Started { call, at },
    };
    let value = serde_json::to_value(mark).unwrap_or_default();
    if let Some(id) = had
        && settled.is_some()
    {
        if let Some(aside) = conversation.aside(id).cloned() {
            conversation.replace_aside(id, Aside { value, ..aside });
        }
        return;
    }
    let after = conversation.entries().next_back().map(|entry| entry.id);
    let aside = Aside::new(CALL_MARK, Author::rig(), value).after(after);
    if let Some(id) = had {
        conversation.replace_aside(id, aside);
    } else {
        conversation.add_aside(aside);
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
    if conversation
        .asides()
        .rev()
        .any(|(_, aside)| aside.kind == CALL_MARK)
    {
        let pending = conversation.pending_calls();
        let _ = reconcile_marks(conversation, &pending);
    }
}

/// On a restored call that had started when the session stopped, and left no
/// result: it, or its replacement, may have changed something. A call that
/// had settled is no such call: it comes back [`Settled`] with its
/// [`Outcome`], and nobody answers it again. A stop answers this one as cut
/// short after it started. In a turn a plugin lets [`CarryOn`], the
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
/// fn answer(mut calls: Query<&mut Decision, (With<Interrupted>, Without<Outcome>)>) {
///     for mut decision in &mut calls {
///         let answer = ToolResult::skipped("rerun it if it is still needed");
///         decision.decide(Decider::plugin("crash-resume"), answer);
///     }
/// }
///
/// App::new().add_systems(AgentPass, answer.in_set(Stage::Gate));
/// ```
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Interrupted;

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

/// Decides each [`Restored`] turn that has not failed or stopped, also one a
/// plugin proposes an answer for, whatever took the place of its calls, once
/// every gate had its say, before
/// [`GateSystems::After`](super::stage::GateSystems::After), so no one is
/// asked to approve its calls: one a plugin lets [`CarryOn`] goes on as an
/// ordinary turn, both taken off it; any other is stopped as the user's
/// stop does, for [`StopCause::Restarted`], but for its agent alone, so a
/// turn a plugin carries on below it is left to that plugin. Nothing of a
/// stopped turn runs and no model is called; each call keeps the result
/// the session kept, if it settled, and is otherwise answered as not run
/// or cut short.
pub(crate) fn stop_restored(
    turns: Query<(Entity, &TurnOf, Has<CarryOn>, Option<&TurnOutcome>), With<Restored>>,
    mut stopper: Stopper,
    mut commands: Commands,
) {
    let mut stopping = Vec::new();
    for (turn, &TurnOf(agent), carried, ending) in &turns {
        if ending.is_some_and(TurnOutcome::is_stopping) {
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
    mut calls: Query<&mut Decision, (With<Interrupted>, PendingDecision)>,
) {
    for mut decision in &mut calls {
        if decision.is_decided() {
            continue;
        }
        // The mark is for a possible write, even if the original only reads.
        let result = not_finished(&StopCause::Restarted.to_string(), true, None);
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
/// takes this off a turn that goes on. A message its agent had accepted is
/// [`Started`]: it goes with the agent's next model call, not a restored
/// one, or, to an idle agent, is settled as what a turn ended without sending.
/// One an exit caught before that is new work to Gate, but starts no turn;
/// the user's own goes back to the input.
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
    if !world.contains_resource::<Opened>() {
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
    }
    let Some(Opened(mut session)) = world.remove_resource::<Opened>() else {
        return;
    };
    let Some(SessionLog(log)) = world.get_resource::<SessionLog>().cloned() else {
        return;
    };
    let mut notices: Vec<Notice> = session
        .repairs
        .iter()
        .map(|repair| Notice::warn(None, format!("While resuming the session: {repair}.")))
        .collect();
    // Writer::open already removed retired agents and their descendants.
    let active = session.agents.iter_mut().map(|agent| {
        let conversation = std::mem::take(&mut agent.conversation);
        (&*agent, Conversation(conversation))
    });
    let agents = populate_world(world, &session.saved, active, &mut notices);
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
    world.write_message_batch(notices);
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
    let active = session
        .active_agents()
        .map(|a| (a, Conversation(a.conversation.clone())));
    let agents = populate_world(world, &session.saved, active, &mut notices);
    for notice in notices {
        warn!("{}", notice.text);
    }
    agents
}

fn populate_world<'a>(
    world: &mut World,
    saved: &BTreeMap<String, Value>,
    agents: impl Iterator<Item = (&'a SavedAgent, Conversation)>,
    notices: &mut Vec<Notice>,
) -> Vec<Entity> {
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
        failure => Some(Notice::error(
            None,
            format!("Skipped saved {what} `{key}`: {failure}; its next save replaces it."),
        )),
    };
    for (key, value) in saved {
        let restored = read_saved(&keys, &registry, key, value).and_then(|(component, value)| {
            let mut resource = resource_entity(world, component)?;
            component.insert(&mut resource, value.as_partial_reflect(), &registry);
            Ok(())
        });
        if let Err(unread) = restored {
            notices.extend(skipped("resource", key, unread));
        }
    }
    let mut entities = HashMap::new();
    let mut links = Vec::new();
    for (agent, conversation) in agents {
        let mut read = Vec::new();
        for (key, value) in &agent.saved {
            match read_saved(&keys, &registry, key, value) {
                Ok(value) => read.push(value),
                Err(unread) => notices.extend(skipped("component", key, unread)),
            }
        }
        let mut spawned = world.spawn((Agent::new(), AgentId(agent.id.clone()), conversation));
        for (component, value) in read {
            component.insert(&mut spawned, value.as_partial_reflect(), &registry);
        }
        let entity = spawned.id();
        entities.insert(agent.id.as_str(), entity);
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

/// Why [`SavedKeys::add`] recorded nothing.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SavedKeyTaken {
    /// Another type has the key.
    #[error("the saved key `{key}` is taken by `{by}`")]
    Key {
        /// The key asked for.
        key: String,
        /// The path of the type that has it.
        by: String,
    },
    /// The type has another key.
    #[error("`{path}` is saved under `{key}` already")]
    Type {
        /// The type's path.
        path: String,
        /// The key it has.
        key: String,
    },
}

impl SavedKeys {
    /// Saves the type of path `path` under `key`; again for the same pair
    /// it does nothing.
    ///
    /// # Errors
    ///
    /// Recording nothing, when another type has `key` or the type has
    /// another key.
    pub fn add(&mut self, path: &str, key: &str) -> Result<(), SavedKeyTaken> {
        match (self.paths.get(key), self.keys.get(path)) {
            (Some(taken), _) if taken != path => Err(SavedKeyTaken::Key {
                key: key.to_owned(),
                by: taken.clone(),
            }),
            (_, Some(other)) if other != key => Err(SavedKeyTaken::Type {
                path: path.to_owned(),
                key: other.clone(),
            }),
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
    let (registration, component) = saved_type(Some(keys), key, registry)?;
    let seed = TypedReflectDeserializer::new(registration, registry);
    let reflected = rig_core::json_utils::from_value_seed(seed, saved).map_err(Unread::Json)?;
    let value = registration
        .data::<ReflectFromReflect>()
        .and_then(|from| from.from_reflect(&*reflected))
        .ok_or(Unread::Unfit)?;
    Ok((component, value))
}

/// Why a saved value is not restored.
#[derive(Debug, thiserror::Error)]
pub(crate) enum Unread {
    /// No plugin of this build saves its type, such as one turned off.
    #[error("no plugin saves it in this build")]
    Unsaved,
    /// It does not deserialize as its type.
    #[error("its saved value no longer fits: {0}")]
    Json(#[source] serde_json::Error),
    /// Its type cannot be made from what it deserialized to.
    #[error("its saved value no longer fits")]
    Unfit,
    /// Its type is saved, but does not reflect `Component`.
    #[error("it is not a reflected component")]
    NotComponent,
    /// The entity of its resource cannot be changed.
    #[error(transparent)]
    Entity(#[from] EntityMutableFetchError),
}

/// Resolves a stable key or type path to a saved component.
pub(crate) fn saved_type<'r>(
    keys: Option<&SavedKeys>,
    key: &str,
    registry: &'r TypeRegistry,
) -> Result<(&'r TypeRegistration, &'r ReflectComponent), Unread> {
    let path = keys.and_then(|keys| keys.path(key)).unwrap_or(key);
    let registration = registry
        .get_with_type_path(path)
        .filter(|registration| registration.data::<ReflectSaved>().is_some())
        .ok_or(Unread::Unsaved)?;
    let component = registration.data::<ReflectComponent>();
    Ok((registration, component.ok_or(Unread::NotComponent)?))
}

/// The entity of the resource `component` reflects: the one its plugin
/// inserted, else a new one, which the resource's insert makes its own.
pub(crate) fn resource_entity<'w>(
    world: &'w mut World,
    component: &ReflectComponent,
) -> Result<EntityWorldMut<'w>, EntityMutableFetchError> {
    let id = component.register_component(world);
    let entity = match world.resource_entities().get(id) {
        Some(entity) => entity,
        None => world.spawn_empty().id(),
    };
    world.get_entity_mut(entity)
}

/// Spawns what the restored agents left half done, parents before the
/// agents they spawned, as [`Restored`] work: a turn whose reply is every
/// tool call without a result, each [`Settled`] or [`Interrupted`] as its
/// mark says, or that calls the model when the conversation ends in the user's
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
/// kept. It is told once of each call that went on in the background and is
/// gone ([`lost_in_background`]). The calls are a reply of a fresh effect id,
/// as the model call that asked for them is gone.
fn carry_on_restored(
    In(agent): In<Entity>,
    mut agents: Query<(&AgentId, &mut Conversation)>,
    effects: Res<Effects>,
    filter: Option<Res<ResultFilter>>,
    gate: Option<Res<InboxGate>>,
    mut commands: Commands,
) {
    let Ok((id, mut conversation)) = agents.get_mut(agent) else {
        return;
    };
    if let Some(gate) = gate {
        finish_moves(&mut conversation, &gate);
    }
    let pending = conversation.pending_calls();
    let owed = reconcile_marks(&mut conversation, &pending);
    if !pending.is_empty() {
        let reply = effects.next_id();
        let state = Turn {
            reply: Some(reply),
            ..Turn::default()
        };
        let turn = commands.spawn((TurnOf(agent), state, Restored)).id();
        for ((at, call), mark) in pending.into_iter().zip(owed) {
            let call = ToolRequest { call }.in_reply(at, reply, turn, agent);
            // Each at once, so no observer takes one for a call still open.
            match mark {
                Some(CallMark::Settled { result, facts, .. }) => {
                    let kept = Resolution::from(result);
                    let filtered = filter.as_deref().and_then(|filter| (filter.0)(&kept));
                    let outcome = Outcome::settled(filtered.unwrap_or(kept));
                    commands.spawn((call, Restored, Published(facts), outcome, Settled));
                }
                Some(CallMark::Started { .. }) => {
                    commands.spawn((call, Restored, Interrupted));
                }
                None => {
                    commands.spawn((call, Restored));
                }
            }
        }
    } else if conversation.awaits_model() {
        let turn = commands.spawn((TurnOf(agent), Restored)).id();
        commands.spawn((turn_call(turn, agent), Restored));
    }
    let at = SystemTime::now();
    let (mut texts, mut asides) = (Vec::new(), Vec::new());
    let inbox = kept(agent, id, &mut conversation);
    let waiting = inbox.iter().map(|(_, _, message)| message.author.clone());
    for message in lost_in_background(&conversation, &waiting.collect::<Vec<_>>()) {
        commands.spawn((message, ForAgent(agent), Restored));
    }
    for (mark, accepted, message) in inbox {
        if !accepted && message.author == Author::user() {
            texts.push(message.joined_text());
            asides.push(mark.id);
            continue;
        }
        let back = (message, ForAgent(agent), Restored, mark);
        match accepted {
            true => commands.spawn((back, Started { at })),
            false => commands.spawn(back),
        };
    }
    if !texts.is_empty() {
        let kept = asides;
        commands.entity(agent).insert(Unanswered { texts, kept });
    }
}

#[cfg(test)]
mod tests;
