//! Stable, one-based addresses for a session's top-level agents.
//!
//! ```
//! use rig_harness::{prelude::*, roster::{RosterPlugin, Seats}};
//!
//! let mut app = App::new();
//! app.add_plugins((AgentPlugin, RosterPlugin));
//! app.update();
//! assert!(app.world().resource::<Seats>().id(1).is_some());
//! ```

use crate::host::session::{MarkSaved, ResumeWithoutMessages};
use crate::prelude::*;
use std::collections::HashMap;

/// The first live root in saved seat order, independent of the view.
pub fn first_ordinary(world: &mut World) -> Option<Entity> {
    let mut roots = world.query_filtered::<(&AgentId, Entity), (With<Agent>, Without<SpawnedBy>)>();
    world
        .get_resource::<Seats>()?
        .numbered(roots.iter(world))
        .next()
        .map(|(_, entity)| entity)
}

/// Why the session kept an agent open.
#[derive(Debug, thiserror::Error)]
pub enum CloseError {
    /// Only a top-level agent can be closed directly.
    #[error("A sub-agent is closed with the agent that it works for.")]
    SubAgent,
    /// Every live session needs a top-level agent.
    #[error("It is the last agent of its session. Ctrl+B E ends the session.")]
    LastAgent,
    /// The plugin refused to close this agent, with a reason for the user.
    #[error("{0}")]
    Refused(String),
}

/// Closes an idle agent with its sub-agents, or says why it may not be closed. The plugin
/// that addresses the agents sets it, so that each view and each machine has one rule.
#[derive(Resource, Clone, Copy)]
pub struct Closes(pub fn(&mut World, Entity) -> Result<(), CloseError>);

/// Install before creating roots to preserve arrival order. At [`PostStartup`],
/// live roots keep their saved numbers. Unnumbered roots present at installation
/// get numbers in query order, then observed arrivals in arrival order.
/// After startup, roots get numbers on arrival. Retiring a numbered root leaves
/// a permanent hole.
pub struct RosterPlugin;

impl Plugin for RosterPlugin {
    fn build(&self, app: &mut App) {
        let mut agents = app.world_mut().query_filtered::<Entity, With<Agent>>();
        let arrivals = agents.iter(app.world()).collect();
        app.register_type::<Seats>()
            .init_resource::<Seats>()
            .insert_resource(Arrivals(arrivals))
            .add_observer(arrived)
            .add_observer(retired)
            .add_systems(PostStartup, startup)
            .add_systems(
                rig_ecs::Persist,
                keep_agents_session
                    .before(MarkSaved)
                    .run_if(resource_changed::<Seats>),
            );
    }
}

/// One-based, append only: a retired agent leaves its number occupied.
#[derive(Resource, Reflect, Default)]
#[reflect(Resource, Saved)]
// Keep the original session key when opening sessions saved by the multiplexer.
#[type_path = "rig_voice::roster"]
pub struct Seats(Vec<Option<AgentId>>);

impl Seats {
    /// The number assigned to this agent, if any.
    pub fn number(&self, id: &AgentId) -> Option<usize> {
        self.0
            .iter()
            .position(|known| known.as_ref() == Some(id))
            .map(|index| index + 1)
    }

    /// Yield live roots in seat order, skipping retired and absent agents.
    /// Supply one value per live root, keyed by its unique session identity.
    pub fn numbered<'a, T>(
        &self,
        roots: impl IntoIterator<Item = (&'a AgentId, T)>,
    ) -> impl Iterator<Item = (usize, T)> {
        let mut live: HashMap<_, _> = roots.into_iter().collect();
        self.0
            .iter()
            .enumerate()
            .filter_map(move |(at, id)| Some((at + 1, live.remove(id.as_ref()?)?)))
    }

    fn assign(&mut self, id: &AgentId) {
        if self.number(id).is_some() {
            return;
        }
        self.0.push(Some(id.clone()));
    }

    /// Resolve a number to its session identity. Check that the root is still live.
    pub fn id(&self, number: usize) -> Option<&AgentId> {
        self.0.get(number.checked_sub(1)?)?.as_ref()
    }
}

/// Restore spawns agents first and links children afterwards. Preserve arrival
/// order, but wait for those links before assigning startup seats.
#[derive(Resource)]
struct Arrivals(Vec<Entity>);

// A new session with only the initial agent still follows Rig's normal policy.
// Seat assignments survive reload even when no model has been called yet.
fn keep_agents_session(seats: Res<Seats>, mut commands: Commands) {
    if seats.0.len() > 1 {
        commands.insert_resource(ResumeWithoutMessages);
    }
}

fn arrived(
    added: On<Add<Agent>>,
    roots: Query<&AgentId, Without<SpawnedBy>>,
    pending: Option<ResMut<Arrivals>>,
    mut seats: ResMut<Seats>,
) {
    if let Some(mut pending) = pending {
        pending.0.push(added.entity);
    } else if let Ok(id) = roots.get(added.entity) {
        seats.assign(id);
    }
}

fn retired(retire: On<Retire>, agents: Query<&AgentId, With<Agent>>, mut seats: ResMut<Seats>) {
    if let Ok(id) = agents.get(retire.entity)
        && let Some(number) = seats.number(id)
        && let Some(slot) = seats.0.get_mut(number - 1)
    {
        *slot = None;
    }
}

fn startup(world: &mut World) {
    let Some(Arrivals(pending)) = world.remove_resource::<Arrivals>() else {
        return;
    };
    let mut roots = world.query_filtered::<&AgentId, (With<Agent>, Without<SpawnedBy>)>();
    world.resource_scope(|world, mut seats: Mut<Seats>| {
        for entity in pending {
            if let Ok(id) = roots.get(world, entity) {
                seats.assign(id);
            }
        }
    });
}

#[cfg(test)]
mod tests;
