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
use std::sync::LazyLock;

/// The number kept for the orchestrator, the root a plugin keeps above the
/// others. No other root gets it, whether or not an orchestrator runs.
pub const ORCHESTRATOR_SEAT: usize = 33;

/// The id of the orchestrator's agent in every session.
pub static ORCHESTRATOR_ID: LazyLock<AgentId> = LazyLock::new(|| AgentId("orchestrator".into()));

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
        if *id == *ORCHESTRATOR_ID {
            return Some(ORCHESTRATOR_SEAT);
        }
        self.0
            .iter()
            .position(|known| known.as_ref() == Some(id))
            .map(|index| index + 1)
    }

    /// Yield the orchestrator, then live roots in seat order, skipping retired and absent agents.
    /// Supply one value per live root, keyed by its unique session identity.
    pub fn numbered<'a, T>(
        &self,
        roots: impl IntoIterator<Item = (&'a AgentId, T)>,
    ) -> impl Iterator<Item = (usize, T)> {
        let mut live: HashMap<_, _> = roots.into_iter().collect();
        let first = live.remove(&*ORCHESTRATOR_ID);
        let first = first.map(|value| (ORCHESTRATOR_SEAT, value));
        let rest = self.0.iter().enumerate();
        first
            .into_iter()
            .chain(rest.filter_map(move |(at, id)| Some((at + 1, live.remove(id.as_ref()?)?))))
    }

    fn assign(&mut self, id: &AgentId) {
        if self.number(id).is_some() {
            return;
        }
        if self.0.len() + 1 == ORCHESTRATOR_SEAT {
            self.0.push(None);
        }
        self.0.push(Some(id.clone()));
    }

    /// Move a root that a session saved on the orchestrator's number to the
    /// next free one.
    fn clear_orchestrator_seat(&mut self) {
        let taken = self.0.get_mut(ORCHESTRATOR_SEAT - 1);
        if let Some(id) = taken.and_then(Option::take) {
            self.0.push(Some(id));
        }
    }

    /// Resolve a number to its session identity. Check that the root is still live.
    pub fn id(&self, number: usize) -> Option<&AgentId> {
        if number == ORCHESTRATOR_SEAT {
            return Some(&*ORCHESTRATOR_ID);
        }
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
        seats.clear_orchestrator_seat();
        for entity in pending {
            if let Ok(id) = roots.get(world, entity) {
                seats.assign(id);
            }
        }
    });
}

#[cfg(test)]
mod tests;
