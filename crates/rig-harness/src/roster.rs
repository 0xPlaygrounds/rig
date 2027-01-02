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
use bevy_reflect::prelude::{ReflectDeserialize, ReflectSerialize};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// The first live root in saved seat order, independent of the view.
pub fn first_ordinary(world: &mut World) -> Option<Entity> {
    let mut roots = world.query_filtered::<(&AgentId, Entity), (With<Agent>, Without<SpawnedBy>)>();
    world
        .get_resource::<Seats>()?
        .numbered(roots.iter(world))
        .min_by_key(|(number, _)| *number)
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

/// Stable addresses and an optional first position in the bar. A retired address stays retired.
#[derive(Resource, Reflect, Clone, Default, Serialize, Deserialize)]
#[reflect(opaque, Resource, Saved, Clone, Serialize, Deserialize)]
#[type_path = "rig_voice::roster"]
#[serde(from = "Stored")]
pub struct Seats {
    slots: Vec<Option<AgentId>>,
    first: Option<usize>,
    unused: std::ops::Range<usize>,
    #[serde(skip)]
    implicit: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stored {
    Implicit(Vec<Option<AgentId>>),
    Explicit {
        slots: Vec<Option<AgentId>>,
        first: Option<usize>,
        unused: std::ops::Range<usize>,
    },
}

impl From<Stored> for Seats {
    fn from(value: Stored) -> Self {
        match value {
            Stored::Implicit(slots) => Self {
                slots,
                implicit: true,
                ..Self::default()
            },
            Stored::Explicit {
                slots,
                first,
                unused,
            } => Self {
                slots,
                first,
                unused,
                implicit: false,
            },
        }
    }
}

impl Seats {
    // Only the old format has a root addressed outside the saved vector. Its last
    // slot distinguishes numbers never issued from holes left by retirement.
    fn restore(&mut self, roots: &[&AgentId]) {
        if std::mem::take(&mut self.implicit)
            && let Some(id) = roots.iter().find(|id| id.0 == "orchestrator")
            && self.number(id).is_none()
            && self.id(33).is_none()
        {
            if self.slots.len() < 33 {
                self.unused = self.slots.len()..32;
                self.slots.resize(33, None);
            }
            if let Some(slot) = self.slots.get_mut(32) {
                *slot = Some((*id).clone());
                self.first = Some(33);
            }
        }
        for id in roots {
            self.assign(id);
        }
    }

    /// The number assigned to this agent, if any.
    pub fn number(&self, id: &AgentId) -> Option<usize> {
        self.slots
            .iter()
            .position(|known| known.as_ref() == Some(id))
            .map(|index| index + 1)
    }

    /// Put a numbered root first without switching agents or changing addresses.
    /// `None` restores numerical order. Returns false for an absent number.
    pub fn stand_first(&mut self, number: Option<usize>) -> bool {
        if number.is_some_and(|n| self.id(n).is_none()) {
            return false;
        }
        self.first = number;
        true
    }

    /// Yield the pinned root first, then live roots in seat order, skipping retired and absent agents.
    pub fn numbered<'a, T>(
        &self,
        roots: impl IntoIterator<Item = (&'a AgentId, T)>,
    ) -> impl Iterator<Item = (usize, T)> {
        let mut live: HashMap<_, _> = roots.into_iter().collect();
        let first = self
            .first
            .and_then(|n| Some((n, live.remove(self.id(n)?)?)));
        first.into_iter().chain(
            self.slots
                .iter()
                .enumerate()
                .filter_map(move |(at, id)| Some((at + 1, live.remove(id.as_ref()?)?))),
        )
    }

    fn assign(&mut self, id: &AgentId) {
        if self.number(id).is_some() {
            return;
        }
        if let Some(at) = self.unused.next()
            && let Some(slot @ None) = self.slots.get_mut(at)
        {
            *slot = Some(id.clone());
        } else {
            self.slots.push(Some(id.clone()));
        }
    }

    /// Resolve a number to its session identity. Check that the root is still live.
    pub fn id(&self, number: usize) -> Option<&AgentId> {
        self.slots.get(number.checked_sub(1)?)?.as_ref()
    }
}

/// Restore spawns agents first and links children afterwards. Preserve arrival
/// order, but wait for those links before assigning startup seats.
#[derive(Resource)]
struct Arrivals(Vec<Entity>);

// A new session with only the initial agent still follows Rig's normal policy.
// Seat assignments survive reload even when no model has been called yet.
fn keep_agents_session(seats: Res<Seats>, mut commands: Commands) {
    if seats.slots.len() > 1 {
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
        && let Some(slot) = seats.slots.get_mut(number - 1)
    {
        *slot = None;
        if seats.first == Some(number) {
            seats.first = None;
        }
    }
}

fn startup(world: &mut World) {
    let Some(Arrivals(pending)) = world.remove_resource::<Arrivals>() else {
        return;
    };
    let mut roots = world.query_filtered::<&AgentId, (With<Agent>, Without<SpawnedBy>)>();
    world.resource_scope(|world, mut seats: Mut<Seats>| {
        let live: Vec<_> = pending
            .into_iter()
            .filter_map(|entity| roots.get(world, entity).ok())
            .collect();
        seats.restore(&live);
    });
}

#[cfg(test)]
mod tests;
