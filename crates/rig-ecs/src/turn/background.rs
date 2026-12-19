//! A receipt keeps its owner busy through the handoff to the inbox.
use super::{BackgroundResult, Detached};
use crate::stage::{AgentWork, Outcome, Settled, Started};
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;

/// Outstanding tool receipts, including results not yet accepted by the inbox.
/// Unlike a running turn, these can exist while the agent has no model call.
/// This is a query over the work itself, not a second ledger.
#[derive(SystemParam)]
pub struct BackgroundWork<'w, 's> {
    calls: Query<'w, 's, &'static Detached>,
    results:
        Query<'w, 's, (&'static BackgroundResult, Has<Started>, Has<Outcome>), Without<Settled>>,
}

impl BackgroundWork<'_, '_> {
    /// Whether the session is clear of background calls and their pending deliveries.
    pub fn is_empty(&self) -> bool {
        self.calls.is_empty() && self.results.is_empty()
    }

    /// Whether `agent` still owns at least one receipt.
    pub fn for_agent(&self, agent: Entity) -> bool {
        self.owners().any(|owner| owner == agent)
    }

    /// [`for_agent`](Self::for_agent) for code that holds the world, such
    /// as a command: the same answer, read from the agent's own work.
    pub fn owned_by(world: &World, agent: Entity) -> bool {
        let work = world.get::<AgentWork>(agent);
        work.into_iter().flat_map(AgentWork::iter).any(|item| {
            let call = world.get::<Detached>(item);
            let result = world.get::<BackgroundResult>(item);
            call.is_some_and(|call| call.agent() == agent)
                || (result.is_some_and(|result| result.agent() == agent)
                    && world.get::<Settled>(item).is_none())
        })
    }

    /// Whether a worker must still wait before reporting its final answer.
    /// An inbox gate can take a result without ever starting a model turn.
    pub fn awaiting(&self, agent: Entity) -> bool {
        self.calls.iter().any(|call| call.agent() == agent)
            || self
                .results
                .iter()
                .any(|(result, accepted, taken)| result.agent() == agent && !accepted && !taken)
    }

    /// The agent for each outstanding item. An agent can occur more than once.
    pub fn owners(&self) -> impl Iterator<Item = Entity> + '_ {
        self.calls
            .iter()
            .map(Detached::agent)
            .chain(self.results.iter().map(|(result, ..)| result.agent()))
    }
}
