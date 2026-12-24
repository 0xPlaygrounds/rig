//! Authority to confirm a question belongs to the input front, not the decider label.

use super::*;
use crate::pick::{Chosen, Pick};
use std::collections::HashSet;

#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MinProvenance {
    Any,
    #[default]
    Physical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Surface {
    Terminal,
    Overlay,
    Client,
}

#[derive(Resource, Default)]
struct Claimed(HashSet<Surface>);

pub struct PhysicalFront(Surface);

impl PhysicalFront {
    /// Claim the input surface for this front's lifetime. A second claim
    /// on the same app panics, even if the previous front was dropped.
    pub fn claim(app: &mut App, surface: Surface) -> Self {
        app.init_resource::<Claimed>();
        assert!(
            app.world_mut().resource_mut::<Claimed>().0.insert(surface),
            "duplicate physical front: {surface:?}"
        );
        Self(surface)
    }

    pub fn surface(&self) -> Surface {
        self.0
    }

    pub fn attest(&self, ask: Entity) -> Attestation {
        Attestation {
            ask,
            surface: self.0,
        }
    }

    pub fn answer(&self, commands: &mut Commands, ask: Entity, answer: Answer) {
        let att = self.attest(ask);
        commands.queue(move |world: &mut World| {
            if world.get::<Outcome>(ask).is_none()
                && world
                    .get::<Ask>(ask)
                    .is_some_and(|q| q.check(&answer).is_ok())
                && world
                    .get_mut::<Decision>(ask)
                    .is_some_and(|mut d| d.decide(Decider::Person, answer.outcome()))
            {
                world.entity_mut(ask).insert(att);
            }
        });
    }

    pub fn pick(&self, commands: &mut Commands, target: Entity, chosen: Option<Chosen>) {
        commands.trigger(Pick::attested(target, chosen, self.attest(target)));
    }
}

/// Evidence for one entity, including its generation. A person label on
/// the decision alone is not evidence of input from a physical front.
#[derive(Component, Debug)]
pub struct Attestation {
    ask: Entity,
    surface: Surface,
}

impl Attestation {
    pub fn verifies(&self, ask: Entity) -> bool {
        self.ask == ask
    }
    pub fn surface(&self) -> Surface {
        self.surface
    }
}

pub fn effective_provenance(explicit: Option<&MinProvenance>, has_hold: bool) -> MinProvenance {
    explicit.copied().unwrap_or(if has_hold {
        MinProvenance::Physical
    } else {
        MinProvenance::Any
    })
}

/// Attach to the slash command entity. The predicate receives only the
/// trimmed arguments, not the command name.
#[derive(Component, Clone, Copy, Debug)]
pub struct PhysicalOnly(pub fn(&str) -> bool);

impl PhysicalOnly {
    /// Match the command name and the same trimmed arguments the command receives.
    pub fn matches(&self, name: &Name, line: &str) -> bool {
        let line = line.trim().trim_start_matches('/');
        let (cmd, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        name.as_str().strip_prefix('/') == Some(cmd) && (self.0)(args.trim())
    }
}

pub fn requires_physical_command(world: &World, line: &str) -> bool {
    world
        .try_query::<(&Name, &PhysicalOnly)>()
        .is_some_and(|mut query| {
            query
                .iter(world)
                .any(|(name, rule)| rule.matches(name, line))
        })
}

pub(super) fn guard(
    mut asks: Query<
        (
            Entity,
            &mut Outcome,
            Option<&MinProvenance>,
            Has<rig_ecs::stage::HoldOf>,
            Option<&Attestation>,
        ),
        (With<Ask>, Without<Settled>),
    >,
) {
    for (entity, mut outcome, explicit, held, att) in &mut asks {
        if outcome.0.is_ok()
            && effective_provenance(explicit, held) == MinProvenance::Physical
            && !att.is_some_and(|a| a.verifies(entity))
        {
            *outcome =
                Outcome::refused("Physical confirmation is required to answer this question.");
        }
    }
}
