//! Who may answer a question. An [`Ask`] that needs [`MinProvenance::Physical`]
//! is answered only with an [`Attestation`], which only a [`PhysicalFront`]
//! makes: the one a surface the person touches claims once per app. An
//! accepted answer without one is refused in [`Stage::Review`], whoever
//! decided it. A question that is a hold ([`HoldOf`]) needs one unless it says
//! otherwise.
//!
//! ```
//! use rig_harness::prelude::*;
//!
//! assert_eq!(effective_provenance(None, true), MinProvenance::Physical);
//! assert_eq!(effective_provenance(Some(&MinProvenance::Any), true), MinProvenance::Any);
//! assert_eq!(effective_provenance(None, false), MinProvenance::Any);
//! ```

use std::collections::HashSet;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use rig_core::effect::Decider;
use rig_ecs::commands::SlashCommand;
use rig_ecs::stage::{
    AgentPass, Decision, HoldOf, Outcome, PluginEffects, ReviewSystems, Settled, Stage,
};

use super::{Answer, Ask};
use crate::pick::{Chosen, Pick};

/// Why an answer without the attestation its question needs is refused.
pub const PHYSICAL_REQUIRED: &str = "Physical confirmation is required to answer this question.";

/// On an [`Ask`]: the least its answer must come from. Without it,
/// [`effective_provenance`] says.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MinProvenance {
    /// Anyone who can answer questions, such as a voice model speaking for the
    /// person.
    Any,
    /// The person, through a surface they touch ([`PhysicalFront`]).
    #[default]
    Physical,
}

/// Where the person answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Surface {
    /// The terminal's keyboard.
    Terminal,
    /// An overlay on the desktop, proven by the hardware.
    Overlay,
    /// The client that drives this run, such as an editor.
    Client,
}

/// The surfaces claimed in this app.
#[derive(Resource, Default)]
struct Claimed(HashSet<Surface>);

/// The right to attest that the person answered on one [`Surface`]. The front
/// that owns the surface claims it while the app is built and keeps it to
/// itself.
#[derive(Debug)]
pub struct PhysicalFront {
    surface: Surface,
}

impl PhysicalFront {
    /// Claims `surface` for `app`.
    ///
    /// # Panics
    ///
    /// When it was claimed before: two owners could not both be the surface.
    pub fn claim(app: &mut App, surface: Surface) -> Self {
        let mut claimed = app.world_mut().get_resource_or_init::<Claimed>();
        assert!(
            claimed.0.insert(surface),
            "the {surface:?} surface is already claimed in this app"
        );
        Self { surface }
    }

    /// The surface it stands for.
    pub fn surface(&self) -> Surface {
        self.surface
    }

    /// That the person answered `ask`, and only `ask`, here.
    pub fn attest(&self, ask: Entity) -> Attestation {
        Attestation {
            ask,
            surface: self.surface,
        }
    }

    /// Answers the open question `ask` for the person. One already decided,
    /// or that `answer` does not answer ([`Ask::check`]), is left alone, and
    /// not attested.
    pub fn answer(&self, commands: &mut Commands, ask: Entity, answer: Answer) {
        let attestation = self.attest(ask);
        commands.queue(move |world: &mut World| {
            let Ok(mut question) = world.get_entity_mut(ask) else {
                return;
            };
            let open = !question.contains::<Outcome>() && !question.contains::<Settled>();
            let answers = question
                .get::<Ask>()
                .is_some_and(|ask| ask.check(&answer).is_ok());
            if open
                && answers
                && question.get_mut::<Decision>().is_some_and(|mut decision| {
                    decision.decide(Decider::Person, answer.outcome())
                })
            {
                question.insert(attestation);
            }
        });
    }

    /// Picks `chosen` for the person on the [`Picker`](crate::pick::Picker) or
    /// question `target`, or with `None` closes it.
    pub fn pick(&self, commands: &mut Commands, target: Entity, chosen: Option<Chosen>) {
        commands.trigger(Pick::attested(target, chosen, self.attest(target)));
    }
}

/// On an [`Ask`]: the person answered it on a [`PhysicalFront`]. It names the
/// question, so one moved to another question proves nothing there.
#[derive(Component, Debug)]
pub struct Attestation {
    ask: Entity,
    surface: Surface,
}

impl Attestation {
    /// Whether it is about `ask`.
    pub fn verifies(&self, ask: Entity) -> bool {
        self.ask == ask
    }

    /// Where the person answered.
    pub fn surface(&self) -> Surface {
        self.surface
    }

    /// The same one again, for the harness to put on the question a pick
    /// answered.
    pub(crate) fn again(&self) -> Self {
        Self {
            ask: self.ask,
            surface: self.surface,
        }
    }
}

/// What a question needs: what it says itself, else
/// [`MinProvenance::Physical`] when it is a hold, else [`MinProvenance::Any`].
pub fn effective_provenance(explicit: Option<&MinProvenance>, has_hold: bool) -> MinProvenance {
    match explicit {
        Some(explicit) => *explicit,
        None if has_hold => MinProvenance::Physical,
        None => MinProvenance::Any,
    }
}

/// On a [`SlashCommand`]: whether these arguments, what follows its name
/// trimmed, are for the person's own hands, such as those that hand over the
/// pointer. A front that runs lines nobody typed asks
/// [`requires_physical_command`] first.
#[derive(Component, Clone, Copy, Debug)]
pub struct PhysicalOnly(pub fn(&str) -> bool);

/// Whether the command `line`, with or without its `/`, is one only the person
/// may run ([`PhysicalOnly`]).
pub fn requires_physical_command(world: &World, line: &str) -> bool {
    let line = line.trim();
    let line = line.strip_prefix('/').unwrap_or(line);
    let (name, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let named = |command: &Name| command.as_str().strip_prefix('/') == Some(name);
    // Without a marked command the component is not registered.
    let Some(mut marked) = world.try_query_filtered::<(&Name, &PhysicalOnly), With<SlashCommand>>()
    else {
        return false;
    };
    marked
        .iter(world)
        .any(|(command, only)| named(command) && (only.0)(args.trim()))
}

/// Refuses each accepted answer that lacks the attestation its question needs.
/// It runs around the reviewers, so none acts on a forged answer or makes one.
pub(super) fn add_guard(app: &mut App) {
    app.add_systems(
        AgentPass,
        (
            require_attestation.before(ReviewSystems::Edit),
            require_attestation.after(ReviewSystems::Act),
        )
            .in_set(Stage::Review),
    );
}

fn require_attestation(
    mut answered: Query<
        (
            Entity,
            &mut Outcome,
            Option<&MinProvenance>,
            Has<HoldOf>,
            Option<&Attestation>,
        ),
        (With<Ask>, PluginEffects, Without<Settled>),
    >,
) {
    for (ask, mut outcome, explicit, held, attestation) in &mut answered {
        let attested = attestation.is_some_and(|attestation| attestation.verifies(ask));
        if outcome.0.is_ok()
            && !attested
            && effective_provenance(explicit, held) == MinProvenance::Physical
        {
            *outcome = Outcome::refused(PHYSICAL_REQUIRED);
        }
    }
}

#[cfg(test)]
mod tests;
