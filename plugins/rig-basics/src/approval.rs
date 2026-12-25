//! The user's approval of an effect before it starts, asked once however many
//! plugins want it. A plugin adds its reason with [`NeedsApproval::add`] in
//! Prepare or Gate; after every gate, [`ApprovalSystems`] holds the effect
//! with one [`Ask`] listing every reason. [`ALLOW`] makes it [`Approved`];
//! [`DENY`], or a text alone, refuses it with the user's note; with nobody to
//! answer ([`Answerers`]) it is refused at once. Only the person's own hands
//! answer it ([`MinProvenance::Physical`]), unless every reason was added with
//! [`NeedsApproval::add_conversational`].
//!
//! ```
//! use rig_basics::approval::{Approved, NeedsApproval};
//! use rig_harness::prelude::*;
//!
//! /// Wants the user to approve every `shell` call.
//! fn guard(
//!     calls: Query<(Entity, &ToolRequest), (ReadyToStart, ToolCalls, Without<Approved>)>,
//!     mut commands: Commands,
//! ) {
//!     for (call, request) in &calls {
//!         if request.call.function.name == "shell" {
//!             commands.entity(call).queue(NeedsApproval::add("guard", "It runs a command."));
//!         }
//!     }
//! }
//!
//! let mut app = App::new();
//! app.add_systems(AgentPass, guard.in_set(Stage::Gate));
//! ```

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use rig_core::effect::Decider;
use rig_ecs::stage::{
    AgentPass, Decision, EffectRequest, ForAgent, GateSystems, HoldOf, Outcome, ReadyToStart,
};
use rig_ecs::tools::ToolRequest;

use crate::preview::PreviewSystems;
use rig_harness::ask::{
    Answer, Answerers, Ask, Attestation, MinProvenance, PHYSICAL_REQUIRED, effective_provenance,
};
use rig_harness::voice::VoiceCall;

/// The choice that lets an effect go on.
pub const ALLOW: &str = "allow";
/// The choice that refuses it; offered first, as the default answer.
pub const DENY: &str = "deny";

/// On an effect: plugins want the user to approve it before it starts, for
/// these reasons, in the order given. Add one with [`Self::add`], so
/// several plugins' reasons make one question.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct NeedsApproval {
    /// Why, by whom.
    pub reasons: Vec<ApprovalReason>,
    /// The strictest any reason asks of the answer.
    provenance: MinProvenance,
}

/// Why a plugin wants an effect approved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovalReason {
    /// The plugin, by name, such as `confirm-destructive`.
    pub by: String,
    /// What the user reads, such as "It deletes files.".
    pub text: String,
}

impl NeedsApproval {
    /// Adds the reason `text` of the plugin `by` to the effect's, unless
    /// it has that one:
    /// `commands.entity(call).queue(NeedsApproval::add("guard", "…"))`. Only
    /// the person's own hands approve it.
    pub fn add(by: impl Into<String>, text: impl Into<String>) -> impl EntityCommand {
        Self::adding(by.into(), text.into(), MinProvenance::Physical)
    }

    /// Like [`Self::add`], for an effect that anyone who answers for the user
    /// may approve, such as a voice model they talk to. A reason added with
    /// [`Self::add`] still needs their hands.
    pub fn add_conversational(
        by: impl Into<String>,
        text: impl Into<String>,
    ) -> impl EntityCommand {
        Self::adding(by.into(), text.into(), MinProvenance::Any)
    }

    fn adding(by: String, text: String, provenance: MinProvenance) -> impl EntityCommand {
        let reason = ApprovalReason { by, text };
        move |mut entity: EntityWorldMut| match entity.get_mut::<Self>() {
            Some(mut needs) => {
                if provenance == MinProvenance::Physical
                    && needs.provenance != MinProvenance::Physical
                {
                    needs.provenance = provenance;
                }
                if !needs.reasons.contains(&reason) {
                    needs.reasons.push(reason);
                }
            }
            None => {
                entity.insert(Self {
                    reasons: vec![reason],
                    provenance,
                });
            }
        }
    }

    /// What its approval must come from: the strictest of its reasons.
    pub fn min_provenance(&self) -> MinProvenance {
        self.provenance
    }
}

/// On an effect that may go on: it is never asked about again. It says who
/// let it, for what only the person's own hands may let.
#[derive(Component, Clone, Copy, Debug)]
#[component(storage = "SparseSet")]
pub struct Approved {
    by: ApprovedBy,
}

/// Who approved an effect.
#[derive(Clone, Copy, Debug)]
enum ApprovedBy {
    /// The person, on a surface they touch.
    Physical,
    /// Someone answering for them.
    Conversation,
    /// This plugin's standing rule.
    Policy(&'static str),
}

impl Approved {
    /// Whether the person approved this effect with their own hands.
    pub fn is_physical(&self) -> bool {
        matches!(self.by, ApprovedBy::Physical)
    }

    /// Approved by a standing rule of the plugin `by`, such as a grant the
    /// user gave earlier. It is not physical.
    pub fn policy(by: &'static str) -> Self {
        Self {
            by: ApprovedBy::Policy(by),
        }
    }

    /// The plugin whose standing rule approved it, if one did.
    pub fn by_policy(&self) -> Option<&'static str> {
        match self.by {
            ApprovedBy::Policy(by) => Some(by),
            _ => None,
        }
    }

    /// Approved by the person's answer to `ask`, when `att` is about `ask`.
    pub fn from_attestation(ask: Entity, att: &Attestation) -> Option<Self> {
        att.verifies(ask).then_some(Self {
            by: ApprovedBy::Physical,
        })
    }
}

/// The harness's asking, in Gate after every gate and preview and before the
/// kernel's fallback:
/// `.after(GateSystems::After).after(PreviewSystems).before(GateSystems::Fallback)`.
///
/// A plugin that gathers approvals, such as one asking about a reply's calls
/// together, runs `.before(ApprovalSystems)` and holds or decides them; the
/// harness asks only about what is undecided and unheld then. To batch a
/// reply's later calls with its earlier ones, it marks them in Prepare
/// (`Added<Admitted>`): a call waiting on an earlier one (`Waiting`) is not
/// [`ReadyToStart`] there, so Gate never sees it.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ApprovalSystems;

/// On an [`Ask`] about approving the effect it holds.
#[derive(Component)]
struct Approving;

/// Asks the user to approve each effect that [`NeedsApproval`]. A plugin
/// that asks loads it ([`rig_harness::load`]).
#[derive(Default)]
pub struct ApprovalPlugin;

impl Plugin for ApprovalPlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            AgentPass,
            ApprovalSystems
                .after(GateSystems::After)
                .after(PreviewSystems)
                .before(GateSystems::Fallback),
        )
        .add_systems(AgentPass, (answered, ask).chain().in_set(ApprovalSystems));
    }
}

/// Asks about each undecided, unheld effect that needs approval, holding
/// it, or refuses it with nobody to ask.
fn ask(
    mut effects: Query<
        (
            Entity,
            &NeedsApproval,
            Option<&ForAgent>,
            Option<&ToolRequest>,
            Option<&EffectRequest>,
            Option<&VoiceCall>,
            &mut Decision,
        ),
        (ReadyToStart, Without<Approved>, Without<Ask>),
    >,
    answerers: Answerers,
    mut commands: Commands,
) {
    for (effect, needs, agent, tool, request, voice, mut decision) in &mut effects {
        let Some(first) = needs.reasons.first() else {
            continue;
        };
        if decision.is_decided() {
            continue;
        }
        let agent = agent.map(|agent| agent.0);
        let reasons = needs.reasons.iter().map(|reason| reason.text.as_str());
        if !answerers.can_answer(agent) {
            decision.decide(
                Decider::plugin(first.by.clone()),
                Outcome::refused(format!(
                    "Needs the user's approval, and nobody can answer: {}",
                    reasons.collect::<Vec<_>>().join(" ")
                )),
            );
            continue;
        }
        let mut body = String::new();
        let title = if let Some(ToolRequest { call }) = tool {
            body = serde_json::to_string(&call.function.arguments).unwrap_or_default();
            body.push_str("\n\n");
            format!("Allow `{}`?", call.function.name)
        } else if let Some(call) = voice {
            body = format!("The voice model asks: {}\n\n", call.arguments);
            format!("Allow `{}`?", call.name)
        } else if let Some(request) = request {
            format!("Allow `{}`?", request.kind.name())
        } else {
            "Allow this?".to_owned()
        };
        for reason in reasons {
            body.push_str(reason);
            body.push('\n');
        }
        body.push_str("Type a reason to deny it with.");
        let ask = Ask::new(title)
            .body(body)
            .choice(DENY, "Deny")
            .choice(ALLOW, "Allow")
            .free_text();
        let mut asking = commands.spawn((ask, Approving, HoldOf(effect), needs.provenance));
        if let Some(agent) = agent {
            asking.insert(ForAgent(agent));
        }
    }
}

/// Carries out each answer: the effect is approved, or refused with the
/// reason typed, and the question lets go of it. An approval that needs the
/// person's own hands and has no [`Attestation`] of them refuses the effect,
/// also when a stricter reason came after the question was asked.
fn answered(
    asks: Query<
        (
            Entity,
            &Outcome,
            &HoldOf,
            Option<&MinProvenance>,
            Option<&Attestation>,
        ),
        (With<Approving>, Added<Outcome>),
    >,
    mut effects: Query<(&mut Decision, Option<&NeedsApproval>), Without<Ask>>,
    mut commands: Commands,
) {
    for (ask, outcome, &HoldOf(effect), explicit, attestation) in &asks {
        let denied = |why: String| (Decider::Person, why);
        let unproven = || (Decider::plugin("rig-basics"), PHYSICAL_REQUIRED.to_owned());
        let answered = match (Answer::of(outcome), &outcome.0) {
            (Some(answer), _) if answer.is(ALLOW) => {
                let needs = effects.get(effect).ok().and_then(|(_, needs)| needs);
                let physical = effective_provenance(explicit, true) == MinProvenance::Physical
                    || needs.is_some_and(|needs| needs.provenance == MinProvenance::Physical);
                let conversation = Approved {
                    by: ApprovedBy::Conversation,
                };
                attestation
                    .and_then(|proof| Approved::from_attestation(ask, proof))
                    .or((!physical).then_some(conversation))
                    .ok_or_else(unproven)
            }
            // The harness already took back an answer nobody attested.
            (None, Err(report)) if report.message == PHYSICAL_REQUIRED => Err(unproven()),
            (answer, _) => {
                let reason = answer.and_then(|answer| answer.text);
                Err(denied(match reason.as_deref().map(str::trim) {
                    Some(reason) if !reason.is_empty() => format!("The user denied this: {reason}"),
                    _ => "The user denied this.".to_owned(),
                }))
            }
        };
        match answered {
            Ok(approved) => {
                commands.entity(effect).insert(approved);
            }
            Err((by, why)) => {
                if let Ok((mut decision, _)) = effects.get_mut(effect) {
                    decision.decide(by, Outcome::refused(why));
                }
            }
        }
        commands.entity(ask).remove::<HoldOf>();
    }
}

#[cfg(test)]
mod tests;
