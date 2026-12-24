//! Approvals on the overlay. The question itself is Rig's: this module shows it, and answers it
//! for the person only when three independent witnesses agree. The overlay says which button was
//! clicked and echoes the nonce; the seat, reading the hardware, says a finger pressed at that
//! moment; and the plugin's own clock says the question had been up for half a second by then.

use std::collections::VecDeque;

use bevy_ecs::prelude::*;
use rig_basics::approval::{ALLOW, DENY};
use rig_companion_proto::SETTLE_MS;
use rig_companion_proto::hud::{PluginToHud, Provenance};
use rig_companion_proto::safety::{ConfirmEval, PendingConfirm};
use rig_companion_proto::seat::{DisarmReason, Takeover};
use rig_harness::prelude::*;

use crate::host::{Host, nonce, now_ms};
use crate::mode::Companion;
use crate::policy::plain;

/// How far apart the overlay's and the hardware's time of one press may be.
const SAME_PRESS_MS: u64 = 60;
/// How long the hardware's report of a press may trail the overlay's.
const TRAIL_MS: u64 = 250;
/// Most characters of a question the overlay shows. A longer one is approved in the terminal,
/// where all of it can be read.
const SUMMARY: usize = 420;
/// How long a question stays on the overlay. It stays open in the terminal.
const COUNTDOWN_MS: u32 = 120_000;

/// A decision that waits for the hardware to confirm it.
#[derive(Clone, Debug)]
struct Claimed {
    nonce: String,
    input_at_ms: u64,
    received_ms: u64,
}

struct Open {
    ask: Entity,
    pending: PendingConfirm,
    claimed: Option<Claimed>,
}

/// The question on the overlay, and the left presses the hardware reported lately.
#[derive(Resource, Default)]
pub(crate) struct Confirm {
    open: Option<Open>,
    /// Questions whose time on the overlay ran out. Only the terminal answers them now.
    expired: Vec<Entity>,
    presses: VecDeque<u64>,
}

impl Confirm {
    pub(crate) fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Shows the question again on an overlay that just came up.
    pub(crate) fn forget(&mut self) {
        self.open = None;
    }

    /// The overlay's countdown ended. Nobody answered, so nothing is answered: the question
    /// leaves the overlay and stays open in the terminal.
    pub(crate) fn expire(&mut self, review_id: &str) -> Option<PluginToHud> {
        let open = self.open.take_if(|open| open.pending.review_id == review_id)?;
        self.expired.push(open.ask);
        Some(PluginToHud::CancelConfirm { review_id: open.pending.review_id })
    }

    /// The hardware reported a left press.
    pub(crate) fn pressed(&mut self, at_ms: u64) {
        self.presses.push_back(at_ms);
        while self.presses.len() > 32 {
            self.presses.pop_front();
        }
    }

    /// The overlay reports the question on screen, by the plugin's clock.
    pub(crate) fn shown(&mut self, review_id: &str, nonce: &str) {
        if let Some(open) = &mut self.open
            && open.pending.review_id == review_id
            && open.pending.nonce == nonce
        {
            // Reported again after it was hidden or moved: the wait starts over.
            open.pending.mark_shown(now_ms());
        }
    }

    /// The overlay reports a decision. A denial counts at once; an approval waits its proof.
    pub(crate) fn decided(&mut self, review_id: &str, nonce: String, approved: bool, input_at_ms: u64) -> Option<(Entity, bool)> {
        let open = self.open.as_mut().filter(|open| open.pending.review_id == review_id)?;
        if approved {
            open.claimed = Some(Claimed { nonce, input_at_ms, received_ms: now_ms() });
            return None;
        }
        let denied = open.pending.evaluate(&nonce, false, input_at_ms, Provenance::None, true);
        (denied == ConfirmEval::Denied).then_some((open.ask, false))
    }

    /// Settles a waiting approval once the hardware's report of its press is in.
    pub(crate) fn prove(&mut self, disarmed: bool) -> Option<(Entity, bool)> {
        let open = self.open.as_mut()?;
        let Claimed { nonce, input_at_ms, received_ms } = open.claimed.clone()?;
        if now_ms().saturating_sub(received_ms) > TRAIL_MS {
            open.claimed = None;
            return None;
        }
        let press = self.presses.iter().position(|at| at.abs_diff(input_at_ms) <= SAME_PRESS_MS)?;
        // One press proves one click.
        let pressed_ms = self.presses.remove(press)?;
        open.claimed = None;
        open.pending.actuator_disarmed = disarmed;
        // The press counts from when the hardware says it was, not from when the overlay does.
        let evaluated = open.pending.evaluate(&nonce, true, pressed_ms, Provenance::Evdev, true);
        (evaluated == ConfirmEval::Approved).then_some((open.ask, true))
    }
}

/// Every approval that opens takes the seat's authority away before anyone can see it.
pub(crate) fn disarm_for_question(
    asked: On<Add<Ask>>,
    held: Query<(), With<HoldOf>>,
    host: Option<Res<Host>>,
) {
    if let Some(host) = host
        && held.contains(asked.entity)
    {
        host.seat().disarm(DisarmReason::ConfirmOpen);
    }
}

/// Whether the question is an approval the overlay can put.
fn is_approval(ask: &Ask) -> bool {
    let offers = |id: &str| ask.choices.iter().any(|choice| choice.id == id);
    !ask.multiple && offers(ALLOW) && offers(DENY)
}

/// Keeps the oldest open approval on the overlay.
pub(crate) fn present(
    asks: Query<
        (Entity, &Ask, &Effect, &Decision),
        (With<HoldOf>, PluginEffects, Without<Outcome>, Without<Settled>),
    >,
    companion: Res<Companion>,
    host: Option<Res<Host>>,
    mut confirm: ResMut<Confirm>,
) {
    let Some(host) = host else {
        return;
    };
    confirm.expired.retain(|ask| asks.contains(*ask));
    let oldest = asks
        .iter()
        .filter(|(entity, ask, _, decision)| {
            is_approval(ask) && !decision.is_decided() && !confirm.expired.contains(entity)
        })
        .min_by_key(|(_, _, effect, _)| effect.id());
    let mut summary = oldest.map_or_else(String::new, |(_, ask, ..)| plain(&format!("{} {}", ask.title, ask.body)));
    let whole = summary.chars().count() <= SUMMARY;
    let approve_enabled = whole && companion.takeover == Takeover::Evdev;
    if let Some(open) = &confirm.open {
        let same = oldest.is_some_and(|(ask, ..)| ask == open.ask);
        if same && open.pending.approve_enabled == approve_enabled {
            return;
        }
        host.hud().send(PluginToHud::CancelConfirm {
            review_id: open.pending.review_id.clone(),
        });
        confirm.open = None;
    }
    let Some((entity, _, effect, _)) = oldest.filter(|_| host.hud().is_up()) else {
        return;
    };
    let review_id = format!("{}-{}", effect.id(), &nonce()[..8]);
    let pending = PendingConfirm::new(review_id.clone(), nonce(), SETTLE_MS, approve_enabled, false);
    if !whole {
        const MORE: &str = "… (cut; read it all in the terminal)";
        summary = summary.chars().take(SUMMARY - MORE.chars().count()).chain(MORE.chars()).collect();
    }
    // Nothing an agent said or drew before stays beside the question.
    host.hud().send(PluginToHud::ClearBubble);
    host.hud().send(PluginToHud::ClearInk { id: None });
    let shown = host.hud().send(PluginToHud::ShowConfirm {
        review_id,
        nonce: pending.nonce.clone(),
        summary,
        countdown_ms: COUNTDOWN_MS,
        settle_ms: SETTLE_MS,
        approve_enabled,
    });
    if shown {
        confirm.open = Some(Open { ask: entity, pending, claimed: None });
    }
}

/// Answers the question as the person's own front would.
#[derive(Resource)]
pub(crate) struct Overlay(PhysicalFront);

pub(crate) fn install(app: &mut App) {
    let front = PhysicalFront::claim(app, Surface::Overlay);
    app.insert_resource(Overlay(front));
}

pub(crate) fn answer(
    front: &Overlay,
    commands: &mut Commands,
    asks: &mut Query<
        &mut Decision,
        (With<HoldOf>, PluginEffects, Without<Outcome>, Without<Settled>),
    >,
    (ask, allowed): (Entity, bool),
) {
    if let Ok(mut decision) = asks.get_mut(ask) {
        let choice = if allowed { ALLOW } else { DENY };
        if decision.decide(Decider::Person, Answer::choice(choice).outcome()) {
            commands.entity(ask).insert(front.0.attest(ask));
        }
    }
}
