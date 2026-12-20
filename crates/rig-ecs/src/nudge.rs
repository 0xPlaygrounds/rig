//! The nudge. The kernel calls an agent's model when its reply's tool
//! calls have all answered, or when a steering message waits; it keeps no
//! clock. This plugin, which the kernel does not need, is the clock: it
//! posts a message to an agent whose reply still has an unfinished call
//! `after` that call was admitted. The message frees the turn as any
//! steering message does: the unfinished calls are answered with receipts
//! and go on. A reply with a [`Foreground`] call, such as a wait for
//! another agent's message, is not nudged: a nudge is not what it waits for.

use std::time::Duration;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_time::DelayedCommandsExt;
use rig_core::conversation::Author;

use crate::agent::{CallOf, Turn, TurnOf};
use crate::inbox::{DeliveryMode, Incoming};
use crate::stage::{Admitted, Effect, ForAgent, Settled};
use crate::tools::ToolRequest;

/// What the nudge says. Each unfinished call's receipt says the rest.
const TEXT: &str = "Calls of your last reply are still running; each was answered with a receipt.";

/// Posts a nudge to an agent whose reply has had a call unfinished for
/// `after`.
pub struct NudgePlugin {
    /// How long a call may be unfinished before its agent is nudged.
    pub after: Duration,
}

#[derive(Resource, Clone, Copy)]
struct After(Duration);

/// On a tool call that waits for something a nudge would only interrupt,
/// such as another agent's message: its reply is not nudged. The kernel
/// does not know it: any other steering message frees its turn.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Foreground;

/// On the message a nudge posted.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Nudge;

impl Plugin for NudgePlugin {
    fn build(&self, app: &mut App) {
        self.install(app.world_mut());
    }
}

impl NudgePlugin {
    /// What the plugin adds, for a world whose app is already built.
    pub fn install(&self, world: &mut World) {
        world.insert_resource(After(self.after));
        world.add_observer(watch);
    }
}

/// Looks at each tool call again `after` it was admitted.
fn watch(
    admitted: On<Add<Admitted>>,
    calls: Query<(), With<ToolRequest>>,
    after: Res<After>,
    mut commands: Commands,
) {
    let call = admitted.entity;
    if calls.contains(call) {
        let look = move |world: &mut World| nudge(world, call);
        commands.delayed().duration(after.0).queue(look);
    }
}

/// Posts the nudge when `call` is still unfinished in its turn's open
/// reply, no call of that turn asked to be waited for, and its agent has no
/// nudge it has not read.
fn nudge(world: &mut World, call: Entity) {
    let Some(&CallOf(turn)) = world.get::<CallOf>(call) else {
        return;
    };
    let reply = world.get::<Effect>(call).and_then(|effect| effect.parent);
    let open = world.get::<Turn>(turn).and_then(|turn| turn.reply);
    let agent = world.get::<TurnOf>(turn).map(|of| of.0);
    let (Some(_), Some(agent)) = (open.filter(|open| Some(*open) == reply), agent) else {
        return;
    };
    if world.get::<Settled>(call).is_some() {
        return;
    }
    let mut waited = world.query_filtered::<&CallOf, (With<Foreground>, Without<Settled>)>();
    let mut posted = world.query_filtered::<&ForAgent, (With<Nudge>, Without<Settled>)>();
    if waited.iter(world).any(|of| of.0 == turn) || posted.iter(world).any(|to| to.0 == agent) {
        return;
    }
    let message = Incoming::new(TEXT, DeliveryMode::Steer)
        .with_author(Author::rig().titled("nudge"))
        .literal();
    world.spawn((message, ForAgent(agent), Nudge));
}
