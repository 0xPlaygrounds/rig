//! What the person's mouse or finger does to her: it carries her, pets her, calls her, or is the
//! talk key, and then it can slide onto the small microphone.

use std::time::{Duration, Instant};

use bevy::input::ButtonState;
use bevy::input::mouse::{MouseButton, MouseButtonInput};
use bevy::math::Vec2;
use bevy::window::{Window, WindowPosition};
use bevy_ecs::prelude::*;
use rig_basics::orchestrator::{CanTalk, TalkKey};
use rig_ink::Stroke;

use super::{Life, mark, place};
use crate::figure::Talk;
use crate::toy::{Did, FoxWindow, Mouse, Shown};

/// How far the mouse goes, in logical pixels, before a press is a drag. A finger is never quite still.
const DRAG: f32 = 8.0;
/// How long she is held still before that is the talk key. Voice takes a shorter one for a tap.
pub const HOLD: Duration = Duration::from_millis(400);

/// A press on her, in logical pixels, which stay the same on a screen of another scale.
pub struct Held {
    /// Where her window was.
    from: Vec2,
    /// From there to the mouse, if that is known.
    grab: Option<Vec2>,
    pub dragged: bool,
    pub since: Instant,
    /// The talk key is down until she is let go of.
    pub talks: bool,
    /// What it strokes, where it was last, and whether that pets her.
    stroke: Option<Stroke>,
    last: Vec2,
    pets: bool,
}

/// Takes what the mouse does to her: a drag carries her, a press without one calls her, and a long one
/// is the talk key where there is voice. In an open call a press only ever ends that.
pub fn be_touched(
    mut buttons: MessageReader<MouseButtonInput>,
    mouse: Res<Mouse>,
    shown: Res<Shown>,
    window: Single<(Entity, &mut Window), With<FoxWindow>>,
    life: Single<&mut Life>,
    mut did: MessageWriter<Did>,
    can_talk: Option<Res<CanTalk>>,
    mut keys: MessageWriter<TalkKey>,
) {
    let (hers, mut window) = window.into_inner();
    let mut life = life.into_inner();
    if !shown.0.hears && life.held.take().is_some_and(|held| held.talks) {
        keys.write(TalkKey::Up(Instant::now()));
    }
    let left =
        |input: &&MouseButtonInput| input.window == hers && input.button == MouseButton::Left;
    for input in buttons.read().filter(left) {
        if input.state == ButtonState::Pressed {
            let on_her = window
                .cursor_position()
                .is_some_and(|at| life.at.contains(at));
            let from = place(&window).unwrap_or_default();
            let grab = mouse.0.map(|mouse| mouse / window.scale_factor() - from);
            life.held = (on_her && shown.0.hears).then_some(Held {
                from,
                grab,
                dragged: false,
                since: Instant::now(),
                talks: false,
                stroke: None,
                last: Vec2::ZERO,
                pets: false,
            });
            continue;
        }
        carry(&mut life, &mut window, &mouse);
        match life.held.take() {
            Some(held) if held.talks => {
                if mark::is_meant(life.mark, window.cursor_position()) {
                    did.write(Did::Stays);
                } else {
                    keys.write(TalkKey::Up(Instant::now()));
                }
            }
            Some(held) if held.dragged => {}
            Some(_) => _ = did.write(Did::Called),
            None => {}
        }
    }
    carry(&mut life, &mut window, &mouse);
    if let Some(held) = &mut life.held
        && can_talk.is_some()
        && shown.0.talk != Talk::Open
        && !held.talks
        && !held.dragged
        && held.since.elapsed() >= HOLD
    {
        held.talks = true;
        keys.write(TalkKey::Down(held.since));
    }
}

/// Keeps what is held of her under the mouse.
fn carry(life: &mut Life, window: &mut Mut<Window>, mouse: &Mouse) {
    let Some(held) = life.held.as_mut().filter(|held| !held.talks) else {
        return;
    };
    let (Some(grab), Some(mouse)) = (held.grab, mouse.0) else {
        return;
    };
    let scale = window.scale_factor();
    let to = mouse / scale - grab;
    held.dragged |= to.distance(held.from) >= DRAG;
    let at = [to.x, to.y].map(f64::from);
    let began = [held.from.x, held.from.y].map(f64::from);
    let now = held.since.elapsed().as_secs_f64();
    let stroke = held.stroke.get_or_insert_with(|| Stroke::new(began));
    held.pets |= stroke.moves(at, now);
    if held.pets {
        life.petted += f64::from(to.distance(held.last));
    }
    held.last = to;
    // Petted, she is where she was.
    let to = if held.pets { held.from } else { to };
    let to = WindowPosition::At((to * scale).round().as_ivec2());
    if held.dragged && window.position != to {
        window.position = to;
    }
}
