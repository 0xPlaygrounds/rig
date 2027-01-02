//! The fox as a desk toy: an ordinary Bevy window of Rig's own app, drawn by a camera of its own.
//!
//! - The system's part (`linux::toy` or `macos::toy`) gives [`FoxWindow`] a surface above all others,
//!   and Bevy's own input messages for it.
//! - `toy::body` draws her and moves her: the pixel fox, her eyes, a drag, and the line beside her.
//! - `face` decides what there is to see, [`Shown`], and does what [`Did`] says.
//!
//! Each part knows the others only by the types here.

pub mod body;

use bevy::math::{Rect, Vec2};
use bevy_ecs::prelude::*;
use rig_ink::Genome;

use crate::fox::{Look, SCALE, SIDE};

/// The size of her window, in logical pixels: she is at its middle, and what she says has room at
/// either side of her, above and below. It never changes, so her surface is made once.
pub const WINDOW: [f32; 2] = [1240.0, 696.0];

/// How long an app that has nothing but her can sleep while she rests.
#[cfg(target_os = "linux")]
#[allow(dead_code, reason = "for her own process and the tests")]
pub const REST: std::time::Duration = std::time::Duration::from_secs(30);

/// The square she is in, at the middle of her window.
pub fn her() -> Rect {
    Rect::from_center_size(Vec2::from(WINDOW) / 2.0, Vec2::splat((SIDE / SCALE) as f32))
}

/// The order in which a frame does them, so that all of a change takes effect in the frame it is made.
///
/// An agent acts only once clicks go through her, which is after [`System`](Self::System) had an empty
/// [`Solid`].
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToySystems {
    /// In `Update`: `face` reads [`Did`] and sets [`Shown`].
    Face,
    /// In `PostUpdate`: `toy::body` sets [`Solid`] and what is drawn.
    Body,
    /// In `Last`: the system's part does what [`Solid`], the window's place and the line ask for.
    System,
}

/// On the entity of her Bevy `Window`, which `face` spawns: transparent, without a frame, not focused
/// and [`WINDOW`] in size.
///
/// - `Window::position` is `WindowPosition::At` its place on her present screen, in physical pixels.
///   `toy::body` sets it as she is dragged, and the system's part puts her there. The system's part
///   sets the first one, in the bottom right corner of the screen the person is at.
/// - `Window::focused` says whether she has the keys. The system's part gives them to her while
///   [`Look::line`] is open, and else gives them back to the program that had them.
/// - It has Bevy's `RawHandleWrapper` while there is a surface. Without one she is not drawn.
#[derive(Component, Debug, Default)]
pub struct FoxWindow;

/// Which fox she is. Another one comes with a short change.
#[derive(Resource, Debug, Clone, PartialEq, Eq, Default)]
pub struct Hers(pub Genome);

/// What she says by herself, for as long as she does. It is for beside her while nothing else is, and
/// never spoken. Set by `toy::body` alone.
#[derive(Resource, Debug, Clone, PartialEq, Eq, Default)]
pub struct Mused(pub Option<String>);

/// What there is to see of her. Set by `face` alone.
#[derive(Resource, Debug, Clone, PartialEq, Eq)]
pub struct Shown(pub Look);

/// There for who can keep a call open once she is let go of.
#[derive(Resource, Debug, Default)]
pub struct CanCall;

/// What the person calls the key to talk, where the desktop tells it.
#[derive(Resource, Debug, Clone, PartialEq, Eq, Default)]
pub struct KeyName(pub Option<String>);

/// Where her window takes the mouse, in logical pixels from its top left. Clicks elsewhere reach what
/// is under it. Set by `toy::body` alone.
#[derive(Component, Debug, Clone, PartialEq, Default)]
pub struct Solid(pub Vec<Rect>);

/// Where the mouse is among all screens, in physical pixels, when the system says so without being
/// asked again and again. Set by the system's part alone.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Default)]
pub struct Mouse(pub Option<Vec2>);

/// What the person did to her.
#[derive(Message, Debug, Clone, PartialEq, Eq)]
pub enum Did {
    /// Clicked her, which a drag is not, or pressed her key.
    Called,
    /// Let go of her on the small microphone, so the call stays open.
    Stays,
    /// Ended the line, once the key that ended it is up: with what was written, or none for Escape.
    Wrote(Option<String>),
}
