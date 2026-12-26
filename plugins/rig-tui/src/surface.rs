//! A terminal grid of a plugin's own in a Bevy UI node, such as a line to type in in a window beside
//! Rig's: drawn with ratatui, in Rig's font, and typed into with Rig's keys. It is no part of Rig's
//! screen, and never on a real terminal.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_tui::{Editor, EditorKeys, InputAction, SurfaceEvents, TuiSurface};
//!
//! fn edit(mut lines: Query<(&mut Editor, &SurfaceEvents), With<TuiSurface>>, keys: EditorKeys) {
//!     for (mut line, events) in &mut lines {
//!         for event in &events.0 {
//!             if keys.edit(&mut line, event) == Some(InputAction::Send) {
//!                 println!("{}", line.take());
//!             }
//!         }
//!     }
//! }
//! ```

use bevy::asset::Assets;
use bevy::input::InputSystems;
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::prelude::{ImageNode, Node, NodeImageMode, Window, px};
use bevy::text::Font;
use bevy::ui::UiSystems;
use bevy::window::{Ime, WindowEvent};
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_terminal_ratatui::prelude::{
    FontFaces, RatatuiPlugin, RatatuiTerminal, TerminalRenderConfig, TerminalSystems,
    TerminalTexture,
};
use crossterm::event::Event;

use crate::window::{Device, is_paste_gesture, shipped_font};

/// Draws [`TuiSurface`]s and reads what is typed in their windows.
/// [`WindowPlugin`](crate::WindowPlugin) adds it.
pub struct TuiSurfacePlugin;

impl Plugin for TuiSurfacePlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<RatatuiPlugin>() {
            app.add_plugins(RatatuiPlugin);
        }
        app.add_message::<WindowEvent>()
            .add_systems(PreUpdate, read.after(InputSystems))
            .add_systems(
                PostUpdate,
                (
                    dress.before(TerminalSystems::Sync),
                    present
                        .after(TerminalSystems::Sync)
                        .before(UiSystems::Content),
                ),
            );
    }
}

/// On a UI node that shows a [`RatatuiTerminal`] of its own, drawn with
/// [`RatatuiTerminal::draw`]. The node takes the size of its grid.
#[derive(Component, Clone, Copy, Debug)]
#[require(SurfaceEvents, Typing)]
pub struct TuiSurface {
    /// The window it is in, whose keys it hears.
    pub window: Entity,
}

impl TuiSurface {
    /// One of `columns` by `rows` cells in `window`, to spawn on a UI node.
    pub fn bundle(window: Entity, columns: u16, rows: u16) -> impl Bundle {
        let image = ImageNode {
            image_mode: NodeImageMode::Stretch,
            ..Default::default()
        };
        (Self { window }, RatatuiTerminal::new(columns, rows), image)
    }
}

/// What was typed or pasted in the window of a [`TuiSurface`] this frame, in order, releases of keys
/// included. Set in `PreUpdate`.
#[derive(Component, Clone, Debug, Default)]
pub struct SurfaceEvents(pub Vec<Event>);

/// What is held down.
#[derive(Component, Default)]
struct Typing(Device);

/// The font Rig's window has too, made once.
#[derive(Resource, Clone)]
pub(crate) struct Shipped(pub(crate) FontFaces);

/// Gives a new surface Rig's font, and each the scale of its window.
fn dress(
    mut surfaces: Query<(&TuiSurface, &mut TerminalRenderConfig, Ref<TuiSurface>)>,
    windows: Query<&Window>,
    shipped: Option<Res<Shipped>>,
    mut fonts: ResMut<Assets<Font>>,
    mut commands: Commands,
) {
    let mut shipped = shipped.map(|shipped| shipped.clone());
    for (surface, mut config, added) in &mut surfaces {
        if added.is_added() {
            let shipped = shipped.get_or_insert_with(|| {
                let shipped = Shipped(shipped_font(&mut fonts));
                commands.insert_resource(shipped.clone());
                shipped
            });
            config.font = shipped.0.clone();
        }
        let scale = windows
            .get(surface.window)
            .map_or(1.0, |window| window.scale_factor());
        if config.raster.scale != scale {
            config.raster.scale = scale;
        }
    }
}

/// Shows each grid once it is drawn, at its size.
fn present(mut surfaces: Query<(&TerminalTexture, &mut Node, &mut ImageNode), With<TuiSurface>>) {
    for (texture, node, image) in &mut surfaces {
        let Some(geometry) = texture.measured() else {
            continue;
        };
        let size = geometry.logical_size();
        let mut node = node;
        node.reborrow()
            .map_unchanged(|node| &mut node.width)
            .set_if_neq(px(size.x));
        node.map_unchanged(|node| &mut node.height)
            .set_if_neq(px(size.y));
        image
            .map_unchanged(|image| &mut image.image)
            .set_if_neq(texture.image().clone());
    }
}

/// Turns the keys of each surface's window into what a terminal would send. A window that has no keys
/// starts anew: whatever is held as it gets them, such as the keys that called it, is told again or
/// does not count.
fn read(
    // Of all kinds, in the order they came: a text composed goes before the key that ends the line.
    mut happened: MessageReader<WindowEvent>,
    windows: Query<&Window>,
    mut surfaces: Query<(&TuiSurface, &mut SurfaceEvents, &mut Typing)>,
    mut clipboard: Option<ResMut<bevy::clipboard::Clipboard>>,
) {
    let happened: Vec<&WindowEvent> = happened.read().collect();
    for (surface, mut events, mut typing) in &mut surfaces {
        if !events.0.is_empty() {
            events.0.clear();
        }
        let device = &mut typing.0;
        for event in &happened {
            match event {
                WindowEvent::KeyboardInput(key) if key.window == surface.window => {
                    device.modifier(key);
                    if !key.state.is_pressed() || !is_paste(key, device) {
                        device.key(key, |event| events.0.push(event));
                    } else if !key.repeat
                        && let Some(clipboard) = &mut clipboard
                        && let Some(Ok(text)) = clipboard.fetch_text().poll_result()
                    {
                        events.0.push(Event::Paste(text));
                    }
                }
                WindowEvent::Ime(Ime::Commit { window, value }) if *window == surface.window => {
                    device.ime_commit(value, |event| events.0.push(event));
                }
                _ => {}
            }
        }
        let focused = windows
            .get(surface.window)
            .is_ok_and(|window| window.focused);
        if !focused && device.is_held() {
            device.blur(|event| {
                if matches!(event, Event::Key(_)) {
                    events.0.push(event);
                }
            });
        }
    }
}

/// Whether `key` pastes: as in Rig's own window, or as in every other program, since a line alone has
/// no image to paste.
fn is_paste(key: &KeyboardInput, device: &Device) -> bool {
    use crossterm::event::KeyModifiers as Held;
    let modifiers = device.modifiers();
    let command = modifiers == Held::CONTROL || modifiers == Held::SUPER;
    let v = matches!(&key.logical_key, Key::Character(c) if c.eq_ignore_ascii_case("v"));
    is_paste_gesture(key, modifiers) || (command && v)
}

#[cfg(test)]
mod tests;
