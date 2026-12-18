//! The native device for the terminal view. Only the primary window shows the grid.

use crate::{TuiSystems, WindowPlugin, input};
use bevy::app::PluginGroup;
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::prelude::{DefaultPlugins, Vec2, Window};
use bevy::render::{
    RenderPlugin,
    settings::{WgpuSettings, WgpuSettingsPriority},
};
use bevy::window::PrimaryWindow;
use bevy::winit::{EventLoopProxyWrapper, UpdateMode, WinitSettings, WinitUserEvent};
use bevy::winit::{RawWinitWindowEvent, WINIT_WINDOWS, converters};
use bevy_ratatui::windowed::{FontFaces, FontSource, TerminalRenderConfig};
use bevy_ratatui::{
    WindowedContext, WindowedPlugins,
    event::CrosstermMessage,
    windowed::{TerminalSystems, TerminalTexture, WindowedSystems},
};
use crossterm::event::{
    Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use rig_ecs::tasks::Wake;
use rig_harness::{harness_protocol::WINDOW_FLAG, prelude::*};
use std::time::Duration;
use winit::event::{Ime, MouseButton as Button, MouseScrollDelta, WindowEvent};

#[derive(Resource)]
pub(crate) struct Selected;

impl Plugin for WindowPlugin {
    fn build(&self, app: &mut App) {
        app.add_front(
            Front::new(crate::FRONT)
                .on_flag(WINDOW_FLAG, "Show the terminal view in a window")
                .shows_pickers(),
        );
        if !app
            .world()
            .get_resource::<Invoked>()
            .is_some_and(|run| run.interactive() && run.args.has_flag(WINDOW_FLAG))
        {
            return;
        }
        app.insert_resource(rig_harness::describe::WindowRunner(install));
    }

    fn finish(&self, app: &mut App) {
        if !app.world().contains_resource::<Selected>() {
            return;
        }
        if let Some(proxy) = app.world().get_resource::<EventLoopProxyWrapper>() {
            let proxy = (**proxy).clone();
            app.insert_resource(Wake::new(move || {
                proxy.send_event(WinitUserEvent::WakeUp).ok();
            }));
        }
    }
}

fn install(app: &mut App) {
    if !app.runs_front(crate::FRONT) {
        return;
    }
    if app.is_plugin_added::<bevy::winit::WinitPlugin>() {
        app.refuse_run(
            "--window cannot share the event loop with another window plugin; use --terminal"
                .into(),
        );
        return;
    }
    let window = bevy::window::WindowPlugin {
        primary_window: Some(Window {
            title: "rig".into(),
            ime_enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mode = UpdateMode::reactive_low_power(Duration::from_secs(1));
    // The grid needs only WebGPU features. Requesting every advertised
    // Vulkan extension can fail at device creation on software adapters.
    let render = RenderPlugin {
        render_creation: WgpuSettings {
            priority: WgpuSettingsPriority::WebGPU,
            ..Default::default()
        }
        .into(),
        ..Default::default()
    };
    app.insert_resource(Selected)
        .add_plugins((
            rig_harness::windowed(DefaultPlugins.set(window).set(render)),
            WindowedPlugins,
        ))
        .add_systems(
            Startup,
            |mut config: Single<&mut TerminalRenderConfig, With<WindowedContext>>| {
                config.font = FontFaces::regular(FontSource::monospace());
            },
        )
        .insert_resource(WinitSettings {
            focused_mode: mode,
            unfocused_mode: mode,
        })
        .add_systems(
            PreUpdate,
            read.after(WindowedSystems).before(input::receive_events),
        )
        .add_systems(Last, (copy, next_frame).after(bevy_app::OnAppExitSystems))
        .configure_sets(PostUpdate, TuiSystems::Render.before(TerminalSystems::Sync));
}

fn next_frame(world: &mut World, mut due: Local<rig_harness::host::runner::NextFrame>) {
    let wait = due.after(world).max(Duration::from_millis(16));
    let mode = UpdateMode::reactive_low_power(wait);
    world.insert_resource(WinitSettings {
        focused_mode: mode,
        unfocused_mode: mode,
    });
}

fn copy(
    mut copies: MessageReader<crate::CopyToClipboard>,
    mut clipboard: ResMut<bevy::clipboard::Clipboard>,
) {
    for crate::CopyToClipboard(text) in copies.read() {
        if let Err(error) = clipboard.set_text(text.as_str()) {
            bevy_log::warn!("could not copy to the clipboard: {error}");
        }
    }
}

#[derive(Default)]
struct Device {
    state: winit::keyboard::ModifiersState,
    held: Vec<(bevy::input::keyboard::KeyCode, KeyEvent)>,
    pointer: Option<Vec2>,
    last_cell: Option<(u16, u16)>,
    button: Option<MouseButton>,
    wheel: f32,
    size: Option<ratatui::layout::Size>,
}

impl Device {
    fn modifiers(&self) -> KeyModifiers {
        let mut mods = KeyModifiers::NONE;
        mods.set(KeyModifiers::SHIFT, self.state.shift_key());
        mods.set(KeyModifiers::CONTROL, self.state.control_key());
        mods.set(KeyModifiers::SUPER, self.state.super_key());
        mods.set(KeyModifiers::ALT, self.state.alt_key());
        mods
    }

    fn blur(&mut self, mut send: impl FnMut(Event)) {
        for (_, release) in self.held.drain(..) {
            send(Event::Key(release));
        }
        self.state = Default::default();
        self.button = None;
        self.pointer = None;
        self.wheel = 0.;
        send(Event::FocusLost);
    }

    fn key(&mut self, key: &KeyboardInput, mut send: impl FnMut(Event)) {
        // A release belongs to the chord that was pressed, even if the
        // modifier was released first or focus moved to another window.
        if !key.state.is_pressed() {
            self.held.retain(|(physical, release)| {
                if *physical != key.key_code {
                    return true;
                }
                send(Event::Key(*release));
                false
            });
            return;
        }
        let mods = self.modifiers();
        let kind = if key.repeat {
            KeyEventKind::Repeat
        } else {
            KeyEventKind::Press
        };
        let mut emit = |code| {
            if !key.repeat {
                self.held.push((
                    key.key_code,
                    KeyEvent::new_with_kind(code, mods, KeyEventKind::Release),
                ));
            }
            send(Event::Key(KeyEvent::new_with_kind(code, mods, kind)));
        };
        let code = match &key.logical_key {
            Key::Character(text) => {
                let value = if mods.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) {
                    text.as_str()
                } else {
                    key.text.as_deref().unwrap_or(text)
                };
                for ch in value.chars() {
                    emit(KeyCode::Char(ch));
                }
                return;
            }
            Key::Space => KeyCode::Char(' '),
            Key::Enter => KeyCode::Enter,
            Key::Tab if mods.contains(KeyModifiers::SHIFT) => KeyCode::BackTab,
            Key::Tab => KeyCode::Tab,
            Key::Escape => KeyCode::Esc,
            Key::ArrowUp => KeyCode::Up,
            Key::ArrowDown => KeyCode::Down,
            Key::ArrowLeft => KeyCode::Left,
            Key::ArrowRight => KeyCode::Right,
            Key::PageUp => KeyCode::PageUp,
            Key::PageDown => KeyCode::PageDown,
            Key::End => KeyCode::End,
            Key::Home => KeyCode::Home,
            Key::Backspace => KeyCode::Backspace,
            Key::Delete => KeyCode::Delete,
            Key::Insert => KeyCode::Insert,
            Key::F1 => KeyCode::F(1),
            Key::F2 => KeyCode::F(2),
            Key::F3 => KeyCode::F(3),
            Key::F4 => KeyCode::F(4),
            Key::F5 => KeyCode::F(5),
            Key::F6 => KeyCode::F(6),
            Key::F7 => KeyCode::F(7),
            Key::F8 => KeyCode::F(8),
            Key::F9 => KeyCode::F(9),
            Key::F10 => KeyCode::F(10),
            Key::F11 => KeyCode::F(11),
            Key::F12 => KeyCode::F(12),
            Key::F13 => KeyCode::F(13),
            Key::F14 => KeyCode::F(14),
            Key::F15 => KeyCode::F(15),
            Key::F16 => KeyCode::F(16),
            Key::F17 => KeyCode::F(17),
            Key::F18 => KeyCode::F(18),
            Key::F19 => KeyCode::F(19),
            Key::F20 => KeyCode::F(20),
            Key::F21 => KeyCode::F(21),
            Key::F22 => KeyCode::F(22),
            Key::F23 => KeyCode::F(23),
            Key::F24 => KeyCode::F(24),
            Key::F25 => KeyCode::F(25),
            Key::F26 => KeyCode::F(26),
            Key::F27 => KeyCode::F(27),
            Key::F28 => KeyCode::F(28),
            Key::F29 => KeyCode::F(29),
            Key::F30 => KeyCode::F(30),
            Key::F31 => KeyCode::F(31),
            Key::F32 => KeyCode::F(32),
            Key::F33 => KeyCode::F(33),
            Key::F34 => KeyCode::F(34),
            Key::F35 => KeyCode::F(35),
            _ => return,
        };
        emit(code);
    }
}

fn mouse_button(button: Button) -> Option<MouseButton> {
    match button {
        Button::Left => Some(MouseButton::Left),
        Button::Right => Some(MouseButton::Right),
        Button::Middle => Some(MouseButton::Middle),
        _ => None,
    }
}

// Bevy reconciles modifier-only changes at the end of a batch. Wayland
// may send Ctrl down, a key and Ctrl up in one batch without modifier keys.
// Read the ordered raw messages and convert each key at its own position.
fn read(
    mut events: MessageReader<RawWinitWindowEvent>,
    mut device: Local<Device>,
    mut clipboard: ResMut<bevy::clipboard::Clipboard>,
    mut out: MessageWriter<CrosstermMessage>,
    primary: Single<(Entity, &Window), With<PrimaryWindow>>,
    grid: Res<WindowedContext>,
    texture: Single<&TerminalTexture, With<WindowedContext>>,
) {
    let (id, window) = *primary;
    let mut send = |event| {
        out.write(CrosstermMessage(event));
    };
    if let Ok(size) = grid.size()
        && device.size.replace(size) != Some(size)
    {
        send(Event::Resize(size.width, size.height));
    }
    let primary_id = WINIT_WINDOWS.with_borrow(|windows| windows.get_window(id).map(|w| w.id()));
    for raw in events
        .read()
        .filter(|raw| Some(raw.window_id) == primary_id)
    {
        let event = &raw.event;
        match event {
            WindowEvent::ModifiersChanged(mods) => {
                device.state = mods.state();
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => {
                let key = converters::convert_keyboard_input(event, id);
                // These are the terminal emulator's paste gestures. Keep Ctrl+V
                // for Rig's image binding and paste before the next key.
                let paste = match &key.logical_key {
                    Key::Insert => device.modifiers() == KeyModifiers::SHIFT,
                    Key::Character(ch) => {
                        ch.eq_ignore_ascii_case("v")
                            && device.modifiers() == (KeyModifiers::CONTROL | KeyModifiers::SHIFT)
                    }
                    _ => false,
                };
                if !key.state.is_pressed() || !paste {
                    device.key(&key, &mut send);
                } else if !key.repeat {
                    match clipboard.fetch_text().poll_result() {
                        Some(Ok(text)) => send(Event::Paste(text)),
                        _ => bevy_log::warn!("could not read text from the clipboard"),
                    }
                }
            }
            WindowEvent::Ime(Ime::Commit(value)) => {
                for ch in value.chars() {
                    send(Event::Key(KeyEvent::from(KeyCode::Char(ch))));
                }
            }
            WindowEvent::Focused(focus) => {
                if *focus {
                    send(Event::FocusGained);
                } else {
                    device.blur(&mut send);
                }
            }
            WindowEvent::CursorLeft { .. } => device.pointer = None,
            WindowEvent::MouseInput { state, button, .. } if !state.is_pressed() => {
                if let Some(button) = mouse_button(*button)
                    && device.button == Some(button)
                    && let Some((column, row)) = device.last_cell
                {
                    device.button = None;
                    send(Event::Mouse(MouseEvent {
                        kind: MouseEventKind::Up(button),
                        column,
                        row,
                        modifiers: device.modifiers(),
                    }));
                }
            }
            _ => {
                let Some(geometry) = texture.measured() else {
                    continue;
                };
                if let WindowEvent::CursorMoved { position, .. } = event {
                    device.pointer = Some(
                        Vec2::new(position.x as f32, position.y as f32) / window.scale_factor(),
                    );
                }
                let Some(position) = device.pointer else {
                    continue;
                };
                let span = geometry.logical_size();
                let point = position - (window.size() - span) * 0.5;
                let dims = geometry.grid();
                let cell = point / span * Vec2::new(f32::from(dims.width), f32::from(dims.height));
                if !point.cmpge(Vec2::ZERO).all() || !point.cmplt(span).all() {
                    continue;
                }
                device.last_cell = Some((cell.x as u16, cell.y as u16));
                let modifiers = device.modifiers();
                let mut mouse = |kind| {
                    send(Event::Mouse(MouseEvent {
                        kind,
                        column: cell.x as u16,
                        row: cell.y as u16,
                        modifiers,
                    }))
                };
                match event {
                    WindowEvent::CursorMoved { .. } => mouse(
                        device
                            .button
                            .map_or(MouseEventKind::Moved, MouseEventKind::Drag),
                    ),
                    WindowEvent::MouseInput { button, .. } => {
                        let Some(button) = mouse_button(*button) else {
                            continue;
                        };
                        device.button = Some(button);
                        mouse(MouseEventKind::Down(button));
                    }
                    WindowEvent::MouseWheel { delta, .. } => {
                        device.wheel += match delta {
                            MouseScrollDelta::LineDelta(_, y) => *y,
                            MouseScrollDelta::PixelDelta(pos) => {
                                pos.y as f32 / geometry.physical_cell_size().y
                            }
                        };
                        let lines = device.wheel.trunc().clamp(-100., 100.) as i32;
                        device.wheel = device.wheel.fract();
                        for _ in 0..lines.abs() {
                            mouse(if lines > 0 {
                                MouseEventKind::ScrollUp
                            } else {
                                MouseEventKind::ScrollDown
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
