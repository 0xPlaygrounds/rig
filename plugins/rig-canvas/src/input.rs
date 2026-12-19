//! Window input translation, single-recipient focus routing, and OS clipboard
//! bridging for Rig Canvas.
//!
//! Runs in `PreUpdate` `.after(WindowedSystems).before(TuiPreUpdateSystems::RunKeys)`
//! so every keystroke, paste, wheel notch, and pointer click is dispatched on
//! the exact same frame without stranding events in reactive low-power mode.

use bevy::clipboard::Clipboard;
use bevy::input::ButtonState;
use bevy::input::keyboard::{Key, KeyCode as BevyKeyCode, KeyboardInput};
use bevy::input::mouse::{MouseButtonInput, MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::window::{
    FileDragAndDrop, Ime, PrimaryWindow, RequestRedraw as WindowRedraw, WindowFocused,
};
use bevy_ratatui::MouseCell;
use rig_tui::crossterm::event::{
    Event as TermEvent, KeyCode as TermKeyCode, KeyEvent as TermKeyEvent,
    KeyEventKind as TermKeyEventKind, KeyEventState, KeyModifiers, MouseButton as TermMouseButton,
    MouseEvent as TermMouseEvent, MouseEventKind,
};
use rig_tui::{CopyToClipboard, KeyInput, PendingInput, RequestRedraw as TuiRedraw};

use crate::screen::{CanvasMode, NativePanePlacement};

/// Pixels scrolled per wheel line notch in the native transcript pane.
const WHEEL_LINE_PIXELS: f32 = 36.0;

/// Per-frame input state for Canvas routing.
#[derive(Resource, Default, Debug)]
pub(crate) struct CanvasInputState {
    /// Physical positions identify held keys, not their logical meaning.
    held: std::collections::HashMap<BevyKeyCode, KeyModifiers>,
    /// Whether an IME composition preedit is currently active.
    pub(crate) ime_composing: bool,
    /// Which mouse button is currently dragging inside the TUI surface, if any.
    pub(crate) tui_drag: Option<TermMouseButton>,
    /// Last cell sent during a TUI drag (suppresses redundant identical drag events).
    pub(crate) last_drag_cell: Option<ratatui::layout::Position>,
    /// Accumulated scroll delta (positive = down, negative = up) for the native
    /// Markdown transcript this frame.
    pub(crate) native_scroll_delta: f32,
}

impl CanvasInputState {
    fn modifiers(&self) -> KeyModifiers {
        self.held
            .values()
            .copied()
            .fold(KeyModifiers::NONE, |a, b| a | b)
    }

    // Observe events in order: a frame-wide ButtonInput snapshot loses short
    // chords and mistakes remapped text keys for physical modifiers.
    fn update_modifier(&mut self, key: &KeyboardInput) {
        self.held.remove(&key.key_code);
        if key.state == ButtonState::Pressed {
            let modifier = match key.logical_key {
                Key::Control => KeyModifiers::CONTROL,
                Key::Alt => KeyModifiers::ALT,
                Key::Shift => KeyModifiers::SHIFT,
                Key::Super => KeyModifiers::SUPER,
                _ => return,
            };
            self.held.insert(key.key_code, modifier);
        }
    }
}

/// Pure translation from a Bevy [`KeyboardInput`] + active modifiers into a
/// crossterm [`TermEvent`]. Never double-emits both logical key and text.
#[must_use]
pub fn translate_key_event(
    input: &KeyboardInput,
    modifiers: KeyModifiers,
    ime_composing: bool,
) -> Option<TermEvent> {
    // Only forward Press / Repeat for normal typing; Release is translated with
    // `KeyEventKind::Release` so bindings requesting releases still see it.
    let kind = match input.state {
        ButtonState::Pressed if input.repeat => TermKeyEventKind::Repeat,
        ButtonState::Pressed => TermKeyEventKind::Press,
        ButtonState::Released => TermKeyEventKind::Release,
    };

    if ime_composing && matches!(input.logical_key, Key::Character(_)) {
        return None;
    }

    let make = |code: TermKeyCode, mods: KeyModifiers| {
        Some(TermEvent::Key(TermKeyEvent {
            code,
            modifiers: mods,
            kind,
            state: KeyEventState::NONE,
        }))
    };

    match &input.logical_key {
        Key::Enter => make(TermKeyCode::Enter, modifiers),
        Key::Backspace => make(TermKeyCode::Backspace, modifiers),
        Key::Delete => make(TermKeyCode::Delete, modifiers),
        Key::Escape => make(TermKeyCode::Esc, modifiers),
        Key::Tab => {
            if modifiers.contains(KeyModifiers::SHIFT) {
                make(TermKeyCode::BackTab, modifiers)
            } else {
                make(TermKeyCode::Tab, modifiers)
            }
        }
        Key::ArrowLeft => make(TermKeyCode::Left, modifiers),
        Key::ArrowRight => make(TermKeyCode::Right, modifiers),
        Key::ArrowUp => make(TermKeyCode::Up, modifiers),
        Key::ArrowDown => make(TermKeyCode::Down, modifiers),
        Key::Home => make(TermKeyCode::Home, modifiers),
        Key::End => make(TermKeyCode::End, modifiers),
        Key::PageUp => make(TermKeyCode::PageUp, modifiers),
        Key::PageDown => make(TermKeyCode::PageDown, modifiers),
        Key::Insert => make(TermKeyCode::Insert, modifiers),
        Key::Space => {
            if kind == TermKeyEventKind::Release {
                return make(TermKeyCode::Char(' '), modifiers);
            }
            make(TermKeyCode::Char(' '), modifiers - KeyModifiers::SHIFT)
        }
        Key::F1 => make(TermKeyCode::F(1), modifiers),
        Key::F2 => make(TermKeyCode::F(2), modifiers),
        Key::F3 => make(TermKeyCode::F(3), modifiers),
        Key::F4 => make(TermKeyCode::F(4), modifiers),
        Key::F5 => make(TermKeyCode::F(5), modifiers),
        Key::F6 => make(TermKeyCode::F(6), modifiers),
        Key::F7 => make(TermKeyCode::F(7), modifiers),
        Key::F8 => make(TermKeyCode::F(8), modifiers),
        Key::F9 => make(TermKeyCode::F(9), modifiers),
        Key::F10 => make(TermKeyCode::F(10), modifiers),
        Key::F11 => make(TermKeyCode::F(11), modifiers),
        Key::F12 => make(TermKeyCode::F(12), modifiers),
        Key::Character(s) => {
            let text = s.as_str();
            if text.is_empty() {
                return None;
            }
            let mut chars = text.chars();
            let first = chars.next()?;
            let is_single = chars.next().is_none();

            if modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) {
                // Normalize control/alt chords to lowercase char so `Ctrl+C`,
                // `Alt+B`, etc. match `rig-tui`'s `KeyPress::ctrl('c')`.
                let base = first.to_ascii_lowercase();
                let mods = if first.is_ascii_uppercase() {
                    modifiers
                } else {
                    modifiers - KeyModifiers::SHIFT
                };
                return make(TermKeyCode::Char(base), mods);
            }

            if kind == TermKeyEventKind::Release {
                return make(TermKeyCode::Char(first), modifiers - KeyModifiers::SHIFT);
            }

            if is_single {
                // Plain typed character: strip SHIFT because `first` already
                // reflects case/punctuation (matches crossterm).
                make(TermKeyCode::Char(first), modifiers - KeyModifiers::SHIFT)
            } else {
                // Multi-codepoint grapheme cluster (e.g. composed emoji).
                Some(TermEvent::Paste(text.to_owned()))
            }
        }
        _ => {
            // Fallback for Control+letter when winit reports Dead/Unidentified
            // or non-ASCII layout keys.
            if modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
                && let Some(c) = physical_ascii_letter(input.key_code)
            {
                return make(TermKeyCode::Char(c), modifiers);
            }
            None
        }
    }
}

fn physical_ascii_letter(code: BevyKeyCode) -> Option<char> {
    Some(match code {
        BevyKeyCode::KeyA => 'a',
        BevyKeyCode::KeyB => 'b',
        BevyKeyCode::KeyC => 'c',
        BevyKeyCode::KeyD => 'd',
        BevyKeyCode::KeyE => 'e',
        BevyKeyCode::KeyF => 'f',
        BevyKeyCode::KeyG => 'g',
        BevyKeyCode::KeyH => 'h',
        BevyKeyCode::KeyI => 'i',
        BevyKeyCode::KeyJ => 'j',
        BevyKeyCode::KeyK => 'k',
        BevyKeyCode::KeyL => 'l',
        BevyKeyCode::KeyM => 'm',
        BevyKeyCode::KeyN => 'n',
        BevyKeyCode::KeyO => 'o',
        BevyKeyCode::KeyP => 'p',
        BevyKeyCode::KeyQ => 'q',
        BevyKeyCode::KeyR => 'r',
        BevyKeyCode::KeyS => 's',
        BevyKeyCode::KeyT => 't',
        BevyKeyCode::KeyU => 'u',
        BevyKeyCode::KeyV => 'v',
        BevyKeyCode::KeyW => 'w',
        BevyKeyCode::KeyX => 'x',
        BevyKeyCode::KeyY => 'y',
        BevyKeyCode::KeyZ => 'z',
        _ => return None,
    })
}

fn translate_mouse_button(button: MouseButton) -> Option<TermMouseButton> {
    match button {
        MouseButton::Left => Some(TermMouseButton::Left),
        MouseButton::Right => Some(TermMouseButton::Right),
        MouseButton::Middle => Some(TermMouseButton::Middle),
        _ => None,
    }
}

/// Translates Bevy window input into `rig_tui::PendingInput` (or routes it to
/// the active native Markdown pane) in `PreUpdate` before `RunKeys`.
pub(crate) fn translate_window_input(
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    mouse_cell: Res<MouseCell>,
    placement: Res<NativePanePlacement>,
    mut mode: ResMut<CanvasMode>,
    mut state: ResMut<CanvasInputState>,
    mut pending: ResMut<PendingInput>,
    mut clipboard: Option<ResMut<Clipboard>>,
    mut key_events: MessageReader<KeyboardInput>,
    mut ime_events: MessageReader<Ime>,
    mut mouse_buttons: MessageReader<MouseButtonInput>,
    mut mouse_wheels: MessageReader<MouseWheel>,
    mut focus_events: MessageReader<WindowFocused>,
    mut drop_events: MessageReader<FileDragAndDrop>,
    mut tui_redraw: MessageWriter<TuiRedraw>,
    mut win_redraw: MessageWriter<WindowRedraw>,
) {
    state.native_scroll_delta = 0.0;
    let cursor_pos = window
        .as_deref()
        .and_then(|window| window.cursor_position());
    let pointer_in_native = placement
        .active_rect
        .zip(cursor_pos)
        .is_some_and(|(rect, pos)| rect.contains(pos));

    // 1. Focus changes (clear transient state on focus loss).
    for focused in focus_events.read() {
        if focused.focused {
            pending.0.push(KeyInput::Event(TermEvent::FocusGained));
        } else {
            state.held.clear();
            state.ime_composing = false;
            state.tui_drag = None;
            state.last_drag_cell = None;
            pending.0.push(KeyInput::Event(TermEvent::FocusLost));
        }
    }

    // 2. IME composition & commit.
    for ime in ime_events.read() {
        match ime {
            Ime::Enabled { .. } => {}
            Ime::Preedit { value, .. } => {
                state.ime_composing = !value.is_empty();
            }
            Ime::Commit { value, .. } => {
                state.ime_composing = false;
                if !value.is_empty() {
                    pending
                        .0
                        .push(KeyInput::Event(TermEvent::Paste(value.clone())));
                }
            }
            Ime::Disabled { .. } => {
                state.ime_composing = false;
            }
        }
    }

    // 3. Keyboard events.
    for key in key_events.read() {
        state.update_modifier(key);
        let modifiers = state.modifiers();
        let is_press = key.state == ButtonState::Pressed && !key.repeat;

        // Hot-swap transcript renderer: Alt+M or F2 (never forwarded to TUI).
        if is_press
            && !state.ime_composing
            && (matches!(key.logical_key, Key::F2)
                || (modifiers == KeyModifiers::ALT
                    && matches!(
                        &key.logical_key,
                        Key::Character(s) if s.eq_ignore_ascii_case("m")
                    )))
        {
            *mode = mode.toggled();
            tui_redraw.write(TuiRedraw);
            win_redraw.write(WindowRedraw);
            continue;
        }

        // Explicit window clipboard paste: Ctrl+Shift+V or Super+V.
        if is_press
            && !state.ime_composing
            && ((modifiers == (KeyModifiers::CONTROL | KeyModifiers::SHIFT)
                || modifiers == KeyModifiers::SUPER)
                && matches!(
                    &key.logical_key,
                    Key::Character(s) if s.eq_ignore_ascii_case("v")
                ))
        {
            if let Some(clip) = clipboard.as_deref_mut()
                && let Some(Ok(text)) = clip.fetch_text().poll_result()
                && !text.is_empty()
            {
                pending.0.push(KeyInput::Event(TermEvent::Paste(text)));
            }
            continue;
        }

        if let Some(event) = translate_key_event(key, modifiers, state.ime_composing) {
            pending.0.push(KeyInput::Event(event));
        }
    }

    let modifiers = state.modifiers();

    // 4. OS file drag-and-drop -> paste path into Rig editor (which handles
    // image attachment references natively via `clipboard::dropped_images`).
    for drop in drop_events.read() {
        if let FileDragAndDrop::DroppedFile { path_buf, .. } = drop {
            let path_text = path_buf.to_string_lossy().into_owned();
            if !path_text.is_empty() {
                pending.0.push(KeyInput::Event(TermEvent::Paste(path_text)));
            }
        }
    }

    // 5. Mouse buttons & drags (single recipient: native pane OR TUI).
    for button_event in mouse_buttons.read() {
        let Some(term_button) = translate_mouse_button(button_event.button) else {
            continue;
        };
        match button_event.state {
            ButtonState::Pressed => {
                if pointer_in_native {
                    // Bevy UI picking owns clicks inside the active native pane.
                    continue;
                }
                if let Some(cell) = mouse_cell.0 {
                    state.tui_drag = Some(term_button);
                    state.last_drag_cell = Some(cell);
                    pending
                        .0
                        .push(KeyInput::Event(TermEvent::Mouse(TermMouseEvent {
                            kind: MouseEventKind::Down(term_button),
                            column: cell.x,
                            row: cell.y,
                            modifiers,
                        })));
                }
            }
            ButtonState::Released => {
                if state.tui_drag == Some(term_button) {
                    state.tui_drag = None;
                    let cell = mouse_cell.0.or(state.last_drag_cell.take());
                    state.last_drag_cell = None;
                    if let Some(cell) = cell {
                        pending
                            .0
                            .push(KeyInput::Event(TermEvent::Mouse(TermMouseEvent {
                                kind: MouseEventKind::Up(term_button),
                                column: cell.x,
                                row: cell.y,
                                modifiers,
                            })));
                    }
                }
            }
        }
    }

    // Continue active TUI drag when cursor moves to a new terminal cell.
    if let Some(term_button) = state.tui_drag
        && let Some(cell) = mouse_cell.0
        && state.last_drag_cell != Some(cell)
    {
        state.last_drag_cell = Some(cell);
        pending
            .0
            .push(KeyInput::Event(TermEvent::Mouse(TermMouseEvent {
                kind: MouseEventKind::Drag(term_button),
                column: cell.x,
                row: cell.y,
                modifiers,
            })));
    }

    // 6. Mouse wheel (single recipient: native pane OR TUI).
    for wheel in mouse_wheels.read() {
        if pointer_in_native && state.tui_drag.is_none() {
            let delta = match wheel.unit {
                MouseScrollUnit::Line => -wheel.y * WHEEL_LINE_PIXELS,
                MouseScrollUnit::Pixel => -wheel.y,
            };
            state.native_scroll_delta += delta;
            continue;
        }
        if let Some(cell) = mouse_cell.0 {
            let kind = if wheel.y > 0.0 {
                MouseEventKind::ScrollUp
            } else if wheel.y < 0.0 {
                MouseEventKind::ScrollDown
            } else {
                continue;
            };
            pending
                .0
                .push(KeyInput::Event(TermEvent::Mouse(TermMouseEvent {
                    kind,
                    column: cell.x,
                    row: cell.y,
                    modifiers,
                })));
        }
    }
}

/// Bridges `rig_tui::CopyToClipboard` messages to Bevy's native OS clipboard
/// instead of writing OSC 52 escape sequences.
pub(crate) fn bridge_clipboard_copy(
    mut copies: MessageReader<CopyToClipboard>,
    mut clipboard: Option<ResMut<Clipboard>>,
) {
    let mut latest = None;
    for CopyToClipboard(text) in copies.read() {
        latest = Some(text.as_str());
    }
    if let (Some(text), Some(clip)) = (latest, clipboard.as_deref_mut()) {
        let _ = clip.set_text(text);
    }
}
