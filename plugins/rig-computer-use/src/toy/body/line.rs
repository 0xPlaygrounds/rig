//! The line the person types in beside her: Bevy's `EditableText`, edited by the keys of her window
//! alone.
//!
//! Bevy hands the keys of all windows to the entity with the input focus, and its `TextInputPlugin`
//! edits with them, and turns the input method of Rig's own window off. So hers are read here.

use bevy::clipboard::Clipboard;
use bevy::input::ButtonState;
use bevy::input::keyboard::{Key, KeyCode, KeyboardInput};
use bevy::input_focus::{FocusCause, FocusedInput, InputFocus};
use bevy::prelude::{ComputedNode, UiGlobalTransform};
use bevy::text::{EditableText, FontCx, LayoutCx, PreeditCursor, TextEdit};
use bevy::window::{Ime, Window};
use bevy_ecs::prelude::*;

use super::Body;
use crate::fox::Beside;
use crate::toy::{Did, FoxWindow, Shown};

/// Whether keys are used as on a Mac.
const MAC: bool = cfg!(target_os = "macos");

/// On the text of the line.
#[derive(Component, Default)]
pub struct Line {
    pub open: bool,
    /// What had the input focus before.
    before: Option<Entity>,
    /// The key that ends the line, until it is up, and whether it sends it.
    ending: Option<(KeyCode, bool)>,
    /// Told that it ended: what comes until it is closed is not for it.
    ended: bool,
    /// Whether her window had the keys in the last frame.
    focused: bool,
    held: Held,
}

/// The keys held that change what others do.
#[derive(Default, Clone, Copy)]
struct Held {
    shift: bool,
    control: bool,
    alt: bool,
    logo: bool,
}

impl Line {
    /// Opens it, empty, with `before` to get the input focus back.
    pub fn open(&mut self, before: Option<Entity>) {
        *self = Self {
            open: true,
            before,
            ..Self::default()
        };
    }

    /// Closes it, and gives the input focus back if `me`, the line, still has it.
    pub fn close(&mut self, me: Entity, focus: &mut InputFocus) {
        if self.open && focus.get() == Some(me) {
            match self.before {
                Some(before) => focus.set(before, FocusCause::Navigated),
                None => focus.clear(),
            }
        }
        *self = Self::default();
    }
}

/// Opens and closes the line as [`Shown`] has it.
pub fn open(
    shown: Res<Shown>,
    window: Single<&mut Window, With<FoxWindow>>,
    line: Single<(Entity, &mut Line, &mut EditableText)>,
    mut focus: ResMut<InputFocus>,
) {
    let (me, mut line, mut text) = line.into_inner();
    let open = shown.0.beside == Beside::Line;
    if line.open == open {
        return;
    }
    if open {
        text.clear();
        line.open(focus.get());
        focus.set(me, FocusCause::Navigated);
    } else {
        line.close(me, &mut focus);
    }
    window.into_inner().ime_enabled = open;
}

/// What a key that is down does to the text.
fn edit(input: &KeyboardInput, held: Held, clipboard: &mut Clipboard) -> Option<TextEdit> {
    let command = if MAC { held.logo } else { held.control };
    let by_word = if MAC { held.alt } else { held.control };
    let marks = held.shift;
    Some(match &input.logical_key {
        Key::ArrowLeft if MAC && command => TextEdit::TextStart(marks),
        Key::ArrowRight if MAC && command => TextEdit::TextEnd(marks),
        Key::ArrowLeft if by_word => TextEdit::WordLeft(marks),
        Key::ArrowRight if by_word => TextEdit::WordRight(marks),
        Key::ArrowLeft => TextEdit::Left(marks),
        Key::ArrowRight => TextEdit::Right(marks),
        Key::Home => TextEdit::TextStart(marks),
        Key::End => TextEdit::TextEnd(marks),
        Key::Backspace if by_word => TextEdit::BackspaceWord,
        Key::Backspace => TextEdit::Backspace,
        Key::Delete if by_word => TextEdit::DeleteWord,
        Key::Delete => TextEdit::Delete,
        Key::Character(key) if command => {
            // Of a script without these letters, the keys where they would be.
            let key = match letter(input.key_code) {
                Some(letter) if !key.is_ascii() => letter.to_owned(),
                _ => key.to_lowercase(),
            };
            match key.as_str() {
                "a" => TextEdit::SelectAll,
                "c" => TextEdit::Copy,
                "x" => TextEdit::Cut,
                "v" => {
                    let text = clipboard.fetch_text().poll_result()?.ok()?;
                    let words: Vec<&str> = text.split_whitespace().collect();
                    TextEdit::Insert(plain(&words.join(" ")).into())
                }
                _ => return None,
            }
        }
        _ if held.control || held.logo || (held.alt && !MAC) => return None,
        _ => {
            let text = plain(input.text.as_ref()?);
            if text.is_empty() {
                return None;
            }
            TextEdit::Insert(text.into())
        }
    })
}

/// `text` without what no line shows.
fn plain(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
}

/// The letter of a shortcut that a key has on a Latin keyboard.
fn letter(key: KeyCode) -> Option<&'static str> {
    match key {
        KeyCode::KeyA => Some("a"),
        KeyCode::KeyC => Some("c"),
        KeyCode::KeyX => Some("x"),
        KeyCode::KeyV => Some("v"),
        _ => None,
    }
}

/// Edits the line with what is typed in her window, and tells of its end.
pub fn be_typed(
    mut keys: MessageReader<KeyboardInput>,
    mut methods: MessageReader<Ime>,
    window: Single<(Entity, &Window), With<FoxWindow>>,
    line: Single<(&mut Line, &mut EditableText)>,
    mut fonts: ResMut<FontCx>,
    mut layouts: ResMut<LayoutCx>,
    mut clipboard: ResMut<Clipboard>,
    mut did: MessageWriter<Did>,
) {
    let (hers, window) = *window;
    let (mut line, mut text) = line.into_inner();
    if !line.open || line.ended {
        keys.clear();
        methods.clear();
        return;
    }
    // At once, for what is written to be whole when it ends in this frame.
    let mut apply = |text: &mut Mut<EditableText>, clipboard: &mut Clipboard| {
        if !text.pending_edits.is_empty() {
            text.apply_pending_edits(&mut fonts.context, &mut layouts.0, clipboard, |_| true);
        }
    };

    let composed = text.is_composing();
    let methods = methods.read().filter_map(|method| match method {
        Ime::Preedit {
            window,
            value,
            cursor,
        } if *window == hers => Some(TextEdit::ImeSetCompose {
            value: value.as_str().into(),
            cursor: cursor.map(|(anchor, focus)| PreeditCursor { anchor, focus }),
        }),
        Ime::Commit { window, value } if *window == hers => Some(TextEdit::ImeCommit {
            value: plain(value).into(),
        }),
        Ime::Enabled { window } | Ime::Disabled { window } if *window == hers => {
            Some(TextEdit::clear_ime_compose())
        }
        _ => None,
    });
    methods.for_each(|edit| text.queue_edit(edit));
    apply(&mut text, &mut clipboard);
    // The keys that end a composition are still the input method's.
    let composing = composed || text.is_composing();

    let mut over = None;
    for input in keys.read().filter(|input| input.window == hers) {
        let down = input.state == ButtonState::Pressed;
        match &input.logical_key {
            Key::Shift => line.held.shift = down,
            Key::Control => line.held.control = down,
            Key::Alt => line.held.alt = down,
            Key::Super => line.held.logo = down,
            _ if !down => {
                if let Some((_, sends)) = line.ending.filter(|(key, _)| *key == input.key_code) {
                    over = Some(sends);
                    break;
                }
            }
            _ if composing || line.ending.is_some() => {}
            Key::Enter | Key::Escape if input.repeat => {}
            Key::Enter => line.ending = Some((input.key_code, true)),
            Key::Escape => line.ending = Some((input.key_code, false)),
            _ => {
                let held = line.held;
                if let Some(edit) = edit(input, held, &mut clipboard) {
                    text.queue_edit(edit);
                }
            }
        }
    }
    if line.focused && !window.focused {
        line.held = Held::default();
        // Its release goes to another window.
        over = over.or(line.ending.map(|(_, sends)| sends));
    }
    line.focused = window.focused;
    apply(&mut text, &mut clipboard);
    if let Some(sends) = over {
        line.ended = true;
        did.write(Did::Wrote(sends.then(|| text.value().to_string())));
    }
}

/// Keeps the keys of her window, which Bevy hands to the line, from going on to Rig's own. Rig's go
/// on as they would without her.
pub fn keep_keys(
    mut key: On<FocusedInput<KeyboardInput>>,
    lines: Query<(), With<Line>>,
    windows: Query<(), With<FoxWindow>>,
) {
    if lines.contains(key.focused_entity) && windows.contains(key.input.window) {
        key.propagate(false);
    }
}

/// Has the input method show its choices below the caret.
pub fn place(
    window: Single<&mut Window, With<FoxWindow>>,
    body: Single<&Body>,
    lines: Query<(&Line, &EditableText, &ComputedNode, &UiGlobalTransform)>,
) {
    let mut window = window.into_inner();
    let Ok((line, text, node, transform)) = lines.get(body.typed) else {
        return;
    };
    if !line.open {
        return;
    }
    let caret = text.editor.ime_cursor_area();
    let caret = bevy::math::Vec2::new(caret.x0 as f32, caret.y1 as f32);
    let within = caret + node.content_box().min - text.viewport.offset;
    let at = transform.affine().transform_point2(within) / window.scale_factor();
    if window.ime_position.distance_squared(at) > 1e-4 {
        window.ime_position = at;
    }
}
