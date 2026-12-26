//! What is beside her, in Rig's own terminal look: the line the person types, edited as Rig's input
//! is, or what she says, cut to fit.

use bevy::color::ColorToPacked;
use bevy::math::Vec2;
use bevy::prelude::{Alpha, ComputedNode, UiGlobalTransform};
use bevy::window::Window;
use bevy_ecs::prelude::*;
use rig_tui::crossterm::event::{KeyCode, KeyEventKind};
use rig_tui::ratatui::layout::Position;
use rig_tui::ratatui::style::{Color, Style};
use rig_tui::ratatui::text::{Line, Span};
use rig_tui::{
    Editor, EditorKeys, InputAction, RatatuiTerminal, SurfaceEvents, TerminalRenderConfig,
    TerminalSizing, TuiSurface,
};

use super::{Body, DARK, EDGE, LIGHT, Life, columns};
use crate::fox::Beside;
use crate::toy::{Did, FoxWindow, Shown};

/// Whose cells are [`CELL`](super::CELL) wide.
const TEXT: f32 = 15.0;
/// Who is written to.
const WHO: &str = "33 › ";

/// On the grid beside her.
#[derive(Component, Default)]
pub struct Text {
    open: bool,
    /// The key that ends the line, until it is up, and whether it sends it.
    ending: Option<(KeyCode, bool)>,
    /// It was told how the line ended: what comes until it closes is not for it.
    ended: bool,
    /// Whether her window had the keys in the last frame.
    focused: bool,
    /// What is drawn: the text, how wide it is, and where the cursor is.
    drawn: Option<(Line<'static>, u16, Option<u16>)>,
}

/// The grid, in her colours.
pub fn grid(window: Entity) -> impl Bundle {
    let mut config = TerminalRenderConfig {
        sizing: TerminalSizing::FromFont {
            font_size: TEXT,
            line_height: 1.0,
        },
        ..TerminalRenderConfig::default()
    };
    config.theme.background = DARK;
    config.theme.foreground = LIGHT;
    config.cursor.color = LIGHT.with_alpha(0.6);
    // It would take a frame each time.
    config.cursor.blink_hz = None;
    (
        TuiSurface::bundle(window, 1, 1),
        config,
        Text::default(),
        Editor::default(),
    )
}

/// Edits the line with what is typed in her window, and tells how it ends: once the key that ends it
/// is up, or as with Escape when her window had the keys and loses them.
pub fn be_typed(
    keys: EditorKeys,
    window: Single<&Window, With<FoxWindow>>,
    text: Single<(&mut Text, &mut Editor, &SurfaceEvents)>,
    mut did: MessageWriter<Did>,
) {
    let (mut text, mut editor, events) = text.into_inner();
    let left = text.focused && !window.focused;
    text.focused = window.focused;
    if !text.open || text.ended {
        return;
    }
    let mut over = None;
    for event in &events.0 {
        let key = event.as_key_event();
        if let Some((ending, sends)) = text.ending {
            if key.is_some_and(|key| key.kind == KeyEventKind::Release && key.code == ending) {
                over = Some(sends);
                break;
            }
            continue;
        }
        let pressed = key.filter(|key| key.kind == KeyEventKind::Press);
        // Whatever Rig does with it, here it leaves.
        if let Some(key) = pressed.filter(|key| key.code == KeyCode::Esc) {
            text.ending = Some((key.code, false));
        } else if let (Some(action), Some(key)) = (keys.edit(&mut editor, event), pressed) {
            text.ending = match action {
                InputAction::Send => Some((key.code, true)),
                InputAction::Stop => Some((key.code, false)),
                _ => None,
            };
        }
    }
    if left {
        // The person went on elsewhere: nobody waits for the rest, nor for a key's release that goes to
        // another window.
        over = over.or(Some(text.ending.is_some_and(|(_, sends)| sends)));
    }
    if let Some(sends) = over {
        text.ended = true;
        did.write(Did::Wrote(sends.then(|| editor.text().to_owned())));
    }
}

/// Opens and closes the line, and draws what is beside her when that is new.
pub fn write(
    shown: Res<Shown>,
    window: Single<&mut Window, With<FoxWindow>>,
    life: Single<&Life, With<Body>>,
    text: Single<(&mut Text, &mut Editor, &mut RatatuiTerminal)>,
) {
    let (mut text, mut editor, mut terminal) = text.into_inner();
    let open = shown.0.beside == Beside::Line;
    if text.open != open {
        editor.clear();
        text.open = open;
        text.ending = None;
        text.ended = false;
        window.into_inner().ime_enabled = open;
    }
    let room = columns(life.room);
    let light = Style::new().fg(terminal_colour(LIGHT));
    let now = match &shown.0.beside {
        Beside::Nothing => return,
        Beside::Line => {
            let who = Span::styled(WHO, Style::new().fg(terminal_colour(EDGE)));
            let wide = who.width() as u16;
            let (typed, column) = editor.row(room.saturating_sub(wide));
            let mut line = Line::from(who);
            line.extend(typed.spans.into_iter().map(|span| span.patch_style(light)));
            (line, room, Some(wide + column))
        }
        Beside::Said(said) => {
            let line = Line::styled(cut(said, room), light);
            let wide = (line.width() as u16).max(1);
            (line, wide, None)
        }
    };
    if text.drawn.as_ref() == Some(&now) {
        return;
    }
    let (line, wide, cursor) = &now;
    if terminal.grid().size().width != *wide {
        terminal.resize_grid(*wide, 1);
    }
    terminal.draw(|frame| {
        frame.render_widget(line, frame.area());
        if let Some(column) = cursor {
            frame.set_cursor_position(Position::new(*column, 0));
        }
    });
    text.drawn = Some(now);
}

fn terminal_colour(colour: bevy::color::Color) -> Color {
    let [red, green, blue, _] = colour.to_srgba().to_u8_array();
    Color::Rgb(red, green, blue)
}

/// `text`, or as much of its beginning as fits in `room` columns with `…` after it.
pub fn cut(text: &str, room: u16) -> String {
    let wide = |text: &str| Span::raw(text).width();
    let room = usize::from(room);
    if wide(text) <= room {
        return text.to_owned();
    }
    let ends: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
    let fit = ends.partition_point(|end| wide(text.get(..*end).unwrap_or_default()) < room);
    let end = fit.checked_sub(1).and_then(|last| ends.get(last));
    let kept = end.and_then(|end| text.get(..*end)).unwrap_or_default();
    // Nor is half of a joined emoji kept.
    let kept = kept.trim_end_matches(|c: char| c.is_whitespace() || c == '\u{200d}');
    format!("{kept}…")
}

/// Has an input method show its choices below the cursor.
pub fn place(
    window: Single<&mut Window, With<FoxWindow>>,
    text: Single<(&Text, &ComputedNode, &UiGlobalTransform)>,
) {
    let (text, node, transform) = *text;
    let Some((_, columns, Some(cursor))) = &text.drawn else {
        return;
    };
    let mut window = window.into_inner();
    let corner = transform.translation - node.size() / 2.0;
    let cell = node.size().x / f32::from(*columns);
    let under = corner + Vec2::new(cell * f32::from(*cursor), node.size().y);
    let at = under / window.scale_factor();
    if text.open && window.ime_position != at {
        window.ime_position = at;
    }
}
