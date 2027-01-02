//! What is beside her, in Rig's own terminal look: what she says, as Rig draws markdown, and the line
//! the person types, edited as Rig's input is and level with her.

use std::time::Duration;

use bevy::color::ColorToPacked;
use bevy::math::Vec2;
use bevy::prelude::{Alpha, ComputedNode, UiGlobalTransform};
use bevy::time::{Real, Time};
use bevy::window::Window;
use bevy_ecs::prelude::*;
use rig_tui::crossterm::event::{KeyCode, KeyEventKind};
use rig_tui::ratatui::layout::Position;
use rig_tui::ratatui::style::{Color, Style};
use rig_tui::ratatui::text::{Line, Span};
use rig_tui::ratatui::widgets::Paragraph;
use rig_tui::{
    Editor, EditorKeys, InputAction, RatatuiTerminal, SurfaceEvents, TerminalRenderConfig,
    TerminalSizing, Theme, TuiSurface,
};

use super::{Body, DARK, EDGE, LIGHT, Life, columns};
use crate::fox::Look;
use crate::toy::{Did, FoxWindow, Shown};

/// Whose cells are [`CELL`](super::CELL) wide.
const TEXT: f32 = 15.0;
/// How long the keys take at most to come back for a line that is opened right after
/// another.
const RETURN: Duration = Duration::from_millis(500);
/// Who is written to. Another agent's name is above the line, which has no room for it.
fn who(shown: &Look) -> &'static str {
    if shown.other { "› " } else { "33 › " }
}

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
    /// The line was opened before the keys of the one before were taken back, which is
    /// still to come and is no end of this one.
    early: bool,
    /// They were, and if they are not here again by then, the person went on elsewhere.
    due: Option<Duration>,
    /// What she says as rows, and what of it, how wide and how many they were made for.
    written: (Option<String>, u16, u16, Vec<Line<'static>>),
    /// What is drawn: the rows, how wide they are, and where the cursor is.
    drawn: Option<(Vec<Line<'static>>, u16, Option<Position>)>,
}

/// The grid, in her colours.
pub fn grid(window: Entity) -> impl Bundle {
    let mut config = TerminalRenderConfig {
        sizing: TerminalSizing::FromFont {
            font_size: TEXT,
            line_height: 1.0,
        },
        ..rig_tui::render_config()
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
    time: Res<Time<Real>>,
    mut did: MessageWriter<Did>,
) {
    let (mut text, mut editor, events) = text.into_inner();
    let mut left = text.focused && !window.focused;
    text.focused = window.focused;
    if !text.open || text.ended {
        return;
    }
    if window.focused {
        text.due = None;
    } else if left && std::mem::take(&mut text.early) {
        text.due = Some(time.elapsed() + RETURN);
        left = false;
    } else if text.due.is_some_and(|due| due <= time.elapsed()) {
        left = true;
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
    let open = shown.0.line;
    if text.open != open {
        (text.early, text.due) = (open && text.focused, None);
        editor.clear();
        text.open = open;
        text.ending = None;
        text.ended = false;
        window.into_inner().ime_enabled = open;
    }
    let (room, mut rows) = (columns(life.room), life.rows);
    if open {
        rows = rows.saturating_sub(1);
    }
    let said = &shown.0.said;
    if (&text.written.0, text.written.1, text.written.2) != (said, room, rows) {
        let lines = said.as_deref().map(|said| written(said, room, rows));
        text.written = (said.clone(), room, rows, lines.unwrap_or_default());
    }
    let mut lines = text.written.3.clone();
    let mut cursor = None;
    if open {
        let who = Span::styled(who(&shown.0), Style::new().fg(terminal_colour(EDGE)));
        let wide = who.width() as u16;
        let (typed, column) = editor.row(room.saturating_sub(wide));
        let mut line = Line::from(who);
        line.extend(typed.spans);
        let at = if life.up { lines.len() } else { 0 };
        lines.insert(at, line);
        cursor = Some(Position::new(wide + column, at as u16));
    }
    if lines.is_empty() {
        return;
    }
    let widest = lines.iter().map(Line::width).max().unwrap_or_default() as u16;
    let wide = if open { room } else { widest.max(1) };
    let now = (lines, wide, cursor);
    if text.drawn.as_ref() == Some(&now) {
        return;
    }
    let (lines, wide, cursor) = &now;
    let high = lines.len() as u16;
    let size = terminal.grid().size();
    if (size.width, size.height) != (*wide, high) {
        terminal.resize_grid(*wide, high);
    }
    let light = Style::new().fg(terminal_colour(LIGHT));
    terminal.draw(|frame| {
        frame.render_widget(Paragraph::new(lines.clone()).style(light), frame.area());
        if let Some(cursor) = cursor {
            frame.set_cursor_position(*cursor);
        }
    });
    text.drawn = Some(now);
}

fn terminal_colour(colour: bevy::color::Color) -> Color {
    let [red, green, blue, _] = colour.to_srgba().to_u8_array();
    Color::Rgb(red, green, blue)
}

/// `said` as rows this `wide`, or as many from its beginning as there are, `…` the last.
pub fn written(said: &str, wide: u16, rows: u16) -> Vec<Line<'static>> {
    let (wide, rows) = (usize::from(wide), usize::from(rows));
    let lines = rig_tui::markdown::render(said, &Theme::default(), Some(wide));
    let lines: Vec<_> = lines.iter().map(|line| line.colored()).collect();
    let mut lines = rig_tui::wrap::wrap_all(&lines, wide);
    if lines.len() > rows {
        lines.truncate(rows.saturating_sub(1));
        lines.push(Line::raw("…"));
    }
    lines
}

/// Has an input method show its choices below the cursor.
pub fn place(
    window: Single<&mut Window, With<FoxWindow>>,
    text: Single<(&Text, &ComputedNode, &UiGlobalTransform)>,
) {
    let (text, node, transform) = *text;
    let Some((rows, columns, Some(cursor))) = &text.drawn else {
        return;
    };
    let mut window = window.into_inner();
    let corner = transform.translation - node.size() / 2.0;
    let cell = node.size() / Vec2::new(f32::from(*columns), rows.len() as f32);
    let under = corner + cell * Vec2::new(f32::from(cursor.x), f32::from(cursor.y + 1));
    let at = under / window.scale_factor();
    if text.open && window.ime_position != at {
        window.ime_position = at;
    }
}
