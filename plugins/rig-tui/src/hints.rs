//! The key hint in the status line, `? for shortcuts` or, while a turn
//! runs, `esc to interrupt`, and the shortcuts `?` shows under an empty
//! input. Without [`KeyHintsPlugin`] neither shows and `?` is typed; the
//! input still says how to get out of where the keys are: a panel that has
//! them, a question answered in it, an earlier prompt shown.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins((rig_tui::TuiPlugin, rig_tui::hints::KeyHintsPlugin));
//! ```

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_ecs::system::{SystemChangeTick, SystemParam};
use crossterm::event::{Event, KeyCode, KeyEventKind};
use ratatui::layout::Constraint;
use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Padding, Paragraph};
use rig_ecs::agent::ActiveTurn;
use rig_harness::main_agent::ShownAgent;
use unicode_width::UnicodeWidthStr;

use crate::editor::{Editor, MainEditor};
use crate::input::{InputContext, InputSystems, KeyInput, PendingInput, TuiKeys};
use crate::keys::{self, Found, KeyBinding, KeyPress, KeyScope};
use crate::panel::{self, PanelCanvas, PanelSpawns, Placement, TerminalSize, TuiPanel, TuiSystems};
use crate::pick::InlineStrip;
use crate::status::{AppStatus, AppStatusPartsExt, Side, StatusItem, StatusSystems, Tone};
use crate::view::TuiView;

/// Shows the key hint in the status line, and the shortcuts on `?`. The
/// terminal view works without it; [`TuiPlugins`](crate::TuiPlugins) adds
/// it with the view. Without the [`TuiViewPlugin`](crate::TuiViewPlugin),
/// added before it or after, it adds nothing.
#[derive(Default)]
pub struct KeyHintsPlugin;

impl Plugin for KeyHintsPlugin {
    fn build(&self, _app: &mut App) {}

    // In `finish`, after every plugin's `build`, so the order they were
    // added in does not matter.
    fn finish(&self, app: &mut App) {
        if !app.is_plugin_added::<crate::TuiViewPlugin>() {
            return;
        }
        app.add_status_part(&HINT, "Key hint")
            .add_systems(
                TuiKeys,
                toggle
                    .in_set(InputSystems::Filter)
                    .run_if(resource_exists::<TuiView>),
            )
            .add_systems(
                PostUpdate,
                (
                    hint.in_set(StatusSystems::Show)
                        .run_if(resource_exists::<TuiView>),
                    fit.in_set(TuiSystems::Prepare)
                        .run_if(resource_exists::<TuiView>),
                    draw.in_set(TuiSystems::Draw)
                        .run_if(resource_exists::<TuiView>),
                ),
            );
    }
}

/// Where the hint is: after what the agent is doing.
const HINT: StatusItem = StatusItem::new("hint", Side::Left, 55, 10);

/// What `?` lists, as `(key, what it is for)`.
const SHORTCUTS: &[(&str, &str)] = &[
    ("/", "commands"),
    ("@", "files"),
    ("ctrl+v", "paste image"),
    ("ctrl+j", "new line"),
    ("tab", "send after this turn"),
    ("↑", "earlier prompts"),
    ("alt+↑", "select a message"),
    ("pgup, pgdn", "scroll"),
    ("esc", "interrupt"),
    ("ctrl+c", "clear input"),
    ("ctrl+d", "quit"),
];

/// The columns between two shortcuts of a row.
const GAP: usize = 4;

/// On the panel of shortcuts, while it shows.
#[derive(Component)]
pub(crate) struct Shortcuts;

/// Other panels laid out around the shortcuts, for the rows left below
/// the input.
#[derive(SystemParam)]
struct Panels<'w, 's> {
    other: Query<
        'w,
        's,
        (
            Entity,
            &'static TuiPanel,
            Option<&'static Editor>,
            Has<InlineStrip>,
        ),
        Without<Shortcuts>,
    >,
    spawns: PanelSpawns<'w, 's>,
    ticks: SystemChangeTick,
    view: Option<Res<'w, TuiView>>,
    size: Res<'w, TerminalSize>,
}

impl Panels<'_, '_> {
    /// The rows [`panel::lay_out`](crate::panel) leaves below the input for
    /// shortcuts, after fitted panels, [`panel::MIN_TRANSCRIPT`], and any
    /// earlier below-input panels (`before == None` counts all of them).
    fn room(&self, before: Option<Entity>) -> u16 {
        let screen = self.size.0;
        let inline = u16::from(
            self.view
                .as_deref()
                .is_some_and(|view| !view.inline.is_empty()),
        );
        let fitted: u16 = self
            .other
            .iter()
            .filter(|(_, panel, ..)| !matches!(panel.placement, Placement::BelowInput(_)))
            .filter_map(|(_, _, editor, strip)| {
                editor
                    .map(|editor| editor.fit_rows(screen.width))
                    .or_else(|| strip.then_some(inline))
            })
            .sum();
        let room = screen
            .height
            .saturating_sub(fitted)
            .saturating_sub(panel::MIN_TRANSCRIPT.1);
        let order = |entity| panel::spawn_order(self.ticks.this_run(), &self.spawns, entity);
        let cutoff = before.map(order);
        let mut earlier: Vec<_> = self
            .other
            .iter()
            .filter_map(|(entity, panel, editor, strip)| match panel.placement {
                Placement::BelowInput(size) if cutoff.is_none_or(|limit| order(entity) < limit) => {
                    let rows = editor
                        .map(|editor| editor.fit_rows(screen.width))
                        .or_else(|| strip.then_some(inline))
                        .unwrap_or_else(|| panel::rows_of(size, screen.height));
                    Some((order(entity), rows))
                }
                _ => None,
            })
            .collect();
        earlier.sort_by_key(|(at, _)| *at);
        let taken: u16 = panel::below_rows(earlier.into_iter().map(|(_, rows)| rows), room)
            .into_iter()
            .sum();
        room.saturating_sub(taken)
    }
}

/// `?` on an empty input shows the shortcuts when room below the input
/// remains. While they show, any key hides them; `?` and Esc do only that.
/// A binding that takes `?`, or waits for it after its first keys, keeps
/// it.
fn toggle(
    mut events: ResMut<PendingInput>,
    state: Res<InputContext>,
    input: Single<(Entity, &Editor), With<MainEditor>>,
    bindings: Query<(Entity, &KeyBinding)>,
    shown: Query<Entity, With<Shortcuts>>,
    layout: Panels,
    mut commands: Commands,
) {
    let Some(KeyInput::Event(Event::Key(key))) = events.0.first() else {
        return;
    };
    if key.kind == KeyEventKind::Release {
        return;
    }
    let press = KeyPress::of(key);
    let asks = press.typed() == Some('?');
    if let Some(panel) = shown.iter().next() {
        commands.entity(panel).despawn();
        if asks || press == KeyPress::key(KeyCode::Esc) {
            events.0.remove(0);
        }
        return;
    }
    let (editor, text) = *input;
    if !asks
        || !text.is_empty()
        || !layout
            .view
            .as_deref()
            .is_none_or(|view| view.pending.is_empty())
        || !typing(&state, editor)
    {
        return;
    }
    let bindings: Vec<_> = bindings.iter().collect();
    if keys::find(&bindings, &[press], KeyScope::Input) != Found::Nothing {
        return;
    }
    let Some(place) = placement(layout.size.0.width, layout.room(None)) else {
        return;
    };
    events.0.remove(0);
    commands.spawn((Name::new("shortcuts"), Shortcuts, TuiPanel::new(place)));
}

/// Whether the keys type a message into `editor`, the main one, with no
/// completion open.
fn typing(state: &InputContext, editor: Entity) -> bool {
    state.scope() == KeyScope::Input
        && state.editor() == Some(editor)
        && state.answering().is_none()
        && state.picking().is_none()
        && state.completion().is_none()
}

/// Keeps the hint current: how to close shown shortcuts, how to interrupt
/// a running turn, or on an empty input where the shortcuts are.
fn hint(
    state: Res<InputContext>,
    input: Option<Single<(Entity, &Editor), With<MainEditor>>>,
    (shown, active, panels): (
        Res<ShownAgent>,
        Query<(), With<ActiveTurn>>,
        Query<(), With<Shortcuts>>,
    ),
    mut status: ResMut<AppStatus>,
) {
    let busy = shown.0.is_some_and(|agent| active.contains(agent));
    let text = match input.as_deref() {
        Some((editor, _)) if !typing(&state, *editor) => "",
        Some(_) if !panels.is_empty() => "esc to close",
        Some(_) if busy => "esc to interrupt",
        Some((_, text)) if text.is_empty() => "? for shortcuts",
        _ => "",
    };
    let current = status.0.iter().find(|item| item.name == HINT.name);
    if current.map(|item| item.text.as_str()).unwrap_or_default() != text {
        status.0.show(HINT.says(text, Tone::Dim));
    }
}

/// Fits the shortcuts' panel to the terminal's size, or hides it while no
/// rows remain below the input.
fn fit(
    mut panels: Query<(Entity, &mut TuiPanel), With<Shortcuts>>,
    layout: Panels,
    mut commands: Commands,
) {
    let width = layout.size.0.width;
    for (entity, mut panel) in &mut panels {
        match placement(width, layout.room(Some(entity))) {
            Some(next) => {
                panel.set_if_neq(TuiPanel::new(next));
            }
            None => {
                commands.entity(entity).despawn();
            }
        }
    }
}

/// Under the input, as tall as the shortcuts are in `width` columns and at
/// most `room` rows, or `None` without width or room.
fn placement(width: u16, room: u16) -> Option<Placement> {
    let inner = width.saturating_sub(2);
    if inner == 0 || room == 0 {
        return None;
    }
    let rows = shortcuts(inner, usize::from(room)).len();
    let rows = u16::try_from(rows).unwrap_or(u16::MAX).min(room);
    (rows > 0).then_some(Placement::BelowInput(Constraint::Length(rows)))
}

/// Draws the shortcuts.
fn draw(mut panels: Query<&mut PanelCanvas, With<Shortcuts>>) {
    for mut canvas in &mut panels {
        let area = canvas.area();
        if area.width < 3 || area.height == 0 {
            continue;
        }
        let lines = shortcuts(area.width - 2, usize::from(area.height));
        let block = Block::new().padding(Padding::horizontal(1));
        canvas.render(Paragraph::new(lines).block(block));
    }
}

/// The shortcuts in `width` columns and at most `max_rows` rows: read down
/// in up to three aligned columns when that fits, else flow-packed and
/// capped with `…`.
fn shortcuts(width: u16, max_rows: usize) -> Vec<Line<'static>> {
    if width == 0 || max_rows == 0 {
        return Vec::new();
    }
    if let Some(lines) = table_shortcuts(width, max_rows) {
        return lines;
    }
    compact_shortcuts(usize::from(width), max_rows)
}

/// Aligned shortcut columns in `width` columns when they fit in at most
/// `max_rows` rows.
fn table_shortcuts(width: u16, max_rows: usize) -> Option<Vec<Line<'static>>> {
    let table = |columns: usize| {
        let rows = SHORTCUTS.len().div_ceil(columns);
        let widths: Vec<(usize, usize)> = SHORTCUTS
            .chunks(rows)
            .map(|column| {
                let widest = |text: fn(&(&str, &str)) -> usize| column.iter().map(text).max();
                (
                    widest(|(key, _)| key.width()).unwrap_or_default(),
                    widest(|(_, what)| what.width()).unwrap_or_default(),
                )
            })
            .collect();
        (rows, widths)
    };
    let fits_width = |(_, widths): &(usize, Vec<(usize, usize)>)| {
        let cells: usize = widths.iter().map(|(key, what)| key + 2 + what).sum();
        cells + GAP * widths.len().saturating_sub(1) <= usize::from(width)
    };
    let (rows, widths) = [3, 2]
        .into_iter()
        .map(table)
        .find(fits_width)
        .unwrap_or_else(|| table(1));
    if rows > max_rows {
        return None;
    }
    let lines =
        (0..rows)
            .map(|row| {
                let columns: Vec<_> = SHORTCUTS.chunks(rows).zip(&widths).collect();
                let spans = columns.iter().enumerate().filter_map(
                    |(at, (column, (key_width, what_width)))| {
                        let (key, what) = column.get(row)?;
                        let has_next = columns
                            .get(at + 1)
                            .and_then(|(next, _)| next.get(row))
                            .is_some();
                        let key_pad = " ".repeat(key_width - key.width() + 2);
                        let what_pad = if has_next {
                            " ".repeat(what_width - what.width() + GAP)
                        } else {
                            String::new()
                        };
                        Some([
                            Span::from(format!("{key}{key_pad}")),
                            Span::from(format!("{what}{what_pad}")).dim(),
                        ])
                    },
                );
                Line::from(spans.flatten().collect::<Vec<_>>())
            })
            .collect();
    Some(lines)
}

/// Flow-packed shortcuts in `width` columns, capped to `max_rows` with `…`.
fn compact_shortcuts(width: usize, max_rows: usize) -> Vec<Line<'static>> {
    let item_width = |(key, what): (&str, &str)| key.width() + 1 + what.width();
    let sep_width = " · ".width();
    let mut rows: Vec<Vec<(&'static str, &'static str)>> = Vec::new();
    let mut row_width = 0usize;
    for &(key, what) in SHORTCUTS {
        let item = item_width((key, what));
        let fits = rows
            .last()
            .is_some_and(|row| !row.is_empty() && row_width + sep_width + item <= width);
        if fits && let Some(row) = rows.last_mut() {
            row.push((key, what));
            row_width += sep_width + item;
        } else {
            rows.push(vec![(key, what)]);
            row_width = item;
        }
    }
    let overflow = rows.len() > max_rows;
    if overflow {
        rows.truncate(max_rows);
        if let Some(last) = rows.last_mut() {
            let tail = " · …".width();
            let used = |items: &[(&str, &str)]| {
                let items_width: usize = items.iter().copied().map(item_width).sum();
                items_width + sep_width * items.len().saturating_sub(1)
            };
            while !last.is_empty() && used(last) + tail > width {
                last.pop();
            }
        }
    }
    let last_index = rows.len().saturating_sub(1);
    rows.into_iter()
        .enumerate()
        .map(|(index, row)| {
            let mut spans = Vec::new();
            let empty = row.is_empty();
            for (at, (key, what)) in row.into_iter().enumerate() {
                if at > 0 {
                    spans.push(Span::from(" · ").dim());
                }
                spans.push(Span::from(key));
                spans.push(Span::from(format!(" {what}")).dim());
            }
            if overflow && index == last_index {
                let suffix = if empty { "…" } else { " · …" };
                spans.push(Span::from(suffix).dim());
            }
            Line::from(spans)
        })
        .collect()
}

/// A key hint over the input, with how much it matters: a row too narrow
/// for every hint drops those that matter least first.
pub(crate) type Key = (&'static str, u8);

/// `keys` in `width` columns, joined by ` · `: all of them, or else the
/// most that fit after dropping the least important, in their order and
/// ending in `…`.
pub(crate) fn fit_keys(keys: &[Key], width: usize) -> String {
    let mut kept = keys.to_vec();
    loop {
        let mut items: Vec<&str> = kept.iter().map(|(item, _)| *item).collect();
        if kept.len() < keys.len() {
            items.push("…");
        }
        if items.is_empty() {
            return String::new();
        }
        let row = format!(" {} ", items.join(" · "));
        if row.width() <= width {
            return row;
        }
        // The least important; of equals, the last.
        let least = kept
            .iter()
            .enumerate()
            .min_by_key(|(at, (_, keep))| (*keep, std::cmp::Reverse(*at)))
            .map(|(at, _)| at);
        match least {
            Some(at) => {
                kept.remove(at);
            }
            None => return String::new(),
        }
    }
}

#[cfg(test)]
mod tests;
