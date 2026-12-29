//! The rows above the input for what the shown agent has going outside its
//! turn: tool calls answered with a receipt that still run ([`Detached`]),
//! and what a plugin waits on for it ([`Waited`]). Each row has its own
//! clock and what was last heard of it and when, so a wait, an error that
//! comes again and again and a silent call look different.

use std::time::SystemTime;

use rig_harness::prelude::*;
use rig_tools::shorten;
use rig_tui::ratatui::layout::Constraint;
use rig_tui::ratatui::style::Style;
use rig_tui::ratatui::text::Line;
use rig_tui::ratatui::widgets::Paragraph;
use rig_tui::{PanelCanvas, Placement, RequestRedraw, Theme, TuiPanel, TuiSystems};
use unicode_width::UnicodeWidthStr;

use super::lasted;

/// The most rows; one more counts the others.
const MAX_ROWS: usize = 4;
/// How often the clocks move.
const TICK: Duration = Duration::from_secs(1);
/// The fewest columns a command is worth showing in.
const MIN_COMMAND: usize = 8;

/// Adds the rows to a terminal view.
pub(super) fn show(app: &mut App) {
    app.add_systems(
        PostUpdate,
        (
            (note_output, update_rows)
                .chain()
                .in_set(TuiSystems::Prepare),
            draw.in_set(TuiSystems::Draw),
        ),
    );
}

/// When a call last printed something, the same line again included.
#[derive(Component)]
struct Printed(SystemTime);

/// The panel's rows, the oldest first.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
struct Rows(Vec<Row>);

impl Rows {
    /// The height the rows take, the one that counts the others included.
    fn height(&self) -> u16 {
        let rows = self.0.len().min(MAX_ROWS + 1);
        u16::try_from(rows).unwrap_or(u16::MAX)
    }
}

/// One background call or wait. The times are whole seconds ago.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    /// The tool, or what the wait is called.
    name: String,
    /// The shell command, or another tool's arguments, on one line; empty
    /// for a wait.
    command: String,
    /// When it started; `None` before it has.
    ran: Option<u64>,
    /// What was last heard, in words that follow the clock.
    heard: String,
}

/// `heard` at `now`, on one line.
fn said(heard: &Heard, now: SystemTime) -> String {
    match heard {
        Heard::Nothing => "no output yet".to_owned(),
        Heard::Said(at, line) => format!("{} ago: {}", lasted(seconds(*at, now)), one_line(line)),
        Heard::Failing(since, why) => {
            let lasts = lasted(seconds(*since, now));
            format!("failing for {lasts}: {}", one_line(why))
        }
    }
}

impl Row {
    /// The row in `width` columns. The command is cut first, then what was
    /// heard.
    fn text(&self, width: usize) -> String {
        const GAP: &str = " · ";
        let clock = self.ran.map_or("not started".to_owned(), lasted);
        let mut row = format!(" {} {clock}", self.name);
        let mut add = |part: &str, spare: usize| {
            let room = width.saturating_sub(row.width() + GAP.width() + spare);
            if !part.is_empty() && room >= MIN_COMMAND {
                row = format!("{row}{GAP}{}", shorten(part, room));
            }
        };
        if self.ran.is_some() {
            let spare = match self.command.width() {
                0 => 0,
                command => command.min(width / 4) + GAP.width(),
            };
            add(&self.heard, spare);
        }
        add(&self.command, 0);
        shorten(&row, width)
    }
}

/// Whole seconds from `then` to `now`; zero when the clock was set back.
fn seconds(then: SystemTime, now: SystemTime) -> u64 {
    now.duration_since(then).unwrap_or_default().as_secs()
}

/// `text` on one line, each run of white space as one space.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// What `request` runs: its `command`, as `shell` has one, else its
/// arguments.
fn command(request: &ToolRequest) -> String {
    let function = &request.call.function;
    let command = function.arguments.get("command");
    match command.and_then(|command| command.as_str()) {
        Some(command) => one_line(command),
        None => function.arguments_json(),
    }
}

/// Notes when each call printed, from before it went to the background.
fn note_output(
    calls: Query<Entity, (With<ToolRequest>, Changed<ToolProgress>, Without<Settled>)>,
    mut commands: Commands,
) {
    for call in &calls {
        commands.entity(call).try_insert(Printed(SystemTime::now()));
    }
}

/// Keeps one panel with the shown agent's rows while it has any. The panel
/// keeps the loop awake for its clocks.
fn update_rows(
    shown: Res<ShownAgent>,
    work: Query<&AgentWork>,
    calls: Query<
        (
            &ToolRequest,
            Option<&Started>,
            Option<(&ToolProgress, &Printed)>,
        ),
        (
            With<Detached>,
            Without<Outcome>,
            Without<Settled>,
            Without<SupersededBy>,
        ),
    >,
    waits: Query<&Waited>,
    mut panels: Query<(Entity, &mut Rows, &mut TuiPanel)>,
    mut redraw: MessageWriter<RequestRedraw>,
    mut commands: Commands,
) {
    let now = SystemTime::now();
    let work = shown.0.and_then(|agent| work.get(agent).ok());
    let work = || work.into_iter().flat_map(AgentWork::iter);
    let calls = calls
        .iter_many(work())
        .flatten()
        .map(|(request, started, output)| {
            let heard = output.map_or(Heard::Nothing, |(line, printed)| {
                Heard::Said(printed.0, line.0.clone())
            });
            let row = Row {
                name: request.call.function.name.as_str().to_owned(),
                command: command(request),
                ran: started.map(|started| seconds(started.at, now)),
                heard: said(&heard, now),
            };
            (started.map(|started| started.at), row)
        });
    let waits = waits.iter_many(work()).flatten().map(|waited| {
        let row = Row {
            name: waited.label.clone(),
            command: String::new(),
            ran: Some(seconds(waited.since, now)),
            heard: said(&waited.heard, now),
        };
        (Some(waited.since), row)
    });
    let mut rows: Vec<_> = calls.chain(waits).collect();
    rows.sort_by_key(|(at, _)| (at.is_none(), *at));
    let rows = rows.into_iter().map(|(_, row)| row);
    let rows = Rows(rows.collect());
    let placed = TuiPanel::new(Placement::Bottom(Constraint::Length(rows.height())));
    match panels.iter_mut().next() {
        None if rows.0.is_empty() => {}
        None => {
            commands.spawn((Name::new("background work"), rows, placed, KeepAwake(TICK)));
        }
        Some((panel, ..)) if rows.0.is_empty() => commands.entity(panel).despawn(),
        Some((_, mut shown, mut panel)) => {
            panel.set_if_neq(placed);
            if shown.set_if_neq(rows) {
                redraw.write(RequestRedraw);
            }
        }
    }
}

/// Draws the rows on a panel's surface, apart from a running call's band.
fn draw(mut panels: Query<(&Rows, &mut PanelCanvas)>, theme: Res<Theme>) {
    for (Rows(rows), mut canvas) in &mut panels {
        let width = usize::from(canvas.area().width);
        let mut lines: Vec<Line> = rows
            .iter()
            .take(MAX_ROWS)
            .map(|row| Line::from(row.text(width)))
            .collect();
        if let Some(more) = rows.len().checked_sub(MAX_ROWS).filter(|more| *more > 0) {
            lines.push(Line::from(format!(" {more} more in the background")));
        }
        canvas.render(Paragraph::new(lines).style(Style::new().bg(theme.panel_surface)));
    }
}

#[cfg(test)]
mod tests;
