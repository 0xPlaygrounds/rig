//! The rows above the input for the shown agent's background calls: tool
//! calls answered with a receipt that still run ([`Detached`]). Each row has
//! the call's own clock, what it last printed and how long ago, and its
//! command, so a wait, a call that prints an error again and again and a
//! silent one look different. With no such call there are no rows.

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

/// The most calls that get a row; one more row counts the others.
const MAX_CALLS: usize = 4;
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

/// The panel's rows, longest running first.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
struct Rows(Vec<Row>);

impl Rows {
    /// The height the rows take, the one that counts the others included.
    fn height(&self) -> u16 {
        let rows = self.0.len().min(MAX_CALLS + 1);
        u16::try_from(rows).unwrap_or(u16::MAX)
    }
}

/// One background call.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    /// Its tool.
    tool: String,
    /// The shell command, or another tool's arguments, on one line.
    command: String,
    /// The seconds since it started; `None` before it has.
    ran: Option<u64>,
    /// The seconds since it last printed, and its last line.
    printed: Option<(u64, String)>,
}

impl Row {
    /// The row in `width` columns. The command is cut first, then what was
    /// printed.
    fn text(&self, width: usize) -> String {
        let clock = self.ran.map_or("not started".to_owned(), lasted);
        let head = format!(" {} {clock} · ", self.tool);
        let room = width.saturating_sub(head.width());
        let printed = match &self.printed {
            _ if self.ran.is_none() => String::new(),
            None => "no output yet · ".to_owned(),
            Some((ago, line)) => {
                let ago = format!("{} ago: ", lasted(*ago));
                let command = self.command.width().min(room / 3) + " · ".width();
                let line = shorten(line, room.saturating_sub(ago.width() + command));
                format!("{ago}{line} · ")
            }
        };
        let left = room.saturating_sub(printed.width());
        let command = match left < MIN_COMMAND {
            true => String::new(),
            false => shorten(&self.command, left),
        };
        let row = format!("{head}{printed}{command}");
        shorten(row.trim_end_matches(" · "), width)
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
            Option<&ToolProgress>,
            Option<&Printed>,
        ),
        (
            With<Detached>,
            Without<Outcome>,
            Without<Settled>,
            Without<SupersededBy>,
        ),
    >,
    mut panels: Query<(Entity, &mut Rows, &mut TuiPanel)>,
    mut redraw: MessageWriter<RequestRedraw>,
    mut commands: Commands,
) {
    let now = SystemTime::now();
    let work = shown.0.and_then(|agent| work.get(agent).ok());
    let mut open: Vec<_> = calls
        .iter_many(work.into_iter().flat_map(AgentWork::iter))
        .flatten()
        .collect();
    open.sort_by_key(|(_, started, ..)| {
        let at = started.map(|started| started.at);
        (at.is_none(), at)
    });
    let rows = open
        .into_iter()
        .map(|(request, started, line, printed)| Row {
            tool: request.call.function.name.as_str().to_owned(),
            command: command(request),
            ran: started.map(|started| seconds(started.at, now)),
            printed: printed
                .zip(line)
                .map(|(printed, line)| (seconds(printed.0, now), one_line(&line.0))),
        });
    let rows = Rows(rows.collect());
    let placed = TuiPanel::new(Placement::Bottom(Constraint::Length(rows.height())));
    match panels.iter_mut().next() {
        None if rows.0.is_empty() => {}
        None => {
            commands.spawn((Name::new("background calls"), rows, placed, KeepAwake(TICK)));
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

/// Draws the rows on a running call's band.
fn draw(mut panels: Query<(&Rows, &mut PanelCanvas)>, theme: Res<Theme>) {
    for (Rows(rows), mut canvas) in &mut panels {
        let width = usize::from(canvas.area().width);
        let mut lines: Vec<Line> = rows
            .iter()
            .take(MAX_CALLS)
            .map(|row| Line::from(row.text(width)))
            .collect();
        if let Some(more) = rows.len().checked_sub(MAX_CALLS).filter(|more| *more > 0) {
            lines.push(Line::from(format!(" {more} more in the background")));
        }
        canvas.render(Paragraph::new(lines).style(Style::new().bg(theme.call_running)));
    }
}

#[cfg(test)]
mod tests;
