//! The welcome at the top of the main agent's transcript: rig's mark, its
//! version and the project's directory. It is an unsaved aside before the
//! first entry ([`WELCOME`]), so it never reaches the model and scrolls
//! away with the conversation. While
//! the shown agent works, the mark on screen pulses with the
//! [working animation](crate::activity::animation); without it the mark
//! stays still.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_basics::welcome::WelcomePlugin);
//! ```

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use rig_ecs::agent::Conversation;
use rig_harness::main_agent::{MainAgentQuery, main_agent};
use rig_harness::rig_core::conversation::{Aside, AsideId, Author};
use rig_harness::services::ProjectRoot;
use serde::{Deserialize, Serialize};

use crate::session_picker::tilde;

/// The welcome aside's kind.
pub const WELCOME: &str = "rig.welcome";

/// The welcome's plugin, its author.
const PLUGIN: &str = "welcome";

/// What the welcome says, its aside's value.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Welcome {
    /// rig's version.
    pub version: String,
    /// The project's directory, under `~` when it is in the home.
    pub directory: String,
}

/// Keeps the welcome before the main agent's first entry, and draws it in
/// the terminal view.
#[derive(Default)]
pub struct WelcomePlugin;

impl Plugin for WelcomePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostUpdate, welcome);
        #[cfg(feature = "tui")]
        tui::add(app);
    }
}

/// Puts the welcome before the main agent's first entry, again when a
/// restored conversation replaced it, and replaces it when what it says
/// changed.
fn welcome(
    agents: MainAgentQuery,
    mut conversations: Query<&mut Conversation>,
    root: Option<Res<ProjectRoot>>,
    mut placed: Local<Option<AsideId>>,
) {
    let Some(agent) = main_agent(&agents) else {
        return;
    };
    let Ok(mut conversation) = conversations.get_mut(agent) else {
        return;
    };
    let says = Welcome {
        version: rig_harness::harness_protocol::long_version(),
        directory: root.map(|root| tilde(&root.0)).unwrap_or_default(),
    };
    let value = serde_json::to_value(&says).unwrap_or_default();
    // Read first: a conversation only borrowed mutably is not changed.
    let current = placed.and_then(|id| {
        conversation
            .aside(id)
            .filter(|aside| aside.kind == WELCOME)
            .map(|aside| (id, aside.value == value))
    });
    if current.is_some_and(|(_, same)| same) {
        return;
    }
    let aside = Aside::new(WELCOME, Author::plugin(PLUGIN), value).unsaved();
    match current {
        Some((id, _)) => {
            conversation.replace_aside(id, aside);
        }
        None => *placed = Some(conversation.add_aside(aside)),
    }
}

#[cfg(feature = "tui")]
pub use tui::WelcomeLooks;

#[cfg(feature = "tui")]
mod tui {
    use bevy_app::App;
    use rig_harness::prelude::*;
    use rig_tui::ratatui::buffer::Buffer;
    use rig_tui::ratatui::style::{Color, Stylize};
    use rig_tui::ratatui::text::{Line, Span};
    use rig_tui::{
        AsideRender, MainPane, PanelCanvas, RenderBatch, RenderSystems, Theme, TranscriptRender,
        TuiSystems,
    };

    use super::{WELCOME, Welcome};
    use crate::activity::animation::{Pulse, level};

    /// The rows of rig's mark.
    pub(super) const ROWS: usize = 5;

    /// The pairs of blades around the mark's gap.
    const PAIRS: usize = 3;

    /// The mark's colors, from `img/pixel-logo/gen_blade_zoom.py`, each as
    /// [`Theme::hue`] takes it: a blade's outer edge, and its body from the
    /// outer pair in.
    type Hue = ((u8, u8, u8), (u8, u8, u8), u8);
    const EDGE: Hue = ((34, 209, 84), (34, 209, 84), 41);
    const BODIES: [Hue; PAIRS] = [
        ((42, 107, 56), (24, 67, 31), 22),
        ((28, 138, 28), (20, 99, 20), 28),
        ((0, 181, 18), (0, 139, 14), 34),
    ];

    /// Row `row` of rig's mark: six blades around a gap, three each side,
    /// each a bright outer edge and a body whose inner corners are cut. At
    /// the working animation's step `step` the bodies' colors follow its
    /// wave out from the gap; without one they are darker outward.
    pub(super) fn mark(row: usize, theme: &Theme, step: Option<usize>) -> Vec<Span<'static>> {
        let hue = |(dark, light, indexed): Hue| theme.hue(dark, light, indexed);
        let blade = |pair: usize, left: bool| {
            let depth = match step {
                None => pair,
                Some(_) => match level(pair, step) {
                    0..=1 => 0,
                    2..=4 => 1,
                    _ => 2,
                },
            };
            let body = hue(BODIES.get(depth).copied().unwrap_or(EDGE));
            // The edge is half a cell, the body behind it; with no colors
            // only a whole cell shows both.
            let edge = match (theme.plain, left) {
                (true, _) => Span::from("█"),
                (false, true) => Span::from("▌").fg(hue(EDGE)).bg(body),
                (false, false) => Span::from("▐").fg(hue(EDGE)).bg(body),
            };
            let inner = match (row, left) {
                (0, true) => "▖",
                (0, false) => "▗",
                (row, true) if row + 1 == ROWS => "▘",
                (row, false) if row + 1 == ROWS => "▝",
                _ => "█",
            };
            let inner = Span::from(inner).fg(body);
            if left { [edge, inner] } else { [inner, edge] }
        };
        let left = (0..PAIRS).map(|pair| blade(pair, true));
        let right = (0..PAIRS).rev().map(|pair| blade(pair, false));
        let mut spans = vec![Span::from(" ")];
        for (at, blade) in left.chain(right).enumerate() {
            if at > 0 {
                spans.push(Span::from(if at == PAIRS { "  " } else { " " }));
            }
            spans.extend(blade);
        }
        spans
    }

    /// The system that draws the welcome aside, in
    /// [`RenderSystems::Render`]. A plugin that draws it its own way runs
    /// after it.
    #[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
    pub struct WelcomeLooks;

    pub(super) fn add(app: &mut App) {
        app.add_systems(
            TranscriptRender,
            draw.in_set(WelcomeLooks).in_set(RenderSystems::Render),
        )
        .add_systems(
            PostUpdate,
            pulse
                .run_if(resource_exists::<Pulse>)
                .after(TuiSystems::Draw)
                .before(TuiSystems::Render),
        );
    }

    /// Paints the mark in the main pane in the working animation's step,
    /// over the drawn transcript, so the transcript is not laid out again
    /// for it. It looks down the pane from the top until it has painted
    /// the mark's last row, so each row of the mark still on screen pulses
    /// wherever a title or wrapped lines put it, and only rows that start
    /// with a row of the mark change. Under `NO_COLOR` the mark stays as
    /// drawn.
    fn pulse(
        pulse: Res<Pulse>,
        mut panes: Query<&mut PanelCanvas, With<MainPane>>,
        theme: Res<Theme>,
    ) {
        let Some(step) = pulse.step() else {
            return;
        };
        if theme.plain {
            return;
        }
        for mut canvas in &mut panes {
            // Painting changes only the buffer, not a change to redraw for.
            let buffer = canvas.bypass_change_detection().buffer_mut();
            let area = buffer.area;
            let last = ROWS - 1;
            for y in area.top()..area.bottom() {
                let painted = (0..ROWS).find(|row| paint(buffer, (y, *row), step, &theme));
                if painted == Some(last) {
                    break;
                }
            }
        }
    }

    /// Colors screen row `y` of `buffer` as row `row` of the mark at
    /// animation step `step`, when the row starts with that row of the
    /// mark; whether it did.
    fn paint(buffer: &mut Buffer, (y, row): (u16, usize), step: usize, theme: &Theme) -> bool {
        let mut x = buffer.area.left();
        let mut cells = Vec::new();
        for span in mark(row, theme, Some(step)) {
            for glyph in span.content.chars() {
                let cell = buffer.cell((x, y));
                if !cell.is_some_and(|cell| cell.symbol().chars().eq([glyph])) {
                    return false;
                }
                cells.push((x, span.style));
                x = x.saturating_add(1);
            }
        }
        for (x, style) in cells {
            if let Some(cell) = buffer.cell_mut((x, y)) {
                cell.set_style(style);
            }
        }
        true
    }

    /// Draws the welcome asides.
    fn draw(mut batch: ResMut<RenderBatch>) {
        for (aside, output) in batch.asides_mut(WELCOME) {
            output.lines = lines(aside).into_iter().map(Into::into).collect();
        }
    }

    /// The mark, and beside it rig's version and the directory, on the
    /// terminal's own background.
    pub(super) fn lines(view: &AsideRender) -> Vec<Line<'static>> {
        let says: Welcome = rig_core::json_utils::from_value(&view.aside.value).unwrap_or_default();
        let rows = (0..ROWS).map(|row| {
            let mut spans = mark(row, &view.theme, None);
            match row {
                1 => spans.push(Span::from(format!("   rig v{}", says.version)).bold()),
                2 => spans.push(Span::from(format!("   {}", says.directory)).dim()),
                _ => {}
            }
            // Its own background, not the band asides are drawn on.
            Line::from(spans).bg(Color::Reset)
        });
        rows.chain(std::iter::once(Line::default().bg(Color::Reset)))
            .collect()
    }
}

#[cfg(test)]
mod tests;
