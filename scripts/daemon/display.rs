//! A plugin that draws shell output itself, independent of the browser.
use rig_harness::prelude::*;
use rig_tui::{RenderBatch, RenderSystems, TranscriptRender};

#[derive(Default)]
pub struct Display;

impl Plugin for Display {
    fn build(&self, app: &mut App) {
        app.add_systems(TranscriptRender, draw.in_set(RenderSystems::Edit));
    }
}

fn draw(mut batch: ResMut<RenderBatch>) {
    for (_, output) in batch.tools_mut("shell") {
        output.lines =
            vec![rig_tui::ratatui::text::Line::from("Shell from plugin <em>literal</em>").into()];
    }
}
