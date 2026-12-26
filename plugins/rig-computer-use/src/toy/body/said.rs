//! What she says beside her, in one line that is cut to fit.

use bevy::asset::Assets;
use bevy::math::Vec2;
use bevy::prelude::Text;
use bevy::text::{
    ComputedTextBlock, Font, FontCx, Justify, LayoutCx, LetterSpacing, LineBreak, LineHeight,
    RemSize, TextBounds, TextElement, TextPipeline,
};
use bevy::window::Window;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;

use super::{Body, LIGHT, Life, PAD, TEXT, font};
use crate::fox::Beside;
use crate::toy::{FoxWindow, Shown, WINDOW};

/// Writes what she says, once for each room there is for it.
pub fn say(
    shown: Res<Shown>,
    window: Single<&Window, With<FoxWindow>>,
    body: Single<(&Body, &Life)>,
    mut texts: Query<&mut Text>,
    mut measure: Measure,
    mut before: Local<Option<(String, f32, f32)>>,
) {
    let ((body, life), scale) = (*body, window.scale_factor());
    let (Beside::Said(said), Ok(mut words)) = (&shown.0.beside, texts.get_mut(body.words)) else {
        return;
    };
    let now = (said.clone(), life.room, scale);
    if before.as_ref() != Some(&now) {
        // A little less, as its place is a whole pixel.
        let inside = life.room - 2.0 * PAD - 1.0;
        let said = cut(said, inside, |text| measure.width(text, scale));
        words.set_if_neq(Text(said));
        *before = Some(now);
    }
}

/// What it takes to know how wide a text will be.
#[derive(SystemParam)]
pub struct Measure<'w> {
    pipeline: ResMut<'w, TextPipeline>,
    fonts: Res<'w, Assets<Font>>,
    context: ResMut<'w, FontCx>,
    layouts: ResMut<'w, LayoutCx>,
    rem: Res<'w, RemSize>,
}

impl Measure<'_> {
    /// How wide `text` is, in logical pixels.
    fn width(&mut self, text: &str, scale: f32) -> f32 {
        let font = font(TEXT);
        let element = TextElement::Text {
            text,
            font: &font,
            color: LIGHT,
            line_height: LineHeight::default(),
            letter_spacing: LetterSpacing::default(),
        };
        let mut block = ComputedTextBlock::default();
        let laid_out = self.pipeline.update_buffer(
            &self.fonts,
            std::iter::once((Entity::PLACEHOLDER, 0, element)),
            LineBreak::NoWrap,
            Justify::Left,
            TextBounds::UNBOUNDED,
            scale,
            &mut block,
            &mut self.context,
            &mut self.layouts,
            Vec2::from(WINDOW),
            *self.rem,
        );
        laid_out.map_or(0.0, |()| block.buffer().full_width() / scale)
    }
}

/// `text`, or as much of its beginning as fits in `room` with `…` after it.
pub fn cut(text: &str, room: f32, mut width: impl FnMut(&str) -> f32) -> String {
    if width(text) <= room {
        return text.to_owned();
    }
    let ends: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
    let cut = |end: usize| {
        let kept = text.get(..end).unwrap_or_default();
        // Nor is half of a joined emoji kept.
        let kept = kept.trim_end_matches(|c: char| c.is_whitespace() || c == '\u{200d}');
        format!("{kept}…")
    };
    let fit = ends.partition_point(|end| width(&cut(*end)) <= room);
    let end = fit.checked_sub(1).and_then(|last| ends.get(last));
    end.map_or_else(String::new, |end| cut(*end))
}
