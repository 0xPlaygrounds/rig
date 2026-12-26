//! Drawing the fox and the line beside her. A Mac's own text field does that there.

use std::ops::Range;

use parley::{
    FontContext, FontFamily, FontFamilyName, GenericFamily, Layout, LayoutContext,
    PositionedLayoutItem, StyleProperty,
};
use swash::FontRef;
use swash::scale::image::Content;
use swash::scale::{Render, ScaleContext, Source, StrikeWith};

use crate::fox::{Beside, HEAD_AT, Look, SCALE, SIDE, picture};

/// The size of the whole picture, in buffer pixels: the fox is at its right end.
pub const ACROSS: usize = 960;
pub const DOWN: usize = SIDE;
/// The rows of the box the text is in.
pub const BOX: Range<usize> = 24..88;
const TEXT: f32 = 28.0;
const SMALL: f32 = 20.0;
/// From the end of the box to its text.
const PAD: f32 = 24.0;
/// Between the box and the picture's edge: up to her ear.
const RIGHT: usize = ACROSS - SIDE + HEAD_AT[0] * SCALE - 8;

const DARK: [u8; 3] = [30, 22, 19];
const EDGE: [u8; 3] = [226, 112, 58];
const LIGHT: [u8; 3] = [255, 241, 220];

/// Blue, green, red and alpha, the colours multiplied by it.
struct Canvas(Vec<u8>);

impl Canvas {
    fn blend(&mut self, x: i32, y: i32, [red, green, blue]: [u8; 3], alpha: f32) {
        let (Ok(x), Ok(y)) = (usize::try_from(x), usize::try_from(y)) else {
            return;
        };
        if x >= ACROSS {
            return;
        }
        let pixels = self.0.as_chunks_mut::<4>().0;
        if let Some(pixel) = pixels.get_mut(y * ACROSS + x) {
            for (now, new) in pixel.iter_mut().zip([blue, green, red, 255]) {
                *now = (f32::from(new) * alpha + f32::from(*now) * (1.0 - alpha)).round() as u8;
            }
        }
    }

    /// A box with round ends from `left` to its place beside the fox.
    fn board(&mut self, left: usize) {
        let middle = (BOX.start + BOX.end) as f32 / 2.0;
        let round = BOX.len() as f32 / 2.0;
        let (first, last) = (left as f32 + round, RIGHT as f32 - round);
        for y in BOX {
            for x in left..RIGHT {
                let (at, below) = (x as f32 + 0.5, y as f32 + 0.5 - middle);
                let inside = round - (at - at.clamp(first, last.max(first))).hypot(below);
                let edge = (3.0 - inside).clamp(0.0, 1.0);
                let colour = |i: usize| {
                    let part = |of: [u8; 3]| f32::from(of.get(i).copied().unwrap_or_default());
                    (part(EDGE) * edge + part(DARK) * (1.0 - edge)) as u8
                };
                let colour = [0, 1, 2].map(colour);
                self.blend(x as i32, y as i32, colour, inside.clamp(0.0, 1.0) * 0.96);
            }
        }
    }
}

/// What it takes to draw text.
pub struct Painter {
    fonts: FontContext,
    layouts: LayoutContext<()>,
    glyphs: ScaleContext,
}

impl Painter {
    pub fn new() -> Self {
        Self {
            fonts: FontContext::new(),
            layouts: LayoutContext::new(),
            glyphs: ScaleContext::new(),
        }
    }

    fn lay_out(&mut self, text: &str, size: f32) -> Layout<()> {
        let mut builder = self
            .layouts
            .ranged_builder(&mut self.fonts, text, 1.0, true);
        let family = FontFamilyName::Generic(GenericFamily::SansSerif);
        builder.push_default(StyleProperty::FontFamily(FontFamily::Single(family)));
        builder.push_default(StyleProperty::FontSize(size));
        let mut layout = builder.build(text);
        layout.break_all_lines(None);
        layout
    }

    fn width(&mut self, text: &str) -> f32 {
        // No text is laid out as wide as a space.
        if text.is_empty() {
            return 0.0;
        }
        self.lay_out(text, TEXT).full_width()
    }

    /// Writes `text` from `left`, its feet at `feet`, where `within` says.
    fn write(
        &mut self,
        canvas: &mut Canvas,
        text: &str,
        [size, left, feet]: [f32; 3],
        within: &Range<i32>,
        colour: [u8; 3],
    ) {
        let layout = self.lay_out(text, size);
        let runs = layout.lines().flat_map(|line| line.items());
        for run in runs {
            let PositionedLayoutItem::GlyphRun(run) = run else {
                continue;
            };
            let font = run.run().font();
            let Some(face) = FontRef::from_index(font.data.as_ref(), font.index as usize) else {
                continue;
            };
            let mut scaler = self
                .glyphs
                .builder(face)
                .size(size)
                .normalized_coords(run.run().normalized_coords())
                .build();
            let baseline = run.baseline();
            for glyph in run.positioned_glyphs() {
                let [x, y] = [left + glyph.x, feet + glyph.y - baseline];
                // Far text need not be drawn to be cut off.
                if x > within.end as f32 || x + size * 4.0 < within.start as f32 {
                    continue;
                }
                let Ok(id) = u16::try_from(glyph.id) else {
                    continue;
                };
                let sources = [
                    Source::ColorOutline(0),
                    Source::ColorBitmap(StrikeWith::BestFit),
                    Source::Outline,
                ];
                let Some(image) = Render::new(&sources).render(&mut scaler, id) else {
                    continue;
                };
                let place = image.placement;
                let coloured = !matches!(image.content, Content::Mask);
                let each = if coloured { 4 } else { 1 };
                for (i, pixel) in image.data.chunks_exact(each).enumerate() {
                    let i = i as i32;
                    let wide = place.width.max(1) as i32;
                    let at = x.round() as i32 + place.left + i % wide;
                    if !within.contains(&at) {
                        continue;
                    }
                    let (colour, alpha) = match pixel {
                        [red, green, blue, alpha] => ([*red, *green, *blue], *alpha),
                        [alpha] => (colour, *alpha),
                        _ => continue,
                    };
                    let row = y.round() as i32 - place.top + i / wide;
                    canvas.blend(at, row, colour, f32::from(alpha) / 255.0);
                }
            }
        }
    }

    /// The fox and what is beside her, with `typed` in the line and the caret at its byte `cursor`.
    pub fn paint(&mut self, look: &Look, typed: &str, cursor: usize) -> Vec<u8> {
        let mut canvas = Canvas(vec![0; ACROSS * DOWN * 4]);
        let fox = picture(look.mood);
        for (row, fox) in canvas
            .0
            .chunks_exact_mut(ACROSS * 4)
            .zip(fox.chunks_exact(SIDE * 4))
        {
            if let Some(end) = row.get_mut((ACROSS - SIDE) * 4..) {
                end.copy_from_slice(fox);
            }
        }
        let feet = (BOX.start + BOX.end) as f32 / 2.0 + TEXT * 0.36;
        let end = RIGHT as f32 - PAD;
        match &look.beside {
            Beside::Nothing => {}
            Beside::Line => {
                canvas.board(0);
                let all = 0..end as i32;
                self.write(&mut canvas, "33 ›", [TEXT, PAD, feet], &all, EDGE);
                let begin = PAD + self.width("33 ›") + 12.0;
                // The caret stays in sight.
                let before = self.width(typed.get(..cursor).unwrap_or(typed));
                let over = (begin + before + 6.0 - end).max(0.0);
                let room = begin as i32..end as i32;
                let place = [TEXT, begin - over, feet];
                self.write(&mut canvas, typed, place, &room, LIGHT);
                let caret = (begin - over + before) as i32 + 1;
                for y in feet as i32 - 24..feet as i32 + 6 {
                    (caret..caret + 3).for_each(|x| canvas.blend(x, y, LIGHT, 1.0));
                }
            }
            Beside::Said(said) => {
                let said = cut(said, end - PAD, |text| self.width(text));
                let left = (end - self.width(&said)).max(PAD);
                canvas.board((left - PAD) as usize);
                self.write(
                    &mut canvas,
                    &said,
                    [TEXT, left, feet],
                    &(0..RIGHT as i32),
                    LIGHT,
                );
            }
        }
        if let Some(number) = look.number {
            let number = number.to_string();
            let half = self.lay_out(&number, SMALL).full_width() / 2.0;
            let left = (ACROSS - SIDE / 2) as f32 - half;
            let place = [SMALL, left, DOWN as f32 - 6.0];
            self.write(&mut canvas, &number, place, &(0..ACROSS as i32), LIGHT);
        }
        canvas.0
    }
}

/// `text`, or its beginning with `…` if it is wider than `room`.
fn cut(text: &str, room: f32, mut width: impl FnMut(&str) -> f32) -> String {
    if width(text) <= room {
        return text.to_owned();
    }
    let mut kept = text.to_owned();
    while kept.pop().is_some() {
        let cut = format!("{}…", kept.trim_end());
        if width(&cut) <= room {
            return cut;
        }
    }
    String::new()
}

#[cfg(test)]
mod tests;
