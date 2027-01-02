//! Draws a fox as `drawInk` of the page does, line by line, so that both have every pixel the same.

use std::f64::consts::PI;

use super::{Build, Eye, Mark, Mouth, Sits, Tip, round};

pub type Colour = [u8; 3];
/// What is inside her lines.
pub const BLACK: Colour = [0; 3];
/// Her lines, and what sets off from them: her tail, and what she wears.
pub const LINE: Colour = [255; 3];
pub const REST: Colour = [125, 129, 140];

/// Her own pixels, each with a colour or none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Canvas {
    pub size: [usize; 2],
    pub pixels: Vec<Option<Colour>>,
}

impl Canvas {
    /// What a fox is drawn on. She stands on its row 40.
    pub const FOX: [usize; 2] = [58, 44];

    pub fn new(size: [usize; 2]) -> Self {
        Self {
            size,
            pixels: vec![None; size[0] * size[1]],
        }
    }

    fn at(&self, x: i32, y: i32) -> Option<usize> {
        let (x, y) = (usize::try_from(x).ok()?, usize::try_from(y).ok()?);
        (x < self.size[0] && y < self.size[1]).then_some(y * self.size[0] + x)
    }

    pub fn get(&self, x: i32, y: i32) -> Option<Colour> {
        self.at(x, y)
            .and_then(|at| self.pixels.get(at).copied().flatten())
    }

    pub fn set(&mut self, x: i32, y: i32, colour: Colour) {
        if let Some(pixel) = self.at(x, y).and_then(|at| self.pixels.get_mut(at)) {
            *pixel = Some(colour);
        }
    }

    fn put(&mut self, x: f64, y: f64, colour: Colour) {
        self.set(round(x), round(y), colour);
    }

    fn row(&mut self, x: f64, y: f64, count: i32, colour: Colour) {
        (0..count).for_each(|i| self.put(x + f64::from(i), y, colour));
    }
}

/// How her eyes are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Eyes {
    #[default]
    Open,
    Wide,
    Half,
    Shut,
    Happy,
}

/// How she is in one picture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pose {
    /// Seconds of her life, which her breath follows.
    pub time: f64,
    /// Where she looks, from -1 to 1 to the right and down.
    pub look: [f64; 2],
    pub eyes: Eyes,
    pub asleep: bool,
    /// Where her tail is in its swing, and how wide that is.
    pub wag: f64,
    pub energy: f64,
    /// How far her ears are down, from 0 to 1.
    pub drop: f64,
    /// How much taller than her own her ears stand.
    pub perk: i32,
    pub twitch: bool,
    pub blush: bool,
    /// She pants.
    pub hot: bool,
}

/// What a shape is made of before it has its line.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ink {
    Body,
    Solid,
    Dots,
}

struct Shape(Vec<Option<Ink>>);

impl Shape {
    const WIDE: i32 = Canvas::FOX[0] as i32;
    const HIGH: i32 = Canvas::FOX[1] as i32;

    fn get(&self, x: i32, y: i32) -> Option<Ink> {
        let inside = (0..Self::WIDE).contains(&x) && (0..Self::HIGH).contains(&y);
        let at = inside.then_some((y * Self::WIDE + x) as usize)?;
        self.0.get(at).copied().flatten()
    }

    fn set(&mut self, x: i32, y: i32, ink: Ink) {
        if (0..Self::WIDE).contains(&x)
            && (0..Self::HIGH).contains(&y)
            && let Some(pixel) = self.0.get_mut((y * Self::WIDE + x) as usize)
        {
            *pixel = Some(ink);
        }
    }

    fn put(&mut self, x: f64, y: f64) {
        self.set(round(x), round(y), Ink::Body);
    }

    fn round(&mut self, [x, y]: [f64; 2], [wide, high]: [f64; 2], ink: Ink) {
        for j in whole(y - high, y + high) {
            for i in whole(x - wide, x + wide) {
                let away = ((f64::from(i) - x) / (wide + 0.3)).powi(2)
                    + ((f64::from(j) - y) / (high + 0.3)).powi(2);
                if away <= 1.0 {
                    self.set(i, j, ink);
                }
            }
        }
    }
}

/// From the whole number at or below `from` up to `to`.
fn whole(from: f64, to: f64) -> std::ops::RangeInclusive<i32> {
    from.floor() as i32..=to.floor() as i32
}

/// Fills a shape with black, and draws the line around it in `colour`, but not from the row `open` on.
fn stroke(out: &mut Canvas, colour: Colour, open: f64, paint: impl FnOnce(&mut Shape)) {
    let mut shape = Shape(vec![None; (Shape::WIDE * Shape::HIGH) as usize]);
    paint(&mut shape);
    for j in 0..Shape::HIGH {
        for i in 0..Shape::WIDE {
            let Some(ink) = shape.get(i, j) else {
                continue;
            };
            let rim = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
                .iter()
                .any(|(i, j)| shape.get(*i, *j).is_none());
            let lit = match ink {
                Ink::Solid => true,
                Ink::Dots => (i + j) % 2 != 0,
                Ink::Body => rim && f64::from(j) < open,
            };
            out.set(i, j, if lit { colour } else { BLACK });
        }
    }
}

impl Build {
    /// How wide her face is, as a part of its widest, from -1 at the top to 1 at the chin.
    pub(crate) fn face_at(&self, at: f64) -> f64 {
        let (at, ruff) = (at.clamp(-1.0, 1.0), self.ruff);
        if at < ruff {
            (1.0 - ((at - ruff) / (1.0 + ruff + 0.06)).powi(2) * 0.92).sqrt()
        } else {
            self.chin + (1.0 - self.chin) * (1.0 - (at - ruff) / (1.0 - ruff)).powf(0.8)
        }
    }

    /// Where the middle of her head is while she is awake and still, and half its width, on
    /// [`Canvas::FOX`].
    pub fn head_at(&self) -> [i32; 3] {
        let (_, y) = self.stands(if self.sits == Sits::Floats {
            36.0
        } else {
            40.0
        });
        [26, round(y), round(self.head[0])]
    }

    /// The middle of her body and of her head, with her feet at `foot`.
    fn stands(&self, foot: f64) -> (f64, f64) {
        let high = self.size()[1];
        let (over, sunk) = match self.sits {
            Sits::Loaf => (0.35, 0.75),
            _ => (0.62, 0.8),
        };
        let body = foot - high;
        (body, body - high * over - self.head[1] * sunk)
    }

    /// Half the width and the height of her body as she sits.
    fn size(&self) -> [f64; 2] {
        let [wide, high] = self.body;
        match self.sits {
            Sits::Loaf => [wide + 4.5, high * 0.62],
            Sits::Tall => [wide * 0.72, high * 1.25],
            Sits::Up | Sits::Floats => [wide, high],
        }
    }

    fn ear(&self, shape: &mut Shape, [x, y]: [f64; 2], side: f64, high: i32, drop: f64) {
        for j in 0..high {
            let down = f64::from(j) / f64::from((high - 1).max(1));
            let wide = (self.ear_width * down.powf(0.85)).max(0.4);
            let middle = x + side * (self.ear_lean * (1.0 - down) + drop * 3.4 * (1.0 - down));
            let falls = f64::from(round(drop * 3.0 * (1.0 - down)));
            for i in round(middle - wide)..=round(middle + wide) {
                shape.put(
                    f64::from(i),
                    y - f64::from(high) + f64::from(j) + falls + 2.0,
                );
            }
        }
    }

    fn head(
        &self,
        shape: &mut Shape,
        [x, y]: [f64; 2],
        [wide, high]: [f64; 2],
        ears: i32,
        pose: &Pose,
    ) {
        let twitch = if pose.twitch { 1.0 } else { 0.0 };
        let top = y - high * 0.72;
        let apart = wide * self.ear_gap;
        self.ear(shape, [x - apart, top + twitch], -1.0, ears, pose.drop);
        self.ear(shape, [x + apart, top], 1.0, ears, pose.drop);
        for j in round(y - high)..=(y + high).floor() as i32 {
            let wide = wide * self.face_at((f64::from(j) - y) / high);
            (round(x - wide)..=round(x + wide)).for_each(|i| shape.set(i, j, Ink::Body));
        }
        for i in 0..self.cheek {
            for side in [-1.0, 1.0] {
                for q in 0..3 - i {
                    let at = y + high * self.ruff + f64::from(i) * 2.0;
                    shape.put(x + side * (wide + f64::from(q)), at);
                }
            }
        }
    }

    fn tail(&self, out: &mut Canvas, [mut x, mut y]: [f64; 2], mut turn: f64, i: i32, pose: &Pose) {
        let wag = pose.wag + f64::from(i) * 0.8;
        let swing = 0.012 + pose.energy * 0.07;
        stroke(out, REST, f64::INFINITY, |shape| {
            for i in 0..=self.tail_length {
                let along = f64::from(i) / f64::from(self.tail_length);
                turn += self.tail_curl + (wag - f64::from(i) * 0.35).sin() * swing;
                x += turn.cos();
                y += turn.sin();
                let thick = (PI * (along * 0.86 + 0.1).min(1.0)).sin().powf(0.8);
                let thick = (self.tail_width * thick).max(0.4);
                let ink = match self.tip {
                    Tip::Solid if along > 0.7 => Ink::Solid,
                    Tip::Dots if along > 0.7 => Ink::Dots,
                    _ => Ink::Body,
                };
                shape.round([x, y], [thick; 2], ink);
            }
        });
    }

    fn eyes(&self, out: &mut Canvas, x: f64, y: f64, colour: Colour, pose: &Pose) {
        let right = pose.look[0];
        let wide = i32::from(pose.eyes == Eyes::Wide);
        for side in [-1.0, 1.0] {
            let ex = f64::from(round(x + side * self.head[0] * self.eye_gap - 0.5));
            let mut line = |right: i32, down: i32, count: i32, colour: Colour| {
                out.row(ex + f64::from(right), y + f64::from(down), count, colour);
            };
            match (pose.eyes, self.eye) {
                (Eyes::Shut | Eyes::Half, _) => line(-1, 1, 3, colour),
                (Eyes::Happy, _) => {
                    line(-1, 1, 1, colour);
                    line(0, 0, 2, colour);
                    line(2, 1, 1, colour);
                }
                (_, Eye::Block) => (-wide..2).for_each(|j| line(0, j, 2, colour)),
                (_, Eye::Tall) => (-1 - wide..2).for_each(|j| line(0, j, 1 + wide, colour)),
                (_, Eye::Anime) => {
                    (-2 - wide..2).for_each(|j| line(-1, j, 3, colour));
                    line(-1 + i32::from(right > 0.3), -1 - wide, 1, BLACK);
                    line(1, 1, 1, REST);
                }
                (_, Eye::Dot) => (-wide..1).for_each(|j| line(0, j, 1, colour)),
                (_, Eye::Sleepy) => {
                    line(-1, 0, 3, colour);
                    line(0, 1, 1, colour);
                    (0..wide).for_each(|_| line(-1, -1, 3, colour));
                }
                (_, Eye::Ring) => {
                    line(0, -2, 2, colour);
                    line(0, 1, 2, colour);
                    for (i, j) in [(-1, -1), (2, -1), (-1, 0), (2, 0)] {
                        line(i, j, 1, colour);
                    }
                    let down = if pose.look[1] > 0.0 { 0 } else { -1 };
                    line(i32::from(right > 0.0), down, 1, REST);
                }
                (_, Eye::Spark) => {
                    line(0, -1, 1, colour);
                    for j in [0, 1] {
                        line(-1, j, 3, colour);
                        if wide == 0 {
                            line(0, j, 1, REST);
                        }
                    }
                    line(0, 2, 1, colour);
                }
            }
            if pose.blush {
                let out_from = side * 3.0 - if side < 0.0 { 1.0 } else { 0.0 };
                out.row(ex + out_from, y + 3.0, 2, REST);
            }
        }
    }

    fn face(&self, out: &mut Canvas, [x, y]: [f64; 2], colour: Colour, pose: &Pose) {
        let sub = REST;
        let x = x + pose.look[0] * 1.6;
        let eyes = f64::from(round(y + pose.look[1] * 0.9 + self.eye_height));
        self.eyes(out, x, eyes, colour, pose);
        let (nose, mouth) = (f64::from(round(x)), eyes + 3.0);
        if pose.hot {
            let pants = f64::from(round((pose.time * 14.0).sin() * 0.5));
            out.row(nose - 1.0, mouth + 2.0 + pants, 2, REST);
        }
        match self.mouth {
            Mouth::Dash => out.row(nose - 1.0, mouth, 2, colour),
            Mouth::W => {
                for (i, j) in [(-2, 0), (-1, 1), (0, 0), (1, 1), (2, 0)] {
                    out.put(nose + f64::from(i), mouth + f64::from(j), colour);
                }
            }
            Mouth::Smile => {
                out.put(nose - 2.0, mouth, colour);
                out.row(nose - 1.0, mouth + 1.0, 3, colour);
                out.put(nose + 2.0, mouth, colour);
            }
            Mouth::None => {}
        }
        match self.mark {
            Mark::Diamond => {
                for i in -2_i32..3 {
                    for j in [i.abs() - 2, 2 - i.abs()] {
                        let down = y - self.head[1] + 3.0 + f64::from(j);
                        out.put(nose + f64::from(i), down, sub);
                    }
                }
            }
            Mark::Whiskers => {
                for side in [-1.0, 1.0] {
                    for j in [0.0, 2.0] {
                        let from = f64::from(round(self.head[0] * 0.78));
                        let from = nose + side * from - if side < 0.0 { 2.0 } else { 0.0 };
                        out.row(from, mouth + j - 1.0, 3, sub);
                    }
                }
            }
            Mark::None | Mark::Scarf | Mark::Bell => {}
        }
    }

    fn asleep(&self, out: &mut Canvas, middle: f64, colour: Colour, breath: f64, pose: &Pose) {
        let wide = self.body[0] + 5.0;
        let high = (self.body[1] * 0.9).min(6.6) + breath * 0.5;
        for i in 0..self.tails {
            let turn = -0.35 - f64::from(i) * 0.35;
            self.tail(out, [middle + wide - 3.0, 38.0], turn, i, pose);
        }
        stroke(out, colour, f64::INFINITY, |shape| {
            shape.round([middle + 1.0, 40.0 - high], [wide, high], Ink::Body);
        });
        let (x, y) = (middle - wide * 0.62, 40.0 - self.head[1] * 0.72);
        let ears = round(f64::from(self.ear_height) * 0.62);
        stroke(out, colour, f64::INFINITY, |shape| {
            let size = [self.head[0] * 0.8, self.head[1] * 0.72];
            self.head(shape, [x, y], size, ears, pose);
        });
        for side in [-1.0, 1.0] {
            out.row(x + side * self.head[0] * 0.42 - 1.0, y + 1.0, 3, colour);
        }
    }
}

/// Draws the fox of this build as she is in `pose`.
pub fn draw(build: &Build, pose: &Pose) -> Canvas {
    let mut canvas = Canvas::new(Canvas::FOX);
    let out = &mut canvas;
    let (middle, colour, sub) = (26.0, LINE, REST);
    let breath = (pose.time * if pose.asleep { 1.4 } else { 2.0 }).sin() * 0.5;
    if pose.asleep {
        build.asleep(out, middle, colour, breath, pose);
        return canvas;
    }
    let right = pose.look[0];
    let (loaf, floats) = (build.sits == Sits::Loaf, build.sits == Sits::Floats);
    let foot = 40.0
        - if floats {
            4.0 + (pose.time * 1.7).sin() * 1.5
        } else {
            0.0
        };
    let [wide, high] = build.size();
    let (body, y) = build.stands(foot);
    let y = y + breath * 0.8;
    for i in 0..build.tails {
        let turn = 0.05 - f64::from(i) * 0.42;
        build.tail(out, [middle + wide * 0.8, foot - 3.0], turn, i, pose);
    }
    let open = if build.open {
        foot - 1.0
    } else {
        f64::INFINITY
    };
    stroke(out, colour, open, |shape| {
        shape.round([middle, body], [wide, high], Ink::Body);
        if floats {
            for j in 0..4 {
                let from = middle - 2.0 + f64::from(round(f64::from(j) * 0.6));
                let down = foot + f64::from(j) - 1.0;
                (0..4 - j).for_each(|i| shape.put(from + f64::from(i), down));
            }
        } else if !loaf {
            shape.round([middle, foot - 2.0], [wide * 1.12, 2.0], Ink::Body);
        }
    });
    if !floats && !loaf {
        out.put(middle, foot, colour);
        out.put(middle, foot - 1.0, colour);
    }
    let x = middle + right;
    stroke(out, colour, f64::INFINITY, |shape| {
        let ears = build.ear_height + pose.perk;
        build.head(shape, [x, y], build.head, ears, pose);
    });
    let neck = y + build.head[1];
    match build.mark {
        Mark::Scarf => {
            out.row(middle - 4.0 + right, neck + 1.0, 9, sub);
            out.row(middle + 2.0, neck + 2.0, 3, sub);
            let swings = f64::from(round(pose.wag.sin() * 0.6));
            out.row(middle + 3.0 + swings, neck + 3.0, 2, sub);
        }
        Mark::Bell => {
            out.row(middle - 2.0 + right, neck + 1.0, 5, sub);
            out.put(middle + right, neck + 2.0, REST);
            out.put(middle + right + 1.0, neck + 2.0, REST);
            out.put(middle + right, neck + 3.0, REST);
        }
        Mark::None | Mark::Diamond | Mark::Whiskers => {}
    }
    build.face(out, [x, y], colour, pose);
    canvas
}
