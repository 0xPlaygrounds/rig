//! The fox in the corner: what there is to see of her. While an agent has the person's computer, her
//! glow says what it does, and so does what `figure` has her do.

use rig_ink::Genome;

use crate::figure::{self, Talk};

/// Buffer pixels a side of the square she has on the screen, which her own shape mostly fills.
pub const SIDE: usize = 160;
/// Buffer pixels a logical one: sharp on dense screens.
pub const SCALE: usize = 2;
/// Pixels a side of a picture of her glow.
pub const GLOW: usize = 64;
/// How far from the corner, in logical pixels.
pub const MARGIN: usize = 8;

/// All there is to see of her.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Look {
    pub mood: Mood,
    /// Whether the microphone is open to whoever she is for.
    pub talk: Talk,
    /// Whether their session can be reached.
    pub reached: bool,
    /// Whether a click on her opens the line. Else clicks go through her.
    pub hears: bool,
    /// The number of the agent that has the computer, when it is not hers.
    pub number: Option<usize>,
    /// The line to type in is open beside her, and has the keys.
    pub line: bool,
    /// What she says beside her, as markdown.
    pub said: Option<String>,
}

/// What the agent is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mood {
    /// No agent has the computer.
    Resting,
    /// Waiting for the screen to settle.
    Looking,
    /// Using the mouse or keyboard.
    Acting,
    /// Deciding what to do next.
    Thinking,
    /// The person has it back.
    Stopped,
    /// The person talks to agent 33.
    Listening,
}

impl Mood {
    pub const ALL: [Self; 6] = [
        Self::Resting,
        Self::Looking,
        Self::Acting,
        Self::Thinking,
        Self::Stopped,
        Self::Listening,
    ];

    /// Its glow: red, green, blue and strength.
    pub fn glow(self) -> [f32; 4] {
        match self {
            Self::Resting => [0.0; 4],
            Self::Looking => [120.0, 200.0, 255.0, 0.75],
            Self::Acting => [255.0, 150.0, 40.0, 0.95],
            Self::Thinking => [150.0, 130.0, 255.0, 0.7],
            Self::Stopped => [255.0, 60.0, 60.0, 0.95],
            Self::Listening => [70.0, 230.0, 120.0, 0.95],
        }
    }
}

/// How strong a glow is this far from its middle, as a part of half its side.
fn shine([x, y]: [f32; 2]) -> f32 {
    let away = x.hypot(y);
    (1.0 - away).max(0.0).powf(1.4)
}

/// The glows of [`Mood::ALL`] one below another, each [`GLOW`] pixels a side, as red, green, blue and
/// alpha.
///
/// Bevy multiplies colour by alpha in linear light, and the screen adds it to what is behind as it is
/// stored. The colours here are such that the two together give the glow as it is meant.
pub fn glows() -> Vec<u8> {
    let middle = (GLOW - 1) as f32 / 2.0;
    let mut pixels = Vec::with_capacity(Mood::ALL.len() * GLOW * GLOW * 4);
    for [red, green, blue, strength] in Mood::ALL.map(Mood::glow) {
        for at in (0..GLOW).flat_map(|y| (0..GLOW).map(move |x| [x, y])) {
            let alpha = shine(at.map(|at| (at as f32 - middle) / middle)) * strength;
            let part = |part: f32| {
                let light = linear(part / 255.0 * alpha) / alpha.max(f32::EPSILON);
                (stored(light) * 255.0).round() as u8
            };
            let all = (alpha * 255.0).round() as u8;
            pixels.extend([part(red), part(green), part(blue), all]);
        }
    }
    pixels
}

/// The light of an sRGB value, and the value of a light.
fn linear(stored: f32) -> f32 {
    if stored <= 0.04045 {
        stored / 12.92
    } else {
        ((stored + 0.055) / 1.055).powf(2.4)
    }
}

fn stored(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

/// The fox as blue, green, red and alpha, the colours multiplied by it as screens want: a still
/// picture, [`SIDE`] pixels a side, for where nothing can draw her as she lives.
pub fn picture(mood: Mood) -> Vec<u8> {
    let [red, green, blue, strength] = mood.glow();
    let middle = (SIDE - 1) as f32 / 2.0;
    let stage = figure::still(&Genome::default(), mood);
    let [wide, high] = stage.size.map(|side| side * figure::CELL * SCALE);
    // She is a little wider than that with what she can have at her sides.
    let [left, top] = [wide, high].map(|side| side.saturating_sub(SIDE) / 2);
    let under = SIDE.saturating_sub(high) / 2;
    let mut pixels = Vec::with_capacity(SIDE * SIDE * 4);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let cell = [x + left, y.wrapping_sub(under) + top].map(|at| at / figure::CELL / SCALE);
            let dot = cell.map(i32::try_from);
            if let [Ok(x), Ok(y)] = dot
                && let Some([red, green, blue]) = stage.get(x, y)
            {
                pixels.extend_from_slice(&[blue, green, red, 255]);
                continue;
            }
            let alpha = shine([x, y].map(|at| (at as f32 - middle) / middle)) * strength;
            pixels.extend([blue, green, red, 255.0].map(|part| (part * alpha) as u8));
        }
    }
    pixels
}
