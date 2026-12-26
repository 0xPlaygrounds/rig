//! The fox in the corner: what she looks like. While an agent has the person's computer, her glow says
//! what it does.

/// Its head. `K` is the outline, `R` fur, `P` the inside of an ear, `W` the white of the face, `n`
/// the nose and `e` an eye.
const HEAD: [&str; 13] = [
    ".K............K.",
    ".KRK........KRK.",
    ".KRPK......KPRK.",
    ".KRPRKKKKKKRPRK.",
    ".KRRRRRRRRRRRRK.",
    "KRRRRRRRRRRRRRRK",
    "KRRReeRRRReeRRRK",
    "KRRReeRRRReeRRRK",
    "KRWWRRRRRRRRWWRK",
    ".KWWWWRRRRWWWWK.",
    "..KWWWWnnWWWWK..",
    "...KKWWWWWWKK...",
    ".....KKKKKK.....",
];
/// Buffer pixels a side of one of its pixels, and of the whole picture with its glow.
const DOT: usize = 4;
pub const SIDE: usize = 112;
/// Buffer pixels a logical one: sharp on dense screens.
pub const SCALE: usize = 2;
/// How far from the corner, in logical pixels.
pub const MARGIN: usize = 8;
/// Where in the picture her head is, in logical pixels: from the left and the top, then its size.
pub const HEAD_AT: [usize; 4] = {
    let (wide, high) = (16 * DOT, HEAD.len() * DOT);
    [
        (SIDE - wide) / 2 / SCALE,
        (SIDE - high) / 2 / SCALE,
        wide / SCALE,
        high / SCALE,
    ]
};

/// All there is to see of her.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Look {
    pub mood: Mood,
    /// Whether a click on her opens the line. Else clicks go through her.
    pub hears: bool,
    /// The number of the agent that has the computer, when it is not hers.
    pub number: Option<usize>,
    pub beside: Beside,
}

/// What is beside her.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Beside {
    Nothing,
    /// The line to type in, which has the keys.
    Line,
    /// A line said, cut to fit.
    Said(String),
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
}

impl Mood {
    pub const ALL: [Self; 5] = [
        Self::Resting,
        Self::Looking,
        Self::Acting,
        Self::Thinking,
        Self::Stopped,
    ];

    /// Its glow: red, green, blue and strength.
    fn glow(self) -> [f32; 4] {
        match self {
            Self::Resting => [0.0; 4],
            Self::Looking => [120.0, 200.0, 255.0, 0.75],
            Self::Acting => [255.0, 150.0, 40.0, 0.95],
            Self::Thinking => [150.0, 130.0, 255.0, 0.45],
            Self::Stopped => [255.0, 60.0, 60.0, 0.95],
        }
    }

    /// The colour of the eye's pixel at `x` and `y` of the head.
    fn eye(self, x: usize, y: usize) -> [u8; 3] {
        const DARK: [u8; 3] = [30, 16, 12];
        match self {
            Self::Thinking if y == 6 => FUR,
            Self::Resting | Self::Looking | Self::Stopped if y == 6 && (x == 4 || x == 10) => {
                [255; 3]
            }
            _ => DARK,
        }
    }
}

const FUR: [u8; 3] = [226, 112, 58];

/// The colour of the head at `x` and `y`, with `eye` for what is an eye.
fn colour(x: usize, y: usize, eye: impl Fn(usize, usize) -> [u8; 3]) -> Option<[u8; 3]> {
    Some(match HEAD.get(y)?.as_bytes().get(x)? {
        b'K' => [58, 29, 16],
        b'R' => FUR,
        b'P' => [255, 176, 150],
        b'W' => [255, 241, 220],
        b'n' => [30, 16, 12],
        b'e' => eye(x, y),
        _ => return None,
    })
}

/// How strong a glow is this far from its middle.
fn shine([x, y]: [f32; 2]) -> f32 {
    let away = x.hypot(y) / (SIDE as f32 / 2.0);
    (1.0 - away).max(0.0).powf(1.4)
}

/// The size of her head in its own pixels.
pub const DOTS: [usize; 2] = [16, HEAD.len()];

/// What of her head moves by itself, each as large as the whole head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// They go behind the face when they are down.
    Ears,
    /// All but the ears, without eyes.
    Face,
    Eyes(Mood),
    /// Her eyes in a blink.
    Shut,
}

/// A part of her head as red, green, blue and alpha, one pixel for each of its own.
pub fn part(part: Part) -> Vec<u8> {
    let ears = 4;
    let pixel = |x: usize, y: usize| {
        let eye = HEAD.get(y)?.as_bytes().get(x)? == &b'e';
        match part {
            Part::Ears if y < ears => colour(x, y, |_, _| FUR),
            Part::Face if y + 1 >= ears => colour(x, y, |_, _| FUR),
            Part::Eyes(mood) if eye => Some(mood.eye(x, y)),
            Part::Shut if eye => Some(Mood::Thinking.eye(x, y)),
            _ => None,
        }
    };
    let [wide, high] = DOTS;
    let all = (0..high).flat_map(|y| (0..wide).map(move |x| (x, y)));
    all.flat_map(|(x, y)| pixel(x, y).map_or([0; 4], |[red, green, blue]| [red, green, blue, 255]))
        .collect()
}

/// A mood's glow, [`SIDE`] pixels a side, as red, green, blue and alpha.
///
/// Bevy multiplies colour by alpha in linear light, and the screen adds it to what is behind as it is
/// stored. The colours here are such that the two together give the glow as it is meant.
pub fn glow(mood: Mood) -> Vec<u8> {
    let [red, green, blue, strength] = mood.glow();
    let middle = (SIDE - 1) as f32 / 2.0;
    let all = (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| [x, y]));
    all.flat_map(|at| {
        let alpha = shine(at.map(|at| at as f32 - middle)) * strength;
        let part = |part: f32| {
            let light = linear(part / 255.0 * alpha) / alpha.max(f32::EPSILON);
            (stored(light) * 255.0).round() as u8
        };
        let alpha = (alpha * 255.0).round() as u8;
        [part(red), part(green), part(blue), alpha]
    })
    .collect()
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

/// The fox as blue, green, red and alpha, the colours multiplied by it as screens want.
pub fn picture(mood: Mood) -> Vec<u8> {
    let [red, green, blue, strength] = mood.glow();
    let middle = (SIDE - 1) as f32 / 2.0;
    let (left, top) = ((SIDE - 16 * DOT) / 2, (SIDE - HEAD.len() * DOT) / 2);
    let mut pixels = Vec::with_capacity(SIDE * SIDE * 4);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let dot = |at: usize, from: usize| at.checked_sub(from).map(|at| at / DOT);
            let part = dot(x, left)
                .zip(dot(y, top))
                .and_then(|(x, y)| colour(x, y, |x, y| mood.eye(x, y)));
            if let Some([red, green, blue]) = part {
                pixels.extend_from_slice(&[blue, green, red, 255]);
                continue;
            }
            let alpha = shine([x as f32 - middle, y as f32 - middle]) * strength;
            pixels.extend([blue, green, red, 255.0].map(|part| (part * alpha) as u8));
        }
    }
    pixels
}
