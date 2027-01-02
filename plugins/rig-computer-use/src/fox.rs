//! The fox in the corner: what there is to see of her. While an agent has the person's computer, her
//! light says what it does, and so does what `figure` has her do.

use rig_ink::{Colour, Genome};

use crate::figure::{self, Talk};

/// Buffer pixels a side of the square she has on the screen, her light included.
pub const SIDE: usize = 192;
/// Buffer pixels a logical one: sharp on dense screens.
pub const SCALE: usize = 2;
/// How far from the corner, in logical pixels.
pub const MARGIN: usize = 0;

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
    /// She waits for the person to choose somebody, which a small mark says.
    pub waits: bool,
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
    #[cfg(any(test, target_os = "macos"))]
    pub const ALL: [Self; 6] = [
        Self::Resting,
        Self::Looking,
        Self::Acting,
        Self::Thinking,
        Self::Stopped,
        Self::Listening,
    ];

    /// The colour of its light. None at rest.
    pub fn light(self) -> Option<Colour> {
        Some(match self {
            Self::Resting => return None,
            Self::Looking => [120, 200, 255],
            Self::Acting => [240, 138, 75],
            Self::Thinking => [150, 130, 255],
            Self::Stopped => [255, 60, 60],
            Self::Listening => [70, 230, 120],
        })
    }
}

/// The fox as blue, green, red and alpha: a still picture, [`SIDE`] pixels a side, for where nothing
/// can draw her as she lives.
pub fn picture(mood: Mood) -> Vec<u8> {
    let stage = figure::still(&Genome::default(), mood);
    let dot = figure::CELL * SCALE;
    let [left, top] = stage.size.map(|side| side.saturating_sub(SIDE / dot) / 2);
    let mut pixels = Vec::with_capacity(SIDE * SIDE * 4);
    for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
        let pixel = stage.get((left + x / dot) as i32, (top + y / dot) as i32);
        pixels.extend(match pixel {
            Some([red, green, blue]) => [blue, green, red, 255],
            None => [0; 4],
        });
    }
    pixels
}
