//! Ink and her family, the foxes of the rig coding agent: their genes, how they are drawn, and how a
//! kit comes of its parents.
//!
//! ```
//! use rig_ink::{Genome, Line, Pose, draw};
//!
//! let mut line = Line::default();
//! let kit = line.of("1798711284-20752").genome();
//! assert_eq!(kit, line.of("1798711284-20752").genome());
//! let picture = draw(&kit.build(), &Pose::default());
//! assert_eq!(picture.size, [58, 44]);
//! assert_eq!(Genome::default().name, "Ink");
//! ```

mod draw;
mod line;
mod stroke;

pub use draw::{BLACK, Canvas, Colour, Eyes, Pose, draw};
pub use line::{Fox, Line};
pub use stroke::Stroke;

/// How many genes there are. A new one goes at the end.
const GENES: usize = 27;
/// Ink's own, as two digits each, in the order of [`Gene`].
const INK: [u8; GENES] = [
    51, 50, 40, 45, 59, 50, 59, 50, 10, 5, 50, 50, 10, 10, 40, 50, 50, 50, 50, 10, 10, 10, 5, 10,
    50, 50, 50,
];

#[derive(Clone, Copy)]
enum Gene {
    HeadWidth,
    HeadHeight,
    Chin,
    Ruff,
    EarHeight,
    EarWidth,
    EarGap,
    EarLean,
    Cheek,
    Eye,
    EyeGap,
    EyeHeight,
    Mouth,
    Sits,
    BodyWidth,
    BodyHeight,
    TailLength,
    TailWidth,
    TailCurl,
    Tails,
    Tip,
    Tone,
    Mark,
    Open,
    Bounce,
    Wag,
    Sleep,
}

/// A fox's name and genes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Genome {
    pub name: String,
    genes: [u8; GENES],
}

impl Default for Genome {
    fn default() -> Self {
        Self {
            name: "Ink".to_owned(),
            genes: INK,
        }
    }
}

impl Genome {
    /// The fox of this name, whose genes are two digits each. Those that are missing at the end are
    /// Ink's own, and those of a newer Rig are left out. None if they are no such digits.
    pub fn new(name: &str, digits: &str) -> Option<Self> {
        let digits = digits.as_bytes();
        let (pairs, rest) = digits.as_chunks::<2>();
        if pairs.is_empty() || !rest.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
            return None;
        }
        let mut genes = INK;
        for (gene, [tens, ones]) in genes.iter_mut().zip(pairs) {
            *gene = (tens - b'0') * 10 + ones - b'0';
        }
        let name = name.trim().to_owned();
        Some(Self { name, genes })
    }

    /// Her genes as digits.
    pub fn digits(&self) -> String {
        self.genes.iter().map(|gene| format!("{gene:02}")).collect()
    }

    fn gene(&self, gene: Gene) -> f64 {
        f64::from(self.genes.get(gene as usize).copied().unwrap_or_default()) / 99.0
    }

    /// What they say.
    pub fn build(&self) -> Build {
        let gene = |gene| self.gene(gene);
        let between = |from: f64, to: f64, by| from + (to - from) * gene(by);
        Build {
            head: [
                between(7.4, 12.0, Gene::HeadWidth),
                between(5.6, 8.4, Gene::HeadHeight),
            ],
            chin: between(0.12, 0.42, Gene::Chin),
            ruff: between(-0.05, 0.5, Gene::Ruff),
            ear_height: round(between(7.0, 14.0, Gene::EarHeight)),
            ear_width: between(2.9, 4.9, Gene::EarWidth),
            ear_gap: between(0.5, 0.74, Gene::EarGap),
            ear_lean: between(-1.0, 3.6, Gene::EarLean),
            cheek: (gene(Gene::Cheek) * 2.99).floor() as i32,
            eye: one_of(
                [
                    Eye::Block,
                    Eye::Tall,
                    Eye::Anime,
                    Eye::Dot,
                    Eye::Sleepy,
                    Eye::Ring,
                    Eye::Spark,
                ],
                gene(Gene::Eye),
            ),
            eye_gap: between(0.3, 0.58, Gene::EyeGap),
            eye_height: between(-1.6, 2.0, Gene::EyeHeight),
            mouth: one_of(
                [Mouth::Dash, Mouth::W, Mouth::Smile, Mouth::None],
                gene(Gene::Mouth),
            ),
            sits: one_of(
                [Sits::Up, Sits::Loaf, Sits::Tall, Sits::Floats],
                gene(Gene::Sits),
            ),
            body: [
                between(4.0, 8.0, Gene::BodyWidth),
                between(4.4, 7.4, Gene::BodyHeight),
            ],
            tail_length: round(between(14.0, 26.0, Gene::TailLength)),
            tail_width: between(2.8, 5.4, Gene::TailWidth),
            tail_curl: between(-0.04, -0.21, Gene::TailCurl),
            tails: 1 + (gene(Gene::Tails).powi(2) * 3.2).floor() as i32,
            tip: one_of([Tip::Hollow, Tip::Solid, Tip::Dots], gene(Gene::Tip)),
            tone: one_of(
                [
                    [[233, 236, 245], [138, 143, 156]],
                    [[255, 244, 226], [232, 121, 58]],
                    [[192, 202, 245], [122, 162, 247]],
                    [[255, 255, 255], [74, 78, 90]],
                    [[255, 178, 122], [255, 241, 220]],
                ],
                gene(Gene::Tone),
            ),
            mark: one_of(
                [
                    Mark::None,
                    Mark::None,
                    Mark::Diamond,
                    Mark::Scarf,
                    Mark::Whiskers,
                    Mark::Bell,
                ],
                gene(Gene::Mark),
            ),
            open: gene(Gene::Open) > 0.62,
            bounce: between(0.5, 1.7, Gene::Bounce),
            wag: between(0.4, 1.8, Gene::Wag),
            sleep: between(8.0, 45.0, Gene::Sleep),
        }
    }
}

/// The one of `all` that a gene stands for.
#[allow(clippy::indexing_slicing, reason = "there is a last one")]
fn one_of<T: Copy, const N: usize>(all: [T; N], gene: f64) -> T {
    let at = (gene * N as f64).floor() as usize;
    all[at.min(N - 1)]
}

/// As `Math.round` of the page: a half goes up, also below zero.
fn round(number: f64) -> i32 {
    (number + 0.5).floor() as i32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Eye {
    Block,
    Tall,
    Anime,
    Dot,
    Sleepy,
    Ring,
    Spark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mouth {
    Dash,
    W,
    Smile,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sits {
    Up,
    Loaf,
    Tall,
    Floats,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tip {
    Hollow,
    Solid,
    Dots,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    None,
    Diamond,
    Scarf,
    Whiskers,
    Bell,
}

/// A fox's looks, in her own pixels, and her temper.
#[derive(Clone, Debug, PartialEq)]
pub struct Build {
    /// Half its width and half its height.
    head: [f64; 2],
    chin: f64,
    ruff: f64,
    ear_height: i32,
    ear_width: f64,
    ear_gap: f64,
    ear_lean: f64,
    cheek: i32,
    eye: Eye,
    eye_gap: f64,
    eye_height: f64,
    mouth: Mouth,
    sits: Sits,
    body: [f64; 2],
    tail_length: i32,
    tail_width: f64,
    tail_curl: f64,
    tails: i32,
    tip: Tip,
    /// Of her lines, and of what sets off from them.
    tone: [[u8; 3]; 2],
    mark: Mark,
    /// Whether her feet have no line below them.
    open: bool,
    /// How high she hops, how fast her tail goes, and how soon she sleeps.
    pub bounce: f64,
    pub wag: f64,
    pub sleep: f64,
}

#[cfg(test)]
mod tests;
