//! Finds where a sentence ends in what an open microphone hears, by its loudness, so that
//! nobody has to hold a key for it. It has no clock, no device and no service: it is
//! given frames and says what to do with them.

use std::collections::VecDeque;

/// How much of a second a frame is, in milliseconds.
pub(crate) const FRAME_MS: u32 = 40;
/// What came just before it got loud is part of the sentence.
const BEFORE: usize = 300 / FRAME_MS as usize;
/// Less loud sound than this is a door or a key, and no sentence.
const SHORTEST: u32 = 240;
/// How long it is quiet after such noise until it is forgotten.
const FORGETS: u32 = 480;
/// How much louder than the room a voice is, and at least how loud.
const ABOVE: u32 = 3;
const LEAST: u32 = 200;
/// The longest sentence, for a service has its limits and a fan has no end.
const LONGEST: u32 = 60_000;

/// How long it has to be quiet, in milliseconds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pauses {
    /// Until what was said is transcribed in advance.
    pub(crate) look: u32,
    /// Until it is sent, if it is a sentence by its transcript.
    pub(crate) end: u32,
    /// Until it is sent in any case.
    pub(crate) most: u32,
}

impl Default for Pauses {
    fn default() -> Self {
        Self {
            look: 240,
            end: 880,
            most: 1_400,
        }
    }
}

impl Pauses {
    /// None ends it: who holds a key says with it when they are done.
    pub(crate) const HELD: Self = Self {
        look: u32::MAX,
        end: u32::MAX,
        most: u32::MAX,
    };
}

/// What a frame brought.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    /// Somebody begins to speak, as of this frame.
    Begins,
    /// It was noise, and nothing is to be done.
    Noise,
    /// They may be done: transcribe this in advance.
    Look(Vec<i16>),
    /// They go on, so what was transcribed in advance is too little.
    GoesOn,
    /// They were quiet for long enough if the transcript ends as a sentence does.
    MayEnd,
    /// The sentence is over, whatever its transcript says. This is all of it.
    Ends(Vec<i16>),
}

#[derive(Default)]
struct Sentence {
    samples: Vec<i16>,
    /// How much of it was loud, and how long it was quiet since, in milliseconds.
    loud: u32,
    quiet: u32,
}

/// The ear of one call.
pub(crate) struct Sentences {
    pauses: Pauses,
    /// A level that somebody set, in place of one that follows the room.
    fixed: Option<u32>,
    room: u32,
    before: VecDeque<Vec<i16>>,
    now: Option<Sentence>,
}

impl Sentences {
    pub(crate) fn new(pauses: Pauses, fixed: Option<u32>) -> Self {
        Self {
            pauses,
            fixed,
            room: LEAST / ABOVE,
            before: VecDeque::new(),
            now: None,
        }
    }

    fn level(&self) -> u32 {
        self.fixed.unwrap_or_else(|| (self.room * ABOVE).max(LEAST))
    }

    /// Takes the next frame, of [`FRAME_MS`].
    pub(crate) fn hear(&mut self, frame: &[i16]) -> Option<Cut> {
        let loudness = loudness(frame);
        let loud = loudness >= self.level();
        let Some(now) = &mut self.now else {
            if loud {
                let samples = self.before.drain(..).flatten().chain(frame.iter().copied());
                self.now = Some(Sentence {
                    samples: samples.collect(),
                    loud: FRAME_MS,
                    quiet: 0,
                });
                return None;
            }
            // Slowly, as a voice from far is no room.
            self.room = (self.room * 31 + loudness) / 32;
            self.before.push_back(frame.to_vec());
            if self.before.len() > BEFORE {
                self.before.pop_front();
            }
            return None;
        };
        now.samples.extend(frame);
        let long = now.samples.len() / frame.len().max(1) * FRAME_MS as usize;
        if now.loud >= SHORTEST && long as u32 >= LONGEST {
            return self.finish().map(Cut::Ends);
        }
        let Pauses { look, end, most } = self.pauses;
        if loud {
            let (quiet, was) = (std::mem::take(&mut now.quiet), now.loud);
            now.loud += FRAME_MS;
            if was < SHORTEST {
                return (now.loud >= SHORTEST).then_some(Cut::Begins);
            }
            return (quiet >= look).then_some(Cut::GoesOn);
        }
        let was = now.quiet;
        now.quiet += FRAME_MS;
        let passes = |mark: u32| was < mark && now.quiet >= mark;
        if now.loud < SHORTEST {
            let over = passes(FORGETS);
            if over {
                self.now = None;
            }
            return over.then_some(Cut::Noise);
        }
        if passes(most) {
            return self.finish().map(Cut::Ends);
        }
        if passes(end) {
            return Some(Cut::MayEnd);
        }
        passes(look).then(|| Cut::Look(now.samples.clone()))
    }

    /// Whether a sound began that is not over.
    pub(crate) fn has_begun(&self) -> bool {
        self.now.is_some()
    }

    /// Whether that is long enough to be a voice.
    pub(crate) fn is_voice(&self) -> bool {
        (self.now.as_ref()).is_some_and(|now| now.loud >= SHORTEST)
    }

    /// From here on these count.
    pub(crate) fn wait(&mut self, pauses: Pauses) {
        self.pauses = pauses;
    }

    /// Whether somebody speaks in this frame, or something is as loud.
    pub(crate) fn is_loud(&self) -> bool {
        (self.now.as_ref()).is_some_and(|now| now.quiet == 0)
    }

    /// Ends what was begun, and gives it if it is more than noise.
    pub(crate) fn finish(&mut self) -> Option<Vec<i16>> {
        let now = self.now.take()?;
        (now.loud >= SHORTEST).then_some(now.samples)
    }

    /// The sentence was sent after [`Cut::MayEnd`], so the next sound begins another.
    pub(crate) fn sent(&mut self) {
        self.now = None;
    }

    /// Forgets what it heard, as while the speaker speaks.
    pub(crate) fn deafen(&mut self) {
        self.now = None;
        self.before.clear();
    }
}

/// Whether that is louder than a quiet room.
pub(crate) fn is_heard(samples: &[i16]) -> bool {
    loudness(samples) >= LEAST
}

fn loudness(frame: &[i16]) -> u32 {
    let sum: f64 = frame.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum / frame.len().max(1) as f64).sqrt() as u32
}

/// Whether `text` ends as a sentence does. One that does not is given more time.
pub(crate) fn is_whole(text: &str) -> bool {
    let text = text.trim_end().trim_end_matches(['"', '\'', '”', ')']);
    let Some(rest) = text.strip_suffix(['.', '!', '?', '。', '？', '！']) else {
        return false;
    };
    if rest.ends_with('.') {
        // "And then..."
        return false;
    }
    let last = rest.rsplit(|c: char| !c.is_alphanumeric()).next();
    let open = ["and", "or", "but", "the", "a", "to", "of", "so", "um", "uh"];
    !last.is_some_and(|word| open.contains(&&*word.to_lowercase()))
}

#[cfg(test)]
mod tests;
