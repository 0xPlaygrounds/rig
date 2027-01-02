//! What she does about a partner whose session has ended, as its own node says for sure: she tells it
//! and offers the next one, and keeps the words that were meant for the one before. Whom they go to
//! is for the person alone to choose.

use std::time::{Duration, Instant};

use rig_nodes::Target;
use serde::Deserialize;

/// How long the offer is there to be seen. After that a tap shows it again.
pub const OFFERED: Duration = Duration::from_secs(20);
/// How long it is an answer to what she asked aloud.
const ANSWERS: Duration = Duration::from_secs(15);
/// How long words are kept for somebody else.
pub const KEPT: Duration = Duration::from_secs(600);

/// Who can be talked to in place of the one that has ended.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Next {
    pub target: Target,
    pub name: String,
    /// What the fox of its session is called, which is a word that can be said.
    #[serde(default)]
    pub fox: Option<String>,
}

impl Next {
    /// The word that chooses it.
    fn word(&self) -> &str {
        self.fox.as_deref().unwrap_or(&self.name)
    }
}

/// The one that has ended.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Former {
    pub name: String,
}

/// It, and who is next, if there is anybody.
pub struct Ended {
    pub former: Former,
    pub next: Option<Next>,
    /// Since when that is shown.
    offered: Instant,
    /// When she last asked aloud whether the next one it is.
    asked: Option<Instant>,
}

impl Ended {
    pub fn new(former: Former, next: Option<Next>) -> Self {
        Self {
            former,
            next,
            offered: Instant::now(),
            asked: None,
        }
    }

    pub fn offer(&mut self) {
        self.offered = Instant::now();
    }

    pub fn is_offered(&self) -> bool {
        self.offered.elapsed() < OFFERED
    }

    /// What she asks aloud, to somebody who speaks: with the talk `held` for a yes, as then it is surely
    /// theirs. An open microphone hears the room too, so there she asks for the name.
    pub fn asks(&mut self, kept: &Kept, held: bool) -> String {
        let Former { name } = &self.former;
        let Some(next) = &self.next else {
            return format!("{name} has ended, and there is no other agent yet.");
        };
        self.asked = Some(Instant::now());
        let (named, word) = (&next.name, next.word());
        match (held, kept.texts.is_empty()) {
            (true, true) => format!("{name} has ended. Shall I turn to {named}?"),
            (true, false) => format!("{name} has ended. Shall I send it to {named}?"),
            (false, true) => {
                format!("{name} has ended. To turn to {named}, say {word}, or tap me.")
            }
            (false, false) => {
                format!("{name} has ended. To send it to {named}, say {word}, or tap me.")
            }
        }
    }

    /// Whether these words only answer what she just asked: the name of the next one, also after a yes,
    /// or with the talk `held` a mere yes. Those of any other time, or that go on, do not.
    pub fn is_taken_by(&self, text: &str, held: bool) -> bool {
        let Some(next) = &self.next else {
            return false;
        };
        let asked = self.asked.is_some_and(|asked| asked.elapsed() < ANSWERS);
        let said = plain(text);
        let name = YES
            .iter()
            .find_map(|yes| said.strip_prefix(yes)?.strip_prefix(' '));
        let named = is_heard_as(name.unwrap_or(&said), &plain(next.word()));
        asked && (named || held && is_yes(text))
    }

    /// What she says, as long as it is offered, or words wait for it.
    pub fn says(&self, kept: &Kept) -> Option<String> {
        if !self.is_offered() && kept.texts.is_empty() {
            return None;
        }
        let Former { name } = &self.former;
        let words = kept.words();
        Some(match (&self.next, words.is_empty()) {
            (Some(next), true) => format!("{name} has ended. Tap me to talk to {}.", next.name),
            (Some(next), false) => format!(
                "{name} has ended. Kept:\n\n> {words}\n\nTap me to send it to {}.",
                next.name
            ),
            (None, true) => format!("{name} has ended, and there is no other agent yet."),
            (None, false) => {
                format!("{name} has ended, and there is no other agent yet. Kept:\n\n> {words}")
            }
        })
    }
}

/// Words that surely went to nobody, until the person chose for whom they are.
#[derive(Default)]
pub struct Kept {
    texts: Vec<(Instant, String)>,
    /// Whether the answer is to be spoken, as some of them were.
    spoken: bool,
}

impl Kept {
    pub fn keep(&mut self, text: String, spoken: bool) {
        self.texts.push((Instant::now(), text));
        self.spoken |= spoken;
    }

    fn words(&self) -> String {
        let texts = self.texts.iter().map(|(_, text)| text.as_str());
        texts.collect::<Vec<_>>().join("\n")
    }

    /// All of them as one, for who was chosen, and whether they were spoken. They are kept no more.
    pub fn take(&mut self) -> Option<(String, bool)> {
        let words = self.words();
        let spoken = std::mem::take(self).spoken;
        (!words.is_empty()).then_some((words, spoken))
    }

    /// Those that were kept for too long.
    pub fn expire(&mut self) -> Vec<String> {
        let old = |(since, _): &mut (Instant, String)| since.elapsed() >= KEPT;
        self.texts
            .extract_if(.., old)
            .map(|(_, text)| text)
            .collect()
    }
}

const YES: [&str; 6] = ["yes please", "yes", "yeah", "okay", "ok", "sure"];

/// Whether that is a mere yes.
pub fn is_yes(text: &str) -> bool {
    YES.contains(&&*plain(text))
}

/// Only its words.
fn plain(text: &str) -> String {
    let text = text.to_lowercase();
    let words = text.split(|c: char| !c.is_alphanumeric() && c != '\'');
    words
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether what was written down can be this name: one letter may be wrong, as no model knows the names
/// of foxes, but not of a short one.
fn is_heard_as(said: &str, name: &str) -> bool {
    let [said, name] = [said, name].map(|it| it.chars().collect::<Vec<_>>());
    if said == name {
        return !name.is_empty();
    }
    if name.len() < 4 || said.len().abs_diff(name.len()) > 1 {
        return false;
    }
    let same = said.iter().zip(&name).take_while(|(a, b)| a == b).count();
    let end = |of: &[char], skip: usize| of.get(same + skip..).map(<[char]>::to_vec);
    end(&said, 1) == end(&name, 1)
        || end(&said, 1) == end(&name, 0)
        || end(&said, 0) == end(&name, 1)
}

#[cfg(test)]
mod tests;
