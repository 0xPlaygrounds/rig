//! What an agent waits on and what an answer means for it: no engine, no
//! clock and no command, so every case is a value in a test.

use std::fmt;

use rig_harness::prelude::*;
use rig_harness::rig_ecs::session_log::Reset;
use schemars::JsonSchema;
use serde::Deserialize;

/// The seconds a check may fail before its agent is told.
const PATIENCE: u64 = 300;
/// The most characters of an answer an agent is sent.
const SAID_MAX: usize = 4000;

// A wait as the model writes it, before `Wait::parse`. The model would read
// a doc comment here.
#[derive(Deserialize, JsonSchema, Clone, Debug, Default)]
#[serde(deny_unknown_fields)]
pub(super) struct Asked {
    /// A few words that name it to you and the user, such as `CI`.
    pub label: String,
    /// The command.
    pub check: String,
    /// The first lines that end the wait, each whole.
    #[serde(default)]
    pub until: Vec<String>,
    /// The first lines that mean still waiting, each whole.
    #[serde(default, rename = "while")]
    pub pending: Vec<String>,
}

/// A command to ask with, and the lines that say whether the wait is over.
/// It has a label, a command and at least one line.
#[derive(Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Default, Clone, Debug)]
pub struct Wait {
    label: String,
    check: String,
    until: Vec<String>,
    pending: Vec<String>,
}

/// Why a call of the tool changes nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Refused {
    /// A wait has no label or no command.
    Blank,
    /// The wait of this label has no line to read.
    NoLines(String),
    /// No wait has this label.
    Unknown(String),
    /// Nothing was asked.
    Nothing,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Blank => f.write_str("A wait needs a `label` and a `check`."),
            Self::NoLines(label) => write!(f, "{label:?} needs lines in `until`, `while` or both."),
            Self::Unknown(label) => write!(f, "Nothing waited on is labelled {label:?}."),
            Self::Nothing => f.write_str("Give waits to `add` or labels to `end`."),
        }
    }
}

impl Wait {
    /// `asked`, if it can be waited on.
    pub(super) fn parse(asked: Asked) -> Result<Self, Refused> {
        let Asked {
            label,
            check,
            until,
            pending,
        } = asked;
        if label.trim().is_empty() || check.trim().is_empty() {
            return Err(Refused::Blank);
        }
        if until.is_empty() && pending.is_empty() {
            return Err(Refused::NoLines(label));
        }
        Ok(Self {
            label,
            check,
            until,
            pending,
        })
    }

    /// The agent's name for it.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The command that asks.
    pub fn check(&self) -> &str {
        &self.check
    }
}

/// What a check that worked printed: never blank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Said(String);

impl Said {
    /// `printed`, unless it is blank.
    pub(super) fn parse(printed: &str) -> Option<Self> {
        let printed = printed.trim();
        let cut = printed.char_indices().nth(SAID_MAX);
        let kept = cut.map_or(printed, |(end, _)| printed.get(..end).unwrap_or_default());
        (!printed.is_empty()).then(|| Self(kept.to_owned()))
    }

    /// Its first line.
    pub(super) fn line(&self) -> &str {
        self.0.lines().next().unwrap_or_default().trim()
    }

    /// All of it on one line.
    pub(super) fn row(&self) -> String {
        self.0.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

/// How a wait stands after its last answer.
#[derive(Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Default, Clone, Debug)]
enum Standing {
    /// It goes on.
    #[default]
    Waiting,
    /// The last answer was this line, which is in neither list.
    Unlisted(String),
    /// Every check has failed since then, in seconds since the epoch.
    Failing { since: u64, told: bool },
}

/// A wait, since when, how it stands, and the unlisted lines its agent was
/// told of.
#[derive(Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Default, Clone, Debug)]
struct Held {
    wait: Wait,
    since: u64,
    standing: Standing,
    told: Vec<String>,
}

/// What an agent waits on, saved with it, one wait to a label. A fork starts
/// with none: the agent that asked is the one told.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Saved(Reset), Default, Clone, Debug)]
pub struct Waits(Vec<Held>);

impl Waits {
    /// Each wait, and since when, in seconds since the epoch.
    pub fn iter(&self) -> impl Iterator<Item = (&Wait, u64)> {
        self.0.iter().map(|held| (&held.wait, held.since))
    }

    /// Since when every check of `wait` has failed, in seconds since the
    /// epoch; `None` while they work.
    pub(super) fn failing(&self, wait: &Wait) -> Option<u64> {
        let held = self.0.iter().find(|held| held.wait == *wait)?;
        match held.standing {
            Standing::Failing { since, .. } => Some(since),
            _ => None,
        }
    }

    /// These waits without those labelled `end`, and with those `asked` for
    /// at the time `at`. A wait takes the place of one with its label.
    pub(super) fn with(&self, asked: Vec<Asked>, end: &[String], at: u64) -> Result<Self, Refused> {
        if asked.is_empty() && end.is_empty() {
            return Err(Refused::Nothing);
        }
        let known = |label: &&String| self.0.iter().any(|held| held.wait.label == **label);
        if let Some(label) = end.iter().find(|label| !known(label)) {
            return Err(Refused::Unknown(label.clone()));
        }
        let mut next = self.clone();
        next.0.retain(|held| !end.contains(&held.wait.label));
        for asked in asked {
            let wait = Wait::parse(asked)?;
            next.0.retain(|held| held.wait.label != wait.label);
            next.0.push(Held {
                wait,
                since: at,
                ..Held::default()
            });
        }
        Ok(next)
    }

    /// Takes the answer to `wait` that came at `at`, or why there is none.
    /// Returns what to tell the agent, if anything.
    pub(super) fn answer(
        &mut self,
        wait: &Wait,
        answer: &Result<Said, String>,
        at: u64,
    ) -> Option<String> {
        let place = self.0.iter().position(|held| held.wait == *wait)?;
        let label = &wait.label;
        let said = match answer {
            Ok(said) => said,
            Err(why) => {
                let held = self.0.get_mut(place)?;
                let (since, told) = match held.standing {
                    Standing::Failing { since, told } => (since, told),
                    _ => (at, false),
                };
                let failed = at.saturating_sub(since);
                let tell = !told && failed >= PATIENCE;
                held.standing = Standing::Failing {
                    since,
                    told: told || tell,
                };
                return tell.then(|| {
                    format!(
                        "{label}: the check has failed for {} min, so how it stands is not \
                         known: {why}\nIt is still tried. Mend it by adding {label:?} again, or \
                         `end` it.",
                        failed / 60
                    )
                });
            }
        };
        let line = said.line().to_owned();
        if wait.until.contains(&line) {
            self.0.remove(place);
            return Some(format!("{label} is over:\n{}", said.0));
        }
        let held = self.0.get_mut(place)?;
        // With no waiting lines every other line is one, such as a count.
        if wait.pending.is_empty() || wait.pending.contains(&line) {
            held.standing = Standing::Waiting;
            return None;
        }
        // Twice in a row, so a passing glitch tells nobody.
        let stays = held.standing == Standing::Unlisted(line.clone());
        held.standing = Standing::Unlisted(line.clone());
        if !stays || held.told.contains(&line) {
            return None;
        }
        held.told.push(line);
        Some(format!(
            "{label} printed a first line in neither `until` nor `while`. The wait goes on; if \
             this is its end, `end` it:\n{}",
            said.0
        ))
    }
}

#[cfg(test)]
mod tests;
