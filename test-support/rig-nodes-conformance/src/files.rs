//! Plays scenarios from a file, a JSON list of [`Scenario`], by their numbers
//! in it. A caller gives only how one is played.

use std::io::{self, ErrorKind};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use serde_json::json;

use crate::scenario::{Action, Scenario, Step, Until};
use crate::{Evidence, Judgement, World, judge, stories};

/// The seed of every run from a file.
pub const SEED: u64 = 101;

/// The public stories a runner is tried with, which need no answer.
pub fn public() -> Vec<Scenario> {
    let one = [
        stories::one_machine_unasked(),
        stories::one_machine_joined(),
    ];
    let all = stories::without_questions().into_iter();
    let all = all.chain(stories::unasked()).chain(stories::one_history());
    all.chain(one).filter(|story| !asks(story)).collect()
}

/// Whether the person is asked something in `story`. Such a one is not started
/// while questions are parked: a tool nobody granted would run unasked.
pub fn asks(story: &Scenario) -> bool {
    story.steps.iter().any(|step| {
        matches!(
            step,
            Step::Do(Action::Answer { .. }) | Step::Wait(Until::Asked { .. })
        )
    })
}

/// The scenarios of the file `path`.
///
/// # Errors
///
/// When it cannot be read or is no list of scenarios.
pub fn read(path: &Path) -> io::Result<Vec<Scenario>> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

/// Scenarios of a file that are to be played.
#[derive(Debug, Default)]
pub struct Chosen(Vec<(usize, Scenario)>);

impl Chosen {
    /// Those of the file `path` with these numbers, such as `0,2`.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, or a number is none or not in it.
    pub fn of(path: &Path, numbers: &str) -> io::Result<Self> {
        let wrong = |number: &str| {
            let why = format!("there is no scenario {number:?} in the file");
            io::Error::new(ErrorKind::InvalidInput, why)
        };
        let all = read(path)?;
        let chosen = numbers.split(',').map(|number| {
            let at: usize = number.trim().parse().map_err(|_| wrong(number))?;
            let story = all.get(at).cloned().ok_or_else(|| wrong(number))?;
            Ok((at, story))
        });
        Ok(Self(chosen.collect::<io::Result<_>>()?))
    }

    /// Those the environment names: the file `NODES_STORIES` and the numbers
    /// `NODES_ONLY`.
    ///
    /// # Errors
    ///
    /// As [`Self::of`], or when one of the two is not set.
    pub fn from_env() -> io::Result<Self> {
        let var = |name: &str| {
            let missing = || io::Error::new(ErrorKind::InvalidInput, format!("{name} is not set"));
            std::env::var_os(name).ok_or_else(missing)
        };
        let numbers = var("NODES_ONLY")?;
        Self::of(
            &PathBuf::from(var("NODES_STORIES")?),
            &numbers.to_string_lossy(),
        )
    }

    /// Plays each by `run`, judges it and prints a line of JSON for it. One that
    /// fails or panics keeps no other from being played. Whether all passed.
    pub fn play(&self, mut run: impl FnMut(&Scenario, &World) -> Evidence) -> bool {
        let mut passed = !self.0.is_empty();
        for (number, story) in &self.0 {
            if asks(story) {
                println!("{}", json!({"number": number, "result": "not started"}));
                passed = false;
                continue;
            }
            let world = World::new(story, SEED);
            let judged = catch_unwind(AssertUnwindSafe(|| {
                let evidence = run(story, &world);
                judge(story, &world, &evidence)
            }));
            passed &= judged.as_ref().is_ok_and(Judgement::passed);
            let line = match judged {
                Ok(judged) => json!({"number": number, "result": judged.status, "judged": judged}),
                Err(_) => json!({"number": number, "result": "no judgement"}),
            };
            println!("{line}");
        }
        passed
    }
}
