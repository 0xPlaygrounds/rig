//! Random histories over real links and sessions, many at a time.
//!
//! `RANDOM_FROM` and `RANDOM_COUNT` say which seeds, `RANDOM_OUT` the file for a
//! line of JSON for each. With `RANDOM_STOP` it ends at the first that does not
//! pass, as for a planted fault. `RANDOM_KNOWN` is for the version of three faults
//! that are known.

use super::trial;
use rig_nodes_conformance::histories::{self, before, history, shrink, signature};
use rig_nodes_conformance::{Evidence, Judgement, Pace, Scenario, Status, World, judge, play};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// A rest is as long as in a judged run. What comes late is looked for more shortly,
/// as the next step of a history would show it too.
const PACE: Pace = Pace {
    wait: 15_000,
    quiet: 200,
    watch: 250,
};
/// How many runs a failure may take to be made shorter.
const TRIES: usize = 70;
const TOGETHER: usize = 6;

fn number(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// Whether the failure is known and to be looked past, with `RANDOM_KNOWN` alone.
fn is_known(line: &str) -> bool {
    number("RANDOM_KNOWN").is_some() && histories::is_known(line)
}

/// Plays it, or says how it fell over.
fn once(story: &Scenario, seed: u64) -> Result<(Judgement, Evidence), String> {
    let world = World::new(story, seed);
    let played = catch_unwind(AssertUnwindSafe(|| {
        let evidence = play(story, &world, &mut trial(&world), PACE);
        (judge(story, &world, &evidence), evidence)
    }));
    played.map_err(|why| {
        let text = why.downcast_ref::<String>().cloned();
        let text = text.or_else(|| why.downcast_ref::<&str>().map(|it| (*it).to_owned()));
        text.unwrap_or_else(|| "it fell over".to_owned())
    })
}

/// What is wrong with it. Empty if it passed.
fn wrong(played: &Result<(Judgement, Evidence), String>) -> BTreeSet<String> {
    match played {
        Ok((judged, _)) if judged.status == Status::Passed => BTreeSet::new(),
        Ok((judged, _)) => signature(judged),
        Err(why) => [format!("fell over: {why}")].into(),
    }
}

/// The same failure again three times, and the shortest history that has it.
fn sorted(made: &Scenario, seed: u64, first: &BTreeSet<String>) -> (usize, Option<Scenario>) {
    // The worst of it is what has to stay.
    let new = || first.iter().filter(|line| !is_known(line));
    let hard = new()
        .find(|line| !line.starts_with("Alive"))
        .or(new().next());
    let Some(worst) = hard.or(first.first()) else {
        return (0, None);
    };
    let same = |story: &Scenario| wrong(&once(story, seed)).contains(worst);
    let again = (0..3).filter(|_| same(made)).count();
    let shortest = (again == 3).then(|| shrink(made, same, TRIES));
    (again, shortest)
}

/// What a seed makes, and how to tell which transitions were made.
fn made(seed: u64) -> (Scenario, Box<dyn Fn(&Evidence) -> Value>) {
    if number("RANDOM_BEFORE").is_some() {
        let made = before::history(seed, true);
        let story = made.story.clone();
        return (story, Box::new(move |seen| json!(made.made(seen))));
    }
    let made = history(seed, true);
    let story = made.story.clone();
    (story, Box::new(move |seen| json!(made.made(seen))))
}

struct Runs {
    next: AtomicU64,
    seeds: Vec<u64>,
    stop: bool,
    /// Whether they are so few that what happened in each is kept.
    small: bool,
    over: AtomicBool,
    out: Mutex<std::fs::File>,
    /// The failures that were made shorter, so that each kind is but once.
    known: Mutex<BTreeSet<String>>,
}

impl Runs {
    fn say(&self, line: &Value) {
        let mut out = self.out.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = writeln!(out, "{line}");
    }

    fn work(&self) {
        while !self.over.load(Ordering::SeqCst) {
            let at = self.next.fetch_add(1, Ordering::SeqCst);
            let at = usize::try_from(at).unwrap_or(usize::MAX);
            let Some(seed) = self.seeds.get(at).copied() else {
                return;
            };
            let (began, (story, kinds)) = (Instant::now(), made(seed));
            let played = once(&story, seed);
            let found = wrong(&played);
            let took = began.elapsed().as_millis();
            let kinds = played.as_ref().ok().map(|(_, seen)| kinds(seen));
            let status = played.as_ref().ok().map(|(judged, _)| judged.status);
            let mut line = json!({"seed": seed, "status": status, "ms": took,
                "made": kinds, "wrong": found});
            if !found.is_empty() {
                println!("seed {seed} {status:?} {found:#?}");
                if self.stop && found.iter().any(|line| !is_known(line)) {
                    self.over.store(true, Ordering::SeqCst);
                }
                let new = {
                    let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
                    let new = !self.stop
                        && found
                            .iter()
                            .any(|line| !known.contains(line) && !is_known(line));
                    known.extend(found.iter().cloned());
                    new
                };
                let judged = played.as_ref().ok().map(|(judged, _)| judged);
                if let Some(line) = line.as_object_mut() {
                    line.insert("judged".into(), json!(judged));
                    if !new && self.small {
                        let evidence = played.as_ref().ok().map(|(_, it)| it);
                        line.insert("evidence".into(), json!(evidence));
                    }
                    if new {
                        let (again, shortest) = sorted(&story, seed, &found);
                        line.insert("again".into(), json!(again));
                        line.insert("shortest".into(), json!(shortest));
                        line.insert("evidence".into(), json!(played.ok().map(|(_, it)| it)));
                    }
                }
            }
            self.say(&line);
        }
    }
}

#[test]
#[ignore = "needs seeds"]
fn random_histories() {
    let listed = std::env::var("RANDOM_SEEDS").unwrap_or_default();
    let mut seeds: Vec<u64> = listed
        .split(',')
        .filter_map(|it| it.trim().parse().ok())
        .collect();
    if let (Some(from), Some(count)) = (number("RANDOM_FROM"), number("RANDOM_COUNT")) {
        seeds.extend(from..from + count);
    }
    assert!(!seeds.is_empty(), "no seeds are given");
    let out = std::env::var("RANDOM_OUT").unwrap_or_else(|_| "random.jsonl".to_owned());
    let out = std::fs::File::create(out);
    assert!(out.is_ok(), "{out:?}");
    let Ok(out) = out else { return };
    let runs = Runs {
        next: AtomicU64::new(0),
        stop: number("RANDOM_STOP").is_some(),
        small: seeds.len() <= 400,
        seeds,
        over: AtomicBool::new(false),
        out: Mutex::new(out),
        known: Mutex::new(BTreeSet::new()),
    };
    let began = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..TOGETHER {
            scope.spawn(|| runs.work());
            std::thread::sleep(Duration::from_millis(50));
        }
    });
    let known = runs.known.lock().unwrap_or_else(PoisonError::into_inner);
    println!(
        "{} histories in {:?}: {} kinds of failure",
        runs.seeds.len(),
        began.elapsed(),
        known.len()
    );
}
