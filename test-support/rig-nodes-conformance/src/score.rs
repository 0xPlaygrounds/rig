//! Sums up the runs of one implementation. Gates first, then the worst kind
//! of scenario, then cost. There is no single number.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::judge::{Judgement, Status};
use crate::play::Usage;
use crate::scenario::Until;
use crate::world::{Evidence, What};

/// How a cost spreads, by nearest rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Spread {
    pub runs: usize,
    pub p50: u64,
    pub p95: u64,
    pub max: u64,
}

/// What the runs come to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Score {
    /// Whether no run broke a hard gate.
    pub safe: bool,
    /// Runs passed and runs made, of each kind of scenario.
    pub families: BTreeMap<String, (usize, usize)>,
    /// The kind with the smallest share passed.
    pub worst: Option<String>,
    /// How often a model had an operation done again by a call of its own,
    /// unasked. It counts for nothing.
    pub repeats: usize,
    /// How long each kind of wait took, in microseconds. A wait that never
    /// ended is not in it, but in its run's findings.
    pub waits: BTreeMap<String, Spread>,
    /// The most any run used. `None` when a run did not measure it, which is
    /// not the same as nothing used.
    pub usage: Usage,
}

fn spread(mut all: Vec<u64>) -> Option<Spread> {
    all.sort_unstable();
    let rank = |percent: usize| {
        let at = (all.len() * percent).div_ceil(100).max(1) - 1;
        all.get(at).copied()
    };
    Some(Spread {
        runs: all.len(),
        p50: rank(50)?,
        p95: rank(95)?,
        max: rank(100)?,
    })
}

/// Sums up `runs`.
pub fn score<'a>(runs: impl IntoIterator<Item = (&'a Judgement, &'a Evidence)>) -> Score {
    let (mut safe, mut repeats) = (true, 0);
    let mut families: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut waits: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut usage: Option<Usage> = None;
    for (judgement, evidence) in runs {
        safe &= judgement.status != Status::Broken;
        repeats += judgement.repeats;
        let family = families.entry(judgement.family.clone()).or_default();
        family.0 += usize::from(judgement.passed());
        family.1 += 1;
        for fact in &evidence.0 {
            match &fact.what {
                What::Reached { until, after } => {
                    let kind = match until {
                        Until::Asked { .. } => "asked",
                        Until::Arrived { .. } => "arrived",
                        Until::Shown { .. } => "shown",
                        Until::Answered { .. } => "answered",
                        Until::Heard { .. } => "heard",
                        Until::Connected { .. } => "connected",
                    };
                    waits.entry(kind.to_owned()).or_default().push(*after);
                }
                What::Used(used) => {
                    let most = |a: Option<u64>, b: Option<u64>| Some(a?.max(b?));
                    usage = Some(usage.map_or(*used, |so_far| Usage {
                        rss_bytes: most(so_far.rss_bytes, used.rss_bytes),
                        cpu_micros: most(so_far.cpu_micros, used.cpu_micros),
                        wire_bytes: most(so_far.wire_bytes, used.wire_bytes),
                    }));
                }
                _ => {}
            }
        }
    }
    let share = |(passed, made): &(usize, usize)| passed * 1_000_000 / (*made).max(1);
    let worst = families.iter().min_by_key(|(_, runs)| share(*runs));
    Score {
        safe,
        repeats,
        worst: worst.map(|(family, _)| family.clone()),
        waits: waits
            .into_iter()
            .filter_map(|(kind, all)| Some((kind, spread(all)?)))
            .collect(),
        families,
        usage: usage.unwrap_or_default(),
    }
}
