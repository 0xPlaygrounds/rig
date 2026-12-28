//! Two sets of calls of the same scenes, made with two versions of Rig, side by side.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::call::Call;

/// How often a difference that is none may pass for one, over the whole comparison.
const CHANCE: f64 = 0.05;

/// How many of the calls of one case went well: they came to their end and broke no law.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rate {
    pub well: usize,
    pub of: usize,
}

impl Rate {
    /// The rate of `calls`, in the order they were made.
    ///
    /// A run stops at its last wanted valid call, or at twice as many calls. Counting
    /// the calls past the wanted number would favour a version for being lucky at the
    /// end, so only that many count.
    #[must_use]
    pub fn of(calls: &[Call]) -> Self {
        let valid = calls.iter().filter(|call| call.invalid.is_none()).count();
        let of = valid.max(calls.len().div_ceil(2));
        let counted = calls.iter().take(of);
        let well = counted.filter(|call| fault(call).is_none()).count();
        Self { well, of }
    }

    /// The Wilson interval that holds the true rate 95 times in 100.
    #[must_use]
    pub fn interval(self) -> (f64, f64) {
        if self.of == 0 {
            return (0.0, 1.0);
        }
        let (n, z) = (count(self.of), 1.96_f64);
        let p = count(self.well) / n;
        let scale = 1.0 + z * z / n;
        let middle = (p + z * z / (2.0 * n)) / scale;
        let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / scale;
        ((middle - half).max(0.0), (middle + half).min(1.0))
    }
}

impl std::fmt::Display for Rate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (low, high) = self.interval();
        let (Self { well, of }, low, high) = (self, low * 100.0, high * 100.0);
        write!(f, "{well} of {of} ({low:.0}-{high:.0}%)")
    }
}

fn count(n: usize) -> f64 {
    u32::try_from(n).map_or(f64::INFINITY, f64::from)
}

/// What went wrong in `call`.
fn fault(call: &Call) -> Option<&String> {
    call.broken.first().or(call.invalid.as_ref())
}

/// How often two versions that do equally well differ at least this much (Fisher's
/// exact test, both sides).
#[must_use]
pub fn chance(a: Rate, b: Rate) -> f64 {
    let ln_factorial = |n: usize| (1..=n).map(|i| count(i).ln()).sum::<f64>();
    let ln_choose = |n: usize, k: usize| ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k);
    let well = a.well + b.well;
    let of = |k: usize| {
        let ln = ln_choose(a.of, k) + ln_choose(b.of, well - k) - ln_choose(a.of + b.of, well);
        ln.exp()
    };
    let seen = of(a.well) * (1.0 + 1e-9);
    let tables = well.saturating_sub(b.of)..=well.min(a.of);
    let sum: f64 = tables.map(of).filter(|p| *p <= seen).sum();
    sum.min(1.0)
}

/// Which of the `chances` are too small for luck, however many are looked at (Holm).
#[must_use]
pub fn more_than_luck(chances: &[f64]) -> Vec<bool> {
    let mut order: Vec<_> = chances.iter().copied().enumerate().collect();
    order.sort_by(|(_, a), (_, b)| a.total_cmp(b));
    let mut found = vec![false; chances.len()];
    for (rank, (at, chance)) in order.into_iter().enumerate() {
        if chance * count(chances.len() - rank) > CHANCE {
            break;
        }
        if let Some(found) = found.get_mut(at) {
            *found = true;
        }
    }
    found
}

/// The calls a run left in `dir` by case, `model.scene`, in the order they were made.
///
/// # Errors
/// When there are none, or one cannot be read.
pub fn read(dir: &Path) -> Result<BTreeMap<String, Vec<Call>>> {
    let mut files = BTreeMap::new();
    let entries = std::fs::read_dir(dir).with_context(|| dir.display().to_string())?;
    for entry in entries {
        let path = entry?.path();
        let name = path.file_name().and_then(|name| name.to_str());
        let name = name.and_then(|name| name.strip_suffix(".txt"));
        let Some((case, run)) = name.and_then(|name| name.rsplit_once('.')) else {
            continue; // The report.
        };
        let run: usize = run.parse().with_context(|| path.display().to_string())?;
        let call = Call::from_text(&std::fs::read_to_string(&path)?);
        let call = call.with_context(|| path.display().to_string())?;
        files.insert((case.to_owned(), run), call);
    }
    ensure!(!files.is_empty(), "{} holds no calls", dir.display());
    let mut cases = BTreeMap::<String, Vec<Call>>::new();
    for ((case, _), call) in files {
        cases.entry(case).or_default().push(call);
    }
    Ok(cases)
}

/// The report on the calls of version `a` beside those of version `b`.
#[must_use]
pub fn versions(a: &BTreeMap<String, Vec<Call>>, b: &BTreeMap<String, Vec<Call>>) -> String {
    let both = a
        .iter()
        .filter_map(|(case, a)| Some((case, a, b.get(case)?)));
    let both: Vec<_> = both.collect();
    let rates = both.iter().map(|(_, a, b)| (Rate::of(a), Rate::of(b)));
    let rates: Vec<_> = rates.collect();
    let chances: Vec<_> = rates.iter().map(|(a, b)| chance(*a, *b)).collect();
    let found = more_than_luck(&chances);
    let mut lines = Vec::new();
    let rows = both.iter().zip(&rates).zip(chances.iter().zip(&found));
    for (((case, a, b), (of_a, of_b)), (chance, found)) in rows {
        let verdict = match (
            found,
            count(of_b.well) / count(of_b.of) > count(of_a.well) / count(of_a.of),
        ) {
            (true, true) => "B IS BETTER",
            (true, false) => "B IS WORSE",
            (false, _) => "no difference shown",
        };
        lines.push(format!(
            "{case}: A {of_a}, B {of_b}: {verdict} (p = {chance:.3})"
        ));
        for (name, calls, rate) in [("A", a, of_a), ("B", b, of_b)] {
            for (run, call) in calls.iter().take(rate.of).enumerate() {
                if let Some(why) = fault(call) {
                    let why: String = why.chars().take(140).collect();
                    lines.push(format!("  {name} call {run}: {why}"));
                }
            }
        }
    }
    for (name, one, other) in [("A", a, b), ("B", b, a)] {
        let alone = one.keys().filter(|case| !other.contains_key(*case));
        lines.extend(alone.map(|case| format!("{case}: only {name} has calls, not compared")));
    }
    lines.join("\n")
}
