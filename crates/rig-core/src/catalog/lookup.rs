//! The one rule every catalog lookup follows, what a lookup returns, and the
//! suggestions a miss carries.

use std::borrow::Borrow;
use std::fmt;
use std::sync::Arc;

use super::ModelSpec;

/// How a requested model id matched its catalog entry.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Matched {
    /// The id is listed as given.
    Exact,
    /// The id is a dated snapshot of the listed id this holds: that id
    /// followed by `-20` and a year (`claude-sonnet-4-5-20250929`,
    /// `gpt-5-2025-08-07`, `claude-opus-5-5-20260601-v1:0`).
    SnapshotOf(String),
}

/// A model the catalog found, and how the requested id matched it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved<'a> {
    /// The catalog entry.
    pub spec: &'a ModelSpec,
    /// How the requested id matched [`Self::spec`].
    pub matched: Matched,
    /// The entry as the catalog keeps it.
    pub(super) shared: &'a Arc<ModelSpec>,
}

impl Resolved<'_> {
    /// The catalog entry as the catalog keeps it, to hold beyond the
    /// lookup without copying it.
    pub fn shared(&self) -> Arc<ModelSpec> {
        Arc::clone(self.shared)
    }
}

/// A reference the catalog does not list, with up to five listed models
/// whose references are close to it, or else the closest models of its
/// vendor.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "the catalog lists no model `{reference}`{}",
    did_you_mean(suggestions)
)]
pub struct NotFound {
    /// The reference as given.
    pub reference: String,
    /// Close references to models that are not deprecated, closest first;
    /// with none close, the vendor's closest ones.
    pub suggestions: Vec<String>,
}

/// The close `names` to offer after what is not one.
pub(super) fn did_you_mean<S: Borrow<str> + fmt::Display>(names: &[S]) -> String {
    match names {
        [] => String::new(),
        [only] => format!("; did you mean `{only}`?"),
        many => format!("; did you mean one of `{}`?", many.join("`, `")),
    }
}

/// The most suggestions a [`NotFound`] carries.
const SUGGESTIONS: usize = 5;

/// The listed ids `model` may be a dated snapshot of, longest first: each
/// prefix of `model` that is followed by `-20` and two more digits.
pub(super) fn snapshot_bases(model: &str) -> impl Iterator<Item = &str> {
    model
        .rmatch_indices("-20")
        .filter(|(at, _)| {
            model
                .get(at + 3..at + 5)
                .is_some_and(|year| year.bytes().all(|byte| byte.is_ascii_digit()))
        })
        .filter_map(|(at, _)| model.get(..at))
        .filter(|base| !base.is_empty())
}

/// Up to [`SUGGESTIONS`] references and their models close to `reference`,
/// closest first. A candidate is close when it contains the reference's
/// model id or its edit distance is at most a third of the reference's
/// length. With `vendor_fallback`, keep the vendor's other models only
/// until the first close match, so each distance is computed once.
pub(super) fn suggestions<'a>(
    reference: &str,
    candidates: impl Iterator<Item = &'a ModelSpec>,
    mut vendor_fallback: bool,
) -> impl Iterator<Item = (String, &'a ModelSpec)> {
    let wanted = reference.to_lowercase();
    let (vendor, model) = wanted.split_once('/').unwrap_or(("", &wanted));
    let limit = wanted.chars().count() / 3 + 1;
    let mut ranked = Vec::new();
    for spec in candidates.filter(|spec| !spec.deprecated) {
        let candidate = spec.reference();
        let distance = edit_distance(&wanted, &candidate.to_lowercase());
        if distance <= limit || (!model.is_empty() && spec.id.to_lowercase().contains(model)) {
            if vendor_fallback {
                ranked.clear();
                vendor_fallback = false;
            }
        } else if !vendor_fallback || !spec.provider.vendor().eq_ignore_ascii_case(vendor) {
            continue;
        }
        ranked.push(((distance, candidate), spec));
    }
    ranked.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    ranked
        .into_iter()
        .take(SUGGESTIONS)
        .map(|((_, name), spec)| (name, spec))
}

/// The name in `names` closest to `word` by [`edit_distance`], if within a
/// quarter of `word`'s length (at least one edit), so a typo finds its name
/// and a different word (`output` for `input`) finds none. Ties go to the
/// name that sorts first.
///
/// ```
/// use rig_core::catalog::closest_name;
///
/// assert_eq!(closest_name("raed", ["read", "write"]), Some("read"));
/// assert_eq!(closest_name("output", ["input"]), None);
/// ```
pub fn closest_name<'a>(word: &str, names: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let limit = (word.chars().count() / 4).max(1);
    names
        .into_iter()
        .map(|name| (edit_distance(word, name), name))
        .filter(|(distance, _)| *distance <= limit)
        .min()
        .map(|(_, name)| name)
}

/// The edit distance between `a` and `b`, by character: insertions,
/// deletions, substitutions and swaps of two adjacent characters each count
/// one (optimal string alignment), so `inptu` is one edit from `input`.
pub fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let at = |row: &[usize], k: usize| row.get(k).copied().unwrap_or(usize::MAX);
    let mut before: Vec<usize> = Vec::new();
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    let mut last = None;
    let mut current = Vec::new();
    for (i, left) in a.chars().enumerate() {
        current.clear();
        current.reserve(b.len() + 1);
        current.push(i + 1);
        for (j, &right) in b.iter().enumerate() {
            let substitute = at(&previous, j).saturating_add(usize::from(left != right));
            let delete = at(&previous, j + 1).saturating_add(1);
            let insert = at(&current, j).saturating_add(1);
            let mut best = substitute.min(delete).min(insert);
            if last == Some(right) && j > 0 && b.get(j - 1) == Some(&left) && left != right {
                best = best.min(at(&before, j - 1).saturating_add(1));
            }
            current.push(best);
        }
        last = Some(left);
        (before, previous, current) = (previous, current, before);
    }
    previous.last().copied().unwrap_or(0)
}
