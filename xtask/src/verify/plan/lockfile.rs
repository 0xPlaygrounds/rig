//! Workspace packages affected by changes to Cargo's resolved lock graph.
use super::{Error, Graph, invalid};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
struct Lockfile {
    version: u32,
    #[serde(rename = "package")]
    packages: BTreeSet<Package>,
}

#[derive(Deserialize, PartialEq, Eq, PartialOrd, Ord)]
struct Package {
    name: String,
    version: String,
    source: Option<String>,
    checksum: Option<String>,
    #[serde(default)]
    dependencies: BTreeSet<String>,
}

impl Lockfile {
    // Walk by name because the lockfile does not distinguish features or dependency kinds.
    fn reverse(&self) -> BTreeMap<&str, BTreeSet<&str>> {
        let mut reverse = BTreeMap::<_, BTreeSet<_>>::new();
        for package in &self.packages {
            for dep in &package.dependencies {
                // Cargo appends a version and source when a name is ambiguous.
                if let Some(name) = dep.split_whitespace().next() {
                    reverse
                        .entry(name)
                        .or_default()
                        .insert(package.name.as_str());
                }
            }
        }
        reverse
    }
}

pub(super) fn changes(
    graph: &Graph,
    base: &str,
    current: &str,
    changed: &mut BTreeSet<usize>,
    why: &mut Vec<String>,
) -> Result<(), Error> {
    let parse = |text, label| {
        toml::from_str::<Lockfile>(text)
            .map_err(|_| invalid(format!("cannot parse {label} lockfile")))
    };
    let base = parse(base, "base")?;
    let current = parse(current, "working tree")?;
    if base.version != current.version {
        return Err(invalid(format!(
            "format version changed from {} to {}",
            base.version, current.version
        )));
    }
    let mut entries = BTreeMap::<&str, (Vec<&Package>, Vec<&Package>)>::new();
    for entry in base.packages.difference(&current.packages) {
        entries.entry(&entry.name).or_default().0.push(entry);
    }
    for entry in current.packages.difference(&base.packages) {
        entries.entry(&entry.name).or_default().1.push(entry);
    }
    let reverse = [base.reverse(), current.reverse()];
    for (i, (name, (before, after))) in entries.iter().enumerate() {
        let mut affected: BTreeSet<_> = graph.index(name).into_iter().collect();
        if affected.is_empty()
            || before
                .iter()
                .chain(after)
                .any(|entry| entry.source.is_some())
        {
            // Removed dependencies are only reachable through the old graph.
            for reverse in &reverse {
                let mut pending = vec![*name];
                let mut seen = BTreeSet::new();
                while let Some(dep) = pending.pop() {
                    if seen.insert(dep) {
                        affected.extend(graph.index(dep));
                        pending.extend(reverse.get(dep).into_iter().flatten().copied());
                    }
                }
            }
        }
        changed.extend(&affected);
        if i < 5 {
            let versions = |entries: &[&Package]| short(entries.iter().map(|p| p.version.as_str()));
            let detail = match (before.as_slice(), after.as_slice()) {
                ([old], [new]) if old.version == new.version => {
                    let field = match (old.source != new.source, old.checksum != new.checksum) {
                        (true, _) => "source",
                        (_, true) => "checksum",
                        _ => "dependencies",
                    };
                    format!("({field} changed)")
                }
                _ => format!("{} -> {}", versions(before), versions(after)),
            };
            let members = short(affected.iter().map(|&p| graph.name(p)));
            why.push(format!(
                "Cargo.lock: changed {name} {detail} (affects {members})"
            ));
        }
    }
    if entries.len() > 5 {
        why.push(format!(
            "Cargo.lock: {} more changed package names",
            entries.len() - 5
        ));
    }
    Ok(())
}

fn short(mut names: impl Iterator<Item = impl AsRef<str>>) -> String {
    let mut list: Vec<_> = names
        .by_ref()
        .take(4)
        .map(|name| name.as_ref().to_owned())
        .collect();
    if names.next().is_some() {
        list.push("…".into());
    }
    if list.is_empty() {
        "none".into()
    } else {
        list.join(", ")
    }
}
