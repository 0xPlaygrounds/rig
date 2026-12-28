//! Classify root manifest edits as facade or workspace dependency changes.
//! Other edits require the full plan.

use super::{Error, Graph, invalid};
use std::{collections::BTreeSet, path::Path};
use toml::{Table, Value};

const DEPENDENCIES: [&str; 3] = ["dependencies", "dev-dependencies", "build-dependencies"];

/// Yield keys added, removed, or changed between the tables.
fn edits<'a>(base: &'a Table, current: &'a Table) -> impl Iterator<Item = &'a str> {
    base.keys()
        .chain(current.keys().filter(|key| !base.contains_key(*key)))
        .filter(|key| base.get(*key) != current.get(*key))
        .map(String::as_str)
}

/// Return the optional subtable, or an error if the key has another type.
fn table<'a>(doc: &'a Table, key: &str) -> Result<Option<&'a Table>, Error> {
    doc.get(key)
        .map(|value| {
            value
                .as_table()
                .ok_or_else(|| invalid(format!("{key} is not a table")))
        })
        .transpose()
}

/// Check whether a member inherits any named dependency, including on specific targets.
pub(super) fn inherits(doc: &Table, names: &BTreeSet<&str>) -> bool {
    let targets = doc.get("target").and_then(Value::as_table);
    std::iter::once(doc)
        .chain(
            targets
                .into_iter()
                .flat_map(Table::values)
                .filter_map(Value::as_table),
        )
        .any(|section| {
            DEPENDENCIES.iter().any(|key| {
                section
                    .get(*key)
                    .and_then(Value::as_table)
                    .is_some_and(|deps| {
                        deps.iter().any(|(name, spec)| {
                            names.contains(name.as_str())
                                && spec.get("workspace").and_then(Value::as_bool) == Some(true)
                        })
                    })
            })
        })
}

/// Add affected package indices and report whether manifest checks are needed.
/// Return an error for invalid manifests or edits that require the full plan.
pub(super) fn changes(
    graph: &Graph,
    root: &Path,
    base: &str,
    current: &str,
    changed: &mut BTreeSet<usize>,
) -> Result<bool, Error> {
    let base = base
        .parse::<Table>()
        .map_err(|error| invalid(format!("cannot parse base manifest: {error}")))?;
    let current = current
        .parse::<Table>()
        .map_err(|error| invalid(format!("cannot parse working tree manifest: {error}")))?;
    let empty = Table::new();
    let mut facade = false;
    let mut names = BTreeSet::new();
    for key in edits(&base, &current) {
        match key {
            "workspace" => {
                let old = table(&base, key)?.unwrap_or(&empty);
                let new = table(&current, key)?.unwrap_or(&empty);
                for key in edits(old, new) {
                    if key != "dependencies" {
                        return Err(invalid(format!("workspace.{key} changed")));
                    }
                    names.extend(edits(
                        table(old, key)?.unwrap_or(&empty),
                        table(new, key)?.unwrap_or(&empty),
                    ));
                }
            }
            "package" => {
                let version = |doc: &'_ Table| {
                    table(doc, "package").map(|pkg| pkg.and_then(|pkg| pkg.get("version")).cloned())
                };
                if version(&base)? != version(&current)? {
                    return Err(invalid("package.version changed"));
                }
                facade = true;
            }
            "target" | "features" | "lib" | "bin" | "test" | "example" | "bench" | "badges"
            | "lints" => facade = true,
            key if DEPENDENCIES.contains(&key) => facade = true,
            _ => return Err(invalid(format!("{key} changed"))),
        }
    }
    if facade {
        changed.insert(
            graph
                .index("rig")
                .ok_or_else(|| invalid("missing facade package"))?,
        );
    }
    if !names.is_empty() {
        for (index, package) in graph.packages.iter().enumerate() {
            let member;
            let doc = if package.dir == root {
                &current
            } else {
                let path = package.dir.join("Cargo.toml");
                member = std::fs::read_to_string(&path)?
                    .parse::<Table>()
                    .map_err(|error| {
                        invalid(format!("cannot parse {}: {error}", path.display()))
                    })?;
                &member
            };
            if inherits(doc, &names) {
                changed.insert(index);
            }
        }
    }
    Ok(facade || !names.is_empty())
}
