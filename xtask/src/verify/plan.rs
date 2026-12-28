//! The plan: from the paths a change touches, which checks run and, for the
//! package-scoped ones, over which packages and features.
//!
//! A changed package selects the tests of every package that can observe it
//! ([`Graph::observing`]), each with only the features that do; a package
//! whose tests read a changed file outside it runs its own tests. Every other
//! check runs when a package it builds compiles a changed one. A shared input
//! (toolchain, Cargo or nextest configuration, xtask, CI, scripts) or a path
//! no rule knows runs every check in full. The root manifest is compared by
//! table; test-support members use normal ownership, and a crate that is a
//! workspace of its own ([`STANDALONE`]) selects the check that builds it
//! (and, for its manifest, the manifest checks).
use super::{
    Error,
    checks::{Check, EACH_FEATURE},
    graph::{Features, Graph},
    invalid,
};
mod lockfile;
mod manifest;
#[cfg(test)]
mod tests;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// What a selected check runs over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    Full,
    Packages(BTreeMap<String, Features>),
}

/// The checks whose commands take a package scope.
pub(crate) const SCOPED: [&str; 6] = [
    "tests",
    "doctests",
    "store-doctests",
    "docs",
    "clippy",
    "service-tests",
];

/// Packages the main test run leaves to their own checks: the Docker suites
/// (`service-tests`), the trybuild and proc-macro tests (`derive`), the
/// replay runner built without the facade's graph (`bus-verification`), and
/// xtask, which always runs in `tooling`.
pub(crate) const OWN_CHECK: [&str; 4] = [
    "rig-service-tests",
    "rig-derive",
    "rig-cassette-minimal",
    "xtask",
];

/// The vector-store crates, and rig-db-sessions, which builds two of them.
/// Their unit tests run beside the Docker suites (`service-tests`), which
/// compile them anyway, and the main test run compiles none of them: it
/// leaves out every feature that brings one in.
pub(crate) const STORES: [&str; 7] = [
    "rig-db-sessions",
    "rig-fastembed",
    "rig-lancedb",
    "rig-postgres",
    "rig-sqlite",
    "rig-surrealdb",
    "rig-vector-stores",
];

/// The crates outside the workspace, each with the check that builds it.
const STANDALONE: [(&str, &str); 3] = [
    (
        "test-support/rig-arbitrary-precision/",
        "guard-arbitrary-precision",
    ),
    ("plugins/rig-voice/", "guard-voice"),
    ("plugins/rig-servo/", "guard-servo"),
];

/// Only a change confined to one store module can narrow the merged
/// package. Shared files and changes to dependencies keep the full set.
fn narrow_store(graph: &Graph, paths: &BTreeSet<String>, tests: &mut BTreeMap<String, Features>) {
    let Some((stores, package)) = graph
        .packages
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == "rig-vector-stores")
    else {
        return;
    };
    let Some(module) = package.feature_names().find(|module| {
        let prefix = format!("crates/rig-vector-stores/src/{module}/");
        !paths.is_empty() && paths.iter().all(|path| path.starts_with(&prefix))
    }) else {
        return;
    };
    tests.insert(
        package.name.clone(),
        Features::Default(BTreeSet::from([module.to_owned()])),
    );
    // Keep the facade and service features that actually enable this store.
    for name in ["rig", "rig-service-tests"] {
        if let Some(package) = graph.index(name)
            && let Some(Features::Default(extra)) = tests.get_mut(name)
        {
            extra.retain(|feature| {
                let requested = Features::Default(BTreeSet::from([feature.clone()]));
                graph
                    .resolve(package, &requested, true)
                    .get(&stores)
                    .is_none_or(|enabled| enabled.contains(module))
            });
        }
    }
}

/// Inputs every check reads; a change to one runs the full plan.
fn shared(path: &str) -> bool {
    ["rust-toolchain.toml", "clippy.toml", "rustfmt.toml"].contains(&path)
        || [".cargo/", ".config/", ".github/", "xtask/", "scripts/"]
            .iter()
            .any(|prefix| path.starts_with(prefix))
}

/// Repository paths no build or test reads: guards check them, nothing else.
fn inert(path: &str) -> bool {
    (!path.contains('/') && path.ends_with(".md") && path != "README.md")
        || path.starts_with("docs/")
        || path.starts_with("prompts/")
}

/// The facade lives at the repository root; only these root paths are its.
fn facade_path(path: &str) -> bool {
    path == "README.md"
        || ["src/", "tests/", "benches/"]
            .iter()
            .any(|p| path.starts_with(p))
}

/// What a non-scoped check builds, by package and features: it runs when
/// one of them compiles a changed package. `None` for a check with no rule.
/// A package with no feature request builds without default features.
fn builds(id: &str) -> Option<Vec<(String, Option<Features>)>> {
    let with = |names: &[&str], features: &Features| {
        names
            .iter()
            .map(|n| ((*n).to_owned(), Some(features.clone())))
            .collect::<Vec<_>>()
    };
    let all = Features::All;
    let default = Features::Default(BTreeSet::new());
    Some(match id {
        "core-all" => with(
            &[
                "rig-core",
                "rig-http",
                "rig-reqwest",
                "rig-agent",
                "rig-rmcp",
                "rig-cassette-minimal",
            ],
            &all,
        ),
        "bus-verification" => with(&["rig-cassette-minimal", "rig-cassette"], &all),
        "conformance" => with(
            &[
                "rig-core",
                "rig-candle",
                "rig-gemini-grpc",
                "rig-bedrock",
                "rig-vertexai",
            ],
            &all,
        ),
        "effect-corpus" => {
            let mut out = with(&["rig-cassette", "rig-test-support"], &all);
            out.push((
                "rig".to_owned(),
                Some(Features::Default(BTreeSet::from(["bedrock".to_owned()]))),
            ));
            out
        }
        "derive" => with(&["rig-derive"], &all),
        "kernel-only" | "kernel-laws" => with(&["rig-ecs"], &default),
        "default-check" => with(
            &[
                "rig",
                "rig-test-support",
                "rig-cassette",
                "rig-memory",
                "rig-tools",
                "rig-core",
            ],
            &default,
        ),
        "holder-process-tests" => vec![("rig-workspaces".to_owned(), None)],
        "process-tests" => with(
            &[
                "rig-tools",
                "rig-harness",
                "rig-cli",
                "rig-harness-protocol",
            ],
            &default,
        ),
        "guard-facade-features" => with(&["rig"], &all),
        "guard-arbitrary-precision" => with(
            &["rig-core", "rig-memory", "rig-cassette", "rig-typesafeai"],
            &default,
        ),
        "guard-voice" => with(
            &[
                "rig-harness",
                "rig-tui",
                "rig-http",
                "rig-workspaces",
                "rig-harness-test-support",
            ],
            &default,
        ),
        "guard-servo" => with(
            &[
                "rig-harness",
                "rig-tui",
                "rig-defaults-test-support",
                "rig-harness-test-support",
            ],
            &default,
        ),
        "guard-each-feature" => {
            let packages: Vec<&str> = EACH_FEATURE.iter().map(|(package, _)| *package).collect();
            with(&packages, &all)
        }
        "guard-middleware-features" => with(&["rig-reqwest"], &all),
        "guard-agent-stepper" => with(&["rig-agent", "rig-core"], &default),
        "guard-macro-hygiene" => with(&["rig-core"], &default),
        "guard-dependency-rename" => with(&["rig-derive"], &default),
        _ => {
            let package = id
                .strip_prefix("wasm-")
                .or_else(|| id.strip_prefix("native-only-"))?;
            let features = if ["rig-core", "rig-http", "rig-mcp-client"].contains(&package) {
                all
            } else {
                default
            };
            vec![(package.to_owned(), Some(features))]
        }
    })
}

/// Checks a member manifest selects: what Cargo resolves (dependency floors)
/// and feature forwarding (the compile guards).
fn manifest_check(id: &str) -> bool {
    id == "dependency-floors" || id.starts_with("guard-")
}

/// Checks that always run: they read the tree, not a build.
fn always(id: &str) -> bool {
    ["fmt", "source-guards", "tooling", "acceptance", "bank"].contains(&id)
}

/// The shards CI splits the main test run into: three when it runs the facade
/// or rig-cassette, which hold most of its test time, else one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shards {
    One,
    Three,
}

impl Shards {
    pub(crate) fn of(plan: &BTreeMap<String, Scope>) -> Self {
        let broad = match plan.get("tests") {
            Some(Scope::Full) => true,
            Some(Scope::Packages(packages)) => ["rig", "rig-cassette"]
                .iter()
                .any(|name| packages.contains_key(*name)),
            None => false,
        };
        if broad { Self::Three } else { Self::One }
    }

    /// The `K/N` names of the test job's matrix legs, every one exactly once.
    pub(crate) fn names(self) -> &'static [&'static str] {
        match self {
            Self::One => &["1/1"],
            Self::Three => &["1/3", "2/3", "3/3"],
        }
    }
}

pub(crate) fn full(all: &[Check]) -> BTreeMap<String, Scope> {
    all.iter().map(|c| (c.id.clone(), Scope::Full)).collect()
}

pub(crate) fn plan(
    root: &Path,
    graph: &Graph,
    all: &[Check],
    files: &[String],
    paths: &BTreeSet<String>,
    read_pair: impl Fn(&str) -> Result<(String, String), Error>,
) -> Result<(BTreeMap<String, Scope>, Vec<String>), Error> {
    let mut why = Vec::new();
    if let Some(path) = paths.iter().find(|p| shared(p)) {
        why.push(format!("shared input {path}: every check in full"));
        return Ok((full(all), why));
    }
    let reads = graph.reads(root, files);
    let mut changed = BTreeSet::new();
    let mut readers = BTreeSet::new();
    let mut manifests = false;
    let lock_changed = paths.contains("Cargo.lock");
    if lock_changed
        && let Err(error) = read_pair("Cargo.lock").and_then(|(base, current)| {
            lockfile::changes(graph, &base, &current, &mut changed, &mut why)
        })
    {
        why.push(format!("Cargo.lock: {error}; every check in full"));
        return Ok((full(all), why));
    }
    if paths.contains("Cargo.toml") {
        match read_pair("Cargo.toml").and_then(|(base, current)| {
            manifest::changes(graph, root, &base, &current, &mut changed)
        }) {
            Ok(edited) => manifests = edited,
            Err(error) => {
                why.push(format!("Cargo.toml: {error}; every check in full"));
                return Ok((full(all), why));
            }
        }
    }
    let mut standalone = BTreeSet::new();
    for path in paths {
        if matches!(path.as_str(), "Cargo.lock" | "Cargo.toml") || inert(path) {
            continue;
        }
        for read in reads
            .iter()
            .filter(|r| Path::new(path).starts_with(&r.prefix))
        {
            if read.embedded {
                changed.insert(read.package);
            } else {
                readers.insert(read.package);
            }
        }
        let owner = graph.owner(root, path).filter(|&p| {
            graph
                .packages
                .get(p)
                .is_some_and(|package| package.dir != root)
                || facade_path(path)
        });
        manifests |= path.ends_with("/Cargo.toml");
        let Some(owner) = owner else {
            if let Some((_, check)) = STANDALONE.iter().find(|(dir, _)| path.starts_with(dir)) {
                standalone.insert(*check);
                continue;
            }
            why.push(format!("{path} belongs to no package: every check in full"));
            return Ok((full(all), why));
        };
        changed.insert(owner);
    }
    let dependents = graph.dependents(&changed);
    let mut tests = BTreeMap::new();
    for p in 0..graph.packages.len() {
        let features = if readers.contains(&p) {
            Some(Features::All)
        } else {
            // A feature of a merged crate need bring in no workspace
            // package, so `observing` cannot tell which ones see the change.
            graph.observing(p, &changed, &dependents).map(|features| {
                let merged = EACH_FEATURE.iter().any(|(name, _)| *name == graph.name(p));
                if merged { Features::All } else { features }
            })
        };
        if let Some(features) = features {
            tests.insert(graph.name(p).to_owned(), features);
        }
    }
    narrow_store(graph, paths, &mut tests);
    let name =
        |set: &BTreeSet<usize>| -> Vec<&str> { set.iter().map(|&p| graph.name(p)).collect() };
    why.push(format!(
        "changed packages {:?}; readers {:?}",
        name(&changed),
        name(&readers)
    ));
    let touched: BTreeSet<usize> = changed.union(&readers).copied().collect();
    let mut out = BTreeMap::new();
    for check in all {
        let id = check.id.as_str();
        if always(id) {
            out.insert(id.to_owned(), Scope::Full);
            continue;
        }
        if SCOPED.contains(&id) {
            let scope = scoped(id, graph, &tests);
            if !scope.is_empty() {
                out.insert(id.to_owned(), Scope::Packages(scope));
            }
            continue;
        }
        if (manifests && manifest_check(id))
            || (lock_changed && id == "dependency-floors")
            || standalone.contains(id)
        {
            out.insert(id.to_owned(), Scope::Full);
            continue;
        }
        if id == "dependency-floors" {
            continue;
        }
        let Some(builds) = builds(id) else {
            why.push(format!("check {id} has no rule: it runs in full"));
            out.insert(id.to_owned(), Scope::Full);
            continue;
        };
        let hit = builds.iter().any(|(package, features)| {
            graph.index(package).is_some_and(|p| {
                graph
                    .resolve_build(p, features.as_ref(), true)
                    .keys()
                    .any(|live| touched.contains(live))
            })
        });
        if hit {
            out.insert(id.to_owned(), Scope::Full);
        }
    }
    Ok((out, why))
}

/// The packages a scoped check runs over, from the observing test set (in
/// the full plan, every package with all its features).
pub(crate) fn scoped(
    id: &str,
    graph: &Graph,
    tests: &BTreeMap<String, Features>,
) -> BTreeMap<String, Features> {
    let lib = |name: &str| {
        graph
            .index(name)
            .and_then(|p| graph.packages.get(p))
            .is_some_and(|p| p.lib)
    };
    let selected: BTreeMap<String, Features> = tests
        .iter()
        .filter_map(|(name, features)| {
            let keep = match id {
                // Every service suite sits behind a store feature: with none
                // the suite would run zero tests. `store-doctests` selects the
                // same, so its build reuses the suites'.
                "service-tests" | "store-doctests" => {
                    STORES.contains(&name.as_str())
                        || (name.as_str() == "rig-service-tests"
                            && *features != Features::Default(BTreeSet::new()))
                }
                // Doctests run over the test run's packages and features, so
                // the cache it saves covers them. The stores' doctests run in
                // `store-doctests`, rig-derive's in `derive`.
                "tests" | "doctests" => {
                    return main_run(graph, name, features).map(|f| (name.clone(), f));
                }
                "docs" => lib(name) && name.as_str() != "rig-service-tests",
                _ => true,
            };
            keep.then(|| (name.clone(), features.clone()))
        })
        .collect();
    // `cargo test --doc` skips a package without a library, but fails when
    // no selected package has one.
    if id.ends_with("doctests") && !selected.keys().any(|name| lib(name)) {
        return BTreeMap::new();
    }
    selected
}

/// How the main test run (`tests`) runs `name`, selected with `features`:
/// without the features that bring in a store (no package's tests are gated
/// on one). `None` for a package another check runs or an example with no
/// tests.
fn main_run(graph: &Graph, name: &str, features: &Features) -> Option<Features> {
    let p = graph.index(name)?;
    let package = graph.packages.get(p)?;
    if OWN_CHECK.contains(&name) || STORES.contains(&name) || package.untested_example {
        return None;
    }
    Some(without_stores(graph, p, features))
}

/// Package `p`'s `features`, without the features that bring in a store.
fn without_stores(graph: &Graph, p: usize, features: &Features) -> Features {
    let store = |f: &str| {
        graph
            .resolve(p, &Features::Default(BTreeSet::from([f.to_owned()])), true)
            .keys()
            .any(|&q| STORES.contains(&graph.name(q)))
    };
    let requested: Vec<&str> = match features {
        Features::All => graph
            .packages
            .get(p)
            .into_iter()
            .flat_map(|package| package.feature_names())
            .collect(),
        Features::Default(extra) => extra.iter().map(String::as_str).collect(),
    };
    let kept: BTreeSet<String> = requested
        .iter()
        .filter(|f| !store(f))
        .map(|f| (*f).to_owned())
        .collect();
    match features {
        Features::All if kept.len() == requested.len() => Features::All,
        _ => Features::Default(kept),
    }
}

/// `--features` arguments selecting `features` of each package.
pub(crate) fn package_args(
    graph: &Graph,
    packages: &BTreeMap<String, Features>,
) -> Result<Vec<String>, Error> {
    let mut args = Vec::new();
    for (name, features) in packages {
        let package = graph
            .index(name)
            .and_then(|p| graph.packages.get(p))
            .ok_or_else(|| invalid(format!("the plan names unknown package {name}")))?;
        args.extend(["-p".to_owned(), name.clone()]);
        let list: Vec<String> = match features {
            Features::All => package.feature_names().map(str::to_owned).collect(),
            Features::Default(extra) => extra.iter().cloned().collect(),
        };
        for f in list {
            args.extend(["--features".to_owned(), format!("{name}/{f}")]);
        }
    }
    Ok(args)
}

/// The plan as the CI plan job's output: `{"check": "full" | "pkg pkg:* pkg:a,b"}`.
pub(crate) fn encode(plan: &BTreeMap<String, Scope>) -> String {
    let map: serde_json::Map<String, serde_json::Value> = plan
        .iter()
        .map(|(id, scope)| {
            let text = match scope {
                Scope::Full => "full".to_owned(),
                Scope::Packages(packages) => packages
                    .iter()
                    .map(|(name, features)| match features {
                        Features::All => format!("{name}:*"),
                        Features::Default(extra) if extra.is_empty() => name.clone(),
                        Features::Default(extra) => {
                            format!(
                                "{name}:{}",
                                extra.iter().cloned().collect::<Vec<_>>().join(",")
                            )
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
            };
            (id.clone(), serde_json::Value::String(text))
        })
        .collect();
    serde_json::Value::Object(map).to_string()
}

pub(crate) fn decode(text: &str) -> Result<BTreeMap<String, Scope>, Error> {
    let value: serde_json::Value = serde_json::from_str(text)?;
    let map = value
        .as_object()
        .ok_or_else(|| invalid("the plan is not a JSON object"))?;
    let mut plan = BTreeMap::new();
    for (id, scope) in map {
        let scope = scope
            .as_str()
            .ok_or_else(|| invalid(format!("the plan's scope for {id} is not a string")))?;
        let scope = if scope == "full" {
            Scope::Full
        } else {
            Scope::Packages(
                scope
                    .split_whitespace()
                    .map(|item| match item.split_once(':') {
                        None => (item.to_owned(), Features::Default(BTreeSet::new())),
                        Some((name, "*")) => (name.to_owned(), Features::All),
                        Some((name, list)) => (
                            name.to_owned(),
                            Features::Default(list.split(',').map(str::to_owned).collect()),
                        ),
                    })
                    .collect(),
            )
        };
        plan.insert(id.clone(), scope);
    }
    Ok(plan)
}
