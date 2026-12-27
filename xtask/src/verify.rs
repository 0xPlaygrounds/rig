//! Verification: one list of check definitions (`checks.rs`), grouped into
//! CI jobs, and one planner (`plan.rs`) that selects from them by what a
//! change touches. CI's plan job prints the plan and each CI job runs its
//! group's selected checks; `--affected` runs the same plan locally. Every
//! selected check executes; nothing is reused or certified across runs.
mod checks;
mod execute;
mod extras;
mod graph;
pub(crate) mod guards;
mod plan;
mod preflight;
mod selection;
#[cfg(test)]
mod tests;
mod typed_errors;
use crate::support::output;
use serde_json::Value;
use std::{collections::BTreeMap, path::Path, process::Command};

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}
impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}
fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}
pub(crate) use checks::EACH_FEATURE;
use checks::{Check, Step};

/// The jobs only CI runs: the Docker suites and the macOS runner.
const CI_ONLY: [&str; 2] = ["services", "macos"];

#[derive(Clone, Debug, PartialEq, Eq)]
enum Mode {
    /// Print the plan for CI: `plan=<json>`, `jobs=<json>` and `shards=<json>`.
    Plan,
    /// Run the checks of one CI job that the plan in `RIG_CI_PLAN` selects.
    Job(String),
    /// Run every check the diff selects, but the CI-only jobs.
    Affected,
    Full,
    Check(String),
}
#[derive(Debug)]
struct Options {
    mode: Mode,
    base: Option<String>,
    full: bool,
    dry_run: bool,
}
impl Options {
    fn parse(args: Vec<String>) -> Result<Self, Error> {
        let mut mode = None;
        let mut base = None;
        let mut full = false;
        let mut dry_run = false;
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            let next = match arg.as_str() {
                "--plan" => Some(Mode::Plan),
                "--affected" => Some(Mode::Affected),
                "--full" if mode == Some(Mode::Plan) => {
                    full = true;
                    None
                }
                "--full" => Some(Mode::Full),
                "--job" | "--check" => {
                    let id = args
                        .next()
                        .ok_or_else(|| invalid(format!("{arg} requires an ID")))?;
                    Some(if arg == "--job" {
                        Mode::Job(id)
                    } else {
                        Mode::Check(id)
                    })
                }
                "--base" => {
                    base = Some(
                        args.next()
                            .ok_or_else(|| invalid("--base requires a revision"))?,
                    );
                    None
                }
                "--dry-run" => {
                    dry_run = true;
                    None
                }
                _ => return Err(invalid(format!("unknown verify option {arg}"))),
            };
            if let Some(next) = next {
                if mode.is_some() {
                    return Err(invalid(
                        "select exactly one of --plan, --job ID, --affected, --full, --check ID",
                    ));
                }
                mode = Some(next);
            }
        }
        let mode = mode.ok_or_else(|| {
            invalid(
                "verify requires --plan (--base REF | --full), --job ID, --affected --base REF, \
                 --full or --check ID",
            )
        })?;
        let needs_base = matches!(mode, Mode::Affected) || (mode == Mode::Plan && !full);
        if needs_base && base.is_none() {
            return Err(invalid(
                "--affected and --plan require --base REF (for example origin/main); no implicit \
                 main",
            ));
        }
        Ok(Self {
            mode,
            base,
            full,
            dry_run,
        })
    }
}

pub(crate) fn run(root: &Path, args: Vec<String>) -> Result<(), Error> {
    let opts = Options::parse(args)?;
    let all = checks::all();
    let metadata = output(
        root,
        "cargo",
        &["metadata", "--locked", "--no-deps", "--format-version", "1"],
    );
    if let Some(plan) = metadata_fallback(root, &opts, &all, &metadata)? {
        return print_plan(&plan, opts.full);
    }
    let metadata: Value = serde_json::from_str(&metadata?)?;
    let graph = graph::Graph::from_metadata(&metadata)?;
    let (selected, keep_going) = match &opts.mode {
        Mode::Plan => {
            let (plan, why) = if opts.full {
                (plan::full(&all), vec!["full plan".to_owned()])
            } else {
                diff_plan(root, &graph, &all, &opts)?
            };
            for line in why {
                eprintln!("{line}");
            }
            return print_plan(&plan, opts.full);
        }
        Mode::Job(job) => {
            let text = std::env::var("RIG_CI_PLAN")
                .map_err(|_| invalid("--job reads the plan from RIG_CI_PLAN, which is unset"))?;
            let plan = plan::decode(&text)?;
            let mut checks = resolve(root, &graph, &all, &plan, |id| checks::job(id) == job)?;
            let shard = std::env::var("RIG_CI_SHARD").ok();
            partition(&mut checks, shard.as_deref(), plan::Shards::of(&plan))?;
            if checks.is_empty() {
                return Err(invalid(format!("the plan selects no check of job {job}")));
            }
            (checks, true)
        }
        Mode::Affected => {
            let (plan, why) = diff_plan(root, &graph, &all, &opts)?;
            for line in why {
                println!("{line}");
            }
            let checks = resolve(root, &graph, &all, &plan, |id| {
                !CI_ONLY.contains(&checks::job(id))
            })?;
            (checks, false)
        }
        Mode::Full => (
            resolve(root, &graph, &all, &plan::full(&all), |_| true)?,
            false,
        ),
        Mode::Check(id) => {
            if !all.iter().any(|c| c.id == *id) {
                return Err(invalid(format!("missing required check {id}")));
            }
            let plan = BTreeMap::from([(id.clone(), plan::Scope::Full)]);
            (resolve(root, &graph, &all, &plan, |c| c == id)?, false)
        }
    };
    for check in &selected {
        println!("SELECT {}", check.id);
        for step in &check.steps {
            println!("  {} {} {:?}", step.program, step.args.join(" "), step.env);
        }
    }
    if opts.dry_run {
        println!("Dry run only; nothing executed.");
        return Ok(());
    }
    execute::run(root, &metadata, &selected, keep_going)
}

/// The full plan when planning a diff that changed the root `Cargo.toml` and
/// `cargo metadata` failed: Cargo can reject an edited manifest before the
/// planner can compare it.
fn metadata_fallback(
    root: &Path,
    opts: &Options,
    all: &[Check],
    metadata: &Result<String, String>,
) -> Result<Option<BTreeMap<String, plan::Scope>>, Error> {
    let Err(error) = metadata else {
        return Ok(None);
    };
    if opts.mode != Mode::Plan || !selection::changes(root, opts)?.1.contains("Cargo.toml") {
        return Ok(None);
    }
    eprintln!("Cargo.toml: cargo metadata failed: {error}; every check in full");
    Ok(Some(plan::full(all)))
}

fn print_plan(plan: &BTreeMap<String, plan::Scope>, full: bool) -> Result<(), Error> {
    let mut jobs: Vec<&str> = plan.keys().map(|id| checks::job(id)).collect();
    if !full {
        jobs.push("release-docs");
    }
    jobs.sort_unstable();
    jobs.dedup();
    println!("plan={}", plan::encode(plan));
    println!("jobs={}", serde_json::to_string(&jobs)?);
    println!(
        "shards={}",
        serde_json::to_string(plan::Shards::of(plan).names())?
    );
    Ok(())
}

/// Runs only shard `K/N` (CI's `RIG_CI_SHARD`) of the main test run's tests
/// when the plan splits it. A shard the plan does not list is an error, so a
/// leg cannot disagree with the plan about the split. A shard may get no
/// tests; the run's `--no-tests warn` allows it.
fn partition(checks: &mut [Check], shard: Option<&str>, shards: plan::Shards) -> Result<(), Error> {
    let Some(shard) = shard else {
        return Ok(());
    };
    if !shards.names().contains(&shard) {
        return Err(invalid(format!(
            "RIG_CI_SHARD {shard} is not one of the plan's shards {:?}",
            shards.names()
        )));
    }
    if shards == plan::Shards::One {
        return Ok(());
    }
    for step in checks
        .iter_mut()
        .filter(|c| c.id == "tests")
        .flat_map(|c| &mut c.steps)
    {
        step.args
            .extend(["--partition".to_owned(), format!("hash:{shard}")]);
    }
    Ok(())
}

/// The plan for the diff against `--base`.
fn diff_plan(
    root: &Path,
    graph: &graph::Graph,
    all: &[Check],
    opts: &Options,
) -> Result<(BTreeMap<String, plan::Scope>, Vec<String>), Error> {
    let (revision, paths) = selection::changes(root, opts)?;
    let files: Vec<String> = execute::tracked_inputs(root)?;
    plan::plan(root, graph, all, &files, &paths, |path| {
        let base = output(root, "git", &["show", &format!("{revision}:{path}")])
            .map_err(|_| invalid(format!("cannot read base {path}")))?;
        let current = std::fs::read_to_string(root.join(path))
            .map_err(|error| invalid(format!("cannot read working tree {path}: {error}")))?;
        Ok((base, current))
    })
}

/// The packages the test and doctest checks run in full: the workspace,
/// every package with all its features, split by [`plan::scoped`]'s rule.
fn full_scope(graph: &graph::Graph, id: &str) -> Option<plan::Scope> {
    let every = graph
        .packages
        .iter()
        .map(|p| (p.name.clone(), graph::Features::All))
        .collect();
    ["tests", "service-tests", "doctests", "store-doctests"]
        .contains(&id)
        .then(|| plan::Scope::Packages(plan::scoped(id, graph, &every)))
}

/// The checks of `plan` that `keep` admits, in definition order, with the
/// package-scoped ones' steps narrowed to their scope.
fn resolve(
    root: &Path,
    graph: &graph::Graph,
    all: &[Check],
    plan: &BTreeMap<String, plan::Scope>,
    keep: impl Fn(&str) -> bool,
) -> Result<Vec<Check>, Error> {
    let plugins = root.join("plugins");
    let harness_packages: Vec<_> = checks::HARNESS_PACKAGES
        .iter()
        .copied()
        .chain(
            graph
                .packages
                .iter()
                .filter(|p| p.dir.starts_with(&plugins))
                .map(|p| p.name.as_str()),
        )
        .collect();
    let mut out = Vec::new();
    for check in all.iter().filter(|c| keep(&c.id)) {
        let Some(scope) = plan.get(&check.id) else {
            println!("SKIP {}: not selected by the plan", check.id);
            continue;
        };
        if check.id == "clippy" && harness_packages.len() == checks::HARNESS_PACKAGES.len() {
            return Err(invalid("no workspace packages found under plugins/"));
        }
        let mut check = check.clone();
        let scope = match scope {
            plan::Scope::Full => full_scope(graph, &check.id).unwrap_or(plan::Scope::Full),
            scoped => scoped.clone(),
        };
        if check.id == "clippy" && scope == plan::Scope::Full {
            check.steps = warmed_clippy_steps(graph, &harness_packages, &check.steps, None);
        } else if let plan::Scope::Packages(packages) = &scope {
            if check.id == "clippy" && is_broad_clippy(packages) {
                check.steps =
                    warmed_clippy_steps(graph, &harness_packages, &check.steps, Some(packages));
            } else {
                let args = plan::package_args(graph, packages)?;
                let names: Vec<&str> = packages.keys().map(String::as_str).collect();
                check.steps = checks::scoped(&check.id, &args, &names);
                if check.id == "clippy" {
                    let harness: Vec<_> = names
                        .into_iter()
                        .filter(|name| in_harness(&harness_packages, name))
                        .collect();
                    if !harness.is_empty() {
                        check
                            .steps
                            .push(harness_clippy(graph, &harness, "--no-default-features"));
                    }
                }
            }
            check.reason = format!("{} packages", packages.len());
        }
        out.push(check);
    }
    for id in plan.keys() {
        if !all.iter().any(|c| c.id == *id) {
            return Err(invalid(format!("the plan names unknown check {id}")));
        }
    }
    Ok(out)
}

/// Whether a package-scoped `clippy` selection covers the core default-member
/// graph that `cd.yaml` warms in `clippy`'s cache.
fn is_broad_clippy(packages: &BTreeMap<String, graph::Features>) -> bool {
    packages.get("rig") == Some(&graph::Features::All)
        || [
            "rig-core",
            "rig-http",
            "rig-reqwest",
            "rig-agent",
            "rig-cassette",
        ]
        .iter()
        .any(|name| packages.contains_key(*name))
}

fn in_harness(packages: &[&str], name: &str) -> bool {
    packages.contains(&name) || name.starts_with(checks::CORPUS_PACKAGES.trim_end_matches('*'))
}

/// Enable every module of each selected plugin bundle without enabling
/// unrelated features such as `rig-basics/tui` on the headless pass.
fn harness_clippy(graph: &graph::Graph, packages: &[&str], mode: &str) -> Step {
    let mut step = Step::new("cargo", &["clippy", "--locked", mode]);
    for &name in packages {
        step.args.extend(["-p", name].map(str::to_owned));
        if checks::EACH_FEATURE
            .iter()
            .any(|&(package, _)| package == name)
            && let Some(p) = graph.packages.iter().find(|p| p.name == name)
        {
            for feature in p.feature_names() {
                step.args
                    .extend(["--features".into(), format!("{name}/{feature}")]);
            }
        }
    }
    step.args
        .extend(["--", "-D", "warnings"].map(str::to_owned));
    step
}

/// The exact `clippy` invocations warmed on `main` (`Scope::Full`), filtered to
/// the warmed groups that intersect `selected` when scoping a broad PR. Keeping
/// each group's feature unification intact avoids rebuilding cached external
/// crates.
fn warmed_clippy_steps(
    graph: &graph::Graph,
    harness_packages: &[&str],
    default_steps: &[Step],
    selected: Option<&BTreeMap<String, graph::Features>>,
) -> Vec<Step> {
    let mut steps = default_steps.to_vec();
    if selected.is_none_or(|packages| {
        packages
            .keys()
            .any(|name| in_harness(harness_packages, name))
    }) {
        let mut harness = harness_packages.to_vec();
        harness.push(checks::CORPUS_PACKAGES);
        for mode in ["--all-targets", "--no-default-features"] {
            steps.push(harness_clippy(graph, &harness, mode));
        }
    }
    let include_examples = selected.is_none_or(|packages| {
        graph
            .packages
            .iter()
            .any(|p| p.untested_example && !p.default_member && packages.contains_key(&p.name))
    });
    if include_examples {
        // The examples with no tests, which the test run leaves out, and
        // which are not default members, compile and lint here.
        let mut args = vec!["clippy", "--locked", "--all-features", "--all-targets"];
        for p in graph
            .packages
            .iter()
            .filter(|p| p.untested_example && !p.default_member)
        {
            args.extend(["-p", p.name.as_str()]);
        }
        args.extend(["--", "-D", "warnings"]);
        steps.push(Step::new("cargo", &args));
    }
    steps
}
