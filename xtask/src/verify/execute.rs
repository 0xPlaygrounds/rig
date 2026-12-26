//! Serial execution of the selected checks with live output. A failed step
//! stops the run; nothing records success anywhere.
use super::*;
use std::{fs, time::Instant};

/// The paths a `git … -z` command prints, NUL-separated.
pub(super) fn git_paths(root: &Path, args: &[&str]) -> Result<Vec<String>, Error> {
    Ok(output(root, "git", args)?
        .split('\0')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect())
}
pub(super) fn tracked_inputs(root: &Path) -> Result<Vec<String>, Error> {
    git_paths(root, &["ls-files", "-z"])
}
pub(super) fn untracked_inputs(root: &Path) -> Result<Vec<String>, Error> {
    git_paths(root, &["ls-files", "--others", "--exclude-standard", "-z"])
}

/// The command for one step. Verification is always replay, matches request
/// bodies by shape, checks the request snapshots and never rewrites them, and CLI or environment retry
/// overrides must not defeat the no-retry contract of the guards profile.
/// Model downloads go under the target directory.
pub(super) fn command(root: &Path, step: &Step, target: &Path) -> Command {
    let mut cmd = Command::new(&step.program);
    let cache = target.join("verify/fastembed-cache");
    cmd.args(&step.args)
        .current_dir(root)
        .envs(&step.env)
        .env("RIG_PROVIDER_TEST_MODE", "replay")
        .env("RIG_CASSETTE_SNAPSHOTS", "check")
        .env("RIG_CASSETTE_MATCHING", "shape")
        .env("FASTEMBED_CACHE_DIR", &cache)
        .env("HF_HOME", &cache)
        .env_remove("RIG_REGENERATE_GOLDEN")
        .env_remove("NEXTEST_RETRIES");
    cmd
}
fn internal(root: &Path, target: &Path, step: &Step) -> Result<(), Error> {
    match step.program.as_str() {
        "@bevy-sources" => {
            let metadata = output(
                root,
                "cargo",
                &["metadata", "--locked", "--format-version", "1"],
            )?;
            crate::bevy::check(&serde_json::from_str(&metadata)?)
                .map_err(|error| invalid(error.to_string()))
        }
        "@catalog" => crate::catalog::check(root).map_err(invalid),
        "@layout" => crate::test_layout::check(root).map_err(invalid),
        "@packaging" => crate::packaging::check(root).map_err(invalid),
        "@wires" => crate::wires::check(root).map_err(invalid),
        "@options-guards" => super::guards::check(root).map_err(invalid),
        "@driver-adoption" => crate::driver_adoption::check(root).map_err(invalid),
        "@random-ids" => crate::random_ids::check(root).map_err(invalid),
        "@stage-order" => crate::stage_order::check(root).map_err(invalid),
        "@copy" => match step.args.as_slice() {
            [from, to] => fs::copy(root.join(from), root.join(to))
                .map(|_| ())
                .map_err(|error| invalid(format!("copy {from} to {to}: {error}"))),
            _ => Err(invalid("@copy takes a source and a destination")),
        },
        "@fixture-paths" => {
            // `cargo test` runs from the crate root and nextest from the
            // workspace root, so a CWD-relative fixture path passes under one
            // and fails under the other. Doc comments are exempt.
            for path in tracked_inputs(root)?
                .into_iter()
                .chain(untracked_inputs(root)?)
                .filter(|p| {
                    p.starts_with("crates/")
                        && p.ends_with(".rs")
                        && (p.contains("/src/") || p.contains("/tests/"))
                })
            {
                let Ok(text) = fs::read_to_string(root.join(&path)) else {
                    continue;
                };
                for line in text.lines().filter(|l| {
                    !l.trim_start().starts_with("///") && !l.trim_start().starts_with("//!")
                }) {
                    if line.contains("\"tests/data") || line.contains("\"./tests/data") {
                        return Err(invalid(format!(
                            "CWD-relative fixture path in {path}; anchor it to CARGO_MANIFEST_DIR"
                        )));
                    }
                }
            }
            Ok(())
        }
        "@ecs-boundary" => {
            // rig-ecs is a library runtime: with every feature on, nothing
            // in its normal dependency tree is a view, the `rig` facade,
            // the launcher protocol, the app or an HTTP stack, and it
            // touches no files: stores are the app's.
            const FORBIDDEN: [&str; 9] = [
                "rig",
                "rig-harness-protocol",
                "rig-harness",
                "rig-tools",
                "rig-reqwest",
                "reqwest",
                "ratatui",
                "crossterm",
                "ignore",
            ];
            let tree = output(
                root,
                "cargo",
                &[
                    "tree",
                    "--locked",
                    "-p",
                    "rig-ecs",
                    "--all-features",
                    "-e",
                    "normal",
                    "--prefix",
                    "none",
                    "--format",
                    "{p}",
                ],
            )?;
            if let Some(name) = tree
                .lines()
                .filter_map(|line| line.split_whitespace().next())
                .find(|name| FORBIDDEN.contains(name))
            {
                return Err(invalid(format!(
                    "rig-ecs depends on `{name}`; the runtime must not depend on a view, the \
                     `rig` facade, the app or an HTTP stack"
                )));
            }
            for path in tracked_inputs(root)?
                .into_iter()
                .chain(untracked_inputs(root)?)
                .filter(|p| p.starts_with("crates/rig-ecs/src/") && p.ends_with(".rs"))
            {
                let Ok(text) = fs::read_to_string(root.join(&path)) else {
                    continue;
                };
                for (number, line) in text.lines().enumerate() {
                    let code = line.split("//").next().unwrap_or_default();
                    if paths(code, "std::fs").next().is_some() {
                        return Err(invalid(format!(
                            "{path}:{}: rig-ecs names `std::fs`; the app's store touches files",
                            number + 1
                        )));
                    }
                }
            }
            Ok(())
        }
        "@redact-boundary" => {
            // Redaction is one plugin's: no kernel crate or front calls the
            // detection library itself. Its other callers redact what they
            // record or export of their own.
            const CALLERS: [&str; 4] = [
                "crates/rig-core/src/redact",
                "crates/rig-cassette/src/http/",
                "crates/rig-cassette/src/scrub.rs",
                "plugins/rig-basics/src/redact",
            ];
            let tested = |p: &str| {
                p.ends_with("tests.rs")
                    || ["/tests/", "/test_utils/", "/benches/", "/examples/"]
                        .iter()
                        .any(|dir| p.contains(dir))
            };
            for path in tracked_inputs(root)?
                .into_iter()
                .chain(untracked_inputs(root)?)
                .filter(|p| {
                    (p.starts_with("crates/") || p.starts_with("plugins/") || p.starts_with("src/"))
                        && p.ends_with(".rs")
                        && !tested(p)
                        && !CALLERS.iter().any(|caller| p.starts_with(caller))
                        && !matches!(
                            p.as_str(),
                            "plugins/rig-workflow/src/devlog/model.rs"
                                | "plugins/rig-workflow/src/linear/activity.rs"
                        )
                })
            {
                let Ok(text) = fs::read_to_string(root.join(&path)) else {
                    continue;
                };
                if let Some(number) = names_redact(&text) {
                    return Err(invalid(format!(
                        "{path}:{number}: names `rig_core::redact`; redaction is \
                         `rig_basics::redact::RedactPlugin`'s"
                    )));
                }
            }
            Ok(())
        }
        "@each-feature" => {
            let (package, sets) = step
                .args
                .split_first()
                .ok_or_else(|| invalid("each-feature package missing"))?;
            each_feature(root, target, package, sets)
        }
        "@native-only" => {
            // A native-only crate on wasm must fail with exactly its one
            // `compile_error!` sentence; an item outside the `not(wasm)` gate
            // leaks follow-on errors.
            let package = step
                .args
                .first()
                .ok_or_else(|| invalid("native-only package missing"))?;
            let expected = step
                .args
                .get(1)
                .ok_or_else(|| invalid("native-only diagnostic missing"))?;
            let mut cargo = Step::new(
                "cargo",
                &[
                    "check",
                    "--locked",
                    "--package",
                    package,
                    "--target",
                    "wasm32-unknown-unknown",
                ],
            )
            .env("CARGO_TERM_COLOR", "never");
            if let Some(feature) = step.args.get(2) {
                cargo
                    .args
                    .extend(["--features".to_owned(), feature.clone()]);
            }
            let result = command(root, &cargo, target).output()?;
            let stderr = String::from_utf8_lossy(&result.stderr);
            let count = stderr
                .lines()
                .filter(|l| {
                    (l.starts_with("error:") || l.starts_with("error["))
                        && !l.contains("could not compile")
                })
                .count();
            if result.status.success() || !stderr.contains(expected) || count != 1 {
                print!("{stderr}");
                return Err(invalid(format!(
                    "{package}: expected exactly one native-only diagnostic, got {count}"
                )));
            }
            Ok(())
        }
        _ => Err(invalid(format!(
            "unknown internal command {}",
            step.program
        ))),
    }
}
/// A successful build does not catch a sibling feature leaking a driver.
fn isolated_dependencies(root: &Path, package: &str, features: &str) -> Result<(), Error> {
    let owners: &[(&str, &[&str])] = match package {
        "rig-plugins" => &[
            ("rig-harness", &["fold", "watch", "inspect", "traffic"]),
            ("rig-tui", &["fold"]),
            ("rig-cassette", &["traffic"]),
            ("bevy_remote", &["inspect"]),
        ],
        "rig-workflow" => &[
            ("rig-harness", &["devlog", "linear"]),
            ("axum", &["linear"]),
            ("hmac", &["linear"]),
        ],
        "rig-mcp-client" => &[
            ("agent-client-protocol", &["acp"]),
            ("rig-basics", &["acp"]),
        ],
        "rig-stores" => &[
            ("mongodb", &["mongodb"]),
            ("neo4rs", &["neo4j"]),
            ("qdrant-client", &["qdrant"]),
            ("aws-sdk-s3vectors", &["s3vectors"]),
            ("scylla", &["scylladb"]),
            ("reqwest", &["helixdb", "milvus", "vectorize"]),
            ("rig-reqwest", &["milvus"]),
        ],
        _ => return Ok(()),
    };
    let mut args = vec![
        "tree",
        "--locked",
        "-p",
        package,
        "--no-default-features",
        "-e",
        "normal",
        "--prefix",
        "none",
    ];
    if !features.is_empty() {
        args.extend(["--features", features]);
    }
    let tree = output(root, "cargo", &args)?;
    for &(driver, allowed) in owners {
        if !features
            .split(',')
            .any(|feature| allowed.contains(&feature))
            && tree
                .lines()
                .any(|line| line.split_whitespace().next() == Some(driver))
        {
            return Err(invalid(format!(
                "{package} [{features}] must not enable {driver}"
            )));
        }
    }
    Ok(())
}

/// `cargo check` of `package`'s library and binaries with no feature, with
/// each of its features alone and with each of `sets`. Its test targets are
/// left out, so a dev-dependency cannot supply what a feature forgot.
/// Every one is tried before the failures are reported.
fn each_feature(root: &Path, target: &Path, package: &str, sets: &[String]) -> Result<(), Error> {
    let metadata: Value = serde_json::from_str(&output(
        root,
        "cargo",
        &["metadata", "--locked", "--no-deps", "--format-version", "1"],
    )?)?;
    let features = features_of(&metadata, package)?;
    let mut failed = Vec::new();
    for features in std::iter::once("").chain(features.iter().chain(sets).map(String::as_str)) {
        let mut args = vec!["check", "--locked", "-p", package, "--no-default-features"];
        if !features.is_empty() {
            args.extend(["--features", features]);
        }
        println!("STEP cargo {}", args.join(" "));
        let start = Instant::now();
        let passed = command(root, &Step::new("cargo", &args), target)
            .status()?
            .success();
        println!(
            "FEATURES {package} [{features}] {} {:.1}s",
            if passed { "ok" } else { "FAILED" },
            start.elapsed().as_secs_f64()
        );
        if !passed {
            failed.push(format!("[{features}]"));
        } else if let Err(error) = isolated_dependencies(root, package, features) {
            failed.push(error.to_string());
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(invalid(format!(
            "{package} does not build alone with: {}",
            failed.join(", ")
        )))
    }
}

/// The features `package` declares, but `default`. An unknown package, or
/// one with none, is an error: its check would prove nothing.
pub(super) fn features_of(metadata: &Value, package: &str) -> Result<Vec<String>, Error> {
    let features: Vec<String> = metadata["packages"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|p| p["name"] == package)
        .and_then(|p| p["features"].as_object())
        .into_iter()
        .flat_map(|features| features.keys())
        .filter(|feature| *feature != "default")
        .cloned()
        .collect();
    if features.is_empty() {
        return Err(invalid(format!("{package} declares no optional feature")));
    }
    Ok(features)
}
/// Run `plan` in order. A failed step stops the run, or with `keep_going`
/// (a CI job) ends only its check, and the run fails at the end naming each
/// failed check.
pub(super) fn run(
    root: &Path,
    metadata: &Value,
    plan: &[Check],
    keep_going: bool,
) -> Result<(), Error> {
    if plan.is_empty() {
        println!("No executable changes; no verification result claimed.");
        return Ok(());
    }
    let target = Path::new(
        metadata["target_directory"]
            .as_str()
            .ok_or_else(|| invalid("Cargo metadata missing target directory"))?,
    );
    preflight::run(root, plan)?;
    let start = Instant::now();
    let mut failed = Vec::new();
    for (index, check) in plan.iter().enumerate() {
        println!(
            "RUN {}/{} {} ({:.0}s elapsed)",
            index + 1,
            plan.len(),
            check.id,
            start.elapsed().as_secs_f64()
        );
        let check_start = Instant::now();
        let outcome = check.steps.iter().try_for_each(|step| {
            println!("STEP {} {}", step.program, step.args.join(" "));
            if step.program.starts_with('@') {
                internal(root, target, step)
            } else if command(root, step, target).status()?.success() {
                Ok(())
            } else {
                Err(invalid(format!(
                    "required check {} failed: {} {:?}",
                    check.id, step.program, step.args
                )))
            }
        });
        match outcome {
            Ok(()) => println!(
                "PASS {}: {:.1}s",
                check.id,
                check_start.elapsed().as_secs_f64()
            ),
            Err(error) if keep_going => {
                println!("FAIL {}: {error}", check.id);
                failed.push(check.id.clone());
            }
            Err(error) => {
                for remaining in plan.iter().skip(index + 1) {
                    println!("NOT RUN {}", remaining.id);
                }
                return Err(error);
            }
        }
    }
    if !failed.is_empty() {
        return Err(invalid(format!("failed checks: {}", failed.join(", "))));
    }
    println!(
        "All {} checks passed in {:.0}s. This does not certify independent review or remote CI.",
        plan.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The first line, counted from 1, of `text`, Rust source, that names
/// `rig_core::redact`: a path through it, or `redact` in a
/// `use rig_core::{…}` list, however rustfmt spreads and nests the list.
/// Comments are skipped.
pub(super) fn names_redact(text: &str) -> Option<usize> {
    // How deep in a `rig_core::{…}` list the line starts.
    let mut depth = 0_usize;
    for (number, line) in (1..).zip(text.lines()) {
        let code = line.split("//").next().unwrap_or_default();
        let opens = code.find("rig_core::{");
        let listed = (depth > 0 || opens.is_some())
            && paths(code, "redact")
                .any(|after| after.is_empty() || after.starts_with([',', '}', ' ']));
        // The plugin's own path, such as `rig_basics::redact::RedactSystems`, is not the library.
        let pathed = paths(code, "redact::").count() > code.matches("rig_basics::redact::").count();
        if listed || pathed || code.contains("rig_core::redact") {
            return Some(number);
        }
        let from = if depth > 0 { Some(0) } else { opens };
        for ch in from
            .and_then(|from| code.get(from..))
            .unwrap_or_default()
            .chars()
        {
            match ch {
                '{' => depth += 1,
                '}' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    None
}

/// What follows each `prefix` (such as `rig::`) in `code` that starts a
/// path, not the end of a longer name such as `my_rig::`.
fn paths<'a>(code: &'a str, prefix: &'a str) -> impl Iterator<Item = &'a str> {
    code.match_indices(prefix).filter_map(move |(at, _)| {
        let before = code.get(..at)?.chars().next_back();
        let starts = !before.is_some_and(|c| c.is_alphanumeric() || c == '_');
        code.get(at + prefix.len()..).filter(|_| starts)
    })
}
