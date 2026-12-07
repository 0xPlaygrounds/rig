//! `cargo xtask cassette …`: recording, cleanup and review tools for the
//! provider cassette corpus.
//!
//! Every command shares one attempt root with the recorder itself:
//! `RIG_CASSETTE_ATTEMPT_DIR`, else `cassette-attempts` under
//! `CARGO_TARGET_DIR` or `target/`, made absolute. It holds the attempt ledger
//! (`recordings.tsv`), failed recordings, fixtures kept from failed runs and the
//! created-resource ledger (`ledger.jsonl`).

mod acceptance;
pub(crate) mod bank;
mod goldens;
mod owner;
mod record;
mod scan;
mod shapes;
mod snapshots;
mod spend;

use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) const USAGE: &str = "\
  cassette owner <provider/scenario.yaml>...
                              print the tests that record each fixture
  cassette record [--cap N] [--pause SECS] [--dry-run] [--no-cleanup] <fixture>...
                              re-record fixtures by owning test, with an attempt
                              ledger and cap, then clean up created state
  cassette spend [--cap-per-wire USD] [--cap-total USD]
                              price every attempt in the ledger
  cassette scan [--base REF] [<fixture>...]
                              scan changed fixtures for credentials and account data
  cassette goldens [--test SUITE]...
                              regenerate effect goldens from replay
  cassette snapshots [--check] [--test SUITE]...
                              rewrite the request snapshots from replay, or
                              with --check fail when a request differs from one
  cassette acceptance [--check]
                              write the acceptance index, or with --check fail
                              when a request fact Rig sends has no live
                              recording or the index is stale
  cassette bank [--check]    write the reply bank, one real recorded reply per
                              provider, completion encoder, reply shape and
                              called tools, or with --check fail when it is stale
  cassette cleanup [ledger.jsonl]
                              delete provider state the ledger still holds";

/// The attempt root the recorder and these commands share, absolute so a
/// test process running in its crate directory resolves the same place.
pub(crate) fn attempt_root(root: &Path) -> PathBuf {
    let current = std::env::current_dir().unwrap_or_else(|_| root.to_path_buf());
    if let Some(dir) = std::env::var_os("RIG_CASSETTE_ATTEMPT_DIR") {
        return current.join(dir);
    }
    std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| root.join("target"), |dir| current.join(dir))
        .join("cassette-attempts")
}

/// `cargo nextest run` over the cassette package in `root` with the features
/// every cassette run builds, then `args`.
fn nextest(root: &Path, args: &[&str]) -> Command {
    let mut command = Command::new("cargo");
    command.current_dir(root).args([
        "nextest",
        "run",
        "--locked",
        "-p",
        "rig-cassette",
        "--features",
        "http,agent,bedrock",
    ]);
    command.args(args);
    command
}

/// A replay of `suites`, every suite when empty, with no retries that runs
/// to the end.
fn replay(root: &Path, suites: &[String]) -> Command {
    let mut command = nextest(root, &["--retries", "0", "--no-fail-fast"]);
    command.env("RIG_PROVIDER_TEST_MODE", "replay");
    if !suites.is_empty() {
        let filter = crate::support::suite_filter(suites);
        command.args(["--test", "integration", "-E", &filter]);
    }
    command
}

pub(crate) fn run(root: &Path, args: Vec<String>) -> Result<(), String> {
    let (command, rest) = args
        .split_first()
        .ok_or_else(|| format!("no cassette command given\n{USAGE}"))?;
    match command.as_str() {
        "owner" => owners(root, rest),
        "record" => record::run(root, rest),
        "spend" => spend::run(root, rest),
        "scan" => scan::run(root, rest),
        "goldens" => goldens::run(root, rest),
        "snapshots" => snapshots::run(root, rest),
        "acceptance" => acceptance::run(root, rest),
        "bank" => bank::run(root, rest),
        "cleanup" => cleanup(root, rest),
        other => Err(format!("unknown cassette command {other:?}\n{USAGE}")),
    }
}

fn owners(root: &Path, fixtures: &[String]) -> Result<(), String> {
    for fixture in fixtures {
        let (provider, scenario) = record::parse_fixture(fixture)
            .ok_or_else(|| format!("not a fixture path: {fixture}"))?;
        let found: Vec<String> = owner::owners(root, &provider, &scenario)?
            .iter()
            .map(|owner| format!("{owner:?}"))
            .collect();
        println!("{fixture}\t{}", found.join("\t"));
    }
    Ok(())
}

/// Run the recorder's cleanup pass over the created-resource ledger.
pub(crate) fn cleanup(root: &Path, args: &[String]) -> Result<(), String> {
    let attempts = attempt_root(root);
    let ledger = args
        .first()
        .map_or_else(|| attempts.join("ledger.jsonl"), PathBuf::from);
    let status = Command::new("cargo")
        .args([
            "run",
            "--quiet",
            "--locked",
            "-p",
            "rig-cassette",
            "--features",
            "http",
            "--example",
            "cassette_tool",
            "--",
            "cleanup",
        ])
        .arg(&ledger)
        .current_dir(root)
        .env("RIG_CASSETTE_ATTEMPT_DIR", &attempts)
        .status()
        .map_err(|error| format!("cargo run: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("cleanup left resources in {}", ledger.display()))
    }
}
