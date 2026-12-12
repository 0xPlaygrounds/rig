//! Sets `RIG_COMMIT`, the short commit when the launcher is built in a rig
//! checkout (else empty), `RIG_LONG_VERSION`: the package version with
//! that commit, as `0.46.0 (b1321662b)`, and `RIG_CHECKOUT`: the checkout
//! root when built in one (else empty, or when `RIG_RELEASE=1`). A
//! crates.io package or release binary gets the version alone.

#![allow(
    clippy::disallowed_methods,
    reason = "it runs git while cargo builds the launcher, which starts no process yet"
)]

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    // `crates/rig-cli` is two folders below the checkout's root.
    let checkout = manifest.join("../..");
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(&checkout)
            .args(args)
            .output()
            .ok()?;
        let text = String::from_utf8(output.stdout).ok()?;
        output.status.success().then(|| text.trim().to_owned())
    };
    // Only a rig checkout's own repository counts, not one the package was
    // unpacked inside, such as a home directory under git.
    let root = git(&["rev-parse", "--show-toplevel"]).map(PathBuf::from);
    let own = checkout.join("crates/rig-harness/Cargo.toml").is_file()
        && root.is_some_and(|root| root.canonicalize().ok() == checkout.canonicalize().ok());
    let release = std::env::var_os("RIG_RELEASE").is_some_and(|value| value == "1");
    let commit = (!release && own)
        .then(|| git(&["rev-parse", "--short=9", "HEAD"]))
        .flatten();
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=RIG_RELEASE");
    if commit.is_some() {
        // HEAD names the branch, or the commit when detached. A commit on a
        // branch rewrites its loose ref file, or creates one under
        // `refs/heads` when the branch was packed; a reftable repository
        // writes new tables under `reftable` instead. `--git-path` finds each
        // for a worktree too. Only paths that exist are watched: a missing
        // one would rerun this script on every build.
        let path = |file: &str| {
            let path = git(&["rev-parse", "--git-path", file]).map(|path| checkout.join(path));
            path.filter(|path| path.exists())
        };
        let branch = git(&["rev-parse", "--symbolic-full-name", "HEAD"])
            .filter(|branch| branch.starts_with("refs/"))
            .and_then(|branch| path(&branch))
            .filter(|branch| branch.is_file());
        let watched = [
            path("HEAD"),
            branch.or_else(|| path("refs/heads")),
            path("reftable"),
        ];
        for path in watched.into_iter().flatten() {
            println!("cargo::rerun-if-changed={}", path.display());
        }
    }
    let long = match &commit {
        Some(commit) => format!("{version} ({commit})"),
        None => version,
    };
    let checkout_env = if release {
        String::new()
    } else {
        checkout.display().to_string()
    };
    println!("cargo::rustc-env=RIG_COMMIT={}", commit.unwrap_or_default());
    println!("cargo::rustc-env=RIG_LONG_VERSION={long}");
    println!("cargo::rustc-env=RIG_CHECKOUT={checkout_env}");
}
