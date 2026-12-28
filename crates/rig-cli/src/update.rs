//! `rig update`: reinstalls this launcher with `cargo install`, from where
//! it was installed, into the directory it runs from, then builds the agent
//! with the new launcher. It says the exact command before it runs it, and
//! a failed install leaves this launcher as it was: cargo moves the new
//! binary in only once it is built. cargo runs in the checkout, or for
//! crates.io in the install root, not in the directory rig was started in,
//! whose `rust-toolchain.toml` may pin a toolchain too old for rig
//! ([`install_command`]).
//!
//! `rig update main` and `rig update rc` first get that version of rig
//! ([`Channel`]): a launcher from a checkout moves the checkout to it, which
//! is refused when that would lose something; one from crates.io installs a
//! candidate from there, and `main` from a checkout kept in `RIG_HOME/source`.
//!
//! A launcher whose own file was replaced while its agent ran, by `rig
//! update` or by hand, starts the new file on the agent's next reload, so
//! the session goes on with a new launcher and agent ([`reexec`]), as the
//! reload would on this one: the new launcher gets this one's state and
//! secrets ([`Launch::reexec`]). `/update` in the agent runs `rig update`,
//! then reloads.

use rig_harness_protocol::fs;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use rig_harness_protocol::launch::{Launch, Purpose};
use rig_harness_protocol::{UPDATE_SAYS, shell_word};

use super::project::RigSource;

/// The crate `cargo install` installs the launcher from, also over a launcher
/// an older `rig-cli` installed: `--force` hands its `rig` binary to this one.
const PACKAGE: &str = "rig";

/// Where `main` and the releases' tags are.
const REPOSITORY: &str = env!("CARGO_PKG_REPOSITORY");

/// Which rig `rig update` installs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    /// The one it would without a word: crates.io's latest release, or the
    /// checkout as it is.
    Installed,
    /// The repository's `main` as it is now.
    Main,
    /// The newest release, candidates among them.
    Rc,
}

impl Channel {
    /// The channel the words after `rig update` name.
    pub fn named(words: &[&str]) -> Option<Self> {
        match words {
            [] => Some(Self::Installed),
            ["main"] => Some(Self::Main),
            ["rc"] => Some(Self::Rc),
            _ => None,
        }
    }
}

/// Runs `rig update`. Refuses, in a line that starts as each of its own
/// does, when this launcher is not in a `bin` directory, as `cargo install`
/// puts it, or the rig source cannot be told.
pub fn update(launch: &Launch, channel: Channel) -> ExitCode {
    let install = (|| -> Result<Command, Box<dyn Error>> {
        // The checkout without the `..` of its compile-time path, as shown.
        let source = match RigSource::detect(launch.source.as_deref())? {
            RigSource::Local(checkout) => RigSource::Local(fs::canonicalize(checkout)?),
            RigSource::Registry => RigSource::Registry,
        };
        let root = install_root(&launch.launcher)?;
        let (source, version) = get(launch, source, channel, REPOSITORY)?;
        let mut install = install_command(launch, &source, &root);
        if let Some(version) = version {
            install.arg("--version").arg(version);
        }
        Ok(install)
    })();
    match install {
        Ok(install) => install_and_build(launch, install),
        Err(failure) => {
            eprintln!("{UPDATE_SAYS}{failure}");
            ExitCode::FAILURE
        }
    }
}

/// Gets `channel`'s rig from `repository`: where to install it from, and
/// for crates.io which version, if not the latest.
fn get(
    launch: &Launch,
    source: RigSource,
    channel: Channel,
    repository: &str,
) -> Result<(RigSource, Option<String>), Box<dyn Error>> {
    let (checkout, wanted, kept) = match (channel, source) {
        (Channel::Installed, source) => return Ok((source, None)),
        (Channel::Rc, source) => {
            let root = launch.home();
            let listed = git(
                launch,
                root.root(),
                &["ls-remote", "--tags", "--refs", repository],
            )?;
            let tags = listed.lines().filter_map(|line| line.rsplit('/').next());
            let newest = tags
                .max_by_key(|tag| version(tag))
                .filter(|tag| version(tag).is_some());
            let tag = newest.ok_or("the repository has no release")?;
            let RigSource::Local(checkout) = source else {
                let version = tag.trim_start_matches('v').to_owned();
                return Ok((RigSource::Registry, Some(version)));
            };
            let tag = format!("refs/tags/{tag}");
            (checkout, tag.clone(), tag)
        }
        (Channel::Main, source) => {
            let checkout = match source {
                RigSource::Local(checkout) => checkout,
                RigSource::Registry => launch.home().root().join("source"),
            };
            (
                checkout,
                "refs/heads/main".to_owned(),
                "refs/rig/main".to_owned(),
            )
        }
    };
    eprintln!(
        "{UPDATE_SAYS}getting {} into {}",
        wanted.rsplit('/').next().unwrap_or_default(),
        checkout.display()
    );
    // Kept under a name, so the next move finds that it loses nothing.
    let from = format!("+{wanted}:{kept}");
    let mut fetch = vec!["fetch", "--quiet", "--no-tags", repository, &from];
    if !checkout.join(".git").exists() {
        fs::create_dir_all(&checkout)?;
        git(launch, &checkout, &["init", "--quiet"])?;
    }
    // Empty as just made, or since its first fetch failed.
    if git(launch, &checkout, &["for-each-ref", "--count=1"])?.is_empty() {
        // Nobody asked for the history of a checkout made here.
        fetch.insert(1, "--depth=1");
    } else {
        movable(launch, &checkout)?;
    }
    git(launch, &checkout, &fetch)?;
    git(
        launch,
        &checkout,
        &["checkout", "--quiet", "--detach", &kept],
    )?;
    let at = git(launch, &checkout, &["log", "-1", "--format=%h %s"])?;
    eprintln!("{UPDATE_SAYS}at {}", at.trim());
    Ok((RigSource::Local(checkout), None))
}

/// A release's tag as its place among them: a candidate is before its
/// release. None for any other tag.
fn version(tag: &str) -> Option<[u64; 4]> {
    let (release, candidate) = match tag.strip_prefix('v')?.split_once("-rc.") {
        Some((release, candidate)) => (release, candidate.parse().ok()?),
        None => (tag.strip_prefix('v')?, u64::MAX),
    };
    let mut parts = release.split('.').map(|part| part.parse().ok());
    let [major, minor, patch] = [parts.next()??, parts.next()??, parts.next()??];
    parts
        .next()
        .is_none()
        .then_some([major, minor, patch, candidate])
}

/// Refuses to move `checkout` when changes in it, or commits no branch or
/// tag has, would be lost or in the way.
fn movable(launch: &Launch, checkout: &Path) -> Result<(), Box<dyn Error>> {
    let changed = ["status", "--porcelain", "--untracked-files=no"];
    let left = if !git(launch, checkout, &changed)?.trim().is_empty() {
        "changes that are not committed"
    } else if git(
        launch,
        checkout,
        &["for-each-ref", "--count=1", "--contains", "HEAD"],
    )?
    .trim()
    .is_empty()
    {
        "commits that no branch has"
    } else {
        return Ok(());
    };
    Err(format!(
        "{} has {left}, so it is left as it is, and so is this rig",
        checkout.display()
    )
    .into())
}

/// What `git` with `args` writes, run in `dir`.
fn git(launch: &Launch, dir: &Path, args: &[&str]) -> Result<String, Box<dyn Error>> {
    let mut command = launch.build_child(Purpose::Git(dir));
    command.args(args).stderr(Stdio::inherit());
    let shown = shell_words(&command);
    let done = command
        .output()
        .map_err(|failure| format!("could not run git: {failure}; this rig is unchanged"))?;
    if !done.status.success() {
        return Err(format!("`{shown}` failed ({}); this rig is unchanged", done.status).into());
    }
    Ok(String::from_utf8_lossy(&done.stdout).into_owned())
}

/// The directory `cargo install --root` takes for the launcher at
/// `launcher`: the one above its `bin` directory.
fn install_root(launcher: &Path) -> Result<PathBuf, Box<dyn Error>> {
    launcher
        .parent()
        .filter(|bin| bin.file_name().is_some_and(|name| name == "bin"))
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| {
            format!(
                "it replaces a rig that `cargo install` put in a `bin` directory; this one \
                 is {}, so it is left as it is. Install rig with `cargo install` to update \
                 it this way, or rebuild it the way you built it",
                launcher.display()
            )
            .into()
        })
}

/// The `cargo install` that replaces the launcher in `root` from `source`:
/// crates.io's latest `rig`, or the checkout as it is now, whose new
/// commits are the user's to fetch unless a [`Channel`] is named. Both build with the lock rig was
/// tested with: the checkout's, or the one published in the package.
/// rustup picks the toolchain of the directory cargo starts in, so it
/// starts in the checkout, whose own `rust-toolchain.toml` builds rig, or
/// for crates.io in `root`, which the launcher's own `bin` directory is
/// in, not in the directory rig was started in.
pub fn install_command(launch: &Launch, source: &RigSource, root: &Path) -> Command {
    let checkout = match source {
        RigSource::Registry => None,
        RigSource::Local(path) => Some(path.as_path()),
    };
    let mut command = launch.build_child(Purpose::Install(checkout.unwrap_or(root)));
    command.args(["install", "--force", "--locked"]);
    match checkout {
        Some(path) => command.arg("--path").arg(path),
        None => command.arg(PACKAGE),
    };
    command.arg("--root").arg(root);
    command
}

/// Runs `install`, then the new launcher's `rig build`
/// ([`Purpose::Rebuild`]); their output goes to stderr, where the agent's
/// `/update` reads it, and neither gets a secret. Says each step first.
/// `ExitCode::FAILURE` when either fails.
fn install_and_build(launch: &Launch, mut install: Command) -> ExitCode {
    let shown = shell_words(&install);
    eprintln!("{UPDATE_SAYS}running {shown}");
    let failed = |message: std::fmt::Arguments<'_>| {
        eprintln!("{UPDATE_SAYS}{message}");
        ExitCode::FAILURE
    };
    match install.status() {
        Ok(status) if status.success() => {}
        Ok(status) => {
            return failed(format_args!(
                "`{shown}` failed ({status}); this rig is unchanged. Fix what \
                 cargo says above and run `rig update` again."
            ));
        }
        Err(failure) => {
            return failed(format_args!(
                "could not run cargo: {failure}; this rig is unchanged. Put \
                 cargo on PATH and run `rig update` again."
            ));
        }
    }
    eprintln!(
        "{UPDATE_SAYS}installed. Building the agent with the new rig (`rig build`); after a \
         change this takes 2-3 minutes."
    );
    match launch.build_child(Purpose::Rebuild).status() {
        Ok(status) if status.success() => {
            eprintln!("{UPDATE_SAYS}done.");
            ExitCode::SUCCESS
        }
        Ok(status) => failed(format_args!(
            "rig is updated, but building the agent failed ({status}); \
                 `rig build` tries again, and the next start or /reload runs the new rig."
        )),
        Err(failure) => failed(format_args!(
            "rig is updated, but could not run `rig build`: {failure}; the \
                 next start or /reload runs the new rig."
        )),
    }
}

/// `command` as POSIX shell words ([`shell_word`]), after a `cd` to the
/// directory it runs in, so a user who copies it runs the same thing.
fn shell_words(command: &Command) -> String {
    let words = std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|word| shell_word(&word.to_string_lossy()))
        .collect::<Vec<_>>()
        .join(" ");
    match command.get_current_dir() {
        Some(directory) => format!("cd {} && {words}", shell_word(&directory.to_string_lossy())),
        None => words,
    }
}

/// Starts the launcher at `next`'s path in this one's place, carrying on
/// as `next` says ([`Launch::reexec`]), or on other systems as a child
/// whose exit code it returns. Returns only on failure on unix.
pub fn reexec(next: &Launch) -> Result<ExitCode, Box<dyn Error>> {
    eprintln!("rig was updated; restarting on the new launcher.");
    let mut command = next.reexec();
    #[cfg(unix)]
    {
        let failure = std::os::unix::process::CommandExt::exec(&mut command);
        Err(format!("could not start the new rig: {failure}").into())
    }
    #[cfg(not(unix))]
    {
        let status = command.status()?;
        let code = status.code().and_then(|code| u8::try_from(code).ok());
        Ok(code.map_or(ExitCode::FAILURE, ExitCode::from))
    }
}

#[cfg(all(test, unix))]
mod tests;
