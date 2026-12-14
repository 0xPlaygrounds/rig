//! `rig update`: reinstalls this launcher from GitHub releases (for a
//! prebuilt install), or with `cargo install`, from where it was installed,
//! into the directory it runs from, then builds the agent with the new
//! launcher. It prints what it runs first, and a failed install leaves this
//! launcher as it was. For Cargo builds, cargo runs in the checkout or in the
//! install root, not in the directory rig was started in, whose
//! `rust-toolchain.toml` may pin a toolchain too old for rig
//! ([`install_command`]).
//!
//! A launcher whose own file was replaced while its agent ran, by `rig
//! update` or by hand, starts the new file on the agent's next reload, so
//! the session goes on with a new launcher and agent ([`reexec`]), as the
//! reload would on this one: the new launcher gets this one's state and
//! secrets ([`Launch::reexec`]). `/update` in the agent runs `rig update`,
//! then reloads.

use rig_harness_protocol::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use rig_harness_protocol::launch::{Launch, Purpose};
use rig_harness_protocol::{UPDATE_SAYS, shell_word};

use super::Result;
use super::project::RigSource;

/// The crate `cargo install` installs the launcher from, also over a launcher
/// an older `rig-cli` installed: `--force` hands its `rig` binary to this one.
const PACKAGE: &str = "rig";

/// Default base URL for release assets, overridable via `RIG_RELEASE_URL`.
const DEFAULT_RELEASE_URL: &str = "https://github.com/0xPlaygrounds/rig/releases";

/// Environment variable overriding [`DEFAULT_RELEASE_URL`].
const RELEASE_URL_ENV: &str = "RIG_RELEASE_URL";

/// How `rig update` fetches and replaces the launcher.
enum Install {
    Release { command: Command, summary: String },
    Cargo { command: Command, shown: String },
}

/// Runs `rig update`. Refuses, in a line that starts as each of its own
/// does, when this launcher is not in a `bin` directory, or the rig source
/// cannot be told.
pub fn update(launch: &Launch) -> ExitCode {
    let plan = (|| -> Result<Install> {
        // The checkout without the `..` of its compile-time path, as shown.
        let source = match RigSource::detect(launch.source.as_deref())? {
            RigSource::Local(checkout) => RigSource::Local(fs::canonicalize(checkout)?),
            RigSource::Registry => RigSource::Registry,
        };
        let root = install_root(&launch.launcher)?;
        let prebuilt = launch.source.is_none()
            && matches!(source, RigSource::Registry)
            && super::prebuilt::installed_agent(&launch.launcher).is_some();
        Ok(if prebuilt {
            let url = installer_url();
            let summary = format!(
                "downloading {} and running install.sh --root {} --no-modify-path",
                shell_word(&url),
                shell_word(&root.to_string_lossy()),
            );
            Install::Release {
                command: download_command(launch, &root, &url),
                summary,
            }
        } else {
            let command = install_command(launch, &source, &root);
            let shown = shell_words(&command);
            Install::Cargo { command, shown }
        })
    })();
    match plan {
        Ok(install) => run_install_and_build(launch, install),
        Err(failure) => {
            eprintln!("{UPDATE_SAYS}{failure}");
            ExitCode::FAILURE
        }
    }
}

/// The directory above the launcher's `bin` directory, resolved through any
/// symlinks on disk.
fn install_root(launcher: &Path) -> Result<PathBuf> {
    super::prebuilt::install_prefix(launcher).ok_or_else(|| {
        format!(
            "it replaces a rig installed in a `bin` directory; this one \
             is {}, so it is left as it is. Install rig with the release \
             installer or `cargo install` to update it this way, or rebuild \
             it the way you built it",
            launcher.display()
        )
        .into()
    })
}

fn installer_url() -> String {
    let base = std::env::var(RELEASE_URL_ENV)
        .ok()
        .filter(|url| !url.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_RELEASE_URL.to_owned());
    let base = base.trim().trim_end_matches('/');
    format!("{base}/latest/download/install.sh")
}

/// The shell command that downloads `url` fully into a temp file before
/// executing it with `--root <root> --no-modify-path`.
pub fn download_command(launch: &Launch, root: &Path, url: &str) -> Command {
    let mut command = launch.build_child(Purpose::Download);
    command.current_dir(root);
    command.args([
        "-euc",
        "tmp=$(mktemp)\n\
         trap 'rm -f \"$tmp\"' EXIT\n\
         trap 'exit 130' INT\n\
         trap 'exit 143' HUP TERM\n\
         curl -fsSL -o \"$tmp\" \"$1\"\n\
         sh \"$tmp\" --root \"$2\" --no-modify-path",
        "rig-update",
        url,
        &root.to_string_lossy(),
    ]);
    command
}

/// The `cargo install` that replaces the launcher in `root` from `source`:
/// crates.io's latest `rig`, or the checkout as it is now, whose new
/// commits are the user's to fetch. Both build with the lock rig was
/// tested with: the checkout's, or the one published in the package.
/// rustup picks the toolchain of the directory cargo starts in, so it
/// starts in the checkout, whose own `rust-toolchain.toml` builds rig, or
/// for crates.io in `root`, which the launcher's own `bin` directory is
/// in, not in the directory rig was started in.
pub fn install_command(launch: &Launch, source: &RigSource, root: &Path) -> Command {
    let mut command = match source {
        RigSource::Registry => {
            let mut command = launch.build_child(Purpose::Install(root));
            command.args(["install", "--force", "--locked", PACKAGE]);
            command
        }
        RigSource::Local(checkout) => {
            let mut command = launch.build_child(Purpose::Install(checkout));
            command
                .args(["install", "--force", "--locked", "--path"])
                .arg(checkout);
            command
        }
    };
    command.arg("--root").arg(root);
    command
}

/// Runs `install`, then the new launcher's `rig build`
/// ([`Purpose::Rebuild`]); their output goes to stderr, where the agent's
/// `/update` reads it, and neither gets a secret. Says each step first.
/// `ExitCode::FAILURE` when either fails.
fn run_install_and_build(launch: &Launch, install: Install) -> ExitCode {
    let prebuilt = matches!(&install, Install::Release { .. });
    match install {
        Install::Release {
            mut command,
            summary,
        } => {
            eprintln!("{UPDATE_SAYS}{summary}");
            match command.status() {
                Ok(status) if status.success() => {}
                Ok(status) => {
                    eprintln!(
                        "{UPDATE_SAYS}the release installer failed ({status}); this rig is unchanged."
                    );
                    return ExitCode::FAILURE;
                }
                Err(failure) => {
                    eprintln!("{UPDATE_SAYS}could not run sh: {failure}; this rig is unchanged.");
                    return ExitCode::FAILURE;
                }
            }
        }
        Install::Cargo { mut command, shown } => {
            eprintln!("{UPDATE_SAYS}running {shown}");
            match command.status() {
                Ok(status) if status.success() => {}
                Ok(status) => {
                    eprintln!(
                        "{UPDATE_SAYS}`{shown}` failed ({status}); this rig is unchanged. Fix what \
                         cargo says above and run `rig update` again."
                    );
                    return ExitCode::FAILURE;
                }
                Err(failure) => {
                    eprintln!(
                        "{UPDATE_SAYS}could not run cargo: {failure}; this rig is unchanged. Put \
                         cargo on PATH and run `rig update` again."
                    );
                    return ExitCode::FAILURE;
                }
            }
        }
    }
    if prebuilt {
        eprintln!("{UPDATE_SAYS}installed. Preparing the agent with the new rig (`rig build`).");
    } else {
        eprintln!(
            "{UPDATE_SAYS}installed. Building the agent with the new rig (`rig build`); after a \
             change this takes 2-3 minutes."
        );
    }
    match launch.build_child(Purpose::Rebuild).status() {
        Ok(status) if status.success() => {
            eprintln!("{UPDATE_SAYS}done.");
            ExitCode::SUCCESS
        }
        Ok(status) => {
            eprintln!(
                "{UPDATE_SAYS}rig is updated, but building the agent failed ({status}); \
                 `rig build` tries again, and the next start or /reload runs the new rig."
            );
            ExitCode::FAILURE
        }
        Err(failure) => {
            eprintln!(
                "{UPDATE_SAYS}rig is updated, but could not run `rig build`: {failure}; the \
                 next start or /reload runs the new rig."
            );
            ExitCode::FAILURE
        }
    }
}

/// Runs cargo `install`, then `rig build` (helper kept for unit tests).
#[cfg(test)]
fn install_and_build(launch: &Launch, command: Command) -> ExitCode {
    let shown = shell_words(&command);
    run_install_and_build(launch, Install::Cargo { command, shown })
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
pub fn reexec(next: &Launch) -> Result<ExitCode> {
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
