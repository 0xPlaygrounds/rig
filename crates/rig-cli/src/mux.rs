//! `rig mux`: sessions that outlive whoever looks at them. A session's
//! *holder* is an ordinary launcher ([`super::run`]) started in a session of
//! its own (`setsid`), with no terminal, whose agent runs the owner front
//! (`--mux-owner`, [`OWNER_FLAG`]): it builds, reloads, rolls back and
//! switches as a launcher at a terminal does, and nothing of it depends on
//! a connection. The agent's owner front binds [`socket`]; `rig mux` only
//! ever connects to it, and passes bytes between it and its own stdin and
//! stdout, so the same command line serves a local client and one behind
//! `ssh -T`.
//!
//! Everything is under `RIG_HOME/mux`, this user's alone:
//!
//! - `environment`: the environment's identity, random, made once.
//! - `<session>/agent.sock`: the owner front's socket. The launcher never
//!   makes or removes it; it may be gone while the agent reloads.
//! - `<session>/holder.<pid>`: the launcher with that process id holds the
//!   session for an owner front ([`Held`]). `rig mux attach` writes it for
//!   the holder it starts, so another `attach` waits instead of calling the
//!   session open elsewhere while the holder still builds.
//! - `<session>/holder.log`: what the holder and its agent wrote.
//! - `start-<pid>.log`: the same, until a new session's id is known.
//!
//! Stdout is the protocol and stderr is for people. `rig mux list` writes
//! `rig-mux<TAB>1<TAB>version<TAB>home<TAB>environment`, then one line per
//! session: `state<TAB>id<TAB>directory<TAB>name`. `new`, `attach` and
//! `bridge` write one line, `rig-mux<TAB>1<TAB>id<TAB>directory<TAB>environment`,
//! and after it only the owner's bytes; a failure writes nothing to stdout.
//! A field writes a backslash, tab, line feed and carriage return as `\\`,
//! `\t`, `\n` and `\r`, and is empty when unknown.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rig_harness_protocol::launch::Launch;
use rig_harness_protocol::{Home, Invocation, SessionId, fs};

#[cfg(unix)]
mod bridge;
#[cfg(unix)]
mod cli;

/// A staged build must still speak the contract of the supervising process.
pub(crate) fn pin_version(command: &mut std::process::Command) {
    command.env(
        rig_harness_protocol::env::MUX_VERSION,
        rig_harness_protocol::MUX_VERSION.to_string(),
    );
}

/// The option of the owner front, as [`Invocation::flags`] names it: the
/// launcher that reads it runs a view nobody sits at.
pub(crate) const OWNER_FLAG: &str = "mux-owner";

/// The start of the name of a holder's record, before its process id.
const HOLDER: &str = "holder.";

/// Whether `invocation` starts the owner front.
pub(crate) fn is_owner(invocation: &Invocation) -> bool {
    invocation.flags.iter().any(|(name, _)| name == OWNER_FLAG)
}

/// The directory of everything `rig mux` keeps.
fn root(home: &Home) -> PathBuf {
    home.root().join("mux")
}

/// The directory of `session`'s socket, holder records and log.
fn session_dir(home: &Home, session: &SessionId) -> PathBuf {
    root(home).join(session.as_str())
}

/// The record that the launcher `pid` holds `session` for an owner front.
fn holder(home: &Home, session: &SessionId, pid: u32) -> PathBuf {
    session_dir(home, session).join(format!("{HOLDER}{pid}"))
}

/// Makes `dir` and its missing parents, this user's alone where the system
/// has modes: `dir` itself also when it was there already.
fn make_private(dir: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    fs::create_dir(&builder, dir)?;
    #[cfg(unix)]
    fs::set_permissions(dir, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
    Ok(())
}

/// This launcher's record that it holds a session for an owner front,
/// removed when dropped. A launcher keeps it from before its agent's first
/// start until it leaves the session, across reloads and rollbacks, so the
/// session never looks open in a rig that is no holder.
#[derive(Debug)]
pub(crate) struct Held(PathBuf);

impl Held {
    /// Records in `held` that this process holds `session`, in place of
    /// the session it held before.
    pub(crate) fn announce(
        held: &mut Option<Self>,
        home: &Home,
        session: &SessionId,
    ) -> std::io::Result<()> {
        let record = holder(home, session, std::process::id());
        make_private(&session_dir(home, session))?;
        fs::write(&record, "")?;
        if held.as_ref().is_none_or(|held| held.0 != record) {
            // Dropping the record of the session left removes it.
            *held = Some(Self(record));
        }
        Ok(())
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        fs::remove_file(&self.0).ok();
    }
}

/// `rig mux <args>`: lists the sessions, or passes this process's stdin and
/// stdout to a session's owner, starting its holder first when asked. Its
/// exit codes: 0 once the stream ended, 2 for a command line it refuses, 3
/// when the session has no owner to reach, 4 when the environment is not
/// the one `--environment` names; any other failure is the error.
pub(crate) fn run(launch: &Launch, args: &[&str]) -> Result<ExitCode, Box<dyn std::error::Error>> {
    #[cfg(unix)]
    {
        cli::run(launch, args)
    }
    #[cfg(not(unix))]
    {
        let _ = (launch, args);
        Err("`rig mux` needs unix sockets, which this system does not have".into())
    }
}

#[cfg(all(test, unix))]
mod tests;
