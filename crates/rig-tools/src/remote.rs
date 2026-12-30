//! Workspaces on other machines: [`Remote`], one machine reached through a
//! transport, and [`Hosts`], which sends each path written `HOST:PATH` to
//! that host's `Remote` and every other path to the workspace it wraps.
//!
//! A transport is a command that runs its last argument, a shell line, on
//! the other machine with the remote user's shell in their home, forwards
//! its stdin, keeps its stdout and stderr apart, ends with its exit status,
//! and ends with 255 when the transport itself failed: `ssh` does, and so
//! does `koh exec`. Every file operation is one short `sh` script run that
//! way, at most [`CALLS_PER_HOST`] at once, and every process a local
//! transport process running the command there. That command is stopped
//! there when the transport's stdin closes, which this side holds open
//! until the process ends or is stopped, so a timeout, an interrupt or a
//! lost connection leaves nothing running on the other machine.
//!
//! ```no_run
//! use std::path::Path;
//! use std::sync::Arc;
//! use rig_tools::process::Launcher;
//! use rig_tools::remote::{Hosts, Remote};
//! use rig_tools::workspace::{Local, Workspace};
//!
//! let bench = ["koh", "exec", "bench", "--sh"];
//! let dev = ["ssh", "-o", "BatchMode=yes", "dev@box"];
//! let hosts = Hosts::new(
//!     Arc::new(Local),
//!     [
//!         Remote::new("bench", bench, Launcher::default)?,
//!         Remote::new("box", dev, Launcher::default)?,
//!     ],
//! );
//! let text = hosts.read(Path::new("bench:~/strata/src/lib.rs"), 4096)?;
//! # Ok::<(), std::io::Error>(())
//! ```

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io::{self, ErrorKind};
use std::path::{Component, Path, PathBuf};
use std::process::Output;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use rig_core::tool::{ContentHash, content_hash};

use crate::process::{Launcher, NON_INTERACTIVE, Process, STOP_GRACE, Spawn};
use crate::workspace::{
    Contents, Excerpt, Listed, Listing, Observation, Stat, Workspace, excerpt_of, globbed,
    not_a_file, not_text, read_file, read_only, too_large,
};
use crate::{MAX_BYTES, MAX_FILE_BYTES, quote};

/// The exit status with which a transport says it failed, as `ssh` does.
pub const TRANSPORT_FAILED: i32 = 255;
/// How many files one script of [`Remote::read_files`] reads.
const FILES_PER_CALL: usize = 100;
/// How many file operations run on one host at once; the rest wait for a
/// turn. Each is a connection of its own, and a server may drop some of a
/// burst of new connections from one client, as one that takes only two
/// handshakes from a client at a time does.
pub const CALLS_PER_HOST: usize = 2;

/// The exit codes the scripts below say what went wrong with.
const NOT_FOUND: i32 = 2;
const NOT_A_FILE: i32 = 3;
const READ_ONLY: i32 = 4;
const A_DIRECTORY: i32 = 5;
const ROOT_IS_A_FILE: i32 = 6;
/// A write to a link, which says where it points.
const A_LINK: i32 = 7;
/// Neither `sha256sum` nor `shasum` is available to guard `write_if`.
const NO_HASH: i32 = 8;

/// A shell function for the scripts below: whether the path `$1`, which
/// the shell does not see, is truly not there, since the nearest of its
/// directories that is there may be searched (or is no directory), and
/// neither it nor a directory on the way is a link that does not resolve.
/// A directory that may not be searched hides what is in it, and a link
/// may point into one, which is not absence.
const GONE: &str = "gone() { d=$1; while case $d in ?*/) :;; *) false;; esac; do \
    d=${d%/}; done; [ -L \"$d\" ] && return 1; while :; do \
    d=$(dirname -- \"$d\"; echo .); d=${d%??}; \
    if [ -e \"$d\" ]; then [ ! -d \"$d\" ] || [ -x \"$d\" ]; return; fi; \
    [ -L \"$d\" ] && return 1; case $d in /|.) return 0;; esac; done; }";

/// Another machine, reached through a transport (see the [module](self)
/// docs). Its paths are that machine's: absolute, or under `~`, its user's
/// home; a relative path is relative to that home, where the transport
/// starts. Paths are folded without asking the machine
/// ([`canonical`](Workspace::canonical)), so confinement here compares
/// path text and cannot see links there: a link already on that machine
/// can lead a read, or a write through a linked directory, out of the
/// confined directory. A write to a file that is itself a link is
/// refused, as following it would write where no check of the path looked.
#[derive(Clone)]
pub struct Remote {
    name: String,
    /// The transport's program and the arguments before the script.
    program: OsString,
    args: Vec<OsString>,
    /// How the transport starts for a file operation, asked for each one
    /// (in no directory of its own).
    launcher: Arc<dyn Fn() -> Launcher + Send + Sync>,
    /// The file operations running there now, shared by its clones.
    running: Arc<(Mutex<usize>, Condvar)>,
}

/// Whether a script may run again when its transport failed: one that only
/// reads may, one that writes may not, as it may have done its work.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Again {
    Once,
    Never,
}

/// A turn to run a file operation, given back when dropped.
struct Turn<'a>(&'a (Mutex<usize>, Condvar));

impl<'a> Turn<'a> {
    /// Waits until fewer than [`CALLS_PER_HOST`] operations run.
    fn take(running: &'a (Mutex<usize>, Condvar)) -> Self {
        let (count, freed) = running;
        let mut count = count.lock().unwrap_or_else(PoisonError::into_inner);
        while *count >= CALLS_PER_HOST {
            count = freed.wait(count).unwrap_or_else(PoisonError::into_inner);
        }
        *count += 1;
        Self(running)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let (count, freed) = self.0;
        let mut count = count.lock().unwrap_or_else(PoisonError::into_inner);
        *count = count.saturating_sub(1);
        freed.notify_one();
    }
}

/// The transport failed or was killed, so the script may not have run.
fn dropped(ran: &Output) -> bool {
    matches!(ran.status.code(), None | Some(TRANSPORT_FAILED))
}

impl fmt::Debug for Remote {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Remote")
            .field("name", &self.name)
            .field("program", &self.program)
            .field("args", &self.args)
            .finish()
    }
}

impl Remote {
    /// The machine `name`, such as `bench`, reached through `transport`,
    /// such as `["ssh", "dev@box"]`, which each file operation starts under
    /// the policy `launcher` gives at that moment (its wrapper and
    /// variables; not its directory), so a policy that changes, such as a
    /// sandbox's, holds from the next operation on.
    ///
    /// # Errors
    ///
    /// An [`InvalidInput`](ErrorKind::InvalidInput) error when `name` is
    /// empty or holds a `:`, `/` or space, or `transport` is empty.
    pub fn new(
        name: impl Into<String>,
        transport: impl IntoIterator<Item = impl Into<OsString>>,
        launcher: impl Fn() -> Launcher + Send + Sync + 'static,
    ) -> io::Result<Self> {
        let name = name.into();
        let mut transport = transport.into_iter().map(Into::into);
        if name.is_empty() || name.contains([':', '/']) || name.contains(char::is_whitespace) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("`{name}` is no host name: it is empty or holds a `:`, `/` or space"),
            ));
        }
        let Some(program) = transport.next() else {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("the transport of {name} is empty"),
            ));
        };
        Ok(Self {
            name,
            program,
            args: transport.collect(),
            launcher: Arc::new(launcher),
            running: Arc::default(),
        })
    }

    /// Its name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Start the transport here, but run the script under `sh` there.
    fn transport(
        &self,
        launcher: &Launcher,
        script: &str,
        how: Spawn,
        hold: bool,
    ) -> io::Result<Process> {
        let script = OsString::from(format!("sh -c {}", quote(script)));
        let args = self.args.iter().chain([&script]);
        launcher
            .spawn_in(None, &self.program, args, how, hold)
            .map_err(|error| self.unstarted(error))
    }

    /// Take a turn before asking for the current launcher policy.
    fn once(&self, script: &str, stdin: Option<&[u8]>) -> io::Result<Output> {
        let _turn = Turn::take(&self.running);
        let how = Spawn {
            stdin: stdin.map(<[u8]>::to_vec),
            ..Spawn::default()
        };
        self.transport(&(self.launcher)(), script, how, false)?
            .output(None)
    }

    /// Only reads may retry a dropped transport. Each script interprets
    /// its own exit codes, including those of the final attempt.
    fn run(&self, script: &str, again: Again) -> io::Result<Output> {
        let ran = self.once(script, None)?;
        if again == Again::Once && dropped(&ran) {
            return self.once(script, None);
        }
        Ok(ran)
    }

    fn checked(&self, script: &str, again: Again) -> io::Result<Vec<u8>> {
        known(self.run(script, again)?).unwrap_or_else(|ran| Err(self.failed(&ran, again)))
    }

    /// What a call fails with when its script ended as `ran` did, with no
    /// exit status the script names: how it ended, what it said, and, for
    /// a script that writes, that it may have done its work. The transport
    /// failed when it ended with [`TRANSPORT_FAILED`] or by a signal, after
    /// the tries
    /// `again` allowed.
    fn failed(&self, ran: &Output, again: Again) -> io::Error {
        let (kind, ended) = self.ended(ran);
        let after = match again {
            Again::Once if dropped(ran) => " (tried twice)",
            Again::Once => "",
            Again::Never => {
                "; the change may have been made or not, so read the file before trying again"
            }
        };
        io::Error::new(kind, format!("{ended}{after}"))
    }

    /// How a script that ended as `ran` did ended, and what it said.
    fn ended(&self, ran: &Output) -> (ErrorKind, String) {
        let name = &self.name;
        #[cfg(unix)]
        use std::os::unix::process::ExitStatusExt as _;
        let (kind, how) = match ran.status.code() {
            Some(TRANSPORT_FAILED) => (
                ErrorKind::NotConnected,
                format!("the transport to {name} failed (exit status {TRANSPORT_FAILED})"),
            ),
            Some(code) => (
                ErrorKind::Other,
                format!("the operation on {name} ended with exit status {code}"),
            ),
            None => {
                let cause = "a signal";
                #[cfg(unix)]
                let cause = ran.status.signal().map_or_else(
                    || cause.to_owned(),
                    |signal| format!("{} (signal {signal}), which", crate::shell::sent(signal).0),
                );
                (
                    ErrorKind::ConnectionAborted,
                    format!("the transport to {name} was killed by {cause} rig did not send"),
                )
            }
        };
        let said = match String::from_utf8_lossy(&ran.stderr).trim() {
            "" => " and said nothing".to_owned(),
            err => format!(": {err}"),
        };
        (kind, format!("{how}{said}"))
    }

    /// Runs `script`, which writes `bytes` to the file `path`, once. When
    /// it ends with no exit status it names, such as a transport that
    /// dropped mid-write, the file is hashed there again (a read, so tried
    /// twice) and the error says whether it holds `bytes` now. Only a file
    /// that does shows the write happened: one that does not may have been
    /// written and changed again since.
    fn written(&self, path: &Path, script: &str, bytes: &[u8]) -> io::Result<Vec<u8>> {
        let ran = match known(self.once(script, Some(bytes))?) {
            Ok(known) => return known,
            Err(ran) => ran,
        };
        let (kind, ended) = self.ended(&ran);
        let check = format!(
            "p={}; [ -f \"$p\" ] || exit {NOT_FOUND}; \
             h=$({{ sha256sum || shasum -a 256; }} < \"$p\" 2>/dev/null); echo \"${{h%% *}}\"",
            quote_path(path)
        );
        let checked = self.checked(&check, Again::Once);
        let sent = content_hash(bytes).0;
        let found = match checked.as_deref().map(|out| String::from_utf8_lossy(out)) {
            Ok(hash) if hash.trim() == sent => {
                "it holds what this write sent, so the write happened".to_owned()
            }
            other => {
                let how = match other {
                    Ok(hash) if !hash.trim().is_empty() => "it does not hold what this write sent",
                    Err(error) if error.kind() == ErrorKind::NotFound => "it is not there",
                    Ok(_) => "it could not be hashed there",
                    Err(error) => &format!("that failed too ({error})"),
                };
                format!(
                    "{how}, so the write may or may not have happened; read the file before \
                     going on"
                )
            }
        };
        Err(io::Error::new(
            kind,
            format!("the write failed: {ended}. The file was checked again: {found}"),
        ))
    }

    /// What a call fails with when its transport could not start: never
    /// an error of the file's own kind, such as `NotFound` for a missing
    /// transport, unless the call was stopped.
    fn unstarted(&self, error: io::Error) -> io::Error {
        let kind = match error.kind() {
            ErrorKind::Interrupted => ErrorKind::Interrupted,
            _ => ErrorKind::Other,
        };
        io::Error::new(
            kind,
            format!(
                "could not start `{}`, the transport to {}: {error}",
                self.program.to_string_lossy(),
                self.name
            ),
        )
    }
}

/// What `ran` comes to when it ended with an exit code the scripts name:
/// its output on exit 0, else the error the code stands for; `ran` itself
/// for any other ending.
fn known(ran: Output) -> Result<io::Result<Vec<u8>>, Output> {
    Ok(match ran.status.code() {
        Some(0) => Ok(ran.stdout),
        Some(NOT_FOUND) => Err(ErrorKind::NotFound.into()),
        Some(NOT_A_FILE) => Err(not_a_file()),
        Some(READ_ONLY) => Err(read_only()),
        Some(A_DIRECTORY) => Err(ErrorKind::IsADirectory.into()),
        Some(A_LINK) => Err(io::Error::new(
            ErrorKind::Unsupported,
            format!(
                "it is a link there to `{}`, which a write there does not follow; write that \
                 file instead",
                String::from_utf8_lossy(&ran.stderr)
                    .trim()
                    .lines()
                    .next_back()
                    .unwrap_or_default()
            ),
        )),
        Some(NO_HASH) => Err(io::Error::new(
            ErrorKind::Unsupported,
            "cannot guard the write there: neither sha256sum nor shasum was found",
        )),
        _ => return Err(ran),
    })
}

impl Workspace for Remote {
    /// Its name.
    fn host(&self) -> Option<&str> {
        Some(&self.name)
    }

    fn stat(&self, path: &Path) -> io::Result<Stat> {
        let script = format!(
            "{GONE}; p={}; if [ -f \"$p\" ]; then wc -c < \"$p\" || exit 1; \
             if [ -w \"$p\" ]; then echo w; else echo r; fi; \
             elif [ -d \"$p\" ]; then echo d; elif [ -e \"$p\" ]; then echo o; \
             elif gone \"$p\"; then echo m; else echo u; fi",
            quote_path(path)
        );
        let bytes = self.checked(&script, Again::Once)?;
        let out = String::from_utf8_lossy(&bytes);
        let mut words = out.split_whitespace();
        Ok(match (words.next(), words.next()) {
            (Some("d"), _) => Stat::Dir,
            (Some("o"), _) => Stat::Other,
            (Some("m"), _) => Stat::Missing,
            (Some("u"), _) => return Err(hidden()),
            (Some(size), Some(access)) => Stat::File {
                size: size.parse().map_err(io::Error::other)?,
                read_only: access == "r",
                modified: None,
            },
            _ => return Err(io::Error::other(format!("stat said `{}`", out.trim()))),
        })
    }

    fn read(&self, path: &Path, limit: u64) -> io::Result<Contents> {
        let script = format!(
            "p={}; [ -f \"$p\" ] || {{ [ -e \"$p\" ] && exit {NOT_A_FILE}; exit {NOT_FOUND}; }}; \
             wc -c < \"$p\" && head -c {limit} -- \"$p\"",
            quote_path(path)
        );
        sized(&self.checked(&script, Again::Once)?)
    }

    /// One script that sends the file's size, its line count, its hash and
    /// only the lines asked, or the whole file when it is at most
    /// [`MAX_BYTES`], all of a copy made aside first, so they agree when
    /// the file changes meanwhile. A machine with neither `sha256sum` nor
    /// `shasum` sends a larger file whole in a second call, to hash it here.
    fn excerpt(&self, path: &Path, first: usize, count: usize) -> io::Result<Excerpt> {
        let first = first.max(1);
        let last = first.saturating_add(count.max(1) - 1);
        let script = format!(
            "p={}; [ -f \"$p\" ] || {{ [ -e \"$p\" ] && exit {NOT_A_FILE}; exit {NOT_FOUND}; }}; \
             s=$(wc -c < \"$p\") || exit 1; [ $s -le {MAX_FILE_BYTES} ] || {{ echo $s; exit 0; }}; \
             t=$(mktemp) || exit 1; trap 'rm -f \"$t\"' EXIT; cat -- \"$p\" > \"$t\" || exit 1; \
             s=$(wc -c < \"$t\") && echo $s && wc -l < \"$t\" && tail -c 1 \"$t\" | wc -l && \
             {{ sha256sum || shasum -a 256 || echo -; }} < \"$t\" 2>/dev/null && \
             if [ $s -le {MAX_BYTES} ]; then cat \"$t\"; else sed -n '{first},{last}p;{last}q' \"$t\"; fi",
            quote_path(path)
        );
        let out = self.checked(&script, Again::Once)?;
        let mut rest = out.as_slice();
        let mut line = || take_line(&mut rest);
        let size: u64 = line()
            .and_then(|size| size.trim().parse().ok())
            .ok_or_else(|| io::Error::other("the remote read said no size"))?;
        if size > MAX_FILE_BYTES {
            return Err(too_large(size));
        }
        let (Some(newlines), Some(ends_in_newline), Some(hash)) = (line(), line(), line()) else {
            return Err(io::Error::other("the remote read stopped short"));
        };
        let text = str::from_utf8(rest).map_err(|_| not_text());
        if size <= MAX_BYTES as u64 {
            return Ok(Excerpt::of(text?, first, count));
        }
        let hash = hash.split_whitespace().next().unwrap_or_default();
        if hash.len() != 64 {
            return excerpt_of(self, path, first, count);
        }
        let newlines: usize = newlines.trim().parse().map_err(io::Error::other)?;
        let unended = size > 0 && ends_in_newline.trim() == "0";
        Ok(Excerpt {
            text: text?.to_owned(),
            total: newlines + usize::from(unended),
            hash: ContentHash(hash.to_ascii_lowercase()),
            whole: None,
            endings: None,
        })
    }

    /// The files in scripts of 100 each, every file copied
    /// aside before it is sent, so one that changes meanwhile is sent whole
    /// as it was. Each file of a script that failed is
    /// [`Failed`](Observation::Failed) with its error.
    fn read_files(&self, paths: &[PathBuf], limit: u64) -> Vec<Observation<Vec<u8>>> {
        let mut read = Vec::with_capacity(paths.len());
        for chunk in paths.chunks(FILES_PER_CALL) {
            let quoted: Vec<String> = chunk.iter().map(|path| quote_path(path)).collect();
            // Each file is its size and bytes, else a letter: `m` missing,
            // `x` excluded, `d` denied, `h` hidden by its directory, `f`
            // failed.
            let script = format!(
                "{GONE}; t=$(mktemp) || exit 1; trap 'rm -f \"$t\"' EXIT; for p in {}; do \
                 if [ -f \"$p\" ]; then if [ ! -r \"$p\" ]; then echo d; \
                 elif ! n=$(wc -c < \"$p\"); then echo f; elif [ $((n)) -gt {limit} ]; then echo x; \
                 elif cat -- \"$p\" > \"$t\" 2>/dev/null; then wc -c < \"$t\"; cat \"$t\"; \
                 else echo f; fi; elif [ -e \"$p\" ]; then echo x; elif gone \"$p\"; then echo m; \
                 else echo h; fi; done",
                quoted.join(" ")
            );
            // The script names no exit status, so any but 0 is a failure
            // with what it said ([`failed`](Self::failed)).
            let ran = self.run(&script, Again::Once);
            let out = ran.and_then(|ran| match ran.status.code() {
                Some(0) => Ok(ran.stdout),
                _ => Err(self.failed(&ran, Again::Once)),
            });
            let out = match out {
                Ok(out) => out,
                Err(error) => {
                    read.extend(chunk.iter().map(|_| failed_like(&error)));
                    continue;
                }
            };
            let mut rest = out.as_slice();
            for _ in chunk {
                let Some(first) = take_line(&mut rest) else {
                    read.push(Observation::Failed(io::Error::other(
                        "the remote read stopped short",
                    )));
                    continue;
                };
                read.push(match first.trim() {
                    "m" => Observation::Missing,
                    "x" => Observation::Excluded,
                    "d" => Observation::Failed(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "it may not be read there",
                    )),
                    "h" => Observation::Failed(hidden()),
                    "f" => Observation::Failed(io::Error::other("it could not be read there")),
                    size => {
                        let file = size
                            .parse::<usize>()
                            .ok()
                            .and_then(|size| rest.split_at_checked(size));
                        // After a file that came short, what follows may
                        // be its bytes, not the next file's line.
                        rest = file.map_or(&[], |(_, after)| after);
                        match file {
                            Some((bytes, _)) => Observation::Found(bytes.to_vec()),
                            None => Observation::Failed(io::Error::other(
                                "the remote read said no size",
                            )),
                        }
                    }
                });
            }
        }
        read
    }

    /// Writes a temporary file beside it and moves it over the file only
    /// once it holds all of `bytes`, so a lost connection or a stopped call
    /// never leaves it half written, keeping an existing file's
    /// permissions.
    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        let size = bytes.len();
        let script = format!(
            "p={}; [ -L \"$p\" ] && {{ readlink -- \"$p\" >&2; exit {A_LINK}; }}; \
             if [ -e \"$p\" ]; then [ -f \"$p\" ] || exit {NOT_A_FILE}; \
             [ -w \"$p\" ] || exit {READ_ONLY}; fi; d=$(dirname -- \"$p\"); \
             mkdir -p -- \"$d\" && t=$(mktemp \"$d/.rig-write.XXXXXX\") || exit 1; \
             if [ -e \"$p\" ]; then cp -p -- \"$p\" \"$t\"; \
             else chmod \"$(printf %o $((0666 & ~$(umask))))\" \"$t\"; fi && \
             cat > \"$t\" && [ $(wc -c < \"$t\") -eq {size} ] && mv -f -- \"$t\" \"$p\" || \
             {{ rm -f -- \"$t\"; exit 1; }}",
            quote_path(path)
        );
        self.written(path, &script, bytes).map(drop)
    }

    /// One script. With a `held`, the file is hashed, and only while the
    /// hash is `held` is a copy made beside it (for its permissions),
    /// filled with `bytes` and, once it holds all of them and the file is
    /// hashed `held` again, moved over it; otherwise the file is sent back.
    /// A machine with neither `sha256sum` nor `shasum` refuses with
    /// [`ErrorKind::Unsupported`] rather than writing unguarded. With no
    /// `held`, a new file is filled beside the name and linked to it (`ln`),
    /// which never replaces a file that appeared meanwhile, and a directory
    /// that took the name is refused, with the link `ln` made in it removed;
    /// where `ln` cannot link, the name is claimed with `set -C`, which
    /// refuses an existing file, and the text copied in, the file it claimed
    /// removed when the copy fails. A file there is sent back.
    fn write_if(
        &self,
        path: &Path,
        bytes: &[u8],
        held: Option<&ContentHash>,
    ) -> io::Result<Option<Contents>> {
        let size = bytes.len();
        let Some(held) = held else {
            let script = format!(
                "p={}; [ -L \"$p\" ] && {{ readlink -- \"$p\" >&2; exit {A_LINK}; }}; \
                 back() {{ [ -f \"$p\" ] && [ ! -L \"$p\" ] || exit {NOT_A_FILE}; \
                 wc -c < \"$p\" && head -c {MAX_FILE_BYTES} -- \"$p\"; }}; \
                 [ -e \"$p\" ] && {{ back; exit; }}; d=$(dirname -- \"$p\"); \
                 mkdir -p -- \"$d\" && t=$(mktemp \"$d/.rig-write.XXXXXX\") || exit 1; \
                 chmod \"$(printf %o $((0666 & ~$(umask))))\" \"$t\" && \
                 cat > \"$t\" && [ $(wc -c < \"$t\") -eq {size} ] || {{ rm -f -- \"$t\"; exit 1; }}; \
                 if ln -- \"$t\" \"$p\" 2>/dev/null; then \
                 if [ -d \"$p\" ]; then rm -f -- \"$p/${{t##*/}}\" \"$t\"; exit {NOT_A_FILE}; fi; \
                 rm -f -- \"$t\"; echo =; \
                 elif [ -e \"$p\" ] || [ -L \"$p\" ]; then rm -f -- \"$t\"; back; \
                 elif (set -C; exec > \"$p\") 2>/dev/null; then \
                 cat -- \"$t\" > \"$p\" || {{ rm -f -- \"$p\" \"$t\"; exit 1; }}; \
                 rm -f -- \"$t\"; echo =; \
                 else rm -f -- \"$t\"; [ -e \"$p\" ] || exit 1; back; fi",
                quote_path(path)
            );
            return compared(&self.written(path, &script, bytes)?);
        };
        let script = format!(
            "p={}; [ -L \"$p\" ] && {{ readlink -- \"$p\" >&2; exit {A_LINK}; }}; \
             [ -f \"$p\" ] || {{ [ -e \"$p\" ] && exit {NOT_A_FILE}; exit {NOT_FOUND}; }}; \
             [ -w \"$p\" ] || exit {READ_ONLY}; \
             if sha256sum </dev/null >/dev/null 2>&1; then sum256() {{ sha256sum; }}; \
             elif shasum -a 256 </dev/null >/dev/null 2>&1; then sum256() {{ shasum -a 256; }}; \
             else exit {NO_HASH}; fi; \
             held() {{ [ ! -L \"$p\" ] && h=$(sum256 < \"$p\" 2>/dev/null) && \
             [ -n \"$h\" ] && [ \"${{h%% *}}\" = {} ]; }}; \
             back() {{ [ -f \"$p\" ] && [ ! -L \"$p\" ] || \
             {{ if [ -e \"$p\" ] || [ -L \"$p\" ]; then exit {NOT_A_FILE}; \
             else exit {NOT_FOUND}; fi; }}; \
             {{ wc -c < \"$p\" && head -c {MAX_FILE_BYTES} -- \"$p\"; }} || exit 1; }}; \
             held || {{ back; exit; }}; \
             t=$(mktemp \"$(dirname -- \"$p\")/.rig-write.XXXXXX\") || exit 1; \
             cp -p -- \"$p\" \"$t\" && cat > \"$t\" && [ $(wc -c < \"$t\") -eq {size} ] || \
             {{ rm -f -- \"$t\"; exit 1; }}; \
             if held; then mv -f -- \"$t\" \"$p\" && echo = || {{ rm -f -- \"$t\"; exit 1; }}; \
             else rm -f -- \"$t\"; back; fi",
            quote_path(path),
            quote(&held.0)
        );
        compared(&self.written(path, &script, bytes)?)
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        let script = format!(
            "p={}; [ -d \"$p\" ] && exit {A_DIRECTORY}; \
             [ -e \"$p\" ] || [ -L \"$p\" ] || exit {NOT_FOUND}; rm -f -- \"$p\"",
            quote_path(path)
        );
        self.checked(&script, Again::Never).map(drop)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let script = format!(
            "f={}; t={}; [ -e \"$f\" ] || exit {NOT_FOUND}; \
             mkdir -p -- \"$(dirname -- \"$t\")\" && mv -f -- \"$f\" \"$t\"",
            quote_path(from),
            quote_path(to)
        );
        self.checked(&script, Again::Never).map(drop)
    }

    /// A path starting with `~` stays whole: the remote `sh` reads it as
    /// the home directory there.
    fn join(&self, base: &Path, path: &Path) -> PathBuf {
        match path.starts_with("~") {
            true => path.to_path_buf(),
            false => base.join(path),
        }
    }

    /// Folds `.` and `..` without asking the machine, a relative path under
    /// `~`; a `..` above `~` stays, as the remote `sh` reads it.
    fn canonical(&self, path: &Path) -> PathBuf {
        let joined = match path.is_absolute() || path.starts_with("~") {
            true => path.to_path_buf(),
            false => Path::new("~").join(path),
        };
        let mut out = PathBuf::new();
        for component in joined.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => match out.components().next_back() {
                    Some(Component::Normal(_)) if out != Path::new("~") => {
                        out.pop();
                    }
                    Some(Component::RootDir) => {}
                    _ => out.push(".."),
                },
                other => out.push(other),
            }
        }
        out
    }

    /// The regular files git lists there in a git work tree (unless
    /// `listing` is [`All`](Listing::All)), else as `find` does: not one
    /// deleted since it was added, nor a link. Then filtered by
    /// [`Listing::keeps`] and `glob`.
    fn files(&self, root: &Path, glob: Option<&str>, listing: Listing) -> io::Result<Listed> {
        let globs = glob.map(|glob| globbed(root, glob)).transpose()?;
        let git = match listing {
            Listing::All => "false",
            Listing::Visible | Listing::Hidden => {
                "[ \"$(git rev-parse --is-inside-work-tree 2>/dev/null)\" = true ]"
            }
        };
        // A git that fails ends its list with `/`, a name it never lists,
        // on which the filter, so the listing, fails too. The
        // repository's config, which a tool may write, can name a command for
        // a file monitor and for fetching a missing object: neither runs, the
        // second from git 2.45 on.
        let script = format!(
            "{GONE}; r={}; [ -f \"$r\" ] && exit {ROOT_IS_A_FILE}; \
             [ -e \"$r\" ] || ! gone \"$r\" || exit {NOT_FOUND}; cd \"$r\" || exit 1; \
             if {git}; then {{ GIT_NO_LAZY_FETCH=1 \
             git -c core.fsmonitor=false ls-files -z -co --exclude-standard || printf '\\0/\\0'; }} | \
             xargs -0 sh -c 'for f do [ \"$f\" != / ] || exit 255; \
             if [ -f \"$f\" ] && [ ! -L \"$f\" ]; then printf \"%s\\0\" \"$f\"; fi; done' sh; \
             else find . -type f -print0; fi",
            quote_path(root)
        );
        let ran = self.run(&script, Again::Once)?;
        match ran.status.code() {
            Some(ROOT_IS_A_FILE) => {
                return Ok(Listed {
                    files: vec![root.to_path_buf()],
                    failed: Vec::new(),
                });
            }
            Some(0) => {}
            Some(NOT_FOUND) => return Err(ErrorKind::NotFound.into()),
            _ => return Err(self.failed(&ran, Again::Once)),
        }
        let mut files: Vec<PathBuf> = String::from_utf8_lossy(&ran.stdout)
            .split('\0')
            .map(|name| Path::new(name.trim_start_matches("./")))
            // An index someone wrote can name what is outside the directory.
            .filter(|name| {
                let inside = (name.components()).all(|part| matches!(part, Component::Normal(_)));
                inside && !name.as_os_str().is_empty() && listing.keeps(name, false)
            })
            .map(|name| root.join(name))
            .filter(|path| {
                globs
                    .as_ref()
                    .is_none_or(|globs| globs.matched(path, false).is_whitelist())
            })
            .collect();
        files.sort();
        Ok(Listed {
            files,
            failed: Vec::new(),
        })
    }

    /// Runs `program` there in `dir` (`None`: the remote home) with `sh -l`,
    /// so the remote user's login environment holds, and the launcher's
    /// variables, from a local transport started under the launcher's
    /// wrapper (the launcher's directory is this machine's, so it is not
    /// used). The process is marked [`through`](Process::through) this
    /// host: stopping it stops the local transport (`SIGTERM`, then
    /// `SIGKILL`), and whether that stops the command there is the
    /// transport's to say.
    fn spawn(
        &self,
        launcher: &Launcher,
        dir: Option<&Path>,
        program: &OsStr,
        args: &[OsString],
        how: Spawn,
    ) -> io::Result<Process> {
        let dir = dir.unwrap_or(Path::new("~"));
        let mut run = String::from("env");
        let quiet = NON_INTERACTIVE
            .into_iter()
            .filter(|(name, _)| launcher.env.iter().all(|(set, _)| set != name))
            .map(|(name, value)| (OsStr::new(name), OsStr::new(value)));
        let vars = launcher
            .env
            .iter()
            .map(|(name, value)| (name.as_os_str(), value.as_os_str()));
        for (name, value) in quiet.chain(vars) {
            let set = format!("{}={}", name.to_string_lossy(), value.to_string_lossy());
            run.push_str(&format!(" {}", quote(&set)));
        }
        run.push_str(" sh -lc 'exec \"$0\" \"$@\"'");
        for word in std::iter::once(program).chain(args.iter().map(OsString::as_os_str)) {
            run.push_str(&format!(" {}", quote(&word.to_string_lossy())));
        }
        let cd = format!("cd {} || exit", quote_path(&self.canonical(dir)));
        let hold = how.stdin.is_none();
        let script = match hold {
            true => format!("{cd}; {}", guarded(&run)),
            false => format!("{cd}; exec {run}"),
        };
        self.transport(launcher, &script, how, hold)
            .map(|process| process.through(&self.name))
    }
}

/// A workspace (the inner one, such as [`Local`](crate::workspace::Local))
/// whose paths written `HOST:PATH`, `HOST` the name of one of its
/// [`Remote`]s, are that host's `PATH`, as `scp` reads them:
/// `bench:~/strata/src/lib.rs`, `bench:/srv/app`. Every other path is the
/// inner workspace's. Every path it gives back for a remote file
/// ([`canonical`](Workspace::canonical), [`files`](Workspace::files)) keeps
/// the `HOST:` form, so the facts and footprints the tools make of them can
/// be passed back as they are; a relative path joined onto a `HOST:` base
/// stays there.
///
/// Its [`host`](Workspace::host) is the inner workspace's, as its project
/// is there; a call on a `HOST:` path waits for the transport, which
/// [`host_for`](Workspace::host_for) that path tells.
#[derive(Clone, Debug)]
pub struct Hosts {
    inner: Arc<dyn Workspace>,
    hosts: BTreeMap<String, Remote>,
}

impl Hosts {
    /// `inner`, and `remotes` by their names; a later remote replaces an
    /// earlier one of the same name.
    pub fn new(inner: Arc<dyn Workspace>, remotes: impl IntoIterator<Item = Remote>) -> Self {
        let hosts = remotes
            .into_iter()
            .map(|remote| (remote.name.clone(), remote))
            .collect();
        Self { inner, hosts }
    }

    /// The remote `path` names and the path there: `~` for `HOST:` alone.
    pub fn route(&self, path: &Path) -> Option<(&Remote, PathBuf)> {
        let (host, rest) = path.to_str()?.split_once(':')?;
        let remote = self.hosts.get(host)?;
        Some((
            remote,
            PathBuf::from(if rest.is_empty() { "~" } else { rest }),
        ))
    }

    /// What `f` makes of the workspace `path` is in and the path there.
    fn at<R>(&self, path: &Path, f: impl FnOnce(&dyn Workspace, &Path) -> R) -> R {
        match self.route(path) {
            Some((remote, path)) => f(remote, &path),
            None => f(&*self.inner, path),
        }
    }

    /// `path` on `remote` as this workspace names it: `HOST:PATH`.
    fn named(remote: &Remote, path: &Path) -> PathBuf {
        let mut named = OsString::from(&remote.name);
        named.push(":");
        named.push(path);
        PathBuf::from(named)
    }
}

impl Workspace for Hosts {
    fn host(&self) -> Option<&str> {
        self.inner.host()
    }

    /// The remote's for a `HOST:` path, else the inner workspace's.
    fn host_for(&self, path: &Path) -> Option<&str> {
        match self.route(path) {
            Some((remote, _)) => remote.host(),
            None => self.inner.host_for(path),
        }
    }

    /// A `HOST:` path stays whole; a relative one joined onto a `HOST:` base
    /// is that host's to join.
    fn join(&self, base: &Path, path: &Path) -> PathBuf {
        match (self.route(path), self.route(base)) {
            (Some(_), _) => path.to_path_buf(),
            (None, Some((remote, base))) if path.is_relative() => {
                Self::named(remote, &remote.join(&base, path))
            }
            (None, _) => self.inner.join(base, path),
        }
    }

    fn stat(&self, path: &Path) -> io::Result<Stat> {
        self.at(path, |at, path| at.stat(path))
    }

    fn read(&self, path: &Path, limit: u64) -> io::Result<Contents> {
        self.at(path, |at, path| at.read(path, limit))
    }

    /// All in one go on their host when every path is on one, else one by
    /// one.
    fn read_files(&self, paths: &[PathBuf], limit: u64) -> Vec<Observation<Vec<u8>>> {
        let mut host = None;
        let there: Option<Vec<_>> = paths
            .iter()
            .map(|path| {
                let (remote, there) = self.route(path)?;
                (host.get_or_insert(remote).name == remote.name).then_some(there)
            })
            .collect();
        if let (Some(remote), Some(there)) = (host, there) {
            return remote.read_files(&there, limit);
        }
        paths
            .iter()
            .map(|path| read_file(self, path, limit))
            .collect()
    }

    fn excerpt(&self, path: &Path, first: usize, count: usize) -> io::Result<Excerpt> {
        self.at(path, |at, path| at.excerpt(path, first, count))
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        self.at(path, |at, path| at.write(path, bytes))
    }

    fn write_if(
        &self,
        path: &Path,
        bytes: &[u8],
        held: Option<&ContentHash>,
    ) -> io::Result<Option<Contents>> {
        self.at(path, |at, path| at.write_if(path, bytes, held))
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        self.at(path, |at, path| at.remove(path))
    }

    /// Within one host, or within the inner workspace; a move between them
    /// is refused.
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        match (self.route(from), self.route(to)) {
            (None, None) => self.inner.rename(from, to),
            (Some((one, from)), Some((other, to))) if one.name == other.name => {
                one.rename(&from, &to)
            }
            _ => Err(io::Error::new(
                ErrorKind::Unsupported,
                "a file is not moved between machines; read it and write it there instead",
            )),
        }
    }

    fn canonical(&self, path: &Path) -> PathBuf {
        match self.route(path) {
            Some((remote, path)) => Self::named(remote, &remote.canonical(&path)),
            None => self.inner.canonical(path),
        }
    }

    fn files(&self, root: &Path, glob: Option<&str>, listing: Listing) -> io::Result<Listed> {
        let Some((remote, root)) = self.route(root) else {
            return self.inner.files(root, glob, listing);
        };
        let mut listed = remote.files(&root, glob, listing)?;
        let failed = listed.failed.iter_mut().map(|(path, _)| path);
        for path in listed.files.iter_mut().chain(failed) {
            *path = Self::named(remote, path);
        }
        Ok(listed)
    }

    /// On the host `dir` names, else in the inner workspace.
    fn spawn(
        &self,
        launcher: &Launcher,
        dir: Option<&Path>,
        program: &OsStr,
        args: &[OsString],
        how: Spawn,
    ) -> io::Result<Process> {
        match dir.and_then(|dir| self.route(dir)) {
            Some((remote, dir)) => remote.spawn(launcher, Some(&dir), program, args, how),
            None => self.inner.spawn(launcher, dir, program, args, how),
        }
    }

    /// A remote root is looked at every second, as the default does.
    fn watch(
        self: Arc<Self>,
        root: &Path,
        recursive: bool,
        listing: Listing,
    ) -> io::Result<crate::watch::Watch> {
        match self.route(root) {
            Some(_) => {
                crate::watch::poll_every(self, root, recursive, listing, crate::watch::EVERY)
            }
            None => self.inner.clone().watch(root, recursive, listing),
        }
    }
}

/// What a [`write_if`](Workspace::write_if) script answered, `out`: `=`
/// when it wrote, else the file's size on a line and its bytes.
fn compared(out: &[u8]) -> io::Result<Option<Contents>> {
    match out.starts_with(b"=\n") {
        true => Ok(None),
        false => sized(out).map(Some),
    }
}

/// The file a script sent as `out`: its size on a line, then its bytes.
fn sized(mut out: &[u8]) -> io::Result<Contents> {
    let size =
        take_line(&mut out).ok_or_else(|| io::Error::other("the remote file came with no size"))?;
    Ok(Contents {
        bytes: out.to_vec(),
        size: size.trim().parse().map_err(io::Error::other)?,
    })
}

/// Takes a newline-terminated header, leaving the payload untouched.
fn take_line<'a>(bytes: &mut &'a [u8]) -> Option<Cow<'a, str>> {
    let newline = memchr::memchr(b'\n', bytes)?;
    let (line, rest) = bytes.split_at(newline);
    *bytes = rest.get(1..)?;
    Some(String::from_utf8_lossy(line))
}

/// A script that runs the command line `run` there, with an empty stdin,
/// in a session of its own where `setsid` is found, and stops it when the
/// script's own stdin closes: the transport's, which this side holds open
/// with nothing written, so it closes when the transport goes, as when a
/// call times out, is interrupted or rig ends, or when the script is
/// signalled to hang up or stop. The stop asks the command's group (its
/// process alone without `setsid`) to end, and kills it [`STOP_GRACE`]
/// later. The script ends as the command does.
fn guarded(run: &str) -> String {
    let grace = STOP_GRACE.as_secs().max(1);
    format!(
        "exec 3<&0 </dev/null; \
         command -v setsid >/dev/null 2>&1 || setsid() {{ exec \"$@\"; }}; \
         setsid {run} 3<&- & c=$!; \
         stop() {{ kill -TERM -$c || kill -TERM $c; sleep {grace}; \
         kill -KILL -$c || kill -KILL $c; }} 2>/dev/null; \
         {{ read -r x <&3; stop; }} >/dev/null 2>&1 & w=$!; \
         trap 'kill $w; stop; exit 143' HUP INT TERM; \
         exec 3<&-; wait $c; s=$?; kill $w 2>/dev/null; exit $s"
    )
}

/// A remote path quoted for `sh`, a leading `~` kept as the home
/// directory.
fn quote_path(path: &Path) -> String {
    let path = path.to_string_lossy();
    match path.strip_prefix("~/") {
        Some(rest) => format!("\"$HOME\"/{}", quote(rest)),
        None if path == "~" => "\"$HOME\"".to_owned(),
        None => quote(&path),
    }
}

/// The error for a path in a directory that may not be searched, which
/// hides whether it is there.
fn hidden() -> io::Error {
    io::Error::new(
        ErrorKind::PermissionDenied,
        "a directory it is in may not be searched there, or a link on its way does not \
         resolve",
    )
}

/// An error of the kind and message of `error`, for one more path it
/// stands for.
fn failed_like(error: &io::Error) -> Observation<Vec<u8>> {
    Observation::Failed(io::Error::new(error.kind(), error.to_string()))
}

#[cfg(test)]
mod tests;
