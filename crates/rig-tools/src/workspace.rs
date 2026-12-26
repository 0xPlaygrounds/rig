//! The [`Workspace`] the tools act on: the disk they read and write and
//! where their commands run. [`Local`] is this machine; another, such as
//! a [`Remote`](crate::remote::Remote) reached over SSH, is a type of its
//! own that every tool and the shell then go through.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read as _};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use ignore::WalkBuilder;
use ignore::overrides::{Override, OverrideBuilder};
use rig_core::tool::{ContentHash, ToolExecutionError, content_hash};

use crate::fs::{Previous, io_error, real_path, write_atomic, write_atomic_if, write_new};
use crate::process::{Launcher, Process, Spawn};
pub use crate::watch::{Watch, WatchEvent};
use crate::{MAX_BYTES, MAX_FILE_BYTES, shell_path};

/// The disk and the commands the tools act on: this machine's ([`Local`]),
/// or another, such as one reached over SSH. Paths are the workspace's own:
/// a tool's base, the paths it resolves and the facts it publishes
/// ([`FilesRead`](rig_core::tool::FilesRead),
/// [`FilesChanged`](rig_core::tool::FilesChanged)) name files in it.
///
/// Synchronous, as the rest of rig-tools: the tools call it inside
/// [`blocking`](crate::blocking). Code on a thread that must not wait, such
/// as an app's main thread, calls it inline on a path only when
/// [`host_for`](Self::host_for) that path is `None`, and otherwise off that
/// thread.
///
/// A workspace of your own implements every method; [`Local`] is the
/// reference for what each does.
pub trait Workspace: Send + Sync + fmt::Debug + 'static {
    /// Where it is when it is not this machine, such as `ssh://dev@box`;
    /// `None` for this machine.
    fn host(&self) -> Option<&str> {
        None
    }

    /// Where a path, as [`join`](Self::join) gives it, is when it is not on
    /// this machine: by default [`host`](Self::host), the whole
    /// workspace's. A workspace that routes some paths to another machine,
    /// such as [`Hosts`](crate::remote::Hosts), says it for each.
    fn host_for(&self, _: &Path) -> Option<&str> {
        self.host()
    }

    /// What `path` is, its links followed: a file (its size, whether it is
    /// read-only, when it was last changed), a directory, something else, or
    /// nothing.
    fn stat(&self, path: &Path) -> io::Result<Stat>;

    /// Up to `limit` bytes of the regular file `path`, and its whole size.
    /// Anything but a regular file is refused without being opened: opening
    /// a FIFO or a device can block forever.
    fn read(&self, path: &Path, limit: u64) -> io::Result<Contents>;

    /// What each of `paths` holds, in order: the whole content of a
    /// regular file of at most `limit` bytes; any other file is
    /// [`Excluded`](Observation::Excluded), nothing there
    /// [`Missing`](Observation::Missing), and a path that could not be
    /// read [`Failed`](Observation::Failed) with why. What a search reads;
    /// a workspace where each call costs a round trip, such as a remote
    /// one, reads them in one.
    fn read_files(&self, paths: &[PathBuf], limit: u64) -> Vec<Observation<Vec<u8>>> {
        paths
            .iter()
            .map(|path| read_file(self, path, limit))
            .collect()
    }

    /// Lines `first` (from 1) on, at most `count` of them, of the regular
    /// text file `path`, with how many lines it has and the hash of all of
    /// it. Refused, as `read_text` refuses,
    /// when it is no regular file, larger than [`MAX_FILE_BYTES`] (a
    /// [`FileTooLarge`](ErrorKind::FileTooLarge) error) or not UTF-8 (an
    /// [`InvalidData`](ErrorKind::InvalidData) error); a workspace that
    /// sends only the lines asked of a file larger than
    /// [`MAX_BYTES`], such as a remote one, checks only those for UTF-8.
    ///
    /// By default the whole file is [`read`](Self::read) and cut here.
    fn excerpt(&self, path: &Path, first: usize, count: usize) -> io::Result<Excerpt> {
        excerpt_of(self, path, first, count)
    }

    /// Replaces the file `path` with `bytes` in one step, creating its
    /// directory, keeping its permissions, and refusing a read-only file or
    /// anything but a regular file (see [`write_atomic`]).
    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()>;

    /// [`write`](Self::write)s `bytes` to `path` only while it is the
    /// regular file holding the text whose [`content_hash`] is `held`, or,
    /// with no `held`, while there is no file there: `None` when it wrote.
    /// Otherwise nothing is written and it says what the file holds
    /// instead, as [`read`](Self::read) with a limit of [`MAX_FILE_BYTES`]
    /// reads it; with a `held`, no file there is a
    /// [`NotFound`](ErrorKind::NotFound) error. What a tool that writes
    /// over text seen before, or only a new file, writes with.
    ///
    /// By default it reads, then writes, so a file changed between the two
    /// is replaced. [`Local`] and a remote workspace create a new file in a
    /// step that never replaces one ([`write_new`]),
    /// and check the text again just before replacing it
    /// ([`write_atomic_if`]).
    fn write_if(
        &self,
        path: &Path,
        bytes: &[u8],
        held: Option<&ContentHash>,
    ) -> io::Result<Option<Contents>> {
        let now = match self.read(path, MAX_FILE_BYTES) {
            Err(error) if held.is_none() && error.kind() == ErrorKind::NotFound => {
                self.write(path, bytes)?;
                return Ok(None);
            }
            now => now?,
        };
        if !held.is_some_and(|held| now.holds(held)) {
            return Ok(Some(now));
        }
        self.write(path, bytes)?;
        Ok(None)
    }

    /// Removes the file `path`; a directory is refused.
    fn remove(&self, path: &Path) -> io::Result<()>;

    /// Moves the file `from` to `to`, creating `to`'s directory and
    /// replacing a file there.
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()>;

    /// `path` made absolute, with every link on it followed (a dangling one
    /// to where a write would create its file) and `..` folded, so two
    /// spellings of one file come out alike. A footprint is made with it,
    /// which may be on a thread that must not wait: a remote workspace may
    /// answer from a cache, or fold `..` only.
    fn canonical(&self, path: &Path) -> PathBuf;

    /// `path` relative to `base`, as `resolve` joins them:
    /// `base.join(path)`, so an absolute `path` stays as it is. A workspace
    /// whose paths can name another machine, such as
    /// [`Hosts`](crate::remote::Hosts), keeps such a path whole too. A
    /// workspace with a home directory reads a first component `~` as that
    /// home: [`Local`] does for `~`, `~/notes` and, on Windows, `~\notes`,
    /// but not for `~bob` or `./~`.
    fn join(&self, base: &Path, path: &Path) -> PathBuf {
        base.join(path)
    }

    /// The regular files under `root` (or `root` itself when it is a file),
    /// in walk order, as `root` joined with their path below it: those
    /// `listing` keeps ([`Listing`]), and only those matching `glob`, such
    /// as `*.rs`, when it is given; and the paths under `root` it could not
    /// look into, such as a directory it may not read. A malformed glob is
    /// an [`InvalidInput`](ErrorKind::InvalidInput) error that says so.
    fn files(&self, root: &Path, glob: Option<&str>, listing: Listing) -> io::Result<Listed>;

    /// Starts `program` with `args` in `dir` (`None`: the launcher's own
    /// directory) under `launcher`'s policy: its wrapper and variables.
    fn spawn(
        &self,
        launcher: &Launcher,
        dir: Option<&Path>,
        program: &OsStr,
        args: &[OsString],
        how: Spawn,
    ) -> io::Result<Process>;

    /// Watches `root`, a file or a directory (with `recursive`, every
    /// directory under it too), from now on, telling of the files
    /// [`files`](Self::files) would list with `listing`: a
    /// [`Snapshot`](WatchEvent::Snapshot) of those there once it could
    /// list them, then the paths created, changed or removed each time
    /// something changed, and [`Unavailable`](WatchEvent::Unavailable)
    /// while listing fails, trying again every second: the next listing
    /// that works is a `Snapshot` again, then the paths changed meanwhile.
    /// A root that does not exist has no files until it appears. Dropping
    /// the [`Watch`] stops it.
    ///
    /// By default it lists what [`files`](Self::files) lists every
    /// second, on a thread of its own, comparing each file's
    /// size and change time (its hash when [`stat`](Self::stat) cannot tell
    /// the time). [`Local`] hears of changes from the system instead.
    fn watch(self: Arc<Self>, root: &Path, recursive: bool, listing: Listing) -> io::Result<Watch> {
        crate::watch::poll_every(self, root, recursive, listing, crate::watch::EVERY)
    }
}

/// Which files [`Workspace::files`] lists, and a watch reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Listing {
    /// What a person browsing the project sees, as ripgrep lists it: no
    /// file the ignore rules (`.gitignore`, `.ignore`, the git excludes)
    /// leave out, no hidden file or directory (named with a leading `.`),
    /// no `target` directory.
    #[default]
    Visible,
    /// Every file the ignore rules keep, hidden ones such as `.github/` and
    /// `.env.example` included; `.git` left out.
    Hidden,
    /// Every regular file.
    All,
}

impl Listing {
    /// The listing of a tool call's `hidden` and `glob` arguments: `Hidden`
    /// when `hidden` is set or the glob names a hidden file or directory,
    /// such as `.github/**` or `**/.env*`, so asking for one finds it.
    pub(crate) fn from_options(hidden: bool, glob: Option<&str>) -> Self {
        let names_hidden = glob.is_some_and(|glob| {
            glob.split(['/', '\\'])
                .any(|part| part.starts_with('.') && part != "." && part != "..")
        });
        match hidden || names_hidden {
            true => Self::Hidden,
            false => Self::Visible,
        }
    }

    /// Whether this listing keeps `below`, a path below the listed root, by
    /// its names alone (the ignore rules aside): `Visible` none of whose
    /// parts is hidden or a `target` directory, `Hidden` none of whose parts
    /// is `.git`. `dir` says whether `below` itself is a directory.
    pub fn keeps(self, below: &Path, dir: bool) -> bool {
        let mut parts = below.iter();
        match self {
            Self::Visible => {
                let last = parts.next_back();
                !last.is_some_and(|last| (dir && last == "target") || is_hidden(Path::new(last)))
                    && !parts.any(|part| part == "target" || is_hidden(Path::new(part)))
            }
            Self::Hidden => !parts.any(|part| part == ".git"),
            Self::All => true,
        }
    }
}

/// What looking at one path found. Only [`Missing`](Self::Missing) says
/// nothing is there: a look that failed says why, so it is never taken
/// for absence.
#[derive(Debug)]
pub enum Observation<T> {
    /// It is there, and this is what was found.
    Found(T),
    /// Nothing is there.
    Missing,
    /// Something is there that this look leaves out, such as a directory
    /// or a file larger than the limit.
    Excluded,
    /// The look failed, so whether something is there is not known.
    Failed(io::Error),
}

/// What [`Workspace::files`] listed.
#[derive(Debug, Default)]
pub struct Listed {
    /// The regular files, in walk order.
    pub files: Vec<PathBuf>,
    /// The paths it could not look into, and why: what is under them is
    /// not known, not absent.
    pub failed: Vec<(PathBuf, io::Error)>,
}

/// What [`Workspace::read`] read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contents {
    /// At most the asked number of bytes, from the file's start.
    pub bytes: Vec<u8>,
    /// The file's whole size, more than `bytes` holds when it was cut.
    pub size: u64,
}

impl Contents {
    fn holds(&self, held: &ContentHash) -> bool {
        self.size <= MAX_FILE_BYTES && content_hash(&self.bytes) == *held
    }

    /// Whether the file holds bytes past [`bytes`](Self::bytes).
    pub fn cut(&self) -> bool {
        self.size > self.bytes.len() as u64
    }

    /// [`bytes`](Self::bytes) as text without a byte-order mark, bytes
    /// that are not UTF-8 replaced. When the read was [`cut`](Self::cut),
    /// a character it split at the end is dropped.
    pub fn text(&self) -> String {
        let mut kept = self.bytes.as_slice();
        if self.cut()
            && let Some(last) = kept.utf8_chunks().last().map(|chunk| chunk.invalid())
            && std::str::from_utf8(last).is_err_and(|error| error.error_len().is_none())
        {
            kept = kept.strip_suffix(last).unwrap_or(kept);
        }
        let kept = kept.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(kept);
        String::from_utf8_lossy(kept).into_owned()
    }
}

/// What [`Workspace::excerpt`] read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Excerpt {
    /// The lines asked, each with its line end as in the file.
    pub text: String,
    /// How many lines the file has, as [`str::lines`] counts them.
    pub total: usize,
    /// The hash of the whole file.
    pub hash: ContentHash,
    /// The whole file's text, when it is at most [`MAX_BYTES`]: sending
    /// that much costs about what a call does, and an edit after the read
    /// starts from it instead of fetching the file.
    pub whole: Option<String>,
    /// How the whole file's lines end, when known: a workspace that sends
    /// only the lines asked of a large file, such as a remote one, may not
    /// know.
    pub endings: Option<Endings>,
}

/// How a text's lines end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endings {
    /// In LF, or no line ends.
    Lf,
    /// Every line that ends ends in CRLF: [`Edit`](crate::Edit) writes
    /// the lines it changes with CRLF too.
    Crlf,
    /// Some in CRLF, some in LF.
    Mixed,
}

impl Endings {
    /// How the lines of `text` end.
    ///
    /// ```
    /// use rig_tools::workspace::Endings;
    ///
    /// assert_eq!(Endings::of("a\r\nb\r\nc"), Endings::Crlf);
    /// assert_eq!(Endings::of("a\r\nb\n"), Endings::Mixed);
    /// assert_eq!(Endings::of("a\rb"), Endings::Lf);
    /// ```
    pub fn of(text: &str) -> Self {
        let bytes = text.as_bytes();
        if memchr::memchr(b'\r', bytes).is_none() {
            return Self::Lf;
        }
        let mut endings = memchr::memchr_iter(b'\n', bytes).map(|at| {
            if bytes.split_at(at).0.ends_with(b"\r") {
                Self::Crlf
            } else {
                Self::Lf
            }
        });
        let first = endings.next().unwrap_or(Self::Lf);
        if endings.all(|end| end == first) {
            first
        } else {
            Self::Mixed
        }
    }
}

/// Byte range of up to `count` lines starting at `first` (from 1), including their endings.
pub(crate) fn line_range(text: &str, first: usize, count: usize) -> std::ops::Range<usize> {
    let mut lines = text.split_inclusive('\n').map(str::len);
    let start: usize = lines.by_ref().take(first.saturating_sub(1)).sum();
    start..start + lines.take(count).sum::<usize>()
}

impl Excerpt {
    /// Lines `first` (from 1) on, at most `count` of them, of `text`, the
    /// whole file, kept whole too when it is small.
    pub fn of(text: &str, first: usize, count: usize) -> Self {
        let range = line_range(text, first, count);
        Self {
            text: text.get(range).unwrap_or_default().to_owned(),
            total: text.lines().count(),
            hash: content_hash(text.as_bytes()),
            whole: (text.len() <= MAX_BYTES).then(|| text.to_owned()),
            endings: Some(Endings::of(text)),
        }
    }
}

/// What a path is, as [`Workspace::stat`] says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stat {
    /// A regular file.
    File {
        /// Its size in bytes.
        size: u64,
        /// Whether it may not be written.
        read_only: bool,
        /// When its content last changed, when the workspace can tell:
        /// how a scan or a polling watch sees an edit that kept the size.
        modified: Option<SystemTime>,
    },
    /// A directory.
    Dir,
    /// Something else, such as a FIFO or a device: the tools neither read
    /// nor write it.
    Other,
    /// Nothing is there.
    Missing,
}

impl dyn Workspace {
    /// `path` as the file tools name it: [`join`](Workspace::join)ed onto
    /// `base` (`None`: the working directory), then made
    /// [`canonical`](Workspace::canonical). Two spellings of one file
    /// resolve alike, so this is how the facts the tools publish and their
    /// footprints name files.
    pub fn resolve(&self, base: Option<&Path>, path: &str) -> PathBuf {
        self.canonical(&self.join(base.unwrap_or(Path::new("")), path.as_ref()))
    }

    /// `path` `resolve`d against `base`, as a file tool
    /// opens it; with `confine`, refused before any other I/O when it lies
    /// outside `base` (`None`: the working directory). The check is of the
    /// path when it is made: a link another process puts in `base` before
    /// the tool's I/O can still lead that I/O out. On another machine the
    /// check compares path text and does not see a link already there.
    ///
    /// ```
    /// use rig_tools::workspace::{Local, Workspace};
    ///
    /// let local: &dyn Workspace = &Local;
    /// let base = std::fs::canonicalize(".")?;
    /// assert_eq!(local.place(Some(&base), true, "src/../a.rs")?, base.join("a.rs"));
    /// assert!(local.place(Some(&base), true, "../outside.rs").is_err());
    /// assert!(local.place(Some(&base), false, "../outside.rs").is_ok());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn place(
        &self,
        base: Option<&Path>,
        confine: bool,
        path: &str,
    ) -> Result<PathBuf, ToolExecutionError> {
        let resolved = self.resolve(base, path);
        if confine {
            let root = self.resolve(base, ".");
            // `Remote::canonical` keeps `..` above `~`; `Path::starts_with`
            // ignores trailing `..` components, so reject them explicitly.
            let confined = resolved
                .strip_prefix(&root)
                .is_ok_and(|rest| !rest.components().any(|part| part == Component::ParentDir));
            if !confined {
                return Err(ToolExecutionError::permission_denied(format!(
                    "{path} is outside {}, the only directory this tool works in",
                    root.display()
                )));
            }
        }
        Ok(resolved)
    }

    /// The regular file `path` as text, in one [`read`](Workspace::read):
    /// refused when it is no regular file or larger than
    /// [`MAX_FILE_BYTES`].
    pub fn read_text(&self, path: &Path) -> Result<String, ToolExecutionError> {
        let shown = path.to_string_lossy();
        self.read(path, MAX_FILE_BYTES)
            .and_then(text_of)
            .map_err(|error| text_error(&shown, error))
    }

    /// What the file `path` holds before a tool changes it, in one
    /// [`read`](Workspace::read): `None` when there is none; empty, with
    /// only its size, when it is too large to read; empty, with no state,
    /// when it is no regular file or could not be read.
    pub(crate) fn previous(&self, path: &Path) -> Option<Previous> {
        match self.read(path, MAX_FILE_BYTES) {
            Ok(contents) => Some(Previous::read(contents)),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(_) => Some(Previous::Unknown),
        }
    }
}

/// The whole text of a file read with a limit of [`MAX_FILE_BYTES`]:
/// refused when it is larger or not UTF-8.
pub(crate) fn text_of(contents: Contents) -> io::Result<String> {
    if contents.size > MAX_FILE_BYTES {
        return Err(too_large(contents.size));
    }
    String::from_utf8(contents.bytes).map_err(|_| not_text())
}

/// The error for a file of `size` bytes, more than [`MAX_FILE_BYTES`].
pub(crate) fn too_large(size: u64) -> io::Error {
    io::Error::new(
        ErrorKind::FileTooLarge,
        format!(
            "{} MB; the tools open files up to {} MB",
            size / (1024 * 1024),
            MAX_FILE_BYTES / (1024 * 1024)
        ),
    )
}

/// The error for bytes that are not UTF-8 text.
pub(crate) fn not_text() -> io::Error {
    io::Error::new(ErrorKind::InvalidData, "stream did not contain valid UTF-8")
}

/// The error for a path the tools only treat as a regular file.
pub(crate) fn not_a_file() -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, "not a regular file")
}

/// The error for a write to a read-only file.
pub(crate) fn read_only() -> io::Error {
    io::Error::new(
        ErrorKind::PermissionDenied,
        "the file is read-only; leave it unchanged or ask the user",
    )
}

/// The matcher for `glob` below `root`, or `InvalidInput` naming why it is bad.
pub(crate) fn globbed(root: &Path, glob: &str) -> io::Result<Override> {
    OverrideBuilder::new(root)
        .add(glob)
        .and_then(|builder| builder.build())
        .map_err(|error| io::Error::new(ErrorKind::InvalidInput, format!("bad glob: {error}")))
}

/// A model-visible error for a failed text read of `shown`
/// (`read_text`, [`Workspace::excerpt`]).
pub(crate) fn text_error(shown: &str, error: io::Error) -> ToolExecutionError {
    match error.kind() {
        ErrorKind::NotFound => ToolExecutionError::not_found(format!("{shown}: no such file")),
        ErrorKind::InvalidInput | ErrorKind::IsADirectory => {
            ToolExecutionError::invalid_args(format!("{shown} is not a regular file"))
        }
        ErrorKind::FileTooLarge => ToolExecutionError::invalid_args(format!("{shown} is {error}")),
        ErrorKind::InvalidData => ToolExecutionError::invalid_args(match shell_path(shown) {
            Some(path) => format!(
                "{shown} is not a text file (not UTF-8); `file {path}` in `shell` shows what it is"
            ),
            None => format!("{shown} is not a text file (not UTF-8)"),
        }),
        _ => io_error(shown, error),
    }
}

/// [`Workspace::excerpt`] as it is by default: the whole file read and cut
/// here.
pub(crate) fn excerpt_of<W: Workspace + ?Sized>(
    workspace: &W,
    path: &Path,
    first: usize,
    count: usize,
) -> io::Result<Excerpt> {
    let text = text_of(workspace.read(path, MAX_FILE_BYTES)?)?;
    Ok(Excerpt::of(&text, first, count))
}

/// What `path` holds, as [`Workspace::read_files`] reads each file by
/// default: its whole content when it is a regular file of at most `limit`
/// bytes.
pub(crate) fn read_file<W: Workspace + ?Sized>(
    workspace: &W,
    path: &Path,
    limit: u64,
) -> Observation<Vec<u8>> {
    observe(workspace.stat(path), limit, |_| workspace.read(path, limit))
}

fn observe(
    stat: io::Result<Stat>,
    limit: u64,
    read: impl FnOnce(u64) -> io::Result<Contents>,
) -> Observation<Vec<u8>> {
    match stat {
        Ok(Stat::File { size, .. }) if size <= limit => match read(size) {
            Ok(contents) if contents.size <= limit => Observation::Found(contents.bytes),
            Ok(_) => Observation::Excluded,
            Err(error) if error.kind() == ErrorKind::NotFound => Observation::Missing,
            Err(error) => Observation::Failed(error),
        },
        Ok(Stat::Missing) => Observation::Missing,
        Ok(_) => Observation::Excluded,
        Err(error) => Observation::Failed(error),
    }
}

/// `path` in this machine's home directory when its first component is
/// `~`: `None` for any other path, and when the home is unknown.
pub(crate) fn home_path(path: &Path) -> Option<PathBuf> {
    let rest = path.strip_prefix("~").ok()?;
    let home = std::env::home_dir()?;
    Some(match rest.as_os_str().is_empty() {
        true => home,
        false => home.join(rest),
    })
}

/// Where a file tool works: a [`Workspace`], the directory a relative
/// path is taken from, and whether a path outside it is refused.
#[derive(Clone, Debug)]
pub struct Root {
    /// Where the files are.
    pub workspace: Arc<dyn Workspace>,
    /// The directory a relative path is taken from; `None` is the
    /// workspace's working directory.
    pub base: Option<PathBuf>,
    /// Whether a path that resolves outside `base` is refused, before any
    /// other I/O.
    pub confine: bool,
}

impl Default for Root {
    /// This machine's files, from this process's working directory.
    fn default() -> Self {
        Self::from(Arc::new(Local) as Arc<dyn Workspace>)
    }
}

impl From<Arc<dyn Workspace>> for Root {
    /// `workspace`, from its working directory, unconfined.
    fn from(workspace: Arc<dyn Workspace>) -> Self {
        Self {
            workspace,
            base: None,
            confine: false,
        }
    }
}

impl Root {
    /// Pair the checked path with the workspace that admitted it for blocking I/O.
    pub(crate) fn plan(
        &self,
        path: &str,
    ) -> Result<(Arc<dyn Workspace>, PathBuf), ToolExecutionError> {
        let resolved = self.place(path)?;
        Ok((self.workspace.clone(), resolved))
    }

    /// `path` resolved against the base, as `<dyn Workspace>::resolve` does.
    pub fn resolve(&self, path: &str) -> PathBuf {
        self.workspace.resolve(self.base.as_deref(), path)
    }

    /// `path` placed in the base, as `<dyn Workspace>::place` does.
    ///
    /// # Errors
    ///
    /// [`ToolExecutionError::permission_denied`] when confined and `path`
    /// lies outside the base.
    pub fn place(&self, path: &str) -> Result<PathBuf, ToolExecutionError> {
        self.workspace
            .place(self.base.as_deref(), self.confine, path)
    }
}

/// This machine: its file system and its processes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Local;

/// Whether a rename that succeeded left `from` in its directory still
/// naming the file at `to`, so it moved nothing. The directory's own entries decide, not a
/// lookup: after a case-only rename on a case-insensitive filesystem the
/// old spelling still resolves, but no entry is spelled that way.
#[cfg(unix)]
fn left_behind(from: &Path, to: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let same = match (fs::symlink_metadata(from), fs::symlink_metadata(to)) {
        (Ok(from), Ok(to)) => from.dev() == to.dev() && from.ino() == to.ino(),
        _ => false,
    };
    let (true, Some(dir), Some(name)) = (same, from.parent(), from.file_name()) else {
        return Ok(false);
    };
    for entry in fs::read_dir(dir)? {
        if entry?.file_name() == name {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Only POSIX rename(2) leaves both names of one file in place.
#[cfg(not(unix))]
fn left_behind(_from: &Path, _to: &Path) -> io::Result<bool> {
    Ok(false)
}

fn read_bytes(file: File, size: u64, limit: u64) -> io::Result<Vec<u8>> {
    let cap = usize::try_from(size.min(limit)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(cap.saturating_add(1));
    file.take(limit).read_to_end(&mut bytes)?;
    Ok(bytes)
}

impl Workspace for Local {
    fn stat(&self, path: &Path) -> io::Result<Stat> {
        match fs::metadata(path) {
            Ok(meta) if meta.is_file() => Ok(Stat::File {
                size: meta.len(),
                read_only: meta.permissions().readonly(),
                modified: meta.modified().ok(),
            }),
            Ok(meta) if meta.is_dir() => Ok(Stat::Dir),
            Ok(_) => Ok(Stat::Other),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(Stat::Missing),
            Err(error) => Err(error),
        }
    }

    fn read(&self, path: &Path, limit: u64) -> io::Result<Contents> {
        let meta = fs::metadata(path)?;
        if !meta.is_file() {
            return Err(not_a_file());
        }
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        Ok(Contents {
            bytes: read_bytes(file, size, limit)?,
            size,
        })
    }

    fn read_files(&self, paths: &[PathBuf], limit: u64) -> Vec<Observation<Vec<u8>>> {
        paths
            .iter()
            .map(|path| {
                observe(self.stat(path), limit, |size| {
                    // Probe one extra byte for growth after the stat without a second lookup.
                    let bytes = read_bytes(File::open(path)?, size, limit.saturating_add(1))?;
                    Ok(Contents {
                        size: bytes.len() as u64,
                        bytes,
                    })
                })
            })
            .collect()
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        write_atomic(path, bytes)
    }

    fn write_if(
        &self,
        path: &Path,
        bytes: &[u8],
        held: Option<&ContentHash>,
    ) -> io::Result<Option<Contents>> {
        let wrote = match held {
            None => match write_new(path, bytes) {
                Err(error) if error.kind() == ErrorKind::AlreadyExists => false,
                created => created.map(|()| true)?,
            },
            Some(held) => write_atomic_if(path, bytes, || {
                Ok(self.read(path, MAX_FILE_BYTES)?.holds(held))
            })?,
        };
        if wrote {
            return Ok(None);
        }
        self.read(path, MAX_FILE_BYTES).map(Some)
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        fs::remove_file(path)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        if let Some(parent) = to.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        match fs::rename(from, to) {
            Err(error) if error.kind() == ErrorKind::CrossesDevices => {
                fs::copy(from, to)?;
                fs::remove_file(from)
            }
            // Between two names of one file rename(2) succeeds and does
            // nothing: say so rather than report a move.
            Ok(()) if from != to && left_behind(from, to)? => Err(io::Error::new(
                ErrorKind::InvalidInput,
                "both names are links to one file; nothing was moved",
            )),
            moved => moved,
        }
    }

    /// `~` is this machine's home directory, when it is known.
    fn join(&self, base: &Path, path: &Path) -> PathBuf {
        home_path(path).unwrap_or_else(|| base.join(path))
    }

    fn canonical(&self, path: &Path) -> PathBuf {
        real_path(path)
    }

    fn files(&self, root: &Path, glob: Option<&str>, listing: Listing) -> io::Result<Listed> {
        let mut listed = listed(&walk(root, listing, |_| true));
        if let Some(glob) = glob {
            // Not the walk's overrides, which outrank the ignore rules.
            let globs = globbed(root, glob)?;
            let excluded = |path: &Path, dir| globs.matched(path, dir).is_ignore();
            listed.files.retain(|path| {
                let mut dirs = path.ancestors().skip(1).take_while(|dir| *dir != root);
                path == root || !(excluded(path, false) || dirs.any(|dir| excluded(dir, true)))
            });
        }
        Ok(listed)
    }

    fn spawn(
        &self,
        launcher: &Launcher,
        dir: Option<&Path>,
        program: &OsStr,
        args: &[OsString],
        how: Spawn,
    ) -> io::Result<Process> {
        launcher.spawn_in(dir.or(launcher.cwd.as_deref()), program, args, how, false)
    }

    /// The system's file events under `root`, gathered into a batch until
    /// no event came for 50 ms, and the places they name listed again as
    /// [`files`](Workspace::files) lists with `listing`. A `root` that
    /// does not exist yet is looked at every second, as the default does.
    fn watch(self: Arc<Self>, root: &Path, recursive: bool, listing: Listing) -> io::Result<Watch> {
        crate::watch::notified_every(root, recursive, listing, crate::watch::EVERY)
    }
}

/// The walk [`Local`] lists the files under `root` with: the ignore rules
/// `listing` follows, going only into the paths `within` keeps (the root
/// always).
pub(crate) fn walk(
    root: &Path,
    listing: Listing,
    within: impl Fn(&Path) -> bool + Send + Sync + 'static,
) -> WalkBuilder {
    let mut walk = WalkBuilder::new(root);
    walk.standard_filters(listing != Listing::All)
        .hidden(false)
        .filter_entry(move |entry| {
            entry.depth() == 0
                || (listing.keeps(
                    Path::new(entry.file_name()),
                    entry.file_type().is_some_and(|kind| kind.is_dir()),
                ) && within(entry.path()))
        });
    walk
}

/// The regular files `walk` finds, in walk order, and the paths it could
/// not look into. Symbolic links are not followed.
pub(crate) fn listed(walk: &WalkBuilder) -> Listed {
    let mut listed = Listed::default();
    for entry in walk.build() {
        match entry {
            Ok(entry) if entry.file_type().is_some_and(|kind| kind.is_file()) => {
                listed.files.push(entry.into_path());
            }
            Ok(_) => {}
            // What the ignore rules say wrong about themselves, such as a
            // bad glob in a `.gitignore`, hides no file, and a path gone
            // since it was listed is absent.
            Err(error) => {
                let path = walk_path(&error).map(Path::to_path_buf);
                let error = error.into_io_error();
                if let (Some(path), Some(error)) = (path, error)
                    && error.kind() != ErrorKind::NotFound
                {
                    listed.failed.push((path, unwrapped(error)));
                }
            }
        }
    }
    listed
}

/// `error` without the path a walk put in its message, which the listing
/// names beside it: the system's own error under it, when there is one.
fn unwrapped(error: io::Error) -> io::Error {
    let code = (error.get_ref())
        .and_then(|inner| inner.source())
        .and_then(|source| source.downcast_ref::<io::Error>())
        .and_then(io::Error::raw_os_error);
    code.map_or(error, io::Error::from_raw_os_error)
}

/// The path a walk's `error` is about, if it names one.
fn walk_path(error: &ignore::Error) -> Option<&Path> {
    match error {
        ignore::Error::WithPath { path, .. } => Some(path),
        ignore::Error::WithDepth { err, .. } | ignore::Error::WithLineNumber { err, .. } => {
            walk_path(err)
        }
        _ => None,
    }
}

/// Whether `path` is hidden: its name starts with a `.`, such as `.env` or
/// `.github/`.
pub(crate) fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.as_encoded_bytes().starts_with(b"."))
}

#[cfg(test)]
pub(crate) mod tests;
