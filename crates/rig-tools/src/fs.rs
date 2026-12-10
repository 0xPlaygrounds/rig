//! File helpers the tools share: an atomic write, JSON files, and the
//! [`FileChange`] a tool that writes publishes. The path rules here are this
//! machine's ([`Local`](crate::workspace::Local)); a tool reads through its
//! [`Workspace`].

use std::fs;
use std::io::{self, ErrorKind, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use rig_core::tool::{FileChange, FileState, Hunk, HunkLine, Lines, ToolExecutionError};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::workspace::{Contents, Listed, Listing, Stat, Workspace, not_a_file, read_only};

/// Replaces the file at `path` with `contents` in one step, creating its
/// directory: a temporary file beside it is written, synced and renamed
/// over it, so a crash or a full disk never leaves it half written. A
/// symlink's target is replaced and the link kept, and a dangling link's
/// target is created; an existing file keeps its permissions. A read-only
/// file is refused, as is anything but a regular file, because opening a
/// FIFO or a device for writing can block forever.
///
/// Unlike writing in place, the rename needs write access to the directory,
/// gives the file a new inode (a hard link to the old one keeps the old
/// text) and makes this process the file's owner. A crash between create
/// and rename can leave a `.name.<pid>-<n>.tmp` beside the file.
pub fn write_atomic(path: &Path, contents: &[u8]) -> io::Result<()> {
    write_atomic_if(path, contents, || Ok(true)).map(drop)
}

/// [`write_atomic`], but only while the file still holds what `still`
/// checks for, asked once the new text is in place beside it, just
/// before the rename: `false`, and nothing written, when it does not. A
/// save landing between that check and the rename is still replaced; no
/// portable call compares and replaces a file in one step.
pub fn write_atomic_if(
    path: &Path,
    contents: &[u8],
    still: impl FnOnce() -> io::Result<bool>,
) -> io::Result<bool> {
    publish(path, contents, |temporary, target| {
        if !still()? {
            return Ok(false);
        }
        fs::rename(temporary, target).map(|()| true)
    })
}

/// Creates the file at `path` with `contents` as [`write_atomic`] writes
/// it, but only while there is no file there: the temporary file is
/// linked to its name, which fails with an
/// [`AlreadyExists`](ErrorKind::AlreadyExists) error, the file there kept,
/// when one appeared at any moment before.
pub fn write_new(path: &Path, contents: &[u8]) -> io::Result<()> {
    publish(path, contents, link_new).map(drop)
}

/// Gives the file `temporary` the name `target` only while nothing has
/// it, by [`place_new`] with a hard link.
fn link_new(temporary: &Path, target: &Path) -> io::Result<bool> {
    place_new(temporary, target, |from, to| fs::hard_link(from, to))
}

/// Gives the file `temporary` the name `target` with `link` only while
/// nothing has it, then drops the temporary name. Where `link` fails for
/// another reason, as hard links do on vfat or some network mounts, the
/// file is copied to `target` by a create that refuses a name anything
/// has; one the copy fails to fill is removed, but a crash during it can
/// leave `target` short.
fn place_new(
    temporary: &Path,
    target: &Path,
    link: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<bool> {
    match link(temporary, target) {
        Err(error) if error.kind() == ErrorKind::AlreadyExists => return Err(error),
        Err(_) => {
            let mut created = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(target)?;
            let copied = fs::File::open(temporary)
                .and_then(|mut from| io::copy(&mut from, &mut created))
                .and_then(|_| created.sync_all());
            // The file made here holds less than all of it: it goes.
            copied.inspect_err(|_| {
                fs::remove_file(target).ok();
            })?;
        }
        Ok(()) => {}
    }
    // The file is made; a temporary name left behind is only clutter.
    fs::remove_file(temporary).ok();
    Ok(true)
}

/// Writes `contents` to a temporary file beside `path`'s target, as
/// [`write_atomic`] says, then hands it and the target to `place`, which
/// puts it there and says whether it did; the temporary file is removed
/// when it did not.
fn publish(
    path: &Path,
    contents: &[u8],
    place: impl FnOnce(&Path, &Path) -> io::Result<bool>,
) -> io::Result<bool> {
    let target = real_path(path);
    let permissions = match fs::symlink_metadata(&target) {
        Ok(meta) if !meta.is_file() => {
            return Err(not_a_file());
        }
        Ok(meta) if meta.permissions().readonly() => {
            return Err(read_only());
        }
        Ok(meta) => Some(meta.permissions()),
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    if let Some(parent) = target
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    let name = target
        .file_name()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "names no file"))?;
    let temporary = temporary_beside(&target, name);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    // Only a file that exists has a mode to protect; a new one gets the default.
    #[cfg(unix)]
    if permissions.is_some() {
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    }
    let written = options.open(&temporary).and_then(|mut file| {
        file.write_all(contents)?;
        file.sync_all()?;
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        place(&temporary, &target)
    });
    if !matches!(written, Ok(true)) {
        fs::remove_file(&temporary).ok();
    }
    written
}

/// A temporary file's path beside `target`, whose file name is `name`:
/// `.name.<pid>-<n>.tmp`, unique among this process's writes.
fn temporary_beside(target: &Path, name: &std::ffi::OsStr) -> PathBuf {
    /// Tells apart the temporary files of writes running at once.
    static NEXT: AtomicU64 = AtomicU64::new(0);
    target.with_file_name(format!(
        ".{}.{}-{}.tmp",
        name.to_string_lossy(),
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

/// The JSON file at `path` as a `T`, or `None` when it is missing or is
/// not one.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// Replaces the file at `path` with `value` as pretty JSON, by
/// [`write_atomic`].
pub fn write_json(path: &Path, value: &impl Serialize) -> io::Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(value)?)
}

/// Where `path` really is: absolute, with every symlink on it followed,
/// dangling ones included, and `.` and `..` folded. Parts that do not exist
/// yet are taken as written. A file tool's path is resolved here and
/// [`write_atomic`] writes here, so the path a tool checks is the one it
/// changes. Past Linux's limit of 40 links, `path` comes back only made
/// absolute, still a link, which the I/O on it refuses.
pub(crate) fn real_path(path: &Path) -> PathBuf {
    const MAX_HOPS: usize = 40;
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut next = path.clone();
    for _ in 0..=MAX_HOPS {
        match follow(&next) {
            Ok(real) => return real,
            Err(link) => next = link,
        }
    }
    path
}

/// `path` with its longest existing start made canonical and the rest
/// folded onto it, or `Err` with the path the first link in the rest
/// leads to.
fn follow(path: &Path) -> Result<PathBuf, PathBuf> {
    let start = path.ancestors().find_map(|ancestor| {
        Some((
            fs::canonicalize(ancestor).ok()?,
            path.strip_prefix(ancestor).ok()?,
        ))
    });
    let (mut out, rest) = start.unwrap_or((PathBuf::new(), path));
    let mut rest = rest.components();
    while let Some(component) = rest.next() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => {
                out.push(other);
                if let Ok(link) = fs::read_link(&out) {
                    out.pop();
                    return Err(out.join(link).join(rest.as_path()));
                }
            }
        }
    }
    Ok(out)
}

/// A model-visible error for an I/O failure on `path`.
pub fn io_error(path: &str, error: io::Error) -> ToolExecutionError {
    let message = format!("{path}: {error}");
    match error.kind() {
        ErrorKind::NotFound => ToolExecutionError::not_found(message),
        ErrorKind::PermissionDenied => ToolExecutionError::permission_denied(message),
        _ => ToolExecutionError::other(message),
    }
}

/// The files `workspace` lists under `root` ([`Workspace::files`]), for a
/// tool to show: a missing `root` is a not-found error, so the model can tell
/// a wrong path from an empty one, and a malformed glob is an
/// invalid-arguments error.
pub(crate) fn listed(
    workspace: &dyn Workspace,
    root: &Path,
    glob: Option<&str>,
    listing: Listing,
) -> Result<Listed, ToolExecutionError> {
    let shown = root.to_string_lossy();
    let missing = || {
        let missing = io::Error::new(ErrorKind::NotFound, "no such file or directory");
        io_error(&shown, missing)
    };
    let files = workspace
        .files(root, glob, listing)
        .map_err(|error| match error.kind() {
            ErrorKind::InvalidInput => ToolExecutionError::invalid_args(error.to_string()),
            ErrorKind::NotFound => missing(),
            _ => io_error(&shown, error),
        })?;
    // Only an empty listing asks whether `root` is there at all.
    if files.files.is_empty()
        && files.failed.is_empty()
        && workspace
            .stat(root)
            .map_err(|error| io_error(&shown, error))?
            == Stat::Missing
    {
        return Err(missing());
    }
    Ok(files)
}

/// Most paths a tool's note on what it could not read names, the most
/// bytes of the paths and reasons it shows, and the most characters of
/// one reason and of one path.
const MAX_UNREAD: usize = 20;
const MAX_UNREAD_BYTES: usize = 4 * 1024;
const MAX_WHY_CHARS: usize = 200;
const MAX_PATH_CHARS: usize = 500;

/// A tool's last line on the paths it could not read, each shown with why,
/// as many as fit [`MAX_UNREAD`] and [`MAX_UNREAD_BYTES`], and how many
/// more: `[could not read 2 paths, so {what}: a (Permission denied), b (…)]`,
/// `what` said of one path, then of several.
pub(crate) fn unread(
    paths: impl ExactSizeIterator<Item = (String, String)>,
    [of_one, of_many]: [&str; 2],
) -> String {
    let count = paths.len();
    let (noun, what) = if count == 1 {
        ("path", of_one)
    } else {
        ("paths", of_many)
    };
    let mut named: Vec<String> = Vec::new();
    let mut bytes = 0;
    for (path, why) in paths.take(MAX_UNREAD) {
        let cut = |text: &str, chars| crate::excerpt(text, None, chars).shown();
        let one = format!(
            "{} ({})",
            cut(&path, MAX_PATH_CHARS),
            cut(&why, MAX_WHY_CHARS)
        );
        // The first always shows, so the note names one at least.
        if !named.is_empty() && bytes + one.len() > MAX_UNREAD_BYTES {
            break;
        }
        bytes += one.len();
        named.push(one);
    }
    if count > named.len() {
        named.push(format!("and {} more", count - named.len()));
    }
    format!(
        "[could not read {count} {noun}, so {what}: {}]",
        named.join(", ")
    )
}

/// `path`, relative to where a tool looked, as the tool shows it: with `./`
/// in front when its first component is `~`, so that a tool given the
/// shown path back reaches this file and not one in the home directory.
pub(crate) fn shown(path: &Path) -> PathBuf {
    match path.starts_with("~") {
        true => Path::new(".").join(path),
        false => path.to_path_buf(),
    }
}

/// What turning `before` into `after` did to the file at `path` (`None`:
/// there was no file before, or there is none after): its lines added and
/// removed, counted by a line diff, that diff as hunks with 3 lines of
/// context, the text before, and the [`FileState`] of each text: the fact a
/// tool that writes files publishes
/// ([`FilesChanged`](rig_core::tool::FilesChanged)).
///
/// ```
/// use rig_core::tool::ChangeKind;
/// use rig_tools::fs::file_change;
///
/// let created = file_change("a.rs", None, Some("one\ntwo\n"));
/// assert_eq!((created.kind, created.added, created.removed), (ChangeKind::Created, 2, 0));
/// let changed = file_change("a.rs", Some("one\ntwo\n"), Some("one\n2\nthree\n"));
/// assert_eq!((changed.kind, changed.added, changed.removed), (ChangeKind::Modified, 2, 1));
/// assert_eq!(
///     changed.unified(),
///     "--- a.rs\n+++ a.rs\n@@ -1,2 +1,3 @@\n one\n-two\n+2\n+three\n"
/// );
/// assert_eq!(changed.after_text().as_deref(), Some("one\n2\nthree\n"));
/// assert_eq!(changed.before.and_then(|before| before.lines), Some(2));
/// let deleted = file_change("a.rs", Some("one\n"), None);
/// assert_eq!((deleted.kind, deleted.removed), (ChangeKind::Deleted, 1));
/// assert_eq!(deleted.unified(), "--- a.rs\n+++ /dev/null\n@@ -1 +0,0 @@\n-one\n");
/// ```
pub fn file_change(path: &str, before: Option<&str>, after: Option<&str>) -> FileChange {
    let mut change = diff(path, before, after);
    change.before_text = before.map(str::to_owned);
    change.before = before.map(|text| FileState::of(text.as_bytes()));
    change.after = after.map(|text| FileState::of(text.as_bytes()));
    change
}

/// Whether `bytes` contains any `\r` not immediately followed by `\n`.
fn has_lone_cr(bytes: &[u8]) -> bool {
    memchr::memchr_iter(b'\r', bytes).any(|at| bytes.get(at + 1) != Some(&b'\n'))
}

/// Byte length of the longest common prefix of `a` and `b`.
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let mut len = 0usize;
    for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        if ca != cb {
            break;
        }
        len += 8;
    }
    let ra = a.get(len..).unwrap_or_default();
    let rb = b.get(len..).unwrap_or_default();
    len + ra.iter().zip(rb).take_while(|(x, y)| x == y).count()
}

/// Byte length of the longest common suffix of `a` and `b`.
fn common_suffix_len(a: &[u8], b: &[u8]) -> usize {
    let mut len = 0usize;
    for (ca, cb) in a.rchunks_exact(8).zip(b.rchunks_exact(8)) {
        if ca != cb {
            break;
        }
        len += 8;
    }
    let ra = a.get(..a.len().saturating_sub(len)).unwrap_or_default();
    let rb = b.get(..b.len().saturating_sub(len)).unwrap_or_default();
    len + ra
        .iter()
        .rev()
        .zip(rb.iter().rev())
        .take_while(|(x, y)| x == y)
        .count()
}

/// Trim identical leading and trailing `\n`-terminated lines outside a 3-line
/// context margin around the changed span, returning `(a_mid, b_mid, skipped_lines)`.
fn trim_unchanged_lines<'a>(a: &'a str, b: &'a str) -> (&'a str, &'a str, usize) {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    if has_lone_cr(ab) || has_lone_cr(bb) {
        return (a, b, 0);
    }
    let p = common_prefix_len(ab, bb);
    // Keep at least 3 full lines of context before the first differing line.
    let prefix_cut = {
        let mut cut = p;
        let mut found = 0usize;
        while found < 4 {
            match ab.get(..cut).and_then(|head| memchr::memrchr(b'\n', head)) {
                Some(nl) => {
                    cut = nl;
                    found += 1;
                }
                None => {
                    cut = 0;
                    break;
                }
            }
        }
        if found == 4 { cut + 1 } else { 0 }
    };
    let prefix_lines = if prefix_cut == 0 {
        0
    } else {
        ab.get(..prefix_cut)
            .map_or(0, |head| memchr::memchr_iter(b'\n', head).count())
    };
    let a_tail = a.get(prefix_cut..).unwrap_or_default();
    let b_tail = b.get(prefix_cut..).unwrap_or_default();
    let s = common_suffix_len(a_tail.as_bytes(), b_tail.as_bytes());
    let suf = a_tail
        .as_bytes()
        .get(a_tail.len().saturating_sub(s)..)
        .unwrap_or_default();
    // Keep at least 3 full lines of context after the last differing line.
    let drop_suffix = memchr::memchr_iter(b'\n', suf)
        .nth(3)
        .and_then(|nl| suf.len().checked_sub(nl + 1))
        .unwrap_or(0);
    let a_mid = a_tail
        .get(..a_tail.len().saturating_sub(drop_suffix))
        .unwrap_or_default();
    let b_mid = b_tail
        .get(..b_tail.len().saturating_sub(drop_suffix))
        .unwrap_or_default();
    (a_mid, b_mid, prefix_lines)
}

/// [`file_change`] without the text before and the states, for a caller
/// that has them.
pub(crate) fn diff(path: &str, before: Option<&str>, after: Option<&str>) -> FileChange {
    let (a, b) = (before.unwrap_or_default(), after.unwrap_or_default());
    if a == b {
        return match (before, after) {
            (_, None) => FileChange::deleted(path, 0),
            (None, Some(_)) => FileChange::created(path, 0),
            (Some(_), Some(_)) => FileChange::modified(path, 0, 0),
        };
    }
    let (a_mid, b_mid, line_offset) = match (before, after) {
        (Some(a), Some(b)) => trim_unchanged_lines(a, b),
        _ => (a, b, 0),
    };
    // Past the deadline the diff is still exact, only less minimal.
    let diff = similar::TextDiff::configure()
        .timeout(Duration::from_millis(100))
        .diff_lines(a_mid, b_mid);
    let groups = diff.grouped_ops(3);
    let mut hunks = Vec::with_capacity(groups.len());
    let (mut added, mut removed) = (0usize, 0usize);
    for ops in &groups {
        if let Some((built, hunk_added, hunk_removed)) = hunk(&diff, ops, line_offset) {
            added += hunk_added;
            removed += hunk_removed;
            hunks.push(built);
        }
    }
    let mut change = match (before, after) {
        (_, None) => FileChange::deleted(path, removed),
        (None, Some(_)) => FileChange::created(path, added),
        (Some(_), Some(_)) => FileChange::modified(path, added, removed),
    };
    change.hunks = hunks;
    change
}

/// The hunk `ops`, a group of [`similar::TextDiff::grouped_ops`], spans,
/// together with its added and removed line counts.
fn hunk(
    diff: &similar::TextDiff<'_, '_, str>,
    ops: &[similar::DiffOp],
    line_offset: usize,
) -> Option<(Hunk, usize, usize)> {
    let (first, last) = (ops.first()?, ops.last()?);
    let span = |start: usize, end: usize| Lines {
        start: start + line_offset + 1,
        count: end.saturating_sub(start),
    };
    let capacity: usize = ops
        .iter()
        .map(|op| match *op {
            similar::DiffOp::Equal { len, .. }
            | similar::DiffOp::Delete { old_len: len, .. }
            | similar::DiffOp::Insert { new_len: len, .. } => len,
            similar::DiffOp::Replace {
                old_len, new_len, ..
            } => old_len.saturating_add(new_len),
        })
        .sum();
    let mut lines = Vec::with_capacity(capacity);
    let (mut added, mut removed) = (0usize, 0usize);
    for op in ops {
        for change in diff.iter_changes(op) {
            let text = change.value().to_owned();
            lines.push(match change.tag() {
                similar::ChangeTag::Equal => HunkLine::Same(text),
                similar::ChangeTag::Delete => {
                    removed += 1;
                    HunkLine::Removed(text)
                }
                similar::ChangeTag::Insert => {
                    added += 1;
                    HunkLine::Added(text)
                }
            });
        }
    }
    Some((
        Hunk {
            old: span(first.old_range().start, last.old_range().end),
            new: span(first.new_range().start, last.new_range().end),
            lines,
        },
        added,
        removed,
    ))
}

/// What a file held before a tool changed it.
#[derive(Default)]
pub(crate) struct Previous {
    /// Its text, any bytes that are not UTF-8 replaced, to diff; empty when
    /// it was not read.
    pub(crate) text: String,
    /// Whether [`text`](Self::text) is the file exactly: it was read and is
    /// UTF-8.
    pub(crate) exact: bool,
    /// The file, when it is a regular file.
    pub(crate) state: Option<FileState>,
}

impl Previous {
    /// A file that held `bytes`.
    pub(crate) fn of(bytes: Vec<u8>) -> Self {
        let state = Some(FileState::of(&bytes));
        let (text, exact) = match String::from_utf8(bytes) {
            Ok(text) => (text, true),
            Err(error) => (String::from_utf8_lossy(error.as_bytes()).into(), false),
        };
        Self { text, exact, state }
    }

    /// What a [`read`](Workspace::read) of a file with a limit of
    /// [`MAX_FILE_BYTES`](crate::MAX_FILE_BYTES) found: `None` when there
    /// is no file; one with only its size when it is larger; one with no
    /// state when it is no regular file or could not be read.
    pub(crate) fn read(read: io::Result<Contents>) -> Option<Self> {
        match read {
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Ok(contents) if contents.size > crate::MAX_FILE_BYTES => {
                Some(Self::unread(contents.size))
            }
            Ok(contents) => Some(Self::of(contents.bytes)),
            Err(_) => Some(Self::default()),
        }
    }

    /// A file of `size` bytes that was not read.
    pub(crate) fn unread(size: u64) -> Self {
        Self {
            text: String::new(),
            exact: false,
            state: Some(FileState::unread(size)),
        }
    }

    /// The change from this file (`None`: none) to `after` (`None`: removed):
    /// a [`file_change`] with this file's own state and text (none unless
    /// [`exact`](Self::exact)), and the state of the bytes `after` holds.
    pub(crate) fn change(this: Option<Self>, path: &str, after: Option<&[u8]>) -> FileChange {
        let text = after.map(String::from_utf8_lossy);
        let before = this.as_ref().map(|it| it.text.as_str());
        let mut change = diff(path, before, text.as_deref());
        change.after = after.map(FileState::of);
        if let Some(this) = this {
            change.before = this.state;
            change.before_text = this.exact.then_some(this.text);
        }
        change
    }
}

#[cfg(test)]
mod tests;
