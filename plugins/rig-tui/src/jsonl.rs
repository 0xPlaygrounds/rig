//! Files of one JSON value per line, such as the prompt history, which
//! only grows, and the notices a reload keeps for the next build: values
//! are appended or written whole, and `tail` reads the newest back. A
//! file is one of the view's in a
//! [`PluginData`](rig_harness::prelude::PluginData) place.

use std::fmt;
use std::io;
use std::sync::Arc;

use bevy_log::warn;
use rig_harness::prelude::Files;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// A file of values: its name in a plugin's files.
#[derive(Clone)]
pub(crate) struct Kept(pub(crate) Arc<dyn Files>, pub(crate) &'static str);

impl fmt::Display for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.1)
    }
}

/// `values`, one per line.
fn lines<'a, T: Serialize + 'a>(values: impl IntoIterator<Item = &'a T>) -> String {
    values
        .into_iter()
        .filter_map(|value| serde_json::to_string(value).ok())
        .map(|line| line + "\n")
        .collect()
}

/// Appends `values` to `file`, one per line.
pub(crate) fn append<'a, T: Serialize + 'a>(
    file: &Kept,
    values: impl IntoIterator<Item = &'a T>,
) -> io::Result<()> {
    let payload = lines(values);
    if payload.is_empty() {
        return Ok(());
    }
    file.0.append_file(file.1, payload.as_bytes())
}

/// What `file` holds, a missing one holding nothing.
fn read(file: &Kept) -> io::Result<Vec<u8>> {
    match file.0.read_file(file.1) {
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        read => read,
    }
}

/// How many bytes `file` holds: where the next append to it starts.
pub(crate) fn len(file: &Kept) -> io::Result<usize> {
    read(file).map(|had| had.len())
}

/// Leaves `file` as an append of `values` at `from`, its length before an
/// append that failed, would have: what that append left after `from` is
/// completed when `values` start with it on a line of their own, and is
/// replaced by them otherwise, as when they changed since or are none now.
/// A file shorter than `from` gets them all. Nothing before `from` is read
/// as theirs, and they start on a new line.
pub(crate) fn append_rest<'a, T: Serialize + 'a>(
    file: &Kept,
    values: impl IntoIterator<Item = &'a T>,
    from: usize,
) -> io::Result<()> {
    let payload = lines(values);
    let payload = payload.as_bytes();
    let had = read(file)?;
    let (before, left) = had.split_at_checked(from).unwrap_or((&had, &[]));
    let broken = before.last().is_some_and(|last| *last != b'\n');
    let rest = payload.strip_prefix(left).filter(|_| !broken);
    match rest {
        Some([]) => Ok(()),
        Some(rest) if had.len() >= from => file.0.append_file(file.1, rest),
        _ if left.is_empty() && payload.is_empty() => Ok(()),
        _ => {
            let line: &[u8] = if broken && !payload.is_empty() {
                b"\n"
            } else {
                b""
            };
            file.0.write_file(file.1, &[before, line, payload].concat())
        }
    }
}

/// Replaces `file` with `values`, one per line.
pub(crate) fn write<'a, T: Serialize + 'a>(
    file: &Kept,
    values: impl IntoIterator<Item = &'a T>,
) -> io::Result<()> {
    file.0.write_file(file.1, lines(values).as_bytes())
}

/// The last `kept` values of `file`, oldest first, skipping lines that do
/// not read; the file is rewritten with them when it grew past twice that.
pub(crate) fn tail<T: Serialize + DeserializeOwned>(file: &Kept, kept: usize) -> Vec<T> {
    let Ok(bytes) = file.0.read_file(file.1) else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let values: Vec<T> = lines
        .into_iter()
        .skip(total.saturating_sub(kept))
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    if total > 2 * kept
        && let Err(failure) = file.0.write_file(file.1, self::lines(&values).as_bytes())
    {
        warn!("could not trim {file}: {failure}");
    }
    values
}
