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

/// What `file` holds, a missing one holding nothing.
fn read(file: &Kept) -> io::Result<Vec<u8>> {
    match file.0.read_file(file.1) {
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        read => read,
    }
}

/// What a failed append to a JSONL file left behind, so a retry can
/// reconcile only the exact byte range that attempt wrote without
/// overwriting lines another session appended in between.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FailedAppend {
    from: usize,
    left: Vec<u8>,
}

/// Append the current values. A retry owns only a verified prefix of its
/// previous attempt. Complete that prefix in place or remove it, preserving
/// any bytes another session has since appended.
pub(crate) fn append<'a, T: Serialize + 'a>(
    file: &Kept,
    values: impl IntoIterator<Item = &'a T>,
    failed: &mut Option<FailedAppend>,
) -> io::Result<()> {
    let mut sent = lines(values).into_bytes();
    if sent.is_empty() && failed.is_none() {
        return Ok(());
    }
    let had = read(file)?;
    if let Some(previous) = failed
        && !previous.left.is_empty()
        && let Some((before, tail)) = had.split_at_checked(previous.from)
        && let Some(after) = tail.strip_prefix(previous.left.as_slice())
    {
        let payload = sent.as_slice();
        if after.is_empty()
            && !unfinished(before)
            && let Some(rest) = payload.strip_prefix(previous.left.as_slice())
        {
            if rest.is_empty() {
                return Ok(());
            }
            return file.0.append_file(file.1, rest).inspect_err(|_| {
                previous.observe(file, payload, 0);
            });
        }
        let next = if after.is_empty() { payload } else { after };
        let first = separator(before, next);
        let last = separator(after, payload);
        return file
            .0
            .write_file(file.1, &[before, first, after, last, payload].concat());
    }
    if sent.is_empty() {
        return Ok(());
    }
    // Only retries repair a missing line ending.
    let gap = failed.is_some() && unfinished(&had);
    if gap {
        sent.insert(0, b'\n');
    }
    let from = had.len();
    drop(had);
    file.0.append_file(file.1, &sent).inspect_err(|_| {
        let mut attempt = FailedAppend {
            from,
            left: Vec::new(),
        };
        attempt.observe(file, &sent, usize::from(gap));
        *failed = Some(attempt);
    })
}

impl FailedAppend {
    /// Never claim the separating newline as part of the payload.
    fn observe(&mut self, file: &Kept, sent: &[u8], gap: usize) {
        if let Ok(now) = read(file)
            && let Some(tail) = now.get(self.from..)
            && sent.starts_with(tail)
            && let Some(payload) = tail.get(gap..)
        {
            self.from += gap;
            self.left = payload.to_vec();
        }
    }
}

fn unfinished(bytes: &[u8]) -> bool {
    !bytes.is_empty() && !bytes.ends_with(b"\n")
}

fn separator(before: &[u8], after: &[u8]) -> &'static [u8] {
    if unfinished(before) && !after.is_empty() && !after.starts_with(b"\n") {
        b"\n"
    } else {
        b""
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
