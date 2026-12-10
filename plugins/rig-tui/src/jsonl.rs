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

/// Appends `values` to `file`, one per line, returning the exact byte range
/// left behind when the append fails.
pub(crate) fn append_tracked<'a, T: Serialize + 'a>(
    file: &Kept,
    values: impl IntoIterator<Item = &'a T>,
) -> Result<(), (io::Error, Option<FailedAppend>)> {
    let payload = lines(values);
    if payload.is_empty() {
        return Ok(());
    }
    let from = read(file).map_err(|failure| (failure, None))?.len();
    let payload = payload.as_bytes();
    if let Err(failure) = file.0.append_file(file.1, payload) {
        let left = read(file)
            .ok()
            .and_then(|had| {
                had.get(from..)
                    .filter(|tail| payload.starts_with(tail))
                    .map(<[u8]>::to_vec)
            })
            .unwrap_or_default();
        return Err((failure, Some(FailedAppend { from, left })));
    }
    Ok(())
}

/// Appends `payload` to `file`, starting on a new line when `had` does not
/// end with one, and updates `failed` with the exact payload prefix left
/// behind if that append fails.
fn append_clean_retry(
    file: &Kept,
    had: &[u8],
    payload: &[u8],
    failed: &mut FailedAppend,
) -> io::Result<()> {
    if payload.is_empty() {
        return Ok(());
    }
    let needs_nl = had.last().is_some_and(|last| *last != b'\n');
    let sent: Vec<u8> = if needs_nl {
        [b"\n".as_slice(), payload].concat()
    } else {
        payload.to_vec()
    };
    let from = had.len();
    file.0.append_file(file.1, &sent).inspect_err(|_| {
        failed.left.clear();
        if let Ok(after) = read(file)
            && let Some(tail) = after.get(from..)
            && sent.starts_with(tail)
        {
            if needs_nl {
                if let Some(rest) = tail.strip_prefix(b"\n") {
                    failed.from = from + 1;
                    failed.left = rest.to_vec();
                }
            } else {
                failed.from = from;
                failed.left = tail.to_vec();
            }
        }
    })
}

/// Reconciles `failed` against `file` and saves `values` without deleting
/// lines another session appended since the failure. Only the exact byte
/// range recorded in `failed` is completed or spliced out; when that range
/// is empty or can no longer be verified, existing bytes stay untouched and
/// `values` are appended cleanly on a new line.
pub(crate) fn append_rest<'a, T: Serialize + 'a>(
    file: &Kept,
    values: impl IntoIterator<Item = &'a T>,
    failed: &mut FailedAppend,
) -> io::Result<()> {
    let payload = lines(values);
    let payload = payload.as_bytes();
    let had = read(file)?;
    let end = failed.from.saturating_add(failed.left.len());
    if failed.left.is_empty() || had.get(failed.from..end) != Some(failed.left.as_slice()) {
        return append_clean_retry(file, &had, payload, failed);
    }
    let before = had.get(..failed.from).unwrap_or_default();
    let after = had.get(end..).unwrap_or_default();
    let broken = before.last().is_some_and(|last| *last != b'\n');
    if after.is_empty() {
        let rest = payload
            .strip_prefix(failed.left.as_slice())
            .filter(|_| !broken);
        return match rest {
            Some([]) => Ok(()),
            Some(rest) => file.0.append_file(file.1, rest).inspect_err(|_| {
                if let Ok(now) = read(file)
                    && let Some(tail) = now.get(failed.from..)
                    && payload.starts_with(tail)
                {
                    failed.left = tail.to_vec();
                }
            }),
            None => {
                let line: &[u8] = if broken && !payload.is_empty() {
                    b"\n"
                } else {
                    b""
                };
                file.0.write_file(file.1, &[before, line, payload].concat())
            }
        };
    }
    // Another session appended `after` past our partial write: splice out
    // only our verified partial range, preserving `before` and `after` verbatim.
    let sep_before: &[u8] = if broken && !after.starts_with(b"\n") {
        b"\n"
    } else {
        b""
    };
    let sep_after: &[u8] = if !payload.is_empty() && after.last().is_some_and(|last| *last != b'\n')
    {
        b"\n"
    } else {
        b""
    };
    file.0.write_file(
        file.1,
        &[before, sep_before, after, sep_after, payload].concat(),
    )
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
