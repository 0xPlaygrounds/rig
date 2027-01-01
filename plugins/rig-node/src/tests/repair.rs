//! A journal that a crash cut off in its last record, and damaged ones.

use super::*;
use crate::journal::torn;

fn open(path: &Path) -> io::Result<Journal> {
    Journal::open(path, "remote".into(), "s".into())
}

/// A journal whose last record is the start of a tool call.
fn written(path: &Path) -> io::Result<Vec<u8>> {
    let mut journal = open(path)?;
    let op = submit("go");
    journal.append("a", Some(("peer".into(), op)), "prompt", "go".into())?;
    let text = json!({"run": "r", "call": "same", "tool": "act", "arguments_json": "{}"});
    journal.append("a", None, "started", text.to_string())?;
    drop(journal);
    std::fs::read(path)
}

fn kinds(journal: &Journal) -> Vec<String> {
    let read = Op::Read { after: None };
    match journal.check("peer", &target("a"), &read, Vec::new()) {
        Some(Reply::Snapshot { events, .. }) => events.into_iter().map(|e| e.kind).collect(),
        _ => Vec::new(),
    }
}

#[test]
fn a_record_cut_at_any_byte_is_dropped_and_kept_aside() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let whole = written(&dir.path().join("whole"))?;
    let body = whole.get(..whole.len() - 1).unwrap_or_default();
    let start = body
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |at| at + 1);
    let mut wrong = Vec::new();
    for cut in start..whole.len() {
        let path = dir.path().join(format!("cut{cut}"));
        let (left, right) = (whole.get(..cut), whole.get(start..cut));
        std::fs::write(&path, left.unwrap_or_default())?;
        let mut journal = open(&path)?;
        let said = journal.dropped == (cut > start)
            && kinds(&journal) == ["prompt", "uncertain"]
            && journal.interrupted == [("a".to_owned(), Vec::new())];
        // The next record stands on a line of its own.
        journal.append("a", None, "repaired", String::new())?;
        drop(journal);
        let again = open(&path)?;
        let kept = std::fs::read(torn(&path)).unwrap_or_default();
        let mut expected = right.unwrap_or_default().to_vec();
        if cut > start {
            expected.push(b'\n');
        }
        if !said
            || again.dropped
            || kinds(&again) != ["prompt", "uncertain", "repaired"]
            || kept != expected
        {
            wrong.push(cut);
        }
    }
    match wrong.as_slice() {
        [] => Ok(()),
        wrong => Err(io::Error::other(format!("not repaired: cut at {wrong:?}"))),
    }
}

#[test]
fn other_damage_is_refused_and_changes_nothing() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let whole = written(&dir.path().join("whole"))?;
    let mut first = whole.clone();
    if let Some(byte) = first.first_mut() {
        *byte = b'#';
    }
    let mut first_and_last = first.clone();
    first_and_last.pop();
    let mut ended = whole.clone();
    ended.truncate(whole.len() - 9);
    ended.push(b'\n');
    let damaged = [
        ("middle", first),
        ("middle and last", first_and_last),
        ("last with its newline", ended),
    ];
    for (what, bytes) in damaged {
        let path = dir.path().join(what);
        std::fs::write(&path, &bytes)?;
        if open(&path).is_ok() || std::fs::read(&path)? != bytes || torn(&path).exists() {
            return Err(io::Error::other(format!("{what}: opened or changed")));
        }
    }
    Ok(())
}
