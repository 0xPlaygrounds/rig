//! Forking an agent's log: [`Writer::fork_log`](crate::Writer::fork_log)
//! starts a log as a copy of another, up to a turn boundary.
//! The copied records keep their stamps, so [`as_of`](crate::as_of),
//! [`history`](crate::history) and
//! [`summarized_in_log`](crate::summarized_in_log) read the copy as they
//! read its source.

use std::io;

use rig_core::conversation::{Change, Conversation, Lineage, MessageId};

use std::collections::{BTreeMap, BTreeSet};

use crate::blobs::{load_images_with, messages_mut, put_blob, read_blob};
use crate::format::{Body, Header, LogLines, Meta, Out, parse, write};
use crate::session::{log_lines, read_header};
use crate::{SessionError, Stamp, Store};

/// The kind of the aside that keeps a message its agent accepted until the
/// agent is given it, its value the message.
pub const INBOX: &str = "rig.inbox";

/// As [`INBOX`], of a message its agent did not accept yet: a restart brings
/// it back to be judged.
pub const INBOX_HELD: &str = "rig.inbox.held";

/// Ends `bytes`, a fork's log that holds `copy` so far, from the stamp
/// `next` on: takes out the messages kept for the source's agent, which are
/// the source's to deliver, and saves the fork's own `values`. The next free
/// number of a record.
pub(crate) fn end_copy(
    bytes: &mut Vec<u8>,
    mut next: Stamp,
    copy: &Conversation,
    values: BTreeMap<String, serde_json::Value>,
) -> io::Result<u64> {
    let mut add = |record: Out<'_>| -> io::Result<()> {
        write(bytes, next, None, record)?;
        next.seq += 1;
        next.n += 1;
        Ok(())
    };
    let waits = |kind: &str| [INBOX, INBOX_HELD].contains(&kind);
    for (id, _) in copy.asides().filter(|(_, it)| waits(&it.kind)) {
        add(Out::Change(&Change::Aside { id, aside: None }))?;
    }
    for (key, value) in values {
        let value = Some(value);
        add(Out::Meta(&Meta::State { key, value }))?;
    }
    Ok(next.n)
}

/// Whether `conversation` is at a turn boundary: no turn runs, no tool
/// call waits for its result, and the model owes no answer.
pub fn at_rest(conversation: &Conversation) -> bool {
    let ended = conversation.turns().next_back();
    !conversation.awaits_model()
        && conversation.pending_calls().is_empty()
        && ended.is_none_or(|(_, turn)| turn.end.is_some())
}

/// A historical cut, validated against the source log before copying.
#[derive(Clone, Copy, Debug)]
pub enum ForkPoint {
    /// The last resting state at or before this message, or the end.
    Through(Option<MessageId>),
    /// An exact resting record of this log lineage, including its header at sequence zero.
    Checkpoint {
        /// The source log lineage.
        lineage: Lineage,
        /// The last included record.
        seq: u64,
    },
}

pub(crate) struct Prefix<'a> {
    pub header: Stamp,
    pub lineage: Lineage,
    pub seq: u64,
    pub has_retirement: bool,
    pub records: &'a [u8],
}

pub(crate) fn prefix<'a>(
    name: &str,
    lines: &'a LogLines,
    point: ForkPoint,
) -> Result<Prefix<'a>, SessionError> {
    let invalid = || io::Error::other(format!("invalid fork point in `{name}`"));
    let mut records = lines.iter();
    let (_, start, first) = records.next().ok_or_else(invalid)?;
    let (stamp, header) = read_header(name, first)?;
    if let ForkPoint::Checkpoint { lineage, .. } = point
        && lineage != header.lineage
    {
        return Err(invalid().into());
    }
    let mut conversation = Conversation::new();
    let mut held = false;
    let mut first_retirement = None;
    let (mut cut, mut seq) = (start, stamp.seq);
    for (line, end, bytes) in records {
        if matches!(point, ForkPoint::Checkpoint { seq: target, .. } if seq == target) {
            break;
        }
        let (at, body) = parse(bytes).map_err(|why| SessionError::record(name, line, why))?;
        if matches!(body, Body::Meta(Meta::Retired)) {
            first_retirement.get_or_insert(end);
        }
        if let Body::Change(change) = body {
            conversation
                .apply(&change)
                .map_err(|why| SessionError::record(name, line, why))?;
        }
        match point {
            ForkPoint::Checkpoint { seq: target, .. } => {
                if at.seq != target {
                    continue;
                }
                if !at_rest(&conversation) {
                    return Err(invalid().into());
                }
            }
            ForkPoint::Through(through) => {
                if let Some(id) = through {
                    let last = conversation.entries().next_back().map(|entry| entry.id);
                    if last != Some(id) && (held || conversation.index_of(id).is_some()) {
                        break;
                    }
                    held |= last == Some(id);
                }
                if !at_rest(&conversation) {
                    continue;
                }
            }
        }
        (cut, seq) = (end, at.seq);
    }
    match point {
        ForkPoint::Checkpoint { seq: target, .. } if seq != target => return Err(invalid().into()),
        ForkPoint::Through(Some(id)) if !held && conversation.index_of(id).is_none() => {
            let why = format!("the log `{name}` holds no message {id:?}");
            return Err(io::Error::new(io::ErrorKind::NotFound, why).into());
        }
        _ => {}
    }
    let start = usize::try_from(start).map_err(io::Error::other)?;
    let records = lines.prefix(cut).get(start..).ok_or_else(invalid)?;
    Ok(Prefix {
        header: Stamp {
            t: rig_core::now_ms(),
            ..stamp
        },
        lineage: header.lineage,
        seq,
        has_retirement: first_retirement.is_some_and(|end| end <= cut),
        records,
    })
}

/// Copies one agent's turn-safe history and its referenced blobs into an empty
/// destination store. Only the supplied portable saved settings are retained.
pub fn extract(
    source: &dyn Store,
    destination: &dyn Store,
    (from, to): (&str, &str),
    through: Option<MessageId>,
    settings: BTreeMap<String, serde_json::Value>,
) -> Result<(), SessionError> {
    if !destination.logs()?.is_empty() {
        return Err(io::Error::other("the destination store already holds logs").into());
    }
    let lines = log_lines(source, from)?;
    let (mut stamp, records): (Stamp, &[u8]) = match (lines.as_ref(), through) {
        (Some(lines), _) => {
            let selected = prefix(from, lines, ForkPoint::Through(through))?;
            (selected.header, selected.records)
        }
        (None, None) => (
            Stamp {
                t: rig_core::now_ms(),
                ..Stamp::default()
            },
            &[],
        ),
        (None, Some(_)) => {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no source log `{from}` for fork"),
            )
            .into());
        }
    };
    let header = Meta::Header(Header::new(to, None));
    let mut bytes = Vec::new();
    write(&mut bytes, stamp, None, Out::Meta(&header)).map_err(io::Error::from)?;
    let mut blobs = BTreeSet::new();
    let mut copy = Conversation::new();
    for (line, _, record) in crate::format::records(records) {
        let (at, body) = parse(record).map_err(|why| SessionError::record(from, line + 1, why))?;
        let Body::Change(mut record) = body else {
            continue;
        };
        copy.apply(&record)
            .map_err(|why| SessionError::record(from, line + 1, why))?;
        stamp = Stamp {
            seq: stamp.seq + 1,
            ..at
        };
        // Serialize the original before visiting its images in place. Blob
        // failures still take precedence and the log is published last.
        let written = write(
            &mut bytes,
            stamp,
            record.by.as_ref(),
            Out::Change(&record.change),
        );
        messages_mut(&mut record.change, &mut |message| {
            load_images_with(message, |name| {
                if !blobs.contains(name) {
                    put_blob(destination, name, &read_blob(source, name)?)?;
                    blobs.insert(name.to_owned());
                }
                Ok(Vec::new())
            })
        })?;
        written.map_err(io::Error::from)?;
    }
    stamp.seq += 1;
    stamp.n += 1;
    let settings = settings.into_iter().filter(|(_, value)| !value.is_null());
    end_copy(&mut bytes, stamp, &copy, settings.collect())?;
    crate::writer::refused(to, destination.replace_log(to, 0, &bytes))
}

#[cfg(test)]
mod tests;
