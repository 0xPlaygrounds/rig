//! Forking an agent's log: [`Writer::fork_log`](crate::Writer::fork_log)
//! starts a log as a copy of another, up to a turn boundary ([`turn_cut`]).
//! The copied records keep their stamps, so [`as_of`](crate::as_of),
//! [`history`](crate::history) and
//! [`summarized_in_log`](crate::summarized_in_log) read the copy as they
//! read its source.

use std::io;

use rig_core::conversation::{Conversation, Lineage, MessageId};

use std::collections::{BTreeMap, BTreeSet};

use crate::blobs::{load_images_with, messages_mut, put_blob, read_blob};
use crate::format::{Body, Header, LogLines, Meta, Out, parse, stamp_of, write};
use crate::session::{log_lines, read_header};
use crate::{SessionError, Stamp, Store};

/// Whether `conversation` is at a turn boundary: no turn runs, no tool
/// call waits for its result, and the model owes no answer.
pub fn at_rest(conversation: &Conversation) -> bool {
    let ended = conversation.turns().next_back();
    !conversation.awaits_model()
        && conversation.pending_calls().is_empty()
        && ended.is_none_or(|(_, turn)| turn.end.is_some())
}

/// How many bytes of `lines`, the log `name`, a copy of it up to a turn
/// boundary at or before message `through` keeps: through the last record
/// after which the conversation is at rest and holds nothing after
/// `through` (every record with `None`); the header alone when there is
/// none. A user message that asks for a turn is at no boundary, so a cut
/// through it is just before it.
///
/// # Errors
///
/// When the log does not read, or never held `through`.
pub(crate) fn turn_cut(
    name: &str,
    lines: &LogLines,
    through: Option<MessageId>,
) -> Result<u64, SessionError> {
    let mut records = lines.iter();
    let Some((_, mut cut, first)) = records.next() else {
        return Ok(0);
    };
    read_header(name, first)?;
    let refuse = |line, why| SessionError::record(name, line, why);
    let mut conversation = Conversation::new();
    let mut held = false;
    for (line, end, bytes) in records {
        if let (_, Body::Change(recorded)) = parse(bytes).map_err(|why| refuse(line, why))? {
            conversation
                .apply(&recorded)
                .map_err(|error| refuse(line, error.to_string()))?;
        }
        if let Some(through) = through {
            let last = conversation.entries().next_back().map(|entry| entry.id);
            if last != Some(through) && (held || conversation.index_of(through).is_some()) {
                break;
            }
            held |= last == Some(through);
        }
        if at_rest(&conversation) {
            cut = end;
        }
    }
    match through {
        Some(through) if !held && conversation.index_of(through).is_none() => {
            let why = format!("the log `{name}` holds no message {through:?}");
            Err(io::Error::new(io::ErrorKind::NotFound, why).into())
        }
        _ => Ok(cut),
    }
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
    pub records: &'a [u8],
}

pub(crate) fn prefix<'a>(
    name: &str,
    lines: &'a LogLines,
    point: ForkPoint,
) -> Result<Prefix<'a>, SessionError> {
    let invalid = || io::Error::other(format!("invalid fork point in `{name}`"));
    let Some((_, start, first)) = lines.iter().next() else {
        return Err(invalid().into());
    };
    let (stamp, header) = read_header(name, first)?;
    let cut = match point {
        ForkPoint::Through(id) => turn_cut(name, lines, id)?,
        ForkPoint::Checkpoint { lineage, seq } => {
            if lineage != header.lineage {
                return Err(invalid().into());
            }
            let mut conversation = Conversation::new();
            let mut cut = None;
            for (line, end, bytes) in lines.iter() {
                let (at, body) =
                    parse(bytes).map_err(|why| SessionError::record(name, line, why))?;
                if let Body::Change(change) = body {
                    conversation
                        .apply(&change)
                        .map_err(|error| SessionError::record(name, line, error.to_string()))?;
                }
                if at.seq == seq {
                    cut = at_rest(&conversation).then_some(end);
                    break;
                }
            }
            cut.ok_or_else(invalid)?
        }
    };
    let seq = lines
        .iter()
        .find(|(_, end, _)| *end == cut)
        .and_then(|(_, _, bytes)| stamp_of(bytes).ok())
        .ok_or_else(invalid)?
        .0
        .seq;
    let start = usize::try_from(start).map_err(io::Error::other)?;
    let records = lines.prefix(cut).get(start..).ok_or_else(invalid)?;
    Ok(Prefix {
        header: Stamp {
            t: rig_core::now_ms(),
            ..stamp
        },
        lineage: header.lineage,
        seq,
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
    let blobs = std::cell::RefCell::new(BTreeSet::new());
    for (line, _, record) in LogLines::parse(records.to_vec()).iter() {
        let (at, body) = parse(record).map_err(|why| SessionError::record(from, line + 1, why))?;
        let Body::Change(original) = body else {
            continue;
        };
        let mut change = original.clone();
        messages_mut(&mut change.change, &mut |message| {
            load_images_with(message, &|name| {
                // The visitor only needs to collect the referenced names.
                if !blobs.borrow().contains(name) {
                    let data = read_blob(source, name)?;
                    put_blob(destination, name, &data)?;
                    blobs.borrow_mut().insert(name.to_owned());
                }
                Ok(Vec::new())
            })
        })?;
        stamp = Stamp {
            seq: stamp.seq + 1,
            ..at
        };
        write(
            &mut bytes,
            stamp,
            original.by.as_ref(),
            Out::Change(&original.change),
        )
        .map_err(io::Error::from)?;
    }
    for (key, value) in settings.into_iter().filter(|(_, value)| !value.is_null()) {
        stamp.seq += 1;
        stamp.n += 1;
        write(
            &mut bytes,
            stamp,
            None,
            Out::Meta(&Meta::State {
                key,
                value: Some(value),
            }),
        )
        .map_err(io::Error::from)?;
    }
    crate::writer::refused(to, destination.replace_log(to, 0, &bytes))
}

#[cfg(test)]
mod tests;
