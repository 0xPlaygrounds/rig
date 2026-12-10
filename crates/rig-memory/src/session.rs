//! Reading a session back ([`Session`]), saving to it without a running
//! [`Writer`](crate::Writer) ([`load`], [`save`]), and one log's history
//! ([`history`], [`as_of`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::ops::ControlFlow;

use rig_core::conversation::{ChangeRecord, Conversation, Lineage};
use serde_json::Value;

use crate::blobs::{BLOBS, load_images_with, messages_mut, named_blobs, put_blob, read_blob};
use crate::format::{Body, Header, LogLines, Meta, SESSION, parse, stamp_of};
use crate::store::now;
use crate::writer::Book;
use crate::{
    AsyncStore, FORMAT, LogRewrite, Repair, Replica, SessionError, Stamp, Store, check_log_name,
};

/// A session as its logs left it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Session {
    /// Its agents, in the order their logs were started.
    pub agents: Vec<SavedAgent>,
    /// The session's own saved values by key: the [`SESSION`] log's.
    pub saved: BTreeMap<String, Value>,
    /// What reading it repaired or worked around.
    pub repairs: Vec<Repair>,
    /// Where each log ended when the session was read or last saved, so a
    /// save refuses a store that moved on.
    pub(crate) ends: BTreeMap<String, End>,
}

/// Where a log ends: its lineage and the `seq` after its last record. A
/// write or a rewrite of the log changes it.
pub(crate) type End = (Lineage, u64);

/// An agent as its log left it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SavedAgent {
    /// Its id, the name of its log.
    pub id: String,
    /// The id of the agent that spawned it, if any.
    pub parent: Option<String>,
    /// When its log was started, in milliseconds since the Unix epoch.
    pub started_ms: u64,
    /// Its conversation, continuing its log: its lineage the log's, its
    /// revision the number of changes the log holds.
    pub conversation: Conversation,
    /// The newest value of each of its saved values, by key.
    pub saved: BTreeMap<String, Value>,
    /// Whether it is gone for good: a restore skips it, and the agents it
    /// spawned.
    pub retired: bool,
    /// Who rewrote its log in place, and when, oldest first.
    pub rewrites: Vec<LogRewrite>,
}

/// A log [`Session::read_lenient`] could not read.
#[derive(Debug)]
pub struct Unreadable {
    /// Its name: an agent's id, or [`SESSION`].
    pub log: String,
    /// Why it could not be read.
    pub error: SessionError,
}

/// One record of a log, as [`history`] reads it.
#[derive(Clone, Debug, PartialEq)]
pub enum LogRecord {
    /// A change of the conversation, its `at` the time it was written.
    Change(ChangeRecord),
    /// A saved value set, or with `None` removed.
    Saved {
        /// Its key.
        key: String,
        /// Its value.
        value: Option<Value>,
    },
    /// The agent is gone for good.
    Retired,
}

/// A log read and folded.
#[derive(Default)]
pub(crate) struct Folded {
    pub name: String,
    pub header: Header,
    pub started_ms: u64,
    pub conversation: Conversation,
    pub state: BTreeMap<String, Value>,
    pub retired: bool,
    /// The `seq` after the last record's.
    pub next_seq: u64,
    /// The session's `n` after the last record's.
    pub next_n: u64,
    /// The bytes of its complete lines.
    pub len: u64,
    /// Why images of it are lost.
    pub lost: Vec<io::Error>,
}

/// A log read strictly: its header, and where it ends.
struct Read {
    header: Header,
    started: Stamp,
    last: Stamp,
}

/// The log `name` of `store` split on newlines without yet validating a
/// potentially torn last line.
fn log_lines_raw(
    store: &(impl Store + ?Sized),
    name: &str,
) -> Result<Option<LogLines>, SessionError> {
    match store.read_log(name) {
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => Ok(None),
        bytes => Ok(Some(LogLines::split(bytes?))),
    }
}

/// The log `name` of `store` as stored; `None` when there is none.
pub(crate) fn log_lines(
    store: &(impl Store + ?Sized),
    name: &str,
) -> Result<Option<LogLines>, SessionError> {
    match store.read_log(name) {
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => Ok(None),
        bytes => Ok(Some(LogLines::parse(bytes?))),
    }
}

/// Every log of `store` as stored, in the store's order.
pub(crate) fn read_logs(store: &dyn Store) -> Result<Vec<(String, LogLines)>, SessionError> {
    let mut logs = Vec::new();
    for name in store.logs()? {
        logs.extend(log_lines(store, &name)?.map(|lines| (name, lines)));
    }
    Ok(logs)
}

/// Reads the log `name` of `store` strictly, as [`read_lines`] does.
fn read(
    store: &dyn Store,
    name: &str,
    each: impl FnMut(Stamp, Body) -> Result<ControlFlow<()>, String>,
) -> Result<Option<Read>, SessionError> {
    match log_lines(store, name)? {
        Some(lines) => read_lines(name, &lines, None, each),
        None => Ok(None),
    }
}

/// Reads `lines`, the log `name`, strictly, giving each record after the
/// header, in this format, to `each`, which may stop the reading early.
/// `None` when it holds no complete line.
fn read_lines(
    name: &str,
    lines: &LogLines,
    until: Option<u64>,
    mut each: impl FnMut(Stamp, Body) -> Result<ControlFlow<()>, String>,
) -> Result<Option<Read>, SessionError> {
    let Some((_, _, first)) = lines.iter().next() else {
        return Ok(None);
    };
    let refuse = |line, why| SessionError::record(name, line, why);
    let (started, header) = read_header(name, first)?;
    if until.is_some_and(|until| started.n >= until) {
        return Ok(None);
    }
    let mut last = started;
    for (line, _, bytes) in lines.iter().skip(1) {
        if let Some(until) = until
            && stamp_of(bytes).map_err(|why| refuse(line, why))?.0.n >= until
        {
            break;
        }
        let (stamp, body) = parse(bytes).map_err(|why| refuse(line, why))?;
        if matches!(body, Body::Meta(Meta::Header(_))) {
            return Err(refuse(line, "a second header".to_owned()));
        }
        if each(stamp, body)
            .map_err(|why| refuse(line, why))?
            .is_break()
        {
            break;
        }
        last = stamp;
    }
    Ok(Some(Read {
        header,
        started,
        last,
    }))
}

/// Like [`read_lines`], on an unvalidated [`LogLines`] from [`LogLines::split`]:
/// avoids a redundant `IgnoredAny` pass over the last line when it parses
/// cleanly, dropping a torn non-JSON last line only on parse failure.
fn read_lines_mut(
    name: &str,
    lines: &mut LogLines,
    until: Option<u64>,
    mut each: impl FnMut(Stamp, Body) -> Result<ControlFlow<()>, String>,
) -> Result<Option<Read>, SessionError> {
    if until.is_some() {
        lines.drop_torn_last();
        return read_lines(name, lines, until, each);
    }
    let total = lines.line_count();
    let Some((first_line, _, first)) = lines.iter().next() else {
        return Ok(None);
    };
    let refuse = |line, why| SessionError::record(name, line, why);
    let (started, header) = match read_header(name, first) {
        Ok(header) => header,
        Err(error) => {
            if first_line == total && lines.drop_torn_last() {
                return Ok(None);
            }
            return Err(error);
        }
    };
    let mut last = started;
    let mut torn_last = false;
    for (line, _, bytes) in lines.iter().skip(1) {
        let (stamp, body) = match parse(bytes) {
            Ok(parsed) => parsed,
            Err(why) => {
                if line == total {
                    torn_last = true;
                    break;
                }
                return Err(refuse(line, why));
            }
        };
        if matches!(body, Body::Meta(Meta::Header(_))) {
            return Err(refuse(line, "a second header".to_owned()));
        }
        if each(stamp, body)
            .map_err(|why| refuse(line, why))?
            .is_break()
        {
            break;
        }
        last = stamp;
    }
    if torn_last && !lines.drop_torn_last() {
        // The last line was valid JSON, not a torn write: report its error.
        if let Some((line, _, bytes)) = lines.iter().last() {
            parse(bytes).map_err(|why| refuse(line, why))?;
        }
    }
    Ok(Some(Read {
        header,
        started,
        last,
    }))
}

/// The header `first`, the first line of the log `name`, read strictly: of
/// [`FORMAT`], with the log's lineage.
pub(crate) fn read_header(name: &str, first: &[u8]) -> Result<(Stamp, Header), SessionError> {
    let (started, header) = match parse(first) {
        Ok((stamp, Body::Meta(Meta::Header(header)))) => (stamp, header),
        _ => {
            let found = serde_json::from_slice::<Header>(first)
                .ok()
                .and_then(|header| header.format);
            return Err(SessionError::Format {
                log: name.to_owned(),
                found,
            });
        }
    };
    if header.format.as_deref() != Some(FORMAT) {
        let found = header.format;
        let log = name.to_owned();
        return Err(SessionError::Format { log, found });
    }
    if !header.lineage.is_log() {
        let why = "a header without the log's lineage".to_owned();
        return Err(SessionError::record(name, 1, why));
    }
    Ok((started, header))
}

/// How a log is folded.
#[derive(Clone, Copy, Default)]
pub(crate) struct Fold {
    /// Only the records made before the session's record `n`.
    pub until: Option<u64>,
    /// Whether images are put back from their blobs.
    pub images: bool,
}

impl Fold {
    /// Every record, images put back.
    pub const WHOLE: Self = Self {
        until: None,
        images: true,
    };
}

/// Folds the log `name` of `store`: every change applied in order, the
/// newest of each saved value, whether it was retired. `None` when there
/// is no log.
pub(crate) fn fold(
    store: &dyn Store,
    name: &str,
    how: Fold,
) -> Result<Option<Folded>, SessionError> {
    match log_lines_raw(store, name)? {
        Some(mut lines) => fold_lines_raw(name, &mut lines, how, &|blob| read_blob(store, blob)),
        None => Ok(None),
    }
}

/// Folds `lines`, the log `name`, as [`fold`] does, putting images back
/// from the blobs `blob` reads. `None` when it holds no complete line.
pub(crate) fn fold_lines(
    name: &str,
    lines: &LogLines,
    how: Fold,
    blob: &dyn Fn(&str) -> io::Result<Vec<u8>>,
) -> Result<Option<Folded>, SessionError> {
    fold_lines_with(name, lines, (how, blob), &mut |_, _| {})
}

/// Like [`fold_lines`], on an unvalidated [`LogLines`] from [`LogLines::split`].
fn fold_lines_raw(
    name: &str,
    lines: &mut LogLines,
    how: Fold,
    blob: &dyn Fn(&str) -> io::Result<Vec<u8>>,
) -> Result<Option<Folded>, SessionError> {
    let mut conversation = Conversation::new();
    let mut state = BTreeMap::new();
    let mut retired = false;
    let mut lost = Vec::new();
    let check_images = how.images && lines.has_blob_refs();
    let read = read_lines_mut(name, lines, how.until, |_, body| {
        match body {
            Body::Meta(meta) => note_meta(meta, &mut state, &mut retired),
            Body::Change(mut recorded) => {
                if check_images {
                    let _ = messages_mut(&mut recorded.change, &mut |message| {
                        if let Err(failure) = load_images_with(message, blob) {
                            lost.push(failure);
                        }
                        Ok(())
                    });
                }
                conversation
                    .apply(&recorded)
                    .map_err(|error| error.to_string())?;
            }
        }
        Ok(ControlFlow::Continue(()))
    })?;
    let Some(read) = read else {
        return Ok(None);
    };
    let changes = conversation.revision();
    conversation.continue_log(read.header.lineage, changes);
    Ok(Some(Folded {
        name: name.to_owned(),
        started_ms: read.started.t,
        header: read.header,
        conversation,
        state,
        retired,
        next_seq: read.last.seq.saturating_add(1),
        next_n: read.last.n.saturating_add(1),
        len: lines.len(),
        lost,
    }))
}

/// [`fold_lines`], giving `each` every change with the conversation the
/// changes before it left.
fn fold_lines_with(
    name: &str,
    lines: &LogLines,
    (how, blob): (Fold, &dyn Fn(&str) -> io::Result<Vec<u8>>),
    each: &mut dyn FnMut(&Conversation, &ChangeRecord),
) -> Result<Option<Folded>, SessionError> {
    let mut conversation = Conversation::new();
    let mut state = BTreeMap::new();
    let mut retired = false;
    let mut lost = Vec::new();
    let check_images = how.images && lines.has_blob_refs();
    let read = read_lines(name, lines, how.until, |_, body| {
        match body {
            Body::Meta(meta) => note_meta(meta, &mut state, &mut retired),
            Body::Change(mut recorded) => {
                if check_images {
                    let _ = messages_mut(&mut recorded.change, &mut |message| {
                        if let Err(failure) = load_images_with(message, blob) {
                            lost.push(failure);
                        }
                        Ok(())
                    });
                }
                each(&conversation, &recorded);
                conversation
                    .apply(&recorded)
                    .map_err(|error| error.to_string())?;
            }
        }
        Ok(ControlFlow::Continue(()))
    })?;
    let Some(read) = read else {
        return Ok(None);
    };
    let changes = conversation.revision();
    conversation.continue_log(read.header.lineage, changes);
    Ok(Some(Folded {
        name: name.to_owned(),
        started_ms: read.started.t,
        header: read.header,
        conversation,
        state,
        retired,
        next_seq: read.last.seq.saturating_add(1),
        next_n: read.last.n.saturating_add(1),
        len: lines.len(),
        lost,
    }))
}

/// A saved value set or removed, or the log retired, noted into `state`
/// and `retired`.
pub(crate) fn note_meta(meta: Meta, state: &mut BTreeMap<String, Value>, retired: &mut bool) {
    match meta {
        Meta::State { key, value } => {
            match value.filter(|value| !value.is_null()) {
                Some(value) => state.insert(key, value),
                None => state.remove(&key),
            };
        }
        Meta::Retired => *retired = true,
        Meta::Header(_) => {}
    }
}

/// `lines`, the log `name`, read for saving to it as [`fold_lines`] reads
/// it, but its changes only counted by their stamps, not read or applied:
/// its conversation is empty, continuing the log; its saved values and
/// retirement are read, and a second header is refused as loading refuses
/// it. `None` when it holds no complete line.
fn tally(name: &str, lines: &LogLines) -> Result<Option<Folded>, SessionError> {
    let Some((_, _, first)) = lines.iter().next() else {
        return Ok(None);
    };
    let (started, header) = read_header(name, first)?;
    let (mut last, mut changes) = (started, 0);
    let (mut state, mut retired) = (BTreeMap::new(), false);
    for (line, _, bytes) in lines.iter().skip(1) {
        let refuse = |why| SessionError::record(name, line, why);
        let (stamp, change) = stamp_of(bytes).map_err(refuse)?;
        if !change && let (_, Body::Meta(meta)) = parse(bytes).map_err(refuse)? {
            if matches!(meta, Meta::Header(_)) {
                return Err(refuse("a second header".to_owned()));
            }
            note_meta(meta, &mut state, &mut retired);
        }
        last = stamp;
        changes += u64::from(change);
    }
    let mut conversation = Conversation::new();
    conversation.continue_log(header.lineage, changes);
    Ok(Some(Folded {
        name: name.to_owned(),
        started_ms: started.t,
        header,
        conversation,
        state,
        retired,
        next_seq: last.seq.saturating_add(1),
        next_n: last.n.saturating_add(1),
        len: lines.len(),
        ..Folded::default()
    }))
}

/// The torn tail `lines`, the log `name` as read, ends in, not yet set
/// aside; also when it holds no complete line, as when its first write was
/// cut short.
pub(crate) fn torn(name: &str, lines: &LogLines) -> Option<Repair> {
    let cut = lines.tail().len() as u64;
    (cut > 0).then(|| Repair::TornTail {
        log: name.to_owned(),
        kept: lines.len(),
        cut,
        set_aside: None,
    })
}

/// Every log of `store` read once and folded, with images put back from
/// its blobs, and what reading them repaired, torn tails not set aside.
/// With `unreadable`, a log that does not read is put there rather than
/// refusing the session.
pub(crate) fn read_all(
    store: &(impl Store + ?Sized),
    how: Fold,
    mut unreadable: Option<&mut Vec<Unreadable>>,
) -> Result<(Vec<Folded>, Vec<Repair>), SessionError> {
    let (mut folded, mut repairs) = (Vec::new(), Vec::new());
    for log in store.logs()? {
        let read = log_lines_raw(store, &log).and_then(|lines| {
            let mut lines = lines.unwrap_or_default();
            let blob = |blob: &str| read_blob(store, blob);
            let folded = fold_lines_raw(&log, &mut lines, how, &blob)?;
            Ok((folded, torn(&log, &lines)))
        });
        match (read, unreadable.as_deref_mut()) {
            (Ok((read, torn)), _) => {
                folded.extend(read);
                repairs.extend(torn);
            }
            (Err(error), Some(unreadable)) => unreadable.push(Unreadable { log, error }),
            (Err(error), None) => return Err(error),
        }
    }
    for log in &folded {
        repairs.extend(log.lost.iter().map(|why| Repair::LostImage {
            log: log.name.clone(),
            why: why.to_string(),
        }));
    }
    Ok((folded, repairs))
}

/// The names of the logs a restore skips: those retired, and the agents
/// they spawned, all the way down.
pub(crate) fn retired(logs: &[Folded]) -> HashSet<String> {
    retired_ids(
        logs.iter()
            .map(|log| (log.name.as_str(), log.header.parent.as_deref(), log.retired)),
    )
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn retired_ids<'a>(
    agents: impl Iterator<Item = (&'a str, Option<&'a str>, bool)>,
) -> HashSet<&'a str> {
    let (mut parents, mut gone) = (HashMap::new(), HashSet::new());
    for (id, parent, retired) in agents {
        parents.insert(id, parent);
        if retired {
            gone.insert(id);
        }
    }
    parents
        .keys()
        .copied()
        .filter(|name| {
            let ancestors =
                std::iter::successors(Some(*name), |id| parents.get(id).copied().flatten());
            // A malformed parent cycle cannot make a read loop forever.
            ancestors.take(parents.len()).any(|id| gone.contains(id))
        })
        .collect()
}

/// Where each log of `folded` ends.
pub(crate) fn ends(folded: &[Folded]) -> BTreeMap<String, End> {
    let end = |log: &Folded| (log.name.clone(), (log.header.lineage, log.next_seq));
    folded.iter().map(end).collect()
}

/// The session of `folded`, with `repairs`.
pub(crate) fn session_of(folded: Vec<Folded>, repairs: Vec<Repair>) -> Session {
    let mut session = Session {
        repairs,
        ends: ends(&folded),
        ..Session::default()
    };
    for log in folded {
        if log.name == SESSION {
            session.saved = log.state;
            continue;
        }
        session.agents.push(SavedAgent {
            id: log.name,
            parent: log.header.parent,
            started_ms: log.started_ms,
            conversation: log.conversation,
            saved: log.state,
            retired: log.retired,
            rewrites: log.header.rewrites,
        });
    }
    session
        .agents
        .sort_by(|a, b| (a.started_ms, &a.id).cmp(&(b.started_ms, &b.id)));
    session
}

impl Session {
    /// Reads the session kept in `store`, without writing to it: a torn
    /// last line is reported and left. Retired agents are read too.
    ///
    /// # Errors
    ///
    /// When the store fails, or any log is in another format or holds a
    /// record that cannot be read or does not apply: the whole session is
    /// refused.
    pub fn read(store: &dyn Store) -> Result<Self, SessionError> {
        let (folded, repairs) = read_all(store, Fold::WHOLE, None)?;
        Ok(session_of(folded, repairs))
    }

    /// Reads the session from a quiescent async store, without writing to it.
    ///
    /// # Errors
    ///
    /// As [`Self::read`], or when hydrating the store fails.
    pub async fn read_async<S: AsyncStore + ?Sized>(remote: &S) -> Result<Self, SessionError> {
        Self::read(&Replica::hydrate(remote).await?)
    }

    /// Saves through a hydrated replica. On failure, `self` is unchanged,
    /// but the remote may have received a prefix of the writes. Read the
    /// session again before editing, rather than retrying an uncertain save.
    ///
    /// # Errors
    ///
    /// As [`Self::save`] or [`Replica::drain`], or when hydration fails.
    pub async fn save_async<S: AsyncStore + ?Sized>(
        &mut self,
        remote: &S,
    ) -> Result<(), SessionError> {
        let replica = Replica::hydrate(remote).await?;
        let mut staged = self.clone();
        staged.save(&replica)?;
        replica.drain(remote).await?;
        *self = staged;
        Ok(())
    }

    /// Reads the session for inspection using only headers and records with
    /// `stamp.n < until`. Like [`Self::read`], it retains retired agents;
    /// [`Self::active_agents`] filters them and their descendants at that cut.
    /// This is a record cut, not a frame checkpoint. Legacy forks copy their
    /// source stamps, so they can appear before the fork actually happened.
    ///
    /// # Errors
    ///
    /// When the store or an included record cannot be read.
    pub fn as_of(store: &(impl Store + ?Sized), until: u64) -> Result<Self, SessionError> {
        let how = Fold {
            until: Some(until),
            ..Fold::WHOLE
        };
        let (folded, repairs) = read_all(store, how, None)?;
        Ok(session_of(folded, repairs))
    }

    /// Agents that are neither retired nor descended from a retired agent,
    /// in the same order as [`Self::agents`].
    pub fn active_agents(&self) -> impl Iterator<Item = &SavedAgent> {
        let gone = retired_ids(
            self.agents
                .iter()
                .map(|agent| (agent.id.as_str(), agent.parent.as_deref(), agent.retired)),
        );
        self.agents
            .iter()
            .filter(move |agent| !gone.contains(agent.id.as_str()))
    }

    /// Reads each log of the session kept in `store` that reads, as
    /// [`Self::read`] does, and sets aside each that does not, with why:
    /// for a reader that shows what it can, such as an export or a search.
    /// A restore reads strictly, so it never goes on from part of a
    /// session.
    ///
    /// # Errors
    ///
    /// When the store cannot list its logs.
    pub fn read_lenient(store: &dyn Store) -> Result<(Self, Vec<Unreadable>), SessionError> {
        let mut unreadable = Vec::new();
        let (folded, repairs) = read_all(store, Fold::WHOLE, Some(&mut unreadable))?;
        Ok((session_of(folded, repairs), unreadable))
    }

    /// The agent `id`.
    pub fn agent(&self, id: &str) -> Option<&SavedAgent> {
        self.agents.iter().find(|agent| agent.id == id)
    }

    /// The agent `id`, to change it.
    pub fn agent_mut(&mut self, id: &str) -> Option<&mut SavedAgent> {
        self.agents.iter_mut().find(|agent| agent.id == id)
    }

    /// Saves the session to `store`, the one it was read from (or an empty
    /// one): appends each agent's unsaved changes (an agent new to the
    /// store gets a header), its changed and removed saved values, and its
    /// retirement, and the session's changed values. Each agent's
    /// conversation is left with nothing unsaved once its log is written; a
    /// save that fails leaves the others with their unsaved changes, so it
    /// can be tried again, and writes no change twice. A torn last line of
    /// a log written to is first set aside, as
    /// [`Writer::open`](crate::Writer::open) does.
    ///
    /// # Errors
    ///
    /// [`SessionError::Changed`], before anything is written, when a log
    /// was started, written, rewritten or removed since the session was read
    /// or last saved (unless `store` is empty, so a session saves as a copy
    /// to an empty store), or a log that holds changes holds another
    /// conversation than its agent's: read the session again and redo the
    /// edit. When the store fails, a log is in another format, or a line has
    /// no stamp; or when a write fails. It reads the stamps of the logs'
    /// changes, not the changes, so a change that does not apply is refused
    /// by [`Self::read`], not here.
    pub fn save(&mut self, store: &dyn Store) -> Result<(), SessionError> {
        let (mut folded, mut tails) = (Vec::new(), Vec::new());
        for (name, lines) in &read_logs(store)? {
            folded.extend(tally(name, lines)?);
            tails.extend(torn(name, lines));
        }
        let now = ends(&folded);
        if !now.is_empty() && now != self.ends {
            let mut logs = now.keys().chain(self.ends.keys());
            let log = logs.find(|log| now.get(*log) != self.ends.get(*log));
            let log = log.cloned().unwrap_or_default();
            return Err(SessionError::Changed { log });
        }
        let had = |id: &str| folded.iter().find(|log| log.name == id);
        for agent in &self.agents {
            if agent.id == SESSION {
                let why = format!("{SESSION:?} is the session's own log, not an agent's");
                return Err(io::Error::new(io::ErrorKind::InvalidInput, why).into());
            }
            check_continues(had(&agent.id), &agent.id, &agent.conversation)?;
        }
        let mut book = Book::after(&folded);
        book.set_aside(tails);
        book.start();
        let mut staged = Vec::with_capacity(self.agents.len());
        for agent in &self.agents {
            let _ = book.opened(&agent.id, agent.parent.as_deref());
            let put = &mut |name: String, bytes: Vec<u8>| put_blob(store, &name, &bytes);
            staged.push(book.stage(put, &agent.id, &agent.conversation));
            let known = had(&agent.id).map(|log| &log.state);
            book.states(&agent.id, known, &agent.saved);
            if agent.retired && !had(&agent.id).is_some_and(|log| log.retired) {
                book.retire(&agent.id);
            }
        }
        let known = had(SESSION).map(|log| &log.state);
        book.states(SESSION, known, &self.saved);
        let flushed = book.flush(store);
        self.ends = now.clone();
        self.ends.extend(book.written());
        for (agent, committed) in self.agents.iter_mut().zip(staged) {
            // A log whose end moved was written, with every change queued for it.
            if (flushed.is_ok() || self.ends.get(&agent.id) != now.get(&agent.id))
                && let Some((lineage, held)) = committed
            {
                agent.conversation.take_unsaved();
                agent.conversation.continue_log(lineage, held);
            }
        }
        flushed
    }
}

/// Refuses to save `conversation` to the log `name`, now `log`, unless
/// its unsaved changes continue that log or the log holds no change, so
/// a reset to it loses nothing.
fn check_continues(
    log: Option<&Folded>,
    name: &str,
    conversation: &Conversation,
) -> Result<(), SessionError> {
    let Some(log) = log else {
        return Ok(());
    };
    let changes = log.conversation.revision();
    if changes > 0 && !conversation.continues(log.header.lineage, changes) {
        return Err(SessionError::Changed {
            log: name.to_owned(),
        });
    }
    Ok(())
}

/// The conversation the log `log` of `store` holds; an empty one when
/// there is none. It continues the log (its lineage and its number of
/// changes), so [`save`] can tell whether the log moved on or the
/// conversation is another.
///
/// An image whose blob is gone loads with no data, as a restore reads it;
/// any other failure to read a blob fails the load, so a store that is
/// down for a moment never loses an image from what a run sends.
///
/// # Errors
///
/// As [`Session::read`], for that log; when `log` is no log name; or when
/// a blob it names cannot be read for a reason other than that it is gone.
pub fn load(store: &dyn Store, log: &str) -> Result<Conversation, SessionError> {
    check_log_name(log)?;
    conversation_of(fold(store, log, Fold::WHOLE)?)
}

/// The conversation of `folded`, an empty one for no log; refused when an
/// image of it could not be read for a reason other than that its blob is
/// gone.
pub(crate) fn conversation_of(folded: Option<Folded>) -> Result<Conversation, SessionError> {
    let Some(folded) = folded else {
        return Ok(Conversation::new());
    };
    let mut lost = folded.lost.into_iter();
    match lost.find(|failure| failure.kind() != io::ErrorKind::NotFound) {
        Some(failure) => Err(failure.into()),
        None => Ok(folded.conversation),
    }
}

/// Appends the unsaved changes of `conversation` to the log `log` of
/// `store`, starting it when there is none, and leaves the conversation
/// with nothing unsaved. A torn last line of the log is first set aside, as
/// [`Writer::open`](crate::Writer::open) does.
///
/// ```
/// use rig_core::message::Message;
/// use rig_memory::{MemoryStore, load, save};
///
/// let store = MemoryStore::default();
/// let mut conversation = load(&store, "user-123")?;
/// conversation.push(Message::user("My name is Alice."));
/// save(&store, "user-123", &mut conversation)?;
/// assert_eq!(load(&store, "user-123")?, conversation);
/// # Ok::<(), rig_memory::SessionError>(())
/// ```
///
/// # Errors
///
/// [`SessionError::Changed`] when `conversation` does not continue the log
/// (the log moved on since it was loaded, or it was loaded from another
/// log or built elsewhere) and the log holds changes, or when another
/// writer changed the log between this save's read and its append,
/// writing nothing to it, so no change made there is lost; when the store
/// fails, `log` is in another format, or a line of it has no stamp; or
/// when a write fails. It
/// reads the stamps of `log`'s records, not the records, so a change that
/// does not apply is refused by [`load`], not here. Onto an empty log any
/// conversation is saved, whole when it was not begun from nothing.
pub fn save(
    store: &dyn Store,
    log: &str,
    conversation: &mut Conversation,
) -> Result<(), SessionError> {
    now(save_async(store, log, conversation))
}

/// [`load`] from an [`AsyncStore`](crate::AsyncStore), such as a database
/// or IndexedDB: the log read once, and the blobs its records name.
///
/// # Errors
///
/// As [`load`].
pub async fn load_async<S: crate::AsyncStore + ?Sized>(
    store: &S,
    log: &str,
) -> Result<Conversation, SessionError> {
    check_log_name(log)?;
    let bytes = match store.read_log_async(log).await {
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => {
            return Ok(Conversation::new());
        }
        bytes => bytes?,
    };
    let mut named = std::collections::BTreeSet::new();
    named_blobs(&bytes, &mut named);
    let mut blobs = BTreeMap::new();
    for name in named {
        let read = store.read_file_async(&format!("{BLOBS}{name}")).await;
        blobs.insert(name, read);
    }
    let blob = |name: &str| match blobs.get(name) {
        Some(Ok(bytes)) => Ok(bytes.clone()),
        Some(Err(failure)) => Err(io::Error::new(failure.kind(), failure.to_string())),
        None => Err(io::ErrorKind::NotFound.into()),
    };
    let mut lines = LogLines::split(bytes);
    conversation_of(fold_lines_raw(log, &mut lines, Fold::WHOLE, &blob)?)
}

/// [`save`] to an [`AsyncStore`](crate::AsyncStore): the log read once,
/// then the blobs of new images written, then the changes appended with
/// one write, which the store makes only if the log is still as it was
/// read. A save reads only its own log, so one store holds many
/// conversations, a log each. A save cut short, such as by a dropped
/// future, has appended nothing, a cut last line (set aside by the next
/// save), or, for a remote store that already applied it, all of it.
///
/// ```
/// # async fn run() -> Result<(), rig_memory::SessionError> {
/// use rig_core::message::Message;
/// use rig_memory::{MemoryStore, load_async, save_async};
///
/// let store = MemoryStore::default();
/// let mut conversation = load_async(&store, "user-123").await?;
/// conversation.push(Message::user("My name is Alice."));
/// save_async(&store, "user-123", &mut conversation).await?;
/// assert_eq!(load_async(&store, "user-123").await?, conversation);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// As [`save`]. Of two saves that read the log at the same length, even
/// at once, the store takes one and the other fails with
/// [`SessionError::Changed`]. A save that fails leaves `conversation`
/// with its unsaved changes, so it can be tried again.
pub async fn save_async<S: crate::AsyncStore + ?Sized>(
    store: &S,
    log: &str,
    conversation: &mut Conversation,
) -> Result<(), SessionError> {
    let lines = match store.read_log_async(log).await {
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => LogLines::parse(Vec::new()),
        bytes => LogLines::parse(bytes?),
    };
    let folded = tally(log, &lines)?;
    check_continues(folded.as_ref(), log, conversation)?;
    let mut book = Book::after(folded.as_slice());
    book.set_aside(torn(log, &lines));
    book.start();
    let _ = book.opened(log, None);
    let mut blobs = Vec::new();
    let put = &mut |name, bytes| {
        blobs.push((name, bytes));
        Ok(())
    };
    let committed = book.stage(put, log, conversation);
    for (name, bytes) in blobs {
        store
            .write_file_async(&format!("{BLOBS}{name}"), &bytes)
            .await?;
    }
    book.flush_async(store).await?;
    if let Some((lineage, held)) = committed {
        conversation.take_unsaved();
        conversation.continue_log(lineage, held);
    }
    Ok(())
}

/// Every record of the log `log` of `store` after its header, in order,
/// with its stamp; images are put back from their blobs. Empty when there
/// is no log.
///
/// # Errors
///
/// As [`load`].
pub fn history(store: &dyn Store, log: &str) -> Result<Vec<(Stamp, LogRecord)>, SessionError> {
    let mut records = Vec::new();
    read(store, log, |stamp, body| {
        let record = match body {
            Body::Change(mut recorded) => {
                // A lost image is read without data, as by a restore.
                let _ = messages_mut(&mut recorded.change, &mut |message| {
                    let _ = load_images_with(message, &|name| read_blob(store, name));
                    Ok(())
                });
                LogRecord::Change(recorded)
            }
            Body::Meta(Meta::State { key, value }) => LogRecord::Saved {
                key,
                value: value.filter(|value| !value.is_null()),
            },
            Body::Meta(Meta::Retired) => LogRecord::Retired,
            Body::Meta(Meta::Header(_)) => return Ok(ControlFlow::Continue(())),
        };
        records.push((stamp, record));
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(records)
}

/// Reads the log `log` of `store` once, as [`load`] does, giving `each`
/// every change with the conversation the changes before it left. Nothing
/// when there is no log.
///
/// # Errors
///
/// As [`load`].
pub(crate) fn replay(
    store: &dyn Store,
    log: &str,
    mut each: impl FnMut(&Conversation, &ChangeRecord),
) -> Result<(), SessionError> {
    if let Some(lines) = log_lines(store, log)? {
        let blob = |blob: &str| read_blob(store, blob);
        fold_lines_with(log, &lines, (Fold::WHOLE, &blob), &mut each)?;
    }
    Ok(())
}

/// The conversation of the log `log` of `store` as the records made before
/// the session's record `n` left it ([`Stamp::n`]); an empty one when
/// there is no log.
///
/// # Errors
///
/// As [`load`].
pub fn as_of(store: &dyn Store, log: &str, n: u64) -> Result<Conversation, SessionError> {
    let how = Fold {
        until: Some(n),
        ..Fold::WHOLE
    };
    conversation_of(fold(store, log, how)?)
}
#[cfg(test)]
mod tests;
