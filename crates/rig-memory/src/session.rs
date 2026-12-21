//! Reading a session back ([`Session`]), saving to it without a running
//! [`Writer`](crate::Writer) ([`load`], [`save`]), and one log's history
//! ([`history`], [`as_of`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;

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
    /// Each log's lineage and next `seq` when read or last saved, so a
    /// save refuses a store that moved on.
    pub(crate) ends: BTreeMap<String, (Lineage, u64)>,
}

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
    /// The agent that wrote this record is gone for good. A fork keeps
    /// the record in its history without inheriting the retirement.
    Retired,
}

/// A log read and folded.
#[derive(Default)]
pub(crate) struct Folded {
    pub agent: SavedAgent,
    /// The `seq` after the last record's.
    pub next_seq: u64,
    /// The session's `n` after the last record's.
    pub next_n: u64,
    /// The bytes of its complete lines.
    pub len: u64,
    /// Why images of it are lost.
    pub lost: Vec<io::Error>,
}

/// A missing log starts empty. Other read errors must stop even a save.
pub(crate) fn log_bytes(read: io::Result<Vec<u8>>) -> Result<Option<Vec<u8>>, SessionError> {
    match read {
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => Ok(None),
        bytes => Ok(Some(bytes?)),
    }
}

/// The log `name` of `store` as stored; `None` when there is none.
pub(crate) fn log_lines(
    store: &(impl Store + ?Sized),
    name: &str,
) -> Result<Option<LogLines>, SessionError> {
    Ok(log_bytes(store.read_log(name))?.map(LogLines::parse))
}

/// Every log of `store` as stored, in the store's order.
pub(crate) fn read_logs(store: &dyn Store) -> Result<Vec<(String, LogLines)>, SessionError> {
    let mut logs = Vec::new();
    for name in store.logs()? {
        logs.extend(log_lines(store, &name)?.map(|lines| (name, lines)));
    }
    Ok(logs)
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

/// Which parts of a log to materialize. Saving only needs the change count.
pub(crate) enum Fold<'a> {
    Whole,
    Before(u64),
    Tally,
    History(&'a mut Vec<(Stamp, LogRecord)>),
    Replay(&'a mut dyn FnMut(&Conversation, &ChangeRecord)),
}

impl Fold<'_> {
    pub fn read(&mut self, store: &dyn Store, name: &str) -> Result<Option<Folded>, SessionError> {
        let mut lines = LogLines::split(log_bytes(store.read_log(name))?.unwrap_or_default());
        self.lines(name, &mut lines, Some(&|blob| read_blob(store, blob)))
    }

    /// A cut can stop early and a tally skips change bodies. Full reads only
    /// check for a tear on decode failure, so a large reset is read once.
    pub fn lines(
        &mut self,
        name: &str,
        lines: &mut LogLines,
        blob: Option<&dyn Fn(&str) -> io::Result<Vec<u8>>>,
    ) -> Result<Option<Folded>, SessionError> {
        if matches!(self, Fold::Before(_) | Fold::Tally) {
            lines.check_tail();
        }
        let Some((_, end, bytes)) = lines.iter().next() else {
            return Ok(None);
        };
        let (started, header) = match read_header(name, bytes) {
            Ok(header) => header,
            Err(_) if end == lines.len() && lines.check_tail() => return Ok(None),
            Err(error) => return Err(error),
        };
        if matches!(self, Fold::Before(n) if started.n >= *n) {
            return Ok(None);
        }
        let mut log = Folded {
            agent: SavedAgent {
                id: name.to_owned(),
                parent: header.parent,
                started_ms: started.t,
                rewrites: header.rewrites,
                ..SavedAgent::default()
            },
            ..Folded::default()
        };
        // History also resolves escaped blob references absent from the raw bytes.
        let blob = blob.filter(|_| match self {
            Fold::History(_) => true,
            Fold::Tally => false,
            _ => lines.has_blob_refs(),
        });
        let mut last = started;
        let mut tallied = 0;
        let mut failed = None;
        let mut stopped_at_cut = false;
        for (line, end, bytes) in lines.iter().skip(1) {
            let refuse = |why| SessionError::record(name, line, why);
            match self {
                Fold::Before(n) if stamp_of(bytes).map_err(refuse)?.0.n >= *n => {
                    stopped_at_cut = true;
                    break;
                }
                Fold::Tally => {
                    let (stamp, change) = stamp_of(bytes).map_err(refuse)?;
                    if change {
                        last = stamp;
                        tallied += 1;
                        continue;
                    }
                }
                _ => {}
            }
            let (stamp, body) = match parse(bytes) {
                Ok(record) => record,
                Err(why) => {
                    failed = Some((line, end, why));
                    break;
                }
            };
            last = stamp;
            if matches!(body, Body::Meta(Meta::Retired))
                && header.copied_through.is_some_and(|cut| stamp.seq <= cut)
                && !matches!(self, Fold::History(_))
            {
                continue;
            }
            self.record(&mut log, line, stamp, body, blob)?;
        }
        if let Some((line, end, why)) = failed
            && (end != lines.len() || !lines.check_tail())
        {
            return Err(SessionError::record(name, line, why));
        }
        // Resuming inside the inherited prefix could hide a new local retirement.
        if !stopped_at_cut
            && let Some(cut) = header.copied_through
            && cut > last.seq
        {
            let why = format!(
                "copied_through {cut} exceeds the last sequence {}",
                last.seq
            );
            return Err(SessionError::record(name, 1, why));
        }
        let changes = log.agent.conversation.revision() + tallied;
        log.agent.conversation.continue_log(header.lineage, changes);
        log.next_seq = last.seq.saturating_add(1);
        log.next_n = last.n.saturating_add(1);
        log.len = lines.len();
        Ok(Some(log))
    }

    fn record(
        &mut self,
        log: &mut Folded,
        line: usize,
        stamp: Stamp,
        body: Body,
        blob: Option<&dyn Fn(&str) -> io::Result<Vec<u8>>>,
    ) -> Result<(), SessionError> {
        let agent = &mut log.agent;
        let refuse = |why| SessionError::record(&agent.id, line, why);
        let record = match body {
            Body::Meta(Meta::Header(_)) => return Err(refuse("a second header".to_owned())),
            Body::Meta(Meta::Retired) => LogRecord::Retired,
            Body::Meta(Meta::State { key, value }) => LogRecord::Saved {
                key,
                value: value.filter(|v| !v.is_null()),
            },
            Body::Change(mut recorded) => {
                if let Some(blob) = blob {
                    let _ = messages_mut(&mut recorded.change, &mut |message| {
                        if let Err(failure) = load_images_with(message, blob)
                            && !matches!(self, Fold::History(_))
                        {
                            log.lost.push(failure);
                        }
                        Ok(())
                    });
                }
                LogRecord::Change(recorded)
            }
        };
        if let Fold::History(records) = self {
            records.push((stamp, record));
            return Ok(());
        }
        match record {
            LogRecord::Retired => agent.retired = true,
            LogRecord::Saved { key, value } => {
                match value {
                    Some(value) => agent.saved.insert(key, value),
                    None => agent.saved.remove(&key),
                };
            }
            LogRecord::Change(recorded) => {
                if let Fold::Replay(each) = self {
                    each(&agent.conversation, &recorded);
                }
                agent
                    .conversation
                    .apply(&recorded)
                    .map_err(|error| refuse(error.to_string()))?;
            }
        }
        Ok(())
    }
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
    mut how: Fold<'_>,
    mut unreadable: Option<&mut Vec<Unreadable>>,
) -> Result<(Vec<Folded>, Vec<Repair>), SessionError> {
    let (mut folded, mut repairs) = (Vec::new(), Vec::new());
    for log in store.logs()? {
        let read = log_bytes(store.read_log(&log)).and_then(|bytes| {
            let mut lines = LogLines::split(bytes.unwrap_or_default());
            let blob = |blob: &str| read_blob(store, blob);
            let folded = how.lines(&log, &mut lines, Some(&blob))?;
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
            log: log.agent.id.clone(),
            why: why.to_string(),
        }));
    }
    Ok((folded, repairs))
}

fn retired_ids<'a>(agents: impl Iterator<Item = &'a SavedAgent> + Clone) -> HashSet<&'a str> {
    let retired = agents.clone().filter(|agent| agent.retired);
    let gone: HashSet<_> = retired.map(|agent| agent.id.as_str()).collect();
    if gone.is_empty() {
        return gone;
    }
    let parents: HashMap<_, _> = agents
        .map(|agent| (agent.id.as_str(), agent.parent.as_deref()))
        .collect();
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
fn ends(folded: &[Folded]) -> BTreeMap<String, (Lineage, u64)> {
    let end = |log: &Folded| {
        let lineage = log.agent.conversation.lineage();
        (log.agent.id.clone(), (lineage, log.next_seq))
    };
    folded.iter().map(end).collect()
}

/// The session of `folded`, with `repairs`.
pub(crate) fn session_of(
    mut folded: Vec<Folded>,
    repairs: Vec<Repair>,
    active_only: bool,
) -> Session {
    let mut session = Session {
        repairs,
        ends: ends(&folded),
        ..Session::default()
    };
    if active_only {
        let skipped = retired_ids(folded.iter().map(|log| &log.agent));
        let skipped: HashSet<_> = skipped.into_iter().map(str::to_owned).collect();
        folded.retain(|log| !skipped.contains(&log.agent.id));
    }
    for log in folded {
        if log.agent.id == SESSION {
            session.saved = log.agent.saved;
            continue;
        }
        session.agents.push(log.agent);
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
        let (folded, repairs) = read_all(store, Fold::Whole, None)?;
        Ok(session_of(folded, repairs, false))
    }

    /// Reads the session from a quiescent async store, without writing to it.
    ///
    /// # Errors
    ///
    /// As [`Self::read`], or when hydrating the store fails.
    pub async fn read_async<S: AsyncStore + ?Sized>(remote: &S) -> Result<Self, SessionError> {
        let local = crate::MemoryStore::hydrate(remote, |name| name.starts_with(BLOBS)).await?;
        Self::read(&local)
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
        let (confirm, flushed) = self.write(&replica)?;
        flushed?;
        replica.drain(remote).await?;
        confirm();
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
        let (folded, repairs) = read_all(store, Fold::Before(until), None)?;
        Ok(session_of(folded, repairs, false))
    }

    /// Agents that are neither retired nor descended from a retired agent,
    /// in the same order as [`Self::agents`].
    pub fn active_agents(&self) -> impl Iterator<Item = &SavedAgent> {
        let gone = retired_ids(self.agents.iter());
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
        let (folded, repairs) = read_all(store, Fold::Whole, Some(&mut unreadable))?;
        Ok((session_of(folded, repairs, false), unreadable))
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
    /// save that fails leaves the others with their unsaved changes. If the
    /// store may have written a prefix, reread before retrying. A torn last line of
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
        let (confirm, flushed) = self.write(store)?;
        confirm();
        flushed
    }

    /// A local save confirms even a partial flush. A replica must wait for
    /// remote acknowledgement before clearing any outbox.
    fn write(
        &mut self,
        store: &dyn Store,
    ) -> Result<(impl FnOnce(), Result<(), SessionError>), SessionError> {
        // Check all reads before reporting any malformed record or issuing writes.
        let (mut folded, mut tails) = (Vec::new(), Vec::new());
        for (name, mut lines) in read_logs(store)? {
            folded.extend(Fold::Tally.lines(&name, &mut lines, None)?);
            tails.extend(torn(&name, &lines));
        }
        let mut now = ends(&folded);
        if !now.is_empty() && now != self.ends {
            let mut logs = now.keys().chain(self.ends.keys());
            let log = logs.find(|log| now.get(*log) != self.ends.get(*log));
            let log = log.cloned().unwrap_or_default();
            return Err(SessionError::Changed { log });
        }
        let known = folded.iter().map(|log| &log.agent);
        let had = |id: &str| known.clone().find(|agent| agent.id == id);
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
            let put = &mut |name: String, bytes: Vec<u8>| put_blob(store, &name, &bytes);
            let changes = book.stage(put, &agent.id, agent.parent.as_deref(), &agent.conversation);
            staged.push(changes.map(|changes| changes.revision));
            let known = had(&agent.id);
            book.states(&agent.id, known.map(|a| &a.saved), &agent.saved);
            if agent.retired && !known.is_some_and(|a| a.retired) {
                book.retire(&agent.id);
            }
        }
        let known = had(SESSION).map(|a| &a.saved);
        book.states(SESSION, known, &self.saved);
        let flushed = book.flush(store);
        let complete = flushed.is_ok();
        let copy = now.is_empty();
        now.extend(book.written());
        let confirm = move || {
            for (agent, committed) in self.agents.iter_mut().zip(staged) {
                let before = || if copy { None } else { self.ends.get(&agent.id) };
                if (complete || now.get(&agent.id) != before())
                    && let Some((lineage, held)) = committed
                {
                    agent.conversation.take_unsaved();
                    agent.conversation.continue_log(lineage, held);
                }
            }
            self.ends = now;
        };
        Ok((confirm, flushed))
    }
}

/// Refuses to save `conversation` to the log `name`, now `log`, unless
/// its unsaved changes continue that log or the log holds no change, so
/// a reset to it loses nothing.
fn check_continues(
    log: Option<&SavedAgent>,
    name: &str,
    conversation: &Conversation,
) -> Result<(), SessionError> {
    let Some(log) = log else {
        return Ok(());
    };
    let changes = log.conversation.revision();
    if changes > 0 && !conversation.continues(log.conversation.lineage(), changes) {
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
    conversation_of(Fold::Whole.read(store, log)?)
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
        None => Ok(folded.agent.conversation),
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
    let Some(bytes) = log_bytes(store.read_log_async(log).await)? else {
        return Ok(Conversation::new());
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
    conversation_of(Fold::Whole.lines(log, &mut lines, Some(&blob))?)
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
/// with its unsaved changes. If the store may have written a prefix,
/// reread before retrying.
pub async fn save_async<S: crate::AsyncStore + ?Sized>(
    store: &S,
    log: &str,
    conversation: &mut Conversation,
) -> Result<(), SessionError> {
    let mut lines =
        LogLines::split(log_bytes(store.read_log_async(log).await)?.unwrap_or_default());
    let folded = Fold::Tally.lines(log, &mut lines, None)?;
    check_continues(folded.as_ref().map(|log| &log.agent), log, conversation)?;
    let mut book = Book::after(folded.as_slice());
    book.set_aside(torn(log, &lines));
    book.start();
    let mut blobs = Vec::new();
    let put = &mut |name, bytes| {
        blobs.push((name, bytes));
        Ok(())
    };
    let committed = book
        .stage(put, log, None, conversation)
        .map(|changes| changes.revision);
    for (name, bytes) in blobs {
        store
            .write_file_async(&format!("{BLOBS}{name}"), &bytes)
            .await?;
    }
    book.flush_async(store, |_| false).await?;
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
    Fold::History(&mut records).read(store, log)?;
    Ok(records)
}

/// The conversation of the log `log` of `store` as the records made before
/// the session's record `n` left it ([`Stamp::n`]); an empty one when
/// there is no log.
///
/// # Errors
///
/// As [`load`].
pub fn as_of(store: &dyn Store, log: &str, n: u64) -> Result<Conversation, SessionError> {
    conversation_of(Fold::Before(n).read(store, log)?)
}
#[cfg(test)]
mod tests;
