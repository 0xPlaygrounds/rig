//! A running session's logs: [`Writer`] queues each agent's changes as a
//! host saves them and writes them on [`flush`](Writer::flush).

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rig_core::conversation::{Author, Change, ChangeRecord, Conversation, Lineage, MessageId};
use serde_json::Value;

use crate::blobs::{put_blob, read_blob, store_change};
use crate::fork::ForkPoint;
use crate::format::{Header, LogLines, Meta, Out, SESSION, write};
use crate::session::{Fold, Folded, ends, log_lines, read_all, retired, session_of};
use crate::store::now;
use crate::{LogWriteError, Repair, SavedAgent, Session, SessionError, Stamp, Store};
use rig_core::now_ms;
use rig_core::tool::content_hash;

/// One log as the writer keeps it.
#[derive(Default)]
pub(crate) struct Log {
    /// 0 for an agent the user started, 1 for its subagents, and so on.
    depth: usize,
    next_seq: u64,
    /// Whether the log holds a change or a saved value, so it is written.
    started: bool,
    pending: Vec<u8>,
    /// The newest value of each saved value, so an unchanged one is not
    /// written again.
    state: BTreeMap<String, Value>,
    /// The log's lineage, from its header.
    lineage: Lineage,
    /// The changes it holds.
    changes: u64,
    /// Its bytes in the store, so a write is refused once another writer
    /// changed it.
    len: u64,
}

impl Log {
    /// A log that goes on after `folded`, `len` bytes in the store.
    fn continuing(folded: &Folded, len: u64, depth: usize) -> Self {
        Self {
            depth,
            next_seq: folded.next_seq,
            started: true,
            state: folded.state.clone(),
            lineage: folded.header.lineage,
            changes: folded.conversation.revision(),
            len,
            ..Self::default()
        }
    }
}

/// The records of every log, before and after they are written.
#[derive(Default)]
pub(crate) struct Book {
    /// The next record's `n`.
    next_n: u64,
    /// Records are queued only once started.
    live: bool,
    /// Why the logging stopped: every record after a failed write is
    /// dropped.
    failure: Option<String>,
    /// Whether a flush wrote a record.
    wrote: bool,
    logs: HashMap<String, Log>,
    /// The logs that end in a torn line, each with the line's bytes: the
    /// line is set aside before anything is written after it.
    torn: HashMap<String, u64>,
}

impl Book {
    /// A book that goes on after the logs `folded`, each as it ends.
    pub fn after(folded: &[Folded]) -> Self {
        let parents: HashMap<&str, Option<&str>> = folded
            .iter()
            .map(|log| (log.name.as_str(), log.header.parent.as_deref()))
            .collect();
        let mut book = Self::default();
        for log in folded {
            // Parents come from the logs' headers; the bound stops a corrupt store's loop.
            let ancestors = std::iter::successors(log.header.parent.as_deref(), |parent| {
                parents.get(parent).copied().flatten()
            });
            let known = ancestors.take_while(|parent| parents.contains_key(parent));
            let kept = Log::continuing(log, log.len, known.take(folded.len()).count());
            book.logs.insert(log.name.clone(), kept);
            book.next_n = book.next_n.max(log.next_n);
        }
        book
    }

    /// Where each log in the store ends, with nothing of it left to write.
    pub fn written(&self) -> impl Iterator<Item = (String, (Lineage, u64))> + '_ {
        let written = self.logs.iter();
        let written = written.filter(|(_, log)| log.len > 0 && log.pending.is_empty());
        written.map(|(name, log)| (name.clone(), (log.lineage, log.next_seq)))
    }

    /// Sets aside each torn tail of `torn`, as [`set_aside_tail`] does,
    /// before its log is next written.
    pub fn set_aside(&mut self, torn: impl IntoIterator<Item = Repair>) {
        for repair in torn {
            if let Repair::TornTail { log, cut, .. } = repair {
                self.torn.insert(log, cut);
            }
        }
    }

    pub fn start(&mut self) {
        self.live = true;
    }

    fn is_live(&self) -> bool {
        self.live && self.failure.is_none()
    }

    /// The log `name`, started first with a header naming `parent` when it
    /// has none; `None` while nothing is logged.
    pub fn opened(&mut self, name: &str, parent: Option<&str>) -> Option<&mut Log> {
        if !self.is_live() {
            return None;
        }
        if !self.logs.contains_key(name) {
            let depth = |parent| self.logs.get(parent).map_or(0, |log: &Log| log.depth + 1);
            let header = Header::new(name, parent);
            let log = Log {
                depth: parent.map_or(0, depth),
                lineage: header.lineage,
                ..Log::default()
            };
            let header = Meta::Header(header);
            self.logs.insert(name.to_owned(), log);
            if !self.append(name, now_ms(), None, Out::Meta(&header)) {
                self.logs.remove(name);
                return None;
            }
        }
        self.logs.get_mut(name)
    }

    /// Queues `meta` for the log `name`; whether it was queued.
    fn meta(&mut self, name: &str, meta: &Meta) -> bool {
        self.opened(name, None).is_some() && self.append(name, now_ms(), None, Out::Meta(meta))
    }

    /// Queues the next record of the log `name`, made at `t`: `body` by
    /// `by`. Whether it was queued: a record that is not stops the logging.
    fn append(&mut self, name: &str, t: u64, by: Option<&Author>, body: Out<'_>) -> bool {
        let Some(log) = self.logs.get_mut(name) else {
            self.failure = Some("no log".to_owned());
            return false;
        };
        let (Some(next_seq), Some(next_n)) =
            (log.next_seq.checked_add(1), self.next_n.checked_add(1))
        else {
            self.failure = Some("record number overflow".to_owned());
            return false;
        };
        let stamp = Stamp {
            n: self.next_n,
            seq: log.next_seq,
            t,
        };
        match write(&mut log.pending, stamp, by, body) {
            Ok(()) => {
                log.next_seq = next_seq;
                self.next_n = next_n;
                true
            }
            Err(failure) => {
                self.failure = Some(failure.to_string());
                false
            }
        }
    }

    /// Queues the unsaved changes of `conversation` for the log `name`, or
    /// one reset when it does not continue the log
    /// ([`Conversation::continues`]), empties its outbox and marks it as
    /// continuing the log; the changes queued, each stamped with when it
    /// was made. While nothing is logged the outbox is emptied all the
    /// same, and the next save writes a reset. Each image is stored as a
    /// blob through `put`.
    pub fn save(
        &mut self,
        put: &mut dyn FnMut(String, Vec<u8>) -> io::Result<()>,
        name: &str,
        conversation: &mut Conversation,
    ) -> Vec<ChangeRecord> {
        let Some(log) = self.opened(name, None) else {
            return stamp_all(conversation.take_unsaved());
        };
        let (lineage, held) = (log.lineage, log.changes);
        let continues = conversation.continues(lineage, held);
        let unsaved = conversation.take_unsaved();
        let changes = if continues {
            unsaved
        } else {
            vec![ChangeRecord {
                change: Change::Reset {
                    state: Box::new(conversation.view()),
                },
                by: None,
                at: None,
            }]
        };
        if changes.is_empty() {
            conversation.continue_log(lineage, held);
            return changes;
        }
        let mut queued = Vec::with_capacity(changes.len());
        for recorded in stamp_all(changes) {
            if !self.queue(put, name, &recorded) {
                break;
            }
            queued.push(recorded);
        }
        let held = held.saturating_add(queued.len() as u64);
        if let Some(log) = self.logs.get_mut(name) {
            log.started = true;
            log.changes = held;
        }
        conversation.continue_log(lineage, held);
        queued
    }

    /// Queues `conversation`'s unsaved changes (or one reset when it does not
    /// continue the log) without cloning or mutating `conversation`. Returns
    /// the `(lineage, changes)` to apply via [`Conversation::take_unsaved`] and
    /// [`Conversation::continue_log`] once flushed.
    pub fn stage(
        &mut self,
        put: &mut dyn FnMut(String, Vec<u8>) -> io::Result<()>,
        name: &str,
        conversation: &Conversation,
    ) -> Option<(Lineage, u64)> {
        let log = self.opened(name, None)?;
        let (lineage, held) = (log.lineage, log.changes);
        let continues = conversation.continues(lineage, held);
        let mut queued = 0u64;
        if continues {
            let unsaved = conversation.unsaved();
            if unsaved.is_empty() {
                return Some((lineage, held));
            }
            let now = now_ms();
            for recorded in unsaved {
                let at = recorded.at.unwrap_or(now);
                if !self.queue_ref(put, name, &recorded.change, recorded.by.as_ref(), at) {
                    break;
                }
                queued += 1;
            }
        } else {
            let reset = Change::Reset {
                state: Box::new(conversation.view()),
            };
            if self.queue_ref(put, name, &reset, None, now_ms()) {
                queued = 1;
            }
        }
        let held = held.saturating_add(queued);
        if let Some(log) = self.logs.get_mut(name) {
            log.started = true;
            log.changes = held;
        }
        Some((lineage, held))
    }

    /// Queues `recorded`, its images stored as blobs, for the log `name`;
    /// whether it was queued.
    fn queue(
        &mut self,
        put: &mut dyn FnMut(String, Vec<u8>) -> io::Result<()>,
        name: &str,
        recorded: &ChangeRecord,
    ) -> bool {
        let at = recorded.at.unwrap_or_default();
        self.queue_ref(put, name, &recorded.change, recorded.by.as_ref(), at)
    }

    /// Queues one change by reference, storing inline images as blobs.
    fn queue_ref(
        &mut self,
        put: &mut dyn FnMut(String, Vec<u8>) -> io::Result<()>,
        name: &str,
        change: &Change,
        by: Option<&Author>,
        at: u64,
    ) -> bool {
        match store_change(change, put) {
            Ok(stored) => {
                let change = Out::Change(stored.as_ref().unwrap_or(change));
                self.append(name, at, by, change)
            }
            Err(failure) => {
                self.failure = Some(format!("storing an image failed: {failure}"));
                false
            }
        }
    }

    /// Queues the saved value `key` of the log `name` when it changed;
    /// `None` or `null` when it was removed. With `starts`, the change
    /// starts the log.
    pub fn save_value(&mut self, name: &str, key: &str, value: Option<Value>, starts: bool) {
        let value = value.filter(|value| !value.is_null());
        let known = self.logs.get(name).and_then(|log| log.state.get(key));
        if known == value.as_ref() {
            return;
        }
        let meta = Meta::State {
            key: key.to_owned(),
            value: value.clone(),
        };
        if self.meta(name, &meta)
            && let Some(log) = self.logs.get_mut(name)
        {
            log.started |= starts;
            match value {
                Some(value) => log.state.insert(key.to_owned(), value),
                None => log.state.remove(key),
            };
        }
    }

    /// Queues the saved values of the log `name` that differ from `known`,
    /// and the removal of each of `known` that `values` does not have.
    pub fn states(
        &mut self,
        name: &str,
        known: Option<&BTreeMap<String, Value>>,
        values: &BTreeMap<String, Value>,
    ) {
        let removed = known.into_iter().flat_map(BTreeMap::keys);
        let removed: Vec<String> = removed
            .filter(|key| !values.contains_key(*key))
            .cloned()
            .collect();
        for key in removed {
            self.save_value(name, &key, None, true);
        }
        for (key, value) in values {
            self.save_value(name, key, Some(value.clone()), true);
        }
    }

    /// Starts the log `to` in `store` as a copy of the log `from` up to a
    /// turn boundary selected by `point`, with a header
    /// of its own and a fresh lineage, and goes on after it; the copy as
    /// read. A fork of an empty source writes its header if not yet stored.
    fn fork(
        &mut self,
        store: &dyn Store,
        (from, to): (&str, &str),
        point: ForkPoint,
        state: impl FnOnce(
            Lineage,
            Lineage,
            u64,
            &Conversation,
        ) -> Result<BTreeMap<String, Value>, SessionError>,
    ) -> Result<Folded, SessionError> {
        if !self.is_live()
            || from == to
            || self.logs.contains_key(to)
            || log_lines(store, to)?.is_some()
        {
            return Err(io::Error::other(format!("cannot start fork log `{to}`")).into());
        }
        let missing = || io::Error::other(format!("no source log `{from}` for fork"));
        let lines = match log_lines(store, from)? {
            Some(lines) => lines,
            None => {
                let source = match point {
                    ForkPoint::Through(None) => self.opened(from, None),
                    ForkPoint::Checkpoint { lineage, seq: 0 } => {
                        self.logs.get_mut(from).filter(|log| log.lineage == lineage)
                    }
                    _ => None,
                }
                .ok_or_else(missing)?;
                // Keep the source's allocated lineage and stamp even when no changes started it.
                source.started = true;
                self.flush(store)?;
                log_lines(store, from)?.ok_or_else(missing)?
            }
        };
        let selected = crate::fork::prefix(from, &lines, point)?;
        let mut bytes = Vec::new();
        let header = Header::new(to, None);
        let lineage = header.lineage;
        write(
            &mut bytes,
            selected.header,
            None,
            Out::Meta(&Meta::Header(header)),
        )
        .map_err(io::Error::from)?;
        bytes.extend_from_slice(selected.records);
        let read = |blob: &str| read_blob(store, blob);
        let mut copy = LogLines::split(bytes);
        let folded = Fold::Whole
            .lines(to, &mut copy, Some(&read))?
            .ok_or_else(|| io::Error::other("empty copy"))?;
        let values = state(
            lineage,
            selected.lineage,
            selected.seq,
            &folded.conversation,
        )?;
        let mut bytes = copy.prefix(u64::MAX).to_vec();
        let mut next_n = self.next_n.max(folded.next_n);
        for (seq, (key, value)) in (folded.next_seq..).zip(values) {
            let meta = Meta::State {
                key,
                value: Some(value),
            };
            let stamp = Stamp {
                n: next_n,
                seq,
                t: now_ms(),
            };
            write(&mut bytes, stamp, None, Out::Meta(&meta)).map_err(io::Error::from)?;
            next_n += 1;
        }
        let mut copy = LogLines::split(bytes);
        let folded = Fold::Whole
            .lines(to, &mut copy, Some(&read))?
            .ok_or_else(|| io::Error::other("empty copy"))?;
        refused(to, store.replace_log(to, 0, copy.prefix(u64::MAX)))?;
        self.next_n = next_n;
        self.wrote = true;
        self.logs
            .insert(to.to_owned(), Log::continuing(&folded, copy.len(), 0));
        Ok(folded)
    }

    pub fn retire(&mut self, name: &str) {
        self.meta(name, &Meta::Retired);
    }

    /// Writes every queued record to `store`: each started log's records
    /// with one write, a subagent's log before its parent's, and the
    /// [`SESSION`] log once any is started. A failed write stops the
    /// logging; one the store refused because another writer changed the
    /// log is [`SessionError::Changed`].
    pub fn flush(&mut self, store: &dyn Store) -> Result<(), SessionError> {
        now(self.flush_async(store))
    }

    /// [`Self::flush`] to an [`AsyncStore`](crate::AsyncStore).
    pub async fn flush_async<S: crate::AsyncStore + ?Sized>(
        &mut self,
        store: &S,
    ) -> Result<(), SessionError> {
        if let Some(failure) = &self.failure {
            return Err(io::Error::other(failure.clone()).into());
        }
        let any = self.logs.values().any(|log| log.started);
        let mut due: Vec<(usize, String)> = self
            .logs
            .iter()
            .filter(|(name, log)| log.started || any && name.as_str() == SESSION)
            .filter(|(_, log)| !log.pending.is_empty())
            .map(|(name, log)| (log.depth, name.clone()))
            .collect();
        due.sort_by(|a, b| b.cmp(a));
        for (_, name) in due {
            let Some(log) = self.logs.get_mut(&name) else {
                continue;
            };
            let mut written = Ok(());
            if let Some(cut) = self.torn.remove(&name) {
                written = set_aside_tail_async(store, &name, log.len, cut)
                    .await
                    .map(drop);
            }
            if written.is_ok() {
                let appended = store.append_log_async(&name, log.len, &log.pending).await;
                written = refused(&name, appended);
            }
            if let Err(failure) = written {
                let why = format!("writing the log {name} failed: {failure}");
                self.failure = Some(why.clone());
                return Err(match failure {
                    SessionError::Changed { .. } => failure,
                    _ => io::Error::other(why).into(),
                });
            }
            log.len += log.pending.len() as u64;
            log.pending.clear();
            self.wrote = true;
        }
        Ok(())
    }
}

/// A running session's logs, appended to as it runs. Every method takes
/// `&self`, so clones share them. Nothing is logged before
/// [`start`](Self::start), nor once a write failed; a default writer has no
/// store and logs nothing.
#[derive(Clone, Default)]
pub struct Writer(Arc<Mutex<Inner>>);

#[derive(Default)]
struct Inner {
    store: Option<Arc<dyn Store>>,
    book: Book,
}

impl Writer {
    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Opens the session in `store` to go on with it, and returns the
    /// session as read (retired agents and their subagents left out).
    ///
    /// Reads like [`Session::read`], so a broken session, or one of
    /// another format, is refused before anything is written. Then each torn tail
    /// is moved to `recovered/<log>-<sha256 of the tail>.part`
    /// ([`Repair::TornTail`]).
    /// Nothing is logged until [`start`](Self::start).
    ///
    /// # Errors
    ///
    /// As [`Session::read`], or when setting a torn tail aside fails.
    pub fn open(store: Arc<dyn Store>) -> Result<(Self, Session), SessionError> {
        let (mut folded, mut repairs) = read_all(&*store, Fold::Whole, None)?;
        for repair in &mut repairs {
            set_aside_tail(&*store, repair)?;
        }
        let book = Book::after(&folded);
        let ends = ends(&folded);
        let skipped = retired(&folded);
        folded.retain(|log| !skipped.contains(&log.name));
        let writer = Self(Arc::new(Mutex::new(Inner {
            store: Some(store),
            book,
        })));
        let session = Session {
            ends,
            ..session_of(folded, repairs)
        };
        Ok((writer, session))
    }

    /// Starts logging, once the host restored the session: what it did to
    /// restore is not logged.
    pub fn start(&self) {
        let mut inner = self.inner();
        if inner.store.is_some() {
            inner.book.start();
        }
    }

    /// Whether records are logged: the writer was started, and no write
    /// failed.
    pub fn is_live(&self) -> bool {
        self.inner().book.is_live()
    }

    /// Why the logging stopped, if it did.
    pub fn failure(&self) -> Option<String> {
        self.inner().book.failure.clone()
    }

    /// Whether a [`flush`](Self::flush) wrote a record to the store, such
    /// as for a host that marks its session saved only once something is.
    pub fn has_written(&self) -> bool {
        self.inner().book.wrote
    }

    /// Starts the log `log`, of an agent spawned by the agent `parent`,
    /// unless it has one.
    pub fn open_log(&self, log: &str, parent: Option<&str>) {
        let _ = self.inner().book.opened(log, parent);
    }

    /// Queues the unsaved changes of `conversation` for the log `log` and
    /// empties its outbox: the changes, each stamped with when it was made
    /// ([`ChangeRecord::at`]). When the conversation does not continue the log
    /// ([`Conversation::continues`]), as when a value made elsewhere
    /// replaced it, one [`Change::Reset`] to the whole value is queued
    /// instead. Either way the conversation then continues the log.
    pub fn save(&self, log: &str, conversation: &mut Conversation) -> Vec<ChangeRecord> {
        let mut inner = self.inner();
        let Inner { store, book } = &mut *inner;
        match store {
            Some(store) => {
                let put = &mut |name: String, bytes: Vec<u8>| put_blob(&**store, &name, &bytes);
                book.save(put, log, conversation)
            }
            None => stamp_all(conversation.take_unsaved()),
        }
    }

    /// Queues the saved value `key` of the log `log`, an agent's id or
    /// [`SESSION`], when it changed; `None` or a `null` value when it was
    /// removed. With `starts`, the change starts the log.
    pub fn save_value(&self, log: &str, key: &str, value: Option<Value>, starts: bool) {
        self.inner().book.save_value(log, key, value, starts);
    }

    /// Starts the log `to` as a copy of the log `from` up to a turn
    /// boundary at or before message `through` (its end with `None`): through
    /// the last record after which no turn runs, no tool call waits for its
    /// result, the model owes no answer and nothing after `through` is in the
    /// conversation. What is queued is written first. The copy keeps the
    /// records' stamps, so [`as_of`](crate::as_of) and
    /// [`summarized_in_log`](crate::summarized_in_log) read it as they read `from`,
    /// and has its own header and lineage. Returns the agent of the copy:
    /// its conversation continues the new log, and its saved values are
    /// those `from` had at the cut. A whole fork of an empty source also
    /// writes the source's header if not yet stored.
    ///
    /// # Errors
    ///
    /// When nothing is logged, the log `to` exists, `from` does not read or
    /// never held `through`, or a write fails.
    pub fn fork_log(
        &self,
        from: &str,
        to: &str,
        through: Option<MessageId>,
    ) -> Result<SavedAgent, SessionError> {
        self.fork_with_state(from, to, ForkPoint::Through(through), |_, _, _, _| {
            Ok(BTreeMap::new())
        })
    }

    /// Publishes a fork with initial saved values in the same atomic write as its prefix.
    /// The callback receives the child lineage, source lineage, last included sequence,
    /// and the copied conversation.
    pub fn fork_with_state(
        &self,
        from: &str,
        to: &str,
        point: ForkPoint,
        state: impl FnOnce(
            Lineage,
            Lineage,
            u64,
            &Conversation,
        ) -> Result<BTreeMap<String, Value>, SessionError>,
    ) -> Result<SavedAgent, SessionError> {
        let mut inner = self.inner();
        let Inner { store, book } = &mut *inner;
        let Some(store) = store else {
            return Err(io::Error::other("the session is not stored").into());
        };
        book.flush(&**store)?;
        let folded = book.fork(&**store, (from, to), point, state)?;
        Ok(SavedAgent {
            id: folded.name,
            started_ms: folded.started_ms,
            conversation: folded.conversation,
            saved: folded.state,
            ..SavedAgent::default()
        })
    }

    /// Queues that the agent of the log `log` is gone for good.
    pub fn retire(&self, log: &str) {
        self.inner().book.retire(log);
    }

    /// Writes every queued record: each started log's records with one
    /// write, a subagent's log before its parent's, so a parent never
    /// refers to a subagent message that is not stored, and the [`SESSION`]
    /// log once any is started. No fsync: written is not yet proof against
    /// a power cut. A failed write stops the logging ([`Self::failure`]).
    ///
    /// # Errors
    ///
    /// When the logging stopped, now or before: a write failed, so what
    /// was queued is not stored and nothing more will be. A writer without
    /// a store keeps nothing and never fails.
    pub fn flush(&self) -> Result<(), SessionError> {
        let mut inner = self.inner();
        let Inner { store, book } = &mut *inner;
        match store {
            Some(store) => book.flush(&**store),
            None => Ok(()),
        }
    }
}

/// Sets aside the torn tail `repair` reports, if it is one, noting in it
/// the file the tail went to: copies the last `cut` bytes of the log `log`,
/// `kept + cut` bytes long, to the file `recovered/<log>-<sha256 of
/// them>.part` (or `recovered/long/<log>/<sha256>.part` when the combined
/// file name exceeds 255 bytes), then replaces the log with the bytes before
/// them. A crash between the two leaves the tail in the log, set aside
/// again by the next open.
///
/// # Errors
///
/// [`SessionError::Changed`], writing nothing, when the log is not
/// `kept + cut` bytes long; or when the store fails.
pub(crate) fn set_aside_tail(store: &dyn Store, repair: &mut Repair) -> Result<(), SessionError> {
    if let Repair::TornTail {
        log,
        kept,
        cut,
        set_aside,
    } = repair
    {
        *set_aside = Some(now(set_aside_tail_async(store, log, *kept, *cut))?);
    }
    Ok(())
}

/// [`set_aside_tail`] of the last `cut` bytes of the log `log` in an
/// [`AsyncStore`](crate::AsyncStore); the file they went to.
async fn set_aside_tail_async<S: crate::AsyncStore + ?Sized>(
    store: &S,
    log: &str,
    kept: u64,
    cut: u64,
) -> Result<String, SessionError> {
    let bytes = store.read_log_async(log).await?;
    let split = usize::try_from(kept)
        .ok()
        .and_then(|kept| bytes.split_at_checked(kept));
    let Some((prefix, tail)) = split.filter(|(_, tail)| tail.len() as u64 == cut) else {
        let log = log.to_owned();
        return Err(SessionError::Changed { log });
    };
    let hash = content_hash(tail).0;
    let leaf = format!("{log}-{hash}.part");
    let name = if leaf.len() <= 255 {
        format!("recovered/{leaf}")
    } else {
        format!("recovered/long/{log}/{hash}.part")
    };
    store.write_file_async(&name, tail).await?;
    let replaced = store.replace_log_async(log, kept + cut, prefix).await;
    refused(log, replaced)?;
    Ok(name)
}

/// The outcome of a write to the log `log`: a refusal because another
/// writer changed it is [`SessionError::Changed`].
pub(crate) fn refused(log: &str, written: Result<(), LogWriteError>) -> Result<(), SessionError> {
    written.map_err(|failure| match failure {
        LogWriteError::Changed => SessionError::Changed {
            log: log.to_owned(),
        },
        LogWriteError::Io(failure) => failure.into(),
    })
}

/// `changes`, each stamped with now unless it says when it was made.
fn stamp_all(changes: Vec<ChangeRecord>) -> Vec<ChangeRecord> {
    let now = now_ms();
    let stamp = |recorded: ChangeRecord| ChangeRecord {
        at: Some(recorded.at.unwrap_or(now)),
        ..recorded
    };
    changes.into_iter().map(stamp).collect()
}
