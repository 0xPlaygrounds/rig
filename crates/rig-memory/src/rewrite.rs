//! Rewriting a session's saved history in place ([`rewrite`]) through a
//! [`Rewrite`]: [`Strings`] maps every string, [`Messages`] only messages.

use std::collections::BTreeSet;
use std::io;
use std::sync::Arc;

use rig_core::completion::Message;
use rig_core::conversation::{Aside, Author, Change, Conversation, Lineage, ResultFacts};
use rig_core::json_utils::from_value;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::blobs::{BLOBS, blob_names, named_blobs, put_blob, read_blob, store_change};
use crate::format::{Body, LogLines, LogRewrite, Meta, Out, parse, write};
use crate::session::{Fold, read_header, read_logs, torn};
use crate::writer::{refused, set_aside_tail};
use crate::{Files, MemoryStore, SessionError, Stamp, Store};
use rig_core::now_ms;

/// Where a value being rewritten is kept.
#[derive(Clone, Copy, Debug)]
pub enum Place<'a> {
    /// In a record of the log `log` (an agent's id or
    /// [`SESSION`](crate::SESSION)), stamped `stamp`, made by `by`.
    Record {
        /// The log.
        log: &'a str,
        /// The record's stamp.
        stamp: Stamp,
        /// Who made the record.
        by: Option<&'a Author>,
    },
    /// In the file `name`: one of the store's, one a host keeps outside it,
    /// or a copy of either held in memory.
    File {
        /// The file.
        name: &'a str,
    },
}

/// A change applied to every value a session keeps. Each hook edits its
/// argument in place and returns whether it changed anything. Every hook
/// defaults to no change, except [`file`](Self::file), which sends JSON
/// files to [`value`](Self::value), JSON-lines files line by line, and
/// other UTF-8 to [`text`](Self::text). A hook cannot add, drop or re-kind
/// a record. Shared between owners, so it takes `&self`.
pub trait Rewrite: Send + Sync {
    /// A message of a push, a splice or a reset. Images are as stored:
    /// `blob:<sha256>.<ext>` in a push or a splice, inline in a reset;
    /// inline data put in a push or a splice is stored as a blob.
    fn message(&self, at: &Place<'_>, message: &mut Message) -> bool {
        let _ = (at, message);
        false
    }

    /// An aside put or replaced.
    fn aside(&self, at: &Place<'_>, aside: &mut Aside) -> bool {
        let _ = (at, aside);
        false
    }

    /// What the tool calls of an entry of a push, a splice or a reset
    /// published, kept beside its message.
    fn facts(&self, at: &Place<'_>, facts: &mut ResultFacts) -> bool {
        let _ = (at, facts);
        false
    }

    /// A saved value under `key`, or a JSON value of a file (`key` is its
    /// name). A value made `null` is removed.
    fn value(&self, at: &Place<'_>, key: &str, value: &mut Value) -> bool {
        let _ = (at, key, value);
        false
    }

    /// Text of a file that is not JSON.
    fn text(&self, at: &Place<'_>, text: &mut String) -> bool {
        let _ = (at, text);
        false
    }

    /// The file `name`, whole.
    fn file(&self, name: &str, bytes: &mut Vec<u8>) -> bool {
        map_file(self, name, bytes)
    }
}

/// Every string, keys included, of every value: messages, their tool
/// calls' facts and asides through their serde form, saved values, text and
/// every file. Redaction and path remapping are this. A string that is part
/// of a message's or an aside's form, such as a field name or a tag, is
/// left as it is where changing it would make the value unreadable.
///
/// ```
/// use rig_core::conversation::Author;
/// use rig_core::message::Message;
/// use rig_memory::{MemoryStore, Session, Strings, load, rewrite, save};
///
/// let store = MemoryStore::default();
/// let mut conversation = load(&store, "main")?;
/// conversation.push(Message::user("my key is sk-123"));
/// save(&store, "main", &mut conversation)?;
/// let redact = Strings(|text: &mut String| {
///     let hit = text.contains("sk-123");
///     if hit {
///         *text = text.replace("sk-123", "[REDACTED]");
///     }
///     hit
/// });
/// let rewritten = rewrite(&store, Author::plugin("redact"), &redact)?;
/// assert_eq!(rewritten.logs.len(), 1);
/// let main = Session::read(&store)?.agents.remove(0);
/// assert_eq!(main.conversation.messages(), [Message::user("my key is [REDACTED]").into()]);
/// # Ok::<(), rig_memory::SessionError>(())
/// ```
pub struct Strings<F: Fn(&mut String) -> bool + Send + Sync>(pub F);

impl<F: Fn(&mut String) -> bool + Send + Sync> Rewrite for Strings<F> {
    fn message(&self, _: &Place<'_>, message: &mut Message) -> bool {
        map_serde(message, &self.0)
    }

    fn aside(&self, _: &Place<'_>, aside: &mut Aside) -> bool {
        map_serde(aside, &self.0)
    }

    fn facts(&self, _: &Place<'_>, facts: &mut ResultFacts) -> bool {
        map_serde(facts, &self.0)
    }

    fn value(&self, _: &Place<'_>, _: &str, value: &mut Value) -> bool {
        map_strings(value, &self.0)
    }

    fn text(&self, _: &Place<'_>, text: &mut String) -> bool {
        (self.0)(text)
    }
}

/// Only messages; files are left.
pub struct Messages<F: Fn(&mut Message) -> bool + Send + Sync>(pub F);

impl<F: Fn(&mut Message) -> bool + Send + Sync> Rewrite for Messages<F> {
    fn message(&self, _: &Place<'_>, message: &mut Message) -> bool {
        (self.0)(message)
    }

    fn file(&self, _: &str, _: &mut Vec<u8>) -> bool {
        false
    }
}

/// Maps every string (keys included) of `value` through `f`; whether any
/// changed.
pub fn map_strings(value: &mut Value, f: &dyn Fn(&mut String) -> bool) -> bool {
    match value {
        Value::String(text) => f(text),
        Value::Array(items) => items
            .iter_mut()
            .fold(false, |changed, item| map_strings(item, f) | changed),
        Value::Object(map) => {
            let changed = map
                .values_mut()
                .fold(false, |changed, item| map_strings(item, f) | changed);
            rename_keys(map, |key| {
                let mut new = key.to_owned();
                f(&mut new).then_some(new)
            }) | changed
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Apply renames simultaneously, preserving iteration order even with ordered JSON maps.
fn rename_keys(
    map: &mut serde_json::Map<String, Value>,
    rename: impl Fn(&str) -> Option<String>,
) -> bool {
    let edits: Vec<_> = map
        .keys()
        .enumerate()
        .filter_map(|(i, key)| rename(key).map(|new| (i, new)))
        .collect();
    if edits.is_empty() {
        return false;
    }
    let mut edits = edits.into_iter().peekable();
    *map = std::mem::take(map)
        .into_iter()
        .enumerate()
        .map(|(i, (key, value))| {
            let edit = edits.next_if(|(at, _)| *at == i);
            (edit.map_or(key, |(_, new)| new), value)
        })
        .collect();
    true
}

/// Maps every string of `item`'s serde form through `f`, keys included,
/// and reads it back; whether it changed. When the whole map does not read
/// back (it changed a field name or a tag), each string is mapped on its
/// own and kept where it reads back.
fn map_serde<T: Serialize + DeserializeOwned>(
    item: &mut T,
    f: &dyn Fn(&mut String) -> bool,
) -> bool {
    let Ok(mut value) = serde_json::to_value(&*item) else {
        return false;
    };
    if !map_strings(&mut value, f) {
        return false;
    }
    if let Ok(read) = from_value(&value) {
        *item = read;
        return true;
    }
    let Ok(mut kept) = serde_json::to_value(&*item) else {
        return false;
    };
    let mut leaves = Vec::new();
    strings_of(&kept, &mut String::new(), f, &mut leaves);
    let mut changed = false;
    for (path, key) in leaves {
        let mut trial = kept.clone();
        let edited = match (trial.pointer_mut(&path), key) {
            (Some(Value::String(text)), None) => f(text),
            (Some(Value::Object(map)), Some(key)) => {
                let mut new = key.clone();
                f(&mut new)
                    && !map.contains_key(&new)
                    && rename_keys(map, |old| (old == key).then(|| new.clone()))
            }
            _ => false,
        };
        if edited && let Ok(read) = from_value(&trial) {
            *item = read;
            kept = trial;
            changed = true;
        }
    }
    changed
}

/// JSON pointers to changed strings or to the objects holding changed keys.
/// Visit children before their keys so a rename cannot invalidate a later pointer.
fn strings_of(
    value: &Value,
    path: &mut String,
    f: &dyn Fn(&mut String) -> bool,
    leaves: &mut Vec<(String, Option<String>)>,
) {
    let parent = path.len();
    let changes = |text: &str| f(&mut text.to_owned());
    match value {
        Value::String(text) if changes(text) => leaves.push((path.clone(), None)),
        Value::Array(items) => {
            for (at, item) in items.iter().enumerate() {
                path.push('/');
                path.push_str(&at.to_string());
                strings_of(item, path, f, leaves);
                path.truncate(parent);
            }
        }
        Value::Object(map) => {
            for (key, item) in map {
                path.push('/');
                path.push_str(&key.replace('~', "~0").replace('/', "~1"));
                strings_of(item, path, f, leaves);
                path.truncate(parent);
                if changes(key) {
                    leaves.push((path.clone(), Some(key.clone())));
                }
            }
        }
        _ => {}
    }
}

/// The file `name` of `files` through [`Rewrite::file`], written back
/// whole ([`Files::write_file`], atomic) when it changed: whether it did.
/// A file that is not there is left. How a host or a plugin maps a file it
/// keeps from the session outside the session's store, such as a history
/// of prompts.
///
/// # Errors
///
/// When the file cannot be read or written.
pub fn rewrite_file(files: &dyn Files, name: &str, with: &dyn Rewrite) -> io::Result<bool> {
    let mut bytes = match files.read_file(name) {
        Ok(bytes) => bytes,
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(failure) => return Err(failure),
    };
    if !with.file(name, &mut bytes) {
        return Ok(false);
    }
    files.write_file(name, &bytes)?;
    Ok(true)
}

/// The generic file pass of [`Rewrite::file`].
fn map_file<R: Rewrite + ?Sized>(with: &R, name: &str, bytes: &mut Vec<u8>) -> bool {
    let at = Place::File { name };
    if let Ok(mut value) = serde_json::from_slice::<Value>(bytes) {
        if !with.value(&at, name, &mut value) {
            return false;
        }
        let pretty = bytes.trim_ascii_end().contains(&b'\n');
        let written = match pretty {
            true => serde_json::to_vec_pretty(&value),
            false => serde_json::to_vec(&value),
        };
        let Ok(mut written) = written else {
            return false;
        };
        if bytes.ends_with(b"\n") {
            written.push(b'\n');
        }
        *bytes = written;
        return true;
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    let mut lines = Vec::new();
    let mut json_lines = false;
    for line in text.split_inclusive('\n') {
        let (body, end) = line
            .strip_suffix('\n')
            .map_or((line, ""), |body| (body, "\n"));
        let value = serde_json::from_str(body).ok();
        // A torn last line does not disqualify an otherwise valid JSON-lines file.
        if !end.is_empty() && !body.trim().is_empty() {
            json_lines = value.is_some();
            if !json_lines {
                break;
            }
        }
        lines.push((body, end, value));
    }
    if !json_lines {
        let mut text = text.to_owned();
        let changed = with.text(&at, &mut text);
        if changed {
            *bytes = text.into_bytes();
        }
        return changed;
    }
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    for (body, end, value) in lines {
        if let Some(mut value) = value {
            if with.value(&at, name, &mut value) {
                changed = true;
                out.push_str(serde_json::to_string(&value).as_deref().unwrap_or(body));
            } else {
                out.push_str(body);
            }
        } else {
            let mut line = body.to_owned();
            changed |= with.text(&at, &mut line);
            out.push_str(&line);
        }
        out.push_str(end);
    }
    if changed {
        *bytes = out.into_bytes();
    }
    changed
}

/// What [`rewrite`] did.
#[derive(Clone, Debug, Default)]
pub struct Rewritten {
    /// Each log a record of which changed, by name.
    pub logs: Vec<RewrittenLog>,
    /// The store files the rewrite changed.
    pub files: Vec<String>,
    /// The blobs no record named any more, removed.
    pub blobs_removed: Vec<String>,
}

/// A log [`rewrite`] changed.
#[derive(Clone, Debug)]
pub struct RewrittenLog {
    /// Its name: an agent's id, or [`SESSION`](crate::SESSION).
    pub log: String,
    /// How many of its records changed.
    pub records: usize,
}

/// Encode changed records in place of their originals, leaving all other lines verbatim.
fn map_log(
    name: &str,
    lines: &mut LogLines,
    with: &dyn Rewrite,
    blobs: &dyn Store,
    rewrite: &LogRewrite,
) -> Result<usize, SessionError> {
    let mut records = lines.iter();
    let Some((_, _, first)) = records.next() else {
        return Ok(0);
    };
    let (started, mut header) = read_header(name, first)?;
    let mut body = Vec::new();
    let mut changed = 0;
    for (line, _, bytes) in records {
        let refuse = |why| SessionError::record(name, line, why);
        let (stamp, record) = parse(bytes).map_err(refuse)?;
        if map_record(name, stamp, record, with, blobs, &mut body).map_err(refuse)? {
            changed += 1;
        } else {
            body.extend_from_slice(bytes);
            body.push(b'\n');
        }
    }
    if changed == 0 {
        return Ok(0);
    }
    header.lineage = Lineage::fresh();
    header.rewrites.push(rewrite.clone());
    let mut bytes = Vec::with_capacity(body.len() + 256);
    write(&mut bytes, started, None, Out::Meta(&Meta::Header(header))).map_err(io::Error::from)?;
    bytes.extend_from_slice(&body);
    *lines = LogLines::split(bytes);
    Ok(changed)
}

/// Append a replacement to `out` only if the record changed.
fn map_record(
    log: &str,
    stamp: Stamp,
    body: Body,
    with: &dyn Rewrite,
    blobs: &dyn Store,
    out: &mut Vec<u8>,
) -> Result<bool, String> {
    let place = |by| Place::Record { log, stamp, by };
    match body {
        Body::Meta(mut meta) => {
            let Meta::State {
                key,
                value: Some(value),
            } = &mut meta
            else {
                return Ok(false);
            };
            if value.is_null() || !with.value(&place(None), key, value) {
                return Ok(false);
            }
            write(out, stamp, None, Out::Meta(&meta))
        }
        Body::Change(mut recorded) => {
            let by = recorded.by.as_ref();
            if !map_change(&mut recorded.change, &place(by), with)? {
                return Ok(false);
            }
            let stored = store_change(&recorded.change, &mut |name, bytes| {
                put_blob(blobs, &name, &bytes)
            })
            .map_err(|failure| format!("storing an image failed: {failure}"))?;
            let change = stored.as_ref().unwrap_or(&recorded.change);
            write(out, stamp, by, Out::Change(change))
        }
    }
    .map_err(|failure| failure.to_string())?;
    Ok(true)
}

/// Maps the messages, facts and asides of `change` through `with`;
/// whether any changed.
fn map_change(change: &mut Change, at: &Place<'_>, with: &dyn Rewrite) -> Result<bool, String> {
    Ok(match change {
        Change::Push { entries } | Change::Splice { with: entries, .. } => {
            entries.iter_mut().fold(false, |changed, entry| {
                let message = with.message(at, Arc::make_mut(&mut entry.message));
                message | with.facts(at, &mut entry.facts) | changed
            })
        }
        Change::Aside {
            aside: Some(aside), ..
        } => with.aside(at, aside),
        Change::Reset { state } => {
            map_state(state, at, with).map_err(|failure| failure.to_string())?
        }
        Change::Aside { aside: None, .. } | Change::Halt { .. } => false,
    })
}

/// Maps the messages, facts and saved asides of a reset's `state` through
/// `with`, by its serde form; whether any changed.
fn map_state(
    state: &mut Conversation,
    at: &Place<'_>,
    with: &dyn Rewrite,
) -> serde_json::Result<bool> {
    fn edit<T: DeserializeOwned + Serialize>(
        value: &mut Value,
        map: impl FnOnce(&mut T) -> bool,
    ) -> serde_json::Result<bool> {
        let mut typed = from_value(value)?;
        let changed = map(&mut typed);
        if changed {
            *value = serde_json::to_value(&typed)?;
        }
        Ok(changed)
    }
    let mut value = serde_json::to_value(&*state)?;
    let mut changed = false;
    if let Some(Value::Array(messages)) = value.get_mut("messages") {
        for message in messages {
            changed |= edit(message, |typed| with.message(at, typed))?;
        }
    }
    if let Some(Value::Array(metas)) = value.get_mut("meta") {
        for facts in metas.iter_mut().filter_map(|meta| meta.get_mut("facts")) {
            changed |= edit(facts, |typed| with.facts(at, typed))?;
        }
    }
    if let Some(Value::Array(asides)) = value.get_mut("asides") {
        for aside in asides.iter_mut().filter_map(|pair| pair.get_mut(1)) {
            changed |= edit(aside, |typed| with.aside(at, typed))?;
        }
    }
    if changed {
        *state = from_value(&value)?;
    }
    Ok(changed)
}

/// Rewrites the session in `store` through `with`, as done by `by`, in
/// place: every record stays where it is with its stamp, and every value
/// in it goes through `with` (see [`Rewrite`]). Each log a record of which
/// changed gets a fresh lineage and `{t, by}` added to its header's
/// `rewrites`.
///
/// Every log is read strictly, and every
/// changed log is encoded and folded strictly in memory, before anything
/// is written. Then torn tails
/// are set aside (as [`Writer::open`](crate::Writer::open) does), new
/// blobs are stored, each changed log is replaced
/// ([`Store::replace_log`]), every file of the store goes through
/// [`Rewrite::file`] (each written atomically), and blobs no record names
/// any more are removed last.
///
/// What a reader sees: each log is the old one or the new one, whole;
/// across logs a reader during a rewrite may see some rewritten and some
/// not, and each always reads. A crash midway leaves some logs and files
/// rewritten; running the same map again finishes it. A conversation
/// read before the rewrite no longer continues a changed log: [`save`] of
/// it gives [`SessionError::Changed`], and the caller reads it again.
///
/// Not for a session a running [`Writer`](crate::Writer) logs to: no
/// process may rewrite a running session; rig-memory cannot tell, so a
/// program rewriting a rig session first checks that no rig runs it.
/// Files kept outside the store are the program's to map with the same
/// `with` ([`rewrite_file`]).
///
/// # Errors
///
/// As [`Session::read`](crate::Session::read) (a session of another format, or broken, is
/// refused, nothing written), or when a rewritten log would not read
/// (nothing written), or a write fails.
///
/// [`save`]: crate::save
pub fn rewrite(
    store: &dyn Store,
    by: Author,
    with: &dyn Rewrite,
) -> Result<Rewritten, SessionError> {
    let mut logs = read_logs(store)?;
    for (name, lines) in &mut logs {
        Fold::Whole.lines(name, lines, None)?;
    }
    logs.sort_by(|a, b| a.0.cmp(&b.0));
    let attribution = LogRewrite { t: now_ms(), by };
    let blobs = MemoryStore::default();
    let blob = |name: &str| read_blob(&blobs, name).or_else(|_| read_blob(store, name));
    let mut named = BTreeSet::new();
    let mut replacements = Vec::new();
    let mut repairs = Vec::new();
    for (name, mut lines) in logs {
        repairs.extend(torn(&name, &lines));
        let len = lines.len();
        let records = map_log(&name, &mut lines, with, &blobs, &attribution)?;
        if records > 0 {
            // A replacement always starts with the freshly encoded header.
            Fold::Whole.lines(&name, &mut lines, Some(&blob))?;
        }
        named_blobs(lines.prefix(u64::MAX), &mut named);
        if records > 0 {
            replacements.push((RewrittenLog { log: name, records }, len, lines));
        }
    }

    // Nothing was written so far.
    for repair in &mut repairs {
        set_aside_tail(store, repair)?;
    }
    for name in blob_names(&blobs)? {
        put_blob(store, &name, &read_blob(&blobs, &name)?)?;
    }
    let mut rewritten = Rewritten::default();
    for (log, len, new) in replacements {
        refused(
            &log.log,
            store.replace_log(&log.log, len, new.prefix(u64::MAX)),
        )?;
        rewritten.logs.push(log);
    }
    for name in store.files()? {
        if !name.starts_with(BLOBS) && rewrite_file(store, &name, with)? {
            rewritten.files.push(name);
        }
    }
    rewritten.files.sort();
    let mut stored = blob_names(store)?;
    stored.sort();
    for name in stored {
        if !named.contains(&name) {
            store.remove_file(&format!("{BLOBS}{name}"))?;
            rewritten.blobs_removed.push(name);
        }
    }
    Ok(rewritten)
}

#[cfg(test)]
mod tests;
