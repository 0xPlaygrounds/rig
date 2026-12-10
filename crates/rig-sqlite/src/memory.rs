//! [`SqliteSessionStore`]: rig-memory sessions kept in a SQLite database,
//! so a conversation outlives the process and every process that opens the
//! file shares it. It is a rig-memory [`AsyncStore`], for
//! [`load_async`](rig_memory::load_async), [`save_async`](rig_memory::save_async)
//! and an agent's memory. The store makes its three `rig_memory_*` tables
//! when it is opened and leaves every other table alone.
//!
//! ```no_run
//! use rig_core::message::Message;
//! use rig_memory::{load_async, save_async};
//! use rig_sqlite::SqliteSessionStore;
//! use tokio_rusqlite::Connection;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let store = SqliteSessionStore::open(Connection::open("sessions.db").await?).await?;
//! let mut conversation = load_async(&store, "user-123").await?;
//! conversation.push(Message::user("My name is Alice."));
//! save_async(&store, "user-123", &mut conversation).await?;
//! # Ok(()) }
//! ```

use std::io;

use rig_memory::{AsyncStore, LogWriteError, check_log_name, check_name};
use rusqlite::{OptionalExtension, TransactionBehavior, params};
use tokio_rusqlite::Connection;

/// A log's head (its length) and its appends, kept apart from the vector
/// store's tables. A log is the bytes of its chunks in `start` order; an
/// append inserts one chunk, so it writes only its own bytes.
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS rig_memory_logs (
    name TEXT PRIMARY KEY NOT NULL,
    len INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS rig_memory_log_chunks (
    name TEXT NOT NULL,
    start INTEGER NOT NULL,
    bytes BLOB NOT NULL,
    PRIMARY KEY (name, start)
);
CREATE TABLE IF NOT EXISTS rig_memory_files (
    name TEXT PRIMARY KEY NOT NULL,
    bytes BLOB NOT NULL
);
";

/// rig-memory sessions in a SQLite database: one log per conversation and
/// the files, such as image blobs, they name. Cloning shares the
/// connection.
///
/// Each log write is one `IMMEDIATE` transaction that checks the log's
/// length and writes, so of two writers that read a log at one length, in
/// this process or another, one writes and the other gets
/// [`LogWriteError::Changed`]. A crash or a dropped call leaves the whole
/// write or none of it, durable as the connection's `synchronous` setting
/// makes it (SQLite's default, `FULL`, survives power loss). A writer that
/// finds the database locked waits for the connection's busy timeout,
/// 5 seconds unless the caller set another.
#[derive(Clone, Debug)]
pub struct SqliteSessionStore {
    prefix: Option<String>,
    conn: Connection,
}

impl SqliteSessionStore {
    /// The sessions in the database `conn` is open on, making the store's
    /// tables when they are missing.
    ///
    /// # Errors
    ///
    /// When the tables cannot be made.
    pub async fn open(conn: Connection) -> io::Result<Self> {
        conn.call(|conn| Ok(conn.execute_batch(SCHEMA)?))
            .await
            .map_err(io::Error::other)?;
        Ok(Self { conn, prefix: None })
    }

    /// Shares this database connection but selects the named session instead.
    /// Calling this on a scoped store selects a sibling, not a nested scope.
    /// The unscoped store retains the original, unprefixed keys.
    ///
    /// # Errors
    ///
    /// `InvalidInput` if the session ID is not a log name or contains NUL.
    pub fn session(&self, session_id: impl Into<String>) -> io::Result<Self> {
        let id = session_id.into();
        check_log_name(&id)?;
        if id.contains('\0') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("NUL in session ID {id:?}"),
            ));
        }
        // A backslash is forbidden in every public name, including legacy nested files.
        Ok(Self {
            prefix: Some(format!("\\{id}/")),
            conn: self.conn.clone(),
        })
    }

    /// Removes every log and file of this store's session in one
    /// transaction, leaving every other session and the unscoped keys
    /// alone. Removing a session that holds nothing succeeds, so a delete
    /// cut short is finished by running it again.
    ///
    /// # Errors
    ///
    /// `InvalidInput` on a store that selects no session ([`Self::session`]),
    /// so the whole database is never removed; else when the database fails.
    pub async fn destroy_async(&self) -> io::Result<()> {
        let prefix = scope(self.prefix.as_deref())?;
        self.conn
            .call(move |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                for delete in [
                    "DELETE FROM rig_memory_log_chunks WHERE instr(name, ?1) = 1",
                    "DELETE FROM rig_memory_logs WHERE instr(name, ?1) = 1",
                    "DELETE FROM rig_memory_files WHERE instr(name, ?1) = 1",
                ] {
                    tx.prepare_cached(delete)?.execute([&prefix])?;
                }
                Ok(tx.commit()?)
            })
            .await
            .map_err(io::Error::other)
    }

    fn key(&self, name: &str) -> String {
        match &self.prefix {
            Some(prefix) => format!("{prefix}{name}"),
            None => name.to_owned(),
        }
    }

    async fn names(&self, sql: &'static str) -> io::Result<Vec<String>> {
        let prefix = self.prefix.clone();
        self.conn
            .call(move |conn| {
                let mut query = conn.prepare_cached(sql)?;
                let names = query.query_map([prefix.as_deref()], |row| row.get::<_, String>(0))?;
                let names = names.collect::<rusqlite::Result<Vec<_>>>()?;
                Ok(match prefix {
                    Some(prefix) => names
                        .into_iter()
                        .filter_map(|key| key.strip_prefix(&prefix).map(str::to_owned))
                        .collect(),
                    None => names,
                })
            })
            .await
            .map_err(io::Error::other)
    }

    /// Writes `bytes` to the log `name` if it is `len` bytes long, after
    /// the chunks it keeps, or in their place with `replace`.
    async fn write_log(
        &self,
        name: &str,
        len: u64,
        bytes: &[u8],
        replace: bool,
    ) -> Result<(), LogWriteError> {
        check_log_name(name)?;
        let start = if replace { 0 } else { len };
        // No log is longer than `i64::MAX`, so a write naming or reaching
        // such a length is refused.
        let (Ok(held), Ok(start), Some(Ok(end))) = (
            i64::try_from(len),
            i64::try_from(start),
            start.checked_add(bytes.len() as u64).map(i64::try_from),
        ) else {
            return Err(LogWriteError::Changed);
        };
        let (name, bytes) = (self.key(name), bytes.to_vec());
        let wrote = self
            .conn
            .call(move |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let now: Option<i64> = tx
                    .prepare_cached("SELECT len FROM rig_memory_logs WHERE name = ?1")?
                    .query_row([&name], |row| row.get(0))
                    .optional()?;
                if now.unwrap_or(0) != held {
                    return Ok(false);
                }
                if replace {
                    tx.prepare_cached("DELETE FROM rig_memory_log_chunks WHERE name = ?1")?
                        .execute([&name])?;
                }
                tx.prepare_cached(
                    "INSERT INTO rig_memory_logs (name, len) VALUES (?1, ?2)
                     ON CONFLICT (name) DO UPDATE SET len = excluded.len",
                )?
                .execute(params![name, end])?;
                if !bytes.is_empty() {
                    tx.prepare_cached(
                        "INSERT INTO rig_memory_log_chunks (name, start, bytes) VALUES (?1, ?2, ?3)",
                    )?
                    .execute(params![name, start, bytes])?;
                }
                tx.commit()?;
                Ok(true)
            })
            .await
            .map_err(io::Error::other)?;
        if wrote {
            Ok(())
        } else {
            Err(LogWriteError::Changed)
        }
    }
}

/// The session prefix of a scoped store; `InvalidInput` for an unscoped one.
fn scope(prefix: Option<&str>) -> io::Result<String> {
    match prefix {
        Some(prefix) if !prefix.is_empty() => Ok(prefix.to_owned()),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "only a store scoped to one session can be destroyed",
        )),
    }
}

impl AsyncStore for SqliteSessionStore {
    async fn logs_async(&self) -> io::Result<Vec<String>> {
        self.names("SELECT name FROM rig_memory_logs
                    WHERE CASE WHEN ?1 IS NULL THEN instr(name, char(92)) <> 1 ELSE instr(name, ?1) = 1 END").await
    }

    async fn files_async(&self) -> io::Result<Vec<String>> {
        self.names("SELECT name FROM rig_memory_files
                    WHERE CASE WHEN ?1 IS NULL THEN instr(name, char(92)) <> 1 ELSE instr(name, ?1) = 1 END").await
    }

    /// The head and the chunks are read in one transaction, so a log is
    /// read as one write left it.
    async fn read_log_async(&self, name: &str) -> io::Result<Vec<u8>> {
        // Cap pre-allocation so a corrupted `len` row cannot force an OOM.
        const MAX_PREALLOC: usize = 16 * 1024 * 1024;
        check_log_name(name)?;
        let name = self.key(name);
        let log = self
            .conn
            .call(move |conn| {
                let tx = conn.transaction()?;
                let len: Option<i64> = tx
                    .prepare_cached("SELECT len FROM rig_memory_logs WHERE name = ?1")?
                    .query_row([&name], |row| row.get(0))
                    .optional()?;
                let Some(len) = len else {
                    return Ok(None);
                };
                let mut chunks = tx.prepare_cached(
                    "SELECT bytes FROM rig_memory_log_chunks WHERE name = ?1 ORDER BY start",
                )?;
                let mut log =
                    Vec::with_capacity(usize::try_from(len).unwrap_or(0).min(MAX_PREALLOC));
                let mut rows = chunks.query([&name])?;
                while let Some(row) = rows.next()? {
                    let bytes = row.get_ref(0)?.as_blob().map_err(|err| {
                        rusqlite::Error::FromSqlConversionFailure(
                            0,
                            rusqlite::types::Type::Blob,
                            Box::new(err),
                        )
                    })?;
                    log.extend_from_slice(bytes);
                }
                Ok(Some((len, log)))
            })
            .await
            .map_err(io::Error::other)?;
        match log {
            None => Err(io::ErrorKind::NotFound.into()),
            Some((len, log)) if u64::try_from(len).ok() == Some(log.len() as u64) => Ok(log),
            Some((len, log)) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("the log is {len} bytes long, its chunks {}", log.len()),
            )),
        }
    }

    async fn append_log_async(
        &self,
        name: &str,
        len: u64,
        bytes: &[u8],
    ) -> Result<(), LogWriteError> {
        self.write_log(name, len, bytes, false).await
    }

    async fn replace_log_async(
        &self,
        name: &str,
        len: u64,
        bytes: &[u8],
    ) -> Result<(), LogWriteError> {
        self.write_log(name, len, bytes, true).await
    }

    async fn read_file_async(&self, name: &str) -> io::Result<Vec<u8>> {
        check_name(name)?;
        let name = self.key(name);
        self.conn
            .call(move |conn| {
                Ok(conn
                    .prepare_cached("SELECT bytes FROM rig_memory_files WHERE name = ?1")?
                    .query_row([&name], |row| row.get::<_, Vec<u8>>(0))
                    .optional()?)
            })
            .await
            .map_err(io::Error::other)?
            .ok_or_else(|| io::ErrorKind::NotFound.into())
    }

    async fn write_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        check_name(name)?;
        let (name, bytes) = (self.key(name), bytes.to_vec());
        self.conn
            .call(move |conn| {
                conn.prepare_cached(
                    "INSERT INTO rig_memory_files (name, bytes) VALUES (?1, ?2)
                     ON CONFLICT (name) DO UPDATE SET bytes = excluded.bytes",
                )?
                .execute(params![name, bytes])?;
                Ok(())
            })
            .await
            .map_err(io::Error::other)
    }

    async fn append_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        check_name(name)?;
        let (name, mut bytes) = (self.key(name), bytes.to_vec());
        self.conn
            .call(move |conn| {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                if let Some(mut prior) = tx
                    .prepare_cached("SELECT bytes FROM rig_memory_files WHERE name = ?1")?
                    .query_row([&name], |row| row.get::<_, Vec<u8>>(0))
                    .optional()?
                {
                    prior.append(&mut bytes);
                    bytes = prior;
                }
                tx.prepare_cached(
                    "INSERT INTO rig_memory_files (name, bytes) VALUES (?1, ?2)
                 ON CONFLICT (name) DO UPDATE SET bytes = excluded.bytes",
                )?
                .execute(params![name, bytes])?;
                Ok(tx.commit()?)
            })
            .await
            .map_err(io::Error::other)
    }

    async fn remove_file_async(&self, name: &str) -> io::Result<()> {
        check_name(name)?;
        let name = self.key(name);
        self.conn
            .call(move |conn| {
                conn.prepare_cached("DELETE FROM rig_memory_files WHERE name = ?1")?
                    .execute([&name])?;
                Ok(())
            })
            .await
            .map_err(io::Error::other)
    }
}

#[cfg(test)]
mod tests;
