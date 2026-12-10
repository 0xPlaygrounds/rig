//! [`PostgresSessionStore`]: rig-memory sessions kept in PostgreSQL, so a
//! conversation outlives the process and every worker connected to the
//! database shares it. It is a rig-memory [`AsyncStore`], for
//! [`load_async`](rig_memory::load_async), [`save_async`](rig_memory::save_async)
//! and an agent's memory. The store makes its three `rig_memory_*` tables
//! when it is opened, in the connection's current schema, and leaves every
//! other table alone. It needs no extension.
//!
//! ```no_run
//! use rig_core::message::Message;
//! use rig_memory::{load_async, save_async};
//! use rig_postgres::PostgresSessionStore;
//! use sqlx::PgPool;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let pool = PgPool::connect("postgres://localhost/app").await?;
//! let store = PostgresSessionStore::open(pool).await?;
//! let mut conversation = load_async(&store, "user-123").await?;
//! conversation.push(Message::user("My name is Alice."));
//! save_async(&store, "user-123", &mut conversation).await?;
//! # Ok(()) }
//! ```

use std::io;

use rig_memory::{AsyncStore, LogWriteError, check_log_name, check_name};
use sqlx::PgPool;

/// A log's head (its length) and its appends. A log is the bytes of its
/// chunks in `start` order; an append inserts one chunk, so it writes only
/// its own bytes. The advisory lock lets workers that start at once make
/// the tables one at a time.
const SCHEMA: &str = "
SELECT pg_advisory_xact_lock(hashtext('rig_memory_schema'));
CREATE TABLE IF NOT EXISTS rig_memory_logs (
    name TEXT PRIMARY KEY,
    len BIGINT NOT NULL
);
CREATE TABLE IF NOT EXISTS rig_memory_log_chunks (
    name TEXT NOT NULL,
    start BIGINT NOT NULL,
    bytes BYTEA NOT NULL,
    PRIMARY KEY (name, start)
);
CREATE TABLE IF NOT EXISTS rig_memory_files (
    name TEXT PRIMARY KEY,
    bytes BYTEA NOT NULL
);
";

/// Every write is READ COMMITTED, whatever the server's default: a writer
/// that waited on a racing one then checks the row that one committed, so
/// it is refused, or replaces a file, instead of failing to serialize.
const BEGIN: &str = "BEGIN ISOLATION LEVEL READ COMMITTED";

/// rig-memory sessions in PostgreSQL: one log per conversation and the
/// files, such as image blobs, they name. Cloning shares the pool.
///
/// Each log write is one transaction whose first statement moves the log's
/// length only if it is still the length the writer read, so of two
/// writers that read a log at one length, on any connection, one writes
/// and the other gets [`LogWriteError::Changed`], at any default isolation
/// level. A crash or a dropped
/// call leaves the whole write or none of it, durable once committed under
/// the server's default `synchronous_commit`.
#[derive(Clone, Debug)]
pub struct PostgresSessionStore {
    prefix: Option<String>,
    pool: PgPool,
}

impl PostgresSessionStore {
    /// The sessions in the database `pool` connects to, making the store's
    /// tables in the current schema when they are missing. When all three
    /// are there it runs no DDL, so a role without `CREATE` on the schema
    /// can open tables an owner made, such as by opening the store once as
    /// the owner.
    ///
    /// # Errors
    ///
    /// When the database cannot be reached or the tables cannot be made.
    pub async fn open(pool: PgPool) -> io::Result<Self> {
        let (made,): (bool,) = sqlx::query_as(
            "SELECT count(*) = 3 FROM pg_catalog.pg_tables
             WHERE schemaname = current_schema()
             AND tablename IN ('rig_memory_logs', 'rig_memory_log_chunks', 'rig_memory_files')",
        )
        .fetch_one(&pool)
        .await
        .map_err(io::Error::other)?;
        if !made {
            let mut tx = pool.begin_with(BEGIN).await.map_err(io::Error::other)?;
            sqlx::raw_sql(SCHEMA)
                .execute(&mut *tx)
                .await
                .map_err(io::Error::other)?;
            tx.commit().await.map_err(io::Error::other)?;
        }
        Ok(Self { pool, prefix: None })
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
            pool: self.pool.clone(),
        })
    }

    /// Removes every log and file of this store's session in one
    /// transaction, leaving every other session and the unscoped keys
    /// alone. Removing a session that holds nothing succeeds, so a delete
    /// cut short is finished by running it again. The log heads go first,
    /// so a log write racing the delete waits on its head's row lock and
    /// then finds no head; still, call it only on a session no writer
    /// holds, as a write that starts after the delete makes a new log.
    ///
    /// # Errors
    ///
    /// `InvalidInput` on a store that selects no session ([`Self::session`]),
    /// so the whole database is never removed; else when the database fails.
    pub async fn destroy_async(&self) -> io::Result<()> {
        let prefix = match self.prefix.as_deref() {
            Some(prefix) if !prefix.is_empty() => prefix,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "only a store scoped to one session can be destroyed",
                ));
            }
        };
        let mut tx = self
            .pool
            .begin_with(BEGIN)
            .await
            .map_err(io::Error::other)?;
        for delete in [
            "DELETE FROM rig_memory_logs WHERE starts_with(name, $1)",
            "DELETE FROM rig_memory_log_chunks WHERE starts_with(name, $1)",
            "DELETE FROM rig_memory_files WHERE starts_with(name, $1)",
        ] {
            sqlx::query(delete)
                .bind(prefix)
                .execute(&mut *tx)
                .await
                .map_err(io::Error::other)?;
        }
        tx.commit().await.map_err(io::Error::other)
    }

    fn key(&self, name: &str) -> String {
        match &self.prefix {
            Some(prefix) => format!("{prefix}{name}"),
            None => name.to_owned(),
        }
    }

    async fn names(&self, sql: &'static str) -> io::Result<Vec<String>> {
        let names: Vec<String> = sqlx::query_scalar(sql)
            .bind(self.prefix.as_deref())
            .fetch_all(&self.pool)
            .await
            .map_err(io::Error::other)?;
        Ok(match &self.prefix {
            Some(prefix) => names
                .into_iter()
                .filter_map(|key| key.strip_prefix(prefix).map(str::to_owned))
                .collect(),
            None => names,
        })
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
        let name = self.key(name);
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
        let mut tx = self
            .pool
            .begin_with(BEGIN)
            .await
            .map_err(io::Error::other)?;
        // A log not there yet is started by an insert that a racing one
        // turns into the conditional update, so one of them wins either way.
        let head = if held == 0 {
            sqlx::query(
                "INSERT INTO rig_memory_logs (name, len) VALUES ($1, $2)
                 ON CONFLICT (name) DO UPDATE SET len = EXCLUDED.len
                 WHERE rig_memory_logs.len = 0",
            )
            .bind(&name)
            .bind(end)
        } else {
            sqlx::query("UPDATE rig_memory_logs SET len = $2 WHERE name = $1 AND len = $3")
                .bind(&name)
                .bind(end)
                .bind(held)
        };
        let moved = head.execute(&mut *tx).await.map_err(io::Error::other)?;
        if moved.rows_affected() != 1 {
            return Err(LogWriteError::Changed);
        }
        if replace {
            sqlx::query("DELETE FROM rig_memory_log_chunks WHERE name = $1")
                .bind(&name)
                .execute(&mut *tx)
                .await
                .map_err(io::Error::other)?;
        }
        if !bytes.is_empty() {
            sqlx::query(
                "INSERT INTO rig_memory_log_chunks (name, start, bytes) VALUES ($1, $2, $3)",
            )
            .bind(&name)
            .bind(start)
            .bind(bytes)
            .execute(&mut *tx)
            .await
            .map_err(io::Error::other)?;
        }
        tx.commit().await.map_err(io::Error::other)?;
        Ok(())
    }
}

impl AsyncStore for PostgresSessionStore {
    async fn logs_async(&self) -> io::Result<Vec<String>> {
        self.names("SELECT name FROM rig_memory_logs
                    WHERE CASE WHEN $1::text IS NULL THEN NOT starts_with(name, chr(92)) ELSE starts_with(name, $1) END").await
    }

    async fn files_async(&self) -> io::Result<Vec<String>> {
        self.names("SELECT name FROM rig_memory_files
                    WHERE CASE WHEN $1::text IS NULL THEN NOT starts_with(name, chr(92)) ELSE starts_with(name, $1) END").await
    }

    /// The head and the chunks are read by one statement, so a log is read
    /// as one write left it.
    async fn read_log_async(&self, name: &str) -> io::Result<Vec<u8>> {
        check_log_name(name)?;
        let name = self.key(name);
        let rows: Vec<(i64, Option<Vec<u8>>)> = sqlx::query_as(
            "SELECT l.len, c.bytes FROM rig_memory_logs l
             LEFT JOIN rig_memory_log_chunks c ON c.name = l.name
             WHERE l.name = $1 ORDER BY c.start",
        )
        .bind(&name)
        .fetch_all(&self.pool)
        .await
        .map_err(io::Error::other)?;
        let Some(&(len, _)) = rows.first() else {
            return Err(io::ErrorKind::NotFound.into());
        };
        let log: Vec<u8> = rows
            .into_iter()
            .filter_map(|(_, chunk)| chunk)
            .flatten()
            .collect();
        if u64::try_from(len).ok() != Some(log.len() as u64) {
            let why = format!("the log is {len} bytes long, its chunks {}", log.len());
            return Err(io::Error::new(io::ErrorKind::InvalidData, why));
        }
        Ok(log)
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
        let file: Option<(Vec<u8>,)> =
            sqlx::query_as("SELECT bytes FROM rig_memory_files WHERE name = $1")
                .bind(&name)
                .fetch_optional(&self.pool)
                .await
                .map_err(io::Error::other)?;
        file.map(|(bytes,)| bytes)
            .ok_or_else(|| io::ErrorKind::NotFound.into())
    }

    async fn write_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        check_name(name)?;
        let name = self.key(name);
        let mut tx = self
            .pool
            .begin_with(BEGIN)
            .await
            .map_err(io::Error::other)?;
        sqlx::query(
            "INSERT INTO rig_memory_files (name, bytes) VALUES ($1, $2)
             ON CONFLICT (name) DO UPDATE SET bytes = EXCLUDED.bytes",
        )
        .bind(&name)
        .bind(bytes)
        .execute(&mut *tx)
        .await
        .map_err(io::Error::other)?;
        tx.commit().await.map_err(io::Error::other)
    }

    async fn append_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        check_name(name)?;
        let mut tx = self
            .pool
            .begin_with(BEGIN)
            .await
            .map_err(io::Error::other)?;
        sqlx::query(
            "INSERT INTO rig_memory_files (name, bytes) VALUES ($1, $2)
             ON CONFLICT (name) DO UPDATE SET bytes = rig_memory_files.bytes || EXCLUDED.bytes",
        )
        .bind(self.key(name))
        .bind(bytes)
        .execute(&mut *tx)
        .await
        .map_err(io::Error::other)?;
        tx.commit().await.map_err(io::Error::other)
    }

    async fn remove_file_async(&self, name: &str) -> io::Result<()> {
        check_name(name)?;
        let mut tx = self
            .pool
            .begin_with(BEGIN)
            .await
            .map_err(io::Error::other)?;
        sqlx::query("DELETE FROM rig_memory_files WHERE name = $1")
            .bind(self.key(name))
            .execute(&mut *tx)
            .await
            .map_err(io::Error::other)?;
        tx.commit().await.map_err(io::Error::other)
    }
}

#[cfg(test)]
mod tests;
