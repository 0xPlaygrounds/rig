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

use std::{io, ops::DerefMut};

use rig_core::{
    conversation::Conversation,
    wasm_compat::{WasmCompatSend, WasmCompatSync},
};
use rig_memory::{AsyncStore, LogWriteError, SessionError, check_log_name, check_name, save_async};
use sqlx::{Connection, PgConnection, PgPool, Postgres, Transaction};
use tokio::sync::{Mutex, MutexGuard};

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

/// Pool writes use READ COMMITTED, whatever the server's default: a writer
/// that waited on a racing one then checks the row that one committed, so
/// it is refused, or replaces a file, instead of failing to serialize.
const BEGIN: &str = "BEGIN ISOLATION LEVEL READ COMMITTED";

/// rig-memory sessions in PostgreSQL: one log per conversation and the
/// files, such as image blobs, they name. Cloning shares the pool.
///
/// Pool writes use READ COMMITTED regardless of the server default. The
/// first writer to move a log's length wins. A competing append gets
/// [`LogWriteError::Changed`]. A crash leaves the whole append or none.
#[derive(Clone, Debug)]
pub struct PostgresSessionStore<P = PgPool> {
    prefix: Option<String>,
    pool: P,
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
        if !Self::has_tables(&pool).await? {
            let mut tx = pool.begin_with(BEGIN).await.map_err(io::Error::other)?;
            sqlx::raw_sql(SCHEMA)
                .execute(&mut *tx)
                .await
                .map_err(io::Error::other)?;
            tx.commit().await.map_err(io::Error::other)?;
        }
        Ok(Self { pool, prefix: None })
    }

    /// Whether the store's tables are all in the current schema, so
    /// [`open`](Self::open) would make none.
    ///
    /// # Errors
    ///
    /// When the database cannot be reached.
    pub async fn has_tables(pool: &PgPool) -> io::Result<bool> {
        let (made,): (bool,) = sqlx::query_as(
            "SELECT count(*) = 3 FROM pg_catalog.pg_tables
             WHERE schemaname = current_schema()
             AND tablename IN ('rig_memory_logs', 'rig_memory_log_chunks', 'rig_memory_files')",
        )
        .fetch_one(pool)
        .await
        .map_err(io::Error::other)?;
        Ok(made)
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

    /// Stage the log and blobs in a caller-owned READ COMMITTED transaction
    /// in this store's database and schema. Adopt the returned conversation
    /// only after commit. On rollback retry with the unchanged original.
    /// If commit is uncertain, check the persisted revision first.
    ///
    /// # Errors
    ///
    /// As [`save_async`], including [`SessionError::Changed`] on conflict.
    /// Roll back the transaction on error or cancellation.
    pub async fn save_in_tx(
        &self,
        tx: &mut Transaction<'_, Postgres>,
        log: &str,
        conversation: &Conversation,
    ) -> Result<Conversation, SessionError> {
        let mut staged = conversation.clone();
        let mut savepoint = tx.begin().await.map_err(io::Error::other)?;
        let store = PostgresSessionStore {
            prefix: self.prefix.clone(),
            pool: Mutex::new(savepoint.as_mut()),
        };
        save_async(&store, log, &mut staged).await?;
        savepoint.commit().await.map_err(io::Error::other)?;
        Ok(staged)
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
        let Some(prefix) = &self.prefix else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "only a store scoped to one session can be destroyed",
            ));
        };
        let mut db = self.pool.connection().await?;
        let mut tx = begin_write(&mut db).await?;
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
}

// AsyncStore borrows a shared store. SQLx needs an exclusive connection.
pub trait Source: WasmCompatSync {
    fn connection(
        &self,
    ) -> impl Future<Output = io::Result<impl DerefMut<Target = PgConnection> + WasmCompatSend>>
    + WasmCompatSend;
}

impl Source for PgPool {
    async fn connection(&self) -> io::Result<impl DerefMut<Target = PgConnection>> {
        self.acquire().await.map_err(io::Error::other)
    }
}

impl Source for Mutex<&mut PgConnection> {
    async fn connection(&self) -> io::Result<impl DerefMut<Target = PgConnection>> {
        Ok(MutexGuard::map(self.lock().await, |db| &mut **db))
    }
}

async fn begin_write(db: &mut PgConnection) -> io::Result<Transaction<'_, Postgres>> {
    if db.is_in_transaction() {
        db.begin().await
    } else {
        db.begin_with(BEGIN).await
    }
    .map_err(io::Error::other)
}

impl<P: Source> PostgresSessionStore<P> {
    fn key(&self, name: &str) -> String {
        format!("{}{name}", self.prefix.as_deref().unwrap_or_default())
    }

    async fn names(&self, sql: &'static str) -> io::Result<Vec<String>> {
        sqlx::query_scalar(sql)
            .bind(self.prefix.as_deref())
            .fetch_all(&mut *self.pool.connection().await?)
            .await
            .map_err(io::Error::other)
    }

    async fn mutate_file(&self, name: &str, put: Option<(&[u8], bool)>) -> io::Result<()> {
        check_name(name)?;
        let key = self.key(name);
        let query = match put {
            Some((bytes, append)) => sqlx::query(
                "INSERT INTO rig_memory_files (name, bytes) VALUES ($1, $2)
                 ON CONFLICT (name) DO UPDATE SET bytes = CASE WHEN $3
                    THEN rig_memory_files.bytes || EXCLUDED.bytes ELSE EXCLUDED.bytes END",
            )
            .bind(key)
            .bind(bytes)
            .bind(append),
            None => sqlx::query("DELETE FROM rig_memory_files WHERE name = $1").bind(key),
        };
        let mut db = self.pool.connection().await?;
        let mut tx = begin_write(&mut db).await?;
        query.execute(&mut *tx).await.map_err(io::Error::other)?;
        tx.commit().await.map_err(io::Error::other)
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
        let length = |n| i64::try_from(n).map_err(|_| LogWriteError::Changed);
        let held = length(len)?;
        let start = if replace { 0 } else { held };
        let end = start
            .checked_add(length(bytes.len() as u64)?)
            .ok_or(LogWriteError::Changed)?;
        let mut db = self.pool.connection().await?;
        let mut tx = begin_write(&mut db).await?;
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

impl<P: Source> AsyncStore for PostgresSessionStore<P> {
    async fn logs_async(&self) -> io::Result<Vec<String>> {
        self.names("SELECT substr(name, 1 + coalesce(length($1::text), 0)) FROM rig_memory_logs
                    WHERE CASE WHEN $1::text IS NULL THEN NOT starts_with(name, chr(92)) ELSE starts_with(name, $1) END").await
    }

    async fn files_async(&self) -> io::Result<Vec<String>> {
        self.names("SELECT substr(name, 1 + coalesce(length($1::text), 0)) FROM rig_memory_files
                    WHERE CASE WHEN $1::text IS NULL THEN NOT starts_with(name, chr(92)) ELSE starts_with(name, $1) END").await
    }

    /// The head and the chunks are read by one statement, so a log is read
    /// as one write left it.
    async fn read_log_async(&self, name: &str) -> io::Result<Vec<u8>> {
        check_log_name(name)?;
        let rows: Vec<(i64, Option<Vec<u8>>)> = sqlx::query_as(
            "SELECT l.len, c.bytes FROM rig_memory_logs l
             LEFT JOIN rig_memory_log_chunks c ON c.name = l.name
             WHERE l.name = $1 ORDER BY c.start",
        )
        .bind(self.key(name))
        .fetch_all(&mut *self.pool.connection().await?)
        .await
        .map_err(io::Error::other)?;
        let Some(&(len, _)) = rows.first() else {
            return Err(io::ErrorKind::NotFound.into());
        };
        let log: Vec<u8> = rows
            .into_iter()
            .flat_map(|(_, chunk)| chunk.unwrap_or_default())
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
        sqlx::query_scalar("SELECT bytes FROM rig_memory_files WHERE name = $1")
            .bind(self.key(name))
            .fetch_optional(&mut *self.pool.connection().await?)
            .await
            .map_err(io::Error::other)?
            .ok_or_else(|| io::ErrorKind::NotFound.into())
    }

    async fn write_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.mutate_file(name, Some((bytes, false))).await
    }

    async fn append_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        self.mutate_file(name, Some((bytes, true))).await
    }

    async fn remove_file_async(&self, name: &str) -> io::Result<()> {
        self.mutate_file(name, None).await
    }
}

#[cfg(test)]
mod tests;
