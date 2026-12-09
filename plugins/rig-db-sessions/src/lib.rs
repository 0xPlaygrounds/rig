//! Sessions kept in a SQLite file or a Postgres database instead of each
//! session's directory, for rig agents that share sessions between
//! processes or machines. Off by default; once enabled it does nothing
//! until a backend is named, with `--session-db sqlite:PATH`, or in
//! `settings.toml`:
//!
//! ```toml
//! [db_sessions]
//! sqlite = "sessions.db"                          # under RIG_HOME
//! # postgres = "postgres://rig@db.internal/rig"   # password in PGPASSWORD or ~/.pgpass
//! # url_secret = "session_db"                     # the URL in RIG_SECRET_SESSION_DB
//! ```
//!
//! A password is refused on the command line and in `settings.toml`: give
//! it in a secret, which no tool's process inherits, or to libpq's usual
//! places. Every store call is written through to the database before it
//! returns, from a thread of the plugin's own; the session's directory
//! still holds its lock, its markers and its scratch files, and a
//! `backend` file naming the database, so the default store, or this one
//! on another database, refuses the session instead of opening it empty.
//! A SQLite file is made by the first write, never by a read.
//!
//! ```no_run
//! use rig_db_sessions::DbSessionsPlugin;
//! use rig_harness::prelude::*;
//!
//! let mut app = App::new();
//! app.insert_resource(Settings::from_toml("[db_sessions]\nsqlite = \"sessions.db\""))
//!     .add_plugins(DbSessionsPlugin);
//! ```

use std::io;

use bevy_log::warn;
use rig_harness::prelude::*;

pub mod config;
pub mod store;

pub use config::{ConfigError, DbBackend, DbSessionsSettings, RedactedUrl};
pub use store::{BlockingStore, DbSessions};

#[cfg(test)]
mod tests;

/// The command-line option naming the backend, over the settings.
pub const FLAG: &str = "session-db";

/// The table of `settings.toml` this reads.
pub const SECTION: &str = "db_sessions";

/// Keeps every session in the database `--session-db` or
/// `[db_sessions]` names, through the [`StoreOpener`]. Without either it
/// changes nothing; it opens nothing until a store is first opened, so a
/// build describing itself does no I/O. A backend that cannot be read
/// refuses each store it would open, saying why.
#[derive(Default)]
pub struct DbSessionsPlugin;

impl Plugin for DbSessionsPlugin {
    fn build(&self, app: &mut App) {
        app.add_flag(
            Flag::new(
                FLAG,
                "Keep sessions in a database: sqlite:PATH or a postgres:// URL without a password",
            )
            .value("URL"),
        )
        .add_setting::<DbSessionsSettings>(SECTION);
        let world = app.world_mut();
        // The raw table stays out of the world once read.
        let settings = world.remove_resource::<DbSessionsSettings>();
        let flag = world
            .get_resource::<Invoked>()
            .and_then(|run| run.flag_value(FLAG));
        let secrets = world.get_resource::<Secrets>().cloned().unwrap_or_default();
        let home = RigHome::of(world);
        let cwd = || std::env::current_dir().unwrap_or_default();
        let resolved = config::resolve(
            flag,
            &settings.unwrap_or_default(),
            &secrets,
            home.root(),
            cwd,
        );
        match resolved {
            Ok(None) => {}
            Ok(Some(backend)) => {
                app.insert_resource(DbSessions::new(backend).store_opener());
            }
            Err(problem) => {
                let why = problem.to_string();
                warn!("{why}");
                app.insert_resource(StoreOpener::new(move |_| {
                    Err(io::Error::new(io::ErrorKind::InvalidInput, why.clone()).into())
                }));
            }
        }
    }
}
