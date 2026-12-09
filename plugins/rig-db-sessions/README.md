# rig-db-sessions

`rig_db_sessions::DbSessionsPlugin` keeps the rig agent's sessions in a
SQLite file or a Postgres database instead of each session's directory, so
processes and machines that share the database share the sessions. It is off
by default. Turn it on with `rig plugin enable
rig_db_sessions::DbSessionsPlugin`, in `/plugins`, or in
`$RIG_HOME/settings.toml`:

```toml
[plugins]
enable = ["rig_db_sessions::DbSessionsPlugin"]
```

Enabled, it changes nothing until a database is named. Name one for a run on
the command line, or for every run in `settings.toml`:

```sh
rig --session-db sqlite:sessions.db          # relative to the working directory
rig --session-db postgres://rig@db.internal/rig
```

```toml
[db_sessions]
sqlite = "sessions.db"                          # relative to RIG_HOME
# postgres = "postgres://rig@db.internal:5432/rig"
# url_secret = "session_db"                     # the URL in RIG_SECRET_SESSION_DB
```

Set one of `sqlite`, `postgres` and `url_secret`; `--session-db` wins over
them. A password is refused on the command line and in `settings.toml`
(`user:password@` or `?password=`): give Postgres its password in
`PGPASSWORD` or `~/.pgpass`, or put the whole URL, password included, in a
secret that `url_secret` names. A secret reaches the agent alone, never a
tool's or the shell's process. `--session-db` needs no secret the settings
name. A URL's query may hold only `sslmode`, `sslrootcert`, `sslcert`,
`sslkey` and `application_name`; TLS uses rustls. Errors show a database as
its scheme, user, host, port and name, never its password.

Every store call is written to the database before it returns, from a
thread the plugin starts on the first open, and waits at most 5 seconds in
all, connecting included. A SQLite file (in WAL mode, waiting up to 5
seconds for another process's lock) is made by the first write: reading a
session, as `rig replay` and `/resume` do, never makes one. The session's
directory still holds its lock, its markers, its scratch files
(`agent.log`, spilled tool output) and a `backend` file naming the database:
the SQLite file's path or the Postgres URL without its password. Without the
plugin, or with another database, rig refuses such a session rather than
opening it empty, and the plugin refuses a session kept in its directory.

`rig replay <session> [--at N] [--json]`, from the default sessions plugin,
reads a session through whichever store keeps it, so it replays a database
session too, also one this machine has no directory for.
