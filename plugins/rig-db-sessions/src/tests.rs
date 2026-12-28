use std::fs;
use std::path::{Path, PathBuf};

use rig_harness::harness_protocol::{Home, SessionDir, SessionId};
use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::{Author, Conversation};
use rig_harness::rig_core::message::Message;
use rig_harness::rig_memory::{SavedAgent, Session, SessionMeta, Strings};
use rig_harness_test_support::scratch_home;

use super::config::{ConfigError, Origin, parse_spec, resolve};
use super::store::{DbRuntime, DbSessions, Scrub, check_marker};
use super::{DbBackend, DbSessionsPlugin, DbSessionsSettings};

const PASSWORD: &str = "hunter2-s3cret";

/// `[db_sessions]` as `toml` writes it.
fn settings(toml: &str) -> DbSessionsSettings {
    let read = Settings::from_toml(toml).get::<DbSessionsSettings>("db_sessions");
    assert!(read.is_ok(), "{read:?}");
    read.unwrap_or_default()
}

/// What `toml` and `flag` resolve to, with `secrets`, a home at `/home/rig`
/// and a working directory at `/work`.
fn resolved(
    toml: &str,
    flag: Option<&str>,
    secrets: &Secrets,
) -> Result<Option<DbBackend>, ConfigError> {
    let home = Path::new("/home/rig");
    resolve(flag, &settings(toml), secrets, home, || {
        PathBuf::from("/work")
    })
}

fn sqlite(path: &str) -> Option<DbBackend> {
    Some(DbBackend::Sqlite { path: path.into() })
}

#[test]
fn each_way_to_name_a_backend_parses_once_and_anchors_relative_paths() {
    let none = Secrets::default();
    assert_eq!(resolved("", None, &none), Ok(None));
    assert_eq!(
        resolved("[db_sessions]\nsqlite = \"sessions.db\"", None, &none),
        Ok(sqlite("/home/rig/sessions.db"))
    );
    assert_eq!(
        resolved("", Some("sqlite:local.db"), &none),
        Ok(sqlite("/work/local.db"))
    );
    assert_eq!(
        resolved(
            "[db_sessions]\nsqlite = \"a.db\"",
            Some("sqlite:///abs/b.db"),
            &none
        ),
        Ok(sqlite("/abs/b.db")),
        "the flag wins over the settings"
    );
    let postgres = resolved(
        "[db_sessions]\npostgres = \"postgres://rig@db.internal:5433/sessions?sslmode=require\"",
        None,
        &none,
    );
    assert_eq!(
        postgres.ok().flatten().map(|backend| backend.to_string()),
        Some("postgres://rig@db.internal:5433/sessions".to_owned())
    );
    let secrets =
        Secrets::from_iter([("session_db", format!("postgresql://rig:{PASSWORD}@db/rig"))]);
    let secret = resolved("[db_sessions]\nurl_secret = \"session_db\"", None, &secrets);
    let secret = secret.ok().flatten();
    assert_eq!(secret.as_ref().map(DbBackend::kind), Some("postgres"));
    let shown = format!(
        "{secret:?} {}",
        secret.as_ref().map(ToString::to_string).unwrap_or_default()
    );
    assert!(!shown.contains(PASSWORD), "{shown}");
    let secrets = Secrets::from_iter([("session-db", "sqlite:kept.db")]);
    assert_eq!(
        resolved("[db_sessions]\nurl_secret = \"session-db\"", None, &secrets),
        Ok(sqlite("/home/rig/kept.db"))
    );
    assert_eq!(
        resolved(
            "[db_sessions]\nurl_secret = \"session_db\"",
            Some("sqlite:local.db"),
            &none
        ),
        Ok(sqlite("/work/local.db")),
        "the flag needs no secret the settings name"
    );
}

#[test]
fn passwords_ambiguity_and_unknown_values_are_refused_without_repeating_them() {
    let none = Secrets::default();
    let refused = [
        (
            format!("[db_sessions]\npostgres = \"postgres://rig:{PASSWORD}@db/rig\""),
            None,
            ConfigError::InlinePassword(Origin::Postgres),
        ),
        (
            String::new(),
            Some(format!("postgres://rig:{PASSWORD}@db/rig")),
            ConfigError::InlinePassword(Origin::Flag),
        ),
        (
            String::new(),
            Some(format!("postgres://rig@db/rig?password={PASSWORD}")),
            ConfigError::InlinePassword(Origin::Flag),
        ),
        (
            String::new(),
            Some(format!("postgres://rig@db/rig?{PASSWORD}=1")),
            ConfigError::UnsupportedParameter(Origin::Flag),
        ),
        (
            String::new(),
            Some("postgres://rig@db/rig?host=elsewhere".to_owned()),
            ConfigError::UnsupportedParameter(Origin::Flag),
        ),
        (
            format!("db_sessions = \"postgres://rig:{PASSWORD}@db/rig\""),
            None,
            ConfigError::NotTable,
        ),
        (
            String::new(),
            Some(format!("mysql://rig:{PASSWORD}@db/rig")),
            ConfigError::UnknownScheme(Origin::Flag),
        ),
        (
            String::new(),
            Some(format!("postgres://rig:{PASSWORD}@db:notaport/rig")),
            ConfigError::Invalid(Origin::Flag, "invalid port number".to_owned()),
        ),
        (
            "[db_sessions]\nsqlite = \"a.db\"\npostgres = \"postgres://db/rig\"".to_owned(),
            None,
            ConfigError::Conflict("both sqlite and postgres"),
        ),
        (
            "[db_sessions]\nsqlite = \"a.db\"\nurl_secret = \"x\"".to_owned(),
            None,
            ConfigError::Conflict("url_secret with a URL or path"),
        ),
        (
            "[db_sessions]\nsqlite = \"  \"".to_owned(),
            None,
            ConfigError::Empty(Origin::Sqlite),
        ),
        (
            "[db_sessions]\nsqlite = 3".to_owned(),
            None,
            ConfigError::NotText("sqlite"),
        ),
        (
            format!("[db_sessions]\n\"{PASSWORD}\" = \"x\""),
            None,
            ConfigError::UnknownKey,
        ),
        (
            "[db_sessions]\nurl_secret = \"Not A Name\"".to_owned(),
            None,
            ConfigError::BadSecretName,
        ),
        (
            "[db_sessions]\nurl_secret = \"session_db\"".to_owned(),
            None,
            ConfigError::MissingSecret {
                name: "session_db".to_owned(),
                variable: "RIG_SECRET_SESSION_DB".to_owned(),
            },
        ),
    ];
    for (toml, flag, expected) in refused {
        let got = resolved(&toml, flag.as_deref(), &none);
        assert_eq!(got, Err(expected), "{toml} {flag:?}");
        let said = got
            .err()
            .map(|error| format!("{error} {error:?}"))
            .unwrap_or_default();
        assert!(!said.contains(PASSWORD), "{said}");
    }
    let empty = parse_spec(Origin::Flag, "sqlite:", Path::new("/"), false);
    assert_eq!(empty, Err(ConfigError::Empty(Origin::Flag)));
    for toml in [
        format!("[db_sessions]\npostgres = [\"{PASSWORD}\"]"),
        format!("db_sessions = \"postgres://rig:{PASSWORD}@db/rig\""),
        format!("db_sessions = [\"{PASSWORD}\"]"),
    ] {
        let read = Settings::from_toml(&toml).get::<DbSessionsSettings>("db_sessions");
        let said = format!("{read:?}");
        assert!(read.is_ok() && !said.contains(PASSWORD), "{said}");
    }
    let settings = format!(
        "{:?}",
        settings(&format!("[db_sessions]\npostgres = \"{PASSWORD}\""))
    );
    assert_eq!(settings, "{\"postgres\"}");
}

/// A database error never repeats a password, given in the URL's user
/// part (raw or percent-encoded) or as a `password` query value (raw or
/// form-encoded), nor the URL.
#[test]
fn a_database_error_never_shows_a_password() {
    let cases = [
        (
            format!("postgres://rig:{PASSWORD}@db/rig"),
            PASSWORD.to_owned(),
        ),
        (
            "postgres://rig:p%40ss%2Fw0rd@db/rig".to_owned(),
            "p@ss/w0rd".to_owned(),
        ),
        (
            "postgres://rig:p%40ss%2Fw0rd@db/rig".to_owned(),
            "p%40ss%2Fw0rd".to_owned(),
        ),
        (
            format!("postgres://rig@db/rig?password={PASSWORD}&sslmode=require"),
            PASSWORD.to_owned(),
        ),
        (
            "postgres://rig@db/rig?password=a+b%21c".to_owned(),
            "a b!c".to_owned(),
        ),
        (
            "postgres://rig@db/rig?password=a+b%21c".to_owned(),
            "a+b%21c".to_owned(),
        ),
        (
            "postgres://rig@db/rig?%70assword=raw%21val".to_owned(),
            "raw%21val".to_owned(),
        ),
    ];
    for (spec, secret) in cases {
        let backend = parse_spec(Origin::Secret, &spec, Path::new("/"), true);
        assert!(backend.is_ok(), "{spec}: {backend:?}");
        let Ok(backend) = backend else { continue };
        let scrub = Scrub {
            shown: backend.to_string(),
            hidden: backend.hidden(),
        };
        let failure = std::io::Error::other(format!("connect {spec} failed for {secret}"));
        let said = scrub.error(failure).to_string();
        assert!(!said.contains(&secret) && !said.contains(&spec), "{said}");
        assert!(said.starts_with("postgres://rig@db/rig: "), "{said}");
    }
}

/// A call whose caller stopped waiting never runs, and a call that panics
/// fails alone: the next one runs.
#[test]
fn an_expired_call_never_runs_and_a_panic_fails_only_its_call() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    let deadline = || Instant::now() + Duration::from_secs(5);
    let runtime = DbRuntime::start(deadline());
    assert!(runtime.is_ok());
    let Ok(runtime) = runtime else { return };
    let panicked = runtime.run(
        async { std::panic::resume_unwind(Box::new("a call panics")) },
        deadline(),
    );
    assert!(panicked.is_err());
    assert_eq!(runtime.run(async { 7 }, deadline()).ok(), Some(7));
    // Hold the runtime worker busy so the next job deterministically expires while queued.
    let runtime = Arc::new(runtime);
    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let blocker = {
        let runtime = runtime.clone();
        std::thread::spawn(move || {
            runtime.run(
                async move {
                    entered_tx.send(()).ok();
                    release_rx.recv().ok();
                    1
                },
                Instant::now() + Duration::from_secs(5),
            )
        })
    };
    assert!(entered_rx.recv_timeout(Duration::from_secs(2)).is_ok());
    let ran = Arc::new(AtomicBool::new(false));
    let flag = ran.clone();
    let late = runtime.run(
        async move { flag.store(true, Ordering::SeqCst) },
        Instant::now() + Duration::from_millis(20),
    );
    assert_eq!(
        late.err().map(|e| e.kind()),
        Some(std::io::ErrorKind::TimedOut)
    );
    release_tx.send(()).ok();
    assert_eq!(blocker.join().ok().and_then(Result::ok), Some(1));
    assert_eq!(runtime.run(async { 8 }, deadline()).ok(), Some(8));
    assert!(!ran.load(Ordering::SeqCst), "the expired call ran");
}

/// A fresh session directory under `home`.
fn session_dir(home: &Home) -> SessionDir {
    let dir = home.session(&SessionId::generate());
    fs::create_dir_all(dir.path()).ok();
    dir
}

fn backend(home: &Home) -> DbBackend {
    DbBackend::Sqlite {
        path: home.root().join("sessions.db"),
    }
}

/// A session of one agent saying `words`.
fn conversation(words: &[&str]) -> Session {
    let messages = words.iter().map(|word| Message::user(*word));
    let mut session = Session::default();
    session.agents.push(SavedAgent {
        id: "main".to_owned(),
        conversation: Conversation::from_messages(messages),
        ..SavedAgent::default()
    });
    session
}

fn said(session: &Session) -> usize {
    session
        .agents
        .iter()
        .map(|agent| agent.conversation.messages().len())
        .sum()
}

#[test]
fn a_session_round_trips_through_sqlite_and_is_rewritten_listed_and_destroyed() {
    let home = scratch_home("rig-db-sessions-round-trip");
    let dir = session_dir(&home);
    let opener = DbSessions::new(backend(&home)).store_opener();
    let store = opener.open(&dir);
    assert!(
        store.is_ok(),
        "{:?}",
        store.as_ref().err().map(ToString::to_string)
    );
    let Ok(store) = store else { return };
    assert!(
        !dir.path().join("backend").exists(),
        "an open alone writes nothing"
    );
    let mut session = conversation(&["first", "secret sk-123"]);
    assert!(session.save(&*store).is_ok());
    let db = fs::canonicalize(home.root().join("sessions.db")).unwrap_or_default();
    assert_eq!(
        fs::read_to_string(dir.path().join("backend")).ok(),
        Some(format!("sqlite {}\n", db.display()))
    );
    let listing = SessionMeta {
        title: "first".to_owned(),
        ..SessionMeta::default()
    };
    assert!(listing.write(&*store).is_ok());
    drop(store);

    // Another connection, as another process opens it.
    let reopened = DbSessions::new(backend(&home)).store_opener();
    let read = reopened
        .open(&dir)
        .ok()
        .and_then(|store| Session::read(&*store).ok());
    assert_eq!(read.as_ref().map(said), Some(2));
    let listed = reopened
        .open(&dir)
        .ok()
        .and_then(|store| SessionMeta::read(&*store));
    assert_eq!(listed.map(|meta| meta.title).as_deref(), Some("first"));

    let running = session_dir(&home);
    let redact = Strings(|text: &mut String| {
        let hit = text.contains("sk-123");
        *text = text.replace("sk-123", "[REDACTED]");
        hit
    });
    let rewritten = rewrite_stopped(&reopened, &running, &dir, Author::plugin("t"), &redact);
    assert!(rewritten.is_ok(), "{rewritten:?}");
    let store = reopened.open(&dir);
    let Ok(store) = store else { return };
    let text = Session::read(&*store)
        .ok()
        .map(|session| format!("{:?}", session.agents))
        .unwrap_or_default();
    assert!(
        text.contains("[REDACTED]") && !text.contains("sk-123"),
        "{text}"
    );
    assert!(!dir.path().join("logs").exists(), "kept in the database");

    assert!(store.destroy().is_ok());
    assert_eq!(store.logs().ok(), Some(Vec::new()));
    assert_eq!(store.files().ok(), Some(Vec::new()));
    fs::remove_dir_all(home.root()).ok();
}

/// The caller's thread never runs a runtime, so a store used from inside
/// one neither panics nor deadlocks.
#[tokio::test(flavor = "current_thread")]
async fn a_store_is_used_from_inside_a_running_runtime() {
    let home = scratch_home("rig-db-sessions-in-runtime");
    let dir = session_dir(&home);
    let sessions = DbSessions::new(backend(&home));
    let store = sessions.open(&dir);
    assert!(store.is_ok());
    let Ok(store) = store else { return };
    assert!(store.append_log("main", 0, b"x\n").is_ok());
    assert_eq!(store.read_log("main").ok(), Some(b"x\n".to_vec()));
    assert!(store.write_file("meta.json", b"{}").is_ok());
    assert!(store.destroy().is_ok());
    assert_eq!(store.logs().ok(), Some(Vec::new()));
    tokio::task::yield_now().await;
    fs::remove_dir_all(home.root()).ok();
}

#[test]
fn a_session_is_refused_by_every_store_but_its_own() {
    let home = scratch_home("rig-db-sessions-marker");
    let dir = session_dir(&home);
    let sessions = DbSessions::new(backend(&home));
    let wrote = sessions
        .open(&dir)
        .and_then(|store| store.write_file("meta.json", b"{}"));
    assert!(wrote.is_ok());
    let by_default = StoreOpener::default()
        .open(&dir)
        .err()
        .map(|e| e.to_string());
    assert_eq!(
        by_default.as_deref(),
        Some("session uses 'sqlite' storage; enable rig-db-sessions with that backend to open it")
    );
    let elsewhere = DbSessions::new(DbBackend::Sqlite {
        path: home.root().join("other.db"),
    });
    let other = elsewhere.open(&dir).err().map(|e| e.to_string());
    assert!(
        other.as_deref().is_some_and(|other| other
            .starts_with("session is kept in another sqlite database (")
            && other.contains("sessions.db")),
        "{other:?}"
    );
    assert!(!home.root().join("other.db").exists());
    fs::write(
        dir.path().join("backend"),
        "postgres postgres://rig@db/rig\n",
    )
    .ok();
    let other = sessions.open(&dir).err().map(|e| e.to_string());
    assert_eq!(
        other.as_deref(),
        Some(
            "session uses 'postgres' storage; enable rig-db-sessions with that backend to open it"
        )
    );

    let files = session_dir(&home);
    let kept = StoreOpener::default()
        .open(&files)
        .map(|store| store.append_log("main", 0, b"x\n").is_ok());
    assert!(matches!(kept, Ok(true)));
    assert!(check_marker(files.path(), "sqlite").is_err());
    assert!(check_marker(&home.root().join("nowhere"), "sqlite").is_ok());
    fs::remove_dir_all(home.root()).ok();
}

/// An app on `home` with `toml` as its settings and the plugin added.
fn app_with(home: &Home, toml: &str) -> App {
    let mut app = App::new();
    app.insert_resource(RigHome(home.clone()))
        .insert_resource(Settings::from_toml(toml));
    rig_harness::load::<DbSessionsPlugin>(&mut app, "rig-db-sessions", "");
    assert!(app.is_plugin_added::<DbSessionsPlugin>());
    app.finish();
    app
}

#[test]
fn the_plugin_changes_nothing_unconfigured_and_connects_only_when_a_store_opens() {
    let home = scratch_home("rig-db-sessions-plugin");
    let app = app_with(&home, "");
    assert!(!app.world().contains_resource::<StoreOpener>());
    assert!(!app.world().contains_resource::<DbSessionsSettings>());

    let app = app_with(&home, "[db_sessions]\nsqlite = \"sessions.db\"");
    assert!(!home.root().exists(), "building does no I/O");
    let opener = app.world().get_resource::<StoreOpener>().cloned();
    let dir = home.session(&SessionId::generate());
    let opened = opener.map(|opener| opener.open(&dir));
    let read = opened
        .as_ref()
        .and_then(|store| store.as_ref().ok())
        .map(|store| {
            (
                store.logs().ok(),
                store.files().ok(),
                store.read_log("main").err().map(|e| e.kind()),
            )
        });
    assert_eq!(
        read,
        Some((
            Some(Vec::new()),
            Some(Vec::new()),
            Some(std::io::ErrorKind::NotFound)
        ))
    );
    assert!(!home.root().exists(), "a read makes no database file");
    assert!(!dir.path().exists(), "a session read leaves no directory");

    let toml = format!("[db_sessions]\npostgres = \"postgres://rig:{PASSWORD}@db/rig\"");
    let app = app_with(&home, &toml);
    let refused = (app.world().get_resource::<StoreOpener>())
        .and_then(|opener| opener.open(&dir).err())
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(refused.contains("holds a password"), "{refused}");
    assert!(!refused.contains(PASSWORD), "{refused}");
    fs::remove_dir_all(home.root()).ok();
}

/// `rig replay` of a session in a SQLite database not made yet finds no
/// session and makes no file, directory or table.
#[test]
fn a_replay_through_a_missing_database_makes_nothing() {
    use bevy_ecs::reflect::AppTypeRegistry;
    use rig_harness::rig_ecs::prelude::SavedKeys;

    let home = scratch_home("rig-db-sessions-replay");
    let path = home.root().join("nested/sessions.db");
    let opener = DbSessions::new(DbBackend::Sqlite { path: path.clone() }).store_opener();
    let words = ["42-7".to_owned()];
    let registry = AppTypeRegistry::default();
    let ran =
        rig_basics::sessions::replay::run(&words, &home, &opener, &registry, &SavedKeys::default());
    assert_eq!(ran.status, 1, "{ran:?}");
    assert!(ran.stderr.contains("names no saved session"), "{ran:?}");
    assert!(!home.root().exists(), "nothing was made");

    // An existing 0-byte SQLite file also gets zero tables on read-only replay.
    assert!(fs::create_dir_all(home.root().join("nested")).is_ok());
    assert!(fs::write(&path, b"").is_ok());
    let opener = DbSessions::new(DbBackend::Sqlite { path: path.clone() }).store_opener();
    let ran =
        rig_basics::sessions::replay::run(&words, &home, &opener, &registry, &SavedKeys::default());
    assert_eq!(ran.status, 1, "{ran:?}");
    assert_eq!(fs::metadata(&path).map(|m| m.len()).ok(), Some(0));
    fs::remove_dir_all(home.root()).ok();
}
