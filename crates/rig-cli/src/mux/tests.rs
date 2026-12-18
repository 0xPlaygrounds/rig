#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]

use std::io::{Cursor, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use rig_harness_protocol::{Home, REFUSED_EXIT_CODE, SessionId, fs};

use super::cli::{self, Failure, Request, State};
use super::*;
use crate::test_launch as at;
use crate::test_support::{TempDir, TempHome, need, need_err, need_ok, write_script};

/// What a bridge wrote to its client.
#[derive(Clone, Default)]
struct Sink(Arc<Mutex<Vec<u8>>>);

impl Sink {
    fn bytes(&self) -> Vec<u8> {
        self.0.lock().map(|bytes| bytes.clone()).unwrap_or_default()
    }
}

impl Write for Sink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if let Ok(mut written) = self.0.lock() {
            written.extend_from_slice(bytes);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A field read back: the inverse of [`cli::escape`].
fn unescape(field: &str) -> String {
    let mut text = String::new();
    let mut chars = field.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            text.push(c);
            continue;
        }
        match chars.next() {
            Some('t') => text.push('\t'),
            Some('n') => text.push('\n'),
            Some('r') => text.push('\r'),
            Some(other) => text.push(other),
            None => {}
        }
    }
    text
}

/// The lines `rig mux list` writes for `home`, each as its fields.
fn listed(home: &Home, environment: &str) -> std::io::Result<Vec<Vec<String>>> {
    let mut output = Vec::new();
    cli::list(home, environment, &mut output)?;
    let text = String::from_utf8_lossy(&output).into_owned();
    Ok(text
        .lines()
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect())
}

/// The listed state of `session`.
fn state_of(lines: &[Vec<String>], session: &SessionId) -> Option<String> {
    lines
        .iter()
        .find(|fields| fields.get(1).map(String::as_str) == Some(session.as_str()))
        .and_then(|fields| fields.first().cloned())
}

/// A field keeps a line one line and its tabs the separators, and reads
/// back as the text it was.
#[test]
fn a_field_never_holds_a_separator_and_reads_back() {
    for text in [
        "",
        "plain",
        "a\tb",
        "two\nlines\r\n",
        "back\\slash",
        "\\t is not a tab",
        "\\\\\t\\",
    ] {
        let field = cli::escape(text);
        assert!(!field.contains(['\t', '\n', '\r']), "{field:?}");
        assert_eq!(unescape(&field), text);
    }
}

/// The command line: an environment pinned before any of the four
/// commands, and nothing else.
#[test]
fn the_command_line_takes_four_commands_and_a_pinned_environment() {
    fn read<'a>(args: &[&'a str]) -> Option<(Option<&'a str>, Request<'a>)> {
        cli::parse(args).ok()
    }
    assert_eq!(read(&["list"]), Some((None, Request::List)));
    assert_eq!(read(&["new"]), Some((None, Request::New(None))));
    assert_eq!(
        read(&["--environment", "ab", "new", "dir"]),
        Some((Some("ab"), Request::New(Some("dir"))))
    );
    assert_eq!(
        read(&["--environment=ab", "attach", "name"]),
        Some((Some("ab"), Request::Attach("name")))
    );
    assert_eq!(
        read(&["bridge", "1-2"]),
        Some((None, Request::Bridge("1-2")))
    );
    for refused in [
        &[][..],
        &["--environment", "ab"],
        &["attach"],
        &["bridge", "1-2", "extra"],
        &["list", "--environment", "ab"],
        &["stop", "1-2"],
    ] {
        let failure = need_err!(cli::parse(refused));
        assert!(matches!(failure, Failure::Usage(_)), "{refused:?}");
    }
}

/// The environment is named once, stays the same, and a pinned name that
/// is not its own is refused without naming it.
#[test]
fn an_environment_keeps_its_id_and_refuses_another() {
    let home = TempHome::created("mux", "environment");
    let unnamed = need_err!(cli::environment(&home, Some("00ff")));
    assert!(matches!(unnamed, Failure::Environment(_)));
    assert!(!cli::environment_file(&home).exists());

    let id = need_ok!(cli::environment(&home, None));
    assert_eq!(id.len(), 32);
    assert!(id.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(need_ok!(cli::environment(&home, None)), id);
    assert_eq!(need_ok!(cli::environment(&home, Some(&id))), id);
    let other = need_err!(cli::environment(&home, Some("00ff")));
    assert!(matches!(other, Failure::Environment(_)));

    let another = TempHome::created("mux", "environment-other");
    assert_ne!(need_ok!(cli::environment(&another, None)), id);
}

/// A file that holds no id is an error naming it, never a new identity.
#[test]
fn an_unreadable_environment_id_is_not_replaced() {
    let home = TempHome::created("mux", "environment-bad");
    let file = cli::environment_file(&home);
    need_ok!(make_private(&root(&home)));
    need_ok!(fs::write(&file, "not an id\n"));
    assert!(matches!(
        need_err!(cli::environment(&home, None)),
        Failure::Other(_)
    ));
    assert_eq!(need_ok!(fs::read_to_string(&file)), "not an id\n");
}

/// The list names the environment, then each session by what can be done
/// with it: a saved one, one a holder runs, one whose owner listens, and
/// one an ordinary rig has open.
#[test]
fn the_list_says_which_sessions_run_are_held_can_resume_or_are_busy() {
    let home = TempHome::created("mux", "list");
    let work = home.root().join("a\tworkspace");
    let (resumable, held, running, busy) = (
        need_ok!(home.saved_session()),
        need_ok!(home.saved_session()),
        need_ok!(home.saved_session()),
        need_ok!(home.saved_session()),
    );
    need_ok!(home.session(&resumable).set_working_directory(&work));
    need_ok!(home.session(&resumable).set_name(Some("first")));

    let _held_lock = need!(need_ok!(home.session(&held).hold()));
    let mut record = None;
    need_ok!(Held::announce(&mut record, &home, &held));

    need_ok!(make_private(&session_dir(&home, &running)));
    let _owner = need_ok!(UnixListener::bind(cli::socket(&home, &running)));

    let _busy_lock = need!(need_ok!(home.session(&busy).hold()));

    let lines = need_ok!(listed(&home, "feed"));
    let first = need!(lines.first());
    assert_eq!(first.len(), 5);
    assert_eq!(first.first().map(String::as_str), Some("rig-mux"));
    assert_eq!(first.get(1).map(String::as_str), Some("1"));
    assert_eq!(
        first.get(3).map(|root| unescape(root)),
        Some(home.root().to_string_lossy().into_owned())
    );
    assert_eq!(first.get(4).map(String::as_str), Some("feed"));
    assert!(lines.iter().skip(1).all(|fields| fields.len() == 4));
    assert_eq!(lines.len(), 5);

    let state = |session| state_of(&lines, session);
    assert_eq!(
        state(&resumable).as_deref(),
        Some(State::Resumable.as_str())
    );
    assert_eq!(state(&held).as_deref(), Some(State::Held.as_str()));
    assert_eq!(state(&running).as_deref(), Some(State::Running.as_str()));
    assert_eq!(state(&busy).as_deref(), Some(State::Busy.as_str()));

    let row = need!(
        lines
            .iter()
            .find(|fields| fields.get(1).map(String::as_str) == Some(resumable.as_str()))
    );
    assert_eq!(
        row.get(2).map(|directory| unescape(directory)),
        Some(work.to_string_lossy().into_owned())
    );
    assert_eq!(row.get(3).map(String::as_str), Some("first"));

    // The record goes with the launcher that held the session.
    drop(record);
    let lines = need_ok!(listed(&home, "feed"));
    assert_eq!(
        state_of(&lines, &held).as_deref(),
        Some(State::Busy.as_str())
    );
}

/// A record left by a launcher that is gone holds nothing.
#[test]
fn a_dead_launchers_record_holds_nothing_and_is_removed() {
    let home = TempHome::created("mux", "stale");
    let session = need_ok!(home.saved_session());
    let _lock = need!(need_ok!(home.session(&session).hold()));
    need_ok!(make_private(&session_dir(&home, &session)));
    // No process has this id: it is above every system's largest.
    let stale = holder(&home, &session, u32::try_from(i32::MAX).unwrap_or_default());
    need_ok!(fs::write(&stale, ""));
    assert_eq!(cli::unconnected(&home, &session), Some(State::Busy));
    assert!(!stale.exists());
}

/// The session's directory is the user's alone before anything binds in
/// it, also when it was there with another mode.
#[test]
fn the_sockets_directory_is_private_before_the_agent_starts() {
    let home = TempHome::created("mux", "private");
    let session = need_ok!(home.saved_session());
    let dir = session_dir(&home, &session);
    need_ok!(fs::create_dir_all(&dir));
    need_ok!(fs::set_permissions(&dir, PermissionsExt::from_mode(0o755)));
    let mut record = None;
    need_ok!(Held::announce(&mut record, &home, &session));
    let mode = need_ok!(fs::metadata(&dir)).permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
    // Announced again, as before each start of the agent, it is one record.
    need_ok!(Held::announce(&mut record, &home, &session));
    assert!(holder(&home, &session, std::process::id()).exists());
    drop(record);
    assert!(!holder(&home, &session, std::process::id()).exists());
}

/// What the client writes reaches the owner, the end of its input too, and
/// what the owner answers after that still reaches the client.
#[test]
fn a_bridge_passes_both_directions_and_the_end_of_the_input() {
    let dir = TempDir::created("mux", "bridge");
    let path = dir.path().join("owner.sock");
    let listener = need_ok!(UnixListener::bind(&path));
    let owner = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
        let (mut client, _) = listener.accept()?;
        let mut heard = Vec::new();
        client.read_to_end(&mut heard)?;
        client.write_all(b"answer to ")?;
        client.write_all(&heard)?;
        Ok(heard)
    });
    let stream = need_ok!(UnixStream::connect(&path));
    let sink = Sink::default();
    let input = Cursor::new(b"a question\0\xff".to_vec());
    need_ok!(bridge::pass(&stream, input, sink.clone()));
    let heard = need_ok!(need_ok!(owner.join()));
    assert_eq!(heard, b"a question\0\xff");
    assert_eq!(sink.bytes(), b"answer to a question\0\xff");
}

/// An owner that goes away, as on a reload, ends the bridge though the
/// client still holds its input open.
#[test]
fn a_bridge_ends_when_the_owner_closes() {
    let dir = TempDir::created("mux", "bridge-closed");
    let path = dir.path().join("owner.sock");
    let listener = need_ok!(UnixListener::bind(&path));
    let owner = std::thread::spawn(move || -> std::io::Result<()> {
        let (mut client, _) = listener.accept()?;
        client.write_all(b"going away")
    });
    let stream = need_ok!(UnixStream::connect(&path));
    let (input, _open) = need_ok!(UnixStream::pair());
    let sink = Sink::default();
    need_ok!(bridge::pass(&stream, input, sink.clone()));
    need_ok!(need_ok!(owner.join()));
    assert_eq!(sink.bytes(), b"going away");
}

/// The header names the session, its directory and the environment on one
/// line of its own.
#[test]
fn the_header_is_one_line_naming_session_directory_and_environment() {
    let home = TempHome::created("mux", "header");
    let session = need_ok!(home.saved_session());
    let work = home.root().join("work\nspace");
    need_ok!(home.session(&session).set_working_directory(&work));
    let mut output = Vec::new();
    need_ok!(cli::header(&mut output, &home, &session, "feed"));
    let text = String::from_utf8_lossy(&output).into_owned();
    let line = need!(text.strip_suffix('\n'));
    assert!(!line.contains('\n'));
    let fields: Vec<&str> = line.split('\t').collect();
    assert_eq!(fields.len(), 5);
    assert_eq!(fields.first().copied(), Some("rig-mux"));
    assert_eq!(fields.get(2).copied(), Some(session.as_str()));
    assert_eq!(
        fields.get(3).map(|directory| unescape(directory)),
        Some(work.to_string_lossy().into_owned())
    );
    assert_eq!(fields.get(4).copied(), Some("feed"));
}

/// Each refusal has its exit code, and none starts a holder: the launcher
/// these runs name does not exist.
#[test]
fn refusals_have_their_exit_codes_and_start_nothing() {
    let home = TempHome::created("mux", "refusals");
    let launch = need_ok!(at(&home, Path::new("/nonexistent/rig")));
    let saved = need_ok!(home.saved_session());
    let code = |args: &[&str]| run(&launch, args).ok();
    let refused = Some(ExitCode::from(REFUSED_EXIT_CODE));
    let no_owner = Some(ExitCode::from(cli::NO_OWNER_EXIT_CODE));
    let wrong = Some(ExitCode::from(cli::WRONG_ENVIRONMENT_EXIT_CODE));
    assert_eq!(code(&[]), refused);
    assert_eq!(code(&["detach"]), refused);
    assert_eq!(code(&["bridge", "not an id"]), refused);
    // Saved, and not running: `bridge` starts nothing.
    assert_eq!(code(&["bridge", saved.as_str()]), no_owner);
    assert_eq!(code(&["attach", "1-1"]), no_owner);
    assert_eq!(code(&["attach", "no such name"]), no_owner);
    let _busy = need!(need_ok!(home.session(&saved).hold()));
    assert_eq!(code(&["attach", saved.as_str()]), no_owner);
    // A pinned environment is checked before the session is looked at.
    assert_eq!(
        code(&["--environment", "00ff", "attach", saved.as_str()]),
        wrong
    );
    assert_eq!(code(&["--environment", "00ff", "new"]), wrong);
    assert!(!session_dir(&home, &saved).join("holder.log").exists());
}

/// A holder that stops before its owner listens fails the attach with its
/// exit status and the path of its log, not the log's text, and leaves no
/// record. It was started with the session to resume and the owner front,
/// with no input.
#[test]
fn a_holder_that_stops_during_startup_fails_the_attach_naming_its_log() {
    let home = TempHome::created("mux", "holder-stops");
    let session = need_ok!(home.saved_session());
    let launcher = home.root().join("rig");
    need_ok!(write_script(
        &launcher,
        "echo \"$*\" > \"$RIG_HOME/args\"\n\
         wc -c > \"$RIG_HOME/input\"\n\
         echo 'the holder said why' >&2\n\
         exit 7\n",
    ));
    let launch = need_ok!(at(&home, &launcher));
    let failure = need_err!(run(&launch, &["attach", session.as_str()])).to_string();
    let log = session_dir(&home, &session).join("holder.log");
    assert!(failure.contains(&log.display().to_string()), "{failure}");
    assert!(!failure.contains("the holder said why"), "{failure}");
    assert_eq!(
        need_ok!(fs::read_to_string(&log)).trim(),
        "the holder said why"
    );
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("args"))).trim(),
        format!("--resume {session} --{OWNER_FLAG}")
    );
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("input"))).trim(),
        "0"
    );
    let records = need_ok!(fs::read_dir(session_dir(&home, &session)))
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name != "holder.log")
        .count();
    assert_eq!(records, 0);
}

/// A new session's holder that stops before it holds a session fails the
/// start, naming the log it wrote before the session was known; a
/// directory that is none starts nothing.
#[test]
fn a_new_sessions_holder_that_stops_fails_the_start_naming_its_log() {
    let home = TempHome::created("mux", "new-stops");
    let launcher = home.root().join("rig");
    need_ok!(write_script(
        &launcher,
        "pwd > \"$RIG_HOME/where\"\necho \"$*\" > \"$RIG_HOME/args\"\nexit 3\n",
    ));
    let launch = need_ok!(at(&home, &launcher));
    let missing = home.root().join("no-such-directory");
    let failure = need_err!(run(&launch, &["new", &missing.to_string_lossy()])).to_string();
    assert!(failure.contains("is not a directory"), "{failure}");
    assert!(!home.root().join("args").exists());

    let work = home.root().join("work");
    need_ok!(fs::create_dir_all(&work));
    let failure = need_err!(run(&launch, &["new", &work.to_string_lossy()])).to_string();
    let log = root(&home).join(format!("start-{}.log", std::process::id()));
    assert!(failure.contains(&log.display().to_string()), "{failure}");
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("args"))).trim(),
        format!("--{OWNER_FLAG}")
    );
    let where_ = need_ok!(fs::read_to_string(home.root().join("where")));
    assert_eq!(
        need_ok!(fs::canonicalize(where_.trim())),
        need_ok!(fs::canonicalize(&work))
    );
}
