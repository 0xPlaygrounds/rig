use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_app::TaskPoolPlugin;
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use rig_core::completion::{Message, Reasoning};
use rig_core::conversation::{self, Author};
use rig_ecs::AgentPlugin;
use rig_ecs::agent::{Conversation, Notice};
use rig_ecs::model::ReasoningSetting;
use rig_ecs::session_log::{SessionLog, SessionLogPlugin, SessionStore};
use rig_harness_protocol::{Home, Invocation, SessionDir, SessionId, StartReason};
use rig_harness_test_support::{commit_message, first_agent, scratch_home};
use rig_memory::{DirStore, Files, MemoryStore, SessionMeta, Store, Strings, save};

use super::{
    AppStart, DeleteSession, Scratch, SessionDeleted, SessionPaths, SessionPlugin, StoreOpener,
    log_layer, paths_in, rewrite_stopped,
};
use crate::host::cli::{AppCliExt, Front};
use crate::host::exit::ExitReason;
use crate::host::launcher::{Invoked, LauncherRun};
use crate::load::AppKeepsExt;
use crate::plugin_data::PluginData;
use crate::services::{ProjectRoot, RigHome};

/// What the session plugin said, frame after frame.
#[derive(Resource, Default)]
struct Seen {
    deleted: Vec<SessionId>,
    notices: Vec<String>,
}

fn watch(
    mut deleted: MessageReader<SessionDeleted>,
    mut notices: MessageReader<Notice>,
    mut seen: ResMut<Seen>,
) {
    seen.deleted
        .extend(deleted.read().map(|deleted| deleted.0.clone()));
    seen.notices
        .extend(notices.read().map(|notice| notice.text.clone()));
}

/// The store of the session in `session`, kept in its directory.
fn dir_store(session: &SessionDir) -> Option<DirStore> {
    DirStore::open(session.path()).ok()
}

/// Every directory and file under `dir`, with each file's bytes.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut seen = BTreeMap::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                seen.insert(path.clone(), None);
                dirs.push(path);
            } else {
                seen.insert(path.clone(), fs::read(&path).ok());
            }
        }
    }
    seen
}

#[test]
fn another_session_can_be_deleted_but_not_this_one_nor_one_another_rig_runs() {
    let root = std::env::temp_dir().join(format!("rig-delete-{}", std::process::id()));
    let home = Home::at(&root);
    let saved = |id: &str| {
        let id: SessionId = id.parse().ok()?;
        let session = home.session(&id);
        fs::create_dir_all(session.path()).ok();
        let store = StoreOpener::default().open(&session).ok()?;
        let mut said = conversation::Conversation::from_messages([Message::user("hi")]);
        save(&*store, "agent-1", &mut said).ok()?;
        session.mark_saved().ok()?;
        Some((id, session, store))
    };
    let sessions = (saved("1700000000-1"), saved("1700000000-2"));
    assert!(matches!(sessions, (Some(_), Some(_))), "saved");
    let (Some((id, session, store)), Some((to, copy, _))) = sessions else {
        return;
    };
    // The session plugin needs no agent plugin for its notices.
    let mut app = App::new();
    app.init_resource::<Seen>()
        .insert_resource(RigHome(home.clone()))
        .insert_resource(SessionPaths(session.clone()))
        .insert_resource(SessionStore(store))
        .add_plugins(SessionPlugin)
        .add_systems(Last, watch);
    app.update();
    assert!(copy.is_saved());

    // A session another rig runs, and this one, stay.
    let lock = File::create(copy.launcher_lock()).ok();
    assert!(lock.as_ref().is_some_and(|lock| lock.try_lock().is_ok()));
    app.world_mut().trigger(DeleteSession(to.clone()));
    app.world_mut().trigger(DeleteSession(id.clone()));
    app.update();
    assert!(copy.path().is_dir());
    drop(lock);
    app.world_mut().trigger(DeleteSession(to.clone()));
    app.update();
    let seen = app.world().resource::<Seen>();
    assert_eq!(seen.deleted, std::slice::from_ref(&to));
    assert!(!copy.path().exists());
    let refused = [
        format!("Could not delete session {to}: another rig runs it."),
        format!("Could not delete session {id}: it is this session."),
    ];
    assert_eq!(seen.notices, refused);
    fs::remove_dir_all(&root).ok();
}

/// A delete holds the session's launcher lock, as a rewrite does, from
/// its check until the session is gone, so no launcher resumes it in
/// between; one another rig runs is refused with a rewrite's text.
#[test]
fn a_delete_holds_the_session_lock_as_a_rewrite_does() {
    let home = scratch_home("rig-session-delete-held");
    let (Some(id), Some(here)) = (
        "1700000000-30".parse::<SessionId>().ok(),
        "1700000000-31".parse::<SessionId>().ok(),
    ) else {
        return;
    };
    let (session, here) = (home.session(&id), home.session(&here));
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let saw = seen.clone();
    let stores = StoreOpener::new(move |dir| {
        if let Ok(mut saw) = saw.lock() {
            saw.push(dir.runs_elsewhere());
        }
        Ok(Arc::new(DirStore::open(dir.path())?))
    });
    fs::create_dir_all(session.path()).ok();
    let mut app = App::new();
    app.add_message::<Notice>()
        .init_resource::<Seen>()
        .insert_resource(RigHome(home.clone()))
        .insert_resource(SessionPaths(here.clone()))
        .insert_resource(stores.clone())
        .add_plugins(SessionPlugin)
        .add_systems(Last, watch);
    drop(std::panic::take_hook());
    app.update();
    let lock = File::create(session.launcher_lock()).ok();
    assert!(lock.as_ref().is_some_and(|lock| lock.try_lock().is_ok()));
    let rewrite = rewrite_stopped(&stores, &here, &session, Author::plugin("p"), &redact());
    app.world_mut().trigger(DeleteSession(id.clone()));
    app.update();
    drop(lock);
    let refused = format!(
        "Could not delete session {id}: {}.",
        rewrite.err().map(|why| why.to_string()).unwrap_or_default()
    );
    assert_eq!(app.world().resource::<Seen>().notices, [refused]);
    if let Ok(mut seen) = seen.lock() {
        seen.clear();
    }
    app.world_mut().trigger(DeleteSession(id.clone()));
    app.update();
    assert!(!session.path().exists());
    assert_eq!(app.world().resource::<Seen>().deleted, [id]);
    let held = seen.lock().map(|seen| seen.clone()).unwrap_or_default();
    assert_eq!(held, [true], "its store was opened under the lock");
    fs::remove_dir_all(home.root()).ok();
}

/// A delete reaches a store a plugin keeps outside the session's
/// directory, keyed by the session's id, and a delete a crash cut short
/// after marking the session is hidden, then finished by the next start.
#[test]
fn a_delete_reaches_a_store_kept_elsewhere_and_the_next_start_finishes_a_cut_short_one() {
    let home = scratch_home("rig-session-delete");
    let elsewhere = home.root().join("elsewhere");
    let kept = elsewhere.clone();
    let stores = StoreOpener::new(move |dir| {
        let id = dir.id().map(|id| id.to_string()).unwrap_or_default();
        Ok(Arc::new(DirStore::open(kept.join(id))?))
    });
    let saved_in = |id: &str| {
        let id: SessionId = id.parse().ok()?;
        let session = home.session(&id);
        fs::create_dir_all(session.path()).ok();
        let store = stores.open(&session).ok()?;
        let mut said = conversation::Conversation::from_messages([Message::user("hi")]);
        save(&*store, "agent-1", &mut said).ok()?;
        session.mark_saved().ok()?;
        session.is_saved().then_some((id, session))
    };
    let sessions = (
        saved_in("1700000000-20"),
        saved_in("1700000000-21"),
        saved_in("1700000000-22"),
    );
    assert!(matches!(sessions, (Some(_), Some(_), Some(_))), "saved");
    let (Some((gone, gone_dir)), Some((cut, cut_dir)), Some((here, here_dir))) = sessions else {
        return;
    };
    let start = |stores: &StoreOpener| {
        let mut app = App::new();
        app.add_message::<Notice>()
            .init_resource::<Seen>()
            .insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(here_dir.clone()))
            .insert_resource(stores.clone())
            .add_plugins(SessionPlugin)
            .add_systems(Last, watch);
        drop(std::panic::take_hook());
        app
    };
    let logs = |id: &SessionId| elsewhere.join(id.to_string()).join("logs");
    let mut app = start(&stores);
    app.update();
    app.world_mut().trigger(DeleteSession(gone.clone()));
    app.update();
    assert!(!gone_dir.path().exists() && !logs(&gone).exists());
    assert_eq!(app.world().resource::<Seen>().deleted, [gone]);

    // A crash right after marking: nothing is removed yet, but the session
    // is no longer listed.
    assert!(cut_dir.mark_deleting().is_ok());
    assert!(!cut_dir.is_saved() && logs(&cut).exists());
    let mut next = start(&stores);
    next.update();
    assert!(!cut_dir.path().exists() && !logs(&cut).exists());
    assert_eq!(next.world().resource::<Seen>().deleted, [cut]);
    assert!(
        here_dir.is_saved() && logs(&here).exists(),
        "this one stays"
    );
    fs::remove_dir_all(home.root()).ok();
}

/// The layout and logs rig wrote before `rig-session/1`: `<agent>.jsonl`
/// at the top of the session directory, and its blobs.
fn write_old_layout(session: &SessionDir) {
    let mut log = None;
    for line in include_str!("../../../../rig-memory/src/dir/baseline-session.txt").lines() {
        if let Some(name) = line.strip_prefix("=== ") {
            log = Some(name);
        } else if let Some(blob) = log.and_then(|name| name.strip_prefix("blob ")) {
            fs::create_dir_all(session.path().join("blobs")).ok();
            fs::write(session.path().join("blobs").join(blob), line).ok();
        } else if let Some(agent) = log {
            let path = session.path().join(format!("{agent}.jsonl"));
            let mut bytes = fs::read(&path).unwrap_or_default();
            bytes.extend_from_slice(format!("{line}\n").as_bytes());
            fs::write(path, bytes).ok();
        }
    }
}

/// A session saved in format `rig-session/3`, by the rig before this
/// format, in this rig's layout.
fn write_format_3(session: &SessionDir) {
    let mut file = None;
    for line in include_str!("../../../../rig-memory/src/dir/session-3.txt").lines() {
        if let Some(path) = line.strip_prefix("=== ") {
            let path = session.path().join(path);
            path.parent().map(fs::create_dir_all);
            fs::write(&path, b"").ok();
            file = Some(path);
        } else if let Some(path) = &file {
            let mut bytes = fs::read(path).unwrap_or_default();
            bytes.extend_from_slice(format!("{line}\n").as_bytes());
            fs::write(path, bytes).ok();
        }
    }
}

/// A session an older rig saved is refused before the harness writes
/// anything: resuming a copy of one, in the layout before `rig-session/2`
/// or in format `rig-session/3`, leaves every byte of its directory as it was, its
/// text log included, and what the refused run logged goes to the
/// launcher's run directory.
#[test]
fn resuming_a_session_an_older_rig_saved_changes_none_of_its_bytes() {
    let older: [(&str, fn(&SessionDir)); 2] = [
        ("1700000000-23", write_old_layout),
        ("1700000000-24", write_format_3),
    ];
    let home = scratch_home("rig-session-older");
    for (id, write) in older {
        let Ok(id) = id.parse::<SessionId>() else {
            return;
        };
        let session = home.session(&id);
        fs::create_dir_all(session.path()).ok();
        write(&session);
        fs::write(session.log(), "what the agent did\n").ok();
        for marker in [session.started(), session.path().join("saved")] {
            fs::write(marker, b"").ok();
        }
        fs::write(
            session.directory(),
            home.root().to_string_lossy().as_bytes(),
        )
        .ok();
        let before = snapshot(session.path());
        assert!(session.is_saved() && before.len() > 4, "{before:?}");
        let run = home.run(1);
        fs::create_dir_all(run.path()).ok();

        let mut app = App::new();
        app.insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()))
            .insert_resource(LauncherRun(run.clone()));
        let layer = log_layer(&mut app);
        let file = app.world().resource::<super::TextLog>().file.clone();
        std::io::Write::write_all(&mut super::LogWriter(file), b"this run\n").ok();
        app.add_plugins((TaskPoolPlugin::default(), AgentPlugin, SessionLogPlugin))
            .add_plugins(SessionPlugin);
        drop(std::panic::take_hook());
        app.finish();
        app.update();
        app.update();
        let stored = app.world().contains_resource::<SessionStore>();
        let data = app.world().contains_resource::<PluginData>();
        let refusal = match app.world().get_resource::<ExitReason>() {
            Some(ExitReason::Refused(why)) => why.clone(),
            _ => String::new(),
        };
        drop((app, layer));
        assert!(!stored, "the refused session has no store");
        assert!(
            data,
            "a refused run has plugin data, its session's in memory"
        );
        assert_eq!(snapshot(session.path()), before);
        assert!(
            refusal.contains("made by another version of rig; start a new session"),
            "{refusal}"
        );
        let logged = fs::read_to_string(run.log()).unwrap_or_default();
        assert!(logged.starts_with("this run\n"), "{logged}");
        fs::remove_dir_all(run.path()).ok();
    }
    fs::remove_dir_all(home.root()).ok();
}

#[test]
fn a_sessionless_front_leaves_no_directory_and_a_failed_run_keeps_its_log() {
    let root = std::env::temp_dir().join(format!("rig-sessionless-{}", std::process::id()));
    let home = Home::at(&root);
    let run = home.run(1);
    std::fs::create_dir_all(run.path()).ok();
    let ended = |sessionless: bool, exit: AppExit| {
        let id = format!("{}-{}", u8::from(sessionless), exit.is_success());
        let id: SessionId = id.replace("true", "1").replace("false", "0").parse().ok()?;
        let session = home.session(&id);
        std::fs::create_dir_all(session.path()).ok();
        std::fs::write(session.log(), id.as_str()).ok();
        let front = Front::new("replay").headless();
        let front = if sessionless {
            front.sessionless()
        } else {
            front
        };
        let mut app = App::new();
        app.add_message::<Notice>()
            .insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()))
            .insert_resource(LauncherRun(run.clone()))
            .add_plugins((rig_ecs::AgentPlugin, SessionPlugin))
            .add_front(front);
        assert!(app.runs_front("replay"));
        app.world_mut().write_message(exit);
        app.update();
        Some(session.path().exists())
    };
    assert_eq!(ended(true, AppExit::Success), Some(false));
    assert!(!run.log().exists(), "a run that ended well keeps no log");
    assert_eq!(ended(true, AppExit::from_code(1)), Some(false));
    let log = std::fs::read_to_string(run.log()).ok();
    assert_eq!(log.as_deref(), Some("1-0"), "the launcher points at it");
    // Any run that saved nothing leaves no directory either.
    assert_eq!(ended(false, AppExit::from_code(1)), Some(false));
    let log = std::fs::read_to_string(run.log()).ok();
    assert_eq!(log.as_deref(), Some("0-0"));
    std::fs::remove_dir_all(&root).ok();
}

/// A run that quits its session before anything was saved there removes
/// its directory, whatever its front; a reload, which runs the session
/// again, and a saved session keep it. A switch keeps it too: the launcher
/// reads where to go in its run directory, then removes the unsaved
/// session itself, or runs it on when the next cannot run.
#[test]
fn an_unsaved_session_left_for_good_leaves_no_directory() {
    let home = scratch_home("rig-unsaved-left");
    let left = |id: &str, reason: ExitReason, saved: bool| {
        let id: SessionId = id.parse().ok()?;
        let session = home.session(&id);
        fs::create_dir_all(session.path()).ok();
        if saved {
            session.mark_saved().ok()?;
        }
        let mut app = App::new();
        app.add_message::<Notice>()
            .insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()))
            .add_plugins((rig_ecs::AgentPlugin, SessionPlugin));
        app.update();
        app.world_mut().write_message(reason.exit());
        app.insert_resource(reason);
        app.update();
        Some(session.path().exists())
    };
    let switched = left("1700000000-16", ExitReason::Switch(None), false);
    let quit = left("1700000000-17", ExitReason::Quit, false);
    let reloaded = left("1700000000-18", ExitReason::Reload, false);
    let saved = left("1700000000-19", ExitReason::Switch(None), true);
    drop(std::panic::take_hook());
    fs::remove_dir_all(home.root()).ok();
    assert_eq!(switched, Some(true), "a switch");
    assert_eq!(quit, Some(false), "quit");
    assert_eq!(reloaded, Some(true), "reloaded");
    assert_eq!(saved, Some(true), "saved");
}

/// A front whose runs keep no session never takes a resumed one, such as
/// `rig -r X --export Y`: its run is refused and the session stays. A
/// `/reload` of its own run is no resume.
#[test]
fn a_sessionless_front_refuses_a_resumed_session_and_keeps_it() {
    let home = scratch_home("rig-sessionless-resumed");
    let run = |reason: StartReason| {
        let id: SessionId = "1700000000-9".parse().ok()?;
        let session = home.session(&id);
        fs::create_dir_all(session.path()).ok();
        fs::write(session.started(), b"").ok();
        let mut app = App::new();
        app.add_message::<Notice>()
            .insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()))
            .insert_resource(AppStart(reason))
            .add_plugins((rig_ecs::AgentPlugin, SessionPlugin))
            .add_front(Front::new("export").headless().sessionless());
        let refusal = crate::host::cli::refusal(&mut app);
        app.world_mut().write_message(AppExit::Success);
        app.update();
        Some((refusal, session.path().exists()))
    };
    let resumed = run(StartReason::Resumed);
    let reloaded = run(StartReason::Reloaded);
    drop(std::panic::take_hook());
    fs::remove_dir_all(home.root()).ok();
    let why = "the front `export` keeps no session, so it cannot resume one";
    assert_eq!(resumed, Some((Some(why.to_owned()), true)));
    assert_eq!(reloaded, Some((None, false)));
}

/// A front with a store of its own keeps the session of a run it takes
/// there, such as `rig -r X reply` with a chat thread's store; any other
/// run keeps its session as [`StoreOpener`] does.
#[test]
fn a_fronts_own_store_keeps_only_the_sessions_of_its_runs() {
    let home = scratch_home("rig-front-store");
    let run = |command: Option<&str>| {
        let id: SessionId = "1700000000-11".parse().ok()?;
        let session = home.session(&id);
        fs::create_dir_all(session.path()).ok();
        let thread = MemoryStore::default();
        let opened = thread.clone();
        let reply = Front::new("reply")
            .on_command("reply", "", "Answer a thread")
            .session_store(move |_| Ok(Arc::new(opened.clone())));
        let invoked = Invoked {
            args: Invocation {
                command: command.map(str::to_owned),
                ..Invocation::default()
            },
            terminal: false,
        };
        let mut app = App::new();
        app.add_message::<Notice>()
            .insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()))
            .insert_resource(invoked)
            .add_plugins(SessionPlugin)
            .add_front(reply)
            .add_front(Front::new("print").headless());
        app.finish();
        let mut said = conversation::Conversation::from_messages([Message::user("hi")]);
        let store = app.world().get_resource::<SessionStore>()?.0.clone();
        save(&*store, "agent-1", &mut said).ok()?;
        let kept_in_thread = !thread.logs().ok()?.is_empty();
        Some((app.runs_front("reply"), kept_in_thread))
    };
    let reply = run(Some("reply"));
    let print = run(None);
    drop(std::panic::take_hook());
    fs::remove_dir_all(home.root()).ok();
    assert_eq!(reply, Some((true, true)));
    assert_eq!(print, Some((false, false)));
}

/// A sessionless run never marks its session saved, in a front's own
/// store (such as a question asked in memory) or in its directory, so a
/// crash leaves nothing `/resume` lists; a run that keeps its session
/// does, a front's own store included.
#[test]
fn a_sessionless_run_never_marks_its_session_saved() {
    let home = scratch_home("rig-sessionless-unmarked");
    let crashed = |id: &str, front: Front| {
        let id: SessionId = id.parse().ok()?;
        let session = home.session(&id);
        fs::create_dir_all(session.path()).ok();
        let mut app = App::new();
        app.add_message::<Notice>()
            .insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()))
            .add_plugins((TaskPoolPlugin::default(), AgentPlugin, SessionLogPlugin))
            .add_plugins(SessionPlugin)
            .add_front(front);
        app.finish();
        app.update();
        let agent = first_agent(app.world_mut())?;
        commit_message(app.world_mut(), agent, Message::user("hi")).ok()?;
        app.update();
        let logged = !app
            .world()
            .get_resource::<SessionStore>()?
            .0
            .logs()
            .ok()?
            .is_empty();
        // No exit: the run is cut short.
        drop(app);
        logged.then_some(session.is_saved())
    };
    let in_memory = |front: Front| {
        let store = MemoryStore::default();
        front.session_store(move |_| Ok(Arc::new(store.clone())))
    };
    let asked = crashed(
        "1700000000-12",
        in_memory(Front::new("ask").headless().sessionless()),
    );
    let exported = crashed(
        "1700000000-13",
        Front::new("export").headless().sessionless(),
    );
    let replied = crashed("1700000000-14", in_memory(Front::new("reply").headless()));
    let printed = crashed("1700000000-15", Front::new("print").headless());
    drop(std::panic::take_hook());
    fs::remove_dir_all(home.root()).ok();
    assert_eq!(asked, Some(false), "a sessionless front's own store");
    assert_eq!(exported, Some(false), "a sessionless run's directory");
    assert_eq!(replied, Some(true), "a front's own store");
    assert_eq!(printed, Some(true), "its directory");
}

#[test]
fn a_new_session_starts_new_and_a_second_start_resumes() {
    let root = std::env::temp_dir().join(format!("rig-first-{}", std::process::id()));
    let home = Home::at(&root);
    let id: SessionId = "1700000000-3"
        .parse()
        .unwrap_or_else(|_| SessionId::generate());
    let session = home.session(&id);
    std::fs::create_dir_all(session.path()).ok();
    std::fs::write(session.directory(), root.to_string_lossy().as_bytes()).ok();
    let start = |session: &rig_harness_protocol::SessionDir| {
        let mut app = App::new();
        app.add_message::<Notice>()
            .init_resource::<Seen>()
            .insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()))
            .add_plugins(SessionPlugin)
            .add_systems(Last, watch);
        app.finish();
        app.update();
        app
    };
    let reason = |app: &App| {
        app.world()
            .get_resource::<AppStart>()
            .map(|started| started.0)
    };
    let first = start(&session);
    assert_eq!(reason(&first), Some(StartReason::New));
    // A started session is resumed, whatever else, without a launcher.
    assert_eq!(reason(&start(&session)), Some(StartReason::Resumed));
    drop(std::panic::take_hook());
    std::fs::remove_dir_all(&root).ok();
}

/// A plugin keeps its files of a session in a directory of its own there,
/// beside the agent logs, and a restore reads only the logs.
#[test]
fn a_restore_reads_the_agent_logs_and_leaves_a_plugins_files_alone() {
    let home = scratch_home("rig-restore-plugin-files");
    let Ok(id) = "1700000000-4".parse::<SessionId>() else {
        return;
    };
    let session = home.session(&id);
    std::fs::create_dir_all(session.path()).ok();
    let start = || {
        let mut app = App::new();
        app.init_resource::<Seen>()
            .insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()))
            .add_plugins((TaskPoolPlugin::default(), AgentPlugin, SessionLogPlugin))
            .add_plugins(SessionPlugin)
            .add_systems(Last, watch);
        if let Some(store) = dir_store(&session) {
            app.insert_resource(SessionStore::new(store));
        }
        // The session's panic hook would hide a failed assertion.
        drop(std::panic::take_hook());
        app.update();
        app
    };
    let mut first = start();
    let agent = first_agent(first.world_mut());
    // Answered, so the restore has nothing to carry on.
    for message in [Message::user("hi"), Message::assistant("hello")] {
        let said = agent.map(|agent| commit_message(first.world_mut(), agent, message));
        assert_eq!(said, Some(Ok(())));
    }
    first.update();
    drop(first);
    let plugin = session.path().join("tui");
    std::fs::create_dir_all(&plugin).ok();
    std::fs::write(plugin.join("notices.jsonl"), "{\"text\":\"kept\"}\n").ok();

    let mut restored = start();
    let agent = first_agent(restored.world_mut());
    let messages = agent
        .and_then(|agent| restored.world().get::<Conversation>(agent))
        .map(|conversation| conversation.messages().len());
    assert_eq!(messages, Some(2));
    let notices = &restored.world().resource::<Seen>().notices;
    let failed = notices.iter().any(|notice| notice.contains("restore"));
    assert!(!failed, "{notices:?}");
    std::fs::remove_dir_all(session.path()).ok();
}

/// A new session of `home` with id `id`, opened by the app's stores, after
/// its first frame.
fn new_session(home: &Home, id: &str) -> Option<(App, SessionDir)> {
    let id: SessionId = id.parse().ok()?;
    let session = home.session(&id);
    std::fs::create_dir_all(session.path()).ok();
    let mut app = App::new();
    app.insert_resource(RigHome(home.clone()))
        .insert_resource(SessionPaths(session.clone()))
        .add_plugins((TaskPoolPlugin::default(), AgentPlugin, SessionLogPlugin))
        .add_plugins(SessionPlugin);
    drop(std::panic::take_hook());
    app.finish();
    app.update();
    Some((app, session))
}

/// Changes the first agent's saved reasoning setting, as `/effort` does,
/// and logs it: whether the log has written then.
fn change_a_setting(app: &mut App) -> bool {
    let agent = first_agent(app.world_mut());
    if let Some(mut agent) = agent.and_then(|agent| app.world_mut().get_entity_mut(agent).ok()) {
        agent.insert(ReasoningSetting(Some(Reasoning::Off)));
    }
    app.update();
    app.world()
        .get_resource::<SessionLog>()
        .is_some_and(SessionLog::has_written)
}

/// A session that only changed a setting is logged but not saved: its
/// exit keeps it, as it keeps whatever its agent logs hold, but it is not
/// listed to resume.
#[test]
fn a_session_that_only_changed_a_setting_is_kept_unlisted() {
    let home = scratch_home("rig-session-settings-only");
    let Some((mut app, session)) = new_session(&home, "1700000000-20") else {
        return;
    };
    assert!(change_a_setting(&mut app), "the setting was logged");
    assert!(!session.is_saved());
    app.world_mut().write_message(AppExit::Success);
    app.update();
    drop(app);
    let kept = (session.path().exists(), home.saved_sessions().is_empty());
    std::fs::remove_dir_all(home.root()).ok();
    assert_eq!(kept, (true, true), "(kept on disk, listed nowhere)");
}

/// The running session's store comes from the app's stores; the session
/// is marked saved once its log wrote and a conversation has a message,
/// stays saved through a clean exit, and has no files of the store's own
/// beside the store.
#[test]
fn a_session_opened_by_the_stores_is_saved_by_its_first_message() {
    let home = scratch_home("rig-session-saved");
    let Some((mut app, session)) = new_session(&home, "1700000000-5") else {
        return;
    };
    assert!(app.world().contains_resource::<SessionStore>());
    assert!(!session.is_saved(), "nothing was logged yet");
    assert!(change_a_setting(&mut app));
    assert!(!session.is_saved(), "no message yet");
    let agent = first_agent(app.world_mut());
    let said = agent.map(|agent| commit_message(app.world_mut(), agent, Message::user("hi")));
    assert_eq!(said, Some(Ok(())));
    app.update();
    assert!(session.is_saved());
    app.world_mut().write_message(AppExit::Success);
    app.update();
    drop(app);
    assert!(session.is_saved());
    let store = StoreOpener::default().open(&session).ok();
    let read = store.as_ref().and_then(|store| store.logs().ok());
    assert!(read.is_some_and(|logs| !logs.is_empty()));
    // The plain markers beside the store are none of its files.
    let files = store.and_then(|store| store.files().ok());
    assert!(session.started().exists());
    assert_eq!(files, Some(Vec::new()));
    std::fs::remove_dir_all(home.root()).ok();
}

/// A session whose only message is taken out again, as a failed first
/// turn gives it back, is no longer saved: the launcher offers no resume
/// for it, and its exit keeps it unlisted, as its agent log holds it.
#[test]
fn a_session_whose_only_message_is_taken_out_is_not_listed() {
    let home = scratch_home("rig-session-emptied");
    let Some((mut app, session)) = new_session(&home, "1700000000-6") else {
        return;
    };
    let agent = first_agent(app.world_mut());
    let said = agent.map(|agent| commit_message(app.world_mut(), agent, Message::user("hi")));
    assert_eq!(said, Some(Ok(())));
    app.update();
    assert!(session.is_saved());
    let mut conversation = agent.and_then(|agent| app.world_mut().get_mut::<Conversation>(agent));
    if let Some(conversation) = conversation.as_mut() {
        conversation.splice(0.., [], Author::plugin("undo"));
    }
    app.update();
    assert!(!session.is_saved());
    app.world_mut().write_message(AppExit::Success);
    app.update();
    drop(app);
    let kept = (session.path().exists(), home.saved_sessions().is_empty());
    std::fs::remove_dir_all(home.root()).ok();
    assert_eq!(kept, (true, true), "(kept on disk, listed nowhere)");
}

/// The text log moves where a plugin puts the scratch place, and is gone
/// with none.
#[test]
fn the_text_log_follows_the_scratch_place() {
    let home = scratch_home("rig-session-scratch");
    let elsewhere = home.root().join("elsewhere");
    let log_with = |id: &str, scratch: Scratch| {
        let id: SessionId = id.parse().ok()?;
        let session = home.session(&id);
        std::fs::create_dir_all(session.path()).ok();
        let mut app = App::new();
        app.insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()));
        let layer = log_layer(&mut app);
        let logged = session.log().exists();
        app.insert_resource(scratch).add_plugins(SessionPlugin);
        drop(std::panic::take_hook());
        app.finish();
        drop((app, layer));
        Some((logged, session.log().exists()))
    };
    let moved = log_with("1700000000-6", Scratch(Some(elsewhere.clone())));
    assert_eq!(moved, Some((true, false)));
    assert!(elsewhere.join("agent.log").exists());
    let dropped = log_with("1700000000-7", Scratch(None));
    assert_eq!(dropped, Some((true, false)));
    std::fs::remove_dir_all(home.root()).ok();
}

/// A session's text log from earlier runs stays as it was when a later
/// run puts its own log elsewhere or nowhere: only what that run wrote
/// moves.
#[test]
fn a_text_log_from_earlier_runs_stays_where_it_was() {
    let home = scratch_home("rig-session-earlier-log");
    let elsewhere = home.root().join("elsewhere");
    let log_with = |id: &str, scratch: Scratch| {
        let id: SessionId = id.parse().ok()?;
        let session = home.session(&id);
        std::fs::create_dir_all(session.path()).ok();
        std::fs::write(session.log(), "earlier run\n").ok();
        let mut app = App::new();
        app.insert_resource(RigHome(home.clone()))
            .insert_resource(SessionPaths(session.clone()));
        let layer = log_layer(&mut app);
        let file = app.world().resource::<super::TextLog>().file.clone();
        let mut write = super::LogWriter(file);
        std::io::Write::write_all(&mut write, b"this run\n").ok();
        app.insert_resource(scratch).add_plugins(SessionPlugin);
        drop(std::panic::take_hook());
        app.finish();
        drop((app, layer));
        std::fs::read_to_string(session.log()).ok()
    };
    let earlier = Some("earlier run\n".to_owned());
    assert_eq!(log_with("1700000000-8", Scratch(None)), earlier);
    assert_eq!(
        log_with("1700000000-9", Scratch(Some(elsewhere.clone()))),
        earlier
    );
    let moved = std::fs::read_to_string(elsewhere.join("agent.log")).ok();
    assert_eq!(moved.as_deref(), Some("this run\n"));
    std::fs::remove_dir_all(home.root()).ok();
}

/// Replaces `sk-123` with `[REDACTED]` wherever a session keeps it.
fn redact() -> Strings<impl Fn(&mut String) -> bool + Send + Sync> {
    Strings(|text: &mut String| {
        let hit = text.contains("sk-123");
        if hit {
            *text = text.replace("sk-123", "[REDACTED]");
        }
        hit
    })
}

/// Whether a file under `dir` holds `sk-123`, and which.
fn secret_in(dir: &Path) -> Vec<PathBuf> {
    let files = snapshot(dir).into_iter();
    let holds = |bytes: &Vec<u8>| bytes.windows(6).any(|w| w == b"sk-123");
    files
        .filter(|(_, bytes)| bytes.as_ref().is_some_and(holds))
        .map(|(path, _)| path)
        .collect()
}

/// A rewrite of a stopped session reaches its scratch files too; the
/// running session, and one another rig runs, are refused untouched.
#[test]
fn a_rewrite_of_a_stopped_session_reaches_its_scratch_files() {
    let home = scratch_home("rig-session-rewrite-scratch");
    let ids = ["1700000000-4", "1700000000-5"].map(|id| id.parse::<SessionId>());
    let [Ok(id), Ok(other)] = ids else {
        return;
    };
    let (session, stopped) = (home.session(&id), home.session(&other));
    fs::create_dir_all(stopped.path().join("spill")).ok();
    fs::write(stopped.path().join("spill/shell-1.txt"), "key sk-123\n").ok();
    assert!(stopped.set_name(Some("key sk-123")).is_ok());
    let mut said = conversation::Conversation::from_messages([Message::user("sk-123")]);
    let saved = dir_store(&stopped).map(|store| save(&store, "agent-1", &mut said));
    assert!(saved.is_some_and(|saved| saved.is_ok()));
    fs::write(stopped.log(), "it said sk-123\n").ok();

    let stores = StoreOpener::default();
    let by = || Author::plugin("redact");
    let this = rewrite_stopped(&stores, &stopped, &stopped, by(), &redact());
    assert!(this.is_err(), "the running session is refused");
    let lock = File::create(stopped.launcher_lock()).ok();
    assert!(lock.as_ref().is_some_and(|lock| lock.try_lock().is_ok()));
    let elsewhere = rewrite_stopped(&stores, &session, &stopped, by(), &redact());
    assert_eq!(
        elsewhere.err().map(|why| why.to_string()).as_deref(),
        Some("another rig runs it")
    );
    assert_eq!(secret_in(stopped.path()).len(), 4, "nothing was changed");
    drop(lock);
    let done = rewrite_stopped(&stores, &session, &stopped, by(), &redact());
    assert_eq!(done.ok().map(|done| done.logs.len()), Some(1));
    assert_eq!(secret_in(stopped.path()), Vec::<PathBuf>::new());
    assert_eq!(
        stopped.name().ok().flatten().as_deref(),
        Some("key [REDACTED]")
    );
    fs::remove_dir_all(home.root()).ok();
}

/// Saved values made secret by a rewrite; files are left.
struct Secret;

impl rig_memory::Rewrite for Secret {
    fn value(&self, _: &rig_memory::Place<'_>, _: &str, value: &mut serde_json::Value) -> bool {
        let hit = value.as_str() == Some("ship");
        if hit {
            *value = serde_json::Value::from("[secret]");
        }
        hit
    }

    fn file(&self, _: &str, _: &mut Vec<u8>) -> bool {
        false
    }
}

/// A rewrite of a stopped session keeps its listing, as a running rig
/// does: a listed value rewritten is listed (an unlisted one is not), the
/// message count follows, and `updated` moves on.
#[test]
fn a_rewrite_of_a_stopped_session_keeps_its_listing() {
    let home = scratch_home("rig-stopped-listing");
    let (Ok(here), Ok(there)) = (
        "1700000000-41".parse::<SessionId>(),
        "1700000000-42".parse::<SessionId>(),
    ) else {
        return;
    };
    let (session, stopped) = (home.session(&here), home.session(&there));
    let store = fs::create_dir_all(stopped.path())
        .ok()
        .and_then(|()| StoreOpener::default().open(&stopped).ok());
    let Some(store) = store else {
        return;
    };
    let mut said = conversation::Conversation::from_messages([
        Message::user("hi"),
        Message::assistant("hello"),
    ]);
    assert!(save(&*store, "agent-1", &mut said).is_ok());
    let mut read = rig_memory::Session::read(&*store).unwrap_or_default();
    read.saved.insert("goals.goal".to_owned(), "ship".into());
    read.saved.insert("goals.count".to_owned(), 3.into());
    assert!(read.save(&*store).is_ok());
    let old = SessionMeta {
        title: "hi".to_owned(),
        updated: 1,
        messages: 1,
        ..SessionMeta::default()
    };
    assert!(old.write(&*store).is_ok());
    fs::create_dir_all(session.path()).ok();
    let mut app = App::new();
    app.insert_resource(RigHome(home.clone()))
        .insert_resource(SessionPaths(session.clone()))
        .add_plugins(SessionPlugin);
    app.saved_as::<String>("goals.goal").listed();
    let _ = app.saved_as::<u32>("goals.count");
    drop(std::panic::take_hook());
    app.finish();
    app.update();
    let stores = app.world().resource::<StoreOpener>().clone();
    let listed =
        |goal: &str| BTreeMap::from([("goals.goal".to_owned(), serde_json::Value::from(goal))]);
    let by = Author::plugin("redact");
    let rewritten = rewrite_stopped(&stores, &session, &stopped, by, &Secret);
    assert!(rewritten.is_ok());
    let meta = SessionMeta::read(&*store).unwrap_or_default();
    assert_eq!((meta.messages, &meta.listed), (2, &listed("[secret]")));
    assert!(meta.updated > 1, "updated");
    drop(app);
    fs::remove_dir_all(home.root()).ok();
}

/// Folders of one project share its plugin data.
#[test]
fn the_folders_of_a_project_share_its_data() {
    let home = scratch_home("project-data-roots");
    let repo = home.root().join("repo");
    for dir in [".git", "a", "b"] {
        assert!(fs::create_dir_all(repo.join(dir)).is_ok());
    }
    let data = |dir: &str| {
        let mut world = World::new();
        world.insert_resource(RigHome(home.clone()));
        world.insert_resource(ProjectRoot(repo.join(dir)));
        super::insert_plugin_data(&mut world);
        world.remove_resource::<PluginData>()
    };
    let written = data("a").map(|data| data.project.write_file("test/value", b"shared"));
    assert!(matches!(written, Some(Ok(()))));
    let read = data("b").and_then(|data| data.project.read_file("test/value").ok());
    assert_eq!(read, Some(b"shared".to_vec()));
    fs::remove_dir_all(home.root()).ok();
}

/// A harness started without the launcher creates `sessions/` and its
/// session's directory for the user alone.
#[cfg(unix)]
#[test]
fn a_session_directory_made_without_the_launcher_is_private_to_the_user() {
    use std::os::unix::fs::PermissionsExt;
    let root = std::env::temp_dir().join(format!("rig-private-paths-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let home = Home::at(&root);
    let paths = paths_in(&home);
    let mode = |path: &Path| {
        fs::metadata(path)
            .map(|meta| meta.permissions().mode() & 0o777)
            .ok()
    };
    let modes = (mode(&home.sessions()), mode(paths.0.path()));
    fs::remove_dir_all(&root).ok();
    let private = |mode: Option<u32>| mode.is_some_and(|mode| mode & 0o077 == 0);
    assert!(private(modes.0) && private(modes.1), "{modes:?}");
}

/// Starts a session, logs a setting, then takes away the right to write in
/// its directory, so writing the saved marker fails while the agent logs,
/// in `logs/`, still write, and logs a user message. `None` when the
/// directory stays writable, as under root.
#[cfg(unix)]
fn a_marker_that_cannot_be_written(home: &Home, id: &str) -> Option<(App, SessionDir)> {
    let (mut app, session) = new_session(home, id)?;
    assert!(change_a_setting(&mut app), "the log file exists");
    assert!(read_only(&session, true).is_ok());
    if fs::write(session.path().join("probe"), b"").is_ok() {
        assert!(read_only(&session, false).is_ok());
        return None;
    }
    let agent = first_agent(app.world_mut());
    let said = agent.map(|agent| commit_message(app.world_mut(), agent, Message::user("hi")));
    assert_eq!(said, Some(Ok(())));
    app.update();
    let logged = app.world().get_resource::<SessionLog>();
    assert!(
        logged.is_some_and(|log| log.failure().is_none()),
        "the log wrote"
    );
    assert!(!session.is_saved(), "the marker write failed");
    Some((app, session))
}

#[cfg(unix)]
fn read_only(session: &SessionDir, read_only: bool) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let bits = if read_only { 0o500 } else { 0o700 };
    fs::set_permissions(session.path(), fs::Permissions::from_mode(bits))
}

/// A session whose saved marker could not be written once, while its log
/// wrote the conversation, is marked once the write can succeed, and its
/// exit keeps it.
#[cfg(unix)]
#[test]
fn a_failed_saved_marker_write_does_not_lose_the_conversation() {
    let home = scratch_home("rig-session-marker-fails");
    let Some((mut app, session)) = a_marker_that_cannot_be_written(&home, "1700000000-77") else {
        return;
    };
    assert!(read_only(&session, false).is_ok());
    app.update();
    app.world_mut().write_message(AppExit::Success);
    app.update();
    drop(app);
    let kept = (session.path().exists(), session.is_saved());
    fs::remove_dir_all(home.root()).ok();
    assert_eq!(kept, (true, true), "(kept on disk, marked saved)");
}

/// Set, to the id of the session marked deleting, in the copy of
/// [`an_app_without_a_rig_home_finishes_deletes_in_the_environments`] that
/// runs with `RIG_HOME` set.
const CUT_SHORT: &str = "RIG_TEST_CUT_SHORT_DELETE";

/// An app with no [`RigHome`] deletes in the home the environment names, so
/// it also finishes there the deletes a crash cut short.
#[cfg(unix)]
#[test]
#[allow(clippy::disallowed_methods, reason = "runs this test binary again")]
fn an_app_without_a_rig_home_finishes_deletes_in_the_environments() {
    let Some(cut) = std::env::var_os(CUT_SHORT) else {
        let home = scratch_home("rig-session-delete-env");
        let saved = |id: &str| {
            let id: SessionId = id.parse().ok()?;
            let session = home.session(&id);
            fs::create_dir_all(session.path()).ok()?;
            session.mark_saved().ok()?;
            Some((id, session))
        };
        let sessions = (saved("1700000000-30"), saved("1700000000-31"));
        assert!(matches!(sessions, (Some(_), Some(_))), "saved");
        let (Some((cut, cut_dir)), Some(_)) = sessions else {
            return;
        };
        assert!(cut_dir.mark_deleting().is_ok());
        let name =
            "host::session::tests::an_app_without_a_rig_home_finishes_deletes_in_the_environments";
        let output = std::env::current_exe().and_then(|test| {
            std::process::Command::new(test)
                .args(["--exact", name, "--nocapture", "--test-threads", "1"])
                .env(rig_harness_protocol::env::HOME, home.root())
                .env(CUT_SHORT, cut.as_str())
                .output()
        });
        let ran = output.map(|output| {
            let passed = String::from_utf8_lossy(&output.stdout).contains("1 passed");
            let said = String::from_utf8_lossy(&output.stderr).into_owned();
            (output.status.success() && passed, said)
        });
        assert!(ran.as_ref().is_ok_and(|(passed, _)| *passed), "{ran:?}");
        assert!(!cut_dir.path().exists());
        fs::remove_dir_all(home.root()).ok();
        return;
    };
    let here: Option<SessionId> = "1700000000-31".parse().ok();
    assert!(here.is_some());
    let Some(here) = here.map(|id| Home::from_env().session(&id)) else {
        return;
    };
    let mut app = App::new();
    app.add_message::<Notice>()
        .init_resource::<Seen>()
        .insert_resource(SessionPaths(here))
        .add_plugins(SessionPlugin)
        .add_systems(Last, watch);
    drop(std::panic::take_hook());
    app.update();
    let deleted = &app.world().resource::<Seen>().deleted;
    let deleted: Vec<String> = deleted.iter().map(ToString::to_string).collect();
    assert_eq!(deleted, [cut.to_string_lossy()]);
}

/// Recovery (`finish_deletes`) skips a locked session marked `deleting`,
/// holds the session lock while destroying an unlocked one, and never
/// recreates a missing session directory.
#[test]
fn delete_recovery_holds_the_session_lock_and_skips_locked_sessions() {
    let home = scratch_home("rig-session-delete-recovery-lock");
    let (Some(locked_id), Some(unlocked_id), Some(here_id)) = (
        "1700000000-40".parse::<SessionId>().ok(),
        "1700000000-41".parse::<SessionId>().ok(),
        "1700000000-42".parse::<SessionId>().ok(),
    ) else {
        return;
    };
    let (locked_dir, unlocked_dir, here_dir) = (
        home.session(&locked_id),
        home.session(&unlocked_id),
        home.session(&here_id),
    );
    fs::create_dir_all(locked_dir.path()).ok();
    fs::create_dir_all(unlocked_dir.path()).ok();
    fs::create_dir_all(here_dir.path()).ok();
    assert!(locked_dir.mark_deleting().is_ok());
    assert!(unlocked_dir.mark_deleting().is_ok());

    let lock = File::create(locked_dir.launcher_lock()).ok();
    assert!(lock.as_ref().is_some_and(|lock| lock.try_lock().is_ok()));

    let opened = Arc::new(std::sync::Mutex::new(Vec::new()));
    let saw = opened.clone();
    let stores = StoreOpener::new(move |dir| {
        if let Ok(mut saw) = saw.lock() {
            saw.push((dir.id(), dir.runs_elsewhere()));
        }
        Ok(Arc::new(DirStore::open(dir.path())?))
    });
    let mut app = App::new();
    app.add_message::<Notice>()
        .init_resource::<Seen>()
        .insert_resource(RigHome(home.clone()))
        .insert_resource(SessionPaths(here_dir))
        .insert_resource(stores)
        .add_plugins(SessionPlugin)
        .add_systems(Last, watch);
    drop(std::panic::take_hook());
    app.update();

    let saw = opened.lock().map(|saw| saw.clone()).unwrap_or_default();
    assert!(locked_dir.path().is_dir(), "locked session stays intact");
    assert!(!unlocked_dir.path().exists(), "unlocked session is removed");
    assert_eq!(
        app.world().resource::<Seen>().deleted,
        std::slice::from_ref(&unlocked_id)
    );
    assert_eq!(
        saw,
        [(Some(unlocked_id), true)],
        "recovery opens the store while holding the session lock"
    );
    let missing = home.session(&"1700000000-49".parse::<SessionId>().unwrap_or(locked_id));
    let held = missing.hold_existing();
    assert!(
        held.as_ref()
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
        "{held:?}"
    );
    assert!(
        !missing.path().exists(),
        "locking an existing session must not recreate a vanished directory"
    );
    drop(lock);
    fs::remove_dir_all(home.root()).ok();
}

/// Corrupt metadata on disk is not overwritten with default empty title
/// and labels when relisting a stopped session.
#[test]
fn relist_does_not_overwrite_corrupt_metadata() {
    let home = scratch_home("rig-session-relist-corrupt-meta");
    let (Some(id), Some(here_id)) = (
        "1700000000-43".parse::<SessionId>().ok(),
        "1700000000-44".parse::<SessionId>().ok(),
    ) else {
        return;
    };
    let (session, here) = (home.session(&id), home.session(&here_id));
    fs::create_dir_all(session.path()).ok();
    fs::create_dir_all(here.path()).ok();
    let stores = StoreOpener::default();
    let opened = stores.open(&session);
    assert!(opened.is_ok(), "open store failed");
    let Ok(store) = opened else {
        fs::remove_dir_all(home.root()).ok();
        return;
    };
    let mut said = conversation::Conversation::from_messages([Message::user("secret-123")]);
    assert!(save(&*store, "agent-1", &mut said).is_ok());
    let corrupt = b"{ not valid meta json";
    assert!(store.write_file(rig_memory::META, corrupt).is_ok());

    let parsed = rig_memory::Session::read(&*store);
    assert!(parsed.is_ok());
    if let Ok(parsed) = parsed {
        assert!(
            stores.relist(&*store, &parsed).is_err(),
            "relist must fail on corrupt metadata instead of overwriting it"
        );
    }
    assert_eq!(
        store.read_file(rig_memory::META).ok().as_deref(),
        Some(corrupt.as_slice()),
        "corrupt metadata must stay byte-for-byte intact"
    );

    let rewritten = rewrite_stopped(&stores, &here, &session, Author::plugin("p"), &redact());
    assert!(rewritten.is_ok(), "{rewritten:?}");
    assert_eq!(
        store.read_file(rig_memory::META).ok().as_deref(),
        Some(corrupt.as_slice()),
        "rewrite_stopped must not overwrite corrupt metadata"
    );
    fs::remove_dir_all(home.root()).ok();
}

/// Leftover `.deleting-*` trash directories are ignored by session listing
/// and cleaned up by `finish_deletes` unless locked, and a detached session
/// cannot be re-locked or resurrected under its live name.
#[test]
fn detached_deleting_trash_is_recovered_and_live_name_cannot_be_relocked() {
    let home = scratch_home("rig-session-delete-detach");
    let (Some(leftover_id), Some(locked_trash_id), Some(live_id), Some(here_id)) = (
        "1700000000-50".parse::<SessionId>().ok(),
        "1700000000-51".parse::<SessionId>().ok(),
        "1700000000-52".parse::<SessionId>().ok(),
        "1700000000-53".parse::<SessionId>().ok(),
    ) else {
        return;
    };
    let here_dir = home.session(&here_id);
    fs::create_dir_all(here_dir.path()).ok();

    // Create two leftover `.deleting-*` trash directories (even with a `saved`
    // marker inside to prove `saved_sessions()` ignores `.deleting-*`).
    let leftover_trash = SessionDir::at(home.sessions().join(format!(
        "{}{leftover_id}",
        rig_harness_protocol::DELETING_PREFIX
    )));
    let locked_trash = SessionDir::at(home.sessions().join(format!(
        "{}{locked_trash_id}",
        rig_harness_protocol::DELETING_PREFIX
    )));
    fs::create_dir_all(leftover_trash.path()).ok();
    fs::create_dir_all(locked_trash.path()).ok();
    assert!(leftover_trash.mark_saved().is_ok());
    assert!(locked_trash.mark_saved().is_ok());
    let trash_lock = File::create(locked_trash.launcher_lock()).ok();
    assert!(
        trash_lock
            .as_ref()
            .is_some_and(|lock| lock.try_lock().is_ok())
    );
    assert!(
        home.saved_sessions().is_empty(),
        "saved_sessions must ignore .deleting-* directories"
    );

    // Detach a live session while locked and verify its live name cannot be
    // re-locked or recreated by `hold_existing`.
    let live_dir = home.session(&live_id);
    fs::create_dir_all(live_dir.path()).ok();
    assert!(live_dir.mark_saved().is_ok());
    let live_lock = live_dir.hold_existing().ok().flatten();
    let Some(live_lock) = live_lock else {
        return assert!(live_lock.is_some());
    };
    let detached = live_lock.detach();
    assert!(detached.is_ok(), "{detached:?}");
    let relock = live_dir.hold_existing();
    assert!(
        relock
            .as_ref()
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
        "detached session must not be re-lockable under its live name: {relock:?}"
    );
    assert!(
        !live_dir.path().exists(),
        "failed hold_existing must not recreate detached session directory"
    );

    // Recovery cleans up both the leftover unlocked trash dir and the detached
    // trash dir, while leaving the locked trash dir intact.
    let mut app = App::new();
    app.add_message::<Notice>()
        .init_resource::<Seen>()
        .insert_resource(RigHome(home.clone()))
        .insert_resource(SessionPaths(here_dir))
        .add_plugins(SessionPlugin)
        .add_systems(Last, watch);
    drop(std::panic::take_hook());
    app.update();

    assert!(!leftover_trash.path().exists(), "leftover trash cleaned up");
    assert!(
        detached.as_ref().is_ok_and(|path| !path.exists()),
        "detached trash cleaned up"
    );
    assert!(locked_trash.path().is_dir(), "locked trash stays intact");
    let deleted = &app.world().resource::<Seen>().deleted;
    assert!(deleted.contains(&leftover_id), "{deleted:?}");
    assert!(deleted.contains(&live_id), "{deleted:?}");
    assert!(!deleted.contains(&locked_trash_id), "{deleted:?}");

    drop(trash_lock);
    fs::remove_dir_all(home.root()).ok();
}

/// A session another storage keeps, as its `backend` marker says, is
/// refused by the default store rather than opened empty.
#[test]
fn the_default_store_refuses_a_session_another_backend_keeps() {
    let home = scratch_home("rig-session-backend-marker");
    let dir = home.session(&SessionId::generate());
    fs::create_dir_all(dir.path()).ok();
    assert!(StoreOpener::default().open(&dir).is_ok());
    let marker = dir.path().join(super::BACKEND_MARKER);
    fs::write(&marker, "sqlite /srv/sessions.db\n").ok();
    let refused = StoreOpener::default()
        .open(&dir)
        .err()
        .map(|e| e.to_string());
    assert_eq!(
        refused.as_deref(),
        Some("session uses 'sqlite' storage; enable rig-db-sessions with that backend to open it")
    );
    // A huge marker is read only so far; one that is no plain file is refused.
    fs::write(&marker, "x".repeat(1 << 20)).ok();
    let read = super::read_backend_marker(dir.path());
    assert_eq!(read.ok().flatten().map(|text| text.len()), Some(4096));
    fs::remove_file(&marker).ok();
    fs::create_dir(&marker).ok();
    assert!(StoreOpener::default().open(&dir).is_err());
    fs::remove_dir_all(home.root()).ok();
}

#[test]
fn a_plugin_can_keep_logged_work_resumable_before_the_first_message() {
    let home = scratch_home("rig-session-work");
    let Some((mut app, session)) = new_session(&home, "1700000000-81") else {
        return;
    };
    app.insert_resource(super::ResumeWithoutMessages);
    app.update();
    assert!(!session.is_saved(), "nothing was logged yet");
    assert!(change_a_setting(&mut app));
    assert!(session.is_saved());
    app.world_mut()
        .remove_resource::<super::ResumeWithoutMessages>();
    app.update();
    assert!(!session.is_saved());
    drop(app);
    fs::remove_dir_all(home.root()).ok();
}
