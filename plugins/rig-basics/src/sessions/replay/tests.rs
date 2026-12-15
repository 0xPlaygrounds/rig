use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_app::prelude::*;
use bevy_ecs::reflect::AppTypeRegistry;
use rig_core::completion::Message;
use rig_core::conversation::Conversation;
use rig_core::message::{ImageMediaType, UserContent};
use rig_ecs::prelude::SavedKeys;
use rig_harness::harness_protocol::{Home, Invocation, SessionId};
use rig_harness::prelude::{
    HeadlessPlugins, Invoked, RigHarnessPlugins, RigHome, Settings, StoreOpener,
};
use rig_harness_test_support::scratch_home;
use rig_memory::{Files, MemoryStore, SavedAgent, Session, Store};

use super::{Replay, ReplayRun, replay, run};
use crate::sessions::SessionsPlugin;

/// A session saved in two steps: `main` says two things, then two more
/// while `sub` starts; the last record of the first step.
fn two_steps(store: &dyn Store) -> Option<u64> {
    let mut session = Session::default();
    session.agents.push(SavedAgent {
        id: "main".to_owned(),
        conversation: Conversation::from_messages([
            Message::user("one"),
            Message::assistant("two"),
        ]),
        ..SavedAgent::default()
    });
    session.save(store).ok()?;
    let first = replayed(store, None)?.max_stamp;
    let main = session.agent_mut("main")?;
    main.conversation.push(Message::user("three"));
    main.conversation.push(Message::assistant("four"));
    session.agents.push(SavedAgent {
        id: "sub".to_owned(),
        parent: Some("main".to_owned()),
        conversation: Conversation::from_messages([Message::user("work")]),
        ..SavedAgent::default()
    });
    session.save(store).ok()?;
    first
}

fn replayed(store: &dyn Store, at: Option<u64>) -> Option<Replay> {
    let registry = AppTypeRegistry::default();
    replay(store, "1-1", at, &registry, &SavedKeys::default())
        .ok()
        .flatten()
}

/// Each agent's id and message count.
fn counts(replay: &Replay) -> Vec<(String, usize)> {
    let agents = replay.agents.iter();
    agents
        .map(|agent| (agent.id.clone(), agent.message_count))
        .collect()
}

#[test]
fn a_replay_at_a_record_holds_the_world_as_it_stood_then() {
    let store = MemoryStore::default();
    let first = two_steps(&store);
    assert!(first.is_some());
    let earlier = replayed(&store, first);
    let latest = replayed(&store, None);
    assert_eq!(
        earlier.as_ref().map(counts),
        Some(vec![("main".to_owned(), 2)])
    );
    assert_eq!(
        latest.as_ref().map(counts),
        Some(vec![("main".to_owned(), 4), ("sub".to_owned(), 1)])
    );
    let (Some(earlier), Some(latest)) = (earlier, latest) else {
        return;
    };
    assert_eq!(earlier.replayed_at, first);
    assert!(earlier.replayed_records < latest.replayed_records);
    assert_eq!(latest.replayed_records, latest.total_records);
    assert_eq!(latest.replayed_at, latest.max_stamp);
    let sub = latest.agents.iter().find(|agent| agent.id == "sub");
    assert_eq!(sub.and_then(|sub| sub.parent.as_deref()), Some("main"));
    assert_eq!(
        sub.map(|sub| sub.active_turn),
        Some(true),
        "it awaits the model"
    );
    let main = latest.agents.iter().find(|agent| agent.id == "main");
    assert_eq!(
        main.and_then(|main| main.last_role.as_deref()),
        Some("assistant")
    );
    assert_eq!(main.map(|main| main.active_turn), Some(false));
}

/// Every file under `dir` with its bytes.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut seen = BTreeMap::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path.clone());
            }
            seen.insert(path.clone(), fs::read(&path).unwrap_or_default());
        }
    }
    seen
}

fn words(words: &[&str]) -> Vec<String> {
    words.iter().map(|word| (*word).to_owned()).collect()
}

fn replay_in(home: &Home, stores: &StoreOpener, args: &[&str]) -> super::ReplayRun {
    let registry = AppTypeRegistry::default();
    run(&words(args), home, stores, &registry, &SavedKeys::default())
}

#[test]
fn a_replay_changes_nothing_and_its_json_is_the_same_each_time() {
    let home = scratch_home("rig-replay-read-only");
    let id: SessionId = "1765-1".parse().unwrap_or_else(|_| SessionId::generate());
    let dir = home.session(&id);
    fs::create_dir_all(dir.path()).ok();
    let stores = StoreOpener::default();
    let saved = stores.open(&dir).ok().and_then(|store| two_steps(&*store));
    assert!(saved.is_some());
    assert!(dir.mark_saved().is_ok());
    let before = snapshot(home.root());

    let json = replay_in(&home, &stores, &["1765", "--json"]);
    assert_eq!((json.status, json.stderr.as_str()), (0, ""));
    let again = replay_in(&home, &stores, &["1765-1", "--json"]);
    assert_eq!(json, again);
    let value = serde_json::from_str::<serde_json::Value>(&json.stdout);
    let value = value.unwrap_or_default();
    assert_eq!(
        value.get("session_id").and_then(|id| id.as_str()),
        Some("1765-1")
    );
    assert_eq!(
        value
            .get("agents")
            .and_then(|agents| agents.as_array())
            .map(Vec::len),
        Some(2)
    );
    let text = replay_in(&home, &stores, &["1765-1", "--at=0"]);
    assert_eq!(text.status, 0, "{}", text.stderr);
    assert!(
        text.stdout.starts_with("session 1765-1 at record 0"),
        "{}",
        text.stdout
    );

    assert_eq!(snapshot(home.root()), before, "nothing was written");
    fs::remove_dir_all(home.root()).ok();
}

#[test]
fn replay_reports_a_missing_image_only_from_its_record_onward() {
    let home = scratch_home("rig-replay-image");
    let store = MemoryStore::default();
    let mut conversation = Conversation::from_messages([Message::user("before")]);
    assert!(rig_memory::save(&store, "main", &mut conversation).is_ok());
    let prior = replayed(&store, None).and_then(|r| r.max_stamp);
    assert!(prior.is_some());
    let Some(prior) = prior else { return };
    conversation.push(Message::User {
        content: vec![UserContent::image_base64(
            "AAECA/7/BAU=",
            Some(ImageMediaType::PNG),
            None,
        )],
    });
    assert!(rig_memory::save(&store, "main", &mut conversation).is_ok());
    let at = replayed(&store, None)
        .and_then(|r| r.max_stamp)
        .unwrap_or_default();
    assert!(at > prior);
    let copy = store.clone();
    let stores = StoreOpener::new(move |_| Ok(Arc::new(copy.clone())));
    let through = |n: u64| replay_in(&home, &stores, &["42-7", "--at", &n.to_string()]);
    let including_image = || [through(at), replay_in(&home, &stores, &["42-7"])];
    for replay in including_image() {
        assert_eq!(replay.status, 0, "{}", replay.stderr);
        assert!(replay.stdout.contains("2 message(s)"));
        assert!(replay.stdout.contains("repairs: none"));
    }

    let files = store.files().unwrap_or_default();
    let blob = files
        .iter()
        .find(|name| name.starts_with(rig_memory::BLOBS));
    assert!(blob.is_some_and(|name| store.remove_file(name).is_ok()));
    let before = through(prior);
    assert_eq!(before.status, 0, "{}", before.stderr);
    assert!(before.stdout.contains("1 message(s)"));
    assert!(before.stdout.contains("repairs: none"));
    for replay in including_image() {
        assert_eq!(replay.status, 0, "{}", replay.stderr);
        assert!(replay.stdout.contains("an image of the log `main` is lost"));
    }
}

#[test]
fn a_replay_reads_through_any_store_opener_and_refuses_what_it_cannot_read() {
    let home = scratch_home("rig-replay-elsewhere");
    let kept = MemoryStore::default();
    assert!(two_steps(&kept).is_some());
    let elsewhere = kept.clone();
    let stores = StoreOpener::new(move |_| Ok(Arc::new(elsewhere.clone())));
    let replayed = replay_in(&home, &stores, &["42-7"]);
    assert_eq!(replayed.status, 0, "{}", replayed.stderr);
    assert!(
        replayed.stdout.contains("2 agent(s)"),
        "{}",
        replayed.stdout
    );
    assert!(!home.root().exists(), "no session directory was made");

    let empty = StoreOpener::new(|_| Ok(Arc::new(MemoryStore::default())));
    assert_eq!(replay_in(&home, &empty, &["42-7"]).status, 1);
    assert_eq!(replay_in(&home, &stores, &["no-such"]).status, 1);
    let bad = replay_in(&home, &stores, &["42-7", "--at", "soon"]);
    assert_eq!(bad.status, 2);
    assert!(bad.stderr.contains("not `soon`"), "{}", bad.stderr);
    assert_eq!(replay_in(&home, &stores, &[]).status, 2);
    assert_eq!(replay_in(&home, &stores, &["--help"]).status, 0);
    for flag in ["--json=false", "--help=foo"] {
        let refused = replay_in(&home, &stores, &["42-7", flag]);
        assert_eq!(refused.status, 2, "{flag}");
        assert!(
            refused.stderr.contains("takes no value"),
            "{}",
            refused.stderr
        );
    }
}

/// The record counts and the range come from the one read: `--at` past
/// the end or at `u64::MAX` holds every record, a log with only its header
/// has no record replayed, and a saved value no plugin restores is a
/// repair.
#[test]
fn the_counts_hold_at_the_ends_and_repairs_are_reported() {
    let store = MemoryStore::default();
    assert!(two_steps(&store).is_some());
    let latest = replayed(&store, None);
    let max = latest.as_ref().and_then(|latest| latest.max_stamp);
    let past = replayed(&store, max.map(|max| max + 5));
    let end = replayed(&store, Some(u64::MAX));
    for replay in [&past, &end] {
        assert_eq!(replay.as_ref().map(counts), latest.as_ref().map(counts));
        assert_eq!(
            replay.as_ref().and_then(|replay| replay.replayed_at),
            latest.as_ref().and_then(|latest| latest.replayed_at)
        );
        assert_eq!(
            replay.as_ref().map(|replay| replay.replayed_records),
            latest.as_ref().map(|latest| latest.total_records)
        );
    }

    let header = store.read_log("main").unwrap_or_default();
    let header: Vec<u8> = header
        .iter()
        .copied()
        .take_while(|byte| *byte != b'\n')
        .collect();
    let only = MemoryStore::default();
    assert!(
        only.append_log("main", 0, &[b"\n".as_slice(), &header, b"\n"].concat())
            .is_ok()
    );
    let bare = replayed(&only, None);
    assert_eq!(bare.as_ref().map(|bare| bare.total_records), Some(0));
    assert_eq!(bare.as_ref().and_then(|bare| bare.replayed_at), None);
    assert!(bare.as_ref().is_some_and(|bare| bare.min_stamp.is_some()));

    // A real record stored at stamp u64::MAX is included when requesting --at u64::MAX.
    let raw = store.read_log("main").unwrap_or_default();
    let mut raw_lines = raw
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty());
    let first_line = raw_lines.next().unwrap_or_default();
    let second_line = raw_lines.next().unwrap_or_default();
    let mut record: serde_json::Value =
        serde_json::from_slice(second_line).unwrap_or_else(|_| serde_json::json!({}));
    if let Some(obj) = record.as_object_mut() {
        obj.insert("n".to_owned(), serde_json::json!(u64::MAX));
    }
    let max_record = serde_json::to_vec(&record).unwrap_or_default();
    let at_max = MemoryStore::default();
    assert!(
        at_max
            .append_log(
                "main",
                0,
                &[first_line, b"\n", max_record.as_slice(), b"\n"].concat()
            )
            .is_ok()
    );
    let max_replay = replayed(&at_max, Some(u64::MAX));
    assert_eq!(
        max_replay.as_ref().map(|r| r.replayed_at),
        Some(Some(u64::MAX))
    );
    assert_eq!(max_replay.as_ref().map(|r| r.total_records), Some(1));
    assert_eq!(max_replay.as_ref().map(|r| r.replayed_records), Some(1));

    let kept = MemoryStore::default();
    let mut session = Session::default();
    session
        .saved
        .insert("custom".to_owned(), serde_json::json!(1));
    session.agents.push(SavedAgent {
        id: "main".to_owned(),
        conversation: Conversation::from_messages([Message::user("hi")]),
        ..SavedAgent::default()
    });
    assert!(session.save(&kept).is_ok());
    let repairs = replayed(&kept, None).map(|replay| replay.repairs);
    assert!(
        repairs.as_ref().is_some_and(|repairs| repairs
            .iter()
            .any(|repair| repair.contains("saved `custom` left out"))),
        "{repairs:?}"
    );
    assert!(kept.files().is_ok());
}

/// A session's id names it, though a saved session's id starts with it;
/// the start of several ids names none.
#[test]
fn an_exact_id_wins_and_an_ambiguous_start_is_refused() {
    let home = scratch_home("rig-replay-locate");
    for id in ["42-71", "42-72"] {
        let Ok(id) = id.parse::<SessionId>() else {
            return;
        };
        let dir = home.session(&id);
        fs::create_dir_all(dir.path()).ok();
        let saved = (StoreOpener::default().open(&dir).ok()).and_then(|store| two_steps(&*store));
        assert!(saved.is_some() && dir.mark_saved().is_ok());
        // Name a local session "42-7" to prove exact DB ID still wins over local session name.
        if id.as_str() == "42-71" {
            assert!(dir.set_name(Some("42-7")).is_ok());
        }
    }
    let kept = MemoryStore::default();
    assert!(two_steps(&kept).is_some());
    let opened = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = opened.clone();
    // Only `42-7` is kept, where this machine has no directory of it.
    let stores = StoreOpener::new(move |dir| {
        if let Ok(mut seen) = seen.lock() {
            seen.extend(dir.id());
        }
        let store: Arc<dyn Store> = match dir.id().is_some_and(|id| id.as_str() == "42-7") {
            true => Arc::new(kept.clone()),
            false => Arc::new(MemoryStore::default()),
        };
        Ok(store)
    });
    assert_eq!(replay_in(&home, &stores, &["42-7"]).status, 0);
    let ids: Vec<String> = (opened.lock().map(|ids| ids.clone()).unwrap_or_default())
        .iter()
        .map(|id| id.as_str().to_owned())
        .collect();
    assert_eq!(ids, ["42-7"]);
    let both = replay_in(&home, &stores, &["42-"]);
    assert_eq!(both.status, 1);
    assert!(
        both.stderr.contains("starts 2 saved sessions"),
        "{}",
        both.stderr
    );
    assert_eq!(replay_in(&home, &stores, &["   "]).status, 1);
    fs::remove_dir_all(home.root()).ok();
}

/// `rig replay` takes the run as its own front in the harness, prints the
/// session, exits, and leaves no session of its own behind.
#[test]
fn the_command_runs_as_its_own_front_and_leaves_no_session_behind() {
    let home = scratch_home("rig-replay-front");
    let id: SessionId = "1765-2".parse().unwrap_or_else(|_| SessionId::generate());
    let dir = home.session(&id);
    fs::create_dir_all(dir.path()).ok();
    let saved = (StoreOpener::default().open(&dir).ok()).and_then(|store| two_steps(&*store));
    assert!(saved.is_some() && dir.mark_saved().is_ok());
    // A delete a crash cut short, which a run that may write finishes.
    let pending = home.session(&"1765-3".parse().unwrap_or_else(|_| SessionId::generate()));
    fs::create_dir_all(pending.path()).ok();
    let saved = (StoreOpener::default().open(&pending).ok()).and_then(|store| two_steps(&*store));
    assert!(saved.is_some() && pending.mark_saved().is_ok() && pending.mark_deleting().is_ok());
    let before = snapshot(dir.path());
    let untouched = snapshot(pending.path());
    let mut app = App::new();
    app.insert_resource(RigHome(home.clone()))
        .insert_resource(Settings::default())
        .insert_resource(Invoked {
            args: Invocation {
                command: Some("replay".to_owned()),
                arguments: words(&["1765-2", "--json"]),
                ..Invocation::default()
            },
            terminal: false,
        })
        .add_plugins((HeadlessPlugins, RigHarnessPlugins, SessionsPlugin));
    // The session plugin sends panics to the session's log; a test shows
    // them, so its failed assertions print.
    drop(std::panic::take_hook());
    app.finish();
    app.cleanup();
    for _ in 0..5 {
        if app.should_exit().is_some() {
            break;
        }
        app.update();
    }
    let ran = app.world().get_resource::<ReplayRun>().cloned();
    assert_eq!(ran.as_ref().map(|run| run.status), Some(0), "{ran:?}");
    assert!(ran.is_some_and(|run| run.stdout.contains("\"session_id\": \"1765-2\"")));
    assert_eq!(app.should_exit(), Some(AppExit::Success));
    let mut sessions: Vec<PathBuf> = fs::read_dir(home.sessions())
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .collect();
    sessions.sort();
    assert_eq!(
        sessions,
        [dir.path().to_path_buf(), pending.path().to_path_buf()],
        "no session of its own is left, and the pending delete is not finished"
    );
    assert_eq!(snapshot(dir.path()), before);
    assert_eq!(snapshot(pending.path()), untouched);
    fs::remove_dir_all(home.root()).ok();
}
