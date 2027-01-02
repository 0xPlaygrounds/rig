use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rig_core::completion::Message;
use rig_core::conversation::{Change, Conversation};

use super::{DirFiles, DirStore};
use crate::{
    FORMAT, Files, LogWriteError, Session, SessionError, Store, Writer, as_of, history, load, save,
};

/// A fresh directory for test `name`.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rig-memory-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("a directory");
    dir
}

enum Cut {
    Before,
    Byte,
    Record,
    All,
}

#[derive(Clone, Default)]
pub(super) struct Fault(
    Arc<Mutex<Option<(&'static str, Cut)>>>,
    /// Whether the next syncs fail.
    Arc<AtomicBool>,
    /// How a sync of a folder fails.
    Arc<Mutex<Option<io::ErrorKind>>>,
);

impl Fault {
    fn arm(&self, name: &'static str, cut: Cut) {
        *self.0.lock().expect("fault") = Some((name, cut));
    }

    pub(super) fn sync(&self, path: &Path) -> io::Result<()> {
        if path.is_dir()
            && let Some(kind) = *self
                .2
                .lock()
                .map_err(|_| io::Error::other("poisoned fault"))?
        {
            return Err(kind.into());
        }
        match self.1.load(Ordering::SeqCst) {
            true => Err(io::Error::other("the disk did not take it")),
            false => Ok(()),
        }
    }

    pub(super) fn write(&self, name: &str, file: &mut fs::File, bytes: &[u8]) -> io::Result<()> {
        let mut next = self.0.lock().expect("fault");
        let Some((_, cut)) = next.take_if(|(target, _)| *target == name) else {
            return file.write_all(bytes);
        };
        let count = match cut {
            Cut::Before => 0,
            Cut::Byte => 1,
            Cut::Record => bytes.iter().position(|&b| b == b'\n').expect("record") + 1,
            Cut::All => bytes.len(),
        };
        file.write_all(&bytes[..count])?;
        Err(io::ErrorKind::StorageFull.into())
    }
}

fn running(dir: &Path) -> (Arc<DirStore>, Fault, Writer) {
    let mut store = DirStore::open(dir).expect("store");
    let fault = Fault::default();
    store.fault = Some(fault.clone());
    let store = Arc::new(store);
    let (writer, _) = Writer::open(store.clone()).expect("writer");
    writer.start();
    (store, fault, writer)
}

#[test]
fn a_full_disk_pauses_appends_and_catches_up_child_first() {
    let dir = scratch("catch-up");
    let (store, fault, writer) = running(&dir);
    let mut main = Conversation::from_messages([Message::user("before")]);
    writer.save("main", &mut main);
    writer.flush().expect("first write");
    let before = store.read_log("main").expect("original");

    writer.open_log("child", Some("main"));
    let mut child = Conversation::from_messages([Message::user("task")]);
    writer.save("child", &mut child);
    main.push(Message::assistant("sent"));
    writer.save("main", &mut main);
    fault.arm("main", Cut::Before);
    assert!(writer.flush().is_err());
    assert!(writer.is_live() && writer.failure().is_some());
    assert_eq!(load(&*store, "child").expect("child written"), child);

    main.push(Message::user("while paused"));
    assert_eq!(writer.save("main", &mut main).len(), 1);
    child.push(Message::assistant("done"));
    writer.save("child", &mut child);
    writer.save_value("main", "state", Some(true.into()), true);
    fault.arm("child", Cut::Before);
    assert!(writer.flush().is_err());
    assert_eq!(store.read_log("main").expect("parent waits"), before);
    assert!(writer.is_live() && writer.failure().is_some());
    writer.flush().expect("caught up");
    assert!(writer.is_live() && writer.failure().is_none());
    let session = Session::read(&*store).expect("read back");
    assert_eq!(session.agent("child").expect("child").conversation, child);
    let saved = session.agent("main").expect("parent");
    assert_eq!(saved.conversation, main);
    assert_eq!(saved.saved["state"], true);
    assert_eq!(history(&*store, "main").expect("history").len(), 4);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_written_child_frees_backlog_space_while_the_parent_is_paused() {
    let dir = scratch("child-backlog");
    let (store, fault, writer) = running(&dir);
    writer.save_value("main", "ready", Some(true.into()), true);
    fault.arm("main", Cut::Before);
    assert!(writer.flush().is_err());
    for (child, mib) in [("first", 5), ("second", 4)] {
        writer.open_log(child, Some("main"));
        let size = mib * 1024 * 1024;
        let value = "x".repeat(size);
        writer.save_value(child, "data", Some(value.into()), true);
        assert!(writer.is_live() && writer.failure().is_some());
        fault.arm("main", Cut::Before);
        assert!(writer.flush().is_err());
        assert!(writer.is_live() && writer.failure().is_some());
        assert!(store.read_log(child).expect("child written").len() > size);
        assert!(store.read_log("main").expect("parent paused").is_empty());
    }
    writer.flush().expect("caught up");
    assert!(writer.failure().is_none());
    let session = Session::read(&*store).expect("session");
    assert_eq!(session.agents.len(), 3);
    assert_eq!(session.agent("main").expect("parent").saved["ready"], true);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn the_backlog_limit_counts_the_first_refused_batch() {
    let dir = scratch("first-backlog");
    let (_store, fault, writer) = running(&dir);
    writer.save_value(
        "main",
        "large",
        Some("x".repeat(8 * 1024 * 1024).into()),
        true,
    );
    assert!(writer.is_live());
    fault.arm("main", Cut::Before);
    let failure = writer.flush().expect_err("too large to pause");
    assert!(failure.to_string().contains("backlog"));
    assert!(!writer.is_live());
    assert!(writer.flush().is_err());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn repeated_failures_do_not_reset_the_backlog_limit() {
    let dir = scratch("backlog");
    let (_store, fault, writer) = running(&dir);
    writer.save(
        "main",
        &mut Conversation::from_messages([Message::user("before")]),
    );
    fault.arm("main", Cut::Before);
    assert!(writer.flush().is_err() && writer.is_live());
    let half = "x".repeat(4 * 1024 * 1024);
    writer.save_value("main", "first", Some(half.clone().into()), true);
    fault.arm("main", Cut::Before);
    assert!(writer.flush().is_err() && writer.is_live());
    let mut replacement = Conversation::from_messages([Message::user(half)]);
    let changes = writer.save("main", &mut replacement);
    assert!(
        matches!(changes.as_slice(), [only] if matches!(&only.change, Change::Reset { state } if state.messages() == replacement.messages()))
    );
    assert!(!writer.is_live());
    assert!(
        writer
            .flush()
            .expect_err("stopped")
            .to_string()
            .contains("backlog")
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn even_a_complete_record_or_batch_before_an_error_stops_the_writer() {
    for cut in [Cut::Byte, Cut::Record, Cut::All] {
        let dir = scratch("short");
        let (store, fault, writer) = running(&dir);
        let mut main = Conversation::from_messages([Message::user("a"), Message::assistant("b")]);
        writer.save("main", &mut main);
        fault.arm("main", cut);
        let error = writer.flush().expect_err("ambiguous append");
        let held = store.read_log("main").expect("prefix");
        assert!(!held.is_empty());
        assert!(!writer.is_live());
        assert_eq!(
            writer.flush().expect_err("stopped").to_string(),
            error.to_string()
        );
        assert_eq!(store.read_log("main").expect("unchanged"), held);
        let _ = fs::remove_dir_all(dir);
    }
}

#[test]
fn a_competing_append_while_paused_stays_a_conflict() {
    let dir = scratch("race");
    let (store, fault, writer) = running(&dir);
    writer.save(
        "main",
        &mut Conversation::from_messages([Message::user("mine")]),
    );
    fault.arm("main", Cut::Before);
    assert!(writer.flush().is_err() && writer.is_live());
    assert!(store.read_log("main").expect("created log").is_empty());
    let (other, session) = Writer::open(store.clone()).expect("restart");
    assert!(session.agents.is_empty() && session.repairs.is_empty());
    other.start();
    let mut winner = Conversation::from_messages([Message::user("other")]);
    other.save("main", &mut winner);
    other.flush().expect("winner");
    for _ in 0..2 {
        assert!(matches!(writer.flush(), Err(SessionError::Changed { log }) if log == "main"));
        assert!(!writer.is_live());
    }
    assert_eq!(load(&*store, "main").expect("read back"), winner);
    let _ = fs::remove_dir_all(dir);
}

/// Every file under `dir` with its bytes.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).expect("listed") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                let bytes = fs::read(&path).expect("read");
                files.insert(path, bytes);
            }
        }
    }
    files
}

#[test]
fn a_session_saved_by_an_older_rig_is_refused_unchanged() {
    // The layout and logs rig wrote before this format: `<agent>.jsonl`
    // at the top, blobs, and the text log beside them.
    let dir = scratch("baseline");
    let mut log = None;
    for line in include_str!("baseline-session.txt").lines() {
        if let Some(name) = line.strip_prefix("=== ") {
            log = Some(name);
        } else if let Some(blob) = log.and_then(|name| name.strip_prefix("blob ")) {
            fs::create_dir_all(dir.join("blobs")).expect("blobs");
            fs::write(dir.join("blobs").join(blob), line).expect("a blob");
        } else if let Some(agent) = log {
            let path = dir.join(format!("{agent}.jsonl"));
            let mut bytes = fs::read(&path).unwrap_or_default();
            bytes.extend_from_slice(format!("{line}\n").as_bytes());
            fs::write(path, bytes).expect("a log");
        }
    }
    fs::write(dir.join("agent.log"), "what the agent did").expect("the text log");
    let before = snapshot(&dir);
    let refused = DirStore::open(&dir);
    assert!(matches!(refused, Err(SessionError::OldLayout)));
    let message = SessionError::OldLayout.to_string();
    assert!(message.contains("another version of rig"), "{message}");
    assert_eq!(snapshot(&dir), before);
    let _ = fs::remove_dir_all(&dir);
}

/// Writes the session `fixture` describes into `dir`: each `=== <path>`
/// starts a file, each line after it is a line of that file.
fn write_fixture(dir: &Path, fixture: &str) {
    let mut file = None;
    for line in fixture.lines() {
        if let Some(path) = line.strip_prefix("=== ") {
            let path = dir.join(path);
            fs::create_dir_all(path.parent().expect("a folder")).expect("a folder");
            fs::write(&path, b"").expect("a file");
            file = Some(path);
        } else if let Some(path) = &file {
            let mut bytes = fs::read(path).expect("read");
            bytes.extend_from_slice(format!("{line}\n").as_bytes());
            fs::write(path, bytes).expect("written");
        }
    }
}

/// A session the rig before this format saved (`rig-session/3`) is refused
/// by every reader and writer before anything is written, its bytes
/// unchanged, with a message that says to start a new one; so is any other
/// format. With only its format changed to [`FORMAT`], the same logs read.
#[test]
fn an_old_format_session_is_refused_untouched() {
    let dir = scratch("format-3");
    write_fixture(&dir, include_str!("session-3.txt"));
    fs::write(dir.join("agent.log"), "what the agent did").expect("the text log");
    let before = snapshot(&dir);
    let store = Arc::new(DirStore::open(&dir).expect("the layout is this rig's"));
    let agent = "cd9a3280-91f0-4fb4-aa5c-c1c3629a0f32";
    let old = |refused: SessionError| {
        let message = refused.to_string();
        let format = matches!(&refused, SessionError::Format { found: Some(found), .. } if found == "rig-session/3");
        assert!(format, "{refused:?}");
        assert!(
            message.contains("made by another version of rig; start a new session"),
            "{message}"
        );
    };
    old(Session::read(&*store).expect_err("refused"));
    old(Writer::open(store.clone())
        .map(|_| ())
        .expect_err("refused"));
    old(load(&*store, agent).expect_err("refused"));
    old(history(&*store, agent).map(|_| ()).expect_err("refused"));
    old(as_of(&*store, agent, 4).map(|_| ()).expect_err("refused"));
    let mut conversation = Conversation::from_messages([Message::user("more")]);
    old(save(&*store, agent, &mut conversation).expect_err("refused"));
    let mut session = Session::default();
    old(session.save(&*store).expect_err("refused"));
    drop(store);
    assert_eq!(snapshot(&dir), before);
    let _ = fs::remove_dir_all(&dir);

    for format in ["rig-session/5", "other/1"] {
        let dir = scratch(&format.replace('/', "-"));
        write_fixture(
            &dir,
            &include_str!("session-3.txt").replace("rig-session/3", format),
        );
        let store = DirStore::open(&dir).expect("opened");
        let refused = Session::read(&store).map(|_| ()).expect_err("refused");
        assert!(refused.to_string().contains(format), "{refused}");
        let _ = fs::remove_dir_all(&dir);
    }

    let dir = scratch("format-3-as-this");
    write_fixture(
        &dir,
        &include_str!("session-3.txt").replace("rig-session/3", FORMAT),
    );
    let store = DirStore::open(&dir).expect("opened");
    let session = Session::read(&store).expect("read");
    let main = session.agent(agent).expect("the agent");
    assert_eq!(main.conversation.messages().len(), 2);
    assert_eq!(main.conversation.asides().count(), 1);
    assert_eq!(
        main.conversation.entries().map(|entry| entry.made).max(),
        Some(1_791_779_409_182)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_session_keeps_its_two_folders_and_destroy_finishes_a_crashed_one() {
    let dir = scratch("destroy");
    fs::write(dir.join("agent.log"), "kept").expect("a plain file");
    let store = DirStore::open(&dir).expect("opened");
    let mut conversation = Conversation::from_messages([Message::user("hello")]);
    save(&store, "main", &mut conversation).expect("saved");
    store.write_file("blobs/abc.png", b"png").expect("a blob");
    store
        .write_file("plugins/notes.json", b"{}")
        .expect("a file");
    assert_eq!(store.logs().expect("logs"), ["main"]);
    let mut files = store.files().expect("files");
    files.sort();
    assert_eq!(files, ["blobs/abc.png", "plugins/notes.json"]);
    assert!(store.write_file("../escape", b"").is_err());
    let read = Session::read(&DirStore::open(&dir).expect("reopened")).expect("read");
    assert_eq!(read.agents.len(), 1);

    // A crash after the logs were renamed away, before they were removed.
    fs::rename(dir.join("logs"), dir.join("logs.rig-trash")).expect("renamed");
    store.destroy().expect("destroyed");
    store.destroy().expect("destroyed again");
    // The lock file stays, so every store on the directory locks one file.
    let left: Vec<PathBuf> = snapshot(&dir).into_keys().collect();
    assert_eq!(left, [dir.join(".rig-memory.lock"), dir.join("agent.log")]);
    assert!(fs::read_dir(&dir).expect("listed").count() == 2);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_replaced_log_takes_the_next_append_and_a_crashed_replace_is_not_a_log() {
    let dir = scratch("replace");
    let store = DirStore::open(&dir).expect("opened");
    store.append_log("main", 0, b"old 1\n").expect("appended");
    store.append_log("main", 6, b"old 2\n").expect("appended");
    store.replace_log("main", 12, b"new\n").expect("replaced");
    store.append_log("main", 4, b"after\n").expect("appended");
    assert_eq!(store.read_log("main").expect("read"), b"new\nafter\n");

    // A replace that crashed before its rename leaves a part file beside
    // the log: the old log stands and no new log is listed.
    fs::write(dir.join("logs/main.jsonl.rig-part"), b"half").expect("a part");
    let store = DirStore::open(&dir).expect("reopened");
    assert_eq!(store.logs().expect("logs"), ["main"]);
    assert_eq!(store.read_log("main").expect("read"), b"new\nafter\n");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_part_file_is_never_listed_or_named() {
    let dir = scratch("parts");
    let files = DirFiles::new(dir.join("plugins"));
    files.write_file("notes/a.json", b"{}").expect("a file");
    // A write that crashed before its rename leaves a part file beside it.
    fs::write(dir.join("plugins/notes/b.json.rig-part"), b"half").expect("a part");
    assert_eq!(files.files().expect("files"), ["notes/a.json"]);
    assert!(files.write_file("c.json.rig-part", b"{}").is_err());
    // A name that is a part file's on a case-insensitive filesystem is not
    // made new; one kept already is read, written and removed as any other.
    assert!(files.write_file("0.RIG-PART", b"{}").is_err());
    for kept in ["0.RIG-PART", "notes.RIG-PART"] {
        fs::write(dir.join("plugins").join(kept), b"kept").expect("a file");
        assert_eq!(files.read_file(kept).expect("read"), b"kept");
        files.write_file(kept, b"{}").expect("rewritten");
        files.remove_file(kept).expect("removed");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// A folder whose name ends as a part file's is a folder like any other:
/// its files are listed, so a rewrite reaches them, at any depth. Only
/// part files themselves are hidden.
#[test]
fn files_in_a_folder_named_like_a_part_file_are_listed_and_rewritten() {
    let dir = scratch("part-folders");
    let store = DirStore::open(&dir).expect("opened");
    let kept = [
        "cache/state.txt",
        "cache.rig-part/state.txt",
        "notes.rig-part/deep.rig-part/a.md",
    ];
    for name in kept {
        store.write_file(name, b"original").expect("written");
    }
    // A write that crashed before its rename, inside such a folder.
    fs::write(dir.join("files/cache.rig-part/0.rig-part"), b"half").expect("a part");
    let mut listed = store.files().expect("files");
    listed.sort();
    let mut expected = kept.map(str::to_owned);
    expected.sort();
    assert_eq!(listed, expected);

    let update = crate::Strings(|text: &mut String| {
        let updated = text.replace("original", "updated");
        let changed = updated != *text;
        *text = updated;
        changed
    });
    let by = rig_core::conversation::Author::plugin("test");
    crate::rewrite(&store, by, &update).expect("rewritten");
    for name in kept {
        assert_eq!(store.read_file(name).expect("read"), b"updated", "{name}");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Two stores open on one directory, as two processes are: each sees what
/// the other wrote, a replace included.
#[test]
fn a_second_dir_store_on_the_directory_sees_every_write() {
    let dir = scratch("second");
    let (a, b) = (
        DirStore::open(&dir).expect("opened"),
        DirStore::open(&dir).expect("opened"),
    );
    a.append_log("a", 0, b"a 1\n").expect("appended");
    b.replace_log("a", 4, b"b\n").expect("replaced");
    a.append_log("a", 2, b"a 2\n").expect("appended");
    assert_eq!(a.read_log("a").expect("read"), b"b\na 2\n");
    // Two writes at one length: the second is refused and writes nothing.
    b.append_log("a", 6, b"b 2\n").expect("appended");
    let refused = a.append_log("a", 6, b"a 3\n");
    assert!(
        matches!(refused, Err(LogWriteError::Changed)),
        "{refused:?}"
    );
    assert_eq!(a.read_log("a").expect("read"), b"b\na 2\nb 2\n");
    let _ = fs::remove_dir_all(&dir);
}

/// Writers replacing one file at once, each through its own [`DirFiles`]
/// as separate processes would, each succeed, and the file holds one of
/// their writes whole, even under the longest name a folder takes.
#[test]
fn concurrent_replacements_of_one_file_never_mix() {
    let dir = scratch("concurrent-replacements");
    let shared = "a".repeat(255);
    let payloads: Vec<Vec<u8>> = (0..8u8).map(|n| vec![n; 64 * 1024]).collect();
    for _ in 0..10 {
        std::thread::scope(|scope| {
            let writes: Vec<_> = payloads
                .iter()
                .map(|bytes| scope.spawn(|| DirFiles::new(&dir).write_file(&shared, bytes)))
                .collect();
            for write in writes {
                write.join().expect("a writer").expect("written");
            }
        });
        let held = fs::read(dir.join(&shared)).expect("read");
        assert!(payloads.contains(&held), "a mix of writes");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// A replacement that fails leaves no part file behind.
#[test]
fn a_failed_replacement_leaves_no_part_file() {
    let dir = scratch("failed-replacement");
    fs::create_dir_all(dir.join("taken").join("inside")).expect("a folder");
    let files = DirFiles::new(&dir);
    assert!(files.write_file("taken", b"bytes").is_err());
    let names: Vec<_> = fs::read_dir(&dir)
        .expect("listed")
        .map(|entry| entry.expect("an entry").file_name())
        .collect();
    assert_eq!(names, ["taken"]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_sync_keeps_everything_written_before_it() {
    let dir = scratch("synced");
    let (store, _, writer) = running(&dir);
    // Through a pointer to a pointer, as a host can hold it.
    let store = Arc::new(Box::new(store));
    assert!(store.write_file("blobs/a", b"image").is_ok());
    let said = |text: &str| Conversation::from_messages([Message::user(text)]);
    writer.save("main", &mut said("go"));
    assert!(writer.flush().is_ok());
    // The files are new.
    let unsynced = store.unsynced();
    assert!(unsynced.len() >= 2, "{unsynced:?}");
    assert!(unsynced.values().all(|len| *len == 0), "{unsynced:?}");

    writer.open_log("child", Some("main"));
    writer.save("child", &mut said("task"));
    assert!(writer.flush().is_ok());
    assert!(!store.unsynced().is_empty());
    assert!(Store::sync(&store).is_ok());
    assert_eq!(store.unsynced(), BTreeMap::new());

    // What comes after is at risk again, but not what was synced.
    let Ok(log) = fs::metadata(dir.join("logs/child.jsonl")) else {
        panic!("missing child log");
    };
    let held = log.len();
    assert!(store.append_log("child", held, b"{}\n").is_ok());
    let unsynced = store.unsynced();
    assert_eq!(unsynced.get(&dir.join("logs/child.jsonl")), Some(&held));
}

/// Some file systems have no sync for a folder. That is no failure, or a tool
/// could never start there. One that failed is.
#[test]
fn a_folder_that_cannot_be_synced_stops_nothing() {
    for (kind, goes_on) in [
        (io::ErrorKind::Unsupported, true),
        (io::ErrorKind::InvalidInput, true),
        (io::ErrorKind::Other, false),
    ] {
        let dir = scratch("no-folder-sync");
        let (store, fault, writer) = running(&dir);
        *fault
            .2
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(kind);
        let mut said = Conversation::from_messages([Message::user("go")]);
        writer.save("main", &mut said);
        assert_eq!(writer.sync().is_ok(), goes_on, "{kind}");
        assert_eq!(writer.is_live(), goes_on, "{kind}");
        assert_eq!(store.unsynced().is_empty(), goes_on, "{kind}");
    }
}

#[test]
fn a_sync_that_fails_stops_the_log() {
    let dir = scratch("sync-fails");
    let (store, fault, writer) = running(&dir);
    fault.1.store(true, Ordering::SeqCst);
    let mut said = Conversation::from_messages([Message::user("go")]);
    writer.save("main", &mut said);
    assert!(writer.sync().is_err(), "a call would have started");
    assert!(!store.unsynced().is_empty());
    fault.1.store(false, Ordering::SeqCst);
    assert!(writer.sync().is_err(), "a log of unknown state goes on");
    assert!(!writer.is_live() && writer.failure().is_some());
}

/// What the start of a tool, or the receipt of a message, costs with the logs of
/// twenty agents to write, for the log of the run: the plain writes, and with the
/// sync. Once with logs that are there, and once with new ones.
#[test]
fn the_cost_of_a_sync_with_twenty_agents() {
    let text = "x".repeat(1000);
    let names: Vec<_> = (0..20).map(|at| format!("agent-{at}")).collect();
    let started = |dir: &Path| {
        let (_, _, writer) = running(dir);
        for name in names.iter().skip(1) {
            writer.open_log(name, names.first().map(String::as_str));
        }
        let agents: Vec<_> = names
            .iter()
            .map(|_| Conversation::from_messages([Message::user(text.clone())]))
            .collect();
        (writer, agents)
    };
    let timed = |writer: &Writer, agents: &mut [Conversation], syncs: bool| {
        for (name, agent) in names.iter().zip(agents) {
            writer.save(name, agent);
        }
        let began = std::time::Instant::now();
        let done = if syncs { writer.sync() } else { writer.flush() };
        assert!(done.is_ok(), "{done:?}");
        began.elapsed()
    };
    for syncs in [false, true] {
        let what = if syncs { "sync" } else { "write" };
        let dir = scratch(&format!("cost-{what}"));
        let (writer, mut agents) = started(&dir);
        timed(&writer, &mut agents, true);
        let existing = (0..200).map(|_| {
            for agent in &mut agents {
                agent.push(Message::user(text.clone()));
            }
            timed(&writer, &mut agents, syncs)
        });
        let existing: Vec<_> = existing.collect();
        let new = (0..50).map(|at| {
            let (writer, mut agents) = started(&dir.join(at.to_string()));
            timed(&writer, &mut agents, syncs)
        });
        for (logs, mut times) in [("existing", existing), ("new", new.collect())] {
            times.sort_unstable();
            let Some(max) = times.last() else {
                panic!("no timings");
            };
            let at = |part: usize| times.get((times.len() - 1) * part / 100);
            let (Some(p50), Some(p95)) = (at(50), at(95)) else {
                panic!("missing percentile");
            };
            println!("20 {logs} logs, {what}: p50={p50:?} p95={p95:?} max={max:?}");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
