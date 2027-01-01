//! A session process that is killed, and a power cut, while a tool writes.

use super::*;
use rig_harness::rig_ecs::session_log::SessionStore;
use std::process::{Command, Stdio};

/// The directory of the session, in the process that is to be killed.
const HOME: &str = "NODES_KILLED_SESSION";

fn open(dir: &Path, model: &Scripted, runs: &Runs) -> (Running, DirStore) {
    let Ok(store) = DirStore::open(dir.join("session")) else {
        panic!("no store")
    };
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(SessionStore::new(store.clone()))
        .insert_resource(Ledger(dir.join("ledger")));
    (Running::boot(app, wakes, model, runs), store)
}

fn ledger(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("ledger")).unwrap_or_default()
}

/// Opens it again: the write is uncertain to all, is not done again, and the
/// agent goes on.
fn goes_on(dir: &Path) {
    let model: Scripted = Model::from_stream_turns([reply("here again")]);
    let (mut running, _) = open(dir, &model, &Runs::default());
    let rows = running.rows();
    assert_eq!(statuses(&rows), [CallStatus::Uncertain], "{rows:#?}");
    assert_eq!(requests(&model), 0, "the restart asked the model");
    running.take(submit("1", "go"));
    running.take(submit("2", "are you there"));
    running.says("here again");
    assert!(told(&model).contains(UNCERTAIN), "{}", told(&model));
    assert_eq!(ledger(dir), "X");
    assert_eq!(requests(&model), 1);
}

/// Does nothing but in the child of the test below, which never ends.
#[test]
fn child() {
    let Some(dir) = std::env::var_os(HOME) else {
        return;
    };
    let (mut running, _) = open(Path::new(&dir), &calling("write"), &Runs::default());
    running.take(submit("1", "go"));
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(120) {
        running.app.update();
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "a test kills this process itself, which no session owns"
)]
fn a_killed_process_leaves_an_uncertain_write_and_repeats_nothing() {
    let (Ok(dir), Ok(program)) = (tempfile::tempdir(), std::env::current_exe()) else {
        panic!("no directory or program")
    };
    let child = Command::new(program)
        .args(["--exact", "tests::killed::child", "--nocapture"])
        .env(HOME, dir.path())
        .stdout(Stdio::null())
        .spawn();
    let Ok(mut child) = child else {
        panic!("the session did not start")
    };
    let began = Instant::now();
    while ledger(dir.path()).is_empty() && began.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(2));
    }
    // SIGKILL: nothing in it runs again.
    let killed = child.kill();
    let status = child.wait();
    assert_eq!(ledger(dir.path()), "X", "it did not write");
    assert!(killed.is_ok());
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(status.ok().and_then(|status| status.signal()), Some(9));
    }
    goes_on(dir.path());
}

/// Only what the store says is synced is left on the disk.
#[test]
fn a_power_cut_loses_neither_the_command_nor_the_start_of_the_write() {
    let Ok(dir) = tempfile::tempdir() else {
        panic!("no directory")
    };
    let (mut running, store) = open(dir.path(), &calling("write"), &Runs::default());
    running.take(submit("1", "go"));
    let began = Instant::now();
    while ledger(dir.path()).is_empty() && began.elapsed() < Duration::from_secs(20) {
        running.app.update();
    }
    drop(running);
    for (path, kept) in store.unsynced() {
        let cut = match kept {
            0 => std::fs::remove_file(&path),
            kept => std::fs::File::options()
                .write(true)
                .open(&path)
                .and_then(|file| file.set_len(kept)),
        };
        println!("cut {} to {kept}: {cut:?}", path.display());
    }
    goes_on(dir.path());
}
