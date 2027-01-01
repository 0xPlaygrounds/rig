//! A session process killed while its tool writes, and opened again from disk.

use super::unasked::{Ledger, Runs, Scripted, boot, calling, statuses, told};
use super::*;
use rig_harness::rig_ecs::session_log::SessionStore;
use rig_memory::DirStore;
use std::process::{Command, Stdio};

/// The directory of the session, in the process that is to be killed.
const HOME: &str = "NODES_KILLED_SESSION";

fn open(dir: &Path, model: &Scripted, runs: &Runs) -> Option<(Session, String)> {
    let store = DirStore::open(dir.join("session")).ok()?;
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.insert_resource(SessionStore::new(store))
        .insert_resource(Ledger(dir.join("ledger")));
    boot(app, dir, model, runs)
}

/// Does nothing but in the child of the test below, which never ends.
#[test]
fn child() {
    let Some(dir) = std::env::var_os(HOME) else {
        return;
    };
    let (model, runs) = (calling("write"), Runs::default());
    let Some((mut session, id)) = open(Path::new(&dir), &model, &runs) else {
        panic!("no session")
    };
    let taken = ask(&mut session, &id, submit("go"));
    assert_eq!(taken, Reply::Accepted { through: 1 });
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(120) {
        assert!(session.tick().is_ok());
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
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
    let ledger = || std::fs::read_to_string(dir.path().join("ledger")).unwrap_or_default();
    let began = Instant::now();
    while ledger().is_empty() && began.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(2));
    }
    // SIGKILL: nothing in it runs again.
    let killed = child.kill();
    let status = child.wait();
    assert_eq!(ledger(), "X", "it did not write");
    assert!(killed.is_ok());
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(status.ok().and_then(|status| status.signal()), Some(9));
    }

    let model: Scripted = Model::from_stream_turns([reply("here again")]);
    let runs = Runs::default();
    let Some((mut session, id)) = open(dir.path(), &model, &runs) else {
        panic!("the session did not come back")
    };
    assert_eq!(statuses(&mut session, &id), [terminal::Status::Uncertain]);
    let old = ask(&mut session, &id, submit("go"));
    assert_eq!(old, Reply::Rejected(Reject::Uncertain));
    let next = Op::Submit {
        id: "p2".into(),
        text: "are you there".into(),
    };
    let taken = ask(&mut session, &id, next);
    assert!(matches!(taken, Reply::Accepted { .. }), "{taken:?}");
    let answer = until(&mut session, &id, "answer");
    assert_eq!(answer.as_deref(), Some("here again"));
    assert!(told(&model).contains("the effect is uncertain: act"));
    assert_eq!((ledger().as_str(), runs.count()), ("X", 0));
}
