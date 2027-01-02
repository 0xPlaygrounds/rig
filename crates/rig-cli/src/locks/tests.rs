#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]

use super::*;
use crate::test_support::{TempHome, need_ok};
use rig_harness_protocol::SessionId;

/// The sweep removes the session a killed launcher left without a saved
/// conversation, and keeps a saved one, one a live launcher holds, and
/// one with no launcher lock, such as a fork being written.
#[test]
fn the_sweep_removes_the_unsaved_sessions_of_gone_launchers() {
    let home = TempHome::new("rig-sweep", "unsaved");
    let (killed, lock) = need_ok!(home.claim_new_session());
    drop(lock);
    let (saved, lock) = need_ok!(home.claim_new_session());
    need_ok!(home.session(&saved).mark_saved());
    drop(lock);
    let (running, _held) = need_ok!(home.claim_new_session());
    let (forking, _) = need_ok!(home.new_session());
    sweep(&home);
    assert_eq!(
        [killed, saved, running, forking].map(|id| home.session(&id).path().exists()),
        [false, true, true, true]
    );
}

/// The sweep ends a job a gone launcher's agent left listed, as one a
/// reload kept when that launcher was killed before the restart.
#[cfg(target_os = "linux")]
#[test]
fn the_sweep_ends_the_jobs_gone_launchers_left() {
    use std::os::unix::process::CommandExt;

    let home = TempHome::new("rig-sweep", "jobs");
    let run = home.run(u32::MAX - 7);
    fs::create_dir_all(run.path()).ok();
    let mut job = need_ok!(
        std::process::Command::new("sleep")
            .arg("60")
            .env(rig_harness_protocol::env::PROCESS_LEDGER, run.groups())
            .process_group(0)
            .spawn()
    );
    fs::write(run.groups(), format!("{}\n", job.id())).ok();
    // A process that has just begun shows its environment a moment later.
    let environ = format!("/proc/{}/environ", job.id());
    for _ in 0..200 {
        if fs::read(&environ).is_ok_and(|it| !it.is_empty()) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    sweep(&home);
    let ended = job.try_wait().ok().flatten().is_some() || {
        std::thread::sleep(std::time::Duration::from_millis(200));
        job.try_wait().ok().flatten().is_some()
    };
    job.kill().ok();
    job.wait().ok();
    assert!(ended, "the job outlived its launcher's sweep");
}

/// A wait for the build lock shorter than its quiet time says nothing; a
/// longer one says so once.
#[test]
fn a_short_wait_for_the_build_lock_is_quiet() {
    let dir = crate::test_support::TempDir::created("rig-build-lock", "wait");
    let path = dir.join("build.lock");
    let held = || -> Result<File, Box<dyn Error>> {
        let held = lock_file(&path, true)?;
        held.lock()?;
        Ok(held)
    };
    let other = need_ok!(held());
    let release = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        drop(other);
    });
    let mut short = false;
    need_ok!(take(
        &need_ok!(lock_file(&path, true)),
        std::time::Duration::from_secs(30),
        || short = true,
    ));
    release.join().ok();
    // Released only once the wait said so.
    let other = need_ok!(held());
    let mut long = false;
    need_ok!(take(
        &need_ok!(lock_file(&path, true)),
        std::time::Duration::ZERO,
        || {
            long = true;
            drop(other);
        },
    ));
    assert_eq!((short, long), (false, true));
}

/// A dead launcher's run directory that cannot be removed does not stop
/// the sweep: the unsaved session of another dead launcher, which the sweep
/// looks at after the run directories, still goes. Root removes anything, so
/// the test proves nothing under root and stops.
#[cfg(unix)]
#[test]
fn the_sweep_goes_on_past_a_run_directory_it_cannot_remove() {
    use std::os::unix::fs::PermissionsExt;

    let home = TempHome::new("rig-sweep", "stuck");
    let stuck = home.run(u32::MAX - 9);
    let locked = stuck.path().join("locked");
    need_ok!(fs::create_dir_all(&locked));
    need_ok!(fs::write(locked.join("file"), "x"));
    let (killed, lock) = need_ok!(home.claim_new_session());
    drop(lock);
    need_ok!(std::fs::set_permissions(
        &locked,
        std::fs::Permissions::from_mode(0o555)
    ));
    let swept = if fs::write(locked.join("probe"), "").is_ok() {
        None
    } else {
        sweep(&home);
        Some((stuck.path().exists(), home.session(&killed).path().exists()))
    };
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).ok();
    assert!(
        swept.is_none_or(|left| left == (true, false)),
        "(the stuck run kept, the killed session swept): {swept:?}"
    );
}

/// The sweep looks at a session only under that session's own lock, and
/// makes none: a session another program holds, one still being written
/// that has no lock yet, and one detached for deletion stay as they are,
/// while a gone launcher's unsaved session, whose lock is free, goes.
#[test]
fn the_sweep_holds_a_sessions_lock_and_never_makes_one() {
    let home = TempHome::new("rig-sweep", "locked");
    let (killed, lock) = need_ok!(home.claim_new_session());
    drop(lock);
    let (running, _held) = need_ok!(home.claim_new_session());
    let (writing, written) = need_ok!(home.new_session());
    need_ok!(fs::write(written.path().join("part"), "x"));
    let detached = SessionId::generate();
    let trash = home.sessions().join(format!(
        "{}{detached}",
        rig_harness_protocol::DELETING_PREFIX
    ));
    need_ok!(fs::create_dir_all(&trash));
    need_ok!(fs::write(SessionDir::at(&trash).launcher_lock(), ""));
    sweep(&home);
    assert_eq!(
        (
            [killed, running, writing].map(|id| home.session(&id).path().exists()),
            trash.exists(),
            written.launcher_lock().exists(),
        ),
        ([false, true, true], true, false)
    );
}

#[test]
fn a_reused_run_is_not_ready_while_the_build_is_selected() {
    let home = TempHome::new("rig-sweep", "reused");
    let old = home.run(std::process::id());
    need_ok!(fs::create_dir_all(old.path()));
    need_ok!(old.say_screen());
    need_ok!(old.say_ready());
    need_ok!(fs::write(old.log(), "retained"));
    let run = need_ok!(hold_run(&home));
    assert!(!run.dir().heard_ready());
    assert!(!run.dir().took_screen());
    assert!(run.dir().log().exists());
}
