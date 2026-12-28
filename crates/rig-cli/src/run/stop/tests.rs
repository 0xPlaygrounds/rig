#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]

use std::time::{Duration, Instant};

#[cfg(unix)]
fn wait_until(limit: Duration, step: Duration, mut ready: impl FnMut() -> bool) -> bool {
    let since = Instant::now();
    while !ready() && since.elapsed() < limit {
        std::thread::sleep(step);
    }
    ready()
}

#[cfg(unix)]
fn spawn_trapped(ready: &std::path::Path, trap_body: &str) -> Option<std::process::Child> {
    let script = format!(
        "trap '{trap_body}' TERM; : > '{}'; while :; do sleep 0.05; done",
        ready.display()
    );
    let agent = std::process::Command::new("sh")
        .args(["-c", &script])
        .spawn();
    assert!(agent.is_ok(), "sh starts");
    let agent = agent.ok()?;
    assert!(
        wait_until(Duration::from_secs(10), Duration::from_millis(10), || {
            ready.exists()
        }),
        "the agent set its trap"
    );
    Some(agent)
}

#[cfg(unix)]
#[test]
fn a_signal_is_passed_on_and_the_agent_is_waited_for() {
    use super::{Watch, heard};

    let dir = crate::test_support::TempDir::created("rig-stop", "once");
    let ready = dir.join("ready");
    let Some(mut agent) = spawn_trapped(&ready, "sleep 0.3; exit 7") else {
        return;
    };
    let mut watch = Watch::start();
    // SAFETY: the watch's handler only notes the signal.
    unsafe { libc::raise(libc::SIGTERM) };
    let since = Instant::now();
    let mut status = None;
    wait_until(Duration::from_secs(5), Duration::from_millis(20), || {
        watch.pass_on(&mut agent);
        status = agent.try_wait().ok().flatten();
        status.is_some()
    });
    if status.is_none() {
        agent.kill().ok();
    }
    assert_eq!(heard(), Some(libc::SIGTERM));
    assert_eq!(status.and_then(|status| status.code()), Some(7));
    assert!(since.elapsed() >= Duration::from_millis(250));
}

#[test]
fn closing_output_that_blocks_is_bounded() {
    let since = Instant::now();
    super::bounded(|| {
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    });
    assert!(since.elapsed() < Duration::from_secs(3));
}

#[cfg(unix)]
#[test]
fn a_repeat_signal_is_passed_on_too() {
    use super::Watch;

    let dir = crate::test_support::TempDir::created("rig-stop", "repeat");
    let (ready, seen) = (dir.join("ready"), dir.join("seen"));
    let trap_body = format!(
        "echo >> \"{0}\"; [ $(wc -l < \"{0}\") -ge 2 ] && exit 0",
        seen.display()
    );
    let Some(mut agent) = spawn_trapped(&ready, &trap_body) else {
        return;
    };
    let mut watch = Watch::start();
    let lines = || std::fs::read_to_string(&seen).map_or(0, |s| s.lines().count());
    for heard in 1..=2 {
        // SAFETY: the watch's handler only notes the signal.
        unsafe { libc::raise(libc::SIGTERM) };
        watch.pass_on(&mut agent);
        wait_until(Duration::from_secs(5), Duration::from_millis(10), || {
            lines() >= heard
        });
    }
    let mut ended = None;
    wait_until(Duration::from_secs(5), Duration::from_millis(20), || {
        ended = agent.try_wait().ok().flatten();
        ended.is_some()
    });
    agent.kill().ok();
    assert_eq!(
        std::fs::read_to_string(&seen)
            .map(|s| s.lines().count())
            .ok(),
        Some(2)
    );
    assert!(ended.is_some_and(|status| status.success()));
}
