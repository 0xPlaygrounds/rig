use std::fs;
use std::io::Read;
use std::time::Instant;

use bevy_app::{App, TaskPoolPlugin};
use rig_ecs::AgentPlugin;

use super::*;

fn bridge() -> Option<(App, Bridge)> {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin));
    app.finish();
    app.update();
    let caller = app.world().get_resource::<AgentCaller>().cloned()?;
    Some((app, Bridge::serve(caller, AgentId::default()).ok()?))
}

fn open_calls(bridge: &Bridge) -> usize {
    bridge.open.calls().streams.len()
}

/// Waits at most two seconds for `held`.
fn soon(held: impl Fn() -> bool) -> bool {
    let started = Instant::now();
    while !held() && started.elapsed() < Duration::from_secs(2) {
        thread::sleep(ACCEPT_POLL);
    }
    held()
}

#[test]
fn the_end_closes_idle_connections_without_needing_the_socket_file() {
    let bridge = bridge();
    assert!(bridge.is_some(), "the bridge serves");
    let Some((_app, bridge)) = bridge else { return };
    // A peer that connects and never sends a request.
    let idle = UnixStream::connect(bridge.socket());
    assert!(idle.is_ok(), "{idle:?}");
    let Ok(mut idle) = idle else { return };
    assert!(soon(|| open_calls(&bridge) == 1));
    // The end does not wake the accepting thread through the socket's path.
    assert!(fs::remove_file(bridge.socket()).is_ok());
    let dir = bridge._dir.0.clone();
    let ending = Instant::now();
    drop(bridge);
    assert!(
        ending.elapsed() < Duration::from_secs(1),
        "{:?}",
        ending.elapsed()
    );
    assert!(!dir.exists());
    // The idle peer's connection was closed, not left open.
    assert!(idle.set_read_timeout(Some(Duration::from_secs(1))).is_ok());
    let mut rest = Vec::new();
    assert!(idle.read_to_end(&mut rest).is_ok_and(|read| read == 0));
}

#[test]
fn an_answered_call_gives_up_its_connection_while_the_bridge_serves() {
    let bridge = bridge();
    assert!(bridge.is_some(), "the bridge serves");
    let Some((_app, bridge)) = bridge else { return };
    for _ in 0..3 {
        let stream = UnixStream::connect(bridge.socket());
        assert!(stream.is_ok(), "{stream:?}");
        let Ok(mut stream) = stream else { return };
        assert!(stream.write_all(b"not a request\n").is_ok());
        let mut reply = String::new();
        assert!(BufReader::new(&stream).read_line(&mut reply).is_ok());
        assert!(reply.contains("a bad request"), "{reply}");
    }
    assert!(
        soon(|| open_calls(&bridge) == 0),
        "{} still open",
        open_calls(&bridge)
    );
}

#[test]
fn shutdown_counts_an_admitted_request_without_a_result() {
    let bridge = bridge();
    assert!(bridge.is_some());
    let Some((_app, bridge)) = bridge else { return };
    // Leave the app alive without driving it, so the request cannot settle.
    let stream = UnixStream::connect(bridge.socket());
    assert!(stream.is_ok());
    let Ok(mut stream) = stream else { return };
    assert!(writeln!(stream, "{}", json!({"name":"echo", "args":{}})).is_ok());
    assert!(soon(|| bridge.open.calls().attempts.submitted == 1));
    let note = bridge.close().failure_note();
    assert!(
        note.contains("0 successful, 0 unsuccessful, 1 unconfirmed"),
        "{note}"
    );
}
