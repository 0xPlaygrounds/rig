#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures make and remove directories of their own"
)]

use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;

use super::{Keeper, MAX_BYTES, SOCKET, receive_from, send_to};
use crate::RunDir;

/// A run directory of the test's own named `name`, empty. Short, as a
/// socket's path must be.
fn run_dir(name: &str) -> RunDir {
    let root: PathBuf =
        std::env::temp_dir().join(format!("rig-handoff-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    std::fs::create_dir_all(&root).ok();
    RunDir::at(root)
}

/// What the agent of `run` is offered, as text, or the error said.
fn offered(run: &RunDir) -> Result<Option<String>, String> {
    receive_from(run)
        .map(|bytes| bytes.map(|bytes| String::from_utf8_lossy(&bytes).into_owned()))
        .map_err(|why| why.to_string())
}

/// Sent bytes reach only the next agent after a reload, stay offered
/// until it is ready, are offered again to a rolled-back trial's previous
/// build, and are gone once accepted.
#[test]
fn a_handoff_lives_from_send_to_ready_and_survives_a_rollback() {
    let run = run_dir("life");
    let keeper = Keeper::listen(&run);
    let steps = keeper.map_err(|why| why.to_string()).map(|keeper| {
        let mut seen = Vec::new();
        keeper.starting();
        // The first agent is offered nothing, and keeps what it sent to
        // itself.
        seen.push(offered(&run));
        seen.push(
            send_to(&run, b"first")
                .map_err(|why| why.to_string())
                .map(|()| None),
        );
        seen.push(offered(&run));
        assert!(keeper.sent() && !keeper.offers());
        keeper.restarting();
        // The trial is offered it, sends its own, and stops before ready.
        keeper.starting();
        seen.push(offered(&run));
        send_to(&run, b"from the trial").ok();
        keeper.rolling_back();
        // The previous build is offered the very same bytes; a later send
        // replaces what it sends, not what it is offered.
        keeper.starting();
        seen.push(offered(&run));
        send_to(&run, b"one").ok();
        send_to(&run, b"two").ok();
        seen.push(offered(&run));
        keeper.accepted();
        // Ready: gone; what it sent last goes to the next agent, a ready
        // agent that sent nothing hands over nothing, and an end the
        // launcher does not follow forgets everything.
        seen.push(offered(&run));
        keeper.restarting();
        keeper.starting();
        seen.push(offered(&run));
        keeper.accepted();
        keeper.restarting();
        keeper.starting();
        let after_ready = offered(&run);
        send_to(&run, b"unfollowed").ok();
        keeper.forget();
        (seen, after_ready, offered(&run))
    });
    std::fs::remove_dir_all(run.path()).ok();
    let first = || Ok(Some("first".to_owned()));
    assert_eq!(
        steps,
        Ok((
            vec![
                Ok(None),
                Ok(None),
                Ok(None),
                first(),
                first(),
                first(),
                Ok(None),
                Ok(Some("two".to_owned())),
            ],
            Ok(None),
            Ok(None)
        ))
    );
}

/// An agent that did not accept its offer and restarts without sending
/// hands the same offer on, as a ready-less reload must not lose it.
#[test]
fn an_unaccepted_offer_carries_over_a_restart_without_a_send() {
    let run = run_dir("carry");
    let carried = Keeper::listen(&run)
        .map_err(|why| why.to_string())
        .map(|keeper| {
            send_to(&run, b"state").ok();
            keeper.restarting();
            keeper.starting();
            keeper.restarting();
            keeper.starting();
            (keeper.offers(), offered(&run))
        });
    std::fs::remove_dir_all(run.path()).ok();
    assert_eq!(carried, Ok((true, Ok(Some("state".to_owned())))));
}

/// The socket is its owner's alone, too many bytes are refused before
/// they are sent, a request of another version is refused, and a dropped
/// keeper leaves no socket and answers no one.
#[test]
fn a_keeper_is_private_bounded_versioned_and_gone_when_dropped() {
    let run = run_dir("bounds");
    let socket = run.path().join(SOCKET);
    let checks = Keeper::listen(&run)
        .map_err(|why| why.to_string())
        .map(|keeper| {
            let mode = std::fs::metadata(&socket).map(|meta| meta.permissions().mode() & 0o777);
            let too_many = vec![0; MAX_BYTES + 1];
            let over = send_to(&run, &too_many).map_err(|why| why.kind());
            let full = vec![7; MAX_BYTES];
            let at_most = send_to(&run, &full).is_ok();
            keeper.restarting();
            let back = receive_from(&run).ok().flatten().map(|bytes| bytes == full);
            let other_version = UnixStream::connect(&socket).and_then(|mut stream| {
                stream.write_all(&[2, b'R'])?;
                let mut answer = Vec::new();
                stream.read_to_end(&mut answer)?;
                Ok(answer)
            });
            drop(keeper);
            (
                mode.ok(),
                over,
                at_most,
                back,
                other_version.ok(),
                socket.exists(),
                offered(&run).is_err(),
            )
        });
    std::fs::remove_dir_all(run.path()).ok();
    assert_eq!(
        checks,
        Ok((
            Some(0o600),
            Err(std::io::ErrorKind::InvalidInput),
            true,
            Some(true),
            Some(vec![2]),
            false,
            true
        ))
    );
}

/// With no launcher listening, a send fails rather than seeming to keep
/// the bytes.
#[test]
fn a_send_with_no_keeper_fails() {
    let run = run_dir("none");
    let sent = send_to(&run, b"lost").is_err();
    let asked = offered(&run).is_err();
    std::fs::remove_dir_all(run.path()).ok();
    assert!(sent && asked);
}
