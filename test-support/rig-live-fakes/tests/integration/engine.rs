//! The engine: an unexpected frame fails the script, and time is virtual.

use rig_live_fakes::{Clock, Fake, Protocol, Script, ScriptError};
use serde_json::json;
use std::time::Duration;

use crate::{Result, at, connect, ensure, next, send, within};

#[tokio::test]
async fn an_unexpected_client_frame_fails_the_script_with_both_frames() -> Result {
    let script = Script::new()
        .expect(json!({"upgrade": "websocket"}))
        .expect(json!({"type": "response.cancel"}))
        .send([json!({"type": "never.sent"})]);
    let fake = Fake::start(Protocol::Http, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    send(&mut ws, json!({"type": "response.create"})).await?;

    let failed = within(fake.finish()).await?;
    let expected = ScriptError::Unexpected {
        step: 1,
        expected: json!({"type": "response.cancel"}),
        actual: json!({"type": "response.create"}),
    };
    ensure(failed == Err(expected), format!("{failed:?}"))?;
    ensure(fake.frames().len() == 2, "the failing frame is recorded")
}

#[tokio::test]
async fn a_wait_holds_until_the_test_moves_the_clock() -> Result {
    let script = Script::new()
        .expect(json!({"upgrade": "websocket"}))
        .wait(Duration::from_millis(500))
        .send([json!({"type": "late"})])
        .expect(json!({"type": "early"}))
        .expect(json!({"type": "after"}));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::Http, script, &clock).await?;
    let mut ws = connect(&fake.ws_url()).await?;

    // A frame sent during the wait queues for the next `Expect`.
    send(&mut ws, json!({"type": "early"})).await?;
    clock.advance(Duration::from_millis(499));
    clock.advance(Duration::from_millis(1));
    let (late, _) = next(&mut ws).await?;
    ensure(at(&late, "/type") == "late", format!("{late}"))?;
    send(&mut ws, json!({"type": "after"})).await?;

    let frames = fake.finish().await?;
    let at: Vec<Duration> = frames.iter().map(|frame| frame.at).collect();
    ensure(
        at.last() == Some(&Duration::from_millis(500)) && clock.now() == Duration::from_millis(500),
        format!("arrival times {at:?}"),
    )
}
