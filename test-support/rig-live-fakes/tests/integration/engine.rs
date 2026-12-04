//! The engine: an unexpected or leftover frame fails the script, and time is virtual.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures::{FutureExt, SinkExt, StreamExt};
use rig_live_fakes::{Clock, Fake, Protocol, Script, ScriptError};
use serde_json::json;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

use crate::{Result, at, connect, ensure, next, send, within};

#[tokio::test]
async fn a_frame_with_the_wrong_opcode_fails_the_script_with_both_frames() -> Result {
    let script = Script::new()
        .expect(json!({"upgrade": "websocket"}))
        .expect(json!({"type": "response.cancel"}))
        .send([json!({"type": "never.sent"})]);
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    // The right JSON in a binary frame, which Realtime does not use.
    let cancel = json!({"type": "response.cancel"}).to_string();
    ws.send(Message::binary(cancel.clone().into_bytes()))
        .await?;

    let failed = within(fake.finish()).await?;
    let expected = ScriptError::Unexpected {
        step: 1,
        expected: json!({"type": "response.cancel"}),
        actual: json!({"binary": STANDARD.encode(cancel)}),
    };
    ensure(failed == Err(expected), format!("{failed:?}"))?;
    ensure(fake.frames().len() == 2, "the failing frame is recorded")
}

#[tokio::test]
async fn a_frame_left_unmatched_when_the_script_ends_fails_it() -> Result {
    let script = Script::new()
        .expect(json!({"upgrade": "websocket"}))
        .wait(Duration::from_millis(100));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::Http, script, &clock).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    send(&mut ws, json!({"type": "stray"})).await?;
    within(fake.settled(2)).await?;
    clock.advance(Duration::from_millis(100));

    let failed = within(fake.finish()).await?;
    let expected = ScriptError::Unmatched {
        step: 2,
        actual: json!({"type": "stray"}),
    };
    ensure(failed == Err(expected), format!("{failed:?}"))
}

#[tokio::test]
async fn a_wait_holds_until_the_clock_reaches_its_end() -> Result {
    let script = Script::new()
        .expect(json!({"upgrade": "websocket"}))
        .wait(Duration::from_millis(500))
        .send([json!({"type": "late"})])
        .expect(json!({"type": "early"}))
        .expect(json!({"type": "after"}));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::Http, script, &clock).await?;
    let mut ws = connect(&fake.ws_url()).await?;

    // A frame sent during the wait queues for the next `expect`.
    send(&mut ws, json!({"type": "early"})).await?;
    within(fake.settled(2)).await?;
    clock.advance(Duration::from_millis(499));
    // Settled at 499 ms means the wait is still armed, so nothing is on its way.
    within(fake.settled(2)).await?;
    ensure(
        ws.next().now_or_never().is_none(),
        "499 ms released the wait",
    )?;
    clock.advance(Duration::from_millis(1));
    let (late, _) = next(&mut ws).await?;
    ensure(at(&late, "/type") == "late", format!("{late}"))?;
    send(&mut ws, json!({"type": "after"})).await?;

    let frames = fake.finish().await?;
    let at: Vec<Duration> = frames.iter().map(|frame| frame.at).collect();
    ensure(
        at == [Duration::ZERO, Duration::ZERO, Duration::from_millis(500)],
        format!("arrival times {at:?}"),
    )
}
