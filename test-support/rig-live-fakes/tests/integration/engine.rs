//! The engine: an unexpected or leftover frame fails the script, and time is virtual.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures::{FutureExt, SinkExt, StreamExt};
use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script, ScriptError};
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn paced_audio_follows_the_clock_while_clients_keep_sending_ignored_frames() -> Result {
    // Each noise socket sends this many frames; all of them stay under the recording cap.
    const NOISE: usize = 7_500;
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .ignore(json!({"path": "/noise"}))
        .expect(json!({"upgrade": "websocket"}))
        .audio(Audio::speech(3).frame_ms(20))
        .expect(json!({"type": "done"}));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock).await?;
    let mut ws = connect(&fake.ws_url()).await?;

    // Microphone audio the script ignores, from several sockets without pause, so
    // client frames are waiting whenever a paced frame falls due.
    let mut senders = Vec::new();
    for _ in 0..8 {
        let mut noise = connect(&format!("{}/noise", fake.ws_url())).await?;
        senders.push(tokio::spawn(async move {
            let append = json!({"type": "input_audio_buffer.append", "audio": "AAAA"}).to_string();
            for _ in 0..NOISE {
                noise.send(Message::text(append.clone())).await?;
            }
            Ok::<_, tokio_tungstenite::tungstenite::Error>(noise)
        }));
    }
    for frame in 0..3 {
        if frame > 0 {
            clock.advance(Duration::from_millis(20));
        }
        let (delta, _) = next(&mut ws).await?;
        ensure(
            at(&delta, "/type") == "response.output_audio.delta",
            format!("{delta}"),
        )?;
    }
    // A fake that drained the queue before each due frame would have taken nearly all
    // the noise in by now; one that keeps to the clock has taken a small part.
    let taken = fake.frames().len();
    ensure(
        taken < 4 * NOISE,
        "the stream waited for the client to stop sending",
    )?;

    // Kept open until the script ends, so their endings are not client frames.
    let mut noise = Vec::new();
    for sender in senders {
        noise.push(within(sender).await???);
    }
    send(&mut ws, json!({"type": "done"})).await?;
    within(fake.finish()).await??;
    drop(noise);
    Ok(())
}
