//! The engine: an unexpected, leftover or invalid frame or an overflow fails the script,
//! and time is virtual.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures::{FutureExt, SinkExt, StreamExt};
use rig_live_fakes::{Audio, Clock, Fake, FrameKind, Protocol, Script, ScriptError};
use serde_json::json;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

use crate::{at, connect, ensure, next, send, within};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[tokio::test]
async fn a_frame_with_the_wrong_opcode_fails_the_script_before_any_match()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({}))
        .send([json!({"type": "never.sent"})]);
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    // JSON in a binary frame, which Realtime does not use.
    let cancel = json!({"type": "response.cancel"}).to_string();
    ws.send(Message::binary(cancel.clone().into_bytes()))
        .await?;

    let failed = within(fake.finish()).await?;
    let expected = ScriptError::Invalid {
        step: 1,
        conn: 0,
        reason: "a binary frame on a text protocol".into(),
        actual: json!({"binary": STANDARD.encode(cancel)}),
    };
    ensure(failed == Err(expected), format!("{failed:?}"))?;
    ensure(fake.frames().len() == 2, "the failing frame is recorded")
}

#[tokio::test]
async fn a_broken_frame_fails_a_script_that_would_match_it()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    const OPENING: &str = "GET / HTTP/1.1\r\nHost: a\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    // An unmasked client frame breaks RFC 6455; bare `hello` in a masked text frame
    // is not JSON.
    let opened = Script::new().expect_open(json!({"upgrade": "websocket"}));
    let cases: [(&[u8], _, _); 2] = [
        (
            b"\x81\x02hi",
            opened.clone().expect_close(json!(null)),
            json!(null),
        ),
        (
            b"\x81\x85\0\0\0\0hello",
            opened.expect(json!("hello")),
            json!("hello"),
        ),
    ];
    for (frame, script, actual) in cases {
        let fake = Fake::start(Protocol::GptLive, script, &Clock::new()).await?;
        let (answer, mut tcp) = exchange(&fake, OPENING, false).await?;
        ensure(answer.starts_with("HTTP/1.1 101"), &answer)?;
        tcp.write_all(frame).await?;
        let failed = within(fake.finish()).await?;
        ensure(
            matches!(&failed, Err(ScriptError::Invalid { step: 1, conn: 0, actual: a, .. }) if *a == actual),
            format!("{failed:?}"),
        )?;
        drop(tcp);
    }
    Ok(())
}

#[tokio::test]
async fn an_invalid_handshake_or_body_fails_even_a_match_all_script()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    const KEY: &str =
        "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n";
    const UPGRADE: &str = "GET / HTTP/1.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n";
    let invalid = [
        format!("{UPGRADE}{KEY}\r\n"),
        format!("{UPGRADE}Host: a\r\n{KEY}Sec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==\r\n\r\n"),
        "POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 10\r\n\r\nabc".to_owned(),
    ];
    for request in invalid {
        let script = Script::new().ignore(json!({})).expect(json!({}));
        let fake = Fake::start(Protocol::Http, script, &Clock::new()).await?;
        let (answer, _) = exchange(&fake, &request, true).await?;
        ensure(
            answer.starts_with("HTTP/1.1 400"),
            format!("answer {answer}"),
        )?;
        let failed = within(fake.finish()).await?;
        ensure(
            matches!(failed, Err(ScriptError::Invalid { step: 0, .. })),
            format!("{request:?}: {failed:?}"),
        )?;
    }

    // `Connection` is a list that may span header lines.
    let split = format!(
        "GET / HTTP/1.1\r\nHost: a\r\nUpgrade: websocket\r\nConnection: keep-alive\r\nConnection: Upgrade\r\n{KEY}\r\n"
    );
    let script = Script::new().expect_open(json!({"upgrade": "websocket"}));
    let fake = Fake::start(Protocol::Http, script, &Clock::new()).await?;
    let (answer, tcp) = exchange(&fake, &split, false).await?;
    ensure(
        answer.starts_with("HTTP/1.1 101"),
        format!("answer {answer}"),
    )?;
    // Kept open until the script ends, so its ending is not a client frame.
    within(fake.finish()).await??;
    drop(tcp);
    Ok(())
}

/// Writes `request` on a raw connection and reads the answer's head, or the whole
/// answer when `to_end`, after closing the writing side. Returns the connection too.
async fn exchange(
    fake: &Fake,
    request: &str,
    to_end: bool,
) -> Result<(String, TcpStream), Box<dyn std::error::Error + Send + Sync>> {
    let mut tcp = TcpStream::connect(fake.http_url().trim_start_matches("http://")).await?;
    tcp.write_all(request.as_bytes()).await?;
    let mut answer = Vec::new();
    if to_end {
        tcp.shutdown().await?;
        within(tcp.read_to_end(&mut answer)).await??;
    } else {
        while !answer.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            within(tcp.read_exact(&mut byte)).await??;
            answer.extend(byte);
        }
    }
    Ok((String::from_utf8(answer)?, tcp))
}

#[tokio::test]
async fn a_message_shaped_like_a_close_does_not_match_a_close()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect_close(json!(null));
    let fake = Fake::start(Protocol::GptLive, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    send(&mut ws, json!({"close": null})).await?;

    let failed = within(fake.finish()).await?;
    ensure(
        matches!(&failed, Err(ScriptError::Unexpected { step: 1, actual, .. }) if *actual == json!({"close": null})),
        format!("{failed:?}"),
    )?;
    let kinds: Vec<FrameKind> = fake.frames().iter().map(|frame| frame.kind).collect();
    ensure(
        kinds == [FrameKind::Open, FrameKind::Sent],
        format!("{kinds:?}"),
    )
}

#[tokio::test]
async fn an_empty_close_frame_and_an_ending_without_one_differ()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect_close(json!(null));
    let fake = Fake::start(Protocol::GptLive, script.clone(), &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    within(ws.close(None)).await??;
    let failed = within(fake.finish()).await?;
    ensure(
        matches!(&failed, Err(ScriptError::Unexpected { step: 1, actual, .. }) if *actual == json!({"close": {}})),
        format!("an empty Close frame: {failed:?}"),
    )?;

    let fake = Fake::start(Protocol::GptLive, script, &Clock::new()).await?;
    drop(connect(&fake.ws_url()).await?);
    let frames = within(fake.finish()).await??;
    ensure(
        frames.last().map(|frame| &frame.value) == Some(&json!({"close": null})),
        "an ending without a Close frame",
    )
}

#[tokio::test]
async fn a_message_shaped_like_an_opening_does_not_match_an_opening()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let attach = json!({"upgrade": "websocket", "path": "/v1/live/sessions/live_1/attach"});
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect_open(attach.clone());
    let fake = Fake::start(Protocol::GptLive, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    send(&mut ws, attach.clone()).await?;

    let failed = within(fake.finish()).await?;
    ensure(
        matches!(&failed, Err(ScriptError::Unexpected { step: 1, actual, .. }) if *actual == attach),
        format!("{failed:?}"),
    )
}

#[tokio::test]
async fn finish_is_fixed_when_the_script_ends()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // More than the 256 frames the engine's intake holds, so some are taken in
    // before the fake answers the close.
    const LATE: usize = 300;
    let script = Script::new().expect_open(json!({"upgrade": "websocket"}));
    let fake = Fake::start(Protocol::GptLive, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    let first = within(fake.finish()).await??;

    for _ in 0..LATE {
        ws.feed(Message::text(json!({"type": "late"}).to_string()))
            .await?;
    }
    ws.close(None).await?;
    while within(ws.next()).await?.is_some() {}

    let second = within(fake.finish()).await??;
    ensure(
        first.len() == 1 && second == first && fake.frames() == first,
        format!("{} then {} frames", first.len(), second.len()),
    )
}

#[tokio::test]
async fn settled_returns_the_failure_of_a_script_that_ended_early()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect(json!({"type": "first"}))
        .expect(json!({"type": "second"}));
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &Clock::new()).await?;
    // The opening fails the script, which then closes the socket, so no second
    // frame ever comes.
    let _ws = connect(&fake.ws_url()).await?;

    let failed = within(fake.settled(2)).await?;
    ensure(
        matches!(failed, Err(ScriptError::Unexpected { step: 0, .. })),
        format!("{failed:?}"),
    )
}

#[tokio::test]
async fn a_recording_overflow_ends_a_script_waiting_at_expect()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // The recording holds 65,536 frames; the opening is one of them.
    const FRAMES: usize = 1 << 16;
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"type": "never.sent"}));
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    let append = json!({"type": "input_audio_buffer.append"}).to_string();
    for _ in 0..FRAMES {
        ws.feed(Message::text(append.clone())).await?;
    }
    ws.flush().await?;

    let failed = within(fake.finish()).await?;
    ensure(
        failed == Err(ScriptError::Overflow(FRAMES)),
        format!("{failed:?}"),
    )
}

#[tokio::test]
async fn a_frame_left_unmatched_when_the_script_ends_fails_it()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .wait(Duration::from_millis(100));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::Http, script, &clock).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    send(&mut ws, json!({"type": "stray"})).await?;
    within(fake.settled(2)).await??;
    clock.advance(Duration::from_millis(100));

    let failed = within(fake.finish()).await?;
    let expected = ScriptError::Unmatched {
        step: 2,
        actual: json!({"type": "stray"}),
    };
    ensure(failed == Err(expected), format!("{failed:?}"))
}

#[tokio::test]
async fn a_wait_holds_until_the_clock_reaches_its_end()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .wait(Duration::from_millis(500))
        .send([json!({"type": "late"})])
        .expect(json!({"type": "early"}))
        .expect(json!({"type": "after"}));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::Http, script, &clock).await?;
    let mut ws = connect(&fake.ws_url()).await?;

    // A frame sent during the wait queues for the next `expect`.
    send(&mut ws, json!({"type": "early"})).await?;
    within(fake.settled(2)).await??;
    clock.advance(Duration::from_millis(499));
    // Settled at 499 ms means the wait is still armed, so nothing is on its way.
    within(fake.settled(2)).await??;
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
async fn paced_audio_follows_the_clock_while_clients_keep_sending_ignored_frames()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    const SOCKETS: usize = 4;
    const NOISE: usize = 2_000;
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .ignore(json!({"path": "/noise"}))
        .expect_open(json!({"upgrade": "websocket"}))
        .audio(Audio::speech(3).frame_ms(20))
        .expect(json!({"type": "done"}));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    let (first, _) = next(&mut ws).await?;

    // Microphone audio the script ignores, from several sockets without pause, so
    // client frames are queued while the clock makes the next frame due.
    let mut senders = Vec::new();
    for _ in 0..SOCKETS {
        let mut noise = connect(&format!("{}/noise", fake.ws_url())).await?;
        senders.push(tokio::spawn(async move {
            let append = json!({"type": "input_audio_buffer.append", "audio": "AAAA"}).to_string();
            for _ in 0..NOISE {
                noise.send(Message::text(append.clone())).await?;
            }
            Ok::<_, tokio_tungstenite::tungstenite::Error>(noise)
        }));
    }
    clock.advance(Duration::from_millis(20));
    let (second, _) = next(&mut ws).await?;

    // Kept open until the script ends, so their endings are not client frames.
    let mut noise = Vec::new();
    for sender in senders {
        noise.push(within(sender).await???);
    }
    // All the noise is in and the last frame is not yet due, so none is on its way.
    within(fake.settled(1 + SOCKETS * (1 + NOISE))).await??;
    ensure(
        ws.next().now_or_never().is_none(),
        "a frame before its time",
    )?;
    clock.advance(Duration::from_millis(20));
    let (third, _) = next(&mut ws).await?;
    for delta in [&first, &second, &third] {
        ensure(
            at(delta, "/type") == "response.output_audio.delta",
            format!("{delta}"),
        )?;
    }
    send(&mut ws, json!({"type": "done"})).await?;
    let frames = within(fake.finish()).await??;
    drop(noise);
    let times: Vec<Duration> = frames.iter().map(|frame| frame.at).collect();
    ensure(
        frames.len() == 2 + SOCKETS * (1 + NOISE) && times.is_sorted(),
        "every frame is recorded, in the order of the clock",
    )
}

/// It hears frames the script ignores, only from the step on, and nothing but sound.
#[tokio::test]
async fn a_script_hears_speech_and_then_silence_on_an_ignored_microphone()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let microphone = |bytes: [u8; 4]| json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(bytes)});
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .expect_open(json!({"upgrade": "websocket"}))
        .hear(true)
        .send([json!({"type": "started"}), json!({"type": "dropped"})])
        .hear(false)
        .send([json!({"type": "stopped"})])
        .hear(true)
        .change(|event| event != &json!({"type": "dropped"}));
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    for (sound, told) in [([0, 1, 0, 0], "started"), ([0; 4], "stopped")] {
        for sound in [[u8::from(told == "stopped"); 4], sound] {
            send(&mut ws, microphone(sound)).await?;
        }
        let (event, _) = next(&mut ws).await?;
        ensure(at(&event, "/type") == told, format!("{told}: {event}"))?;
    }
    send(&mut ws, json!({"type": "response.create"})).await?;
    let failed = within(fake.finish()).await?;
    let expected = ScriptError::Unheard {
        step: 5,
        expected: "speech",
        actual: json!({"type": "response.create"}),
    };
    ensure(failed == Err(expected), format!("{failed:?}"))
}

#[tokio::test]
async fn a_busy_script_takes_only_what_it_ignores()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let request = json!({"type": "response.create"});
    for (ignored, refuses) in [
        (json!({"type": "response.create"}), false),
        (json!({"type": "x"}), true),
    ] {
        let script = Script::new()
            .ignore(ignored)
            .expect_open(json!({"upgrade": "websocket"}))
            .busy(Duration::from_millis(100));
        let clock = Clock::new();
        let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock).await?;
        let mut ws = connect(&fake.ws_url()).await?;
        send(&mut ws, request.clone()).await?;
        within(fake.settled(2)).await??;
        clock.advance(Duration::from_millis(100));
        let ended = within(fake.finish()).await?;
        let actual = request.clone();
        let refused = ended == Err(ScriptError::Refused { step: 1, actual });
        ensure(refused == refuses, format!("{ended:?}"))?;
        ensure(refuses || ended.is_ok(), format!("{ended:?}"))?;
    }
    Ok(())
}
