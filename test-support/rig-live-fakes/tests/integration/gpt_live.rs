//! OpenAI GPT Live: the primary session socket, and an outbound SIP session created
//! over HTTP and watched through its sideband on the same port.

use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
use serde_json::json;
use std::time::Duration;

use crate::{Result, at, connect, ensure, kinds, next, send, within};

#[tokio::test]
async fn a_primary_socket_stamps_events_but_not_audio_until_closed() -> Result {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start", "session": {"model": "model_a"}}))
        .send([json!({"type": "session.started", "session": {"id": "live_1"}})])
        .audio(Audio::silence(1))
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed"})])
        .close(1000, "");
    let fake = Fake::start(Protocol::GptLive, script, &Clock::new()).await?;

    let mut ws = connect(&format!("{}/v1/live/sessions", fake.ws_url())).await?;
    // A message shaped like a sideband opening leaves the socket primary.
    send(
        &mut ws,
        json!({"type": "session.start", "session": {"model": "model_a"},
            "upgrade": "websocket", "path": "/v1/live/sessions/live_1/attach"}),
    )
    .await?;
    let (started, _) = next(&mut ws).await?;
    ensure(at(&started, "/event_id") == "event_1", format!("{started}"))?;
    let (audio, _) = next(&mut ws).await?;
    ensure(
        at(&audio, "/type") == "session.output_audio.delta"
            && audio.get("event_id").is_none()
            && audio.get("start_ms").is_none()
            && audio.get("end_ms").is_none(),
        format!("primary audio: {audio}"),
    )?;
    send(&mut ws, json!({"type": "session.close"})).await?;
    let (closed, _) = next(&mut ws).await?;
    ensure(
        at(&closed, "/type") == "session.closed" && at(&closed, "/event_id") == "event_2",
        format!("{closed}"),
    )?;
    ensure(next(&mut ws).await.is_err(), "the fake closes the socket")?;

    let frames = fake.finish().await?;
    ensure(
        kinds(&frames) == ["GET", "session.start", "session.close"],
        format!("{:?}", kinds(&frames)),
    )
}

#[tokio::test]
async fn a_sip_session_reflects_clock_stamped_audio_on_its_sideband() -> Result {
    let script = Script::new()
        .expect_open(json!({"method": "POST", "path": "/v1/live/sessions", "body": {"transport": {"type": "sip"}}}))
        .respond(200, json!({"session": {"id": "live_1"}, "transport": {"type": "sip"}}))
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions/live_1/attach"}))
        .audio(Audio::silence(2));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;

    let created: serde_json::Value = within(
        reqwest::Client::new()
            .post(format!("{}/v1/live/sessions", fake.http_url()))
            .json(&json!({
                "session": {"model": "model_a"},
                "transport": {"type": "sip", "destination": "+14155550123"},
            }))
            .send(),
    )
    .await??
    .json()
    .await?;
    ensure(
        at(&created, "/session/id") == "live_1",
        format!("created: {created}"),
    )?;

    let mut ws = connect(&format!("{}/v1/live/sessions/live_1/attach", fake.ws_url())).await?;
    let (first, _) = next(&mut ws).await?;
    within(fake.settled(2)).await??;
    clock.advance(Duration::from_millis(100));
    let (second, _) = next(&mut ws).await?;
    for (frame, start) in [(&first, 0), (&second, 100)] {
        ensure(
            at(frame, "/type") == "session.output_audio.delta"
                && frame.get("event_id").is_none()
                && at(frame, "/start_ms") == start
                && at(frame, "/end_ms") == start + 100,
            format!("frame at {start} ms: {frame}"),
        )?;
    }
    // 100 ms of digital silence: zero bytes.
    ensure(
        at(&second, "/delta")
            .as_str()
            .is_some_and(|d| d.starts_with("AAAA")),
        "silence",
    )?;

    let frames = fake.finish().await?;
    ensure(
        kinds(&frames) == ["POST", "GET"],
        format!("{:?}", kinds(&frames)),
    )?;
    ensure(
        frames
            .first()
            .map(|f| at(&f.value, "/body/transport/destination"))
            == Some(json!("+14155550123")),
        "the request body is recorded",
    )
}
