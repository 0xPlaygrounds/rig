//! OpenAI GPT Live: an HTTP session create, then the session socket on the same port.

use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
use serde_json::json;
use std::time::Duration;

use crate::{Result, at, connect, ensure, kinds, next, send, within};

#[tokio::test]
async fn a_created_session_streams_clock_stamped_frames_until_closed() -> Result {
    let script = Script::new()
        .expect(json!({"method": "POST", "path": "/v1/live/sessions", "body": {"transport": {"type": "sip"}}}))
        .respond(200, json!({"session": {"id": "sess_1"}, "transport": {"type": "sip"}}))
        .expect(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start", "session": {"model": "model_a"}}))
        .send([json!({"type": "session.started", "session": {"id": "sess_1"}})])
        .audio(Audio::silence(2))
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "close requested"})])
        .close(1000, "");
    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;

    let created: serde_json::Value = within(
        reqwest::Client::new()
            .post(format!("{}/v1/live/sessions", fake.http_url()))
            .json(&json!({"transport": {"type": "sip", "destination": "sip:a@example.invalid"}}))
            .send(),
    )
    .await??
    .json()
    .await?;
    ensure(
        at(&created, "/session/id") == "sess_1",
        format!("created: {created}"),
    )?;

    let mut ws = connect(&format!("{}/v1/live/sessions", fake.ws_url())).await?;
    send(
        &mut ws,
        json!({"type": "session.start", "session": {"model": "model_a"}}),
    )
    .await?;
    let (started, _) = next(&mut ws).await?;
    ensure(
        started.get("event_id").is_none(),
        "GPT Live events are not stamped",
    )?;
    let (first, _) = next(&mut ws).await?;
    within(fake.settled(3)).await??;
    clock.advance(Duration::from_millis(100));
    let (second, _) = next(&mut ws).await?;
    for (frame, start) in [(&first, 0), (&second, 100)] {
        ensure(
            at(frame, "/type") == "session.output_audio.delta"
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
    send(&mut ws, json!({"type": "session.close"})).await?;
    let (closed, _) = next(&mut ws).await?;
    ensure(at(&closed, "/type") == "session.closed", "closed")?;
    ensure(next(&mut ws).await.is_err(), "the fake closes the socket")?;

    let frames = fake.finish().await?;
    ensure(
        kinds(&frames)
            .iter()
            .take(4)
            .eq(["POST", "GET", "session.start", "session.close"]),
        format!("{:?}", kinds(&frames)),
    )?;
    ensure(
        frames
            .first()
            .map(|f| at(&f.value, "/body/transport/destination"))
            == Some(json!("sip:a@example.invalid")),
        "the request body is recorded",
    )
}
