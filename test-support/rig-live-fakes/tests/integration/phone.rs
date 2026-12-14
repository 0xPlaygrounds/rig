//! The phone media stream: the fake dials the application like a gateway does.

use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
use serde_json::{Value, json};
use std::time::Duration;
use tokio::net::TcpListener;

use crate::{at, ensure, kinds, within};
use futures::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message;

#[tokio::test]
async fn the_gateway_streams_mulaw_and_records_the_application_replies(
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let app = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("ws://{}/media", app.local_addr()?);
    let start = json!({"accountSid": "AC1", "streamSid": "MZ1", "callSid": "CA1",
        "tracks": ["inbound"], "customParameters": {},
        "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}});
    // The stream starts 500 ms after `connected`, and its timestamps count from there.
    // Two audio steps make one stream: chunks and timestamps run on across them.
    let script = Script::new()
        .dial(&url)
        .send([json!({"event": "connected", "protocol": "Call", "version": "1.0.0"})])
        .wait(Duration::from_millis(500))
        .send([json!({"event": "start", "streamSid": "MZ1", "start": start})])
        .audio(Audio::speech(2))
        .audio(Audio::silence(1))
        .expect(json!({"event": "media", "streamSid": "MZ1"}))
        .expect(json!({"event": "mark", "mark": {"name": "reply-1"}}))
        .send([json!({"event": "mark", "streamSid": "MZ1", "mark": {"name": "reply-1"}})])
        .expect(json!({"event": "clear"}))
        .send([json!({"event": "stop", "streamSid": "MZ1",
            "stop": {"accountSid": "AC1", "callSid": "CA1"}})]);
    let clock = Clock::new();
    let fake = Fake::start(Protocol::PhoneMedia, script, &clock).await?;

    let (tcp, _) = within(app.accept()).await??;
    let mut ws = tokio_tungstenite::accept_async(tcp).await?;
    let mut received = Vec::new();
    while received.len() < 5 {
        let wait = match received.len() {
            1 => 500,
            3 | 4 => 20,
            _ => 0,
        };
        if wait > 0 {
            within(fake.settled(0)).await??;
            clock.advance(Duration::from_millis(wait));
        }
        if let Message::Text(text) = within(ws.next()).await?.ok_or("ended")?? {
            received.push(serde_json::from_str::<Value>(text.as_str())?);
        }
    }
    let numbers: Vec<Value> = received.iter().map(|m| at(m, "/sequenceNumber")).collect();
    ensure(
        numbers == [Value::Null, json!("1"), json!("2"), json!("3"), json!("4")],
        format!("sequence numbers {numbers:?}"),
    )?;
    for (index, media) in received.iter().skip(2).enumerate() {
        let (chunk, stamp) = ((index + 1).to_string(), (index * 20).to_string());
        ensure(
            at(media, "/media/chunk") == chunk.as_str()
                && at(media, "/media/timestamp") == stamp.as_str()
                && at(media, "/streamSid") == "MZ1"
                // 20 ms of 8 kHz mu-law is 160 bytes, 216 base64 characters.
                && at(media, "/media/payload").as_str().map(str::len) == Some(216),
            format!("media {chunk} at {stamp} ms: {media}"),
        )?;
    }

    let reply = |value: Value| Message::text(value.to_string());
    ws.send(reply(
        json!({"event": "media", "streamSid": "MZ1", "media": {"payload": "/w=="}}),
    ))
    .await?;
    ws.send(reply(
        json!({"event": "mark", "streamSid": "MZ1", "mark": {"name": "reply-1"}}),
    ))
    .await?;
    let mut echoed = Value::Null;
    if let Message::Text(text) = within(ws.next()).await?.ok_or("ended")?? {
        echoed = serde_json::from_str(text.as_str())?;
    }
    ensure(
        at(&echoed, "/mark/name") == "reply-1",
        format!("mark echo: {echoed}"),
    )?;
    ws.send(reply(json!({"event": "clear", "streamSid": "MZ1"})))
        .await?;

    let frames = fake.finish().await?;
    ensure(
        kinds(&frames) == ["media", "mark", "clear"],
        format!("{:?}", kinds(&frames)),
    )
}
