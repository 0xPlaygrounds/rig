//! OpenAI Realtime: a barge-in stops the audio at the client's truncate.

use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
use serde_json::json;
use std::time::Duration;

use crate::{Result, at, connect, ensure, kinds, next, send};

#[tokio::test]
async fn a_truncate_stops_the_audio_and_every_client_event_is_recorded_in_order() -> Result {
    let item = json!({"response_id": "resp_1", "item_id": "item_a"});
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .expect(json!({"path": "/v1/realtime", "query": {"model": "gpt-realtime-2"}}))
        .send([json!({"type": "session.created", "session": {}})])
        .expect(json!({"type": "session.update", "session": {"turn_detection": null}}))
        .send([json!({"type": "session.updated", "session": {}})])
        .expect(json!({"type": "response.create"}))
        .send([json!({"type": "response.created", "response": {"id": "resp_1"}})])
        .audio(
            Audio::speech(10)
                .fields(item)
                .until(json!({"type": "conversation.item.truncate"})),
        )
        .expect(
            json!({"type": "conversation.item.truncate", "item_id": "item_a", "audio_end_ms": 150}),
        )
        .send([json!({"type": "response.done", "response": {"status": "cancelled"}})]);
    let clock = Clock::new();
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock).await?;
    let mut ws = connect(&format!(
        "{}/v1/realtime?model=gpt-realtime-2",
        fake.ws_url()
    ))
    .await?;

    let (created, binary) = next(&mut ws).await?;
    ensure(!binary, "Realtime events are text frames")?;
    ensure(
        at(&created, "/event_id") == "event_1",
        format!("stamped id: {created}"),
    )?;
    send(
        &mut ws,
        json!({"type": "session.update", "session": {"turn_detection": null}}),
    )
    .await?;
    next(&mut ws).await?;
    send(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": "AAAA"}),
    )
    .await?;
    send(&mut ws, json!({"type": "response.create"})).await?;
    next(&mut ws).await?;

    let (first, _) = next(&mut ws).await?;
    ensure(
        at(&first, "/type") == "response.output_audio.delta",
        "audio delta",
    )?;
    ensure(
        at(&first, "/item_id") == "item_a",
        "fields are merged into frames",
    )?;
    // 100 ms of 24 kHz PCM16 is 4,800 bytes, 6,400 base64 characters.
    ensure(
        at(&first, "/delta").as_str().map(str::len) == Some(6400),
        "frame size",
    )?;
    clock.advance(Duration::from_millis(100));
    next(&mut ws).await?;
    send(&mut ws, json!({"type": "conversation.item.truncate", "item_id": "item_a", "content_index": 0, "audio_end_ms": 150})).await?;
    let (done, _) = next(&mut ws).await?;
    ensure(
        at(&done, "/type") == "response.done",
        format!("no third frame, got {done}"),
    )?;

    let frames = fake.finish().await?;
    ensure(
        kinds(&frames)
            == [
                "GET",
                "session.update",
                "input_audio_buffer.append",
                "response.create",
                "conversation.item.truncate",
            ],
        format!("{:?}", kinds(&frames)),
    )?;
    let at = frames.last().map(|frame| frame.at);
    ensure(
        at == Some(Duration::from_millis(100)),
        format!("virtual arrival time {at:?}"),
    )
}
