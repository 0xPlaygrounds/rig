//! OpenAI Realtime: a barge-in stops the audio at the client's truncate.

use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
use serde_json::{Value, json};
use std::time::Duration;

use crate::{at, connect, ensure, kinds, next, send, within};

/// A GA session object, as `session.created` and `session.updated` carry it.
fn session(turn_detection: Value) -> Value {
    json!({
        "type": "realtime",
        "object": "realtime.session",
        "id": "sess_1",
        "model": "model_a",
        "output_modalities": ["audio"],
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": turn_detection},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "voice_a"},
        },
    })
}

#[tokio::test]
async fn a_truncate_stops_the_audio_and_every_client_event_is_recorded_in_order()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let update = json!({"type": "session.update",
        "session": {"type": "realtime", "audio": {"input": {"turn_detection": null}}}});
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .expect_open(json!({"path": "/v1/realtime", "query": {"model": "model_a"}}))
        .send([
            json!({"type": "session.created", "session": session(json!({"type": "server_vad"}))}),
        ])
        .expect(update.clone())
        .send([json!({"type": "session.updated", "session": session(Value::Null)})])
        .expect(json!({"type": "response.create"}))
        .send([
            json!({"type": "response.created", "response": {"id": "resp_a",
                "object": "realtime.response", "status": "in_progress", "output": []}}),
            json!({"type": "response.output_item.added", "response_id": "resp_a", "output_index": 1,
                "item": {"id": "item_a", "object": "realtime.item", "type": "message",
                    "role": "assistant", "content": []}}),
            json!({"type": "response.content_part.added", "response_id": "resp_a",
                "item_id": "item_a", "output_index": 1, "content_index": 1,
                "part": {"type": "audio", "transcript": ""}}),
            json!({"type": "response.content_part.added", "response_id": "resp_a",
                "item_id": "item_a", "output_index": 1, "content_index": 2,
                "part": {"type": "text", "text": ""}}),
        ])
        .audio(Audio::speech(10).until(json!({"type": "conversation.item.truncate"})))
        .expect(
            json!({"type": "conversation.item.truncate", "item_id": "item_a", "content_index": 1, "audio_end_ms": 150}),
        )
        .send([
            json!({"type": "response.done", "response": {"id": "resp_a", "status": "cancelled"}}),
        ]);
    let clock = Clock::new();
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock).await?;
    let mut ws = connect(&format!("{}/v1/realtime?model=model_a", fake.ws_url())).await?;

    let (created, binary) = next(&mut ws).await?;
    ensure(!binary, "Realtime events are text frames")?;
    ensure(
        at(&created, "/event_id") == "event_1",
        format!("stamped id: {created}"),
    )?;
    send(&mut ws, update).await?;
    next(&mut ws).await?;
    send(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": "AAAA"}),
    )
    .await?;
    send(&mut ws, json!({"type": "response.create"})).await?;
    for _ in 0..4 {
        next(&mut ws).await?;
    }

    let (first, _) = next(&mut ws).await?;
    ensure(
        at(&first, "/type") == "response.output_audio.delta"
            && at(&first, "/response_id") == "resp_a"
            && at(&first, "/item_id") == "item_a"
            && at(&first, "/output_index") == 1
            && at(&first, "/content_index") == 1,
        format!("the delta carries the ids sent before it: {first}"),
    )?;
    // 100 ms of 24 kHz PCM16 is 4,800 bytes, 6,400 base64 characters.
    ensure(
        at(&first, "/delta").as_str().map(str::len) == Some(6400),
        "frame size",
    )?;
    within(fake.settled(4)).await??;
    clock.advance(Duration::from_millis(100));
    next(&mut ws).await?;
    send(&mut ws, json!({"type": "conversation.item.truncate", "item_id": "item_a", "content_index": 1, "audio_end_ms": 150})).await?;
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

#[tokio::test]
async fn a_new_response_does_not_reuse_the_previous_audio_item()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .send([
            json!({"type": "response.created", "response": {"id": "resp_a"}}),
            json!({"type": "response.output_item.added", "response_id": "resp_a", "output_index": 1,
                "item": {"id": "item_a"}}),
            json!({"type": "response.content_part.added", "response_id": "resp_a",
                "item_id": "item_a", "output_index": 1, "content_index": 2,
                "part": {"type": "audio"}}),
        ])
        .audio(Audio::speech(1).burst())
        .send([json!({"type": "response.created", "response": {"id": "resp_b"}})])
        .audio(Audio::speech(1).burst());
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &Clock::new()).await?;
    let mut ws = connect(&fake.ws_url()).await?;
    for _ in 0..3 {
        next(&mut ws).await?;
    }
    let (previous, _) = next(&mut ws).await?;
    ensure(
        at(&previous, "/type") == "response.output_audio.delta"
            && at(&previous, "/response_id") == "resp_a"
            && at(&previous, "/item_id") == "item_a"
            && at(&previous, "/output_index") == 1
            && at(&previous, "/content_index") == 2,
        format!("previous audio identity: {previous}"),
    )?;
    next(&mut ws).await?;
    let (fresh, _) = next(&mut ws).await?;
    ensure(
        at(&fresh, "/type") == "response.output_audio.delta"
            && at(&fresh, "/response_id") == "resp_b"
            && at(&fresh, "/item_id") == "item_0"
            && at(&fresh, "/output_index") == 0
            && at(&fresh, "/content_index") == 0,
        format!("fresh audio identity: {fresh}"),
    )?;
    within(fake.finish()).await??;
    Ok(())
}
