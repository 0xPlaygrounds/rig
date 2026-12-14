//! OpenAI GPT Live: the primary session socket, and an outbound SIP session created
//! over HTTP and watched through its sideband on the same port.

use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
use serde_json::json;
use std::time::Duration;

use crate::{at, connect, ensure, kinds, next, send, within};

#[tokio::test]
async fn a_primary_socket_stamps_events_but_not_audio_until_closed(
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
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
async fn a_sip_session_reflects_clock_stamped_audio_on_its_sideband(
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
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

#[tokio::test]
async fn every_gpt_live_control_command_and_server_event_scripts_end_to_end(
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_all", "model": "gpt-live-1.1"}}),
            json!({"type": "transport.ringing", "call_id": "call_1"}),
            json!({"type": "transport.answered", "call_id": "call_1"}),
            json!({"type": "transport.dtmf.received", "call_id": "call_1", "digit": "1"}),
            json!({"type": "transport.dtmf.send", "call_id": "call_1", "digit": "#"}),
            json!({"type": "transport.failed", "call_id": "call_1", "reason": "none"}),
            json!({"type": "info", "code": "notice", "message": "connected"}),
        ])
        .expect(json!({"type": "session.input_audio.append"}))
        .send([json!({"type": "session.input_audio_transcript.delta", "delta": "hello"})])
        .expect(json!({"type": "session.instructions.append"}))
        .send([json!({"type": "session.instructions.appended", "client_event_id": "c-1"})])
        .expect(json!({"type": "session.thinking.append"}))
        .send([json!({"type": "session.thinking.appended", "client_event_id": "c-2"})])
        .expect(json!({"type": "decision.item.create"}))
        .send([json!({"type": "decision.item.created", "client_event_id": "c-3", "item": {"id": "di_1"}})])
        .expect(json!({"type": "decision.item.delete"}))
        .send([json!({"type": "decision.item.deleted", "client_event_id": "c-4", "item_id": "di_1"})])
        .expect(json!({"type": "session.mute"}))
        .send([json!({"type": "session.muted", "client_event_id": "c-5", "muted": true})])
        .expect(json!({"type": "session.update"}))
        .send([json!({"type": "session.updated", "client_event_id": "c-6", "session": {"id": "live_all"}})])
        .expect(json!({"type": "session.describe"}))
        .send([
            json!({"type": "session.described", "client_event_id": "c-7", "session": {"id": "live_all"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "del_1", "target": "decisions"}}),
            json!({"type": "decision.event", "delegation_id": "del_1", "event": {"type": "decision.completed", "answers": []}}),
            json!({"type": "decision.failed", "delegation_id": "del_2", "error": {"code": "decision_failed", "message": "failed"}}),
            json!({"type": "response.event", "delegation_id": "del_3", "event": {"type": "response.output_text.delta", "delta": "ok"}}),
            json!({"type": "session.output_transcript.delta", "delta": "hi"}),
            json!({"type": "session.usage", "usage": {"input_tokens": 10, "output_tokens": 5}}),
            json!({"type": "error", "error": {"code": "rate_limit_exceeded", "message": "slow down"}}),
        ])
        .expect(json!({"type": "session.commentary.append"}))
        .send([json!({"type": "session.commentary.appended", "client_event_id": "c-8"})])
        .expect(json!({"type": "response.item.create"}))
        .send([json!({"type": "response.item.created", "client_event_id": "c-9"})])
        .expect(json!({"type": "response.create"}))
        .send([json!({"type": "response.created", "client_event_id": "c-10"})])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let fake = Fake::start(Protocol::GptLive, script, &Clock::new()).await?;
    let mut ws = connect(&format!("{}/v1/live/sessions", fake.ws_url())).await?;

    let client_frames = [
        (
            json!({"type": "session.start", "session": {"model": "gpt-live-1.1", "store": false}}),
            7usize,
        ),
        (
            json!({"type": "session.input_audio.append", "audio": "AAAA"}),
            1,
        ),
        (
            json!({"type": "session.instructions.append", "client_event_id": "c-1", "content": "rule"}),
            1,
        ),
        (
            json!({"type": "session.thinking.append", "client_event_id": "c-2", "content": "fact"}),
            1,
        ),
        (
            json!({"type": "decision.item.create", "client_event_id": "c-3", "item": {"role": "user", "content": []}}),
            1,
        ),
        (
            json!({"type": "decision.item.delete", "client_event_id": "c-4", "item_id": "di_1"}),
            1,
        ),
        (
            json!({"type": "session.mute", "client_event_id": "c-5", "muted": true}),
            1,
        ),
        (
            json!({"type": "session.update", "client_event_id": "c-6", "session": {}}),
            1,
        ),
        (
            json!({"type": "session.describe", "client_event_id": "c-7"}),
            8,
        ),
        (
            json!({"type": "session.commentary.append", "client_event_id": "c-8", "delegation_id": null, "content": "note"}),
            1,
        ),
        (
            json!({"type": "response.item.create", "client_event_id": "c-9", "item": {"type": "function_call_output", "call_id": "fc_1", "output": "ok"}}),
            1,
        ),
        (
            json!({"type": "response.create", "client_event_id": "c-10"}),
            1,
        ),
        (json!({"type": "session.close"}), 1),
    ];

    let mut received_types = Vec::new();
    for (frame, expected_replies) in client_frames {
        send(&mut ws, frame).await?;
        for _ in 0..expected_replies {
            let (ev, _) = next(&mut ws).await?;
            ensure(
                ev.get("event_id")
                    .and_then(serde_json::Value::as_str)
                    .is_some(),
                format!("non-audio GPT Live event must be stamped with event_id: {ev}"),
            )?;
            if let Some(kind) = at(&ev, "/type").as_str() {
                received_types.push(kind.to_owned());
            }
        }
    }
    ensure(
        next(&mut ws).await.is_err(),
        "fake closes socket after session.closed",
    )?;

    let recorded = fake.finish().await?;
    ensure(
        kinds(&recorded)
            == [
                "GET",
                "session.start",
                "session.input_audio.append",
                "session.instructions.append",
                "session.thinking.append",
                "decision.item.create",
                "decision.item.delete",
                "session.mute",
                "session.update",
                "session.describe",
                "session.commentary.append",
                "response.item.create",
                "response.create",
                "session.close",
            ],
        format!("unexpected recorded command order: {:?}", kinds(&recorded)),
    )?;
    ensure(
        received_types.len() == 26
            && received_types.contains(&"decision.event".to_owned())
            && received_types.contains(&"response.event".to_owned())
            && received_types.contains(&"transport.dtmf.received".to_owned())
            && received_types.contains(&"session.usage".to_owned()),
        format!("unexpected received server events: {received_types:?}"),
    )
}

#[tokio::test]
async fn decisions_and_live_http_control_plane_endpoints_script_over_http(
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"method": "POST", "path": "/v1/decisions", "body": {"model": "gpt-6-luna"}}))
        .respond(200, json!({"id": "dec_1", "answers": [{"question_id": "q1", "value": "LIGHT"}]}))
        .expect_open(json!({"method": "POST", "path": "/v1/live/calls/call_1/accept"}))
        .respond(200, json!({"ok": true}))
        .expect_open(json!({"method": "POST", "path": "/v1/live/calls/call_1/reject"}))
        .respond(200, json!({"ok": true}))
        .expect_open(json!({"method": "POST", "path": "/v1/live/sessions/live_1/refer"}))
        .respond(200, json!({"ok": true}))
        .expect_open(json!({"method": "POST", "path": "/v1/live/sessions/live_1/hangup"}))
        .respond(204, json!({}))
        .expect_open(json!({"method": "POST", "path": "/v1/live/sessions/live_1/fork", "body": {"store": false}}))
        .respond(200, json!({"session": {"id": "live_2"}}))
        .expect_open(json!({"method": "GET", "path": "/v1/live/sessions/live_1/recording"}))
        .respond(200, json!({"session_id": "live_1", "url": "https://cdn.example/live_1.wav"}));

    let fake = Fake::start(Protocol::Http, script, &Clock::new()).await?;
    let client = reqwest::Client::new();
    let base = fake.http_url();

    let dec: serde_json::Value = within(
        client
            .post(format!("{base}/v1/decisions"))
            .json(&json!({"model": "gpt-6-luna", "questions": []}))
            .send(),
    )
    .await??
    .json()
    .await?;
    ensure(at(&dec, "/id") == "dec_1", format!("decisions: {dec}"))?;

    for (path, body) in [
        ("/v1/live/calls/call_1/accept", json!({"session": {}})),
        ("/v1/live/calls/call_1/reject", json!({"status_code": 486})),
        (
            "/v1/live/sessions/live_1/refer",
            json!({"target_uri": "sip:a@b"}),
        ),
        ("/v1/live/sessions/live_1/hangup", json!({})),
        ("/v1/live/sessions/live_1/fork", json!({"store": false})),
    ] {
        let resp = within(client.post(format!("{base}{path}")).json(&body).send()).await??;
        ensure(
            resp.status().is_success(),
            format!("{path}: {}", resp.status()),
        )?;
    }
    let rec: serde_json::Value = within(
        client
            .get(format!("{base}/v1/live/sessions/live_1/recording"))
            .send(),
    )
    .await??
    .json()
    .await?;
    ensure(
        at(&rec, "/session_id") == "live_1",
        format!("recording: {rec}"),
    )?;

    let frames = fake.finish().await?;
    ensure(
        kinds(&frames) == ["POST", "POST", "POST", "POST", "POST", "POST", "GET"],
        format!("{:?}", kinds(&frames)),
    )
}
