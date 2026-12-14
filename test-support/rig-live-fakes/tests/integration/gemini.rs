//! Gemini Live: setup, a tool call answered by id, burst audio in binary frames, and a
//! refused reconnect closed with a code.

use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
use serde_json::json;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;

use crate::{at, connect, ensure, next, send, within};

const PATH: &str = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

#[tokio::test]
async fn calls_are_answered_by_id_then_audio_bursts_and_a_stale_resume_is_refused(
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"path": PATH, "query": {"key": "test-key"}}))
        .expect(json!({"setup": {"model": "models/gemini-live"}}))
        .send([
            json!({"setupComplete": {}}),
            json!({"toolCall": {"functionCalls": [{"id": "call_1", "name": "tool_a", "args": {"arg_a": 1}}]}}),
        ])
        .expect(json!({"toolResponse": {"functionResponses": [{"id": "call_1", "name": "tool_a", "response": {"result_a": 1}}]}}))
        .audio(Audio::speech(3).burst())
        .send([json!({"serverContent": {"turnComplete": true}})])
        .expect_close(json!({"code": 1000}))
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {"model": "models/gemini-live",
            "sessionResumption": {"handle": "stale"}}}))
        .close(1007, "invalid resumption handle");
    let clock = Clock::new();
    let fake = Fake::start(Protocol::GeminiLive, script, &clock).await?;
    let url = format!("{}{PATH}?key=test-key", fake.ws_url());

    let mut ws = connect(&url).await?;
    send(&mut ws, json!({"setup": {"model": "models/gemini-live"}})).await?;
    let (complete, binary) = next(&mut ws).await?;
    ensure(
        binary && complete.get("setupComplete").is_some(),
        "binary setupComplete",
    )?;
    let (call, _) = next(&mut ws).await?;
    let id = at(&call, "/toolCall/functionCalls/0/id");
    send(&mut ws, json!({"toolResponse": {"functionResponses": [{"id": id, "name": "tool_a", "response": {"result_a": 1}}]}})).await?;
    // A burst needs no clock movement.
    for _ in 0..3 {
        let (audio, _) = next(&mut ws).await?;
        let part = at(&audio, "/serverContent/modelTurn/parts/0/inlineData");
        ensure(
            at(&part, "/mimeType") == "audio/pcm;rate=24000",
            format!("audio: {part}"),
        )?;
    }
    let (turn, _) = next(&mut ws).await?;
    ensure(
        at(&turn, "/serverContent/turnComplete") == true,
        "turn complete",
    )?;
    let normal = CloseFrame {
        code: CloseCode::Normal,
        reason: "".into(),
    };
    within(ws.close(Some(normal))).await??;

    let mut again = connect(&url).await?;
    send(
        &mut again,
        json!({"setup": {"model": "models/gemini-live", "sessionResumption": {"handle": "stale"}}}),
    )
    .await?;
    let refused = next(&mut again).await;
    ensure(
        refused
            .as_ref()
            .is_err_and(|e| e.to_string().contains("invalid resumption handle")),
        format!("refused: {refused:?}"),
    )?;

    let frames = fake.finish().await?;
    let conns: Vec<usize> = frames.iter().map(|frame| frame.conn).collect();
    ensure(
        conns.first() == Some(&0) && conns.last() == Some(&1),
        format!("{conns:?}"),
    )
}
