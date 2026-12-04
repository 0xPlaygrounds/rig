//! Plain HTTP: a server-sent event stream paced by the clock, then an error response.

use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::json;
use std::time::Duration;

use crate::{Result, ensure, kinds, within};

#[tokio::test]
async fn an_event_stream_is_paced_by_the_clock_and_ends_at_the_next_request() -> Result {
    let script = Script::new()
        .expect(json!({"method": "POST", "path": "/v1/responses", "body": {"stream": true}}))
        .send([
            json!({"type": "response.created", "response": {"id": "resp_1"}}),
            json!({"type": "response.output_text.delta", "delta": "Sunny"}),
        ])
        .wait(Duration::from_secs(1))
        .send([json!({"type": "response.completed", "response": {"id": "resp_1"}})])
        .expect(json!({"method": "POST", "path": "/v1/responses"}))
        .respond(429, json!({"error": {"code": "rate_limit_exceeded"}}));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::Http, script, &clock).await?;
    let client = reqwest::Client::new();
    let url = format!("{}/v1/responses", fake.http_url());

    let request = json!({"model": "m", "input": "What's the weather?", "stream": true});
    let response = within(client.post(&url).json(&request).send()).await??;
    ensure(
        response
            .headers()
            .get("content-type")
            .is_some_and(|v| v == "text/event-stream"),
        "an event stream",
    )?;
    let mut body = response.bytes_stream();
    let mut events = String::new();
    while !events.contains("output_text.delta") {
        let chunk = within(futures::StreamExt::next(&mut body))
            .await?
            .ok_or("ended")??;
        events.push_str(std::str::from_utf8(&chunk)?);
    }
    ensure(
        !events.contains("completed"),
        "the last event waits for the clock",
    )?;
    clock.advance(Duration::from_secs(1));
    while let Some(chunk) = within(futures::StreamExt::next(&mut body)).await? {
        events.push_str(std::str::from_utf8(&chunk?)?);
    }
    ensure(
        events.ends_with("event: response.completed\ndata: {\"response\":{\"id\":\"resp_1\"},\"type\":\"response.completed\"}\n\n"),
        format!("events: {events}"),
    )?;

    let refused = within(client.post(&url).json(&json!({"input": "again"})).send()).await??;
    ensure(
        refused.status() == 429,
        format!("status {}", refused.status()),
    )?;

    let frames = fake.finish().await?;
    ensure(
        kinds(&frames) == ["POST", "POST"],
        format!("{:?}", kinds(&frames)),
    )
}
