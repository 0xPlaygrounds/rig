//! Plain HTTP: a server-sent event stream paced by the clock, then an error response.

use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::{Value, json};
use std::time::Duration;

use crate::{Result, ensure, kinds, within};

#[tokio::test]
async fn an_event_stream_is_paced_by_the_clock_and_ends_at_the_next_request() -> Result {
    let completed = json!({"type": "response.completed", "response": {"id": "resp_1"}});
    let script = Script::new()
        .expect(json!({"method": "POST", "path": "/v1/responses", "body": {"stream": true}}))
        .send([
            json!({"type": "response.created", "response": {"id": "resp_1"}}),
            json!({"type": "response.output_text.delta", "delta": "text_a"}),
        ])
        .wait(Duration::from_secs(1))
        .send([completed.clone()])
        .expect(json!({"method": "POST", "path": "/v1/responses"}))
        .respond(429, json!({"error": {"code": "rate_limit_exceeded"}}));
    let clock = Clock::new();
    let fake = Fake::start(Protocol::Http, script, &clock).await?;
    let client = reqwest::Client::new();
    let url = format!("{}/v1/responses", fake.http_url());

    let request = json!({"model": "model_a", "input": "input_a", "stream": true});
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
    within(fake.settled(1)).await?;
    clock.advance(Duration::from_secs(1));
    while let Some(chunk) = within(futures::StreamExt::next(&mut body)).await? {
        events.push_str(std::str::from_utf8(&chunk?)?);
    }
    let last = events
        .trim_end()
        .rsplit("\n\n")
        .next()
        .and_then(|event| event.strip_prefix("event: response.completed\ndata: "))
        .map(serde_json::from_str::<Value>);
    ensure(
        matches!(&last, Some(Ok(data)) if *data == completed),
        format!("events: {events}"),
    )?;

    let refused = within(client.post(&url).json(&json!({"input": "input_b"})).send()).await??;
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
