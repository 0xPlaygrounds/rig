//! Plain HTTP: a server-sent event stream paced by the clock, then an error response,
//! and responses without a body.

use rig_live_fakes::{Clock, Fake, Protocol, Script, ScriptError};
use serde_json::{Value, json};
use std::time::Duration;

use crate::{ensure, kinds, within};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[tokio::test]
async fn an_event_stream_is_paced_by_the_clock_and_ends_at_the_next_request()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let completed = json!({"type": "response.completed", "response": {"id": "resp_1"}});
    let script = Script::new()
        .expect_open(json!({"method": "POST", "path": "/v1/responses", "body": {"stream": true}}))
        .send([
            json!({"type": "response.created", "response": {"id": "resp_1"}}),
            json!({"type": "response.output_text.delta", "delta": "text_a"}),
        ])
        .wait(Duration::from_secs(1))
        .send([completed.clone()])
        .expect_open(json!({"method": "POST", "path": "/v1/responses"}))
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
    within(fake.settled(1)).await??;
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

#[tokio::test]
async fn line_breaks_in_an_event_stay_in_its_data_and_never_start_a_field()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let script = Script::new()
        .expect_open(json!({"method": "POST"}))
        .send([json!("a\rb\r\nc"), json!({"type": "x\nid: 1"})]);
    let fake = Fake::start(Protocol::Http, script, &Clock::new()).await?;
    let response = within(reqwest::Client::new().post(fake.http_url()).send()).await??;
    let body = within(response.text()).await??;

    // An SSE reader splits lines at CRLF, CR or LF and joins `data` with LF.
    let lines = body.replace("\r\n", "\n").replace('\r', "\n");
    let data: Vec<&str> = lines
        .split('\n')
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    ensure(data.join("\n") == "a\nb\nc", format!("body {body:?}"))?;
    let failed = within(fake.finish()).await?;
    ensure(
        matches!(failed, Err(ScriptError::EventName { step: 2, .. })),
        format!("{failed:?}"),
    )
}

#[tokio::test]
async fn head_204_205_and_304_responses_carry_no_body()
-> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let body = json!({"a": 1});
    let script = Script::new()
        .expect_open(json!({"method": "HEAD"}))
        .respond(200, body.clone())
        .expect_open(json!({"method": "DELETE"}))
        .respond(204, body.clone())
        .expect_open(json!({"method": "POST"}))
        .respond(205, json!("reset"))
        .expect_open(json!({"method": "GET"}))
        .respond(304, body);
    let fake = Fake::start(Protocol::Http, script, &Clock::new()).await?;
    for (method, status) in [("HEAD", 200), ("DELETE", 204), ("POST", 205), ("GET", 304)] {
        let mut tcp = TcpStream::connect(fake.http_url().trim_start_matches("http://")).await?;
        let request = format!("{method} /a HTTP/1.1\r\nHost: a\r\n\r\n");
        tcp.write_all(request.as_bytes()).await?;
        let mut answer = String::new();
        within(tcp.read_to_string(&mut answer)).await??;
        let expected_length = match status {
            200 => Some("7"),
            205 => Some("0"),
            _ => None,
        };
        let length = answer
            .lines()
            .find_map(|line| line.strip_prefix("Content-Length: "));
        ensure(
            answer.starts_with(&format!("HTTP/1.1 {status} "))
                && answer
                    .split_once("\r\n\r\n")
                    .is_some_and(|(_, body)| body.is_empty())
                && length == expected_length
                && answer.contains("Content-Type:") == (method == "HEAD"),
            format!("{method}: {answer:?}"),
        )?;
    }
    within(fake.finish()).await??;
    Ok(())
}
