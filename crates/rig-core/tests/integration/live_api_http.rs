//! Integration tests for GPT Live HTTP control-plane operations: media
//! session creation, SIP accept/reject, refer, hangup, fork (with default
//! `store: false`), recording read, single-attempt no-retry semantics on 500,
//! and scrubbed error `Display`/`Debug`.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use http::StatusCode;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::live_api::{
    ForkOverrides, LiveApiError, LiveApiErrorClass, MediaSession, MediaTransport, SipCredentials,
    decode_ack_reply, decode_fork_reply, decode_media_session, decode_recording_reply,
    send_bytes_once, send_empty_once,
};
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::json;

#[tokio::test]
async fn all_seven_live_http_operations_round_trip_once_against_http_fake() -> Result<()> {
    let script = Script::new()
        // 1. live_media_session
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/live/sessions",
            "body": {"transport": {"type": "sip", "destination": "+14155550123"}}
        }))
        .respond(
            200,
            json!({"session": {"id": "live_1", "status": "active"}, "transport": {"type": "sip"}}),
        )
        // 2. live_sip_accept
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/live/calls/call_9/accept",
            "body": {"session": {"model": "gpt-live-1.1"}}
        }))
        .respond(200, json!({"ok": true}))
        // 3. live_sip_reject
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/live/calls/call_9/reject",
            "body": {"status_code": 486}
        }))
        .respond(200, json!({"ok": true}))
        // 4. live_refer
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/live/sessions/live_1/refer",
            "body": {"target_uri": "sip:desk@clinic.example"}
        }))
        .respond(200, json!({"ok": true}))
        // 5. live_hangup
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/live/sessions/live_1/hangup"
        }))
        .respond(204, json!({}))
        // 6. live_fork (must default store: false)
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/live/sessions/live_1/fork",
            "body": {"store": false}
        }))
        .respond(200, json!({"session": {"id": "live_2"}}))
        // 7. live_recording
        .expect_open(json!({
            "method": "GET",
            "path": "/v1/live/sessions/live_1/recording"
        }))
        .respond(
            200,
            json!({"session_id": "live_1", "url": "https://cdn.example/live_1.wav", "status": "ready"}),
        )
        // 8. 500 refusal sent ONCE (never retried), body scrubbed from Display/Debug
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/live/sessions/live_1/hangup"
        }))
        .respond(
            500,
            json!({"error": {"message": "secret-backend-body-424242"}}),
        );

    let fake = Fake::start(Protocol::Http, script, &Clock::new()).await?;
    let cfg =
        OpenAIConfig::new("sk-live-http-test").with_base_url(format!("{}/v1", fake.http_url()));
    let http = rig_reqwest::shared();

    // 1. live_media_session
    let req = cfg.live_media_session(&MediaSession {
        session: json!({"model": "gpt-live-1.1", "store": false}),
        transport: MediaTransport::Sip {
            destination: "+14155550123".to_owned(),
            credentials: Some(SipCredentials::new("sip-user", "sip-pass")),
            headers: BTreeMap::new(),
            extra: None,
        },
    })?;
    let (status, body) = send_bytes_once(&http, req).await?;
    let media = decode_media_session(status, &body)?;
    ensure!(media.session_id == "live_1");

    // 2. live_sip_accept
    let req = cfg.live_sip_accept("call_9", &json!({"model": "gpt-live-1.1"}))?;
    let (status, _) = send_bytes_once(&http, req).await?;
    decode_ack_reply(status)?;

    // 3. live_sip_reject
    let req = cfg.live_sip_reject("call_9", 486)?;
    let (status, _) = send_bytes_once(&http, req).await?;
    decode_ack_reply(status)?;

    // 4. live_refer
    let req = cfg.live_refer("live_1", "sip:desk@clinic.example")?;
    let (status, _) = send_bytes_once(&http, req).await?;
    decode_ack_reply(status)?;

    // 5. live_hangup
    let req = cfg.live_hangup("live_1")?;
    let (status, _) = send_empty_once(&http, req).await?;
    decode_ack_reply(status)?;

    // 6. live_fork
    let req = cfg.live_fork("live_1", &ForkOverrides::default())?;
    let (status, body) = send_bytes_once(&http, req).await?;
    let forked = decode_fork_reply(status, &body)?;
    ensure!(forked.session_id == "live_2");

    // 7. live_recording
    let req = cfg.live_recording("live_1")?;
    let (status, body) = send_empty_once(&http, req).await?;
    let rec = decode_recording_reply(status, &body)?;
    ensure!(rec.url.as_deref() == Some("https://cdn.example/live_1.wav"));

    // 8. 500 refusal once, zero retries, scrubbed error Display & Debug
    let req = cfg.live_hangup("live_1")?;
    let (status, body) = send_empty_once(&http, req).await?;
    let err = decode_fork_reply(status, &body)
        .err()
        .ok_or_else(|| anyhow::anyhow!("expected 500 refusal"))?;
    ensure!(
        err == LiveApiError::Http {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            class: LiveApiErrorClass::Server,
        }
    );
    ensure!(!format!("{err}").contains("secret-backend-body-424242"));
    ensure!(!format!("{err:?}").contains("secret-backend-body-424242"));

    let recorded = fake.finish().await?;
    ensure!(
        recorded.len() == 8,
        "expected exactly 8 single-attempt HTTP requests (no retries), got {}",
        recorded.len()
    );
    Ok(())
}
