use std::collections::BTreeMap;

use http::StatusCode;
use serde_json::{Value, json};

use super::{
    ForkOverrides, LiveApiError, LiveApiErrorClass, MediaSession, MediaTransport, SipCredentials,
    decode_ack_reply, decode_fork_reply, decode_media_session, decode_recording_reply,
};
use crate::live::VoiceId;
use crate::providers::openai::OpenAIConfig;

fn config() -> OpenAIConfig {
    OpenAIConfig::new("sk-live-api-test").with_base_url("https://api.openai.example/v1")
}

#[test]
fn all_seven_builders_produce_documented_methods_paths_auth_and_bodies() {
    let cfg = config();

    // 1. live_media_session (SIP with credentials + custom headers)
    let mut headers = BTreeMap::new();
    headers.insert("X-Call-Tag".to_owned(), "intake".to_owned());
    let media_session = MediaSession {
        session: json!({"model": "gpt-live-1.1", "instructions": "secret-prompt-text", "store": false}),
        transport: MediaTransport::Sip {
            destination: "sip:alice:inline-pass@sip.example.com".to_owned(),
            credentials: Some(SipCredentials::new("sip-user-secret", "sip-pass-secret")),
            headers,
            extra: None,
        },
    };
    let debug_str = format!("{media_session:?}");
    assert!(!debug_str.contains("sip-user-secret"));
    assert!(!debug_str.contains("sip-pass-secret"));
    assert!(!debug_str.contains("inline-pass"));
    assert!(!debug_str.contains("secret-prompt-text"));
    assert!(!debug_str.contains("intake"));

    let req = cfg
        .live_media_session(&media_session)
        .unwrap_or_else(|e| panic!("{e}"));
    // Formatting the built http::Request must not print SIP credentials, prompts, or API keys.
    let req_debug = format!("{req:?}");
    assert!(!req_debug.contains("sip-user-secret"));
    assert!(!req_debug.contains("sip-pass-secret"));
    assert!(!req_debug.contains("inline-pass"));
    assert!(!req_debug.contains("secret-prompt-text"));
    assert!(!req_debug.contains("sk-live-api-test"));
    assert!(
        req.extensions()
            .get::<crate::http_client::NoRedirects>()
            .is_some()
    );
    assert_eq!(req.method(), http::Method::POST);
    assert_eq!(req.uri(), "https://api.openai.example/v1/live/sessions");
    assert_eq!(
        req.headers()
            .get(http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok()),
        Some("Bearer sk-live-api-test")
    );
    let body: Value =
        serde_json::from_slice(req.body().as_bytes()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(body.pointer("/transport/type"), Some(&json!("sip")));
    assert_eq!(
        body.pointer("/transport/destination"),
        Some(&json!("sip:alice:inline-pass@sip.example.com"))
    );
    assert_eq!(
        body.pointer("/transport/credentials/username"),
        Some(&json!("sip-user-secret"))
    );

    // 2. live_sip_accept
    let accept = cfg
        .live_sip_accept("call_42", &json!({"model": "gpt-live-1.1"}))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(accept.method(), http::Method::POST);
    assert_eq!(
        accept.uri(),
        "https://api.openai.example/v1/live/calls/call_42/accept"
    );
    let body: Value =
        serde_json::from_slice(accept.body().as_bytes()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(body.pointer("/session/model"), Some(&json!("gpt-live-1.1")));

    // 3. live_sip_reject
    let reject = cfg
        .live_sip_reject("call_42", 486)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(reject.method(), http::Method::POST);
    assert_eq!(
        reject.uri(),
        "https://api.openai.example/v1/live/calls/call_42/reject"
    );
    let body: Value =
        serde_json::from_slice(reject.body().as_bytes()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(body.get("status_code"), Some(&json!(486)));

    // 4. live_refer
    let refer = cfg
        .live_refer("live_9", "sip:nurse@clinic.example")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(refer.method(), http::Method::POST);
    assert_eq!(
        refer.uri(),
        "https://api.openai.example/v1/live/sessions/live_9/refer"
    );
    let body: Value =
        serde_json::from_slice(refer.body().as_bytes()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        body.get("target_uri"),
        Some(&json!("sip:nurse@clinic.example"))
    );

    // 5. live_hangup
    let hangup = cfg.live_hangup("live_9").unwrap_or_else(|e| panic!("{e}"));
    assert!(
        hangup
            .extensions()
            .get::<crate::http_client::NoRedirects>()
            .is_some()
    );
    assert_eq!(hangup.method(), http::Method::POST);
    assert_eq!(
        hangup.uri(),
        "https://api.openai.example/v1/live/sessions/live_9/hangup"
    );

    // 6. live_fork (default store: false)
    let fork_default = cfg
        .live_fork("live_9", &ForkOverrides::default())
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(fork_default.method(), http::Method::POST);
    assert_eq!(
        fork_default.uri(),
        "https://api.openai.example/v1/live/sessions/live_9/fork"
    );
    let body: Value =
        serde_json::from_slice(fork_default.body().as_bytes()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(body.get("store"), Some(&json!(false)));

    let overrides = ForkOverrides {
        instructions: Some("Speak Spanish.".to_owned()),
        voice: Some(VoiceId::Named("marin".to_owned())),
        store: Some(true),
        extra: None,
    };
    assert!(!format!("{overrides:?}").contains("Speak Spanish."));
    let fork_overrides = cfg
        .live_fork("live_9", &overrides)
        .unwrap_or_else(|e| panic!("{e}"));
    let body: Value =
        serde_json::from_slice(fork_overrides.body().as_bytes()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(body.get("store"), Some(&json!(true)));
    assert_eq!(body.get("instructions"), Some(&json!("Speak Spanish.")));
    assert_eq!(body.get("voice"), Some(&json!("marin")));

    // 7. live_recording
    let rec = cfg
        .live_recording("live_9")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(rec.method(), http::Method::GET);
    assert_eq!(
        rec.uri(),
        "https://api.openai.example/v1/live/sessions/live_9/recording"
    );
}

#[test]
fn invalid_identifiers_sip_codes_and_store_collisions_are_refused() {
    let cfg = config();
    assert!(cfg.live_sip_accept("../evil", &json!({})).is_err());
    assert!(cfg.live_sip_reject("call_1", 200).is_err());
    assert!(cfg.live_refer("live_1?q=1", "sip:a@b").is_err());
    assert!(cfg.live_hangup("live/1").is_err());
    assert!(cfg.live_recording("").is_err());
    assert!(
        cfg.live_fork(
            "live_1",
            &ForkOverrides {
                extra: Some(json!({"store": true})),
                ..ForkOverrides::default()
            }
        )
        .is_err()
    );
}

#[test]
fn decoders_scrub_error_bodies_and_parse_valid_replies() {
    let secret_body = br#"{"error":{"message":"sensitive caller SSN 123-45-6789"}}"#;
    let err = decode_media_session(StatusCode::INTERNAL_SERVER_ERROR, secret_body)
        .err()
        .unwrap_or_else(|| panic!("expected error"));
    assert_eq!(
        err,
        LiveApiError::Http {
            status: StatusCode::INTERNAL_SERVER_ERROR,
        }
    );
    assert_eq!(err.class(), Some(LiveApiErrorClass::Server));
    assert!(!format!("{err}").contains("123-45-6789"));
    assert!(!format!("{err:?}").contains("123-45-6789"));

    let ok_media = decode_media_session(
        StatusCode::OK,
        br#"{"session":{"id":"live_7","status":"active"},"transport":{"sdp":"v=0"}}"#,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(ok_media.session_id, "live_7");
    assert_eq!(ok_media.status.as_deref(), Some("active"));
    assert_eq!(ok_media.sdp.as_deref(), Some("v=0"));

    let ok_fork = decode_fork_reply(StatusCode::OK, br#"{"session":{"id":"live_8"}}"#)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(ok_fork.session_id, "live_8");

    let ok_rec = decode_recording_reply(
        StatusCode::OK,
        br#"{"session_id":"live_8","url":"https://cdn.example/rec.wav","status":"ready"}"#,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(ok_rec.session_id.as_deref(), Some("live_8"));
    assert_eq!(ok_rec.url.as_deref(), Some("https://cdn.example/rec.wav"));
    assert_eq!(ok_rec.status.as_deref(), Some("ready"));

    for url in ["null", "\"\""] {
        let body = format!(r#"{{"url":{url},"recording_url":"https://cdn.example/b.wav"}}"#);
        let reply = decode_recording_reply(StatusCode::OK, body.as_bytes())
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reply.url.as_deref(), Some("https://cdn.example/b.wav"));
    }

    assert!(decode_ack_reply(StatusCode::NO_CONTENT).is_ok());
    assert!(decode_ack_reply(StatusCode::BAD_GATEWAY).is_err());
}
