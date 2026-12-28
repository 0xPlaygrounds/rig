use anyhow::{Context as _, ensure};
use http::StatusCode;
use rig_core::error::{
    ErrorKind, ErrorReport, FailureClass, ProviderError, classify_provider_code,
};
use rig_core::{ProviderResponseError, http_client};

const SECRET: &str = "SYNTH_SECRET";

#[test]
fn diagnostics_raw_http() {
    let err = http_client::Error::non_success_with_details(
        StatusCode::BAD_REQUEST,
        Default::default(),
        SECRET.into(),
    );
    assert_eq!(err.non_success_body(), Some(SECRET));
    assert!(!err.to_string().contains(SECRET));
}

#[test]
fn diagnostics_provider() {
    let mut reply = ProviderResponseError::from_body(format!(
        r#"{{"error":{{"code":"{SECRET}","message":"{SECRET}"}}}}"#
    ))
    .with_provider_request_id(Some(SECRET.into()));
    reply.route = Some(SECRET.into());
    assert_eq!(reply.machine_code().as_deref(), Some(SECRET));
    assert!(!reply.to_string().contains(SECRET));
    for err in [
        ProviderError::ProviderResponse(reply.clone()),
        ProviderError::InvalidAuthentication(reply.clone()),
        ProviderError::CacheExpired {
            name: SECRET.into(),
            response: reply.clone(),
        },
    ] {
        assert_eq!(err.provider_response_body(), Some(reply.body.as_str()));
        assert!(!err.to_string().contains(SECRET));
        let report = err.report();
        assert!(!report.message.contains(SECRET));
        assert!(!report.to_string().contains(SECRET));
        assert_eq!(report.failure_class(), err.failure_class());
    }
}

#[test]
fn diagnostics_relay() {
    let report = ErrorReport::new(ErrorKind::ProviderResponse, SECRET)
        .with_code(SECRET)
        .with_request_id(SECRET);
    assert!(!report.to_string().contains(SECRET));
    let err = ProviderError::Relayed(Box::new(report.clone()));
    assert_eq!(err.report(), report);
    assert!(!err.to_string().contains(SECRET));
}

#[test]
fn diagnostics_without_body() -> anyhow::Result<()> {
    for (code, class) in [
        ("insufficient_quota", FailureClass::Final),
        ("rate_limit_exceeded", FailureClass::RateLimited),
    ] {
        ensure!(classify_provider_code(code) == Some(class));
        let mut reply = ProviderResponseError::new(
            StatusCode::TOO_MANY_REQUESTS,
            format!(r#"{{"error":{{"code":"{code}","message":"{SECRET}"}}}}"#),
        );
        reply.body.clear();
        ensure!(reply.machine_code().as_deref() == Some(code));
        ensure!(reply.failure_class() == class);
        let report = ProviderError::ProviderResponse(reply).report();
        ensure!(report.code.as_deref() == Some(code));
        ensure!(report.is_retryable() == class.is_transient());
        let wire = serde_json::to_string(&report)?;
        ensure!(!wire.contains(SECRET));
        let relay = ProviderError::Relayed(serde_json::from_str(&wire)?);
        ensure!(relay.failure_class() == class);
        ensure!(relay.is_retryable() == class.is_transient());
    }
    Ok(())
}

#[test]
fn legacy_overrides_and_numeric_status_survive_removal() -> anyhow::Result<()> {
    for (body, explicit, code, class) in [
        (
            r#"{"error":{"code":"insufficient_quota"}}"#,
            Some("server_error"),
            "server_error",
            FailureClass::Final,
        ),
        (
            r#"{"error":{"code":"overloaded"}}"#,
            Some("unknown"),
            "unknown",
            FailureClass::Final,
        ),
        (
            r#"{"type":"error","code":503}"#,
            None,
            "503",
            FailureClass::Overloaded,
        ),
        (
            r#"{"type":"error","code":"503"}"#,
            None,
            "503",
            FailureClass::Final,
        ),
        (
            r#"{"type":"error","code":503}"#,
            Some("503"),
            "503",
            FailureClass::Final,
        ),
        (
            r#"{"error":{"code":"content_filter"}}"#,
            None,
            "content_filter",
            FailureClass::Refusal,
        ),
    ] {
        let mut original =
            serde_json::json!({"status":null,"body":body,"provider_request_id":null});
        if let Some(label) = explicit {
            original
                .as_object_mut()
                .context("expected a reply")?
                .insert("code".into(), label.into());
        }
        let mut reply: ProviderResponseError = serde_json::from_value(original.clone())?;
        ensure!(serde_json::to_value(&reply)? == original);
        ensure!(reply.failure_class() == class);
        reply.body.clear();
        ensure!(reply.failure_class() == class);
        let back: ProviderResponseError = serde_json::from_value(serde_json::to_value(&reply)?)?;
        ensure!(back.failure_class() == class);
        ensure!(back.code.as_deref() == Some(code));
        ensure!(
            ProviderError::ProviderResponse(back)
                .report()
                .failure_class()
                == class
        );
    }
    Ok(())
}

#[test]
fn numeric_not_found_only_applies_without_transport_status() {
    for number in [404, 410] {
        let body = format!(r#"{{"error":{{"code":{number},"message":"unknown model"}}}}"#);
        for code in [None, Some("transport".into())] {
            let reply = ProviderResponseError::without_status(&body).with_code(code);
            assert_eq!(reply.failure_class(), FailureClass::ModelUnavailable);
            assert_eq!(
                reply
                    .with_status(Some(StatusCode::BAD_REQUEST))
                    .failure_class(),
                FailureClass::Final
            );
        }
    }
}

#[test]
fn redaction_and_explicit_code_edits_reach_the_wire() -> anyhow::Result<()> {
    let mut reply = ProviderResponseError::new(
        StatusCode::TOO_MANY_REQUESTS,
        r#"{"error":{"code":"insufficient_quota"}}"#,
    );
    reply.body = "[redacted]".into();
    let back: ProviderResponseError = serde_json::from_value(serde_json::to_value(&reply)?)?;
    ensure!(back.code == reply.code && !back.is_retryable());
    let mut reply = ProviderResponseError::without_status("no envelope");
    reply.code = Some("content_filter".into());
    ensure!(reply.is_refusal());
    let back: ProviderResponseError = serde_json::from_value(serde_json::to_value(&reply)?)?;
    ensure!(back.code == reply.code && back.is_refusal());
    Ok(())
}

const QUOTA: &str = r#"{"error":{"code":"insufficient_quota"}}"#;

#[test]
fn envelope_facts_preserve_final_even_when_label_rules_out_refusal() {
    let reply = ProviderResponseError::without_status(
        r#"{"error":{"code":"invalid_prompt","message":"content exists risk"}}"#,
    );
    assert!(reply.is_refusal());
    let overridden = reply.with_code(Some("server_error".into()));
    assert_eq!(overridden.failure_class(), FailureClass::Final);
}

#[test]
fn envelope_facts_survive_public_transport_edit() -> anyhow::Result<()> {
    let mut reply = ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, QUOTA);
    reply.code = Some("server_error".into());
    let back: ProviderResponseError = serde_json::from_value(serde_json::to_value(&reply)?)?;
    ensure!(reply.failure_class() == back.failure_class());
    ensure!(reply.failure_class() == FailureClass::Final);
    Ok(())
}

fn check_redacted(mut reply: ProviderResponseError, class: FailureClass) -> anyhow::Result<()> {
    let code = reply.machine_code();
    reply.body = r#"{"error":"redacted"}"#.into();
    ensure!(reply.failure_class() == class);
    let back: ProviderResponseError = serde_json::from_value(serde_json::to_value(&reply)?)?;
    ensure!(back.failure_class() == class);
    ensure!(back.machine_code() == code);
    let report = ProviderError::ProviderResponse(back).report();
    ensure!(report.failure_class() == class && report.retryable == class.is_transient());
    ensure!(report.code == code);
    Ok(())
}

#[test]
fn envelope_facts_preserve_numeric_fallback_after_redaction() -> anyhow::Result<()> {
    check_redacted(
        ProviderResponseError::without_status(r#"{"type":"error","code":503}"#),
        FailureClass::Overloaded,
    )
}

#[test]
fn envelope_facts_preserve_quota_despite_override_after_redaction() -> anyhow::Result<()> {
    let mut reply = ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, QUOTA);
    for cleared in [false, true] {
        if cleared {
            reply.body.clear();
        }
        let overridden = reply.clone().with_code(Some("server_error".into()));
        ensure!(overridden.failure_class() == FailureClass::Final);
        ensure!(overridden.machine_code().as_deref() == Some("server_error"));
        check_redacted(overridden, FailureClass::Final)?;
    }
    Ok(())
}
