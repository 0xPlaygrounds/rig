use rig_core::error::ProviderError;
use rig_core::{ProviderResponseError, http_client};

use super::*;

#[test]
fn prompt_errors_expose_the_preserved_provider_response_directly_and_when_relayed() {
    let response = ProviderResponseError::without_status("gateway timed out")
        .with_code(Some("gateway_stream_timeout".to_owned()));
    let provider = ProviderError::ProviderResponse(response.clone());
    let report = provider.report();

    for error in [
        PromptError::Provider(provider),
        PromptError::Report(report.clone()),
        PromptError::Provider(ProviderError::Relayed(Box::new(report.clone()))),
        PromptError::from(ProviderError::Relayed(Box::new(report))),
    ] {
        assert_eq!(error.provider_response(), Some(&response));
        assert_eq!(
            StructuredOutputError::Prompt(error).provider_response(),
            Some(&response)
        );
    }
}

#[test]
fn prompt_error_provider_response_helpers_forward_http_status_and_body() {
    let body = r#"{"error":{"message":"unauthorized"}}"#;
    let error = PromptError::Provider(ProviderError::from_transport_error(
        http_client::Error::non_success_with_details(
            http::StatusCode::UNAUTHORIZED,
            http::HeaderMap::new(),
            body.to_string(),
        ),
    ));

    assert_eq!(error.provider_response_body(), Some(body));
    assert_eq!(
        error.provider_response_status(),
        Some(http::StatusCode::UNAUTHORIZED)
    );
    assert_eq!(
        error.provider_response_json().expect("valid JSON body"),
        Some(serde_json::json!({
            "error": { "message": "unauthorized" }
        }))
    );
}

/// The response headers forward through both wrappers, so an
/// agent-level caller can back off on `Retry-After` without unwrapping to
/// the transport error by hand. Covered on both classifications, since
/// the two store the headers in different places.
#[test]
fn prompt_error_forwards_captured_response_headers() {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        http::header::RETRY_AFTER,
        http::HeaderValue::from_static("20"),
    );
    let body = r#"{"error":{"message":"rate limited"}}"#;

    for completion_error in [
        // A preserved response, with and without a request id.
        ProviderError::from_http_response(http::StatusCode::TOO_MANY_REQUESTS, body)
            .with_provider_request_id(Some("req_abc".to_string()))
            .with_response_headers(Some(headers.clone())),
        ProviderError::from_http_response(http::StatusCode::TOO_MANY_REQUESTS, body)
            .with_response_headers(Some(headers.clone())),
        // A transport that reported the reply as an error routes through
        // the same funnel, headers included.
        ProviderError::from_transport_error(http_client::Error::InvalidStatusCodeWithDetails {
            status: http::StatusCode::TOO_MANY_REQUESTS,
            body: body.to_string(),
            headers: headers.clone(),
        }),
    ] {
        let prompt_error = PromptError::Provider(completion_error);
        assert_eq!(
            prompt_error
                .provider_response_headers()
                .and_then(|headers| headers.get(http::header::RETRY_AFTER))
                .and_then(|value| value.to_str().ok()),
            Some("20"),
            "PromptError dropped the captured headers",
        );

        let structured = StructuredOutputError::Prompt(prompt_error);
        assert_eq!(
            structured
                .provider_response_headers()
                .and_then(|headers| headers.get(http::header::RETRY_AFTER))
                .and_then(|value| value.to_str().ok()),
            Some("20"),
            "StructuredOutputError dropped the captured headers",
        );
    }
}

/// Variants that wrap no provider response report no headers.
#[test]
fn prompt_error_reports_no_headers_for_unrelated_variants() {
    let error = PromptError::Cancelled {
        chat_history: vec![Message::user("hi")],
        reason: "cancelled".to_string(),
    };
    assert!(error.provider_response_headers().is_none());
    assert!(
        StructuredOutputError::EmptyResponse
            .provider_response_headers()
            .is_none()
    );
}

/// A wrapped completion error's transport request id forwards
/// through `PromptError` (and, transitively, `StructuredOutputError`).
#[test]
fn prompt_error_forwards_the_provider_request_id() {
    let error = PromptError::Provider(ProviderError::ProviderResponse(
        ProviderResponseError::new(http::StatusCode::NOT_FOUND, "{}")
            .with_provider_request_id(Some("req_failed_call".to_string())),
    ));
    assert_eq!(error.provider_request_id(), Some("req_failed_call"));
}

#[test]
fn prompt_error_provider_response_helpers_return_none_for_unrelated_variant() {
    let error = PromptError::Cancelled {
        chat_history: vec![Message::user("hi")],
        reason: "cancelled".to_string(),
    };

    assert_eq!(error.provider_response(), None);
    assert_eq!(error.provider_response_body(), None);
    assert_eq!(error.provider_response_status(), None);
    assert_eq!(
        error
            .provider_response_json()
            .expect("no body is not an error"),
        None
    );
}

#[test]
fn diagnostics_schema_and_relay() {
    use rig_core::error::{ErrorKind, ErrorReport, FailureClass, OperationalError};
    use rig_core::tool::ToolErrorKind;
    use rig_core::tool::validate::Problem;

    const MARK: &str = "SYNTH_AGENT_SECRET";
    let assert_clean = |summary: OperationalError, forbidden: &[&str]| {
        let out = format!(
            "{summary} {summary:?} {}",
            serde_json::to_string(&summary).expect("serialize summary")
        );
        for needle in forbidden {
            assert!(!out.contains(needle), "leaked {needle}: {out}");
        }
    };

    let schema_left = PromptError::OutputSchemaMismatch {
        output: format!("answer {MARK}"),
        output_tool: Some(format!("tool_{MARK}")),
        problems: vec![Problem {
            at: format!("/{MARK}"),
            what: format!("bad {MARK}"),
        }],
        chat_history: vec![Message::user(MARK)],
    };
    let schema_right = PromptError::OutputSchemaMismatch {
        output: "OTHER".into(),
        output_tool: None,
        problems: vec![],
        chat_history: vec![],
    };
    assert!(!schema_left.to_string().contains(MARK));
    assert!(
        matches!(&schema_left, PromptError::OutputSchemaMismatch { output, output_tool: Some(tool), problems, .. } if output.contains(MARK) && tool.contains(MARK) && problems[0].what.contains(MARK))
    );
    assert_eq!(
        OperationalError::from(&schema_left),
        OperationalError::from(&schema_right)
    );
    assert_eq!(
        OperationalError::from(&schema_left),
        OperationalError {
            kind: ErrorKind::Response,
            class: FailureClass::Final,
            http_status: None,
        }
    );
    assert_clean(OperationalError::from(&schema_left), &[MARK]);

    let unknown_tool = PromptError::UnknownToolCall {
        tool_name: MARK.into(),
        available_tools: vec![MARK.into()],
        allowed_tools: vec![MARK.into()],
        chat_history: vec![],
    };
    assert_eq!(
        OperationalError::from(&unknown_tool).kind,
        ErrorKind::Tool(ToolErrorKind::NotFound)
    );
    assert_clean(OperationalError::from(&unknown_tool), &[MARK]);

    let cancelled = PromptError::cancelled(vec![], MARK);
    assert_eq!(
        OperationalError::from(&cancelled).class,
        FailureClass::Cancelled
    );
    assert_clean(OperationalError::from(&cancelled), &[MARK]);

    let mut report = ErrorReport::new(ErrorKind::ProviderResponse, MARK)
        .with_http_status(429)
        .with_code("insufficient_quota")
        .with_request_id(MARK);
    report.source_chain.push(MARK.into());
    let relayed = PromptError::from(ProviderError::Relayed(Box::new(report)));
    assert!(!relayed.to_string().contains(MARK));
    assert!(matches!(&relayed, PromptError::Report(report) if report.message == MARK));
    assert_clean(
        OperationalError::from(&relayed),
        &[MARK, "insufficient_quota"],
    );
    assert_eq!(
        OperationalError::from(&relayed),
        OperationalError {
            kind: ErrorKind::ProviderResponse,
            class: FailureClass::Final,
            http_status: Some(429),
        }
    );

    let deser = StructuredOutputError::Deserialization {
        output: MARK.into(),
        error: serde_json::from_str::<serde_json::Value>(MARK).unwrap_err(),
    };
    assert_eq!(OperationalError::from(&deser).kind, ErrorKind::Json);
    assert_clean(OperationalError::from(&deser), &[MARK]);
}
