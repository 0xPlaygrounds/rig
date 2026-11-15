use http::StatusCode;

use super::*;
use crate::{
    http_client::{self, Error as H},
    provider_response::ProviderResponseError,
    test_utils::MockError,
};

/// A non-success reply as a transport reports it, routed like a `?` would.
fn http_error(status: u16) -> ProviderError {
    ProviderError::from_transport_error(http_client::Error::non_success_with_details(
        StatusCode::from_u16(status).expect("valid status"),
        http::HeaderMap::new(),
        "body".to_string(),
    ))
}

/// These are normalization contracts over captured parts, not provider wire behavior.
#[test]
fn vector_http_reports_preserve_response_details() {
    let body = " {\n  \"error\": {\"code\": \"quota_exceeded\", \"message\": \"café\"}\n}\n";
    let mut headers = http::HeaderMap::new();
    headers.insert("retry-after", http::HeaderValue::from_static("7"));
    headers.append("x-metadata", http::HeaderValue::from_static("first"));
    headers.append("x-metadata", http::HeaderValue::from_static("second"));
    let Ok(opaque) = http::HeaderValue::from_bytes(b"\x80") else {
        panic!("opaque header must be representable");
    };
    headers.insert("x-opaque", opaque);
    let mut request_id = http::HeaderValue::from_static("not-provider-identified");
    request_id.set_sensitive(true);
    headers.insert("x-request-id", request_id);
    let transport = http_client::Error::non_success_with_details(
        StatusCode::TOO_MANY_REQUESTS,
        headers.clone(),
        body.to_owned(),
    );
    let chain = vec![transport.to_string()];
    let error = VectorStoreError::from(transport);
    let report = ErrorReport::from(&error);
    assert_eq!(report.kind, ErrorKind::ProviderResponse);
    assert_eq!(report.http_status, Some(429));
    assert_eq!(
        report.provider_response_status(),
        Some(StatusCode::TOO_MANY_REQUESTS)
    );
    assert_eq!(report.provider_response_body(), Some(body));
    assert_eq!(report.provider_response_headers(), Some(&headers));
    assert!(
        report
            .provider_response_headers()
            .and_then(|headers| headers.get("x-request-id"))
            .is_some_and(http::HeaderValue::is_sensitive)
    );
    assert_eq!(report.code.as_deref(), Some("quota_exceeded"));
    assert!(!report.retryable, "a spent quota is final");
    assert!(!report.refusal);
    assert_eq!(report.provider_request_id(), None);
    assert_eq!(
        report.provider_response,
        Some(
            ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, body)
                .with_headers(Some(headers))
        )
    );
    assert_eq!(report.message, error.to_string());
    assert_eq!(report.source_chain, chain);
    assert_eq!(ErrorReport::from(error), report);
}

/// Both store reply paths must use the existing response code and status policy.
#[test]
fn vector_reply_reports_preserve_machine_codes_and_status_retryability() {
    let bodies = [
        (
            r#"{"error":{"code":"quota_exceeded","status":"ignored","type":"ignored"}}"#,
            Some("quota_exceeded"),
        ),
        (
            r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}"#,
            Some("RESOURCE_EXHAUSTED"),
        ),
        (
            r#"{"error":{"code":null,"type":"authentication_error"}}"#,
            Some("authentication_error"),
        ),
        (
            r#"{"error":{"code":"","status":"","type":"overloaded_error"}}"#,
            Some("overloaded_error"),
        ),
        // A numeric code is the code when the envelope names no other.
        (r#"{"error":{"code":429}}"#, Some("429")),
        (r#"{"error":{"code":""}}"#, None),
        (r#"{"error":"slow down"}"#, None),
        (" plain text\n", None),
        ("{malformed", None),
        ("", None),
    ];
    for (status, retryable) in [
        (100, false),
        (200, false),
        (302, false),
        (400, false),
        (401, false),
        (403, false),
        (408, true),
        (425, true),
        (429, true),
        (500, true),
        (503, true),
        (599, true),
        (600, false),
    ] {
        let Ok(status) = StatusCode::from_u16(status) else {
            panic!("invalid test status");
        };
        for (body, code) in bodies {
            let transport = http_client::Error::non_success_with_details(
                status,
                http::HeaderMap::new(),
                body.to_owned(),
            );
            let transport_chain = vec![transport.to_string()];
            for (error, headers, chain) in [
                (
                    VectorStoreError::ExternalAPIError(status, body.to_owned()),
                    None,
                    Vec::new(),
                ),
                (
                    VectorStoreError::from(transport),
                    Some(http::HeaderMap::new()),
                    transport_chain,
                ),
            ] {
                let report = ErrorReport::from(&error);
                assert_eq!(report.kind, ErrorKind::ProviderResponse, "{error}");
                assert_eq!(report.http_status, Some(status.as_u16()));
                assert_eq!(report.provider_response_status(), Some(status));
                // The preserved reply owns retryability: a spent quota is final
                // whatever the status, and a 2xx error envelope carrying a
                // transient code (`RESOURCE_EXHAUSTED`, `overloaded_error`,
                // numeric `429`) is retryable.
                let transient_envelope = matches!(
                    code,
                    Some("RESOURCE_EXHAUSTED" | "overloaded_error" | "429")
                );
                let expected_retryable = if status.is_success() {
                    transient_envelope
                } else {
                    retryable && code != Some("quota_exceeded")
                };
                assert_eq!(report.retryable, expected_retryable, "{error}");
                assert_eq!(
                    report.retryable,
                    ProviderResponseError::new(status, body).is_retryable(),
                    "{error}"
                );
                assert_eq!(report.code.as_deref(), code, "{error}");
                assert_eq!(report.provider_response_body(), Some(body));
                assert_eq!(report.provider_response_headers(), headers.as_ref());
                assert_eq!(
                    report.provider_response,
                    Some(ProviderResponseError::new(status, body).with_headers(headers))
                );
                assert!(!report.refusal);
                assert_eq!(report.provider_request_id(), None);
                assert_eq!(report.message, error.to_string());
                assert_eq!(report.source_chain, chain);
                assert_eq!(ErrorReport::from(error), report);
            }
        }
    }
}

#[test]
fn vector_response_less_transport_reports_preserve_classification_and_sources() {
    #[derive(Debug, thiserror::Error)]
    #[error("socket reset")]
    struct Reset;
    #[derive(Debug, thiserror::Error)]
    #[error("transport backend")]
    struct Backend(#[source] Reset);

    let Err(protocol) = http::Request::builder().header("x-invalid", "\n").body(()) else {
        panic!("a newline must be an invalid request header value");
    };
    let protocol_source = protocol.to_string();
    for (transport, retryable, sources) in [
        (http_client::Error::StreamEnded, true, Vec::new()),
        (
            http_client::Error::transient(Backend(Reset)),
            true,
            vec!["transport backend".to_owned(), "socket reset".to_owned()],
        ),
        (
            http_client::Error::Protocol(protocol),
            false,
            vec![protocol_source],
        ),
        (
            http_client::Error::InvalidContentType(http::HeaderValue::from_static("text/html")),
            false,
            Vec::new(),
        ),
        (
            http_client::Error::permanent(Backend(Reset)),
            false,
            vec!["transport backend".to_owned(), "socket reset".to_owned()],
        ),
    ] {
        let mut chain = vec![transport.to_string()];
        chain.extend(sources);
        let error = VectorStoreError::from(transport);
        let report = ErrorReport::from(&error);
        assert_eq!(report.kind, ErrorKind::Http, "{error}");
        assert_eq!(report.retryable, retryable, "{error}");
        assert_eq!(report.http_status, None);
        assert_eq!(report.provider_response, None);
        assert_eq!(report.code, None);
        assert_eq!(report.provider_request_id(), None);
        assert!(!report.refusal);
        assert_eq!(report.message, error.to_string());
        assert_eq!(report.source_chain, chain);
        assert_eq!(ErrorReport::from(error), report);
    }
}

#[test]
fn samples_out_of_range_is_a_non_retryable_request_error() {
    let error = VectorStoreError::SamplesOutOfRange {
        requested: u64::MAX,
        max: i64::MAX as u64,
    };
    let report = ErrorReport::from(&error);
    assert_eq!(report.kind, ErrorKind::Request);
    assert!(!report.retryable);
    assert_eq!(report.http_status, None);
    assert_eq!(
        report.message,
        format!(
            "Requested {} samples, but this vector store returns at most {}",
            u64::MAX,
            i64::MAX
        )
    );
}

#[test]
fn tool_error_survives_a_report_round_trip() {
    let original = ToolExecutionError::rate_limited("slow down")
        .with_retryable(false)
        .with_code("quota")
        .with_http_status(429);
    let back = ToolExecutionError::from(original.report());
    assert_eq!(back.kind(), ToolErrorKind::RateLimited);
    assert_eq!(back.message(), "slow down");
    assert_eq!(back.model_feedback(), Some("slow down"));
    assert_eq!(back.retryable(), Some(false));
    assert_eq!(back.code(), Some("quota"));
    assert_eq!(back.http_status(), Some(429));
    assert!(!back.is_refusal());
    assert_eq!(
        back.downcast_ref::<ErrorReport>().map(|report| report.kind),
        Some(ErrorKind::Tool(ToolErrorKind::RateLimited))
    );

    let refused = ToolExecutionError::from(ToolExecutionError::refused("no").report());
    assert!(refused.is_refusal());
    assert_eq!(refused.kind(), ToolErrorKind::PermissionDenied);
}

#[test]
fn dispatch_report_kinds_map_to_tool_kinds() {
    for (kind, expected) in [
        (ErrorKind::Timeout, ToolErrorKind::Timeout),
        (ErrorKind::Cancelled, ToolErrorKind::Cancelled),
        (ErrorKind::Denied, ToolErrorKind::PermissionDenied),
        (ErrorKind::HandlerUnavailable, ToolErrorKind::NotFound),
        (ErrorKind::Http, ToolErrorKind::Network),
        (ErrorKind::ProviderResponse, ToolErrorKind::Provider),
        (ErrorKind::Internal, ToolErrorKind::Other),
    ] {
        let error = ToolExecutionError::from(ErrorReport::new(kind, "failed").with_retryable(true));
        assert_eq!(error.kind(), expected, "{kind:?}");
        assert_eq!(error.retryable(), Some(true), "{kind:?}");
    }
}

#[test]
fn source_chain_is_outermost_first() {
    #[derive(Debug, thiserror::Error)]
    #[error("inner")]
    struct Inner;
    #[derive(Debug, thiserror::Error)]
    #[error("outer")]
    struct Outer(#[source] Inner);

    let error = ToolExecutionError::new(ToolErrorKind::Other, "tool").with_source(Outer(Inner));
    let report = error.report();
    assert_eq!(report.message, "tool");
    assert_eq!(
        report.source_chain,
        vec!["outer".to_string(), "inner".to_string()]
    );
}

#[test]
fn report_round_trips_through_serde() {
    let report = ErrorReport::new(ErrorKind::Tool(ToolErrorKind::RateLimited), "slow down")
        .with_retryable(true)
        .with_code("429")
        .with_http_status(429);
    let json = serde_json::to_string(&report).expect("serialize");
    let back: ErrorReport = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, report);
    assert_eq!(report.to_string(), "slow down");
}

#[test]
fn a_provider_response_travels_with_the_report() {
    // What a caller could read off the provider error — status, body,
    // headers, request id — is still readable after the failure crossed
    // the wire, and survives serde.
    let mut headers = http::HeaderMap::new();
    headers.insert("retry-after", http::HeaderValue::from_static("7"));
    let error = ProviderError::ProviderResponse(
        ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, r#"{"error":"slow down"}"#)
            .with_provider_request_id(Some("req-9".to_owned()))
            .with_headers(Some(headers)),
    );
    let report = ErrorReport::from(&error);
    assert_eq!(report.kind, ErrorKind::ProviderResponse);
    assert_eq!(
        report.provider_response_status(),
        Some(StatusCode::TOO_MANY_REQUESTS)
    );
    assert_eq!(
        report.provider_response_body(),
        Some(r#"{"error":"slow down"}"#)
    );
    assert_eq!(
        report
            .provider_response_json()
            .expect("json")
            .and_then(|json| json["error"].as_str().map(str::to_owned)),
        Some("slow down".to_owned())
    );
    assert_eq!(
        report
            .provider_response_headers()
            .and_then(|headers| headers.get("retry-after"))
            .and_then(|value| value.to_str().ok()),
        Some("7")
    );
    assert_eq!(report.provider_request_id(), Some("req-9"));
    assert!(report.retryable, "429 is retryable");

    // Through serde the report keeps the response's identity and drops
    // its headers, which are the transport's and never the same twice.
    let json = serde_json::to_string(&report).expect("serialize");
    let back: ErrorReport = serde_json::from_str(&json).expect("deserialize");
    assert!(back.provider_response_headers().is_none());
    let mut without_headers = report.clone();
    without_headers.provider_response = without_headers
        .provider_response
        .map(|response| response.with_headers(None));
    assert_eq!(back, without_headers);

    // A non-success reply the transport rejected carries its status and body
    // the same way; a diagnostic with no provider response carries nothing.
    let http = ErrorReport::from(&http_error(503));
    assert_eq!(
        http.provider_response_status(),
        Some(StatusCode::SERVICE_UNAVAILABLE)
    );
    assert_eq!(http.provider_response_body(), Some("body"));
    let plain = ErrorReport::from(&ProviderError::from(MockError::provider("oops")));
    assert!(plain.provider_response.is_none());
    assert_eq!(plain.provider_response_body(), None);
}

#[test]
fn provider_reports_retain_structured_provider_metadata() {
    let response = ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, "retry later")
        .with_provider_request_id(Some("req-retained".into()));
    let direct = ProviderError::ProviderResponse(response.clone());
    let wrapped =
        VectorStoreError::EmbeddingError(ProviderError::ProviderResponse(response.clone()));
    for report in [ErrorReport::from(&direct), ErrorReport::from(&wrapped)] {
        assert_eq!(report.request_id.as_deref(), Some("req-retained"));
        assert_eq!(
            serde_json::to_value(report.provider_response.as_ref()).unwrap(),
            serde_json::to_value(Some(&response)).unwrap()
        );
        assert!(report.retryable);
        let restored: ErrorReport =
            serde_json::from_value(serde_json::to_value(&report).unwrap()).unwrap();
        assert_eq!(restored.request_id, report.request_id);
        assert!(restored.provider_response.is_some());
    }
}

#[derive(Debug, thiserror::Error)]
#[error("backend failed")]
struct NestedBackendError(#[source] std::io::Error);

#[test]
fn wrapped_document_error_retains_nested_sources() {
    let error = ProviderError::request(NestedBackendError(std::io::Error::other("document")));
    assert!(
        std::error::Error::source(&error).is_some_and(|source| source.is::<NestedBackendError>())
    );
    let report = ErrorReport::from(&error);
    assert_eq!(report.source_chain, vec!["backend failed", "document"]);
    assert_eq!(report.message, error.to_string());
}

/// A transport failure keeps its cause: the client's error is the source,
/// and what it wraps follows in the report's chain, each link once.
#[test]
fn a_transport_error_keeps_its_cause_chain() {
    let refused = std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "connection refused");
    let error = ProviderError::Http(H::transient(NestedBackendError(refused)).into());
    assert!(std::error::Error::source(&error).is_some_and(|source| source.is::<H>()));
    let report = ErrorReport::from(&error);
    assert_eq!(
        report.source_chain,
        vec![
            "Http client error: backend failed",
            "backend failed",
            "connection refused"
        ]
    );
    assert_eq!(
        report.message,
        "HttpError: Http client error: backend failed"
    );
}

/// Reports captured from the per-operation error enums `ProviderError`
/// replaced, one row per former variant whose report is unchanged. The
/// completion, embedding, rerank, transcription, image, audio and cached
/// content enums produced identical reports for identical inputs, so each
/// shared case is one row. Legacy reports round-trip unchanged. Only the
/// human-readable provider reply message differs on newly generated reports.
#[test]
fn reports_match_the_replaced_error_enums() {
    let cases: Vec<(&str, ProviderError, &str)> = vec![
        (
            "*::HttpError(StreamEnded)",
            ProviderError::Http(H::StreamEnded.into()),
            r#"{"code":null,"http_status":null,"kind":"http","message":"HttpError: Stream ended","refusal":false,"retryable":true,"source_chain":["Stream ended"]}"#,
        ),
        (
            "*::HttpError(Transient)",
            ProviderError::Http(H::transient(std::io::Error::other("conn reset")).into()),
            r#"{"code":null,"http_status":null,"kind":"http","message":"HttpError: Http client error: conn reset","refusal":false,"retryable":true,"source_chain":["Http client error: conn reset","conn reset"]}"#,
        ),
        (
            "*::HttpError(Permanent)",
            ProviderError::Http(H::permanent(std::io::Error::other("not logged in")).into()),
            r#"{"code":null,"http_status":null,"kind":"http","message":"HttpError: Http client error: not logged in","refusal":false,"retryable":false,"source_chain":["Http client error: not logged in","not logged in"]}"#,
        ),
        (
            "*::JsonError",
            ProviderError::Json(json_error().into()),
            r#"{"code":null,"http_status":null,"kind":"json","message":"JsonError: EOF while parsing an object at line 1 column 1","refusal":false,"retryable":false,"source_chain":["EOF while parsing an object at line 1 column 1"]}"#,
        ),
        (
            "*::ResponseError",
            ResponseFault::Malformed.because("bad shape"),
            r#"{"code":null,"http_status":null,"kind":"response","message":"ResponseError: bad shape","refusal":false,"retryable":false,"source_chain":[]}"#,
        ),
        (
            "*::ProviderError",
            MockError::provider("provider said no").into(),
            r#"{"code":null,"http_status":null,"kind":"provider","message":"ProviderError: provider said no","refusal":false,"retryable":false,"source_chain":["provider said no"]}"#,
        ),
        (
            "*::from_http_response(429)+id+headers",
            ProviderError::from_http_response(
                StatusCode::TOO_MANY_REQUESTS,
                r#"{"error":{"type":"rate_limit"}}"#,
            )
            .with_provider_request_id(Some("req_1".into()))
            .with_response_headers(Some(headers())),
            r#"{"code":"rate_limit","http_status":429,"kind":"provider_response","message":"ProviderResponseError: status 429 Too Many Requests: {\"error\":{\"type\":\"rate_limit\"}} (request id: req_1)","provider_response":{"body":"{\"error\":{\"type\":\"rate_limit\"}}","provider_request_id":"req_1","status":429},"refusal":false,"request_id":"req_1","retryable":true,"source_chain":[]}"#,
        ),
        (
            "*::from_http_response(400)",
            ProviderError::from_http_response(StatusCode::BAD_REQUEST, "plain body"),
            r#"{"code":null,"http_status":400,"kind":"provider_response","message":"ProviderResponseError: status 400 Bad Request: plain body","provider_response":{"body":"plain body","provider_request_id":null,"status":400},"refusal":false,"retryable":false,"source_chain":[]}"#,
        ),
        (
            "*::from_transport_error(503)",
            ProviderError::from_transport_error(transport_503()),
            r#"{"code":"overloaded","http_status":503,"kind":"provider_response","message":"ProviderResponseError: status 503 Service Unavailable: {\"error\":{\"code\":\"overloaded\",\"message\":\"busy\"}}","provider_response":{"body":"{\"error\":{\"code\":\"overloaded\",\"message\":\"busy\"}}","provider_request_id":null,"status":503},"refusal":false,"retryable":true,"source_chain":[]}"#,
        ),
        (
            "*::from_provider_body+refusal",
            ProviderError::ProviderResponse(
                ProviderResponseError::without_status(r#"{"error":{"code":"content_filter"}}"#)
                    .with_refusal(true)
                    .with_code(Some("REFUSED".into())),
            ),
            r#"{"code":"REFUSED","http_status":null,"kind":"provider_response","message":"ProviderResponseError: {\"error\":{\"code\":\"content_filter\"}}","provider_response":{"body":"{\"error\":{\"code\":\"content_filter\"}}","code":"REFUSED","provider_request_id":null,"refusal":true,"status":null},"refusal":true,"retryable":false,"source_chain":[]}"#,
        ),
        (
            "*::from_provider_body+transient",
            ProviderError::from_provider_body("sdk said busy").with_transient(Some(true)),
            r#"{"code":null,"http_status":null,"kind":"provider_response","message":"ProviderResponseError: sdk said busy","provider_response":{"body":"sdk said busy","provider_request_id":null,"status":null,"transient":true},"refusal":false,"retryable":true,"source_chain":[]}"#,
        ),
        (
            "Completion/Embedding/Rerank::UrlError",
            ProviderError::Url(url_error()),
            r#"{"code":null,"http_status":null,"kind":"url","message":"UrlError: relative URL without a base","refusal":false,"retryable":false,"source_chain":["relative URL without a base"]}"#,
        ),
        (
            "Completion/Transcription/ImageGeneration/AudioGeneration::RequestError",
            ProviderError::request(std::io::Error::other("io broke")),
            r#"{"code":null,"http_status":null,"kind":"request","message":"RequestError: io broke","refusal":false,"retryable":false,"source_chain":["io broke"]}"#,
        ),
    ];
    for (case, error, expected) in cases {
        let mut expected: serde_json::Value =
            serde_json::from_str(expected).expect("expected report");
        let legacy: ErrorReport = serde_json::from_value(expected.clone()).expect("legacy report");
        assert_eq!(
            serde_json::to_value(&legacy).expect("encode legacy"),
            expected,
            "{case}"
        );
        if legacy.kind == ErrorKind::ProviderResponse {
            let summary = OperationalError::from(&legacy).to_string();
            assert_eq!(legacy.to_string(), summary);
            expected["message"] = summary.into();
        }
        assert_eq!(
            serde_json::to_value(error.report()).expect("report serializes"),
            expected,
            "{case}"
        );
    }
}

fn headers() -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert("retry-after", http::HeaderValue::from_static("7"));
    headers.insert("x-request-id", http::HeaderValue::from_static("req_hdr"));
    headers
}

fn json_error() -> serde_json::Error {
    serde_json::from_str::<serde_json::Value>("{").expect_err("malformed JSON")
}

fn url_error() -> url::ParseError {
    url::Url::parse("not a url").expect_err("relative URL")
}

fn transport_503() -> H {
    H::InvalidStatusCodeWithDetails {
        status: StatusCode::SERVICE_UNAVAILABLE,
        body: r#"{"error":{"code":"overloaded","message":"busy"}}"#.to_owned(),
        headers: headers(),
    }
}

/// An expired cache and a rejected credential keep the provider's reply:
/// status, body, and request ID reach the report, which the replaced
/// `CachedContentError::Expired` and `VerifyError::InvalidAuthentication`
/// discarded.
#[test]
fn verdicts_on_a_handle_or_credential_keep_the_reply() {
    let expired = ProviderError::CacheExpired {
        name: "cachedContents/abc".into(),
        response: ProviderResponseError::new(StatusCode::NOT_FOUND, "not found body")
            .with_provider_request_id(Some("req_c".into())),
    };
    assert_eq!(expired.to_string(), "provider_response (final) [HTTP 404]");
    let rejected = ProviderError::InvalidAuthentication(ProviderResponseError::new(
        StatusCode::UNAUTHORIZED,
        "bad key",
    ));
    assert_eq!(rejected.to_string(), "provider_response (auth) [HTTP 401]");
    for (error, status) in [(&expired, 404), (&rejected, 401)] {
        let report = error.report();
        assert_eq!(report.kind, ErrorKind::ProviderResponse);
        assert_eq!(report.http_status, Some(status));
        assert!(!report.retryable);
        assert!(report.provider_response.is_some());
    }
    assert_eq!(expired.provider_request_id(), Some("req_c"));
}

/// Request-building failures from every operation share `Request` and its
/// text, whatever the replaced enum called them.
#[test]
fn request_building_failures_share_one_shape() {
    let document = ProviderError::request(std::io::Error::other("io broke"));
    let invalid = ProviderError::request("bad name");
    let http = ProviderError::from(
        http::Request::builder()
            .method("bad method")
            .body(())
            .expect_err("invalid method"),
    );
    assert_eq!(document.to_string(), "RequestError: io broke");
    assert_eq!(invalid.to_string(), "RequestError: bad name");
    assert_eq!(http.to_string(), "RequestError: invalid HTTP method");
    for error in [document, invalid, http] {
        let report = error.report();
        assert_eq!(report.kind, ErrorKind::Request);
        assert!(!report.retryable);
        assert_eq!(report.source_chain.len(), 1, "{error}");
    }
}

/// A relayed failure keeps the provider's reply it was reported with: the
/// preserved response reads back through the error, and the error reports as
/// the relayed report unchanged.
#[test]
fn a_relayed_report_keeps_its_provider_response() {
    let report = ErrorReport::from(&http_error(503));
    let relayed = ProviderError::Relayed(Box::new(report.clone()));
    assert_eq!(
        relayed.provider_response(),
        report.provider_response.as_ref()
    );
    assert_eq!(relayed.provider_response_body(), Some("body"));
    assert_eq!(
        relayed.provider_response_status(),
        Some(StatusCode::SERVICE_UNAVAILABLE)
    );
    assert_eq!(relayed.kind(), ErrorKind::ProviderResponse);
    assert!(relayed.is_retryable());
    assert_eq!(ErrorReport::from(&relayed), report);
}

#[test]
fn every_error_kind_has_its_own_stable_code() {
    let kinds = [
        (ErrorKind::Http, "http"),
        (ErrorKind::Json, "json"),
        (ErrorKind::Url, "url"),
        (ErrorKind::Request, "request"),
        (ErrorKind::Response, "response"),
        (ErrorKind::Truncated, "truncated"),
        (ErrorKind::Provider, "provider"),
        (ErrorKind::ProviderResponse, "provider_response"),
        (ErrorKind::Tool(ToolErrorKind::Timeout), "tool"),
        (ErrorKind::Internal, "internal"),
        (ErrorKind::Cancelled, "cancelled"),
        (ErrorKind::Timeout, "timeout"),
        (ErrorKind::HandlerUnavailable, "handler_unavailable"),
        (ErrorKind::Divergence, "divergence"),
        (ErrorKind::Denied, "denied"),
        (ErrorKind::Other, "other"),
    ];
    for (kind, code) in kinds {
        assert_eq!(kind.code(), code, "{kind:?}");
    }
}

#[test]
fn a_report_carries_its_refusal_and_request_id() {
    let report = ErrorReport::new(ErrorKind::Provider, "declined")
        .refused()
        .with_request_id("req_123");
    assert!(report.refusal);
    assert_eq!(report.request_id.as_deref(), Some("req_123"));
    assert!(!retryable_status(None));
}

#[test]
fn a_url_parse_failure_converts_to_a_url_error() {
    let error = ProviderError::from(url_error());
    assert!(matches!(error, ProviderError::Url(_)));
    assert_eq!(error.kind(), ErrorKind::Url);
}

/// A report's class agrees with its `retryable` by construction: a
/// retryable report is never final, and past a refusal, a cancellation and
/// an overflow only a retryable one is transient. A provider error and its
/// report get the same class.
#[test]
fn a_report_class_agrees_with_its_retry_verdict() {
    let kinds = [ErrorKind::Provider, ErrorKind::Timeout, ErrorKind::Http];
    let codes = [
        None,
        Some("insufficient_quota"),
        Some("overloaded_error"),
        Some("invalid_api_key"),
    ];
    let statuses = [None, Some(401), Some(408), Some(429), Some(500), Some(400)];
    for kind in kinds {
        for code in codes {
            for status in statuses {
                for retryable in [false, true] {
                    let mut report = ErrorReport::new(kind, "x").with_retryable(retryable);
                    report.code = code.map(str::to_owned);
                    report.http_status = status;
                    let class = report.failure_class();
                    let case = format!("{kind:?} {code:?} {status:?} {retryable}");
                    assert_eq!(class.is_transient(), retryable, "{case}: {class}");
                    let auth =
                        (code.is_none() && status == Some(401)) || code == Some("invalid_api_key");
                    if !retryable && auth {
                        assert_eq!(class, FailureClass::Auth, "{case}");
                    }
                }
            }
        }
    }
    let refused = ErrorReport::new(ErrorKind::Provider, "no").refused();
    assert_eq!(refused.failure_class(), FailureClass::Refusal);
    let cancelled = ErrorReport::new(ErrorKind::Cancelled, "stopped");
    assert_eq!(cancelled.failure_class(), FailureClass::Cancelled);
    let overflow = ErrorReport::new(ErrorKind::Provider, "prompt is too long");
    assert_eq!(overflow.failure_class(), FailureClass::ContextOverflow);

    let quota = r#"{"error":{"type":"insufficient_quota"}}"#;
    for (status, body) in [
        (429, quota),
        (429, "slow"),
        (503, "busy"),
        (401, "key"),
        (400, "bad"),
    ] {
        let Ok(status) = StatusCode::from_u16(status) else {
            continue;
        };
        let error = ProviderError::from_http_response(status, body);
        assert_eq!(
            error.report().failure_class(),
            error.failure_class(),
            "{status} {body}"
        );
        assert_eq!(error.is_retryable(), error.failure_class().is_transient());
    }
    let auth = ProviderError::InvalidAuthentication(ProviderResponseError::new(
        StatusCode::FORBIDDEN,
        "no",
    ));
    assert_eq!(auth.failure_class(), FailureClass::Auth);
    assert_eq!(auth.report().failure_class(), FailureClass::Auth);
    assert_eq!(
        ProviderError::Truncated.failure_class(),
        FailureClass::Transport
    );
    let stalled = ProviderError::Stalled(std::time::Duration::from_secs(1));
    assert_eq!(stalled.failure_class(), FailureClass::Timeout);
}

/// A provider error and its report name the same class and retry verdict
/// for the replies whose report once read a different one: an overflow in
/// words, a status nested in an envelope, rejected credentials or an
/// expired cache whatever the status, a final envelope code beside a
/// transient transport code, and rejected credentials beside a 503.
#[test]
fn a_provider_error_and_its_report_agree_on_the_class() {
    let status = |code: u16| StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST);
    let quota = r#"{"error":{"code":"insufficient_quota","message":"x"}}"#;
    let cases = [
        (
            ProviderError::from_http_response(
                status(400),
                r#"{"error":{"type":"invalid_request_error","message":"prompt is too long"}}"#,
            ),
            FailureClass::ContextOverflow,
        ),
        (
            ProviderError::from_provider_body(r#"{"type":"error","code":503,"message":"x"}"#),
            FailureClass::Overloaded,
        ),
        (
            ProviderError::from_http_response(
                status(200),
                r#"{"error":{"code":401,"message":"x"}}"#,
            ),
            FailureClass::Auth,
        ),
        (
            ProviderError::CacheExpired {
                name: "cachedContents/a".to_owned(),
                response: ProviderResponseError::new(status(403), "gone"),
            },
            FailureClass::Final,
        ),
        (
            ProviderError::InvalidAuthentication(ProviderResponseError::new(status(400), "no")),
            FailureClass::Auth,
        ),
        (
            ProviderError::ProviderResponse(
                ProviderResponseError::new(status(429), quota)
                    .with_code(Some("server_error".to_owned())),
            ),
            FailureClass::Final,
        ),
        (
            ProviderError::from_http_response(
                status(503),
                r#"{"error":{"type":"authentication_error","message":"x"}}"#,
            ),
            FailureClass::Overloaded,
        ),
        (
            MockError::provider("prompt is too long").into(),
            FailureClass::ContextOverflow,
        ),
        (
            ResponseFault::Malformed.because("prompt is too long"),
            FailureClass::ContextOverflow,
        ),
        (
            ProviderError::from_provider_body(r#"{"type":"error","code":413,"message":"x"}"#),
            FailureClass::ContextOverflow,
        ),
        (
            ProviderError::ProviderResponse(
                ProviderResponseError::new(
                    status(429),
                    r#"{"error":{"code":"context_length_exceeded","message":"rate limit"}}"#,
                )
                .with_code(Some("server_error".to_owned())),
            ),
            FailureClass::ContextOverflow,
        ),
        (
            ProviderError::ProviderResponse(
                ProviderResponseError::new(status(400), quota)
                    .with_code(Some("authentication_error".to_owned())),
            ),
            FailureClass::Final,
        ),
        (
            ProviderError::InvalidAuthentication(
                ProviderResponseError::new(status(413), "payload too large").with_refusal(true),
            ),
            FailureClass::Auth,
        ),
        (
            ProviderError::CacheExpired {
                name: "cachedContents/a".to_owned(),
                response: ProviderResponseError::new(status(413), "payload too large")
                    .with_refusal(true),
            },
            FailureClass::Final,
        ),
    ];
    for (error, class) in cases {
        let report = error.report();
        assert_eq!(error.failure_class(), class, "{error}");
        assert_eq!(report.failure_class(), class, "{error}");
        assert_eq!(
            report.is_context_overflow(),
            class == FailureClass::ContextOverflow,
            "{error}"
        );
        assert_eq!(error.is_retryable(), class.is_transient(), "{error}");
        assert_eq!(report.retryable, class.is_transient(), "{error}");
    }
}

#[test]
fn auth_stamp_distinguishes_a_matching_reply_code_from_an_override() {
    let reply = ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, "prompt too long")
        .with_code(Some("authentication_error".to_owned()));
    let report = ProviderError::InvalidAuthentication(reply.clone()).report();
    assert_eq!(report.code.as_deref(), Some("invalid_api_key"));
    assert_eq!(report.failure_class(), FailureClass::Auth);
    assert_eq!(report.provider_response.as_ref(), Some(&reply));
}

/// A refused 413 is a refusal, not an overflow to compact, and the
/// overflow code is read in any case.
#[test]
fn a_refusal_is_never_an_overflow_and_the_overflow_code_ignores_case() {
    let refused = ErrorReport::new(ErrorKind::Provider, "no")
        .with_http_status(413)
        .refused();
    assert!(!refused.is_context_overflow());
    assert_eq!(refused.failure_class(), FailureClass::Refusal);
    let shouted = ErrorReport::new(ErrorKind::Provider, "x").with_code("CONTEXT_LENGTH_EXCEEDED");
    assert!(shouted.is_context_overflow());
}

/// A store's 429 that names a spent quota is final, and a 200 error envelope
/// naming 503 stays retryable `Overloaded`, matching `ProviderResponseError`.
#[test]
fn a_vector_store_quota_reply_is_not_retried() {
    let body = r#"{"error":{"code":"insufficient_quota","message":"x"}}"#;
    let error = VectorStoreError::ExternalAPIError(StatusCode::TOO_MANY_REQUESTS, body.to_owned());
    let report = ErrorReport::from(&error);
    assert!(!report.retryable);
    assert_eq!(report.failure_class(), FailureClass::Final);

    let overloaded = VectorStoreError::ExternalAPIError(
        StatusCode::OK,
        r#"{"error":{"code":503,"message":"x"}}"#.to_owned(),
    );
    let report = ErrorReport::from(&overloaded);
    assert!(report.retryable);
    assert_eq!(report.failure_class(), FailureClass::Overloaded);
}

/// Provider replies rejecting an unknown, retired, or malformed model id
/// classify as `FailureClass::ModelUnavailable` on both `ProviderError` and
/// `ErrorReport`, while expired caches (404) and ordinary 400 request errors
/// remain `FailureClass::Final`.
#[test]
fn model_unavailable_classification_agrees_across_providers_and_reports() {
    let cases = [
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                r#"{"error":{"code":404,"message":"models/gemini-4-neon is not found for API version v1beta","status":"NOT_FOUND"}}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"error":{"code":400,"message":"models/text-embedding-004 is not supported for generateContent","status":"INVALID_ARGUMENT"}}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                r#"{"error":{"message":"The model `bad` does not exist","code":"model_not_found"}}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                r#"{"type":"error","error":{"type":"not_found_error","message":"model: claude-nope"}}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"message":"The provided model identifier is invalid."}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::request("model identifier is invalid: `gemini-4-neon `"),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"error":{"code":400,"message":"models/gemini-2.5-flash is not supported for batchEmbedContents","status":"INVALID_ARGUMENT"}}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"invalid model","code":"invalid_model"}}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::GONE,
                r#"{"error":{"message":"The model gpt-3.5-turbo-0301 has been deprecated"}}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"Publisher Model `projects/p/locations/us-central1/publishers/google/models/gemini-4-neon` was not found or your project does not have access to it."}}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"message":"Invocation of model ID anthropic.claude-x with on-demand throughput isn't supported."}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::FORBIDDEN,
                r#"{"message":"You don't have access to the model with the specified model ID."}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                r#"{"code":"ResourceNotFoundException","message":"Could not resolve the foundation model"}"#,
            ),
            FailureClass::ModelUnavailable,
        ),
        (
            ProviderError::request("invalid Vertex AI model identifier"),
            FailureClass::ModelUnavailable,
        ),
        // Feature/capability 400s mentioning "model" must stay Final.
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"Tool calling is not supported for this model"}}"#,
            ),
            FailureClass::Final,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"'reasoning_effort' is not supported for this model"}}"#,
            ),
            FailureClass::Final,
        ),
        // Non-model 404s must remain Final (never falsely trigger model fallback).
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                r#"{"error":{"message":"Previous response with id 'resp_123' not found.","code":"not_found"}}"#,
            ),
            FailureClass::Final,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                r#"{"type":"error","error":{"type":"not_found_error","message":"file_123 not found"}}"#,
            ),
            FailureClass::Final,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                r#"{"error":{"code":404,"status":"NOT_FOUND","message":"Interaction 'int_123' not found"}}"#,
            ),
            FailureClass::Final,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                "<html><head><title>404 Not Found</title></head></html>",
            ),
            FailureClass::Final,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::NOT_FOUND,
                r#"{"code":"ResourceNotFoundException","message":"Guardrail not found"}"#,
            ),
            FailureClass::Final,
        ),
        (
            ProviderError::CacheExpired {
                name: "cachedContents/abc".to_owned(),
                response: ProviderResponseError::new(
                    StatusCode::NOT_FOUND,
                    r#"{"error":{"code":404,"status":"NOT_FOUND","message":"gone"}}"#,
                ),
            },
            FailureClass::Final,
        ),
        (
            ProviderError::from_http_response(
                StatusCode::BAD_REQUEST,
                r#"{"error":{"type":"invalid_request_error","message":"invalid tool schema"}}"#,
            ),
            FailureClass::Final,
        ),
    ];
    for (error, expected) in cases {
        let report = error.report();
        assert_eq!(error.failure_class(), expected, "{error}");
        assert_eq!(report.failure_class(), expected, "{error}");
        assert_eq!(
            report.is_model_unavailable(),
            expected == FailureClass::ModelUnavailable,
            "{error}"
        );
        assert!(!error.is_retryable(), "{error}");
        assert!(!report.retryable, "{error}");
    }
}

#[test]
fn operational_error_projects_provider_http_and_legacy_relays_without_content() {
    use std::error::Error as _;

    fn assert_clean(summary: OperationalError, forbidden: &[&str]) {
        let display = summary.to_string();
        let debug = format!("{summary:?}");
        let json = serde_json::to_string(&summary).expect("serialize operational summary");
        assert!(summary.source().is_none());
        for needle in forbidden {
            assert!(
                !display.contains(needle),
                "display leaked {needle}: {display}"
            );
            assert!(!debug.contains(needle), "debug leaked {needle}: {debug}");
            assert!(!json.contains(needle), "json leaked {needle}: {json}");
        }
    }

    let make_provider = |marker: &str, code: &str| {
        let body = serde_json::json!({"error": {"code": code, "message": marker}}).to_string();
        let mut response = ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, body)
            .with_provider_request_id(Some(marker.to_owned()));
        response.route = Some(format!("openai /v1/{marker}").into_boxed_str());
        ProviderError::ProviderResponse(response)
    };

    let quota_left = make_provider("SYNTH_LEFT", "insufficient_quota");
    let quota_right = make_provider("SYNTH_RIGHT", "insufficient_quota");
    let rate_limit = make_provider("SYNTH_LEFT", "rate_limit_exceeded");
    assert!(!quota_left.to_string().contains("SYNTH_LEFT"));
    assert_eq!(quota_left.provider_request_id(), Some("SYNTH_LEFT"));
    assert!(
        quota_left
            .provider_response_body()
            .is_some_and(|body| body.contains("SYNTH_LEFT"))
    );

    let op_left = OperationalError::from(&quota_left);
    let op_right = OperationalError::from(&quota_right);
    let op_rate = OperationalError::from(&rate_limit);
    assert_clean(op_left, &["SYNTH_LEFT", "insufficient_quota"]);
    assert_clean(op_right, &["SYNTH_RIGHT", "insufficient_quota"]);
    assert_clean(op_rate, &["SYNTH_LEFT", "rate_limit_exceeded"]);
    assert_eq!(op_left, op_right);
    assert_ne!(op_left, op_rate);
    assert_eq!(
        op_left,
        OperationalError {
            kind: ErrorKind::ProviderResponse,
            class: FailureClass::Final,
            http_status: Some(429),
        }
    );
    assert_eq!(op_rate.class, FailureClass::RateLimited);
    assert_eq!(op_left, OperationalError::from(&quota_left.report()));

    let mut headers = http::HeaderMap::new();
    headers.insert(
        "x-secret-trace",
        http::HeaderValue::from_static("SYNTH_HDR"),
    );
    let http_quota = H::InvalidStatusCodeWithDetails {
        status: StatusCode::TOO_MANY_REQUESTS,
        body: serde_json::json!({"error": {"code": "insufficient_quota", "message": "SYNTH_HTTP"}})
            .to_string(),
        headers,
    };
    assert!(!http_quota.to_string().contains("SYNTH_HTTP"));
    let op_http = OperationalError::from(&http_quota);
    assert_clean(op_http, &["SYNTH_HTTP", "SYNTH_HDR", "insufficient_quota"]);
    assert_eq!(op_http, op_left);
    assert_eq!(
        OperationalError::from(&H::transient("SYNTH_CONN")),
        OperationalError {
            kind: ErrorKind::Http,
            class: FailureClass::Transport,
            http_status: None,
        }
    );

    let mut legacy = make_provider("SYNTH_LEGACY", "SYNTH_ARBITRARY_CODE").report();
    legacy.message = "SYNTH_LEGACY message".to_owned();
    legacy.source_chain.push("SYNTH_LEGACY source".to_owned());
    let relayed = ProviderError::Relayed(Box::new(legacy.clone()));
    assert!(!relayed.to_string().contains("SYNTH_LEGACY"));
    let op_relayed = OperationalError::from(&relayed);
    assert_clean(op_relayed, &["SYNTH_LEGACY", "SYNTH_ARBITRARY_CODE"]);
    assert_eq!(op_relayed, OperationalError::from(&legacy));
    assert_eq!(op_relayed.class.is_transient(), legacy.is_retryable());

    let legacy_status_only = ErrorReport::new(ErrorKind::ProviderResponse, "SYNTH_OLD_MSG")
        .with_http_status(429)
        .with_code("insufficient_quota")
        .with_request_id("SYNTH_OLD_ID");
    let op_old = OperationalError::from(&ProviderError::Relayed(Box::new(legacy_status_only)));
    assert_clean(
        op_old,
        &["SYNTH_OLD_MSG", "SYNTH_OLD_ID", "insufficient_quota"],
    );
    assert_eq!(op_old, op_left);
}

#[test]
fn envelope_facts_tool_feedback_does_not_replay_legacy_report_prose() {
    for refused in [false, true] {
        let mut report = ErrorReport::new(ErrorKind::ProviderResponse, "SYNTH_LEGACY_BODY")
            .with_http_status(429)
            .with_code("insufficient_quota");
        report.refusal = refused;
        let tool = ToolExecutionError::from(report.clone());
        #[cfg(not(target_family = "wasm"))]
        assert_eq!(tool.downcast_ref::<ErrorReport>(), Some(&report));
        assert_eq!(tool.is_refusal(), refused);
        assert_eq!(tool.code(), report.code.as_deref());
        assert_eq!(tool.message(), report.to_string());
        assert_eq!(tool.model_feedback(), Some(tool.message()));
        assert!(!tool.to_string().contains("SYNTH_LEGACY_BODY"));
    }
}
