use super::ProviderResponseError;
use crate::error::FailureClass;
use http::StatusCode;

#[test]
fn scrubbed_wait_fits_the_reply_and_cannot_wrap() {
    use std::time::{Duration, UNIX_EPOCH};

    use super::RetryAfter;
    use crate::driver::{LONGEST_TIMER, RetryPolicy};

    let fields = size_of::<Option<http::HeaderMap>>() + 4 * size_of::<String>();
    assert!(size_of::<ProviderResponseError>() <= fields + 8);
    let policy = RetryPolicy::new(1);
    for millis in [0, 1, 255, 256, 0xff_ff_fd, 0xff_ff_fe, u64::MAX] {
        let whole = Duration::from_millis(millis);
        for wait in [whole, whole.saturating_sub(Duration::from_nanos(1))] {
            let mut reply = ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, "busy");
            reply.retry_after_hint = Some(Box::new(RetryAfter::Delay(wait)));
            let report = crate::ProviderError::ProviderResponse(reply.scrubbed()).report();
            assert_eq!(report.retry_after(UNIX_EPOCH), Some(wait));
            assert_eq!(
                policy.delay_for_report(&report, 0, UNIX_EPOCH),
                wait.min(LONGEST_TIMER)
            );
        }
    }
}

/// The one funnel preserves a provider's status and body across every route:
/// a non-success HTTP response, a 2xx provider error envelope, a non-HTTP
/// (gRPC/SDK) transport, and a transport that reported the reply as an error.
#[test]
fn funnel_preserves_status_and_body() {
    use crate::error::ProviderError;
    let body = r#"{"error":{"message":"boom"}}"#;

    // Non-success status -> ProviderResponse, with status + body recoverable.
    let err = ProviderError::from_http_response(StatusCode::SERVICE_UNAVAILABLE, body);
    assert!(
        matches!(err, ProviderError::ProviderResponse(_)),
        "a provider's reply is a ProviderResponse",
    );
    assert_eq!(
        err.provider_response_status(),
        Some(StatusCode::SERVICE_UNAVAILABLE),
        "non-success status not preserved",
    );
    assert_eq!(
        err.provider_response_body(),
        Some(body),
        "non-success body not preserved",
    );
    assert_eq!(
        err.provider_response_json()
            .expect("valid json")
            .expect("present json")["error"]["message"],
        "boom",
    );
    assert_eq!(err.provider_request_id(), None);

    // A provider error envelope returned with a 2xx status -> ProviderResponse,
    // preserving the (success) status so callers can still see it.
    let err = ProviderError::from_http_response(StatusCode::OK, body);
    assert_eq!(
        err.provider_response_status(),
        Some(StatusCode::OK),
        "2xx envelope status not preserved",
    );
    assert_eq!(err.provider_response_body(), Some(body));

    // No HTTP status available (gRPC/SDK) -> ProviderResponse with status None.
    let err = ProviderError::from_provider_body(body);
    assert_eq!(
        err.provider_response_status(),
        None,
        "status should be None for provider body",
    );
    assert_eq!(err.provider_response_body(), Some(body));

    // Empty-body asymmetry: the body is `Some("")` but JSON parses to `Ok(None)`.
    let err = ProviderError::from_provider_body("");
    assert_eq!(err.provider_response_body(), Some(""));
    assert!(err.provider_response_json().expect("ok").is_none());
    // A plain-text body is kept, and reading it as JSON fails.
    let err = ProviderError::from_provider_body("not json");
    assert_eq!(err.provider_response_body(), Some("not json"));
    assert!(err.provider_response_json().is_err());
    // A rig diagnostic is not a provider's reply.
    let err = ProviderError::from(crate::test_utils::MockError::provider(
        "internal diagnostic",
    ));
    assert_eq!(err.provider_response_body(), None);
    assert_eq!(err.provider_response_status(), None);
    assert_eq!(err.provider_response_json().expect("no body"), None);

    // A transport that reported the reply as an error routes through the
    // same funnel: status, body and headers -> ProviderResponse; no
    // response at all stays a transport error, with no status.
    let err = ProviderError::from_transport_error(
        crate::http_client::Error::InvalidStatusCodeWithDetails {
            status: StatusCode::TOO_MANY_REQUESTS,
            body: body.to_string(),
            headers: retry_after_headers(),
        },
    );
    assert!(matches!(err, ProviderError::ProviderResponse(_)));
    assert_eq!(err.provider_response_body(), Some(body));
    assert_eq!(
        err.provider_response_headers()
            .and_then(|headers| headers.get(http::header::RETRY_AFTER))
            .and_then(|value| value.to_str().ok()),
        Some("20"),
    );
    let err = ProviderError::from_transport_error(crate::http_client::Error::StreamEnded);
    assert!(matches!(err, ProviderError::Http(_)));
    assert_eq!(err.provider_response_status(), None);
    // The `?` conversion is the same route.
    let err: ProviderError = crate::http_client::Error::non_success_with_details(
        StatusCode::NOT_FOUND,
        http::HeaderMap::new(),
        body.to_string(),
    )
    .into();
    assert!(matches!(err, ProviderError::ProviderResponse(_)));

    // Headers are only present when a capture path
    // preserved them. The status+body funnels never have any...
    for err in [
        ProviderError::from_http_response(StatusCode::TOO_MANY_REQUESTS, body),
        ProviderError::from_http_response(StatusCode::OK, body),
        ProviderError::from_provider_body(body),
        ProviderError::from_http_response(StatusCode::TOO_MANY_REQUESTS, body)
            .with_provider_request_id(Some("req_abc".to_string())),
    ] {
        assert!(
            err.provider_response_headers().is_none(),
            "a funnel cannot invent headers",
        );
        // ...and attaching `None` must not disturb the error.
        let untouched = err.with_response_headers(None);
        assert!(untouched.provider_response_headers().is_none());
        assert_eq!(untouched.provider_response_body(), Some(body));
    }

    // ...but a preserved response carries headers once attached, so
    // `Retry-After` stays readable on a 429 whether or not the provider
    // reported a request id.
    let without_id = ProviderError::from_http_response(StatusCode::TOO_MANY_REQUESTS, body)
        .with_response_headers(Some(retry_after_headers()));
    let with_id = ProviderError::from_http_response(StatusCode::TOO_MANY_REQUESTS, body)
        .with_provider_request_id(Some("req_abc".to_string()))
        .with_response_headers(Some(retry_after_headers()));

    for (label, err) in [("without id", without_id), ("with id", with_id)] {
        assert_eq!(
            err.provider_response_headers()
                .and_then(|headers| headers.get(http::header::RETRY_AFTER))
                .and_then(|value| value.to_str().ok()),
            Some("20"),
            "{label}: captured Retry-After not surfaced",
        );
        // Attaching headers must not disturb the status or body the
        // funnel already preserved.
        assert_eq!(
            err.provider_response_status(),
            Some(StatusCode::TOO_MANY_REQUESTS),
            "{label}: status lost when headers were attached",
        );
        assert_eq!(
            err.provider_response_body(),
            Some(body),
            "{label}: body lost when headers were attached",
        );
    }
}

/// A 429's rate-limit metadata, as a provider would send it.
fn retry_after_headers() -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        http::header::RETRY_AFTER,
        http::HeaderValue::from_static("20"),
    );
    headers.insert("x-ratelimit-remaining", http::HeaderValue::from_static("0"));
    headers
}

/// The transport id stamps onto the preserved response, so
/// status, body and id all stay recoverable without logging the id.
#[test]
fn stamping_a_request_id_keeps_status_body_and_id_private() {
    let error = crate::error::ProviderError::from_http_response(
        StatusCode::NOT_FOUND,
        r#"{"error":"nope"}"#,
    )
    .with_provider_request_id(Some("req_abc".to_string()));
    assert!(matches!(
        error,
        crate::error::ProviderError::ProviderResponse(_)
    ));
    assert_eq!(
        error.provider_response_status(),
        Some(StatusCode::NOT_FOUND)
    );
    assert_eq!(error.provider_response_body(), Some(r#"{"error":"nope"}"#));
    assert_eq!(error.provider_request_id(), Some("req_abc"));
    assert!(
        !error.to_string().contains("req_abc"),
        "request id in display: {error}"
    );
}

/// A missing id is `None`, never a secondary failure, and leaves the
/// message unchanged; an empty header value is a missing id.
#[test]
fn an_absent_id_leaves_the_message_unchanged() {
    for id in [None, Some(String::new())] {
        let error = crate::error::ProviderError::from_http_response(StatusCode::BAD_REQUEST, "bad")
            .with_provider_request_id(id);
        assert_eq!(error.provider_request_id(), None);
        assert!(!error.to_string().contains("request id"));
    }
}

/// First capture wins: the site that saw the response is the authority on
/// its id, and a later stamp only fills a gap. Variants with no slot
/// absorb the call unchanged.
#[test]
fn stamping_never_overwrites_an_earlier_id_and_is_a_no_op_without_a_slot() {
    let error = crate::error::ProviderError::from_http_response(StatusCode::BAD_REQUEST, "bad")
        .with_provider_request_id(Some("first".to_string()))
        .with_provider_request_id(Some("second".to_string()));
    assert_eq!(error.provider_request_id(), Some("first"));

    let error =
        crate::error::ProviderError::from(crate::test_utils::MockError::provider("rig diagnostic"))
            .with_provider_request_id(Some("req_abc".to_string()));
    assert!(matches!(error, crate::error::ProviderError::Provider(_)));
    assert_eq!(error.provider_request_id(), None);
}

/// The two pieces of transport metadata are captured
/// on the same path and must not evict each other.
#[test]
fn request_id_and_headers_coexist_on_one_error() {
    let error = crate::error::ProviderError::from_http_response(
        StatusCode::TOO_MANY_REQUESTS,
        r#"{"error":"slow down"}"#,
    )
    .with_provider_request_id(Some("req_abc".to_string()))
    .with_response_headers(Some(retry_after_headers()));

    assert_eq!(error.provider_request_id(), Some("req_abc"));
    assert_eq!(
        error
            .provider_response_headers()
            .and_then(|headers| headers.get("x-ratelimit-remaining"))
            .and_then(|value| value.to_str().ok()),
        Some("0"),
    );
}

/// First capture wins on headers too: the site that saw the response is the
/// authority, and a later attach only fills a gap. Without this, a wrapper
/// that re-attaches would silently replace the real response's headers.
#[test]
fn attaching_headers_never_overwrites_an_earlier_capture() {
    let mut later = http::HeaderMap::new();
    later.insert(http::header::RETRY_AFTER, "999".parse().expect("value"));

    for build in [
        crate::error::ProviderError::from_http_response,
        |status, body| {
            crate::error::ProviderError::from_http_response(status, body)
                .with_provider_request_id(Some("req_abc".to_string()))
        },
    ] {
        let error = build(StatusCode::TOO_MANY_REQUESTS, "slow down")
            .with_response_headers(Some(retry_after_headers()))
            .with_response_headers(Some(later.clone()));

        assert_eq!(
            error
                .provider_response_headers()
                .and_then(|headers| headers.get(http::header::RETRY_AFTER))
                .and_then(|value| value.to_str().ok()),
            Some("20"),
            "the first capture must win",
        );
    }
}

/// Variants with no slot for a response absorb the call unchanged, so a
/// capture site can attach unconditionally. A response-less transport error
/// has no response to annotate either.
#[test]
fn attaching_headers_to_a_slotless_variant_is_a_no_op() {
    let error =
        crate::error::ProviderError::from(crate::test_utils::MockError::provider("rig diagnostic"))
            .with_response_headers(Some(retry_after_headers()));
    assert!(matches!(error, crate::error::ProviderError::Provider(_)));
    assert!(error.provider_response_headers().is_none());
    assert_eq!(error.to_string(), "ProviderError: rig diagnostic");

    let error = crate::error::ProviderError::Http(crate::http_client::Error::StreamEnded.into())
        .with_response_headers(Some(retry_after_headers()));
    assert!(matches!(
        error,
        crate::error::ProviderError::Http(ref error)
            if matches!(**error, crate::http_client::Error::StreamEnded)
    ));
    assert!(error.provider_response_headers().is_none());
}

/// Display goldens: error strings are what
/// callers grep and alert on — message churn must be a reviewed diff.
#[test]
fn display_goldens_for_error_shapes() {
    let with_id = crate::error::ProviderError::from_http_response(
        StatusCode::NOT_FOUND,
        r#"{"error":"nope"}"#,
    )
    .with_provider_request_id(Some("req_abc".to_string()));
    assert_eq!(with_id.to_string(), "provider_response (final) [HTTP 404]");

    let without_id = crate::error::ProviderError::from_http_response(
        StatusCode::NOT_FOUND,
        r#"{"error":"nope"}"#,
    );
    assert_eq!(
        without_id.to_string(),
        "provider_response (final) [HTTP 404]"
    );

    // A response-less transport failure is a transport error, and says so.
    let dropped =
        crate::error::ProviderError::from_transport_error(crate::http_client::Error::StreamEnded);
    assert_eq!(dropped.to_string(), "HttpError: Stream ended");

    // The transport's own rejection text names only the status.
    let details = crate::http_client::Error::InvalidStatusCodeWithDetails {
        status: StatusCode::NOT_FOUND,
        body: "x".to_string(),
        headers: http::HeaderMap::new(),
    };
    assert_eq!(details.to_string(), "Invalid status code 404 Not Found");

    // Capturing headers must never change the text a caller logs.
    for build in [
        crate::error::ProviderError::from_http_response,
        |status, body| {
            crate::error::ProviderError::from_http_response(status, body)
                .with_provider_request_id(Some("req_abc".to_string()))
        },
    ] {
        let bare = build(StatusCode::TOO_MANY_REQUESTS, r#"{"error":"slow down"}"#);
        let bare_text = bare.to_string();
        let with_headers = build(StatusCode::TOO_MANY_REQUESTS, r#"{"error":"slow down"}"#)
            .with_response_headers(Some(retry_after_headers()));
        assert_eq!(with_headers.to_string(), bare_text);
    }
}

/// The wire carries the error's identity — status, body, request id — and
/// not the response's headers: those are the transport's (`date`, the
/// rate-limit counters) and differ on every response to one request, so a
/// record that carried them was never the same twice. A decoded error has
/// `headers: None`: not captured, which is what a replayed error is.
#[test]
fn provider_response_error_round_trips_its_identity_and_not_its_headers() {
    use super::ProviderResponseError;
    let mut headers = http::HeaderMap::new();
    headers.append("retry-after", http::HeaderValue::from_static("7"));
    headers.append(
        "date",
        http::HeaderValue::from_static("Thu, 03 Sep 2026 21:39:09 GMT"),
    );
    let error = ProviderResponseError::new(http::StatusCode::TOO_MANY_REQUESTS, "slow")
        .with_provider_request_id(Some("req-1".into()))
        .with_headers(Some(headers));
    let json = serde_json::to_string(&error).unwrap();
    assert!(!json.contains("headers"), "{json}");
    let back: ProviderResponseError = serde_json::from_str(&json).unwrap();
    assert_eq!(back, error.clone().with_headers(None));
    assert!(
        back.headers.is_none(),
        "a decoded error captured no headers"
    );
    // A wire that names headers is another format, refused.
    assert!(
        serde_json::from_str::<ProviderResponseError>(
            r#"{"status":429,"body":"slow","provider_request_id":null,"headers":[]}"#
        )
        .is_err()
    );

    let bare = ProviderResponseError::without_status("gone");
    let back: ProviderResponseError =
        serde_json::from_str(&serde_json::to_string(&bare).unwrap()).unwrap();
    assert_eq!(back, bare);

    let bad = r#"{"status":99,"body":"","provider_request_id":null,"headers":null}"#;
    assert!(serde_json::from_str::<ProviderResponseError>(bad).is_err());
    assert!(serde_json::from_str::<ProviderResponseError>(r#"{"status":99,"body":""}"#).is_err());
    assert!(
        serde_json::from_str::<ProviderResponseError>(
            r#"{"body":"gone","route":"openai /models"}"#
        )
        .is_err()
    );
    assert_eq!(
        serde_json::from_str::<ProviderResponseError>(r#"{"body":"gone"}"#).unwrap(),
        bare
    );
}

/// A provider error that arrives with no HTTP status (an error frame inside
/// a stream, a gRPC reply) is still retried when the provider's own code
/// says the condition is transient. A known code outranks the `transient`
/// hint.
#[test]
fn a_body_borne_transient_code_is_retryable_without_a_status() {
    let overloaded = ProviderResponseError::without_status(
        r#"{"error":{"type":"overloaded_error","message":"Overloaded"}}"#,
    );
    assert_eq!(
        overloaded.machine_code().as_deref(),
        Some("overloaded_error")
    );
    assert!(overloaded.is_retryable());

    let throttled = ProviderResponseError::without_status(
        r#"{"error":{"type":"rate_limit_error","message":"slow down"}}"#,
    );
    assert!(throttled.is_retryable());

    let grpc = ProviderResponseError::without_status(
        r#"{"error":{"status":"UNAVAILABLE","message":"backend unavailable"}}"#,
    );
    assert!(grpc.is_retryable(), "the same condition, spelled by gRPC");

    // A spent quota is not transient: the same call gets the same answer.
    let quota = ProviderResponseError::without_status(
        r#"{"error":{"type":"insufficient_quota","message":"billing"}}"#,
    );
    assert!(!quota.is_retryable());

    // A code the table does not know decides nothing.
    let unknown = ProviderResponseError::without_status(
        r#"{"error":{"type":"invalid_request_error","message":"bad"}}"#,
    );
    assert!(!unknown.is_retryable());

    // The provider's own code outranks a decoder's hint.
    let hinted = ProviderResponseError::without_status(
        r#"{"error":{"type":"overloaded_error","message":"Overloaded"}}"#,
    )
    .with_transient(Some(false));
    assert!(hinted.is_retryable());

    // A refusal is never retried, whatever the code says.
    let refusal = ProviderResponseError::without_status(
        r#"{"error":{"type":"server_error","message":"blocked"}}"#,
    )
    .with_refusal(true);
    assert!(!refusal.is_retryable());
}

#[test]
fn nested_server_error_strings_classify_without_supplying_a_status() {
    for (code, class) in [
        ("500", FailureClass::Overloaded),
        ("503", FailureClass::Overloaded),
        ("504", FailureClass::Timeout),
    ] {
        let body = format!(r#"{{"error":{{"type":"internal_server_error","code":"{code}"}}}}"#);
        let reply = ProviderResponseError::from_body(body);
        assert_eq!(reply.failure_class(), class);
        assert_eq!(reply.status, None);
        assert_eq!(reply.machine_code().as_deref(), Some(code));
        let rejected = reply.with_status(Some(StatusCode::UNAUTHORIZED));
        assert_eq!(rejected.failure_class(), FailureClass::Auth);
    }

    for body in [
        r#"{"type":"internal_server_error","code":"503","message":"busy"}"#,
        r#"{"error":{"type":"invalid_request_error","code":"503"}}"#,
        r#"{"error":{"type":"internal_server_error","code":"429"}}"#,
        r#"{"error":{"type":"internal_server_error","code":"0503"}}"#,
        r#"{"error":{"type":"internal_server_error","code":"5xx"}}"#,
        r#"{"error":{"type":"internal_server_error","code":"503","status":"UNAUTHENTICATED"}}"#,
        r#"{"error":{"type":"internal_server_error","code":"503","status":"403"}}"#,
        r#"{"error":{"type":"internal_server_error","code":"503","status":"insufficient_quota"}}"#,
    ] {
        let reply = ProviderResponseError::from_body(body);
        assert_eq!(reply.failure_class(), FailureClass::Final, "{body}");
        assert_eq!(reply.status, None, "{body}");
    }
}

/// Every place a provider puts its error, as [`ProviderResponseError::from_body`]
/// reads it: (body, machine code, status, retryable).
#[test]
fn the_envelope_locator_reads_every_shape_once() {
    let cases: &[(&str, Option<&str>, Option<u16>, bool)] = &[
        // (a) Responses `response.failed`: the error nests in the response.
        (
            r#"{"type":"response.failed","response":{"error":{"code":"server_error","message":"x"}}}"#,
            Some("server_error"),
            None,
            true,
        ),
        (
            r#"{"type":"response.failed","response":{"error":{"code":"invalid_prompt","message":"x"}}}"#,
            Some("invalid_prompt"),
            None,
            false,
        ),
        // (b) A top-level `error` object: Anthropic, Chat-compatible, Gemini.
        (
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            Some("overloaded_error"),
            None,
            true,
        ),
        (
            r#"{"error":{"code":"rate_limit_exceeded","type":"requests"}}"#,
            Some("rate_limit_exceeded"),
            None,
            true,
        ),
        // A name says more than a number; the number is the status.
        (
            r#"{"error":{"code":503,"status":"UNAVAILABLE","message":"x"}}"#,
            Some("UNAVAILABLE"),
            Some(503),
            true,
        ),
        (
            r#"{"error":{"code":500,"status":"INTERNAL","message":"x"}}"#,
            Some("INTERNAL"),
            Some(500),
            true,
        ),
        (r#"{"error":{"code":429}}"#, Some("429"), Some(429), true),
        (r#"{"error":{"code":400}}"#, Some("400"), Some(400), false),
        // A numeric string is a name the table does not know, not a status.
        (r#"{"error":{"code":"503"}}"#, Some("503"), None, false),
        // A number outside 400..=599 is neither a status nor a verdict.
        (r#"{"error":{"code":14}}"#, Some("14"), None, false),
        (r#"{"error":{"code":200}}"#, Some("200"), None, false),
        // An `error` string is a message with no code.
        (r#"{"error":"model failed to load"}"#, None, None, false),
        // (c) The document is itself the error event: its code is `code`
        // alone (`type` is the event tag), and it names no status.
        (
            r#"{"type":"error","code":"server_error","message":"x"}"#,
            Some("server_error"),
            None,
            true,
        ),
        (
            r#"{"type":"error","code":503,"message":"x"}"#,
            Some("503"),
            None,
            true,
        ),
        (r#"{"type":"error","message":"x"}"#, None, None, false),
        // No envelope at all.
        (r#"{"error":null}"#, None, None, false),
        (r#"{"error":{}}"#, None, None, false),
        (r#"{"error":""}"#, None, None, false),
        (
            r#"{"type":"response.failed","response":{"error":null}}"#,
            None,
            None,
            false,
        ),
        ("plain text", None, None, false),
        ("", None, None, false),
    ];
    for (body, code, status, retryable) in cases {
        let reply = ProviderResponseError::from_body(*body);
        assert_eq!(reply.machine_code().as_deref(), *code, "{body}");
        assert_eq!(reply.status.map(|s| s.as_u16()), *status, "{body}");
        assert_eq!(reply.is_retryable(), *retryable, "{body}");
        let report = crate::error::ProviderError::from_provider_body(*body).report();
        assert_eq!(report.http_status, *status, "{body}");
        assert_eq!(report.retryable, *retryable, "{body}");
        assert_eq!(report.code.as_deref(), *code, "{body}");
    }
}

/// The table: every transport's spelling of a transient condition retries,
/// a spent quota and gRPC `INTERNAL` do not, and names match whatever their
/// case.
#[test]
fn the_code_table_decides_known_codes_in_any_case() {
    for (code, retryable) in [
        ("UNAVAILABLE", true),
        ("RESOURCE_EXHAUSTED", true),
        ("DEADLINE_EXCEEDED", true),
        ("ABORTED", true),
        ("INTERNAL", false),
        ("ThrottlingException", true),
        ("ModelStreamErrorException", true),
        ("ValidationException", false),
        ("insufficient_quota", false),
        ("Insufficient_Quota", false),
        ("server_is_overloaded", true),
        ("slow_down", true),
    ] {
        let reply = ProviderResponseError::without_status("opaque transport text")
            .with_code(Some(code.to_owned()));
        assert_eq!(reply.is_retryable(), retryable, "{code}");
    }
}

/// Precedence: refusal > final code > non-success status > known code > `transient`.
#[test]
fn a_final_code_outranks_the_status_which_outranks_any_other_code() {
    let overloaded = r#"{"error":{"type":"overloaded_error"}}"#;
    let quota = r#"{"error":{"type":"insufficient_quota"}}"#;
    let unknown = r#"{"error":{"type":"mystery"}}"#;
    // A decoder cannot stamp a verdict that contradicts the body.
    assert!(
        ProviderResponseError::without_status(overloaded)
            .with_transient(Some(false))
            .is_retryable()
    );
    assert!(
        !ProviderResponseError::without_status(quota)
            .with_transient(Some(true))
            .is_retryable()
    );
    // An unknown code leaves the hint to decide.
    assert!(
        ProviderResponseError::without_status(unknown)
            .with_transient(Some(true))
            .is_retryable()
    );
    assert!(!ProviderResponseError::without_status(unknown).is_retryable());
    // An explicit code is the code, even when the body names another.
    assert!(
        !ProviderResponseError::without_status(overloaded)
            .with_code(Some("mystery".to_owned()))
            .is_retryable()
    );
    // A non-success status decides before a transient code.
    assert!(!ProviderResponseError::new(StatusCode::BAD_REQUEST, overloaded).is_retryable());
    // A final code decides before the status: a spent quota answers 429, and waiting refills none.
    for status in [
        StatusCode::TOO_MANY_REQUESTS,
        StatusCode::SERVICE_UNAVAILABLE,
    ] {
        assert!(!ProviderResponseError::new(status, quota).is_retryable());
        let coded = ProviderResponseError::new(status, "opaque")
            .with_code(Some("insufficient_quota".to_owned()));
        assert!(!coded.is_retryable());
    }
    assert!(ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, unknown).is_retryable());
    // A 2xx envelope is classified by its code, as in band.
    assert!(ProviderResponseError::new(StatusCode::OK, overloaded).is_retryable());
    // A refusal beats everything.
    assert!(
        !ProviderResponseError::new(StatusCode::SERVICE_UNAVAILABLE, overloaded)
            .with_refusal(true)
            .is_retryable()
    );
}

/// A record read back re-derives its verdict from its body, so the wire
/// needs no `transient` for an envelope with a known code.
#[test]
fn a_deserialized_record_re_derives_its_verdict_from_the_body() {
    let reply = ProviderResponseError::from_body(r#"{"error":{"type":"overloaded_error"}}"#);
    let Ok(wire) = serde_json::to_string(&reply) else {
        panic!("the record serializes");
    };
    assert!(!wire.contains("transient"), "{wire}");
    let Ok(back) = serde_json::from_str::<ProviderResponseError>(&wire) else {
        panic!("the record reads back: {wire}");
    };
    assert!(back.is_retryable());
    assert_eq!(back, reply);
}

/// The error a body carries, as JSON: nested errors under `error`, an
/// error event as itself.
#[test]
fn the_envelope_json_is_the_error_the_body_carries() {
    use serde_json::json;
    for (body, error) in [
        (
            r#"{"type":"response.failed","response":{"error":{"code":"x"}}}"#,
            Some(json!({"error": {"code": "x"}})),
        ),
        (
            r#"{"type":"error","error":{"type":"overloaded_error"}}"#,
            Some(json!({"error": {"type": "overloaded_error"}})),
        ),
        (r#"{"error":"boom"}"#, Some(json!({"error": "boom"}))),
        (
            r#"{"type":"error","code":"x"}"#,
            Some(json!({"type": "error", "code": "x"})),
        ),
        (r#"{"error":null}"#, None),
        ("text", None),
    ] {
        let reply = ProviderResponseError::without_status(body);
        assert_eq!(reply.envelope_json(), error, "{body}");
    }
}

/// A body already known to be an error is classified even when a decoder
/// hands over the inner error object, or a JSON array of documents, rather
/// than the document: the verdict and code come from the bare object's own
/// `code`, `status` or `type`, and an array from its first error. A bare
/// object names no status, and the cassette's located-error JSON stays the
/// strict envelope.
#[test]
fn a_bare_error_object_or_an_array_body_is_still_classified() {
    let cases: &[(&str, Option<&str>, Option<u16>, bool)] = &[
        (
            r#"{"type":"overloaded_error","message":"x"}"#,
            Some("overloaded_error"),
            None,
            true,
        ),
        (
            r#"{"code":503,"status":"UNAVAILABLE","message":"x"}"#,
            Some("UNAVAILABLE"),
            None,
            true,
        ),
        (r#"{"code":429,"message":"x"}"#, Some("429"), None, true),
        (
            r#"{"code":"insufficient_quota","message":"x"}"#,
            Some("insufficient_quota"),
            None,
            false,
        ),
        (r#"[{"error":{"code":503}}]"#, Some("503"), Some(503), true),
        (
            r#"[{"candidates":[]},{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}]"#,
            Some("RESOURCE_EXHAUSTED"),
            Some(429),
            true,
        ),
        // Without a message, or beside an `error`/`response` slot of its
        // own, a document is not read as a bare error.
        (r#"{"type":"overloaded_error"}"#, None, None, false),
        (
            r#"{"type":"response.failed","message":"x","response":{"error":null}}"#,
            None,
            None,
            false,
        ),
        (
            r#"{"type":"x","message":"x","error":null}"#,
            None,
            None,
            false,
        ),
        ("[]", None, None, false),
    ];
    for (body, code, status, retryable) in cases {
        let reply = ProviderResponseError::from_body(*body);
        assert_eq!(reply.machine_code().as_deref(), *code, "{body}");
        assert_eq!(reply.status.map(|s| s.as_u16()), *status, "{body}");
        assert_eq!(reply.is_retryable(), *retryable, "{body}");
    }
    let bare = ProviderResponseError::from_body(r#"{"type":"overloaded_error","message":"x"}"#);
    assert_eq!(bare.envelope_json(), None);
    // The public hint on `ProviderError` is outranked the same way.
    let hinted = crate::error::ProviderError::from_provider_body(
        r#"{"type":"overloaded_error","message":"x"}"#,
    )
    .with_transient(Some(false));
    assert!(hinted.report().retryable);
}

/// Non-JSON Serde formats that inspect struct names must continue to observe
/// the historical `ProviderResponseErrorWire` wire name on both sides.
#[test]
fn serde_preserves_wire_struct_name() {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    struct SerProbe<'a> {
        name: &'a mut Option<&'static str>,
    }

    macro_rules! unsupported_ser {
        ($($fn_name:ident($($arg:ident: $ty:ty),*) -> $ret:ty),* $(,)?) => {
            $(
                fn $fn_name(self, $($arg: $ty),*) -> Result<$ret, Self::Error> {
                    let _ = ($($arg,)*);
                    Err(serde::ser::Error::custom("expected struct"))
                }
            )*
        };
    }

    impl Serializer for SerProbe<'_> {
        type Ok = serde_json::Value;
        type Error = serde_json::Error;
        type SerializeSeq = serde::ser::Impossible<Self::Ok, Self::Error>;
        type SerializeTuple = serde::ser::Impossible<Self::Ok, Self::Error>;
        type SerializeTupleStruct = serde::ser::Impossible<Self::Ok, Self::Error>;
        type SerializeTupleVariant = serde::ser::Impossible<Self::Ok, Self::Error>;
        type SerializeMap = serde::ser::Impossible<Self::Ok, Self::Error>;
        type SerializeStruct = <serde_json::value::Serializer as Serializer>::SerializeStruct;
        type SerializeStructVariant = serde::ser::Impossible<Self::Ok, Self::Error>;

        unsupported_ser!(
            serialize_bool(v: bool) -> Self::Ok,
            serialize_i8(v: i8) -> Self::Ok,
            serialize_i16(v: i16) -> Self::Ok,
            serialize_i32(v: i32) -> Self::Ok,
            serialize_i64(v: i64) -> Self::Ok,
            serialize_u8(v: u8) -> Self::Ok,
            serialize_u16(v: u16) -> Self::Ok,
            serialize_u32(v: u32) -> Self::Ok,
            serialize_u64(v: u64) -> Self::Ok,
            serialize_f32(v: f32) -> Self::Ok,
            serialize_f64(v: f64) -> Self::Ok,
            serialize_char(v: char) -> Self::Ok,
            serialize_str(v: &str) -> Self::Ok,
            serialize_bytes(v: &[u8]) -> Self::Ok,
            serialize_none() -> Self::Ok,
            serialize_unit() -> Self::Ok,
            serialize_unit_struct(name: &'static str) -> Self::Ok,
            serialize_unit_variant(name: &'static str, idx: u32, variant: &'static str) -> Self::Ok,
            serialize_seq(len: Option<usize>) -> Self::SerializeSeq,
            serialize_tuple(len: usize) -> Self::SerializeTuple,
            serialize_tuple_struct(name: &'static str, len: usize) -> Self::SerializeTupleStruct,
            serialize_tuple_variant(name: &'static str, idx: u32, variant: &'static str, len: usize) -> Self::SerializeTupleVariant,
            serialize_map(len: Option<usize>) -> Self::SerializeMap,
            serialize_struct_variant(name: &'static str, idx: u32, variant: &'static str, len: usize) -> Self::SerializeStructVariant,
        );

        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("expected struct"))
        }

        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("expected struct"))
        }

        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("expected struct"))
        }

        fn serialize_struct(
            self,
            name: &'static str,
            len: usize,
        ) -> Result<Self::SerializeStruct, Self::Error> {
            *self.name = Some(name);
            serde_json::value::Serializer.serialize_struct(name, len)
        }
    }

    struct DeProbe<'a> {
        value: serde_json::Value,
        name: &'a mut Option<&'static str>,
    }

    impl<'de> Deserializer<'de> for DeProbe<'_> {
        type Error = serde_json::Error;

        fn deserialize_any<V: serde::de::Visitor<'de>>(
            self,
            _: V,
        ) -> Result<V::Value, Self::Error> {
            Err(serde::de::Error::custom("expected struct"))
        }

        fn deserialize_struct<V: serde::de::Visitor<'de>>(
            self,
            name: &'static str,
            fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            *self.name = Some(name);
            self.value.deserialize_struct(name, fields, visitor)
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map enum identifier ignored_any
        }
    }

    let reply = ProviderResponseError::new(
        StatusCode::TOO_MANY_REQUESTS,
        r#"{"error":{"type":"overloaded_error"}}"#,
    )
    .with_code(Some("overloaded_error".to_owned()));

    let mut ser_name = None;
    let Ok(wire) = reply.serialize(SerProbe {
        name: &mut ser_name,
    }) else {
        panic!("ProviderResponseError should serialize as a struct");
    };
    assert_eq!(ser_name, Some("ProviderResponseErrorWire"));

    let mut de_name = None;
    let Ok(back) = ProviderResponseError::deserialize(DeProbe {
        value: wire,
        name: &mut de_name,
    }) else {
        panic!("ProviderResponseError should deserialize as a struct");
    };
    assert_eq!(de_name, Some("ProviderResponseErrorWire"));
    assert_eq!(back, reply);
}

/// The status half of the table agrees with the retry table: a status's
/// class is transient exactly when [`crate::error::retryable_status`]
/// retries it.
#[test]
fn a_status_class_is_transient_exactly_when_the_status_is_retried() {
    for status in 100..=599 {
        let transient = super::classify_status(status).is_some_and(FailureClass::is_transient);
        assert_eq!(
            transient,
            crate::error::retryable_status(Some(status)),
            "{status}"
        );
    }
}

/// Replies as providers send them, each with the class a caller acts on: a
/// spent quota answered with 429 is final, a bare 429 a rate limit.
#[test]
fn real_replies_get_the_class_a_caller_acts_on() {
    let quota =
        r#"{"error":{"type":"insufficient_quota","message":"You exceeded your current quota."}}"#;
    let billing = r#"{"error":{"code":"billing_hard_limit_reached","message":"Billing limit."}}"#;
    let overloaded =
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;
    let cases = [
        (StatusCode::TOO_MANY_REQUESTS, quota, FailureClass::Final),
        (StatusCode::TOO_MANY_REQUESTS, billing, FailureClass::Final),
        (
            StatusCode::TOO_MANY_REQUESTS,
            "slow down",
            FailureClass::RateLimited,
        ),
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "busy",
            FailureClass::Overloaded,
        ),
        (StatusCode::GATEWAY_TIMEOUT, "late", FailureClass::Timeout),
        (StatusCode::UNAUTHORIZED, "bad key", FailureClass::Auth),
        (
            StatusCode::PAYLOAD_TOO_LARGE,
            "too big",
            FailureClass::ContextOverflow,
        ),
        (StatusCode::BAD_REQUEST, "bad", FailureClass::Final),
        (StatusCode::BAD_REQUEST, overloaded, FailureClass::Final),
    ];
    for (status, body, class) in cases {
        let reply = ProviderResponseError::new(status, body);
        assert_eq!(reply.failure_class(), class, "{status} {body}");
        assert_eq!(
            reply.is_retryable(),
            class.is_transient(),
            "{status} {body}"
        );
    }
    let Some(status) = StatusCode::from_u16(529).ok() else {
        return;
    };
    let reply = ProviderResponseError::new(status, overloaded);
    assert_eq!(reply.failure_class(), FailureClass::Overloaded);
    assert!(reply.is_retryable());
    let refused = ProviderResponseError::new(StatusCode::OK, "no").with_refusal(true);
    assert_eq!(refused.failure_class(), FailureClass::Refusal);
    let overflow = ProviderResponseError::without_status(
        r#"{"error":{"code":"context_length_exceeded","message":"too long"}}"#,
    );
    assert_eq!(overflow.failure_class(), FailureClass::ContextOverflow);
    let hinted = ProviderResponseError::without_status("reset").with_transient(Some(true));
    assert_eq!(hinted.failure_class(), FailureClass::Transport);
}

#[test]
fn http_content_declines_classify_as_refusal_and_are_never_retried() {
    let refusals = [
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"Your request was rejected as a result of our safety system.","type":"invalid_request_error","code":"content_policy_violation"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"Blocked","code":"cyber_policy"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"Invalid prompt: your prompt was flagged as potentially violating our usage policy.","code":"invalid_prompt"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"filtered","code":"content_filter"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"data failed inspection","code":"data_inspection_failed"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":400,"message":"blocked","metadata":{"error_type":"content_policy_violation"}}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":400,"message":"blocked","error_type":"refusal"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"Content Exists Risk","type":"invalid_request_error"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"type":"invalid_request_error","message":"Output blocked by content filtering policy"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"1301","message":"blocked"},"contentFilter":[{"level":1}]}"#,
        ),
    ];
    for (status, body) in refusals {
        let err = crate::error::ProviderError::from_http_response(status, body);
        assert_eq!(err.failure_class(), FailureClass::Refusal, "{body}");
        assert!(!err.is_retryable(), "{body}");
        let report = err.report();
        assert!(report.refusal, "{body}");
        assert_eq!(report.failure_class(), FailureClass::Refusal, "{body}");
    }

    // Z.AI code 1301 WITHOUT `contentFilter` must stay Final (not Refusal).
    let zai_non_filter = crate::error::ProviderError::from_http_response(
        StatusCode::BAD_REQUEST,
        r#"{"error":{"code":"1301","message":"other error"}}"#,
    );
    assert_eq!(zai_non_filter.failure_class(), FailureClass::Final);
    assert!(!zai_non_filter.report().refusal);

    // Ordinary `invalid_prompt` without refusal wording stays Final.
    let plain_invalid = crate::error::ProviderError::from_http_response(
        StatusCode::BAD_REQUEST,
        r#"{"error":{"code":"invalid_prompt","message":"malformed message array"}}"#,
    );
    assert_eq!(plain_invalid.failure_class(), FailureClass::Final);
    assert!(!plain_invalid.report().refusal);

    // Explicit `code` carrying a refusal code is classified as Refusal.
    let explicit_refusal =
        ProviderResponseError::without_status("blocked").with_code(Some("content_filter".into()));
    assert!(explicit_refusal.is_refusal());
    assert_eq!(explicit_refusal.failure_class(), FailureClass::Refusal);

    // Structured non-refusal code (`context_length_exceeded`) is NOT overridden by message wording.
    let structured_overflow = crate::error::ProviderError::from_http_response(
        StatusCode::BAD_REQUEST,
        r#"{"error":{"code":"context_length_exceeded","message":"output blocked by content filtering policy"}}"#,
    );
    assert_eq!(
        structured_overflow.failure_class(),
        FailureClass::ContextOverflow
    );
    assert!(!structured_overflow.report().refusal);
}

#[test]
fn classify_provider_code_reuses_canonical_tables_case_insensitively() {
    use super::classify_provider_code;

    let known = [
        ("insufficient_quota", FailureClass::Final),
        ("INSUFFICIENT_QUOTA", FailureClass::Final),
        ("rate_limit_exceeded", FailureClass::RateLimited),
        ("RATE_LIMIT_EXCEEDED", FailureClass::RateLimited),
        ("throttlingexception", FailureClass::RateLimited),
        ("overloaded_error", FailureClass::Overloaded),
        ("deadline_exceeded", FailureClass::Timeout),
        ("aborted", FailureClass::Transport),
        ("context_length_exceeded", FailureClass::ContextOverflow),
        ("authentication_error", FailureClass::Auth),
        ("model_not_found", FailureClass::ModelUnavailable),
        ("cached_content_expired", FailureClass::Final),
        ("content_filter", FailureClass::Refusal),
        ("CONTENT_POLICY_VIOLATION", FailureClass::Refusal),
        ("refusal", FailureClass::Refusal),
    ];
    for (code, expected) in known {
        assert_eq!(classify_provider_code(code), Some(expected), "{code}");
        let reply = ProviderResponseError::without_status("").with_code(Some(code.to_owned()));
        assert_eq!(reply.failure_class(), expected, "{code}");
    }
    for unknown in ["", "unknown_vendor_code", "SENSITIVE_CUSTOM_CODE"] {
        assert_eq!(classify_provider_code(unknown), None, "{unknown}");
    }
}

#[test]
fn envelope_facts_freeze_only_when_the_wire_would_change_the_verdict() {
    for (body, frozen) in [
        (r#"{"type":"error","code":503}"#, true),
        (r#"{"type":"error","code":"server_error"}"#, false),
    ] {
        let mut reply = ProviderResponseError::without_status(body);
        reply.body.clear();
        assert!(!reply.is_scrubbed());
        let stored = serde_json::to_value(&reply).expect("encode");
        let restored: ProviderResponseError = serde_json::from_value(stored).expect("decode");
        assert_eq!(restored.failure_class(), FailureClass::Overloaded);
        assert_eq!(restored.is_scrubbed(), frozen);
    }
}

#[test]
fn redaction_preserves_wording_in_context_even_with_a_competing_code() {
    for (body, label, status, expected) in [
        (
            r#"{"error":{"code":"context_length_exceeded"}}"#,
            Some("invalid_prompt"),
            None,
            FailureClass::ContextOverflow,
        ),
        (
            r#"{"error":{"code":"context_length_exceeded","message":"rate limit"}}"#,
            Some("invalid_prompt"),
            None,
            FailureClass::Final,
        ),
        (
            "prompt too long",
            None,
            Some(StatusCode::TOO_MANY_REQUESTS),
            FailureClass::RateLimited,
        ),
        ("prompt too long", None, None, FailureClass::ContextOverflow),
        (
            "the provided model identifier is invalid",
            None,
            None,
            FailureClass::ModelUnavailable,
        ),
        (
            "missing model",
            None,
            Some(StatusCode::NOT_FOUND),
            FailureClass::ModelUnavailable,
        ),
        (
            "missing model",
            None,
            Some(StatusCode::BAD_REQUEST),
            FailureClass::Final,
        ),
    ] {
        let mut reply =
            ProviderResponseError::without_status(body).with_code(label.map(str::to_owned));
        assert_eq!(
            reply.clone().with_status(status).failure_class(),
            expected,
            "{body}"
        );
        reply.body.clear();
        let reply = reply.with_status(status);
        assert_eq!(reply.failure_class(), expected, "{body}");
        let wire = serde_json::to_value(&reply).expect("serialize");
        let back: ProviderResponseError = serde_json::from_value(wire).expect("read");
        assert_eq!(back.failure_class(), expected, "{body}");
        assert_eq!(
            crate::ProviderError::ProviderResponse(back)
                .report()
                .failure_class(),
            expected,
            "{body}"
        );
    }
}
