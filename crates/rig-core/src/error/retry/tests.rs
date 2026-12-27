use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::error::{ErrorKind, ErrorReport};
use crate::provider_response::ProviderResponseError;

fn report(message: &str) -> ErrorReport {
    ErrorReport::new(ErrorKind::Provider, message)
}

#[test]
fn providers_words_for_a_full_context_are_an_overflow() {
    for message in [
        "prompt is too long: 210000 tokens > 200000 maximum",
        "This model's maximum context length is 128000 tokens.",
        "Input token count 1048577 exceeds the maximum number of tokens allowed",
        "Your input exceeds the context window of this model",
    ] {
        assert!(report(message).is_context_overflow(), "{message}");
    }
    assert!(
        report("anything")
            .with_code("context_length_exceeded")
            .is_context_overflow()
    );
    assert!(
        report("payload")
            .with_http_status(413)
            .is_context_overflow()
    );
}

#[test]
fn rate_limits_and_retryable_failures_are_not_an_overflow() {
    assert!(!report("Rate limit reached: too many tokens per minute").is_context_overflow());
    assert!(
        !report("too many tokens")
            .with_retryable(true)
            .is_context_overflow()
    );
}

#[test]
fn a_body_hint_names_the_wait() {
    let now = SystemTime::now();
    let gemini = report(r#"{"error": {"details": [{"retryDelay": "7s"}]}}"#);
    assert_eq!(gemini.retry_after(now), Some(Duration::from_secs(7)));
    let openai = report("Rate limit reached. Please try again in 1.5s.");
    assert_eq!(openai.retry_after(now), Some(Duration::from_millis(1500)));
    let millis = report("Please try again in 20ms.");
    assert_eq!(millis.retry_after(now), Some(Duration::from_millis(20)));
    assert_eq!(report("try again later").retry_after(now), None);
}

#[test]
fn a_body_hint_in_minutes_or_hours_names_the_wait() {
    let now = SystemTime::now();
    for (message, wait) in [
        ("Please try again in 6m0s.", Duration::from_secs(360)),
        (
            "Please try again in 1h2m3.5s.",
            Duration::from_millis(3_723_500),
        ),
        (
            "Please try again in 2m59.56s.",
            Duration::from_millis(179_560),
        ),
        ("Please try again in 1.5 s.", Duration::from_millis(1500)),
        ("Please try again in .5s.", Duration::from_millis(500)),
        (
            "Please try again in 3s 2 tokens left.",
            Duration::from_secs(3),
        ),
    ] {
        // Within a microsecond, as the parts are summed in floating point.
        let read = report(message).retry_after(now);
        let near = read.is_some_and(|read| read.abs_diff(wait) < Duration::from_micros(1));
        assert!(near, "{message}: {read:?}");
    }
    for message in [
        "try again in 2 minutes",
        "try again in 6m0x",
        "try again in 5mins",
    ] {
        assert_eq!(report(message).retry_after(now), None, "{message}");
    }
}

#[test]
fn a_body_hint_in_micro_or_nanoseconds_names_the_wait() {
    let now = SystemTime::now();
    for (message, wait) in [
        ("Please try again in 1h1us.", Duration::new(3600, 1_000)),
        (
            "Please try again in 250\u{b5}s.",
            Duration::from_micros(250),
        ),
        (
            "Please try again in 250\u{3bc}s.",
            Duration::from_micros(250),
        ),
        ("Please try again in 40ns.", Duration::from_nanos(40)),
        ("try again in 3s\u{e9}", Duration::from_secs(3)),
        ("try again in 3s\u{b5}", Duration::from_secs(3)),
        ("try again in 3s\u{3bc}", Duration::from_secs(3)),
        // The parts are summed in floating point, then rounded once to the
        // nearest nanosecond, ties to even.
        ("try again in 0.0000000001h", Duration::from_nanos(360)),
        ("try again in 0.0009765625s", Duration::from_nanos(976_562)),
        (
            "try again in 0.0000000004s0.0000000004s",
            Duration::from_nanos(1),
        ),
    ] {
        assert_eq!(report(message).retry_after(now), Some(wait), "{message}");
    }
}

#[test]
fn scrubbing_keeps_hint_precedence_and_only_persists_the_verdict() -> anyhow::Result<()> {
    let now = UNIX_EPOCH + Duration::from_secs(784_111_772);
    let date = "Sun, 06 Nov 1994 08:49:37 GMT";
    for (millis, after, expected) in [
        (Some("250"), Some(date), Some(Duration::from_millis(250))),
        (Some("0.000001"), None, Some(Duration::from_nanos(1))),
        (Some("bad"), Some(date), Some(Duration::from_secs(5))),
        (None, Some("0"), Some(Duration::ZERO)),
        (None, Some("21600"), Some(Duration::from_secs(21_600))),
        (None, Some("bad"), None),
        (None, None, Some(Duration::from_secs(7))),
    ] {
        let mut headers = http::HeaderMap::new();
        if let Some(value) = millis {
            headers.insert("retry-after-ms", http::HeaderValue::from_static(value));
        }
        if let Some(value) = after {
            headers.insert("retry-after", http::HeaderValue::from_static(value));
        }
        let response = ProviderResponseError::new(
            http::StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"quota_exceeded","retryDelay":"7s","message":"try again in 8s"}}"#,
        )
        .with_headers(Some(headers));
        let raw = crate::ProviderError::ProviderResponse(response.clone()).report();
        let scrubbed = response.scrubbed();
        let clean = crate::ProviderError::ProviderResponse(scrubbed.clone()).report();
        anyhow::ensure!(raw.retry_after(now) == expected);
        for elapsed in [0, 3, 5, 6] {
            let at = now + Duration::from_secs(elapsed);
            anyhow::ensure!(clean.retry_after(at) == raw.retry_after(at));
        }
        let wire = serde_json::to_string(&scrubbed)?;
        let stored: ProviderResponseError = serde_json::from_str(&wire)?;
        anyhow::ensure!(!stored.is_retryable() && stored.retry_hint().is_none());
    }
    Ok(())
}

#[test]
fn driver_and_report_choose_the_same_delay() {
    use crate::{ProviderError, driver::RetryPolicy};

    let mut relay = report("try again in 2s");
    let message = ProviderError::Relayed(Box::new(relay.clone()));
    relay.provider_response = Some(ProviderResponseError::without_status("no wait"));
    let policy = RetryPolicy::new(2);
    let now = UNIX_EPOCH + Duration::from_secs(784_111_770);
    for error in [
        message,
        ProviderError::Relayed(Box::new(relay)),
        ProviderError::response(crate::error::ResponseFault::Malformed, "try again in 6m0s"),
        ProviderError::from_http_response(http::StatusCode::TOO_MANY_REQUESTS, "try again in 3s"),
    ] {
        let report = error.report();
        assert_eq!(error.retry_after(now), report.retry_after(now));
        assert_eq!(
            policy.delay_for(&error, 1, now),
            policy.delay_for_report(&report, 1, now)
        );
    }
}

#[test]
fn a_retry_after_date_names_the_wait() {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        "retry-after",
        http::HeaderValue::from_static("Sun, 06 Nov 1994 08:49:37 GMT"),
    );
    let mut dated = report("busy");
    dated.provider_response = Some(
        ProviderResponseError::new(http::StatusCode::TOO_MANY_REQUESTS, "busy")
            .with_headers(Some(headers)),
    );
    let now = UNIX_EPOCH + Duration::from_secs(784_111_770);
    assert_eq!(dated.retry_after(now), Some(Duration::from_secs(7)));
}
