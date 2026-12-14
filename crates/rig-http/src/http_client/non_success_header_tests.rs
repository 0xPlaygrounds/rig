use super::*;

/// `None` means "no response" and must not be confused with an empty map:
/// a response-less failure has no headers, a reply always reports its own.
#[test]
fn non_success_headers_absent_when_not_captured() {
    for error in [
        Error::StreamEnded,
        Error::transient(std::io::Error::other("connection reset")),
    ] {
        assert!(error.non_success_headers().is_none());
        assert!(error.non_success_status().is_none());
    }

    // A captured-but-empty map is `Some`, not `None`.
    let error = Error::InvalidStatusCodeWithDetails {
        status: StatusCode::TOO_MANY_REQUESTS,
        body: "rate limited".to_string(),
        headers: HeaderMap::new(),
    };
    assert!(error.non_success_headers().is_some_and(HeaderMap::is_empty));
}

fn body(chunks: Vec<Result<Bytes, Error>>) -> ResponseBody {
    ResponseBody::stream(futures::stream::iter(chunks))
}

fn error_of(chunks: Vec<Result<Bytes, Error>>) -> Error {
    let mut headers = HeaderMap::new();
    headers.insert("request-id", HeaderValue::from_static("bounded"));
    futures::executor::block_on(into_status_error(
        StatusCode::BAD_GATEWAY,
        headers,
        body(chunks),
    ))
}

fn reset() -> Error {
    Error::transient(std::io::Error::other("socket closed"))
}

#[test]
fn exact_limit_is_not_truncated_but_one_more_byte_is() {
    for (length, truncated) in [(64 * 1024, false), (64 * 1024 + 1, true)] {
        let error = error_of(vec![Ok(vec![b'x'; length].into())]);
        let mut expected = "x".repeat(64 * 1024);
        if truncated {
            expected.push_str("\n[Response body truncated after 64 KiB]");
        }
        assert_eq!(error.non_success_body(), Some(expected.as_str()));
        assert_eq!(error.non_success_status(), Some(StatusCode::BAD_GATEWAY));
        assert_eq!(
            error
                .non_success_headers()
                .and_then(|h| h.get("request-id"))
                .and_then(|v| v.to_str().ok()),
            Some("bounded")
        );
    }
}

#[test]
fn diagnostic_truncation_does_not_hide_a_later_limit_violation() {
    let prefix = Bytes::from(vec![b'x'; DEFAULT_ERROR_BODY_LIMIT]);
    for tail in [0, 1, 8] {
        let chunks = || {
            body(vec![
                Ok(Bytes::from_static(b"\xef\xbb\xbf")),
                Ok(prefix.clone()),
                Ok(vec![b'y'; tail].into()),
            ])
        };
        let limit = DEFAULT_ERROR_BODY_LIMIT + 3 + tail;
        let read = |max| futures::executor::block_on(chunks().read_limited_error_body(max));
        assert!(read(limit - 1).is_none());
        let expected = error_of(vec![Ok(prefix.clone()), Ok(vec![b'y'; tail].into())]);
        assert_eq!(read(limit).as_deref(), expected.non_success_body());
    }
}

#[test]
fn reads_past_the_limit_only_until_excess_is_observed() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let reads = std::sync::Arc::new(AtomicUsize::new(0));
    let observed = std::sync::Arc::clone(&reads);
    let stream = futures::stream::repeat_with(move || {
        observed.fetch_add(1, Ordering::SeqCst);
        Ok(Bytes::from(vec![b'x'; 64 * 1024]))
    });
    let read = futures::executor::block_on(ResponseBody::stream(stream).read_bounded(64 * 1024));
    assert_eq!(reads.load(Ordering::SeqCst), 2);
    assert!(matches!(read.end, BodyEnd::Truncated));
    assert_eq!(read.bytes.len(), 64 * 1024);
}

#[test]
fn endless_empty_chunks_end_the_read_untruncated() {
    let stream = futures::stream::repeat_with(|| Ok(Bytes::new()));
    let read = futures::executor::block_on(ResponseBody::stream(stream).read_bounded(16));
    assert!(read.bytes.is_empty());
    assert!(matches!(read.end, BodyEnd::Failed(Error::Transient(_))));
}

#[test]
fn partial_body_survives_a_read_failure_and_empty_chunks() {
    let error = error_of(vec![
        Ok(Bytes::new()),
        Ok(Bytes::from_static(b"partial detail")),
        Ok(Bytes::new()),
        Err(reset()),
    ]);
    assert_eq!(error.non_success_body(), Some("partial detail"));
    let error = error_of(vec![Err(reset())]);
    assert!(
        error
            .non_success_body()
            .is_some_and(|body| body.starts_with("failed to read error response body:"))
    );
}

#[test]
fn utf8_is_decoded_across_chunks_and_replaced_where_cut() {
    let error = error_of(vec![
        Ok(Bytes::from_static(b"\xef\xbb\xbf\xe2")),
        Ok(Bytes::from_static(b"\x82\xac")),
    ]);
    assert_eq!(error.non_success_body(), Some("€"));
    let error = error_of(vec![
        Ok(Bytes::from_static(b"detail \xe2\x82")),
        Err(reset()),
    ]);
    assert_eq!(error.non_success_body(), Some("detail �"));
    let mut bytes = vec![b'x'; 64 * 1024 - 1];
    bytes.extend_from_slice("€".as_bytes());
    let error = error_of(vec![Ok(bytes.into())]);
    let expected = format!(
        "{}�\n[Response body truncated after 64 KiB]",
        "x".repeat(64 * 1024 - 1)
    );
    assert_eq!(error.non_success_body(), Some(expected.as_str()));
}

#[test]
fn read_all_keeps_one_chunk_uncopied_and_joins_more() {
    let one = Bytes::from_static(b"whole");
    let read = futures::executor::block_on(body(vec![Ok(one.clone())]).read_all());
    assert!(read.is_ok_and(|read| read.as_ptr() == one.as_ptr()));
    let parts = vec![Ok(Bytes::from_static(b"a")), Ok(Bytes::from_static(b"bc"))];
    let read = futures::executor::block_on(body(parts).read_all());
    assert!(read.is_ok_and(|read| read == "abc"));
}
