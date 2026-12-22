use super::*;
use aws_smithy_types::event_stream::{Header, HeaderValue};
use serde_json::json;

fn message(kind: &str, event: &str, payload: &[u8]) -> Vec<u8> {
    let name = if kind == "exception" {
        ":exception-type"
    } else {
        ":event-type"
    };
    let message = Message::new(payload.to_vec())
        .add_header(Header::new(
            ":message-type",
            HeaderValue::String(kind.to_owned().into()),
        ))
        .add_header(Header::new(
            name,
            HeaderValue::String(event.to_owned().into()),
        ));
    let mut bytes = Vec::new();
    aws_smithy_eventstream::frame::write_message_to(&message, &mut bytes).expect("writes");
    bytes
}

/// Events and exceptions come out whole however the body is chunked.
#[test]
fn events_read_whole_messages_across_chunks() {
    let mut body = message("event", "messageStop", br#"{"stopReason":"end_turn"}"#);
    body.extend(message(
        "exception",
        "throttlingException",
        br#"{"message":"slow"}"#,
    ));
    body.extend(message(
        "event",
        "metadata",
        br#"{"metrics":{"latencyMs":5}}"#,
    ));
    let mut events = Events::default();
    let mut read = Vec::new();
    for chunk in body.chunks(7) {
        read.extend(
            events
                .read(chunk)
                .into_iter()
                .map(|event| event.expect("reads")),
        );
    }
    assert_eq!(
        read,
        [
            json!({ "messageStop": { "stopReason": "end_turn" } }),
            json!({ "throttlingException": { "message": "slow" } }),
            json!({ "metadata": { "metrics": { "latencyMs": 5 } } }),
        ]
    );
}

/// An event that does not read is an error in its place, not an empty event
/// the reply ends well without. An exception still says what failed.
#[test]
fn an_unreadable_event_is_an_error() {
    let mut body = message("event", "messageStart", br#"{"role":"assistant"}"#);
    body.extend(message("event", "contentBlockDelta", br#"{"delta":{"te"#));
    body.extend(message("event", "metadata", b"{}"));
    body.extend(message("exception", "throttlingException", b"slow"));
    for size in [body.len(), 7] {
        let mut events = Events::default();
        let read: Vec<_> = body
            .chunks(size)
            .flat_map(|chunk| events.read(chunk))
            .collect();
        assert!(
            matches!(
                read.as_slice(),
                [Ok(_), Err(ProviderError::Json(_)), Ok(_), Ok(exception)]
                    if *exception == json!({ "throttlingException": null })
            ),
            "{read:?}"
        );
    }
    let read = Events::default().read(&[0; 64]);
    assert!(
        matches!(read.as_slice(), [Err(ProviderError::Response(_))]),
        "{read:?}"
    );
}
