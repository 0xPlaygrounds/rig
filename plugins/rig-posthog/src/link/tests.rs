use serde_json::Value;

use super::*;

/// `text` with every `%XX` decoded.
fn decode(text: &str) -> String {
    let mut out = Vec::new();
    let mut bytes = text.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'%' {
            let hex: String = bytes.by_ref().take(2).map(char::from).collect();
            out.push(u8::from_str_radix(&hex, 16).unwrap_or_default());
        } else {
            out.push(byte);
        }
    }
    String::from_utf8(out).unwrap_or_default()
}

#[test]
fn links_the_sessions_calls_in_the_app_of_the_ingestion_host() {
    let link = session_calls("https://us.i.posthog.com/", "4242", "1762166400-77");

    let (page, query) = link.split_once("#q=").unwrap_or_default();
    assert_eq!(page, "https://us.posthog.com/project/4242/activity/explore");
    let query: Value = serde_json::from_str(&decode(query)).unwrap_or_default();
    let at = |pointer: &str| query.pointer(pointer).and_then(Value::as_str);
    assert_eq!(at("/source/event"), Some(SPAN));
    assert_eq!(at("/source/properties/0/key"), Some("$session_id"));
    assert_eq!(at("/source/properties/0/value/0"), Some("1762166400-77"));
    assert_eq!(at("/source/after"), Some("2025-11-03T10:40:00Z"));
}
