use super::*;

#[test]
fn detects_loaded_values_in_text_and_binary() {
    let secrets = Secrets::from_iter([("first", "opaque_123"), ("second", "opaque_456")]);

    assert!(secrets.contains_value(b"text=opaque_123", 8));
    assert!(secrets.contains_value(b"\xffopaque_456\x00", 8));
    assert!(!secrets.contains_value(b"\xffopaque\x00", 8));
    assert!(!secrets.contains_value(b"opaque_123", 11));
    assert!(!Secrets::from_iter([("empty", "")]).contains_value(b"example", 0));
}

#[test]
fn redacts_longer_values_before_their_prefixes() {
    let secrets = Secrets::from_iter([
        ("prefix", "opaque_123"),
        ("full", "opaque_123_long"),
        ("short", "ok"),
    ]);
    let input = "ok opaque_123_long opaque_123";

    assert_eq!(
        secrets.redact_values(input, 8, "[REDACTED]"),
        "ok [REDACTED] [REDACTED]"
    );
    assert_eq!(
        Secrets::from_iter([("empty", "")]).redact_values("example", 0, "[REDACTED]"),
        "example"
    );
}
