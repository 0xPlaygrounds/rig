use super::LogLines;

/// The complete lines of `bytes` and the torn tail after them.
fn read(bytes: &[u8]) -> (Vec<Vec<u8>>, Vec<u8>) {
    let log = LogLines::parse(bytes.to_vec());
    let lines = log.iter().map(|(_, _, line)| line.to_vec()).collect();
    (lines, log.tail().to_vec())
}

/// A torn tail a crash left is no line: bytes after the last newline, or a
/// last line that is not JSON. A blank last line is no tear.
#[test]
fn a_torn_tail_is_no_line() {
    let first = br#"{"a":1}"#.to_vec();
    assert_eq!(
        read(b"{\"a\":1}\n{\"b\":"),
        (vec![first.clone()], b"{\"b\":".to_vec())
    );
    assert_eq!(
        read(b"{\"a\":1}\n{\"b\":\n"),
        (vec![first.clone()], b"{\"b\":\n".to_vec())
    );
    assert_eq!(read(b"{\"a\":1}\n\n"), (vec![first], Vec::new()));
}

#[test]
fn only_the_original_last_line_can_be_a_tear() {
    let mut log = LogLines::parse(b"\n{}\n\n{\n[\ntail".to_vec());
    assert!(!log.check_tail());
    assert_eq!(log.tail(), b"[\ntail");
    assert_eq!(
        log.iter().collect::<Vec<_>>(),
        [(2, 4, b"{}".as_slice()), (4, 7, b"{".as_slice())]
    );
}

#[test]
fn stamp_of_fast_path_matches_serde_across_shapes() {
    use super::{Stamp, stamp_of};

    let canonical_push = br#"{"seq":12,"n":34,"t":1700000000,"type":"push","entries":[]}"#;
    assert_eq!(
        stamp_of(canonical_push).ok(),
        Some((
            Stamp {
                seq: 12,
                n: 34,
                t: 1700000000,
            },
            true
        ))
    );

    let with_string_by = br#"{"seq":1,"n":2,"t":3,"by":"user","type":"splice","from":0}"#;
    assert_eq!(
        stamp_of(with_string_by).ok(),
        Some((Stamp { seq: 1, n: 2, t: 3 }, true))
    );

    let with_plugin_by =
        br#"{"seq":5,"n":6,"t":7,"by":{"plugin":"compaction"},"type":"state","key":"k"}"#;
    assert_eq!(
        stamp_of(with_plugin_by).ok(),
        Some((Stamp { seq: 5, n: 6, t: 7 }, false))
    );

    // Non-canonical key order falls back to serde cleanly.
    let reordered = br#"{"type":"push","t":9,"n":8,"seq":7}"#;
    assert_eq!(
        stamp_of(reordered).ok(),
        Some((Stamp { seq: 7, n: 8, t: 9 }, true))
    );

    // Truncated JSON is refused via fallback.
    let truncated = br#"{"seq":1,"n":2,"t":3,"type":"push","entries":["#;
    assert!(stamp_of(truncated).is_err());
}
