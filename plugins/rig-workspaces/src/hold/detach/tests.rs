use std::time::{Duration, Instant};

use super::{DETACH_BYTE, DETACH_WINDOW, DetachFilter, FilterOutcome};

#[test]
fn normal_bytes_pass_through_immediately() {
    let mut filter = DetachFilter::new();
    let t0 = Instant::now();
    assert_eq!(
        filter.feed(b"hello", t0),
        FilterOutcome::Forward(b"hello".to_vec())
    );
    assert_eq!(filter.next_timeout(t0), None);
}

#[test]
fn double_ctrl_backslash_within_window_detaches_without_forwarding() {
    let mut filter = DetachFilter::new();
    let t0 = Instant::now();
    assert_eq!(
        filter.feed(&[DETACH_BYTE], t0),
        FilterOutcome::Forward(Vec::new())
    );
    assert!(filter.next_timeout(t0).is_some());

    let t1 = t0 + Duration::from_millis(500);
    assert_eq!(
        filter.feed(&[DETACH_BYTE], t1),
        FilterOutcome::Detach(Vec::new())
    );
    assert_eq!(filter.next_timeout(t1), None);
}

#[test]
fn double_ctrl_backslash_in_single_chunk_detaches_preserving_prefix() {
    let mut filter = DetachFilter::new();
    let t0 = Instant::now();
    assert_eq!(
        filter.feed(&[b'x', DETACH_BYTE, DETACH_BYTE, b'y'], t0),
        FilterOutcome::Detach(vec![b'x'])
    );
}

#[test]
fn single_ctrl_backslash_followed_by_other_byte_forwards_both() {
    let mut filter = DetachFilter::new();
    let t0 = Instant::now();
    assert_eq!(
        filter.feed(&[DETACH_BYTE], t0),
        FilterOutcome::Forward(Vec::new())
    );
    let t1 = t0 + Duration::from_millis(100);
    assert_eq!(
        filter.feed(b"a", t1),
        FilterOutcome::Forward(vec![DETACH_BYTE, b'a'])
    );
    assert_eq!(filter.next_timeout(t1), None);
}

#[test]
fn expired_ctrl_backslash_flushes_and_second_starts_new_window() {
    let mut filter = DetachFilter::new();
    let t0 = Instant::now();
    assert_eq!(
        filter.feed(&[DETACH_BYTE], t0),
        FilterOutcome::Forward(Vec::new())
    );
    let t1 = t0 + DETACH_WINDOW;
    assert_eq!(filter.flush_expired(t1), [DETACH_BYTE]);
    assert_eq!(filter.next_timeout(t1), None);

    // Feed after window elapsed without explicit flush first.
    let t2 = t1 + Duration::from_millis(10);
    assert_eq!(
        filter.feed(&[DETACH_BYTE], t2),
        FilterOutcome::Forward(Vec::new())
    );
    let t3 = t2 + DETACH_WINDOW + Duration::from_millis(1);
    assert_eq!(
        filter.feed(&[DETACH_BYTE], t3),
        FilterOutcome::Forward(vec![DETACH_BYTE])
    );
    assert!(filter.next_timeout(t3).is_some());
}

#[test]
fn enhanced_detach_counts_presses_not_repeats_or_releases_at_any_split() {
    let keys = b"abc\x1b[92;5u\x1b[92;5:2u\x1b[92;5:3u\x1b[92;5:1u";
    for split in 0..keys.len() {
        let (first, rest) = keys.split_at(split);
        let mut filter = DetachFilter::new();
        let now = Instant::now();
        let before = filter.feed(first, now);
        let after = filter.feed(rest, now);
        assert!(
            matches!(before, FilterOutcome::Forward(_)),
            "early detach at {split}"
        );
        assert!(
            matches!(after, FilterOutcome::Detach(_)),
            "missed detach at {split}"
        );
        if let (FilterOutcome::Forward(mut prefix), FilterOutcome::Detach(last)) = (before, after) {
            prefix.extend(last);
            assert_eq!(prefix, b"abc");
        }
    }
}

#[test]
fn only_complete_held_keys_and_markers_cross_a_view_boundary() {
    for key in [
        b"\x1b[200~".as_slice(),
        b"\x1b[201~",
        b"\x1b[1;5C",
        b"\x1bOC",
        "葉".as_bytes(),
    ] {
        for split in 1..key.len() {
            let mut filter = DetachFilter::reserved();
            let now = Instant::now();
            let (before, after) = key.split_at(split);
            assert_eq!(filter.feed(before, now), FilterOutcome::Forward(vec![]));
            assert_eq!(
                filter.feed(after, now),
                FilterOutcome::Forward(key.to_vec())
            );
        }
    }
}

#[test]
fn slow_paste_markers_and_partial_keys_survive_a_pause_but_escape_is_a_key() {
    let now = Instant::now();
    let later = now + Duration::from_secs(3);
    for key in [
        b"\x1b[200~".as_slice(),
        b"\x1b[201~",
        b"\x1b[C",
        "葉".as_bytes(),
    ] {
        for split in 1..key.len() {
            let (prefix, suffix) = key.split_at(split);
            let mut filter = DetachFilter::reserved();
            assert_eq!(filter.feed(prefix, now), FilterOutcome::Forward(vec![]));
            if prefix == [27] {
                assert_eq!(filter.flush_expired(later), [27]);
            } else {
                assert_eq!(filter.next_timeout(now), None);
                assert!(filter.flush_expired(later).is_empty());
                assert_eq!(
                    filter.feed(suffix, later),
                    FilterOutcome::Forward(key.to_vec())
                );
            }
        }
    }
}

#[test]
fn a_key_cut_off_before_the_next_is_not_typed() {
    let mut filter = DetachFilter::reserved();
    let start = Instant::now();
    assert_eq!(
        filter.feed(b"\x1b[", start),
        FilterOutcome::Forward(Vec::new())
    );
    let later = start + Duration::from_millis(300);
    assert_eq!(
        filter.feed(b"\x1b[A", later),
        FilterOutcome::Forward(b"\x1b[A".to_vec())
    );
}
