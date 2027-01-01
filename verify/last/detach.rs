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
        FilterOutcome::Forward(b"\x1b[A".to_vec()),
        "WITNESS T14"
    );
}
