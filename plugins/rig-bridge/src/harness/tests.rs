use super::sum_io;

#[test]
fn sum_io_adds_reported_tokens_and_guards_overflow() {
    assert_eq!(sum_io(Some(3), Some(4)), Some(7));
    assert_eq!(sum_io(Some(u64::MAX), Some(1)), None);
    assert_eq!(sum_io(Some(3), None), None);
    assert_eq!(sum_io(None, Some(4)), None);
}
