use super::*;

#[test]
fn wrapped_queue_keeps_the_unwritten_suffix_across_short_writes() {
    let mut queue = VecDeque::with_capacity(8);
    queue.extend(0..8u8);
    queue.drain(..6);
    queue.extend(8..13u8);
    assert!(!queue.as_slices().1.is_empty());

    let mut seen = Vec::new();
    let mut round = 0;
    let result = flush(&mut queue, |bytes| {
        round += 1;
        match round {
            1 => Err(io::ErrorKind::Interrupted.into()),
            2 => {
                seen.extend(bytes.first());
                Ok(1)
            }
            _ => Err(io::ErrorKind::WouldBlock.into()),
        }
    });
    assert!(result.is_ok());
    assert_eq!(seen, [6]);
    assert_eq!(queue, VecDeque::from_iter(7..13u8));
    assert!(flush(&mut queue, |_| Ok(0)).is_err_and(|e| e.kind() == io::ErrorKind::WriteZero));
    let result = flush(&mut queue, |bytes| {
        seen.extend_from_slice(bytes);
        Ok(bytes.len())
    });
    assert!(result.is_ok());
    assert_eq!(seen, Vec::from_iter(6..13u8));
    assert!(queue.is_empty());
}
