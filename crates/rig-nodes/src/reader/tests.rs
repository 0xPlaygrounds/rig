use super::*;
use crate::{Reject, RowKind};

fn rows(texts: &[&str]) -> Vec<Row> {
    let row = |text: &&str| Row {
        id: (*text).to_owned(),
        kind: RowKind::User,
        text: (*text).to_owned(),
        by: None,
        call: None,
    };
    texts.iter().map(row).collect()
}

fn delta(after: u64, through: u64, at: usize, texts: &[&str]) -> Reply {
    Reply::Delta {
        after,
        through,
        turn: Some(3),
        at,
        rows: rows(texts),
    }
}

fn reader() -> Reader {
    let mut reader = Reader::default();
    assert!(reader.take(Reply::Snapshot {
        through: 10,
        turn: None,
        rows: rows(&["a", "b", "c"]),
    }));
    reader
}

#[test]
fn a_delta_replaces_the_end_and_can_shorten_it() {
    let mut reader = reader();
    assert!(reader.take(delta(10, 11, 2, &["c, and more", "d"])));
    assert_eq!(reader.rows(), rows(&["a", "b", "c, and more", "d"]));
    assert_eq!((reader.turn(), reader.through()), (Some(3), Some(11)));
    // A rewind, and then nothing new.
    assert!(reader.take(delta(11, 12, 1, &[])));
    assert!(reader.take(delta(12, 12, 1, &[])));
    assert_eq!(reader.rows(), rows(&["a"]));
}

#[test]
fn what_is_late_or_not_for_it_changes_nothing() {
    let mut reader = reader();
    assert!(reader.take(delta(10, 12, 3, &["d"])));
    let old = Reply::Snapshot {
        through: 11,
        turn: None,
        rows: rows(&["old"]),
    };
    for late in [
        delta(10, 11, 0, &["x"]),
        delta(13, 14, 0, &["x"]),
        delta(12, 13, 9, &["a gap"]),
        old,
        Reply::Accepted { through: 20 },
        Reply::Rejected(Reject::Busy),
    ] {
        assert!(!reader.take(late.clone()), "{late:?}");
        assert_eq!(reader.rows(), rows(&["a", "b", "c", "d"]));
        assert_eq!(reader.through(), Some(12));
    }
}

#[test]
fn a_session_that_restarted_gives_it_all_anew() {
    let mut reader = reader();
    assert!(reader.take(Reply::Snapshot {
        through: 9_000,
        turn: None,
        rows: rows(&["a"]),
    }));
    assert_eq!(reader.rows(), rows(&["a"]));
}
