use super::*;
use crate::{Reject, RowKind};

fn target(agent: &str) -> Target {
    Target {
        node: "node".into(),
        session: "session".into(),
        agent: agent.into(),
    }
}

fn rows(texts: &[&str]) -> Vec<Row> {
    let row = |text: &&str| Row {
        id: (*text).to_owned(),
        kind: RowKind::User,
        text: (*text).to_owned(),
        by: None,
        call: None,
        cut: false,
        sent: None,
    };
    texts.iter().map(row).collect()
}

fn cursor(run: &str, at: u64) -> Cursor {
    Cursor {
        run: run.into(),
        at,
    }
}

fn snapshot(run: &str, at: u64, first: usize, texts: &[&str]) -> Reply {
    Reply::Snapshot {
        through: cursor(run, at),
        turn: None,
        first,
        rows: rows(texts),
    }
}

fn delta(at: u64, from: usize, texts: &[&str]) -> Reply {
    Reply::Delta {
        through: cursor("run", at),
        turn: Some(3),
        at: from,
        rows: rows(texts),
    }
}

/// Has the rows 2, 3 and 4 of a conversation.
fn reader() -> Reader {
    let mut reader = Reader::new(target("a"));
    let asked = reader.next();
    assert!(
        reader
            .take(&asked, snapshot("run", 10, 2, &["c", "d", "e"]))
            .is_some()
    );
    reader
}

#[test]
fn a_delta_replaces_the_end_and_can_shorten_it() {
    let mut reader = reader();
    let asked = reader.next();
    assert!(
        reader
            .take(&asked, delta(11, 4, &["e, and more", "f"]))
            .is_some()
    );
    assert_eq!(reader.rows(), rows(&["c", "d", "e, and more", "f"]));
    // A rewind, and then only the turn is over.
    let asked = reader.next();
    assert!(reader.take(&asked, delta(12, 3, &[])).is_some());
    assert_eq!((reader.rows(), reader.turn()), (&*rows(&["c"]), Some(3)));
    let asked = reader.next();
    let Reply::Delta { through, .. } = delta(13, 0, &[]) else {
        return;
    };
    let over = Reply::Delta {
        through,
        turn: None,
        at: 3,
        rows: Vec::new(),
    };
    assert!(reader.take(&asked, over).is_some());
    assert_eq!((reader.rows(), reader.turn()), (&*rows(&["c"]), None));
    // A rewind to above what it has.
    let asked = reader.next();
    assert!(reader.take(&asked, delta(14, 1, &["z"])).is_some());
    assert_eq!(reader.rows(), rows(&["z"]));
    assert!(matches!(
        reader.older(),
        Some(Request {
            op: Op::Older { before: 1, .. },
            ..
        })
    ));
}

#[test]
fn older_rows_go_above_and_only_where_they_belong() {
    let mut reader = reader();
    let asked = reader.older().unwrap_or_else(|| reader.next());
    let older = |first, texts: &[&str]| Reply::Older {
        first,
        rows: rows(texts),
    };
    assert!(
        reader.take(&asked, older(0, &["a"])).is_none(),
        "there is a gap"
    );
    assert!(
        reader.take(&asked, older(2, &[])).is_none(),
        "it would ask for ever"
    );
    assert!(reader.take(&asked, older(1, &["b"])).is_some());
    assert!(reader.take(&asked, older(1, &["b"])).is_none(), "twice");
    let asked = reader.older().unwrap_or_else(|| reader.next());
    assert!(reader.take(&asked, older(0, &["a"])).is_some());
    assert_eq!(reader.rows(), rows(&["a", "b", "c", "d", "e"]));
    assert_eq!(reader.older(), None);
}

#[test]
fn what_is_late_or_not_for_it_changes_nothing() {
    let mut reader = reader();
    let (late, older) = (reader.next(), reader.older());
    let asked = reader.next();
    assert!(reader.take(&asked, delta(12, 5, &["f"])).is_some());
    let before = reader.clone();
    let mut same = |asked: &Request, reply: Reply| {
        assert!(reader.take(asked, reply.clone()).is_none(), "{reply:?}");
        assert_eq!(reader.rows(), before.rows());
        assert_eq!(reader.next(), before.next());
    };
    same(&late, delta(11, 2, &["x"]));
    same(&late, snapshot("run", 11, 0, &["x"]));
    if let Some(older) = older {
        let rows = rows(&["a", "b"]);
        same(&older, Reply::Older { first: 0, rows });
    }
    // The same place in another agent's conversation.
    let other = Request {
        target: target("b"),
        ..before.next()
    };
    same(&other, snapshot("run", 13, 0, &["x"]));
    let asked = before.next();
    same(&asked, delta(11, 2, &["a step back"]));
    same(&asked, delta(13, 9, &["a gap"]));
    same(&asked, Reply::Rejected(Reject::Busy));
    let Reply::Delta { turn, at, rows, .. } = delta(13, 2, &["x"]) else {
        return;
    };
    let through = cursor("another run", 13);
    same(
        &asked,
        Reply::Delta {
            through,
            turn,
            at,
            rows,
        },
    );
}

#[test]
fn a_session_that_restarted_gives_it_anew_wherever_it_counts() {
    for at in [0, 10, 99] {
        let mut reader = reader();
        let asked = reader.next();
        assert!(
            reader
                .take(&asked, snapshot("another run", at, 0, &["a"]))
                .is_some()
        );
        assert_eq!(reader.rows(), rows(&["a"]));
    }
}

/// Another machine can send any number. One that no row can have is refused, and
/// what is here stays.
#[test]
fn a_full_reply_at_places_that_no_row_can_have_is_refused() {
    let mut reader = Reader::new(target("a"));
    let asked = reader.next();
    for first in [usize::MAX, usize::MAX - 1] {
        let all = snapshot("run", 10, first, &["c", "d"]);
        assert_eq!(reader.take(&asked, all), None, "{first}");
    }
    assert_eq!(reader.at(), None);
}

#[test]
fn older_rows_at_places_that_no_row_can_have_are_refused() {
    let mut reader = reader();
    let asked = reader.older();
    assert!(asked.is_some());
    for first in [usize::MAX, usize::MAX - 1] {
        let rows = rows(&["a", "b"]);
        let above = Reply::Older { first, rows };
        let taken = asked.as_ref().and_then(|asked| reader.take(asked, above));
        assert_eq!(taken, None, "{first}");
    }
    assert_eq!((reader.first(), reader.rows().len()), (2, 3));
}

#[test]
fn a_change_at_places_that_no_row_can_have_is_refused() {
    let mut reader = Reader::new(target("a"));
    let asked = reader.next();
    // The last place that there is.
    let end = snapshot("run", 10, usize::MAX - 1, &["c"]);
    assert_eq!(reader.take(&asked, end), Some(Change::All));
    for at in [usize::MAX, usize::MAX - 1] {
        let asked = reader.next();
        let more = delta(11, at, &["d", "e"]);
        assert_eq!(reader.take(&asked, more), None, "{at}");
    }
    assert_eq!(reader.rows(), rows(&["c"]));
}
