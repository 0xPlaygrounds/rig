use super::{Model, Op, Sending, Went};
use crate::error::EndedBy;
use crate::link::{End, Lane, LaneEvent};
use crate::session::Limits;

/// The lane tables are kept once, as prose; the model is the table as code.
const CONTRACT: &str = include_str!("../../../CONTRACT.md");

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum L {
    Main,
    X,
    Y,
}

impl Lane for L {
    const MAIN: Self = L::Main;
}

const X: L = L::X;
const OPENED: Op<L> = Op::Event(X, LaneEvent::Opened);
const STOPPED: Op<L> = Op::Event(X, LaneEvent::Stopped(4));

/// The rows of the table whose header starts with `header`, each as its cells.
fn table(header: &str) -> Vec<Vec<&'static str>> {
    let lines = CONTRACT.lines();
    let rows = lines.skip_while(|line| !line.starts_with(header)).skip(2);
    rows.take_while(|line| line.starts_with('|'))
        .map(|row| row.trim_matches('|').split(" | ").map(str::trim).collect())
        .collect()
}

/// The cell of `row` in `column`, with the cell it refers to: "as `Open`"
/// is that row's cell too, and "the same" is the cell before it.
fn cell(rows: &[Vec<&str>], row: &[&str], column: usize) -> String {
    let own = row.get(column).copied().unwrap_or_default();
    let open = rows.iter().find(|row| row.first() == Some(&"`Open`"));
    match own {
        "the same" => cell(rows, row, column - 1),
        _ if own.starts_with("as `Open`") => {
            let open = open.and_then(|open| open.get(column)).unwrap_or(&"");
            format!("{own}; {open}")
        }
        _ => own.to_owned(),
    }
}

/// The sending half of `X`, and whether its receiving half is open.
fn halves(model: &Model<L>) -> (Option<Sending>, bool) {
    let held = model.held.iter().find(|held| held.lane == X);
    (
        held.map(|held| held.send),
        held.is_some_and(|held| held.hears),
    )
}

/// What `text` gets wrong about `op`, which took the model from `was` to
/// `now`. `text` says a thing with one fixed phrase, and says it exactly
/// when the model does it; `sends`: the table is the sending half's.
fn wrong(text: &str, op: Op<L>, was: &Model<L>, now: &Model<L>, sends: bool) -> Option<String> {
    // A phrase and whether the model did what it says.
    let mut says: Vec<(String, bool)> = Vec::new();
    let mut text = text.to_owned();
    match now.calls.get(was.calls.len()) {
        Some(Went::Ok) => says.push(("Err(".to_owned(), false)),
        Some(Went::Ended(by)) => {
            // The row of a half that is over names no one cause.
            text = text.replace("{ by }", &format!("{{ by: {by:?} }}"));
            says.push((format!("`Err(Ended {{ by: {by:?} }})`"), true));
        }
        Some(went) => says.push((format!("`Err({went:?})`"), true)),
        None => {}
    }
    let stepped = now.seen.len() > was.seen.len();
    let delivered = matches!(op, Op::Frame(_) | Op::Event(..));
    if delivered {
        says.push(("the machine sees".to_owned(), stepped));
    }
    let handed = now.ends.get(was.ends.len()..).unwrap_or_default();
    for name in ["Finish`", "Reset(c)`", "Stop(c)`"] {
        let hands = |(_, end): &(L, End)| format!("{end:?}").get(..4) == name.get(..4);
        says.push((format!("hands `End::{name}"), handed.iter().any(hands)));
    }
    says.push(("(`cleared`)".to_owned(), now.cleared > was.cleared));
    let queued = |model: &Model<L>| {
        let held = model.held.iter().find(|held| held.lane == X);
        held.map_or(0, |held| held.queue.len())
    };
    says.push(("queues the frame".to_owned(), queued(now) > queued(was)));
    let ((sent, heard), (sends_now, hears_now)) = (halves(was), halves(now));
    match (sends, sends_now) {
        (false, _) => says.push(("→ over".to_owned(), heard && !hears_now)),
        (true, now) if now == sent => says.push(("→ `".to_owned(), false)),
        (true, Some(Sending::Over(by))) => says.push((format!("→ `Over({by:?})`"), true)),
        (true, now) => says.push((format!("→ `{:?}`", now.unwrap_or(Sending::None)), true)),
    }
    let taken = now.taken.len() > was.taken.len();
    let quiet = !taken && handed.is_empty() && sends_now == sent;
    let starts = [
        ("dropped", delivered && !stepped),
        ("frames", taken),
        ("nothing", op == Op::Unblock(X) && quiet),
    ];
    let differs = |(said, does): &(&str, bool), has: bool| {
        (has != *does).then(|| format!("{said:?}: {does}"))
    };
    let misplaced = starts
        .iter()
        .find_map(|at| differs(at, text.starts_with(at.0)));
    let says = says.iter().map(|(phrase, does)| (phrase.as_str(), *does));
    misplaced.or(says
        .into_iter()
        .find_map(|said| differs(&said, text.contains(said.0))))
}

/// Check every cell of the table under `header`: each state is reached by
/// its operations with the lane blocked, and each column is one operation applied to it, with
/// room and at the limits. What a cell says before "Otherwise" is what a
/// limit does, and a cell without one says the same at the limits.
fn check(header: &str, states: &[(&str, Vec<Op<L>>)], columns: &[Op<L>]) {
    let (rows, sends) = (table(header), header.contains("`send`"));
    assert_eq!(
        rows.len(),
        states.len(),
        "{header}: its rows are the states"
    );
    for (name, reach) in states {
        let found = rows
            .iter()
            .find(|row| row.first().is_some_and(|first| first.starts_with(name)));
        let row = found.map(Vec::as_slice).unwrap_or_default();
        assert_eq!(row.len(), columns.len() + 1, "{header}: the row {name}");
        for (at, op) in columns.iter().enumerate() {
            let cell = cell(&rows, row, at + 1);
            let (limit, room) = match cell.split_once(". Otherwise ") {
                Some((limit, room)) => (Some(limit), room),
                None => (None, cell.as_str()),
            };
            // A `send_until` is read against the cell of `send`, and each limit is reached alone too.
            let until = matches!(op, Op::Send(_)).then_some(Op::SendUntil(X));
            let caps = [(false, false), (true, false), (false, true), (true, true)];
            for (op, (reliable, lanes)) in [*op]
                .into_iter()
                .chain(until)
                .flat_map(|op| caps.map(|at| (op, at)))
            {
                // At the limits no reliable frame is admitted and no lane beyond those the state holds.
                let mut limits = Limits::default();
                if reliable {
                    limits.reliable_frames = 0;
                }
                if lanes {
                    limits.lanes = 1 + usize::from(!reach.is_empty());
                }
                let mut was = Model::with_limits(&limits, 1);
                was.apply(Op::Block(X));
                reach.iter().for_each(|op| was.apply(*op));
                let mut now = was.clone();
                now.apply(op);
                // The cell says when a limit refuses, in two fixed phrases joined by "or" or by
                // "and": it is read, and what follows it is held to exactly when it is true.
                let met = |phrase: &str| match phrase {
                    "at the lane limit (`Limits::lanes`)" => lanes,
                    "`send` over the reliable limit" => reliable && matches!(op, Op::Send(_)),
                    _ => panic!("{header}: the row {name}: {phrase:?} is no limit"),
                };
                let tight = limit.is_some_and(|limit| {
                    let when = limit.split_once(": ").map_or(limit, |(when, _)| when);
                    let when = when.trim_start_matches("dropped ");
                    match when.split_once(", and ") {
                        Some((one, other)) => met(one) && met(other),
                        None => when.split(", or ").any(met),
                    }
                });
                let text = limit.filter(|_| tight).unwrap_or(room);
                let wrong = wrong(text, op, &was, &now, sends);
                let what =
                    format!("{header}: the row {name}, {op:?}, at the limits: {reliable} {lanes}");
                assert!(wrong.is_none(), "{what}: {text:?} {wrong:?}");
            }
        }
    }
}

/// Each state of a sending half: its row, the operations that reach it
/// with one frame queued, and the state after it. A state added to the
/// model has no arm here until it has a row.
fn sending(state: Option<Sending>) -> Option<(&'static str, Vec<Op<L>>, Option<Sending>)> {
    let queued = [Op::SendUntil(X)];
    let after = |op: Op<L>| queued.into_iter().chain([op]).collect();
    Some(match state {
        None => ("not open", Vec::new(), Some(Sending::Open)),
        Some(Sending::Open) => ("`Open`", queued.to_vec(), Some(Sending::Finishing)),
        Some(Sending::Finishing) => ("`Finishing`", after(Op::Finish(X)), Some(Sending::Stopped)),
        Some(Sending::Stopped) => (
            "`Stopped`",
            after(STOPPED),
            Some(Sending::Over(EndedBy::Reset)),
        ),
        Some(Sending::Over(_)) => ("`Over(by)`", after(Op::Reset(X)), Some(Sending::None)),
        // A lane only the peer sends on has no sending half, and no row.
        Some(Sending::None) => return None,
    })
}

#[test]
fn the_lane_tables_of_the_contract_say_what_the_model_does_in_every_cell() {
    let (mut states, mut state) = (Vec::new(), None);
    while let Some((row, reach, next)) = sending(state) {
        let mut model = Model::<L>::default();
        model.apply(Op::Block(X));
        reach.iter().for_each(|op| model.apply(*op));
        assert_eq!(halves(&model).0, state, "{row} is not reached by {reach:?}");
        states.push((row, reach));
        state = next;
    }
    let columns = [
        Op::Send(X),
        Op::Finish(X),
        Op::Reset(X),
        STOPPED,
        Op::Unblock(X),
    ];
    check("| State | `send`", &states, &columns);
    // A receiving half is open or not, on a lane that is held or not.
    let states = [
        ("not open", Vec::new()),
        ("open", vec![OPENED]),
        ("over", vec![OPENED, Op::Stop(X)]),
    ];
    let finished = Op::Event(X, LaneEvent::Finished);
    let columns = [Op::Frame(X), OPENED, finished, Op::Stop(X)];
    check("| State | The edge delivers a frame", &states, &columns);
    // A lane end that waits for the edge counts against the lane limit until the hand-over.
    let limits = Limits {
        lanes: 3,
        ..Limits::default()
    };
    for end in [End::Stop(9), End::Reset(9)] {
        let mut model = Model::<L>::with_limits(&limits, 1);
        model.apply(Op::Send(X));
        let waits = [model.ended(X, end), model.send(L::Y, false)];
        model.apply(Op::Unblock(X));
        let after = model.send(L::Y, false);
        assert_eq!(
            (waits, after),
            ([Went::Ok, Went::Full], Went::Ok),
            "{end:?}"
        );
    }
}

#[test]
fn the_byte_limits_of_the_model_multiply_nothing_so_no_frame_size_overflows_them() {
    let limits = Limits {
        reliable_frames: 2,
        reliable_bytes: usize::MAX,
        expirable_bytes: usize::MAX,
        ..Limits::default()
    };
    let mut model = Model::<L>::with_limits(&limits, usize::MAX);
    let ops = [Op::Block(X), Op::Send(X), Op::Send(X), Op::SendUntil(X)];
    ops.iter().for_each(|op| model.apply(*op));
    // One frame is the whole byte limit: a second is over it, and a second expirable one evicts the first.
    model.apply(Op::SendUntil(X));
    assert_eq!(model.calls, [Went::Ok, Went::Full, Went::Ok, Went::Ok]);
    assert_eq!((model.queued(true), model.evicted), (1, 1));
}

#[test]
fn the_ends_the_model_lets_out_are_a_log_and_clearing_it_changes_nothing_the_lane_limit_counts() {
    let mut model = Model::<L>::default();
    for op in [Op::Send(X), Op::Reset(X), Op::Stop(X)] {
        model.apply(op);
    }
    assert_eq!(model.ends.len(), 2);
    model.ends.clear();
    model.apply(Op::Send(L::Y));
    assert_eq!(model.calls.last(), Some(&Went::Ok));
}
