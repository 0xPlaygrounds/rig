use super::*;

const BYS: [By; 3] = [By::Finish, By::Close, By::Status];
const CALLS: [Call; 4] = [
    Call::Offer,
    Call::Flush,
    Call::Close { status: true },
    Call::Close { status: false },
];

fn states() -> Vec<Up> {
    let mut all = vec![Up::Finishing, Up::Dropped];
    for unflushed in [false, true] {
        all.extend([Up::Open { unflushed }, Up::Owed { unflushed }]);
    }
    all.extend(BYS.map(Up::Shutting));
    all.extend(BYS.map(Up::Closed));
    all
}

/// Every lane end: the first is the one a folded link has.
fn ends() -> Vec<(bool, End)> {
    let hows = [End::Finish, End::Reset(3), End::Stop(3)];
    let all = [true, false].map(|main| hows.map(|how| (main, how)));
    all.into_iter().flatten().collect()
}

fn asks() -> Vec<Ask> {
    let mut all = vec![Ask::Frame, Ask::StatusTaken, Ask::Failed];
    all.extend(CALLS.map(Ask::Call));
    all.extend(CALLS.map(Ask::Flushed));
    all.extend(CALLS.map(Ask::Shut));
    all.extend(ends().into_iter().map(|(main, how)| Ask::End { main, how }));
    all
}

/// Whether the sink may still be given a frame, said apart from [`Up::on`].
fn takes(state: Up) -> bool {
    matches!(state, Up::Open { .. } | Up::Owed { .. })
}

/// Whether the sink's shutdown began, or its status went.
fn began(state: Up) -> bool {
    matches!(state, Up::Shutting(_) | Up::Closed(_))
}

fn unflushed(state: Up) -> bool {
    matches!(
        state,
        Up::Open { unflushed: true } | Up::Owed { unflushed: true }
    )
}

fn refused(act: Do) -> bool {
    matches!(act, Do::Refuse(_))
}

/// Whether `act` asks anything of the sink.
fn touches(act: Do) -> bool {
    matches!(
        act,
        Do::Ready | Do::Flush | Do::Status | Do::Shut | Do::Push
    )
}

#[test]
fn every_state_answers_every_question() {
    let (states, asks) = (states(), asks());
    assert_eq!((states.len(), asks.len()), (12, 21));
    for state in states {
        for ask in &asks {
            let (next, act) = state.on(*ask);
            let at = format!("{state:?} asked {ask:?}: {next:?}, {act:?}");
            // A sink that failed, or closed, is asked nothing; one that is shutting, only to close.
            if matches!(state, Up::Dropped | Up::Closed(_)) {
                assert!(!touches(act), "{at}");
            }
            if began(state) {
                assert!(!matches!(act, Do::Ready | Do::Flush | Do::Status), "{at}");
                assert!(began(next) || next == Up::Dropped, "{at}");
            }
            // An error is the one way to `Dropped`, and there is no way back.
            let dropped = state == Up::Dropped || *ask == Ask::Failed;
            assert_eq!(next == Up::Dropped, dropped, "{at}");
            let call = matches!(*ask, Ask::Call(_) | Ask::Frame | Ask::End { .. });
            assert!(!(call && refused(act)) || next == state, "{at}");
            match *ask {
                // May a frame be offered: only to a sink no finish and no close began to shut.
                Ask::Call(Call::Offer) => {
                    let want = match (takes(state), unflushed(state)) {
                        (true, true) => Do::Flush,
                        (true, false) => Do::Ready,
                        (false, _) => act,
                    };
                    assert_eq!((act, next), (want, state), "{at}");
                    assert_eq!(refused(act), !takes(state), "{at}");
                }
                Ask::Frame => {
                    assert_eq!(refused(act), !takes(state), "{at}");
                    assert_eq!(takes(state), act == Do::Done && unflushed(next), "{at}");
                    assert_eq!(takes(next), takes(state), "{at}");
                }
                // May a flush be polled: not once a shutdown began. A finish's shutdown is the flush's.
                Ask::Call(Call::Flush) => {
                    let want = match state {
                        Up::Open { .. } | Up::Owed { .. } | Up::Finishing => Do::Flush,
                        Up::Shutting(By::Finish) => Do::Push,
                        Up::Shutting(_) | Up::Closed(_) => Do::Done,
                        Up::Dropped => act,
                    };
                    assert_eq!((act, next), (want, state), "{at}");
                    assert_eq!(refused(act), state == Up::Dropped, "{at}");
                }
                // Is a status still owed, and what a close does next.
                Ask::Call(Call::Close { status: true }) => {
                    let want = match state {
                        Up::Open { unflushed } | Up::Owed { unflushed } => {
                            (Do::Status, Up::Owed { unflushed })
                        }
                        Up::Shutting(By::Status) => (Do::Shut, state),
                        Up::Closed(By::Status) => (Do::Drain, state),
                        _ => (act, state),
                    };
                    assert_eq!((act, next), want, "{at}");
                    let carried = takes(state)
                        || matches!(state, Up::Shutting(By::Status) | Up::Closed(By::Status));
                    assert_eq!(refused(act), !carried, "{at}");
                }
                Ask::Call(Call::Close { status: false }) => {
                    let want = match state {
                        Up::Open { .. } => (Do::Shut, Up::Shutting(By::Close)),
                        Up::Finishing => (Do::Shut, Up::Shutting(By::Finish)),
                        Up::Shutting(_) => (Do::Shut, state),
                        Up::Closed(_) => (Do::Drain, state),
                        // A status that is owed is not dropped by a close without one.
                        Up::Owed { .. } | Up::Dropped => (act, state),
                    };
                    assert_eq!((act, next), want, "{at}");
                    let owed = matches!(state, Up::Owed { .. } | Up::Dropped);
                    assert_eq!(refused(act), owed, "{at}");
                }
                // An end other than `finish(MAIN)` is refused, by name, in every state.
                Ask::End { main, how } => {
                    let want = match (how, main) {
                        (End::Finish, true) => None,
                        (End::Reset(_), true) => Some("reset of the main lane on a folded link"),
                        (End::Finish, false) => Some("finish on a folded lane"),
                        (End::Reset(_), false) => Some("reset on a folded lane"),
                        (End::Stop(_), _) => Some("stop on a folded lane"),
                    };
                    match want {
                        Some(what) => assert_eq!((act, next), (Do::Refuse(what), state), "{at}"),
                        None => {
                            assert_eq!(refused(act), state == Up::Dropped, "{at}");
                            assert!(!takes(next) && !touches(act), "{at}");
                            assert_eq!(began(next), began(state), "{at}");
                        }
                    }
                }
                // What the sink did is taken only where the sink was asked for it.
                Ask::Flushed(call) => {
                    let asked = takes(state) || state == Up::Finishing;
                    assert_eq!(act == Do::Refuse(UNASKED), !asked, "{at}");
                    assert!(!asked || !unflushed(next), "{at}");
                    if asked && call == Call::Flush {
                        let shuts = state == Up::Finishing;
                        assert_eq!(act, if shuts { Do::Push } else { Do::Done }, "{at}");
                        assert_eq!(next == Up::Shutting(By::Finish), shuts, "{at}");
                    }
                }
                Ask::StatusTaken => {
                    let want = match state {
                        Up::Owed { .. } => (Do::Shut, Up::Shutting(By::Status)),
                        _ => (Do::Refuse(UNASKED), state),
                    };
                    assert_eq!((act, next), want, "{at}");
                }
                Ask::Shut(_) => match state {
                    Up::Shutting(by) => assert_eq!(next, Up::Closed(by), "{at}"),
                    _ => assert_eq!((act, next), (Do::Refuse(UNASKED), state), "{at}"),
                },
                Ask::Failed => assert_eq!(act, Do::Done, "{at}"),
            }
        }
    }
}

/// A sink that only records what it was asked, kept apart from [`Up`].
#[derive(Default, Debug)]
struct Sink {
    /// A frame was given and no flush returned since.
    dirty: bool,
    /// It took the close status.
    status: bool,
    /// Its close was polled; it closed; it failed.
    shutting: bool,
    closed: bool,
    failed: bool,
    /// A finish of the main lane was accepted while it was open.
    finished: bool,
}

impl Sink {
    /// What every request of the sink keeps.
    fn asked(&self, what: &str) -> Result<(), String> {
        match (self.failed, self.closed) {
            (true, _) => Err(format!("{what} asked of a sink that failed")),
            (_, true) => Err(format!("{what} asked of a sink that closed")),
            _ => Ok(()),
        }
    }

    /// What every request but the sink's close keeps.
    fn open(&self, what: &str) -> Result<(), String> {
        self.asked(what)?;
        match (self.status, self.shutting) {
            (true, _) => Err(format!("{what} after the close status")),
            (_, true) => Err(format!("{what} after the sink's shutdown began")),
            _ => Ok(()),
        }
    }
}

/// How one poll of the sink goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Polled {
    Ready,
    Pending,
    Failed,
}

/// How a call ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ended {
    Done,
    /// The sink may be given a frame now.
    Ready,
    Pending,
    Refused,
    Failed,
    /// The close has only the peer's end to wait for.
    Drained,
}

/// One call, done on `sink` as the link does it: each step [`Up::on`] names, reported back.
fn drive(
    up: &mut Up,
    sink: &mut Sink,
    call: Call,
    polls: &mut impl FnMut() -> Polled,
) -> Result<Ended, String> {
    let mut ask = Ask::Call(call);
    loop {
        let (next, act) = up.on(ask);
        *up = next;
        let polled = match act {
            Do::Refuse(_) => return Ok(Ended::Refused),
            Do::Done => return Ok(Ended::Done),
            Do::Drain => return Ok(Ended::Drained),
            Do::Ready | Do::Flush | Do::Status => {
                sink.open(&format!("{act:?}"))?;
                polls()
            }
            Do::Shut | Do::Push => {
                sink.asked("a close")?;
                sink.shutting = true;
                polls()
            }
        };
        match polled {
            // A flush does not wait for a finish's shutdown.
            Polled::Pending if act == Do::Push => return Ok(Ended::Done),
            Polled::Pending => return Ok(Ended::Pending),
            Polled::Failed => {
                sink.failed = true;
                *up = up.on(Ask::Failed).0;
                return Ok(Ended::Failed);
            }
            Polled::Ready => {}
        }
        ask = match act {
            Do::Ready => return Ok(Ended::Ready),
            Do::Flush => {
                sink.dirty = false;
                Ask::Flushed(call)
            }
            Do::Status if sink.finished => {
                return Err("a status for a sink a finish is closing".into());
            }
            Do::Status => {
                sink.status = true;
                Ask::StatusTaken
            }
            Do::Shut | Do::Push => {
                sink.closed = true;
                Ask::Shut(call)
            }
            Do::Refuse(_) | Do::Done | Do::Drain => return Err("no poll to report".into()),
        };
    }
}

/// Calls chosen by `seed` on one sending side, with a sink that is ready,
/// pending or failing by the seed too. The first rule broken, if any.
fn run(seed: u64, len: usize) -> Result<(), String> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move |below: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) % below
    };
    // A close keeps the status of its first call, as a session's does.
    let status = next(2) == 0;
    let (mut up, mut sink) = (Up::Open { unflushed: false }, Sink::default());
    for at in 0..len {
        let (choice, other) = (next(10), next(5) as usize);
        let mut polls = || match next(12) {
            0 => Polled::Failed,
            1..=4 => Polled::Pending,
            _ => Polled::Ready,
        };
        let before = up;
        let fail = |what: &str| Err(format!("call {at} ({choice}) in {before:?}: {what}"));
        let shut = sink.finished || sink.status || sink.shutting || sink.failed;
        match choice {
            // A frame: offered, and given when the sink is ready.
            0..=3 => match drive(&mut up, &mut sink, Call::Offer, &mut polls) {
                Err(what) => return fail(&what),
                Ok(Ended::Ready) if shut => return fail("a frame offered to a shut sink"),
                Ok(Ended::Ready) => {
                    let (after, act) = up.on(Ask::Frame);
                    if act != Do::Done || sink.dirty {
                        return fail("a frame behind one that is not flushed");
                    }
                    (up, sink.dirty) = (after, true);
                }
                Ok(Ended::Refused) if !shut => return fail("an open sink refused a frame"),
                Ok(_) => {}
            },
            4 | 5 => match drive(&mut up, &mut sink, Call::Flush, &mut polls) {
                Err(what) => return fail(&what),
                Ok(Ended::Done) if sink.dirty && !sink.shutting => {
                    return fail("a flush done with a frame not flushed");
                }
                Ok(Ended::Refused) if !sink.failed => return fail("a flush refused"),
                Ok(_) => {}
            },
            6 => {
                let how = End::Finish;
                let (after, act) = up.on(Ask::End { main: true, how });
                if refused(act) != sink.failed {
                    return fail("a finish of the main lane refused");
                }
                // A finish after the close's status, or its shutdown, changes nothing.
                (up, sink.finished) = (after, sink.finished || !shut);
            }
            7 => {
                let Some((main, how)) = ends().get(1 + other).copied() else {
                    return fail("no such end");
                };
                let (after, act) = up.on(Ask::End { main, how });
                if after != before || !refused(act) {
                    return fail("an end a socket has not read as done");
                }
            }
            _ => {
                let owed = status && !sink.status;
                match drive(&mut up, &mut sink, Call::Close { status }, &mut polls) {
                    Err(what) => return fail(&what),
                    Ok(Ended::Drained) if !sink.closed || (status && !sink.status) => {
                        return fail("a close settling with the sink open or its status unsaid");
                    }
                    // Only a status that cannot go, or a sink that failed, refuses a close.
                    Ok(Ended::Refused) if !sink.failed && !(owed && sink.finished) => {
                        return fail("a close that owed nothing was refused");
                    }
                    Ok(Ended::Done | Ended::Ready) => return fail("a close that did not close"),
                    Ok(_) => {}
                }
                if sink.shutting && status && !sink.status && !sink.finished {
                    return fail("the sink's shutdown began with its status owed");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn generated_calls_hand_a_sink_nothing_after_its_status_or_once_its_shutdown_began() {
    for seed in 0..40_000 {
        assert_eq!(run(seed, 14), Ok(()), "seed {seed}");
    }
}
