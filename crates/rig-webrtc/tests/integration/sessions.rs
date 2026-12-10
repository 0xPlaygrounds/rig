//! Two connections back to back in memory, through sessions.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::time::Duration;

use rig_core::ProviderError;
use rig_core::error::LinkError;
use rig_core::link::{Close, Sole};
use rig_core::session::{Clock, LinkSession};
use rig_webrtc::{Codec, Error, Heard, Microphone, Sent};

use crate::support::{
    Cut, Play, Say, Seat, Side, Talk, Turns, World, cause, close, connect, connect_through, edges,
    frames, heard, run, settle,
};

#[test]
fn messages_and_audio_go_both_ways() {
    let mut w = World::new().up();
    for agreed in [&w.a.codecs, &w.b.codecs] {
        assert!(
            agreed.len() == 2 && agreed.contains(&Codec::Pcmu) && agreed.contains(&Codec::Pcma)
        );
    }
    assert_eq!(w.a.talk.session.machine().id.as_deref(), Some("call-7"));

    w.a.talk.tell(w.clock.now(), Say::Text("from a".into()));
    w.b.talk.tell(w.clock.now(), Say::Text("from b".into()));
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 4);
    w.b.mic.play(w.clock.now(), Codec::Pcma, 11, 3);
    w.settle();

    assert_eq!(w.b.talk.events(), ["from a"]);
    assert_eq!(w.a.talk.events(), ["from b"]);
    let (at_b, at_a) = (w.b.ear.events(), w.a.ear.events());
    assert_eq!(heard(&at_b), [1, 2, 3, 4]);
    assert_eq!(heard(&at_a), [11, 12, 13]);
    for (lane, frame) in &at_b {
        assert_eq!(
            (*lane, frame.codec, frame.after_loss),
            (Heard(0), Codec::Pcmu, false)
        );
    }
    assert!(
        at_a.iter()
            .all(|(_, frame)| frame.codec == Codec::Pcma && !frame.after_loss)
    );
    // Media time is the sender's, 160 ticks a frame at 8 kHz.
    let steps = at_b.windows(2).map(|pair| pair[1].1.time - pair[0].1.time);
    assert!(steps.eq([160, 160, 160]));
}

#[test]
fn frames_offered_before_the_transport_is_up_wait_in_the_session_and_arrive() {
    let mut w = World::new();
    assert_eq!(
        w.net.wires().moved(),
        0,
        "no packet leaves before a link is polled"
    );
    w.a.talk.tell(w.clock.now(), Say::Text("early".into()));
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 3);
    // The track's link is open at once, and not ready: the stack would drop the frames.
    settle(&w.clock, &mut [&mut w.a.mic]);
    assert_eq!(
        (
            w.a.mic.session.pending(Sent(0)),
            w.a.mic.session.stats().taken
        ),
        (3, 0)
    );

    let mut w = w.up();
    w.settle();
    assert_eq!(
        (
            w.a.mic.session.pending(Sent(0)),
            w.a.mic.session.stats().taken
        ),
        (0, 3)
    );
    assert_eq!(heard(&w.b.ear.events()), [1, 2, 3]);
    assert_eq!(w.b.talk.events(), ["early"]);
}

#[test]
fn a_stop_drops_what_the_edge_holds_and_what_follows_is_the_next_lane() {
    let mut w = World::new().up();
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 4);
    // The speaker's session is not turned: its frames wait at the edge.
    let [a, b, c] = w.a.seats();
    settle(&w.clock, &mut [a, b, c, &mut w.b.talk]);
    w.b.ear.tell(w.clock.now(), Cut);
    settle(&w.clock, &mut [&mut w.b.ear]);
    assert!(
        w.b.ear.events().is_empty(),
        "nothing of the lane that was stopped"
    );

    w.a.mic.play(w.clock.now(), Codec::Pcmu, 5, 3);
    w.settle();
    let after = w.b.ear.events();
    assert_eq!(heard(&after), [5, 6, 7]);
    assert!(
        after
            .iter()
            .all(|(lane, frame)| *lane == Heard(1) && !frame.after_loss)
    );
    assert_eq!(
        w.b.counters.unread(),
        0,
        "a stop is not a drop for want of a reader"
    );
}

#[test]
fn a_reset_of_a_published_lane_reaches_the_peer_only_as_a_new_talk_spurt() {
    let mut w = World::new().up();
    let play = |w: &mut World, first, count| {
        w.a.mic.play(w.clock.now(), Codec::Pcmu, first, count);
        w.settle();
    };
    play(&mut w, 1, 3);
    w.a.mic.tell(w.clock.now(), Play::Cut);
    play(&mut w, 4, 3);
    let at_b = w.b.ear.events();
    assert_eq!(heard(&at_b), [1, 2, 3, 4, 5, 6], "a packet sent is sent");
    assert!(
        at_b.iter().all(|(lane, _)| *lane == Heard(0)),
        "the peer's lanes are not this side's"
    );
    let spurts = at_b.iter().map(|(_, frame)| frame.spurt);
    assert!(spurts.eq([true, false, false, true, false, false]));
    assert_eq!(w.a.mic.session.stats().taken, 6);

    // Two lanes open at once: every change of lane is a spurt, also back to one that sent before.
    w.a.mic.tell(w.clock.now(), Play::Lane(2));
    play(&mut w, 7, 1);
    w.a.mic.tell(w.clock.now(), Play::Lane(1));
    play(&mut w, 8, 2);
    let spurts = w.b.ear.events().into_iter().map(|(_, frame)| frame.spurt);
    assert!(spurts.eq([true, true, false]));
}

#[test]
fn a_lost_frame_is_marked_on_the_next_one_and_the_track_goes_on() {
    let mut w = World::new().up();
    w.net.wires().lose = vec![3];
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 6);
    // The stack waits for the missing packet before it gives up on it.
    w.run(Duration::from_secs(3));
    let at_b = w.b.ear.events();
    assert_eq!(heard(&at_b), [1, 2, 4, 5, 6]);
    let marked = at_b.iter().map(|(_, frame)| frame.after_loss);
    assert!(marked.eq([false, false, true, false, false]));
    assert!(
        at_b.iter().all(|(lane, _)| *lane == Heard(0)),
        "a loss ends no lane"
    );
    assert!(w.b.ear.end.is_none() && w.a.mic.end.is_none());
}

#[test]
fn media_nobody_reads_is_capped_counted_and_marked() {
    // A cap of none is taken as one.
    for (cap, first) in [(3, 6), (0, 8)] {
        let mut w = World::with(|a, b| (a, b.unread(cap, 1 << 20))).up();
        w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 8);
        let [a, b, c] = w.a.seats();
        settle(&w.clock, &mut [a, b, c, &mut w.b.talk]);
        assert_eq!(w.b.counters.unread(), u64::from(first) - 1);

        w.settle();
        let kept = w.b.ear.events();
        assert_eq!(heard(&kept), Vec::from_iter(first..=8));
        let marked = kept.iter().map(|(_, frame)| frame.after_loss);
        assert!(marked.eq((first..=8).map(|frame| frame == first)));
        assert!(
            w.b.talk.end.is_none(),
            "the session that was turned went on"
        );
    }
}

#[test]
fn messages_nobody_reads_fail_the_connection_past_the_cap() {
    let mut w = World::with(|a, b| (a, b.unread(500, 100))).up();
    for _ in 0..3 {
        w.a.talk.tell(w.clock.now(), Say::Text("x".repeat(60)));
    }
    let [a, b, c] = w.a.seats();
    settle(&w.clock, &mut [a, b, c, &mut w.b.ear]);
    w.settle();
    for failure in [w.b.talk.failure(), w.b.mic.failure(), w.b.ear.failure()] {
        assert!(matches!(failure, Error::Unread(100)), "{failure}");
    }
}

#[test]
fn messages_wait_in_the_session_while_the_channel_is_full() {
    let mut w = World::new().up();
    w.net.wires().cut = true;
    for at in 0..40 {
        w.a.talk.tell(
            w.clock.now(),
            Say::Text(format!("{at:02}{}", "x".repeat(50_000))),
        );
    }
    w.settle();
    let (held, taken) = (
        w.a.talk.session.pending(Sole),
        w.a.talk.session.stats().taken,
    );
    assert!(
        held > 0 && taken > 0 && held as u64 + taken == 40,
        "{held} held, {taken} taken"
    );
    assert!(w.a.talk.end.is_none());

    w.net.wires().cut = false;
    w.run(Duration::from_secs(8));
    let read = w.b.talk.events();
    let order = read.iter().map(|text| text[..2].parse::<usize>().unwrap());
    assert!(order.eq(0..40), "{} messages", read.len());
}

fn closes(dialing: bool) {
    let World { clock, a, b, .. } = World::new().up();
    let (mut closing, mut other) = if dialing { (a, b) } else { (b, a) };
    closing
        .talk
        .tell(clock.now(), Say::Text("last words".into()));
    let Side {
        talk,
        mut mic,
        mut ear,
        ..
    } = closing;
    let [d, e, f] = other.seats();
    close(talk.session, &clock, &mut [&mut mic, &mut ear, d, e, f]).unwrap();

    assert_eq!(
        other.talk.events(),
        ["last words"],
        "what was queued went before the close"
    );
    // One connection, one end: it reaches every session on it, on both sides.
    assert!(mic.ended() && ear.ended());
    assert!(other.talk.ended() && other.mic.ended() && other.ear.ended());
}

#[test]
fn a_close_by_the_side_that_dialed_ends_every_session_in_order() {
    closes(true);
}

#[test]
fn a_close_by_the_side_that_answered_ends_every_session_in_order() {
    closes(false);
}

#[test]
fn a_track_session_closes_alone_and_the_connection_stays() {
    let World {
        clock, a, mut b, ..
    } = World::new().up();
    let Side {
        mut talk,
        mic,
        mut ear,
        ..
    } = a;
    let [d, e, f] = b.seats();
    close(mic.session, &clock, &mut [&mut talk, &mut ear, d, e, f]).unwrap();
    let [d, e, f] = b.seats();
    close(ear.session, &clock, &mut [&mut talk, d, e, f]).unwrap();
    talk.tell(clock.now(), Say::Text("still here".into()));
    let [d, e, f] = b.seats();
    settle(&clock, &mut [&mut talk, d, e, f]);
    assert_eq!(b.talk.events(), ["still here"]);
    assert!(talk.end.is_none() && b.mic.end.is_none());
}

#[test]
fn a_dropped_peer_is_a_closed_one_to_its_peer() {
    let World {
        clock, mut a, b, ..
    } = World::new().up();
    drop(b);
    // No time passes: the drop wrote the close, and it is on the wire.
    settle(&clock, &mut a.seats());
    assert!(a.talk.ended() && a.mic.ended() && a.ear.ended());
    // The link the peer ended is still this side's to close, and nothing is owed on it.
    close(a.talk.session, &clock, &mut []).unwrap();
}

#[test]
fn a_frame_offered_after_the_connection_ended_is_refused() {
    let World {
        clock, mut a, b, ..
    } = World::new().up();
    drop(b);
    // Only the control session is turned: it reads the end, and the tracks have not yet.
    settle(&clock, &mut [&mut a.talk]);
    assert!(a.talk.ended());
    a.mic.play(clock.now(), Codec::Pcmu, 1, 1);
    settle(&clock, &mut [&mut a.mic]);
    assert!(matches!(a.mic.failure(), Error::Closed));
}

#[test]
fn pinned_a_microphone_frame_that_expired_before_the_offer_leaves_the_end_in_order() {
    for early in [0, 1] {
        let (_net, clock, dialing, answering) = edges();
        let (a, b) = connect(dialing, answering).unwrap();
        let mut talk = Seat::new(LinkSession::new(Talk::default(), a.channel.opening()));
        let mut mic = Seat::new(LinkSession::new(Microphone, a.publish.opening()));
        let mut b = Side::of(b);
        let [x, y, z] = b.seats();
        run(&clock, &mut [&mut talk, x, y, z], Duration::from_secs(1));
        drop(b);
        settle(&clock, &mut [&mut talk]);
        mic.tell(clock.now(), frames(Codec::Pcmu, 1, 1).remove(0));
        // At its deadline the session drops the frame and offers nothing; before it, the offer is refused.
        clock.set(clock.now() + rig_core::live::MIC_STALE - Duration::from_millis(early));
        settle(&clock, &mut [&mut mic]);
        assert!(mic.ended() != (early > 0 && matches!(mic.failure(), Error::Closed)));
    }
}

#[test]
fn a_peer_that_goes_silent_fails_every_session() {
    let World {
        net,
        clock,
        mut a,
        b,
    } = World::new().up();
    net.wires().cut = true;
    run(&clock, &mut a.seats(), Duration::from_secs(60));
    for failure in [a.talk.failure(), a.mic.failure(), a.ear.failure()] {
        assert!(matches!(failure, Error::Lost), "{failure}");
    }
    drop(b);
}

#[test]
fn a_connection_nobody_polls_does_nothing_and_goes_on_when_polled_again() {
    let mut w = World::new().up();
    let moved = |w: &World| w.net.wires().moved();
    let before = moved(&w);
    w.clock.set(w.clock.now() + Duration::from_secs(40));
    assert_eq!(
        moved(&w),
        before,
        "no check, no report: nothing runs between polls"
    );
    w.a.talk
        .tell(w.clock.now(), Say::Text("after the gap".into()));
    w.run(Duration::from_secs(1));
    assert_eq!(w.b.talk.events(), ["after the gap"]);
    assert!(w.a.talk.end.is_none() && w.b.talk.end.is_none());
}

#[test]
fn a_side_that_is_not_polled_is_lost_to_the_one_that_is() {
    let World {
        clock,
        mut a,
        mut b,
        ..
    } = World::new().up();
    let began = clock.now();
    while a.talk.end.is_none() {
        run(&clock, &mut a.seats(), Duration::from_secs(1));
        assert!(
            clock.now() - began < Duration::from_secs(60),
            "the peer's silence is never noticed"
        );
    }
    let noticed = clock.now() - began;
    assert!(
        (15..30).contains(&noticed.as_secs()),
        "{noticed:?} is not this stack's patience"
    );
    assert!(matches!(a.talk.failure(), Error::Lost));
    // The side that was away finds the connection gone, however it is told.
    drop(a);
    settle(&clock, &mut b.seats());
    assert!(b.talk.end.is_some());
}

#[test]
fn a_poll_of_one_session_wakes_the_one_it_made_something_ready_for() {
    let mut w = World::new().up();
    w.net.wires().quiet = true;
    let before = w.b.ear.woken.count();
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 1);
    settle(&w.clock, &mut w.a.seats());
    assert_eq!(w.b.ear.woken.count(), before, "this wire wakes nobody");

    // The control session reads the socket, and the frame is the speaker's.
    w.b.talk.wake();
    settle(&w.clock, &mut [&mut w.b.talk]);
    assert!(w.b.ear.woken.count() > before);
    settle(&w.clock, &mut [&mut w.b.ear]);
    assert_eq!(heard(&w.b.ear.events()), [1]);

    // And the other way: the speaker's poll reads a message for the control session.
    let before = w.b.talk.woken.count();
    w.a.talk
        .tell(w.clock.now(), Say::Text("for control".into()));
    settle(&w.clock, &mut w.a.seats());
    w.b.ear.wake();
    settle(&w.clock, &mut [&mut w.b.ear]);
    assert!(w.b.talk.woken.count() > before);
}

#[test]
fn sessions_of_one_task_are_woken_through_their_one_waker() {
    let mut w = World::new().up();
    // One task polls both: the speaker first, which waits, then the control session.
    w.b.ear.woken = w.b.talk.woken.clone();
    w.settle();
    w.net.wires().quiet = true;
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 1);
    settle(&w.clock, &mut w.a.seats());
    let before = w.b.talk.woken.count();
    w.b.talk.wake();
    settle(&w.clock, &mut [&mut w.b.talk]);
    assert!(
        w.b.talk.woken.count() > before,
        "the task is polled again, or the frame waits for the next packet"
    );
}

#[test]
fn a_failure_a_closing_session_finds_itself_fails_that_close() {
    // Whichever poll of the close reads the message: each has a budget, and junk spends it.
    for spent in 0..4 {
        let mut w = World::with(|a, b| (a, b.unread(500, 100))).up();
        w.settle();
        w.net.wires().junk(1, spent * 64);
        w.a.talk.tell(w.clock.now(), Say::Text("x".repeat(200)));
        settle(&w.clock, &mut w.a.seats());
        // No session of this side was polled since: the track's close reads the socket itself.
        let closed = close(w.b.mic.session, &w.clock, &mut []);
        let failure = closed.as_ref().err().and_then(cause);
        let unread = w.net.wires().waiting(1);
        assert!(
            matches!(failure, Some(Error::Unread(100))) || (closed.is_ok() && unread > 0),
            "{spent}: {failure:?} with {unread} packets unread"
        );
        assert!(spent > 0 || closed.is_err());
    }
}

#[test]
fn a_poll_that_spent_its_budget_and_is_done_wakes_a_session_that_can_go_on() {
    let mut w = World::new().up();
    w.settle();
    // More than a poll's budget arrives, and wakes nobody: the last reader did not wait.
    w.net.wires().quiet = true;
    w.net.wires().junk(1, 1024);
    let before = w.b.talk.woken.count();
    close(w.b.mic.session, &w.clock, &mut []).unwrap();
    assert!(
        w.net.wires().waiting(1) > 0,
        "the close left packets unread"
    );
    assert!(
        w.b.talk.woken.count() > before,
        "nobody is left to read them"
    );
}

#[test]
fn a_due_timer_is_not_starved_by_a_socket_that_stays_readable() {
    let mut w = World::new().up();
    w.settle();
    w.clock.set(w.clock.now() + Duration::from_secs(10));
    w.net.wires().junk(1, 4096);
    // One turn of one session: its budget goes to packets, and the time is still told.
    Turns::poll(&mut w.b.talk, &w.clock);
    let unread = w.net.wires().waiting(1);
    let sent = w.net.wires().waiting(0);
    assert!(unread > 0, "the socket is still readable");
    assert!(sent > 0, "ten seconds late, the stack has a check to send");
}

#[test]
fn a_track_whose_link_is_gone_keeps_no_frames() {
    let mut w = World::with(|a, b| (a, b.unread(3, 1 << 20))).up();
    close(w.b.ear.session, &w.clock, &mut []).unwrap();
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 8);
    let [d, e, f] = w.a.seats();
    settle(&w.clock, &mut [d, e, f, &mut w.b.talk]);
    assert_eq!(
        w.b.counters.unread(),
        0,
        "nothing is kept, so nothing is capped"
    );
    assert!(w.b.talk.end.is_none() && w.a.mic.end.is_none());
}

#[test]
fn what_a_peer_connection_cannot_carry_is_unsupported() {
    let unsupported = |end: &Option<Result<(), ProviderError>>| {
        matches!(
            end,
            Some(Err(ProviderError::Link(LinkError::Unsupported { .. })))
        )
    };
    // An empty message: the stack counts it in the channel's order and sends nothing.
    let mut w = World::new().up();
    w.a.talk.tell(w.clock.now(), Say::Text(String::new()));
    w.settle();
    assert!(unsupported(&w.a.talk.end));
    assert!(w.a.mic.ended() && w.a.ear.ended());
    // A close status.
    let mut w = World::new().up();
    let status = Close::new(1000, "bye");
    w.a.talk.tell(w.clock.now(), Say::Close(Some(status)));
    w.settle();
    assert!(unsupported(&w.a.talk.end));
    // The failed session was the channel's, so the connection closed: the tracks end in order.
    assert!(w.a.mic.ended() && w.a.ear.ended());
}

#[test]
fn a_message_over_the_peers_limit_fails_the_channel_and_closes_the_tracks() {
    let mut w = World::new().up();
    // A peer of this crate takes 256 KiB a message, and the channel's buffer has room for more.
    w.a.talk
        .tell(w.clock.now(), Say::Text("x".repeat(300 << 10)));
    w.settle();
    let failure = w.a.talk.failure();
    assert!(matches!(failure, Error::TooLarge(307_200)), "{failure}");
    // No error is the connection's: the channel's link is dropped, and that closes it in order.
    assert!(w.a.mic.ended() && w.a.ear.ended());

    // A microphone given one more frame after that end has it refused, and ends with that.
    let mut w = World::new().up();
    w.a.talk
        .tell(w.clock.now(), Say::Text("x".repeat(300 << 10)));
    settle(&w.clock, &mut [&mut w.a.talk]);
    assert!(matches!(w.a.talk.failure(), Error::TooLarge(_)));
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 1);
    w.settle();
    assert!(matches!(w.a.mic.failure(), Error::Closed) && w.a.ear.ended());
}

#[test]
fn a_close_after_the_peer_ended_with_a_message_unacknowledged_is_an_error() {
    let mut w = World::new().up();
    w.net.wires().cut = true;
    w.a.talk.tell(w.clock.now(), Say::Text("never read".into()));
    settle(&w.clock, &mut w.a.seats());
    w.net.wires().cut = false;
    drop(w.b);
    settle(&w.clock, &mut w.a.seats());
    assert!(w.a.talk.ended(), "the peer's end is an end in order");
    let closed = close(w.a.talk.session, &w.clock, &mut []);
    let failure = closed.as_ref().err().and_then(cause);
    assert!(matches!(failure, Some(Error::Closed)), "{failure:?}");
}

#[test]
fn pinned_a_close_after_the_peer_acknowledged_and_ended_is_ok_apart_and_closed_in_one_datagram() {
    for joined in [false, true] {
        let mut w = World::new().up();
        w.a.talk.tell(w.clock.now(), Say::Text("read".into()));
        settle(&w.clock, &mut w.a.seats());
        // Only the peer is turned, so its acknowledgement waits on the wire, and its close joins it.
        run(&w.clock, &mut w.b.seats(), Duration::from_millis(300));
        assert_eq!(w.b.talk.events(), ["read"]);
        drop(w.b);
        assert!(!joined || w.net.wires().join(0) == 2, "two records");
        settle(&w.clock, &mut w.a.seats());
        assert!(w.a.talk.ended(), "the peer's end is an end in order");
        let closed = close(w.a.talk.session, &w.clock, &mut []);
        let refused = matches!(closed.as_ref().err().and_then(cause), Some(Error::Closed));
        assert_eq!((closed.is_ok(), refused), (!joined, joined));
    }
}

#[test]
fn a_peers_end_reaches_a_session_with_a_frame_queued_after_what_the_edge_held() {
    for queued in [false, true] {
        let mut w = World::new().up();
        w.b.talk.tell(w.clock.now(), Say::Text("held".into()));
        w.b.talk.tell(w.clock.now(), Say::Text("too".into()));
        w.b.mic.play(w.clock.now(), Codec::Pcmu, 1, 1);
        settle(&w.clock, &mut w.b.seats());
        settle(&w.clock, &mut [&mut w.a.mic]);
        assert_eq!(w.net.wires().waiting(0), 0, "the edge holds all three");
        drop(w.b);
        if queued {
            w.a.talk.tell(w.clock.now(), Say::Text("queued".into()));
            w.a.ear.tell(w.clock.now(), Cut);
        }
        settle(&w.clock, &mut w.a.seats());
        let got = (w.a.talk.events(), heard(&w.a.ear.events()));
        // Queued, the channel's session is told what was held, in order, and then has its
        // frame's refusal; the stop drops what the track held.
        let closed = !w.a.talk.ended() && matches!(w.a.talk.failure(), Error::Closed);
        let frames = if queued { vec![] } else { vec![1] };
        assert_eq!(
            (closed, got),
            (queued, (vec!["held".into(), "too".into()], frames))
        );
        assert!(w.a.ear.ended() && w.a.mic.ended());
    }
}

#[test]
fn a_refusal_that_waited_for_what_the_edge_held_outlives_the_frame_it_was_for() {
    let mut w = World::new().up();
    w.b.talk.tell(w.clock.now(), Say::Text("held".into()));
    w.b.talk.tell(w.clock.now(), Say::Text("too".into()));
    settle(&w.clock, &mut w.b.seats());
    settle(&w.clock, &mut [&mut w.a.mic]);
    assert_eq!(w.net.wires().waiting(0), 0, "the edge holds both");
    drop(w.b);
    let until = w.clock.now() + Duration::from_millis(1);
    w.a.talk
        .tell(w.clock.now(), Say::Until("queued".into(), until));
    // One turn before the frame expires: it is refused, and the first message is read.
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let turned = w.a.talk.session.poll_turn(&mut cx, &w.clock);
    assert!(matches!(turned, std::task::Poll::Ready(Ok(flow)) if flow.is_continue()));
    w.clock.set(until);
    settle(&w.clock, &mut [&mut w.a.talk]);
    assert_eq!(w.a.talk.session.stats().expired, 1);
    assert_eq!(w.a.talk.events(), ["held", "too"]);
    assert!(matches!(w.a.talk.failure(), Error::Closed));
}

#[test]
fn a_close_with_a_frame_queued_after_the_peers_end_is_refused_at_once_and_reads_nothing() {
    let mut w = World::new().up();
    w.b.talk.tell(w.clock.now(), Say::Text("held".into()));
    settle(&w.clock, &mut w.b.seats());
    drop(w.b);
    settle(&w.clock, &mut [&mut w.a.mic]);
    assert!(w.a.mic.ended(), "this side knows of the end");
    w.a.talk.tell(w.clock.now(), Say::Text("queued".into()));
    let at = w.clock.now();
    let refused = close(w.a.talk.session, &w.clock, &mut [&mut w.a.mic]).err();
    assert!(matches!(
        refused.as_ref().and_then(cause),
        Some(Error::Closed)
    ));
    assert_eq!(w.clock.now(), at);
}

#[test]
fn pinned_a_channel_that_opened_and_ended_before_its_link_was_polled_opens_and_reads_what_it_held()
{
    let mut w = World::new();
    w.b.talk.tell(w.clock.now(), Say::Text("held".into()));
    // This side's channel is opened and ended by the turns of its tracks alone.
    for _ in 0..100 {
        let seats: &mut [&mut dyn Turns] = &mut [&mut w.a.mic, &mut w.a.ear, &mut w.b.talk];
        run(&w.clock, seats, Duration::from_millis(50));
        if w.b.talk.session.machine().opened && w.net.wires().waiting(0) == 0 {
            break;
        }
    }
    drop(w.b);
    settle(&w.clock, &mut [&mut w.a.mic, &mut w.a.ear]);
    assert!(w.a.mic.ended() && !w.a.talk.session.machine().opened);
    settle(&w.clock, &mut [&mut w.a.talk]);
    assert!(w.a.talk.session.machine().opened && w.a.talk.ended());
    assert_eq!(w.a.talk.events(), ["held"]);
}

#[test]
fn a_track_close_waits_for_a_frame_queued_before_the_transport_is_up() {
    let mut w = World::new();
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 1);
    let [d, e, f] = w.b.seats();
    close(w.a.mic.session, &w.clock, &mut [&mut w.a.talk, d, e, f]).unwrap();
    assert_eq!(heard(&w.b.ear.events()), [1]);
}

#[test]
fn a_close_that_waits_for_a_peer_that_went_ends_as_lost() {
    let mut w = World::new().up();
    w.net.wires().cut = true;
    w.a.talk.tell(w.clock.now(), Say::Text("never read".into()));
    run(&w.clock, &mut w.a.seats(), Duration::from_secs(12));
    assert!(w.a.talk.end.is_none());
    let lost = close(w.a.talk.session, &w.clock, &mut [&mut w.a.mic]).err();
    assert!(matches!(lost.as_ref().and_then(cause), Some(Error::Lost)));
}

#[test]
fn a_packet_the_socket_refuses_is_counted_and_a_socket_that_cannot_be_read_fails_every_session() {
    let mut w = World::new().up();
    w.net.wires().refuse = true;
    w.a.mic.play(w.clock.now(), Codec::Pcmu, 1, 2);
    w.settle();
    assert!(w.a.counters.unsent() >= 2 && w.a.mic.end.is_none());

    w.net.wires().refuse = false;
    w.net.wires().broken = true;
    w.a.ear.wake();
    w.settle();
    for failure in [w.a.talk.failure(), w.a.mic.failure(), w.a.ear.failure()] {
        assert!(matches!(failure, Error::Socket(_)), "{failure}");
    }
}

#[test]
fn the_answer_decides_the_codecs_and_a_frame_names_one_of_them() {
    let all = [Codec::Opus, Codec::Pcmu, Codec::Pcma];
    let mut w = World::with(|a, b| (a.codecs(all), b.codecs([Codec::Pcma, Codec::Opus]))).up();
    for agreed in [&w.a.codecs, &w.b.codecs] {
        assert!(
            agreed.len() == 2 && !agreed.contains(&Codec::Pcmu),
            "{agreed:?}"
        );
    }
    // Opus goes through as the bytes it is, on its 48 kHz clock.
    w.a.mic.play(w.clock.now(), Codec::Opus, 1, 2);
    w.settle();
    let at_b = w.b.ear.events();
    assert_eq!(heard(&at_b), [1, 2]);
    assert_eq!(
        (at_b[0].1.codec, at_b[1].1.time - at_b[0].1.time),
        (Codec::Opus, 960)
    );

    w.a.mic.play(w.clock.now(), Codec::Pcmu, 3, 1);
    w.settle();
    assert!(matches!(w.a.mic.failure(), Error::Codec(Codec::Pcmu)));
    assert!(
        w.a.talk.end.is_none(),
        "a frame the track refuses fails its own session only"
    );
}

#[test]
fn an_offer_with_no_codec_in_common_is_refused_by_the_side_that_answers() {
    let (_, _, dialing, answering) = edges();
    let refused = connect(
        dialing.codecs([Codec::Pcmu]),
        answering.codecs([Codec::Opus]),
    );
    // The dial fails with what its exchange said.
    let Err(Error::Exchange(refused)) = refused else {
        panic!("a connection with no codec");
    };
    assert!(matches!(cause(&refused), Some(Error::NoTrack)), "{refused}");
}

#[test]
fn a_description_without_the_track_both_ways_or_the_channel_is_no_connection() {
    let same = |sdp: String| sdp;
    let with = |from: &'static str, to: &'static str| {
        move |sdp: String| {
            assert!(sdp.contains(from), "no {from} in {sdp}");
            sdp.replace(from, to)
        }
    };
    let (audio, channel) = (
        ("m=audio 9 ", "m=audio 0 "),
        ("m=application 9 ", "m=application 0 "),
    );
    // What the answer says, the side that dialed refuses itself.
    let zeros = ("m=application 9 ", "m=application 00 ");
    let none = ("m=audio 9 ", "m=audio x ");
    for (from, to) in [
        audio,
        channel,
        zeros,
        ("m=audio 9 ", "m=audio 000 "),
        none,
        ("a=sendrecv", "a=recvonly"),
        ("PCMU", "PCMA"),
    ] {
        let (_, _, dialing, answering) = edges();
        let (dialing, answering) = (
            dialing.codecs([Codec::Pcmu]),
            answering.codecs([Codec::Pcmu]),
        );
        let refused = connect_through(dialing, answering, same, with(from, to));
        assert!(matches!(refused, Err(Error::NoTrack)), "{from}");
    }
    // What the offer says, the side that answers refuses, and that is the exchange's error.
    for (from, to) in [channel, zeros, none, ("a=sendrecv", "a=sendonly")] {
        let (_, _, dialing, answering) = edges();
        let refused = connect_through(dialing, answering, with(from, to), same);
        let Err(Error::Exchange(refused)) = refused else {
            panic!("a connection with {to}");
        };
        assert!(matches!(cause(&refused), Some(Error::NoTrack)), "{refused}");
    }
    // A direction counts only on the audio section's own lines: none there, or one for the whole
    // description, is no track both ways, as it is to the stack, which refuses to parse it.
    for session in ["", "a=sendrecv\r\n", "a=recvonly\r\n"] {
        let moved = |sdp: String| {
            assert_eq!(sdp.matches("a=sendrecv\r\n").count(), 1, "{sdp}");
            let sdp = sdp.replace("a=sendrecv\r\n", "");
            sdp.replacen("m=", &format!("{session}m="), 1)
        };
        let (_, _, dialing, answering) = edges();
        let refused = connect_through(dialing, answering, same, moved);
        assert!(matches!(refused, Err(Error::NoTrack)), "{session}");
        let (_, _, dialing, answering) = edges();
        let Err(Error::Exchange(refused)) = connect_through(dialing, answering, moved, same) else {
            panic!("a connection with {session:?} for the whole description");
        };
        assert!(matches!(cause(&refused), Some(Error::NoTrack)), "{refused}");
    }
}
