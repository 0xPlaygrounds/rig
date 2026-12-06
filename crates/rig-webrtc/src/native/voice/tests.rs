use std::task::{Context, Poll, Waker};

use rig_core::kit::{Manual, Memory, permute};
use rig_core::link::{End, Recv};
use rig_core::live::{LiveChannel, LiveLane};
use rig_core::session::{Clock, Session};

use super::*;
use crate::Codec;

/// The machine of a channel of events beside the tracks: it sends what it
/// is asked and emits what it reads.
struct Events;

impl Machine for Events {
    type Link = LiveChannel;
    type Command = String;
    type Event = String;

    fn step(
        &mut self,
        _: Duration,
        input: Input<String, LiveChannel>,
        out: &mut Tx<LiveChannel, String>,
    ) -> Turn {
        match input {
            Input::Command(text) => out.send(LiveLane::Control, text)?,
            Input::Frame(_, text) => out.emit(text)?,
            other => return ended(other),
        }
        Ok(ControlFlow::Continue(()))
    }
}

fn frame(time: u64) -> Audio {
    Audio::new(Codec::Pcmu, time, vec![0xff; 160])
}

fn turn<M: Machine>(session: &mut Session<M>, clock: &Manual) -> Poll<Turn> {
    session.poll_turn(&mut Context::from_waker(Waker::noop()), clock)
}

/// A channel and two tracks as three links, turned in the order `seed`
/// chooses: the sent track takes nothing and the read one delivers nothing
/// until the end. What each link was handed and each session told.
fn apart(seed: u64) -> (Vec<String>, usize, u64, Vec<u64>, Vec<String>) {
    let (clock, links) = (
        Manual::default(),
        (
            Memory::<LiveChannel>::default(),
            Memory::<Published>::default(),
            Memory::<Subscribed>::default(),
        ),
    );
    let mut events = Session::from_opened(Events, links.0.ordered());
    let mut mic = Session::from_opened(Microphone, links.1.ordered());
    let mut speaker = Session::from_opened(Speaker::default(), links.2.ordered());
    links.1.script().blocked.push(Sent::MAIN);
    let turns = |events: &mut Session<Events>,
                 mic: &mut Session<Microphone>,
                 speaker: &mut Session<Speaker>,
                 round: u64| {
        for at in rig_core::kit::interleave(seed + round, vec![vec![0], vec![1], vec![2]]) {
            let _pending = match at {
                0 => turn(events, &clock).is_ready(),
                1 => turn(mic, &clock).is_ready(),
                _ => turn(speaker, &clock).is_ready(),
            };
        }
    };
    // A track that takes no frame holds back the microphone, and not the events.
    for time in 0..10 {
        assert!(mic.command(clock.now(), frame(time * 160)).is_ok());
    }
    assert!(events.command(clock.now(), "cut".to_owned()).is_ok());
    turns(&mut events, &mut mic, &mut speaker, 0);
    let first: Vec<String> = links
        .0
        .script()
        .sent
        .iter()
        .map(|(_, text)| text.clone())
        .collect();
    assert_eq!(
        (first.as_slice(), links.1.script().sent.len()),
        (&["cut".to_owned()][..], 0)
    );
    // What waited too long is dropped and counted, and what is offered next goes.
    clock.advance(MIC_STALE + Duration::from_millis(1));
    assert!(mic.command(clock.now(), frame(1_600)).is_ok());
    links.1.script().blocked.clear();
    // The other track is one way so far: nothing was read, and nothing failed.
    assert!(speaker.command(clock.now(), Hush).is_ok());
    turns(&mut events, &mut mic, &mut speaker, 1);
    let arrive = |lane: u64, time: u64| Recv::Frame(Heard(lane), frame(time));
    links
        .2
        .script()
        .inbound
        .extend([arrive(0, 0), arrive(0, 160)]);
    links
        .0
        .script()
        .inbound
        .push_back(Recv::Frame(LiveLane::Control, "said".to_owned()));
    turns(&mut events, &mut mic, &mut speaker, 2);
    turns(&mut events, &mut mic, &mut speaker, 3);
    assert!(speaker.command(clock.now(), Hush).is_ok());
    assert!(speaker.command(clock.now(), Hush).is_ok());
    let next = Recv::Lane(Heard(1), rig_core::link::LaneEvent::Opened);
    links.2.script().inbound.extend([next, arrive(1, 320)]);
    turns(&mut events, &mut mic, &mut speaker, 4);
    turns(&mut events, &mut mic, &mut speaker, 5);
    let heard = std::iter::from_fn(|| speaker.event()).map(|frame| frame.time);
    let stops = links.2.script().ends.clone();
    assert_eq!(
        stops,
        [(Heard(0), End::Stop(0))],
        "a lane is stopped once, and only one that was read"
    );
    let sent = links
        .1
        .script()
        .sent
        .iter()
        .map(|(_, frame)| frame.time)
        .collect::<Vec<_>>();
    assert_eq!(sent, [1_600]);
    (
        first,
        sent.len(),
        mic.stats().expired,
        heard.collect(),
        std::iter::from_fn(|| events.event()).collect(),
    )
}

#[test]
fn the_events_and_the_tracks_are_links_apart_in_every_order_of_their_turns() {
    assert_eq!(permute(0..24, apart), Ok(()));
    let (_, _, expired, heard, told) = apart(0);
    assert_eq!(
        (expired, heard, told),
        (10, vec![0, 160, 320], vec!["said".to_owned()])
    );
}

#[test]
fn a_track_ends_with_the_connection_and_a_status_it_cannot_carry_fails_it() {
    let clock = Manual::default();
    let over = |close: Option<rig_core::link::Close>| {
        let link = Memory::<Subscribed>::default();
        link.script().inbound.push_back(Recv::Closed(close));
        let mut speaker = Session::from_opened(Speaker::default(), link.ordered());
        // The first turn is the link's opening.
        let _opened = turn(&mut speaker, &clock);
        turn(&mut speaker, &clock)
    };
    assert!(matches!(
        over(None),
        Poll::Ready(Ok(ControlFlow::Break(())))
    ));
    let status = rig_core::link::Close::new(1011, "gone");
    assert!(
        matches!(over(Some(status)), Poll::Ready(Err(ProviderError::Response(reason))) if reason == "gone")
    );
}
