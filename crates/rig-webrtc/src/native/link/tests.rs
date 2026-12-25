use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::task::Waker;
use std::time::Duration;

use rig_core::kit::Manual;
use rig_core::session::Clock;
use rig_core::wasm_compat::WasmBoxedFuture;

use super::*;
use crate::native::peer::Peer;
use crate::native::stack::tests::answered;

/// The read track of a connection that answered an offer, on `time`.
fn track(time: impl Clock + 'static) -> Subscribe {
    let (stack, ..) = answered();
    Subscribe::new(Shared::new(Peer::new(Box::new(time), |_| stack)))
}

/// A clock at zero until it is set, and then at the last time there is.
/// Its timers never fire.
#[derive(Clone, Default)]
struct Last(Arc<AtomicBool>);

impl Clock for Last {
    fn now(&self) -> Duration {
        match self.0.load(Relaxed) {
            true => Duration::MAX,
            false => Duration::ZERO,
        }
    }

    fn wait_until(&self, _: Duration) -> WasmBoxedFuture<'static, ()> {
        Box::pin(std::future::pending())
    }
}

#[test]
fn a_clock_past_what_the_platform_can_represent_fails_the_connection_for_good() {
    let clock = Last::default();
    let mut track = track(clock.clone());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(Pin::new(&mut track).poll_recv(&mut cx).is_pending());
    clock.0.store(true, Relaxed);
    for _ in 0..2 {
        let read = Pin::new(&mut track).poll_recv(&mut cx);
        assert!(matches!(read, Poll::Ready(Err(_))));
    }
}

#[test]
fn a_track_with_no_lane_left_refuses_the_stop_that_needs_the_next() {
    let mut track = track(Manual::default());
    track.lane = Heard(u64::MAX);
    let stopped = Pin::new(&mut track).end(Heard(u64::MAX), End::Stop(0));
    assert!(stopped.is_err(), "{stopped:?}");
    assert_eq!((track.lane, track.announced), (Heard(u64::MAX), true));
}

/// Whether `answer` is the connection's failure, a clock out of range, and nothing else.
fn clock<T>(answer: Poll<Result<T, ProviderError>>) -> bool {
    matches!(answer, Poll::Ready(Err(error)) if format!("{error:?}").contains("Clock"))
}

#[test]
fn every_call_of_every_link_answers_with_the_connections_failure() {
    let (stack, ..) = answered();
    let shared = Shared::new(Peer::new(Box::new(Manual::default()), |_| stack));
    let frame = Audio::new(crate::Codec::Pcmu, 0, [0; 4]);
    shared.with(|peer| {
        peer.stack.state.audio.push_back(frame.clone());
        peer.stack.state.messages.push_back("held".to_owned());
        peer.stack.state.fail(Error::Clock);
    });
    let channel = Channel::new(shared.clone(), None);
    let mut channel = ChannelLink(channel, PhantomData::<fn(rig_core::link::Sole)>);
    let mut publish = Publish::new(shared.clone());
    let mut subscribe = Subscribe::new(shared.clone());
    let (mut cx, status) = (Context::from_waker(Waker::noop()), Close::new(1000, ""));
    let (sole, sent, heard) = (rig_core::link::Sole::MAIN, Sent(0), Heard(0));
    let mut wrong = Vec::new();
    // One row for each call of a link: the calls every link has, then its sends.
    macro_rules! calls {
        ($name:literal, $link:expr, $lane:expr $(, $frame:expr)*) => {
            let mut row = |call: &str, failed: bool| {
                if !failed {
                    wrong.push(format!("{} {call}", $name));
                }
            };
            row("recv", clock(Pin::new(&mut $link).poll_recv(&mut cx)));
            row("ready", clock(Pin::new(&mut $link).poll_ready(&mut cx, $lane)));
            row("flush", clock(Pin::new(&mut $link).poll_flush(&mut cx)));
            for close in [None, Some(&status)] {
                row("close", clock(Pin::new(&mut $link).poll_close(&mut cx, close)));
            }
            for how in [End::Finish, End::Reset(0), End::Stop(0)] {
                row("end", clock(Poll::Ready(Pin::new(&mut $link).end($lane, how))));
            }
            $(row("send", clock(Poll::Ready(Pin::new(&mut $link).start_send($lane, $frame))));)*
        };
    }
    calls!("channel", channel, sole, "text".to_owned(), String::new());
    calls!("publish", publish, sent, frame.clone());
    calls!("subscribe", subscribe, heard);
    assert!(wrong.is_empty(), "{wrong:?}");
    // A stop that failed moved no lane and dropped nothing.
    assert_eq!((subscribe.lane, subscribe.announced), (Heard(0), true));
    assert_eq!(shared.with(|peer| peer.stack.state.audio.len()), 1);
    // What the channel held is not read ahead of the failure.
    assert!(!channel.holds());
}

/// A channel that shut before its opening looked fails the opening, even
/// when the same drive saw it open first.
#[test]
fn a_channel_that_shut_before_it_opened_fails_its_opening() {
    for open in [false, true] {
        let (stack, ..) = answered();
        let shared = Shared::new(Peer::new(Box::new(Manual::default()), |_| stack));
        shared.with(|peer| (peer.stack.state.open, peer.stack.state.shut) = (open, true));
        let mut opening = Channel::new(shared, None).opening::<rig_core::link::Sole>();
        let opened = Pin::new(&mut opening).poll(&mut Context::from_waker(Waker::noop()));
        assert!(
            matches!(&opened, Poll::Ready(Err(error)) if format!("{error:?}").contains("Closed")),
            "open {open}: {:?}",
            opened.map(|opened| opened.map(drop))
        );
    }
}

/// A channel that opened, took messages and shut in one drive opens, and
/// its reader takes every message before the close.
#[test]
fn a_channel_that_shut_holding_messages_opens_and_gives_them_first() {
    let (stack, ..) = answered();
    let shared = Shared::new(Peer::new(Box::new(Manual::default()), |_| stack));
    shared.with(|peer| {
        let state = &mut peer.stack.state;
        (state.open, state.shut) = (true, true);
        state.messages.extend(["one".to_owned(), "two".to_owned()]);
    });
    let mut cx = Context::from_waker(Waker::noop());
    let mut opening = Channel::new(shared.clone(), None).opening::<rig_core::link::Sole>();
    let opened = Pin::new(&mut opening).poll(&mut cx);
    assert!(matches!(opened, Poll::Ready(Ok(_))), "the opening failed");
    let channel = Channel::new(shared, None);
    let mut link = ChannelLink(channel, PhantomData::<fn(rig_core::link::Sole)>);
    let sole = rig_core::link::Sole::MAIN;
    for expected in ["one", "two"] {
        let read = Pin::new(&mut link).poll_recv(&mut cx);
        assert!(
            matches!(&read, Poll::Ready(Ok(Recv::Frame(lane, text))) if *lane == sole && text == expected),
            "expected {expected}"
        );
    }
    let read = Pin::new(&mut link).poll_recv(&mut cx);
    assert!(matches!(read, Poll::Ready(Ok(Recv::Closed(None)))));
}
