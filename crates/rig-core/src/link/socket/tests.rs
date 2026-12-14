use std::ops::ControlFlow;
use std::sync::Mutex;
use std::task::Waker;
use std::time::Duration;

use futures::executor::block_on;

use super::*;
use crate::http_client::Error;
use crate::kit::Manual;
use crate::link::{Ordered, Protocol, Sole};
use crate::session::{Input, LinkSession, Machine, Tx};

struct Text;

impl Protocol for Text {
    type Dial = ();
    type Up = String;
    type Down = String;
    type Lane = Sole;
    type Mode = Ordered;
}

/// Sends what it is told, closes when told, and reports what it read.
struct Relay;

enum Ask {
    Say(&'static str),
    Close(Option<Close>),
}

impl Machine for Relay {
    type Link = Text;
    type Command = Ask;
    type Event = String;

    fn step(
        &mut self,
        _now: Duration,
        input: Input<Ask, Text>,
        out: &mut Tx<Text, String>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        match input {
            Input::Command(Ask::Say(text)) => out.send(Sole, text.to_owned())?,
            Input::Command(Ask::Close(status)) => out.close(status),
            Input::Frame(Sole, text) => out.emit(text)?,
            Input::Opened(meta) => {
                out.emit(format!(
                    "{:?} {:?}",
                    meta.status,
                    meta.headers
                        .and_then(|headers| headers.get("x-id").cloned())
                ))?;
            }
            Input::Closed(status) => {
                out.emit(format!("{status:?}"))?;
                return Ok(ControlFlow::Break(()));
            }
            Input::Failed(error) => return Err(error),
            Input::Datagram(_) | Input::Lane(..) | Input::Tick => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

/// What the machine is told of the handshake: its status and a header.
const OPENED: &str = r#"Some(101) Some("req_1")"#;

/// A socket that reads `frames`, then ends or stays open, and records what it is sent.
fn socket(
    frames: Vec<Result<Frame, Error>>,
    ends: bool,
) -> (LinkSession<Relay>, Arc<Mutex<Vec<Frame>>>) {
    let sent = Arc::new(Mutex::new(Vec::new()));
    let sink = futures::sink::unfold(sent.clone(), |sent, frame| async move {
        sent.lock().expect("lock").push(frame);
        Ok(sent)
    });
    let frames = stream::iter(frames);
    let socket = WebSocket {
        status: http::StatusCode::SWITCHING_PROTOCOLS,
        headers: [("x-id".parse(), "req_1".parse())]
            .into_iter()
            .filter_map(|(name, value)| Some((name.ok()?, value.ok()?)))
            .collect(),
        sink: Box::pin(sink),
        stream: match ends {
            true => Box::pin(frames),
            false => Box::pin(frames.chain(stream::pending())),
        },
    };
    (LinkSession::from_opened(Relay, opened(socket)), sent)
}

fn closes(sent: &Mutex<Vec<Frame>>) -> Vec<Frame> {
    let sent = sent.lock().expect("lock");
    let closes = sent.iter().filter(|frame| matches!(frame, Frame::Close(_)));
    closes.cloned().collect()
}

fn status(code: u16, reason: &str) -> CloseFrame {
    let reason = reason.to_owned();
    CloseFrame { code, reason }
}

/// The session's events after `turns` turns, and how the last turn went.
fn turns(
    session: &mut LinkSession<Relay>,
    turns: usize,
) -> (Vec<String>, Result<ControlFlow<()>, ProviderError>) {
    let clock = Manual::default();
    let mut last = Ok(ControlFlow::Continue(()));
    for _ in 0..turns {
        last = block_on(session.turn(&clock));
    }
    (std::iter::from_fn(|| session.event()).collect(), last)
}

/// `session.close`, on a thread the test can leave behind: a close that
/// never settles fails here, and hangs nothing.
fn close(session: LinkSession<Relay>) -> Result<Relay, ProviderError> {
    let (done, closed) = std::sync::mpsc::channel();
    std::thread::spawn(move || done.send(block_on(session.close(&Manual::default()))));
    let closed = closed.recv_timeout(Duration::from_secs(10));
    closed.expect("the close settles: the link recorded its stream's end")
}

#[test]
fn any_sequence_of_closes_makes_at_most_one_close_frame_and_none_after_the_peers() {
    let asks = [None, Some(Close::new(1000, "done"))];
    for peer in [false, true] {
        for first in &asks {
            for second in &asks {
                for third in &asks {
                    let closes = Closes::default();
                    closes.peer.store(peer, Relaxed);
                    let made = [first, second, third].map(|ask| closes.local(ask.clone()));
                    let frames = made
                        .iter()
                        .filter(|made| matches!(made, Ok(Some(_))))
                        .count();
                    let what = format!("peer {peer}: {first:?} {second:?} {third:?} gave {made:?}");
                    assert_eq!(frames, usize::from(!peer), "{what}");
                    assert!(
                        matches!(made.first(), Some(Ok(_))) || first.is_some(),
                        "{what}"
                    );
                    // A status is sent or refused, never dropped in silence.
                    for (ask, made) in [first, second, third].iter().zip(&made).skip(1) {
                        assert_eq!(ask.is_some(), made.is_err(), "{what}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_status_a_close_frame_cannot_carry_is_refused() {
    let long = "r".repeat(124);
    // RFC 6455 section 7.4: a code below 1000 or above 4999, a reserved one,
    // and the three that only report an end that sent no frame.
    let codes = [65_536, 999, 1004, 1005, 1006, 1015, 1016, 2999, 5000];
    let codes = codes.map(|code| Close::new(code, ""));
    for refused in codes.into_iter().chain([Close::new(1000, long)]) {
        let closes = Closes::default();
        let made = closes.local(Some(refused.clone()));
        let after = closes.local(None);
        assert!(matches!(after, Ok(Some(Frame::Close(None)))), "{after:?}");
        let unsupported = LinkError::unsupported("a close status this websocket cannot carry");
        assert_eq!(
            made.err().map(|error| error.to_string()),
            Some(ProviderError::from(unsupported).to_string()),
            "{refused:?}"
        );
    }
    for code in [1000, 1003, 1007, 1014, 3000, 4000, 4999] {
        let made = Closes::default().local(Some(Close::new(code, "r".repeat(123))));
        assert!(matches!(made, Ok(Some(Frame::Close(Some(_))))), "{code}");
    }
}

#[test]
fn text_reaches_the_machine_and_control_frames_do_not() {
    let frames = vec![
        Ok(Frame::Ping("p".into())),
        Ok(Frame::Text("one".to_owned())),
        Ok(Frame::Pong("p".into())),
        Ok(Frame::Binary("two".into())),
        Ok(Frame::Close(Some(status(1001, "away")))),
    ];
    let (mut session, sent) = socket(frames, false);
    let (events, last) = turns(&mut session, 4);
    let closed = format!("{:?}", Some(Close::new(1001, "away")));
    assert_eq!(events, [OPENED, "one", "two", closed.as_str()]);
    assert!(matches!(last, Ok(ControlFlow::Break(()))));
    assert!(sent.lock().expect("lock").is_empty());
}

#[test]
fn a_close_with_no_status_sends_one_close_frame_after_the_frames() {
    let (mut session, sent) = socket(vec![Ok(Frame::Close(None))], false);
    assert!(session.command(Duration::ZERO, Ask::Say("last")).is_ok());
    assert!(close(session).is_ok());
    let sent = sent.lock().expect("lock").clone();
    assert_eq!(sent, [Frame::Text("last".to_owned()), Frame::Close(None)]);
}

#[test]
fn a_close_with_a_status_sends_that_one_close_frame() {
    let (mut session, sent) = socket(vec![Ok(Frame::Close(None))], false);
    let asked = Ask::Close(Some(Close::new(1000, "done")));
    assert!(session.command(Duration::ZERO, asked).is_ok());
    assert!(close(session).is_ok());
    assert_eq!(closes(&sent), [Frame::Close(Some(status(1000, "done")))]);
}

#[test]
fn a_close_after_the_peers_close_sends_no_close_frame_and_refuses_a_status() {
    for asked in [None, Some(Close::new(1000, "done"))] {
        let (mut session, sent) = socket(vec![Ok(Frame::Close(None))], false);
        let (_, last) = turns(&mut session, 2);
        assert!(matches!(last, Ok(ControlFlow::Break(()))));
        let refused = asked.is_some();
        if let Some(status) = asked {
            session.tx.close(Some(status));
        }
        let closed = close(session);
        assert_eq!(closed.is_err(), refused);
        assert_eq!(closes(&sent), []);
    }
}

#[test]
fn a_close_the_sink_held_back_is_not_sent_once_the_peers_close_was_read() {
    let (sender, mut sent) = futures::channel::mpsc::channel(0);
    let failed = |error| Error::transient(std::io::Error::other(error));
    let closes = Arc::new(Closes::default());
    let mut up = Up {
        sink: Box::pin(futures::SinkExt::sink_map_err(sender, failed)),
        closes: closes.clone(),
        owed: None,
    };
    let (mut up, cx) = (Pin::new(&mut up), &mut Context::from_waker(Waker::noop()));
    assert!(up.as_mut().poll_ready(cx).is_ready());
    assert!(
        up.as_mut()
            .start_send(Outgoing::Frame("held".into()))
            .is_ok()
    );
    assert!(up.as_mut().poll_close(cx).is_pending(), "no room yet");
    // The reading half reads the peer's close, which the backend answered.
    closes.peer.store(true, Relaxed);
    assert_eq!(block_on(sent.next()), Some(Frame::Text("held".into())));
    assert!(up.as_mut().poll_close(cx).is_ready());
    assert_eq!(block_on(sent.next()), None, "no close frame followed");
}

/// A close frame the sink had no room for is sent once it has, and once
/// only, however often the close is polled.
#[test]
fn a_close_the_sink_held_back_is_sent_once_when_there_is_room() {
    let (sender, mut sent) = futures::channel::mpsc::channel(0);
    let failed = |error| Error::transient(std::io::Error::other(error));
    let mut up = Up {
        sink: Box::pin(futures::SinkExt::sink_map_err(sender, failed)),
        closes: Arc::new(Closes::default()),
        owed: None,
    };
    let (mut up, cx) = (Pin::new(&mut up), &mut Context::from_waker(Waker::noop()));
    assert!(up.as_mut().poll_ready(cx).is_ready());
    let held = Outgoing::Frame("held".into());
    assert!(up.as_mut().start_send(held).is_ok());
    assert!(up.as_mut().poll_close(cx).is_pending(), "no room yet");
    assert_eq!(block_on(sent.next()), Some(Frame::Text("held".into())));
    for _ in 0..2 {
        let closed = up.as_mut().poll_close(cx);
        assert!(matches!(closed, Poll::Ready(Ok(()))), "{closed:?}");
    }
    assert_eq!(block_on(sent.next()), Some(Frame::Close(None)));
    assert_eq!(block_on(sent.next()), None, "one close frame");
}

#[test]
fn an_end_with_no_close_frame_is_truncated_before_this_sides_close_and_the_links_end_after() {
    let (mut session, _) = socket(vec![Ok(Frame::Text("one".to_owned()))], true);
    let (events, last) = turns(&mut session, 3);
    assert_eq!(events, [OPENED, "one"]);
    assert!(matches!(last, Err(ProviderError::Truncated)), "{last:?}");

    let (session, sent) = socket(Vec::new(), true);
    assert!(close(session).is_ok());
    assert_eq!(closes(&sent), [Frame::Close(None)]);
}

#[test]
fn a_read_error_and_a_binary_message_that_is_not_text_fail_the_link() {
    let failures = [
        Err(Error::transient(std::io::Error::other("reset"))),
        Ok(Frame::Binary(vec![0xff].into())),
    ];
    for failure in failures {
        let (mut session, sent) = socket(vec![failure], false);
        let (_, last) = turns(&mut session, 2);
        assert!(
            matches!(
                last,
                Err(ProviderError::Http(_) | ProviderError::Response(_))
            ),
            "{last:?}"
        );
        // A failed link is dropped: no close frame follows.
        assert!(close(session).is_err());
        assert_eq!(closes(&sent), []);
    }
}

/// The reader's budget counts inputs, and a ping is none: the adapter bounds them itself.
#[test]
fn a_flood_of_pings_yields_after_sixty_four() {
    use futures::SinkExt as _;
    let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (counted, sink) = (read.clone(), futures::sink::drain());
    let pings = stream::iter(0..10_000).map(move |_| {
        counted.fetch_add(1, Relaxed);
        Ok(Frame::Ping(Default::default()))
    });
    let socket = WebSocket {
        status: http::StatusCode::SWITCHING_PROTOCOLS,
        headers: http::HeaderMap::new(),
        sink: Box::pin(sink.sink_map_err(|never| match never {})),
        stream: Box::pin(pings.chain(stream::pending())),
    };
    let mut session = LinkSession::from_opened(Relay, opened::<Sole>(socket));
    let (clock, mut cx) = (Manual::default(), Context::from_waker(Waker::noop()));
    // The first poll that reads the socket stops at the bound, and asked to be polled again.
    for _ in 0..4 {
        if read.load(Relaxed) == 0 {
            let _ = session.poll_turn(&mut cx, &clock);
        }
    }
    assert_eq!(read.load(Relaxed), 64);
    let _ = session.poll_turn(&mut cx, &clock);
    assert_eq!(read.load(Relaxed), 128, "and after every 64 more");
}
