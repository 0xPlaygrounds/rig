use std::io;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Instant;

use str0m::change::{SdpAnswer, SdpOffer};
use str0m::channel::{ChannelConfig, Reliability};
use str0m::media::{Direction, MediaKind};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Input, Output, Rtc, RtcConfig, RtcError};

use super::{Stack, State};
use crate::{Error, Socket};

/// A socket that keeps what it was given and has nothing to read.
struct Kept(SocketAddr, Arc<Mutex<Vec<Vec<u8>>>>);

impl Socket for Kept {
    fn local(&self) -> SocketAddr {
        self.0
    }

    fn poll_recv(
        &mut self,
        _: &mut Context<'_>,
        _: &mut [u8],
    ) -> Poll<io::Result<(usize, SocketAddr)>> {
        Poll::Pending
    }

    fn send(&mut self, packet: &[u8], _: SocketAddr) -> io::Result<()> {
        self.1.lock().unwrap().push(packet.to_vec());
        Ok(())
    }
}

/// A stack that answered the offer of a second one, so it has a peer to
/// check, with what its socket was given and the time it was made.
pub(crate) fn answered() -> (Stack, Arc<Mutex<Vec<Vec<u8>>>>, Instant) {
    let (stack, sent, now, _) = offered(None);
    (stack, sent, now)
}

const HERE: &str = "10.0.0.1:4000";
const THERE: &str = "10.0.0.2:4000";

/// [`answered`], with the second stack: it offered a track and `channel`,
/// if any, and took the answer.
fn offered(channel: Option<ChannelConfig>) -> (Stack, Arc<Mutex<Vec<Vec<u8>>>>, Instant, Rtc) {
    let now = Instant::now();
    let (here, there) = (HERE.parse().unwrap(), THERE.parse().unwrap());
    let sent = Arc::new(Mutex::new(Vec::new()));
    let socket = Box::new(Kept(here, sent.clone()));
    let mut stack = Stack::new(RtcConfig::new().build(now), socket, State::new(1, 1), now);

    let mut other = RtcConfig::new().build(now);
    other.add_local_candidate(Candidate::host(there, "udp").unwrap());
    let mut changes = other.sdp_api();
    changes.add_media(MediaKind::Audio, Direction::SendRecv, None, None, None);
    channel.map(|channel| changes.add_channel_with_config(channel));
    let (offer, pending) = changes.apply().unwrap();
    let offer = SdpOffer::from_sdp_string(&offer.to_sdp_string()).unwrap();
    let answered = stack.act(|rtc| {
        rtc.add_local_candidate(Candidate::host(here, "udp").unwrap());
        rtc.sdp_api().accept_offer(offer)
    });
    let answer = SdpAnswer::from_sdp_string(&answered.unwrap().to_sdp_string()).unwrap();
    other.sdp_api().accept_answer(pending, answer).unwrap();
    (stack, sent, now, other)
}

fn packet(source: SocketAddr, destination: SocketAddr, bytes: &[u8]) -> Receive<'_> {
    let (proto, contents) = (Protocol::Udp, bytes.try_into().unwrap());
    Receive {
        proto,
        source,
        destination,
        contents,
    }
}

/// A link's frames are ordered and none is lost, so a channel the peer made
/// otherwise is not the connection's: it fails it.
#[test]
fn a_channel_the_peer_opened_unordered_or_partially_reliable_fails_the_connection() {
    let lossy = Reliability::MaxRetransmits { retransmits: 0 };
    let timed = Reliability::MaxPacketLifetime { lifetime: 10 };
    let (whole, plain) = (Reliability::Reliable, ChannelConfig::default());
    for (ordered, reliability) in [(true, whole), (false, whole), (true, lossy), (true, timed)] {
        let config = ChannelConfig {
            ordered,
            reliability,
            ..plain.clone()
        };
        let taken = config == plain;
        let (mut stack, sent, mut now, mut other) = offered(Some(config));
        let (here, there) = (HERE.parse().unwrap(), THERE.parse().unwrap());
        for _ in 0..500 {
            if stack.state.open || stack.state.failed.is_some() {
                break;
            }
            now += std::time::Duration::from_millis(10);
            stack.tick(now).unwrap();
            for bytes in std::mem::take(&mut *sent.lock().unwrap()) {
                let received = Input::Receive(now, packet(here, there, &bytes));
                other.handle_input(received).unwrap();
            }
            other.handle_input(Input::Timeout(now)).unwrap();
            loop {
                match other.poll_output().unwrap() {
                    Output::Timeout(_) => break,
                    Output::Transmit(sent) => {
                        let received = Input::Receive(now, packet(there, here, &sent.contents));
                        let _ = stack.act(|rtc| rtc.handle_input(received));
                    }
                    Output::Event(_) => {}
                }
            }
        }
        let refused = matches!(stack.state.failed, Some(Error::Unreliable));
        assert_eq!(
            (stack.state.open, refused),
            (taken, !taken),
            "{ordered} {reliability:?}"
        );
    }
}

/// The stack must be drained after every change before the next one. The
/// door does it: a change that makes the stack want to send has its packet
/// at the socket when the call returns, and the stack has nothing more to
/// say than the deadline the door kept.
#[test]
fn a_change_through_the_door_leaves_nothing_undrained() {
    let (mut stack, sent, now) = answered();
    assert!(
        sent.lock().unwrap().is_empty(),
        "nothing leaves before the first tick"
    );

    // A tick starts the connectivity checks.
    let later = now + std::time::Duration::from_millis(100);
    stack.tick(later).unwrap();
    assert!(
        !sent.lock().unwrap().is_empty(),
        "the check left in the call that caused it"
    );
    match stack.rtc.poll_output().unwrap() {
        Output::Timeout(at) => assert_eq!(at, stack.deadline()),
        more => panic!("the door left the stack with more to say: {more:?}"),
    }
}

/// A change the stack refuses fails the connection for every link, and what
/// the stack had to say by then is taken all the same.
#[test]
fn a_change_that_fails_is_drained_and_is_the_connections_failure() {
    let (mut stack, sent, now) = answered();
    let refused = stack.act(|rtc| {
        rtc.handle_input(Input::Timeout(now + std::time::Duration::from_millis(100)))?;
        Err::<(), _>(RtcError::RemoteSdp("refused".into()))
    });
    assert!(matches!(refused, Err(Error::Stack(_))));
    assert!(matches!(stack.state.failed, Some(Error::Stack(_))));
    assert!(!sent.lock().unwrap().is_empty(), "the check left");
}
