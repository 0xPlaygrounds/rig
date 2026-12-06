//! The crate on the targets it builds for.

mod audio;
mod error;
pub mod g711;
mod link;
mod net;
#[cfg(feature = "opus")]
#[cfg_attr(docsrs, doc(cfg(feature = "opus")))]
pub mod opus;
mod peer;
mod stack;

use std::future::Future;

use rig_core::ProviderError;
use rig_core::session::Clock;
use str0m::change::{SdpAnswer, SdpOffer};
use str0m::media::{Direction, MediaKind, Mid};
use str0m::{Candidate, Rtc, RtcConfig, RtcError};

pub use audio::{Audio, Codec, Heard, Published, Sent, Subscribed};
pub use error::Error;
pub use link::{Channel, Publish, Subscribe};
pub use net::{Socket, Udp};
pub use stack::Counters;

use peer::{Peer, Shared, Time};
use stack::{Stack, State};

/// What the caller's exchange gives back for an offer.
#[derive(Clone, Debug)]
pub struct Answer {
    /// The SDP answer.
    pub sdp: String,
    /// The id the answering side gave the connection, if it gave one. One
    /// that is not empty becomes the data channel link's request id.
    pub id: Option<String>,
}

/// One peer connection to be: its socket, its clock, and what its offer names.
pub struct WebRtc {
    socket: Box<dyn Socket>,
    time: Box<dyn Time>,
    codecs: Vec<Codec>,
    label: String,
    unread: (usize, usize),
}

impl WebRtc {
    /// A connection over `socket` whose timer is `clock`'s: give it the
    /// clock its sessions are turned with. It offers both laws of G.711,
    /// and a data channel with an empty label.
    pub fn new(socket: impl Socket, clock: impl Clock + Send + 'static) -> Self {
        Self {
            socket: Box::new(socket),
            time: Box::new(clock),
            codecs: vec![Codec::Pcmu, Codec::Pcma],
            label: String::new(),
            unread: (500, 4 << 20),
        }
    }

    /// The audio codecs to offer or to accept.
    pub fn codecs(mut self, codecs: impl IntoIterator<Item = Codec>) -> Self {
        self.codecs.clear();
        for codec in codecs {
            if !self.codecs.contains(&codec) {
                self.codecs.push(codec);
            }
        }
        self
    }

    /// The label of the data channel an offer names.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// How much the edge keeps for a session that is not turned: `frames`
    /// of audio, past which the oldest are dropped and counted
    /// ([`Counters::unread`]), and `bytes` of data channel messages, past
    /// which the connection fails ([`Error::Unread`]). 500 frames and 4 MiB
    /// unless set, and 0 is taken as 1.
    pub fn unread(mut self, frames: usize, bytes: usize) -> Self {
        self.unread = (frames, bytes);
        self
    }

    /// The peer, with this side's one candidate told to the stack.
    fn peer(self) -> Result<(Peer, String), Error> {
        let Self {
            socket,
            time,
            codecs,
            label,
            unread: (frames, bytes),
        } = self;
        if codecs.is_empty() {
            return Err(Error::NoTrack);
        }
        let config = RtcConfig::new().clear_codecs().set_stats_interval(None);
        let config = config.set_sctp_max_buffered_amount(peer::BUFFER);
        let config = codecs.iter().fold(config, |config, codec| match codec {
            Codec::Pcmu => config.enable_pcmu(true, false),
            Codec::Pcma => config.enable_pcma(true, false),
            Codec::Opus => config.enable_opus(true, false),
        });
        let local = socket.local();
        let state = State::new(frames, bytes);
        let stack = |now| Stack::new(config.build(now), socket, state, now);
        let mut peer = Peer::new(time, stack);
        peer.stack.act(|rtc| {
            let host = Candidate::host(local, "udp").map_err(std::io::Error::other)?;
            rtc.add_local_candidate(host);
            Ok(())
        })?;
        Ok((peer, label))
    }

    /// Make the offer (one audio track both ways and the data channel), give
    /// it to `exchange`, and take the answer. The exchange is the caller's
    /// whole signalling: where the offer goes, with what beside it, and how
    /// the answer is read. No packet is sent before the first link is
    /// polled.
    ///
    /// # Errors
    ///
    /// [`Error::Exchange`] with the exchange's own error, [`Error::Stack`]
    /// for an answer the stack refuses, and [`Error::NoTrack`] for one that
    /// refuses the data channel, has the track go one way only or agrees on
    /// no audio codec, and for an edge with no codec to offer, before the
    /// exchange is run.
    pub async fn dial<F, Fut>(self, exchange: F) -> Result<Connection, Error>
    where
        F: FnOnce(String) -> Fut,
        Fut: Future<Output = Result<Answer, ProviderError>>,
    {
        let (mut peer, label) = self.peer()?;
        let (offer, pending) = peer
            .stack
            .act(|rtc: &mut Rtc| {
                let mut changes = rtc.sdp_api();
                let mid =
                    changes.add_media(MediaKind::Audio, Direction::SendRecv, None, None, None);
                let channel = changes.add_channel(label);
                let offer = changes.apply().map(|offer| (mid, channel, offer));
                Ok(offer)
            })?
            .map(|(mid, channel, offer)| {
                (peer.stack.state.mid, peer.stack.state.channel) = (Some(mid), Some(channel));
                offer
            })
            .ok_or(Error::NoTrack)?;
        let answer = exchange(offer.to_sdp_string()).await;
        let Answer { sdp, id } = answer.map_err(|error| Error::Exchange(Box::new(error)))?;
        let agreed = section(&sdp, "m=audio").and(section(&sdp, "m=application"));
        agreed.ok_or(Error::NoTrack)?;
        let answer = SdpAnswer::from_sdp_string(&sdp);
        let answer = answer.map_err(|error| Error::stack(RtcError::Sdp(error)))?;
        peer.stack
            .act(|rtc| rtc.sdp_api().accept_answer(pending, answer))?;
        Connection::new(peer, id)
    }

    /// Answer `offer`, an SDP offer of an audio track and a data channel:
    /// the connection, and the SDP answer to send back. The first data
    /// channel the offering side opens is the connection's, as that side
    /// made it: this side does not check that it is ordered and reliable.
    ///
    /// # Errors
    ///
    /// [`Error::Stack`] for an offer the stack refuses, and
    /// [`Error::NoTrack`] for one with no data channel, no audio track that
    /// goes both ways or no audio codec this side accepts.
    pub fn accept(self, offer: &str) -> Result<(Connection, String), Error> {
        let (mut peer, _) = self.peer()?;
        // The stack names the track only once the connection is up: read it here.
        let mid = section(offer, "m=audio").ok_or(Error::NoTrack)?;
        section(offer, "m=application").ok_or(Error::NoTrack)?;
        peer.stack.state.mid = Some(Mid::from(mid));
        let offer = SdpOffer::from_sdp_string(offer);
        let offer = offer.map_err(|error| Error::stack(RtcError::Sdp(error)))?;
        let answer = peer.stack.act(|rtc| rtc.sdp_api().accept_offer(offer))?;
        Ok((Connection::new(peer, None)?, answer.to_sdp_string()))
    }
}

/// The `a=mid` of the first section of `sdp` whose line begins with `kind`,
/// unless that section is refused (port 0) or goes one way only.
fn section<'a>(sdp: &'a str, kind: &str) -> Option<&'a str> {
    let mut lines = sdp.lines().skip_while(|line| !line.starts_with(kind));
    let refused = lines.next()?.split(' ').nth(1) == Some("0");
    let own: Vec<&str> = lines.take_while(|line| !line.starts_with("m=")).collect();
    let one_way = ["a=recvonly", "a=sendonly", "a=inactive"];
    let whole = !refused && !own.iter().any(|line| one_way.contains(&line.trim()));
    let mid = own.iter().find_map(|line| line.strip_prefix("a=mid:"));
    mid.filter(|_| whole).map(str::trim)
}

/// One peer connection: its three links, and what it agreed and counted.
#[non_exhaustive]
pub struct Connection {
    /// The data channel. It owns the connection.
    pub channel: Channel,
    /// The audio track this side sends on.
    pub publish: Publish,
    /// The audio track this side reads.
    pub subscribe: Subscribe,
    /// The audio codecs the offer and the answer agreed on. A frame sent
    /// names one of them, and a frame read names its own.
    pub codecs: Vec<Codec>,
    /// What the connection dropped.
    pub counters: Counters,
}

impl Connection {
    fn new(mut peer: Peer, id: Option<String>) -> Result<Self, Error> {
        let mid = peer.stack.state.mid.ok_or(Error::NoTrack)?;
        let agreed = peer.stack.act(|rtc| {
            let agreed = rtc.writer(mid).map(|writer| {
                let agreed = writer.payload_params();
                let agreed = agreed
                    .filter_map(|params| Some((Codec::of(params.spec().codec)?, params.pt())));
                agreed.collect::<Vec<_>>()
            });
            Ok(agreed.unwrap_or_default())
        })?;
        if agreed.is_empty() {
            return Err(Error::NoTrack);
        }
        let codecs = agreed.iter().map(|(codec, _)| *codec).collect();
        peer.codecs = agreed;
        let counters = peer.stack.state.counters.clone();
        let shared = Shared::new(peer);
        Ok(Self {
            channel: Channel::new(shared.clone(), id),
            publish: Publish::new(shared.clone()),
            subscribe: Subscribe::new(shared),
            codecs,
            counters,
        })
    }
}
