# rig-webrtc

A WebRTC peer connection as [Rig](https://crates.io/crates/rig) links. One connection gives three links on rig-core's link contract: the data channel as a link of text messages, and an audio track each way as links of encoded frames. A machine written for a websocket's text frames runs on the data channel as it is, and the media beside it is two more ordinary sessions.

The crate names no provider. `WebRtc::dial` makes the SDP offer and hands it to a closure of the caller's, which sends it wherever its service wants it and returns the answer. `WebRtc::accept` is the other side: it answers an offer.

```rust,no_run
use rig_core::link::Sole;
use rig_webrtc::{Answer, Codec, Udp, WebRtc};

# async fn open(post: impl AsyncFn(String) -> String) -> Result<(), Box<dyn std::error::Error>> {
let clock = web_time::Instant::now();
let edge = WebRtc::new(Udp::bind()?, clock).label("control").codecs([Codec::Opus, Codec::Pcmu]);
let exchange = async |offer| Ok(Answer { sdp: post(offer).await, id: None });
let connection = edge.dial(exchange).await?;

let agreed = connection.codecs.clone();
let control = connection.channel.opening::<Sole>();  // Opening<String, String, Sole>
let microphone = connection.publish.opening();        // Opening<Infallible, Audio, Sent>
let speaker = connection.subscribe.opening();         // Opening<Audio, Infallible, Heard>
// Each goes to `Session::new(machine, opening)`, and the three are turned with `clock`.
# Ok(())
# }
```

Native only. The stack is [`str0m`](https://crates.io/crates/str0m), which is sans-I/O; its `aws-lc-rs` backend builds the aws-lc C library, so a C compiler is needed at build time. G.711 is in the crate with no dependency (`g711`). The `opus` feature adds an Opus encoder and decoder through the pure-Rust `opus-pure`; without it Opus is still negotiated and carried as the bytes it is.

Through the facade: `rig = { features = ["webrtc"] }`, then `rig::rig_webrtc`.

## What the offer exchange is

The closure given to `dial` is the whole of signalling. It gets the offer as SDP text and returns an `Answer`: the SDP answer, and the id the service gave the connection if it gave one, which becomes the data channel link's request id. The HTTP request, its headers and body, and whatever session setup the service wants beside the offer are the caller's. This crate has no HTTP client.

The offer names one audio track that goes both ways and one data channel. An answer that refuses the channel, has the track go one way only or agrees on no codec is no connection (`Error::NoTrack`), and so is an offer like that to `accept`. The track goes both ways only when its own section says `a=sendrecv`: a section with no direction line, or with the direction written once for the whole description, is `NoTrack` too. No packet is sent until a link is polled.

## The edge's rules

rig-core's `CONTRACT.md` says what a link is. A peer connection is not quite that, and this is what the edge does where the two differ.

**Nothing is spawned.** The connection runs only inside the calls of its links. Whichever session is polled reads the socket, tells the stack the time and arms the one timer, and what a send, a close or a drop has the stack write goes to the socket in that call. The socket and the timer wake every session that waits, and so does a poll that made something ready for another session or left work behind: one poll reads at most 64 packets, and tells the stack the time first when it is due. So three sessions on three tasks, or in one `select!`, drive one connection with no task of its own.

**When nobody polls, nothing happens.** No connectivity check is sent or answered, no receiver report goes out, and packets wait in the socket's buffer. This side does not count the gap against its peer: polled again after 40 seconds in which neither side was polled, it carried on. The peer does count it. A peer of this crate gives a silent side about 22 seconds and then fails with `Error::Lost`. A service has its own patience. An application that stops turning every session for longer than its peer's patience loses the connection.

**The edge's timer is the clock it was given.** `WebRtc::new` takes the clock the sessions are turned with. The stack never reads the time itself, so on rig-core's manual clock a test decides when every retransmission and every timeout happens.

**The data channel owns the connection.** `Session::close` on its session closes the peer connection, and the tracks with it. A track's session closes alone, and the connection stays. Its link's shutdown is local and waits for nothing, but a session asks for it only once it has handed over or dropped every frame queued in it, and a track's link takes none before ICE and DTLS are up. The connection's end, whoever began it, reaches each session separately, when that session is turned. A session with nothing queued to send first reads what the edge still held for it (the channel's messages, the subscribed track's frames; a published track reads nothing), then `Closed(None)`. A session with a frame queued, which only the channel's and the published track's can have, ends with `Error::Closed` at that turn instead, and the messages the edge still held for the channel are not delivered. A stop queued in the subscribed track's session drops the frames the edge held, as any stop does, and that session still reads `Closed(None)`. A peer connection carries no close status: one given to a close is `Unsupported`, and none is ever read.

**A close waits for the messages, a drop does not.** A close first waits until the peer acknowledged every message the channel took, then begins the transport's close and settles when the stack has handed it to the socket. A peer that has gone leaves the close waiting until the session's bound ends it or the edge finds the peer lost (`Error::Lost`). When the peer ended the connection first there is nothing to wait for: the close is `Ok` if every message was acknowledged, and `Error::Closed` if the edge could not confirm that: a message the peer never acknowledged, or one whose acknowledgement came in the same datagram as the peer's end. So `Error::Closed` there does not prove a message was lost. A drop of the data channel's link, of its session, or of a `Channel` that never became a link begins the same close at once and waits for nothing, so messages the peer did not acknowledge may be cut. The transport has no way to say "aborted", so **the peer cannot tell a drop from a close**. That is the exception rig-core's contract makes for a transport with no abort signal. The close's packets are sent once: a peer they do not reach keeps the session until its own timeout.

**A frame is taken only when the transport can take it.** The data channel's link opens when ICE, DTLS, SCTP and the channel are up, and is ready while the channel holds 64 KiB or less that the peer has not acknowledged. Its buffer is 1 MiB, so the buffer of a channel that is ready has room for a message of up to 960 KiB. The peer has a limit of its own on one message, the `max-message-size` of its description: 64 KiB when it names none, 256 KiB for a peer of this crate. A message over either fails the data channel's session with `Error::TooLarge`. A track's link is open at once and ready once ICE and DTLS are up: before that the stack would drop media in silence, so the frames wait in the session, where they can expire. After the connection ended, a frame offered to a link is refused with `Error::Closed`, and that ends its session: a session offers what waits before it reads the end.

**A track is ordered, and it loses frames.** That is the case rig-core's ordering rule 2 names. A frame the network lost does not end the lane and no lane event reports it. The frame delivered after the gap has `after_loss` set, and that is the only sign. The stack holds later packets back for up to a second while it waits for a missing one.

**Media nobody reads is dropped at a cap, and counted.** While the subscribed track's session is not turned, its frames wait at the edge, 500 of them unless `WebRtc::unread` says otherwise. Past that the oldest go, `Counters::unread` counts each, and the next frame kept has `after_loss` set. A session's own limits mean nothing here: they bound what a session holds, and a track cannot be told to slow down. That is for a session that may still read: once the subscribed track's link is dropped, by a close of its session too, the edge drops what it held for it and keeps no frame more. Messages of the data channel are reliable, so none is dropped to make room: past the cap in bytes (4 MiB, an empty message counting as one byte) the connection fails with `Error::Unread`. A packet the socket refuses is counted in `Counters::unsent` and is otherwise a lost packet.

**A track has no reply boundaries, and the edge invents none.** The peer's audio is one RTP stream. What a frame belongs to is said on the data channel, and nothing orders the two. So the subscribed track's lanes count the only thing the edge knows, this side's own stops: `Heard(0)` until the session stops it, then `Heard(1)`, announced with `Opened` at its first frame. A stop cannot reach the peer. It drops what the edge holds, and a frame the edge held is never delivered under the next lane's name. Frames in flight or held back by the stack's reordering do arrive, as the next lane. **Where the control protocol acknowledges a cut, hold the next lane back until the control session reports it. Where it does not, keep handing the track's frames to the machine of the data channel, which decides what to emit.**

**A published lane's end reaches the peer only as a talk spurt.** The machine numbers the lanes it sends on. A `finish` or a `reset` puts nothing on the wire: a packet sent is sent. The first frame taken after a change of lane carries RTP's marker bit, `Audio::spurt`: the first of a new lane, and also the first on going back to a lane that is still open, since two lanes need not share a clock. The peer cannot stop a track, so `Stopped` never comes.

**The codec is settled by the offer and the answer, before any session exists.** `WebRtc::codecs` says what to offer or accept. `Connection::codecs` is what both sides agreed on, known when `dial` or `accept` returns, so a machine is built with it. Every frame names its own codec: a frame read can be of any agreed codec, and a frame sent of a codec that was not agreed fails that track's session with `Error::Codec`. `Audio::time` counts in the codec's RTP clock, 8 kHz for G.711 and 48 kHz for Opus.

**There is one track each way, and the link's type says which.** The offer has one audio media line, sent and received, so `Publish` and `Subscribe` are its two directions and there is nothing else to name.

**The data channel is one ordered stream, whatever the lanes.** Every lane of its link is the one channel, so frames of two lanes leave in hand-over order. A `finish` sends nothing, since a data channel has no half-close, and a `reset` or a `stop` is `Unsupported`. So is an empty message: the stack would give it a place in the order and send nothing. A binary message that is UTF-8 is a frame; one that is not fails the connection with `Error::NotText`. The channel `dial` offers is ordered and reliable. `accept` takes the first channel its peer opens, and one opened unordered or partially reliable fails the connection with `Error::Unreliable`.

**A failure of the connection reaches every session.** A stack error, in a read, a write or the close, a socket that cannot be read, a lost peer, a clock whose time the platform cannot represent (`Error::Clock`) and unread messages past the data channel's cap (`Error::Unread`) fail every link at its next call, and the call that found the failure does not report success. A frame of a codec that was not agreed, a message too large, a stop of the subscribed track when it has no lane left (`Error::Lanes`) and what is `Unsupported` fail their own session only: no other session is given the error. When that session is the data channel's (a message too large, what is `Unsupported` there) its failure drops the link that owns the connection, so the connection closes and the tracks' sessions end as after its close: in order, or with `Error::Closed` for a published track with a frame waiting. One thing the stack does not tell apart: when it gives up on the SCTP association it reports the same end as for the peer's close, so that loss reaches the sessions as `Closed(None)`. The session sees an `Error` of this crate as `ProviderError::Http`, with the `Error` as the source of the transport error inside it; what is `Unsupported` is rig-core's `ProviderError::Link`.

## The tracks of a voice app

`Microphone` and `Speaker` are machines for the two tracks. A `Microphone` session sends each `Audio` frame it is given, and drops one that waited two seconds in the session (`rig_core::live::MIC_STALE`), counted in the session's statistics. A `Speaker` session emits each frame it reads. Its one request, `Hush`, stops the lane being read, so the edge drops what it holds: send it when the person speaks over a reply. A `Hush` before the next lane opened stops that lane when it opens, with what the edge held of it. A `Speaker` session ends in order with the connection. So does a `Microphone` session, unless a frame waits in it then: that one fails with `Error::Closed`.

The three sessions are apart: a track that takes no frame holds back the microphone and nothing on the data channel. What a frame read from the track belongs to is for the machine of the data channel to say, so an app decodes each frame and hands it to that machine (`rig_core::live::LiveRequest::Track`).

## What is not here

A jitter buffer, loss concealment, resampling, echo cancellation and devices are the application's. The connection uses one UDP host candidate, which is enough against a service with public addresses: there is no STUN or TURN client, no ICE over TCP, no trickle and no ICE restart. A browser has its own peer connection, so the crate does not build for wasm.
