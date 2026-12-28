#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(
    test,
    allow(
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic,
        clippy::unwrap_used
    )
)]
//! A WebRTC peer connection as Rig links. [`WebRtc::dial`] makes an offer,
//! hands it to the caller's exchange and takes the answer; the
//! [`Connection`] it returns holds three links on one peer connection: the
//! data channel as a link of text messages, and an audio track each way as
//! links of [`Audio`] frames. Each becomes a session with its `opening()`.
//!
//! Nothing is spawned. The connection runs inside the calls of its links on
//! the clock and the socket it was given, so a test drives two of them back
//! to back in memory on a manual clock. The crate names no provider: where
//! the offer goes and what the answer looks like is the caller's exchange.
//! What the edge does where a peer connection and the link contract differ
//! is in the crate's README.
//!
//! ```no_run
//! use rig_webrtc::{Answer, Udp, WebRtc};
//!
//! # async fn open(post: impl AsyncFn(String) -> String) -> Result<(), Box<dyn std::error::Error>> {
//! let edge = WebRtc::new(Udp::bind()?, web_time::Instant::now()).label("control");
//! let exchange = async |offer| Ok(Answer { sdp: post(offer).await, id: None });
//! let connection = edge.dial(exchange).await?;
//! let control = connection.channel.opening::<rig_core::link::Sole>();
//! let (microphone, speaker) = (connection.publish.opening(), connection.subscribe.opening());
//! # Ok(())
//! # }
//! ```

// The stack's dependencies are target-gated; say why before unresolved
// imports do.
#[cfg(target_family = "wasm")]
compile_error!(
    "rig-webrtc is a native WebRTC edge (str0m over a UDP socket). In a browser the peer \
     connection is the browser's own `RTCPeerConnection`."
);

#[cfg(not(target_family = "wasm"))]
mod native;
#[cfg(not(target_family = "wasm"))]
pub use native::*;
