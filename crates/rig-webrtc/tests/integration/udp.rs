//! The real socket and the real clock, on loopback.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::time::Duration;

use rig_core::session::Clock;
use rig_webrtc::{Udp, WebRtc};

use crate::support::{Say, Side, connect};

#[tokio::test]
async fn two_connections_talk_over_loopback_udp_on_the_wall_clock() {
    let clock = web_time::Instant::now();
    let edge = || {
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        WebRtc::new(Udp::new(socket).unwrap(), clock)
    };
    let (a, b) = connect(edge(), edge()).unwrap();
    let (mut a, mut b) = (Side::of(a), Side::of(b));
    a.talk.tell(clock.now(), Say::Text("over udp".into()));
    // Nothing is polled but these two sessions: the socket and the timer wake them.
    let said = async {
        loop {
            let turn = tokio::select! {
                turn = a.talk.session.turn(&clock) => turn,
                turn = b.talk.session.turn(&clock) => turn,
            };
            assert!(turn.unwrap().is_continue());
            if let Some(text) = b.talk.session.event() {
                break text;
            }
        }
    };
    let said = tokio::time::timeout(Duration::from_secs(20), said).await;
    assert_eq!(said.unwrap(), "over udp");
}
