//! One real connection, to an endpoint the environment names: the offer is
//! posted as a multipart form and the answer is the reply's body. It shows
//! ICE, DTLS, the data channel and the track come up against a server that
//! is not this crate. It names no endpoint itself, so it is ignored unless
//! asked for:
//!
//! - `RIG_WEBRTC_PROBE_URL`: where the offer is posted.
//! - `RIG_WEBRTC_PROBE_BEARER`: the name of the variable that holds the bearer token.
//! - `RIG_WEBRTC_PROBE_OFFER`: the form field that carries the offer.
//! - `RIG_WEBRTC_PROBE_FIELD`: one more form field, as `name=value`.
//! - `RIG_WEBRTC_PROBE_LABEL`: the data channel's label.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::print_stderr)]

use std::env::var;
use std::time::Duration;

use rig_core::ProviderError;
use rig_core::session::{Clock, Session};
use rig_webrtc::{Answer, Codec, Connection, Udp, WebRtc};

use crate::support::{Ear, Say, Talk};

fn refused(what: impl std::fmt::Display) -> ProviderError {
    ProviderError::Response(what.to_string())
}

/// Post `offer` as the environment says, and read the answer and the id the reply's location ends with.
async fn post(offer: String) -> Result<Answer, ProviderError> {
    let token = var(var("RIG_WEBRTC_PROBE_BEARER").unwrap()).unwrap();
    let field = var("RIG_WEBRTC_PROBE_FIELD").unwrap();
    let (name, value) = field.split_once('=').unwrap();
    let form = reqwest::multipart::Form::new()
        .text(var("RIG_WEBRTC_PROBE_OFFER").unwrap(), offer)
        .text(name.to_owned(), value.to_owned());
    let request = reqwest::Client::new().post(var("RIG_WEBRTC_PROBE_URL").unwrap());
    let sent = request.bearer_auth(token).multipart(form).send().await;
    let reply = sent.map_err(|error| refused(error.without_url()))?;
    let status = reply.status();
    let location = reply
        .headers()
        .get("location")
        .and_then(|at| at.to_str().ok());
    let id = location
        .and_then(|at| at.rsplit('/').next())
        .map(str::to_owned);
    let body = reply
        .text()
        .await
        .map_err(|error| refused(error.without_url()))?;
    if !status.is_success() {
        return Err(refused(format!("{status}: {body}")));
    }
    Ok(Answer { sdp: body, id })
}

#[tokio::test]
#[ignore = "dials the real endpoint its environment names; see the module's documentation"]
async fn a_real_endpoint_brings_up_the_data_channel_and_the_track() {
    let clock = web_time::Instant::now();
    let edge = WebRtc::new(Udp::bind().unwrap(), clock)
        .label(var("RIG_WEBRTC_PROBE_LABEL").unwrap())
        .codecs([Codec::Opus, Codec::Pcmu, Codec::Pcma]);
    let Connection {
        channel,
        publish,
        subscribe,
        codecs,
        counters,
        ..
    } = edge.dial(post).await.unwrap();
    let answered = clock.now();
    let mut talk = Session::new(Talk::default(), channel.opening());
    let mut ear = Session::new(Ear::default(), subscribe.opening());

    // Up: the channel opened, the peer said something on it, and media arrived.
    let (mut opened, mut said, mut heard) = (None, None, 0_u32);
    let up = async {
        while said.is_none() || heard < 25 {
            tokio::select! {
                turn = talk.turn(&clock) => assert!(turn.unwrap().is_continue()),
                turn = ear.turn(&clock) => assert!(turn.unwrap().is_continue()),
            };
            if talk.machine().opened {
                opened.get_or_insert(clock.now());
            }
            if said.is_none() {
                said = talk.event();
            }
            heard += std::iter::from_fn(|| ear.event())
                .filter(|(_, frame)| !frame.after_loss)
                .count() as u32;
        }
    };
    tokio::time::timeout(Duration::from_secs(30), up)
        .await
        .unwrap();
    let up = clock.now();
    let id = talk.machine().id.clone();
    eprintln!(
        "id {id:?}; codecs {codecs:?}; answered {answered:?}; channel open {opened:?}; up {up:?}"
    );
    eprintln!(
        "first message begins {:?}; {heard} frames heard",
        said.unwrap().chars().take(40).collect::<String>()
    );

    // And down, in order: the close settles, and the track's session ends with it.
    drop(publish);
    assert!(
        talk.command(clock.now(), Say::Close(None))
            .unwrap()
            .is_continue()
    );
    let closed = tokio::time::timeout(Duration::from_secs(15), talk.close(&clock)).await;
    closed.unwrap().unwrap();
    let ended = tokio::time::timeout(Duration::from_secs(5), async {
        while ear.turn(&clock).await.unwrap().is_continue() {}
    });
    ended.await.unwrap();
    eprintln!(
        "closed {:?} after up; {} unread, {} unsent",
        clock.now() - up,
        counters.unread(),
        counters.unsent()
    );
}
