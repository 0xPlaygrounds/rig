//! A Realtime call over a peer connection with a socket attached to it,
//! as an application server attaches: four links of one cassette. The call
//! starts with a model and nothing else. The attached session gives it its
//! instructions and its tool, sees the tool call and answers it.

use rig::link::socket::Sockets;
use rig::live::{AudioFormat, LiveChannel, LiveSetup};
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::realtime::Realtime;
use rig::session::Session;
use rig::ws_client::WebSocketClientExt;
use rig_cassette::http::link::Links;
use rig_cassette::http::{CassetteError, CassetteMode, CassetteSpec};

use super::super::support::{
    Exchange, REALTIME_CALL_RULES, openai_call, with_openai_call_cassette,
};
use crate::voice::{
    Fault, Told, assert_two_turns_a_cut_and_a_tool, setup_for_a_call,
    two_turns_a_cut_and_a_tool_on_a_call, wrong,
};

const MODEL: &str = "gpt-realtime-mini";
const CELL: &str = "realtime_sideband/a_call_set_up_and_answered_from_an_attached_socket";

/// The call's track is G.711: 8 kHz once decoded.
const HEARD: AudioFormat = AudioFormat::pcm16(8_000);

fn bare() -> LiveSetup {
    LiveSetup {
        model: MODEL.to_owned(),
        ..LiveSetup::default()
    }
}

const EXCHANGE: Exchange = |config, http, offer| {
    Box::pin(async move {
        let (_, session) = Realtime::for_call(bare(), HEARD);
        config.realtime_offer(&session, offer)?.post(&http).await
    })
};

async fn session(config: OpenAIConfig, links: Links, backend: impl WebSocketClientExt) -> Told {
    let offer = config.realtime_calls().expect("the offer's request");
    let call = crate::peer::dial(&backend, offer).await;
    let call = call.unwrap_or_else(|_| panic!("the call was not dialled"));
    let (machine, _) = Realtime::for_call(bare(), HEARD);
    let attach = |call: Option<&str>| {
        let dial = config.realtime_sideband(call.expect("the answer's id"));
        let sockets = Sockets::new(backend);
        let sideband = Realtime::sideband(setup_for_a_call(MODEL));
        Some(Session::open(
            sideband,
            &sockets,
            dial.expect("a handshake request"),
        ))
    };
    let held = |machine: &Realtime<LiveChannel>| machine.held();
    two_turns_a_cut_and_a_tool_on_a_call(machine, call, &links, attach, false, held).await
}

/// The scenario of the call's own cell, with the instructions and the tool
/// given by the attached socket, and the tool's result injected from it.
#[tokio::test]
async fn a_call_set_up_and_answered_from_an_attached_socket() {
    with_openai_call_cassette(
        "realtime_sideband/a_call_set_up_and_answered_from_an_attached_socket",
        REALTIME_CALL_RULES,
        EXCHANGE,
        |config, links| async move {
            let told = session(config, links.clone(), links.sockets()).await;
            // One tool call is counted: the one the attached session answered.
            assert_two_turns_a_cut_and_a_tool(&told);
            assert!(
                told.person_started >= 2,
                "the provider heard both questions"
            );
        },
    )
    .await;
}

/// The same cell with its channel's session made wrong: one that sends what
/// was not recorded, and one that stops sending.
#[tokio::test]
async fn a_session_that_is_wrong_on_the_channel_fails_the_replay() {
    for fault in [Fault::Hasty(0), Fault::Mute(0)] {
        let (spec, mode) = (CassetteSpec::new(CELL), CassetteMode::Replay);
        let (cassette, config, links) =
            openai_call(spec, REALTIME_CALL_RULES, mode, EXCHANGE).await;
        let session = |backend| session(config, links.clone(), backend);
        let (_, failed) = wrong((cassette, links.clone()), fault, session).await;
        assert!(
            matches!(
                (fault, &failed),
                (
                    Fault::Hasty(_),
                    Some(CassetteError::LinkMismatch { .. } | CassetteError::LinkUnexpected { .. })
                ) | (Fault::Mute(_), Some(CassetteError::LinkUnplayed { .. }))
            ),
            "{fault:?}: {failed:?}"
        );
    }
}
