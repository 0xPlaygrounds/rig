//! A Realtime voice session over a peer connection, recorded as three links
//! of one cassette: the data channel's events, and each track's audio as
//! runs that hold a length and whether it is silence.
//!
//! The machine is the real one. A recording runs it on a real peer
//! connection; replay runs it on the tapes, and makes none.

use rig::live::AudioFormat;
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::realtime::Realtime;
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
const CELL: &str = "realtime_webrtc/two_voice_turns_a_cut_and_a_tool_call";

/// The call's track is G.711: 8 kHz once decoded.
const HEARD: AudioFormat = AudioFormat::pcm16(8_000);

const EXCHANGE: Exchange = |config, http, offer| {
    Box::pin(async move {
        let (_, session) = Realtime::for_call(setup_for_a_call(MODEL), HEARD);
        config.realtime_offer(&session, offer)?.post(&http).await
    })
};

async fn session(config: OpenAIConfig, links: Links, backend: impl WebSocketClientExt) -> Told {
    let offer = config.realtime_calls().expect("the offer's request");
    let call = crate::peer::dial(&backend, offer).await;
    let call = call.unwrap_or_else(|_| panic!("the call was not dialled"));
    let (machine, _) = Realtime::for_call(setup_for_a_call(MODEL), HEARD);
    let alone = |_: Option<&str>| None::<rig::session::Session<Realtime>>;
    let held = |machine: &Realtime<rig::live::LiveChannel>| machine.held();
    two_turns_a_cut_and_a_tool_on_a_call(machine, call, &links, alone, false, held).await
}

/// A spoken question, a second one spoken over its answer, that answer cut
/// where the provider played it to, a tool call, its result, the answer to
/// it, and an orderly close, with the audio on tracks.
#[tokio::test]
async fn two_voice_turns_a_cut_and_a_tool_call() {
    with_openai_call_cassette(
        "realtime_webrtc/two_voice_turns_a_cut_and_a_tool_call",
        REALTIME_CALL_RULES,
        EXCHANGE,
        |config, links| async move {
            let told = session(config, links.clone(), links.sockets()).await;
            assert_two_turns_a_cut_and_a_tool(&told);
            assert!(
                told.session
                    .as_deref()
                    .is_some_and(|id| id.starts_with("sess_")),
                "the session has an id"
            );
            assert!(
                told.person_started >= 2,
                "the provider heard both questions"
            );
            assert!(
                told.held > 0,
                "the track's audio outside a reply was held back"
            );
            // The provider cut its own record of the reply where it had played it to.
            assert!(
                told.truncated.is_some(),
                "the provider said where it cut the reply"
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
