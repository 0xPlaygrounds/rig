//! A Realtime call over a peer connection with a socket attached to it,
//! as an application server attaches: four links of one cassette. The call
//! starts with a model and nothing else. The attached session gives it its
//! instructions and its tool, sees the tool call and answers it.

use rig::link::socket::Sockets;
use rig::live::{AudioFormat, LiveChannel, LiveSetup};
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::realtime::Realtime;
use rig::session::LinkSession;
use rig::ws_client::WebSocketClientExt;
use rig_cassette::http::link::Links;
use rig_cassette::http::{CassetteMode, CassetteSpec};

use super::super::support::{REALTIME_CALL_RULES, openai_call, with_openai_call_cassette};
use crate::voice::{
    Fault, Told, assert_two_turns_a_cut_and_a_tool, pin_causes_and_needs, refused_on,
    setup_for_a_call, two_turns_a_cut_and_a_tool_on_a_call, wrong, wrong_on,
};

const MODEL: &str = "gpt-realtime-mini";
const CELL: &str = "realtime_sideband/a_call_set_up_and_answered_from_an_attached_socket";

/// The call's track is G.711: 8 kHz once decoded.
const HEARD: AudioFormat = AudioFormat::PCM_8K;

fn bare() -> LiveSetup {
    LiveSetup {
        model: MODEL.to_owned(),
        ..LiveSetup::default()
    }
}

fn exchange(
    config: OpenAIConfig,
    http: rig::rig_reqwest::ReqwestClient,
    offer: String,
) -> futures::future::BoxFuture<'static, Result<rig::live::Answer, rig::ProviderError>> {
    Box::pin(async move {
        let (_, session) = Realtime::for_call(bare(), HEARD)
            .map_err(|err| rig::error::ProviderError::request(err.to_string()))?;
        config.realtime_offer(&session, offer)?.post(&http).await
    })
}

async fn session(config: OpenAIConfig, links: Links, backend: impl WebSocketClientExt) -> Told {
    let offer = config.realtime_calls().expect("the offer's request");
    let call = crate::peer::dial(&backend, offer).await;
    let call = call.unwrap_or_else(|_| panic!("the call was not dialled"));
    let (machine, _) = Realtime::for_call(bare(), HEARD).expect("valid setup");
    let attach = |call: Option<&str>| {
        let dial = config.realtime_sideband(call.expect("the answer's id"));
        let sockets = Sockets::new(backend);
        let sideband = Realtime::sideband(setup_for_a_call(MODEL));
        Some(LinkSession::open(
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
        exchange,
        |config, links| async move {
            let told = session(config, links.clone(), links.clone()).await;
            // One tool call is counted: the one the attached session answered.
            assert_two_turns_a_cut_and_a_tool(&told);
            assert!(
                told.person_started() >= 2,
                "the provider heard both questions"
            );
            assert_eq!(told.placed(None) + told.held, told.handed);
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
            openai_call(spec, REALTIME_CALL_RULES, mode, exchange).await;
        let session = |backend| session(config, links.clone(), backend);
        let failed = wrong((cassette, links.clone()), fault, session).await;
        // The tracks are not made wrong: it is the channel's own tape that refuses it.
        assert!(refused_on(0, fault, &failed), "{fault:?}: {failed:?}");
    }
}

/// The causes and needs of the call's rules, each by a session that is
/// wrong for it on the link of that tape.
#[tokio::test]
async fn a_session_that_skips_a_cause_or_is_early_for_a_need_fails_the_replay() {
    // The channel's tape, and the attached socket's: the session's dials 0 and 1.
    let tapes: [(usize, usize, &[&str]); 2] = [
        (
            0,
            0,
            &[
                r#"unpinned cause /type["session.update"]"#,
                r#"pinned cause /type["output_audio_buffer.clear"]"#,
                r#"unpinned cause /type["response.create"]"#,
                r#"unpinned need /type["conversation.item.create"]"#,
            ],
        ),
        (
            3,
            1,
            &[
                r#"pinned cause /type["session.update"]"#,
                r#"unpinned cause /type["output_audio_buffer.clear"]"#,
                r#"pinned cause /type["response.create"]"#,
                r#"pinned need /type["conversation.item.create"]"#,
            ],
        ),
    ];
    for (tape, dial, pins) in tapes {
        let run = |fault| async move {
            let (spec, mode) = (CassetteSpec::new(CELL), CassetteMode::Replay);
            let (cassette, config, links) =
                openai_call(spec, REALTIME_CALL_RULES, mode, exchange).await;
            let session = |backend| session(config, links.clone(), backend);
            wrong_on(dial, (cassette, links.clone()), fault, session).await
        };
        let pinned = pin_causes_and_needs(("openai", CELL, tape), REALTIME_CALL_RULES, run).await;
        assert_eq!(pinned, pins, "the tape of interaction {tape}");
    }
}
