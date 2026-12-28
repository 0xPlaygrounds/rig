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
use rig_cassette::http::{CassetteMode, CassetteSpec};

use super::super::support::{REALTIME_CALL_RULES, openai_call, with_openai_call_cassette};
use crate::voice::{
    Fault, Told, assert_two_turns_a_cut_and_a_tool_but, pin_causes_and_needs, refused_on,
    setup_for_a_call, two_turns_a_cut_and_a_tool_on_a_call, wrong,
};

const MODEL: &str = "gpt-realtime-mini";
const CELL: &str = "realtime_webrtc/two_voice_turns_a_cut_and_a_tool_call";

/// The call's track is G.711: 8 kHz once decoded.
const HEARD: AudioFormat = AudioFormat::PCM_8K;

fn exchange(
    config: OpenAIConfig,
    http: rig::rig_reqwest::ReqwestClient,
    offer: String,
) -> futures::future::BoxFuture<'static, Result<rig::live::Answer, rig::ProviderError>> {
    Box::pin(async move {
        let (_, session) = Realtime::for_call(setup_for_a_call(MODEL), HEARD)
            .map_err(|err| rig::error::ProviderError::request(err.to_string()))?;
        config.realtime_offer(&session, offer)?.post(&http).await
    })
}

async fn session(config: OpenAIConfig, links: Links, backend: impl WebSocketClientExt) -> Told {
    let offer = config.realtime_calls().expect("the offer's request");
    let call = crate::peer::dial(&backend, offer).await;
    let call = call.unwrap_or_else(|_| panic!("the call was not dialled"));
    let (machine, _) = Realtime::for_call(setup_for_a_call(MODEL), HEARD).expect("valid setup");
    let alone = |_: Option<&str>| None::<rig::session::LinkSession<Realtime>>;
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
        exchange,
        |config, links| async move {
            let told = session(config, links.clone(), links.clone()).await;
            // The provider began its first reply 0.4 s after the question, and sent
            // nothing of it for 11 s.
            assert_two_turns_a_cut_and_a_tool_but(&told, &["no-dead-air"]);
            assert!(
                told.session().is_some_and(|id| id.starts_with("sess_")),
                "the session has an id"
            );
            assert!(
                told.person_started() >= 2,
                "the provider heard both questions"
            );
            assert_eq!(
                told.placed(None) + told.held,
                told.handed,
                "every frame of the track was placed in a reply or held back, once"
            );
            // The provider cut its own record of the reply where it had played it to.
            let (reply, played) = told.truncated().expect("where it cut the reply");
            assert_eq!(reply, 1, "the reply that was cut");
            assert!(!played.is_zero(), "some of it was played");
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
    let pinned = pin_causes_and_needs(
        ("openai", CELL, 0),
        REALTIME_CALL_RULES,
        |fault| async move {
            let (spec, mode) = (CassetteSpec::new(CELL), CassetteMode::Replay);
            let (cassette, config, links) =
                openai_call(spec, REALTIME_CALL_RULES, mode, exchange).await;
            let session = |backend| session(config, links.clone(), backend);
            wrong((cassette, links.clone()), fault, session).await
        },
    )
    .await;
    assert_eq!(
        pinned,
        [
            r#"unpinned cause /type["session.update"]"#,
            r#"pinned cause /type["output_audio_buffer.clear"]"#,
            r#"pinned cause /type["response.create"]"#,
            r#"pinned need /type["conversation.item.create"]"#,
        ]
    );
}
