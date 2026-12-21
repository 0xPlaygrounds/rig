//! A GPT Live voice session over a peer connection, recorded as three links
//! of one cassette: the data channel's events, and each track's audio as
//! runs that hold a length and whether it is silence.
//!
//! The machine is the real one. A recording runs it on a real peer
//! connection; replay runs it on the tapes, and makes none.

use rig::live::AudioFormat;
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::gpt_live::GptLive;
use rig::ws_client::WebSocketClientExt;
use rig_cassette::http::link::Links;
use rig_cassette::http::{CassetteMode, CassetteSpec};

use super::super::support::{GPT_LIVE_CALL_RULES, openai_call, with_openai_call_cassette};
use crate::voice::{
    Fault, Told, assert_two_turns_a_cut_and_a_tool, pin_causes_and_needs, refused_on, setup,
    two_turns_a_cut_and_a_tool_on_a_call, wrong,
};

const MODEL: &str = "gpt-live-1";
const CELL: &str = "gpt_live_webrtc/two_voice_turns_a_cut_and_a_tool_call";

/// The call's track is G.711: 8 kHz once decoded.
const HEARD: AudioFormat = AudioFormat::PCM_8K;

/// The cell's setup, told to delegate: this provider is given no tool list.
fn delegating() -> rig::live::LiveSetup {
    let mut setup = setup(MODEL);
    setup.instructions = "When asked for a story, tell a long one. Answer any other question in one \
        short sentence. For any question about the weather, delegate to the client, and say what it \
        answers. Once you have said the weather, stop: never go back to the story."
        .to_owned();
    setup
}

fn exchange(
    config: OpenAIConfig,
    http: rig::rig_reqwest::ReqwestClient,
    offer: String,
) -> futures::future::BoxFuture<'static, Result<rig::live::Answer, rig::ProviderError>> {
    Box::pin(async move {
        let (_, session) = GptLive::for_call(delegating(), HEARD)
            .map_err(|err| rig::error::ProviderError::request(err.to_string()))?;
        config.live_offer(&session, offer)?.post(&http).await
    })
}

async fn session(
    config: OpenAIConfig,
    links: Links,
    backend: impl WebSocketClientExt,
    mode: CassetteMode,
) -> Told {
    let offer = config.live_sessions().expect("the offer's request");
    let call = crate::peer::dial(&backend, offer).await;
    let call = call.unwrap_or_else(|_| panic!("the call was not dialled"));
    let (machine, _) = GptLive::for_call(delegating(), HEARD).expect("valid setup");
    let alone = |_: Option<&str>| None::<rig::session::LinkSession<GptLive>>;
    let held = |machine: &GptLive<rig::live::LiveChannel>| machine.held();
    // The frozen commentary command carries client_event_id. Record new sessions
    // on the current wire and remove this choice when replacing the tape.
    let machine = match mode {
        CassetteMode::Replay => machine.with_legacy_wire(),
        CassetteMode::Record => machine,
    };
    two_turns_a_cut_and_a_tool_on_a_call(machine, call, &links, alone, true, held).await
}

/// A spoken question, a second one spoken over its answer, that answer held
/// back from the cut on, a delegation, its result, the answer to it, and an
/// orderly close, with the audio on tracks.
#[tokio::test]
async fn two_voice_turns_a_cut_and_a_tool_call() {
    with_openai_call_cassette(
        "gpt_live_webrtc/two_voice_turns_a_cut_and_a_tool_call",
        GPT_LIVE_CALL_RULES,
        exchange,
        |config, links| async move {
            let told = session(
                config,
                links.clone(),
                links.clone(),
                CassetteMode::current(),
            )
            .await;
            assert_two_turns_a_cut_and_a_tool(&told);
            assert!(
                told.session
                    .as_deref()
                    .is_some_and(|id| id.starts_with("live_")),
                "the session has an id"
            );
            assert_eq!(
                told.ended.as_deref(),
                Some("close_requested"),
                "the provider ended it as asked"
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
            openai_call(spec, GPT_LIVE_CALL_RULES, mode, exchange).await;
        let session = |backend| session(config, links.clone(), backend, mode);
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
        GPT_LIVE_CALL_RULES,
        |fault| async move {
            let (spec, mode) = (CassetteSpec::new(CELL), CassetteMode::Replay);
            let (cassette, config, links) =
                openai_call(spec, GPT_LIVE_CALL_RULES, mode, exchange).await;
            let session = |backend| session(config, links.clone(), backend, mode);
            wrong((cassette, links.clone()), fault, session).await
        },
    )
    .await;
    assert_eq!(
        pinned,
        [
            r#"pinned cause /type["session.commentary.append"]"#,
            r#"pinned cause /type["session.close"]"#,
            r#"pinned need /type["session.commentary.append"]"#,
        ]
    );
}
