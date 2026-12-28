//! A GPT Live voice session over one WebSocket, recorded as a link with no
//! audio in it. The provider owns the turns: its output is one stream, the
//! machine finds the replies in it by silence, and replay rebuilds silence
//! as silence. The provider sends no close frame, so the tape ends with the
//! stream's end.

use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::gpt_live::GptLive;
use rig::ws_client::WebSocketClientExt;
use rig_cassette::http::link::Links;
use rig_cassette::http::{CassetteMode, CassetteSpec};

use super::super::support::{GPT_LIVE_SOCKET_RULES, openai_voice, with_openai_voice_cassette};
use crate::voice::{
    CAME, Told, assert_two_turns_a_cut_and_a_tool, pin_causes_and_needs, setup,
    two_turns_a_cut_and_a_tool, wrong,
};

const MODEL: &str = "gpt-live-1";
const CELL: &str = "gpt_live_websocket/two_voice_turns_a_cut_and_a_tool_call";

async fn session(
    config: OpenAIConfig,
    links: Links,
    backend: impl WebSocketClientExt,
    mode: CassetteMode,
) -> Told {
    let dial = config.live_socket().expect("a handshake request");
    let mut setup = setup(MODEL);
    // This provider is given no tool list: it is told to delegate.
    setup.instructions = "When asked for a story, tell a long one. Answer any other question in one \
        short sentence. For any question about the weather, delegate to the client, and say what it answers."
        .to_owned();
    let machine = GptLive::new(setup);
    // The frozen commentary command carries client_event_id. Record new sessions
    // on the current wire and remove this choice when replacing the tape.
    let machine = match mode {
        CassetteMode::Replay => machine.with_legacy_wire(),
        CassetteMode::Record => machine,
    };
    two_turns_a_cut_and_a_tool(
        machine,
        dial,
        (&links, backend),
        (CAME, true),
        GptLive::held,
    )
    .await
}

/// A spoken question, a second one spoken over its answer, a cut that
/// holds the rest of that answer back, a delegation to the client, its
/// result, the answer to it, and the session's own orderly end.
#[tokio::test]
async fn two_voice_turns_a_cut_and_a_tool_call() {
    with_openai_voice_cassette(
        "gpt_live_websocket/two_voice_turns_a_cut_and_a_tool_call",
        GPT_LIVE_SOCKET_RULES,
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
                told.session().is_some_and(|id| id.starts_with("live_")),
                "the session has an id"
            );
            assert!(
                told.held > 0,
                "the provider talked on after the cut, and none of it was emitted"
            );
            assert!(
                told.ended().is_some(),
                "the provider said the session ended"
            );
        },
    )
    .await;
}

/// The wrapper's causes and needs, each by a session that is wrong for it.
#[tokio::test]
async fn a_session_that_skips_a_cause_or_is_early_for_a_need_fails_the_replay() {
    let unpinned = pin_causes_and_needs(
        ("openai", CELL, 0),
        GPT_LIVE_SOCKET_RULES,
        |fault| async move {
            let (spec, mode) = (CassetteSpec::new(CELL), CassetteMode::Replay);
            let (cassette, config, links) = openai_voice(spec, GPT_LIVE_SOCKET_RULES, mode).await;
            let session = |backend| session(config, links.clone(), backend, mode);
            wrong((cassette, links.clone()), fault, session).await
        },
    )
    .await;
    let pins = [
        r#"pinned cause /type["session.start"]"#,
        r#"pinned cause /type["session.input_audio.append"]"#,
        r#"pinned cause /type["session.commentary.append"]"#,
        r#"pinned cause /type["session.close"]"#,
        r#"pinned need /type["session.input_audio.append"]"#,
        r#"pinned need /type["session.commentary.append"]"#,
    ];
    assert_eq!(unpinned, pins);
}
