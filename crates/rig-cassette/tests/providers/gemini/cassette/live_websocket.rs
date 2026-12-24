//! A Gemini Live voice session over one WebSocket, recorded as a link with
//! no audio in it. The provider sends its JSON as binary messages, detects
//! the turns and interrupts its own reply.

use rig::providers::gemini::GeminiConfig;
use rig::providers::gemini::live::GeminiLive;
use rig::ws_client::WebSocketClientExt;
use rig_cassette::http::link::Links;
use rig_cassette::http::{CassetteMode, CassetteSpec};

use super::super::support::{GEMINI_LIVE_SOCKET_RULES, gemini_voice, with_gemini_voice_cassette};
use crate::voice::{
    CAME, Told, assert_two_turns_a_cut_and_a_tool, pin_causes_and_needs, setup,
    two_turns_a_cut_and_a_tool, wrong,
};

const MODEL: &str = "gemini-2.5-flash-native-audio-latest";
const CELL: &str = "live_websocket/two_voice_turns_a_cut_and_a_tool_call";

async fn session(config: GeminiConfig, links: Links, backend: impl WebSocketClientExt) -> Told {
    let dial = config.live_socket().expect("a handshake request");
    let mut setup = setup(MODEL);
    // The model answers at once: a thinking pause is no part of the scenario.
    setup.extra =
        Some(serde_json::json!({"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}}));
    let machine = GeminiLive::new(setup);
    two_turns_a_cut_and_a_tool(
        machine,
        dial,
        (&links, backend),
        (CAME, false),
        GeminiLive::held,
    )
    .await
}

/// A spoken question, a second one spoken over its answer, the provider's
/// own interruption of that answer, a tool call, its result, the answer to
/// it, and an orderly close.
#[tokio::test]
async fn two_voice_turns_a_cut_and_a_tool_call() {
    with_gemini_voice_cassette(
        "live_websocket/two_voice_turns_a_cut_and_a_tool_call",
        |config, links| async move {
            let told = session(config, links.clone(), links.clone()).await;
            assert_two_turns_a_cut_and_a_tool(&told);
            assert!(
                told.person_started() >= 1,
                "the provider reported the interruption"
            );
        },
    )
    .await;
}

/// The wrapper's causes and needs, each by a session that is wrong for it.
#[tokio::test]
async fn a_session_that_skips_a_cause_or_is_early_for_a_need_fails_the_replay() {
    let unpinned = pin_causes_and_needs(
        ("gemini", CELL, 0),
        GEMINI_LIVE_SOCKET_RULES,
        |fault| async move {
            let (cassette, config, links) =
                gemini_voice(CassetteSpec::new(CELL), CassetteMode::Replay).await;
            let session = |backend| session(config, links.clone(), backend);
            wrong((cassette, links.clone()), fault, session).await
        },
    )
    .await;
    // Every cause and need the wrapper declares is pinned.
    let pins = [
        "pinned cause /setup[]",
        "pinned cause /realtimeInput[]",
        "pinned need /realtimeInput[]",
        "pinned need /toolResponse[]",
    ];
    assert_eq!(unpinned, pins);
}

/// A message is kept whole only alone under its key, with no handle to
/// resume a session and no audio outside a model turn.
#[test]
fn a_voice_message_that_holds_audio_or_a_handle_is_not_kept_whole() {
    use rig_cassette::http::link::{Dir, Layout, Message};
    use serde_json::{Value, json};
    let layout =
        |dir, message: Value| (GEMINI_LIVE_SOCKET_RULES.classify)(dir, &Message::Json(&message));
    let heard = json!({"inputTranscription": {"text": "hi"}});
    let usage = json!({"serverContent": heard, "usageMetadata": {"totalTokenCount": 3}});
    assert!(matches!(layout(Dir::Down, usage), Some(Layout::Whole)));
    assert!(matches!(
        layout(Dir::Up, json!({"setup": {"model": "m"}})),
        Some(Layout::Whole)
    ));
    for (dir, held) in [
        (
            Dir::Up,
            json!({"setup": {"sessionResumption": {"handle": "h"}}}),
        ),
        (
            Dir::Down,
            json!({"serverContent": heard, "sessionResumptionUpdate": {"newHandle": "h"}}),
        ),
        (Dir::Down, json!({"setupComplete": {}, "goAway": {}})),
        (
            Dir::Down,
            json!({"serverContent": {"note": {"data": "AAAA"}}}),
        ),
        (
            Dir::Down,
            json!({"toolCall": {"functionCalls": [{"audio": "AAAA"}]}}),
        ),
    ] {
        assert!(layout(dir, held.clone()).is_none(), "{held}");
    }
}
