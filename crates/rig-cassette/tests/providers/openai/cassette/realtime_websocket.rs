//! A Realtime voice session over one WebSocket, recorded as a link with no
//! audio in it: each payload is held as its length and whether it is
//! silence.
//!
//! The machine is the real one on the real socket adapter. The microphone
//! is a committed synthetic clip, and the provider detects the turns.

use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::realtime::Realtime;
use rig::ws_client::WebSocketClientExt;
use rig_cassette::http::link::Links;
use rig_cassette::http::{CassetteMode, CassetteSpec};

use super::super::support::{REALTIME_SOCKET_RULES, openai_voice, with_openai_voice_cassette};
use crate::voice::{
    HEARD, Told, assert_two_turns_a_cut_and_a_tool, pin_causes_and_needs, setup,
    two_turns_a_cut_and_a_tool, wrong,
};

const MODEL: &str = "gpt-realtime-mini";
const CELL: &str = "realtime_websocket/two_voice_turns_a_cut_and_a_tool_call";

async fn session(config: OpenAIConfig, links: Links, backend: impl WebSocketClientExt) -> Told {
    let dial = config.realtime_socket(MODEL).expect("a handshake request");
    let machine = Realtime::new(setup(MODEL));
    two_turns_a_cut_and_a_tool(
        machine,
        dial,
        (&links, backend),
        (HEARD, false),
        Realtime::held,
    )
    .await
}

/// A spoken question, a second one spoken over its answer, the provider's
/// own cut of that answer truncated to what was heard, a tool call, its
/// result, the answer to it, and an orderly close.
#[tokio::test]
async fn two_voice_turns_a_cut_and_a_tool_call() {
    with_openai_voice_cassette(
        "realtime_websocket/two_voice_turns_a_cut_and_a_tool_call",
        REALTIME_SOCKET_RULES,
        |config, links| async move {
            let told = session(config, links.clone(), links.clone()).await;
            assert_two_turns_a_cut_and_a_tool(&told);
            assert!(
                told.session().is_some_and(|id| id.starts_with("sess_")),
                "the session has an id"
            );
            assert!(
                told.person_started() >= 2,
                "the provider heard both questions"
            );
            // The laws hold the cut to what the person had heard, which was some of it.
            let (reply, played) = told.truncated().expect("where it cut the reply");
            assert_eq!(reply, 1, "the reply that was cut");
            assert!(!played.is_zero(), "some of it was played");
        },
    )
    .await;
}

/// The wrapper's causes and needs, each by a session that is wrong for it.
#[tokio::test]
async fn a_session_that_skips_a_cause_or_is_early_for_a_need_fails_the_replay() {
    let unpinned = pin_causes_and_needs(
        ("openai", CELL, 0),
        REALTIME_SOCKET_RULES,
        |fault| async move {
            let (spec, mode) = (CassetteSpec::new(CELL), CassetteMode::Replay);
            let (cassette, config, links) = openai_voice(spec, REALTIME_SOCKET_RULES, mode).await;
            let session = |backend| session(config, links.clone(), backend);
            wrong((cassette, links.clone()), fault, session).await
        },
    )
    .await;
    // A microphone frame went out between the truncation and its confirmation,
    // so this tape does not show that the one waits for the other.
    let pins = [
        r#"pinned cause /type["session.update"]"#,
        r#"pinned cause /type["input_audio_buffer.append"]"#,
        r#"unpinned cause /type["conversation.item.truncate"]"#,
        r#"pinned cause /type["response.create"]"#,
        r#"pinned need /type["session.update"]"#,
        r#"pinned need /type["input_audio_buffer.append"]"#,
        r#"pinned need /type["conversation.item.create"]"#,
    ];
    assert_eq!(unpinned, pins);
}

/// A kind that can hold audio keeps listed fields, none of them audio, and
/// a kind kept whole is refused when it holds audio or a secret.
#[test]
fn a_voice_message_that_holds_audio_or_a_secret_is_not_kept_whole() {
    use rig_cassette::http::link::{Dir, Layout, Message};
    use serde_json::{Value, json};
    let layout =
        |dir, message: Value| (REALTIME_SOCKET_RULES.classify)(dir, &Message::Json(&message));
    for (dir, kind) in [
        (Dir::Up, "conversation.item.create"),
        (Dir::Down, "conversation.item.added"),
        (Dir::Down, "conversation.item.done"),
    ] {
        let kept = layout(dir, json!({"type": kind}));
        let no_audio = |kept: &[(&str, _)]| !kept.iter().any(|(at, _)| at.contains("audio"));
        assert!(
            matches!(kept, Some(Layout::Fields(kept)) if no_audio(kept)),
            "{kind}"
        );
    }
    let done = |extra: Value| json!({"type": "response.done", "response": extra});
    assert!(matches!(
        layout(Dir::Down, done(json!({}))),
        Some(Layout::Whole)
    ));
    let model = done(json!({"system_fingerprint": "fp_1"}));
    assert!(matches!(layout(Dir::Down, model), Some(Layout::Whole)));
    for held in [
        json!({"output": [{"content": [{"audio": "AAAA"}]}]}),
        json!({"client_secret": {"value": "ek_1"}}),
        json!({"resume_handle": "h"}),
        json!({"transport": {"fingerprint": "sha-256 0A:1B"}}),
        json!({"transport": {"sdp": "v=0"}, "system_fingerprint": "fp_1"}),
        json!({"ice_candidates": ["192.0.2.1"]}),
    ] {
        assert!(layout(Dir::Down, done(held.clone())).is_none(), "{held}");
    }
}
