use std::num::NonZeroU32;
use std::time::Duration;

use bytes::Bytes;
use serde_json::{Value, json};

use super::*;
use crate::live::tests::{Bench, audio};
use crate::live::{
    AudioFormat, CutSupport, LanguageTag, LiveControl, LiveEvent, LiveMachine, LiveMedia,
    LiveSocket, ReplyEndReason, ReplyStatus, Voice, VoiceId, encode,
};
use crate::providers::xai;

fn base_setup() -> LiveSetup {
    LiveSetup {
        model: GROK_VOICE_LATEST.into(),
        instructions: "Be concise.".into(),
        voice: Some(VoiceId::Named("Ara".into())),
        ..LiveSetup::default()
    }
}

#[test]
fn dial_urls_route_to_v1_realtime_with_bearer_auth() {
    let config = OpenAIConfig::with_key(&xai::DIALECT, "xai-test-key");
    let req = socket(&config, GROK_VOICE_LATEST).expect("valid socket request");
    assert_eq!(
        req.uri().to_string(),
        "wss://api.x.ai/v1/realtime?model=grok-voice-latest"
    );
    assert_eq!(
        req.headers()
            .get(http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok()),
        Some("Bearer xai-test-key")
    );

    let sb = sideband_socket(&config, "call_42").expect("valid sideband request");
    assert_eq!(
        sb.uri().to_string(),
        "wss://api.x.ai/v1/realtime?call_id=call_42"
    );

    // Base URL without `/v1` appends `/v1/realtime`; base URL already ending in `/v1` does not double it.
    let local_root = config.clone().with_base_url("http://127.0.0.1:8080");
    assert_eq!(
        socket(&local_root, GROK_VOICE_3)
            .expect("root url")
            .uri()
            .to_string(),
        "ws://127.0.0.1:8080/v1/realtime?model=grok-voice-3.0"
    );
    let local_v1 = config.with_base_url("http://127.0.0.1:8080/v1");
    assert_eq!(
        socket(&local_v1, GROK_VOICE_3)
            .expect("v1 url")
            .uri()
            .to_string(),
        "ws://127.0.0.1:8080/v1/realtime?model=grok-voice-3.0"
    );
}

#[test]
fn session_update_encodes_xai_wire_shape_and_formats() {
    let cases = [
        (
            AudioFormat::PCM_16K,
            json!({"type": "audio/pcm", "rate": 16000}),
        ),
        (
            AudioFormat::PCM_24K,
            json!({"type": "audio/pcm", "rate": 24000}),
        ),
        (
            AudioFormat::PCM_48K,
            json!({"type": "audio/pcm", "rate": 48000}),
        ),
        (AudioFormat::G711Mu, json!({"type": "audio/pcmu"})),
        (AudioFormat::G711A, json!({"type": "audio/pcma"})),
    ];

    for (fmt, expected_fmt) in cases {
        let machine = new(base_setup()).with_audio_format(fmt);
        assert_eq!(machine.input_format(), fmt);
        assert_eq!(machine.output_format(), fmt);
        assert!(machine.validate_setup().is_ok());

        let mut bench = Bench::open(machine);
        bench.read([json!({"type": "session.created"})]);
        let sent = bench.sent();
        let update = sent.first().expect("session.update sent");
        assert_eq!(update.get("type"), Some(&json!("session.update")));
        let session = update.get("session").expect("session object");
        assert_eq!(session.get("voice"), Some(&json!("Ara")));
        assert_eq!(session.get("instructions"), Some(&json!("Be concise.")));
        assert_eq!(
            session.get("turn_detection"),
            Some(&json!({"type": "server_vad"}))
        );
        assert_eq!(
            session.pointer("/audio/input/format"),
            Some(&expected_fmt),
            "input format mismatch for {fmt:?}"
        );
        assert_eq!(
            session.pointer("/audio/output/format"),
            Some(&expected_fmt),
            "output format mismatch for {fmt:?}"
        );
        // Must NOT leak OpenAI GA-only fields onto xAI wire.
        assert!(
            session.get("type").is_none(),
            "xAI session.update must omit OpenAI `type: realtime`: {session}"
        );
        assert!(
            session
                .pointer("/audio/input/transcription/model")
                .is_none(),
            "xAI session.update must omit OpenAI `gpt-4o-mini-transcribe`: {session}"
        );
    }
}

#[test]
fn validate_setup_rejects_unsupported_rates_for_xai_and_openai() {
    let odd_rate = AudioFormat::pcm16(NonZeroU32::new(12_345).expect("non-zero"));
    let bad_xai = new(base_setup()).with_audio_format(odd_rate);
    assert!(bad_xai.validate_setup().is_err());

    let bad_openai = Realtime::new(base_setup()).with_audio_format(AudioFormat::PCM_16K);
    assert!(bad_openai.validate_setup().is_err());
    assert!(Realtime::new(base_setup()).validate_setup().is_ok());
}

#[test]
fn handles_xai_and_ga_audio_deltas_language_hint_and_manual_turns() {
    let machine = new(base_setup())
        .with_audio_format(AudioFormat::PCM_16K)
        .manual_turns();
    let caps = machine.capabilities();
    assert_eq!(caps.cut, CutSupport::Provider);
    assert!(caps.language_in_place);
    assert!(caps.input_formats.contains(&AudioFormat::PCM_16K));
    assert!(caps.input_formats.contains(&AudioFormat::G711Mu));

    let mut bench = Bench::open(machine);
    bench.read([json!({"type": "session.created"})]);
    let sent = bench.sent();
    assert_eq!(
        sent.first()
            .and_then(|v| v.pointer("/session/turn_detection")),
        Some(&Value::Null),
        "manual_turns must serialize top-level turn_detection: null on xAI"
    );

    bench.read([json!({
        "type": "session.updated",
        "session": {"id": "xai_sess_1", "model": "grok-voice-latest", "turn_detection": null}
    })]);
    let ready_events = bench.told();
    assert!(ready_events.contains(&LiveEvent::Ready {
        session: Some("xai_sess_1".into()),
        model: "grok-voice-latest".into(),
    }));

    // EndOfSpeech in manual mode commits + triggers response.create.
    bench.media(LiveMedia::Audio(Bytes::from(vec![1_u8; 640])));
    bench.media(LiveMedia::EndOfSpeech);
    let after_eos = bench.sent();
    assert!(
        after_eos
            .iter()
            .any(|v| v.get("type") == Some(&json!("input_audio_buffer.commit")))
    );
    assert!(
        after_eos
            .iter()
            .any(|v| v.get("type") == Some(&json!("response.create")))
    );

    // Accept BOTH xAI `response.audio.delta` / `response.audio_transcript.delta`
    // AND GA `response.output_audio.delta` / `response.output_audio_transcript.delta`.
    let chunk_100ms = encode(&vec![0x11_u8; 3_200]); // 100 ms @ 16 kHz PCM16
    bench.read([
        json!({"type": "response.created", "response": {"id": "r1"}}),
        json!({
            "type": "response.audio.delta",
            "response_id": "r1",
            "item_id": "i1",
            "content_index": 0,
            "delta": chunk_100ms
        }),
        json!({
            "type": "response.audio_transcript.delta",
            "response_id": "r1",
            "delta": "Hello "
        }),
        json!({
            "type": "response.output_audio.delta",
            "response_id": "r1",
            "item_id": "i1",
            "content_index": 0,
            "delta": chunk_100ms
        }),
        json!({
            "type": "response.output_audio_transcript.delta",
            "response_id": "r1",
            "delta": "world."
        }),
        json!({"type": "response.done", "response": {"id": "r1", "status": "completed"}}),
    ]);
    let told = bench.told();
    assert_eq!(audio(&told), vec![(1, 0, 3_200), (1, 100, 3_200)]);
    assert!(told.contains(&LiveEvent::Said {
        reply: 1,
        text: "Hello ".into()
    }));
    assert!(told.contains(&LiveEvent::Said {
        reply: 1,
        text: "world.".into()
    }));
    assert!(told.contains(&LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Completed,
        why: ReplyEndReason::Provider,
    }));

    // SetLanguage sends `language_hint` and correlates on `session.updated`.
    let lang_cmd = bench.native(RealtimeControl::SetLanguage(
        LanguageTag::new("es").expect("valid tag"),
    ));
    let sent_after_lang = bench.sent();
    let lang_frame = sent_after_lang.last().expect("language update frame");
    assert_eq!(lang_frame.get("event_id"), Some(&json!("xai-1")));
    assert_eq!(
        lang_frame.pointer("/session/audio/input/transcription/language_hint"),
        Some(&json!("es"))
    );
    assert!(lang_frame.pointer("/session/type").is_none());

    bench.read([json!({
        "type": "session.updated",
        "event_id": "evt_lang",
        "session": {
            "audio": {
                "input": {
                    "transcription": {"language_hint": "es"}
                }
            }
        }
    })]);
    let acks = bench.told();
    assert!(acks.iter().any(|ev| matches!(
        ev,
        LiveEvent::Accepted { command, .. } if *command == lang_cmd
    )));

    // Observer audio predicate withholds xAI `response.audio.delta`.
    let audio_frame = json!({"type": "response.audio.delta", "delta": chunk_100ms});
    assert!(Realtime::<LiveSocket>::is_audio_wire_frame(
        audio_frame.as_object().expect("obj")
    ));
    let _ = Duration::ZERO;
    let _ = LiveControl::<RealtimeControl>::Close;
}
