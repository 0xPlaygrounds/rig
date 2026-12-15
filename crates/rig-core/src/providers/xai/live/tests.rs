use std::num::NonZeroU32;
use std::time::Duration;

use bytes::Bytes;
use serde_json::json;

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
fn dial_urls_route_to_v1_realtime_preserve_queries_and_check_dialect() {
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

    // Non-xAI OpenAIConfig is rejected by xai::live::socket.
    let openai_cfg = OpenAIConfig::new("sk-openai");
    assert!(socket(&openai_cfg, GROK_VOICE_LATEST).is_err());

    // Base URL without `/v1` appends `/v1/realtime`; base URL already ending in
    // `/v1` (with or without trailing slash and query string) never doubles `/v1`.
    let local_root = config.clone().with_base_url("http://127.0.0.1:8080");
    assert_eq!(
        socket(&local_root, GROK_VOICE_3)
            .expect("root url")
            .uri()
            .to_string(),
        "ws://127.0.0.1:8080/v1/realtime?model=grok-voice-3.0"
    );
    let local_v1 = config.clone().with_base_url("http://127.0.0.1:8080/v1");
    assert_eq!(
        socket(&local_v1, GROK_VOICE_3)
            .expect("v1 url")
            .uri()
            .to_string(),
        "ws://127.0.0.1:8080/v1/realtime?model=grok-voice-3.0"
    );
    let proxy_query = config.with_base_url("https://proxy.example/v1/?tenant=acme");
    assert_eq!(
        socket(&proxy_query, GROK_VOICE_LATEST)
            .expect("proxy query url")
            .uri()
            .to_string(),
        "wss://proxy.example/v1/realtime?tenant=acme&model=grok-voice-latest"
    );
}

#[test]
fn session_update_encodes_xai_wire_shape_and_asymmetric_formats() {
    let cases = [
        (
            AudioFormat::PCM_16K,
            AudioFormat::G711Mu,
            json!({"type": "audio/pcm", "rate": 16000}),
            json!({"type": "audio/pcmu"}),
        ),
        (
            AudioFormat::PCM_24K,
            AudioFormat::PCM_48K,
            json!({"type": "audio/pcm", "rate": 24000}),
            json!({"type": "audio/pcm", "rate": 48000}),
        ),
        (
            AudioFormat::G711A,
            AudioFormat::PCM_8K,
            json!({"type": "audio/pcma"}),
            json!({"type": "audio/pcm", "rate": 8000}),
        ),
    ];

    for (in_fmt, out_fmt, expected_in, expected_out) in cases {
        let machine = new(base_setup()).with_audio_formats(in_fmt, out_fmt);
        assert_eq!(machine.input_format(), in_fmt);
        assert_eq!(machine.output_format(), out_fmt);
        let caps = machine.capabilities();
        assert!(caps.input_formats.contains(&in_fmt));
        assert!(caps.output_formats.contains(&out_fmt));
        assert!(machine.validate_setup().is_ok());

        let mut bench = Bench::open(machine);
        // xAI greets with `conversation.created`; configure must fire once.
        bench.read([json!({"type": "conversation.created"})]);
        let sent = bench.sent();
        assert_eq!(sent.len(), 1);
        let update = sent.first().expect("session.update sent");
        assert_eq!(update.get("type"), Some(&json!("session.update")));
        let session = update.get("session").expect("session object");
        assert_eq!(session.get("voice"), Some(&json!("Ara")));
        assert_eq!(session.get("instructions"), Some(&json!("Be concise.")));
        assert_eq!(
            session.get("turn_detection"),
            Some(&json!({"type": "server_vad"}))
        );
        assert_eq!(session.pointer("/audio/input/format"), Some(&expected_in));
        assert_eq!(session.pointer("/audio/output/format"), Some(&expected_out));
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
fn validation_rejects_bad_rates_extra_format_overrides_and_redacts_xai_keys() {
    // The advertised formats are those validation accepts, each way.
    let caps = new(base_setup()).capabilities();
    assert_eq!(caps.input_formats, caps.output_formats);
    assert_eq!(caps.input_formats.len(), 9);
    for format in &caps.input_formats {
        let input = new(base_setup()).with_audio_formats(*format, AudioFormat::PCM_24K);
        let output = new(base_setup()).with_audio_formats(AudioFormat::PCM_24K, *format);
        assert!(input.validate_setup().is_ok() && output.validate_setup().is_ok());
    }
    let openai = Realtime::new(base_setup()).capabilities();
    assert_eq!(openai.input_formats, [AudioFormat::PCM_24K]);
    assert_eq!(openai.output_formats, [AudioFormat::PCM_24K]);
    for rate in [11_025, 96_000] {
        let odd = AudioFormat::pcm16(NonZeroU32::new(rate).expect("non-zero"));
        assert!(!caps.input_formats.contains(&odd));
        assert!(
            new(base_setup())
                .with_audio_format(odd)
                .validate_setup()
                .is_err()
        );
    }

    let odd_rate = AudioFormat::pcm16(NonZeroU32::new(12_345).expect("non-zero"));
    let bad_xai = new(base_setup()).with_audio_format(odd_rate);
    assert!(bad_xai.validate_setup().is_err());

    let bad_openai = Realtime::new(base_setup()).with_audio_format(AudioFormat::PCM_16K);
    assert!(bad_openai.validate_setup().is_err());
    assert!(Realtime::new(base_setup()).validate_setup().is_ok());

    // Conflicting audio format overrides in `setup.extra` are rejected pre-dial.
    let mut extra_override = base_setup();
    extra_override.extra = Some(json!({
        "audio": {"output": {"format": {"type": "audio/pcmu"}}}
    }));
    let err = new(extra_override)
        .with_audio_format(AudioFormat::PCM_48K)
        .validate_setup()
        .expect_err("extra audio.format override must fail validation");
    assert_eq!(err.field, "extra");

    // Accidentally pasting an `xai-` key into a rejected field is redacted.
    let mut key_in_voice = base_setup();
    key_in_voice.voice = Some(VoiceId::Custom {
        id: "xai-super-secret-canary-key-123456".into(),
    });
    let err = new(key_in_voice)
        .validate_setup()
        .expect_err("custom voice rejected");
    let rendered = err.to_string();
    assert!(
        !rendered.contains("xai-super-secret") && rendered.contains("<redacted>"),
        "SetupError must redact xai- key: {rendered}"
    );
}

#[test]
fn handles_g711_timing_cut_truncation_vad_to_manual_sync_and_language_hint() {
    // Start in server-VAD mode with asymmetric 16 kHz PCM input and 8 kHz G.711 u-law output.
    let machine = new(base_setup()).with_audio_formats(AudioFormat::PCM_16K, AudioFormat::G711Mu);
    let caps = machine.capabilities();
    assert_eq!(caps.cut, CutSupport::Provider);
    assert!(caps.language_in_place);
    assert_eq!(machine.input_format(), AudioFormat::PCM_16K);
    assert_eq!(machine.output_format(), AudioFormat::G711Mu);

    let mut bench = Bench::open(machine);
    bench.read([json!({"type": "conversation.created"})]);
    // Server switches session to manual turn detection (`turn_detection: null`).
    bench.read([json!({
        "type": "session.updated",
        "session": {"id": "xai_sess_1", "model": "grok-voice-latest", "turn_detection": null}
    })]);
    let ready_events = bench.told();
    assert!(ready_events.contains(&LiveEvent::Ready {
        session: Some("xai_sess_1".into()),
        model: "grok-voice-latest".into(),
        input: None,
        output: None,
    }));

    // Because server synced `turn_detection: null`, EndOfSpeech now commits + creates response.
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
    // 800 bytes of G.711 u-law (1 byte/sample @ 8 kHz) = exactly 100 ms per chunk.
    let chunk_100ms = encode(&vec![0x7f_u8; 800]);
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
    ]);
    let told = bench.told();
    assert_eq!(audio(&told), vec![(1, 0, 800), (1, 100, 800)]);
    assert!(told.iter().all(|ev| match ev {
        LiveEvent::Audio(chunk) => chunk.format == AudioFormat::G711Mu,
        _ => true,
    }));
    let said: Vec<_> = told
        .iter()
        .filter_map(|ev| match ev {
            LiveEvent::Said {
                reply: 1,
                text,
                done: false,
                ..
            } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(said, ["Hello ", "world."]);

    // Cut at 150 ms truncates item i1 to 150 ms and cancels the in-flight response.
    let _ = bench.control(LiveControl::Cut {
        reply: 1,
        played: Duration::from_millis(150),
    });
    let after_cut = bench.sent();
    assert!(
        after_cut
            .iter()
            .any(|v| v.get("type") == Some(&json!("response.cancel")))
    );
    assert!(after_cut.iter().any(|v| {
        v.get("type") == Some(&json!("conversation.item.truncate"))
            && v.get("item_id") == Some(&json!("i1"))
            && v.get("audio_end_ms") == Some(&json!(150))
    }));
    bench.read([json!({"type": "response.done", "response": {"id": "r1", "status": "cancelled"}})]);
    assert!(bench.told().contains(&LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    }));

    // SetLanguage sends `language_hint` and correlates on `session.updated`.
    let lang_cmd = bench.native(RealtimeControl::SetLanguage(
        LanguageTag::new("es").expect("valid tag"),
    ));
    let sent_after_lang = bench.sent();
    let lang_frame = sent_after_lang.last().expect("language update frame");
    assert_eq!(lang_frame.get("event_id"), Some(&json!("xai-2")));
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

    // OpenAI Realtime ignores top-level `turn_detection: null` when nested VAD is present.
    let mut oa = Bench::open(Realtime::new(base_setup()));
    oa.read([
        json!({"type": "session.created"}),
        json!({
            "type": "session.updated",
            "session": {
                "id": "oa_1",
                "model": "gpt-realtime",
                "turn_detection": null,
                "audio": {"input": {"turn_detection": {"type": "server_vad"}}}
            }
        }),
    ]);
    let before = oa.sent().len();
    oa.media(LiveMedia::EndOfSpeech);
    assert_eq!(
        oa.sent().len(),
        before,
        "OpenAI Realtime must not switch to manual turns on top-level turn_detection: null"
    );

    // Observer audio predicate withholds xAI `response.audio.delta`.
    let audio_frame = json!({"type": "response.audio.delta", "delta": chunk_100ms});
    assert!(Realtime::<LiveSocket>::is_audio_wire_frame(
        audio_frame.as_object().expect("obj")
    ));
}
