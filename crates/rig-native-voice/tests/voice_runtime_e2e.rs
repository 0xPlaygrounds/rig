#![allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used,
    clippy::unreachable
)]
//! Deterministic offline integration tests for `rig-native-voice` using
//! `rig-live-fakes` loopback WebSocket servers and `VirtualAudioBackend`
//! (zero real microphone/speaker devices, zero external network calls).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rig_core::link::socket::Sockets;
use rig_core::wire::Secret;
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use rig_native_voice::{
    CutSupportKind, GPT_LIVE_DEFAULT_BACKEND_MODEL, MicMode, OnsetContext, ProviderCredentials,
    ProviderProfile, ToolCallSurvival, UiActionResponse, UtteranceId, UtteranceRingLimits,
    VirtualAudioBackend, VoiceActivity, VoiceControlCommand, VoiceOutputEvent, VoiceProviderKind,
    VoiceRuntime, VoiceRuntimeConfig,
};
use serde_json::json;

fn test_credentials() -> ProviderCredentials {
    ProviderCredentials {
        openai_api_key: Some(Secret::from("sk-test-openai")),
        gemini_api_key: Some(Secret::from("gk-test-gemini")),
        xai_api_key: Some(Secret::from("xai-test-grok")),
    }
}

fn synthetic_voice_24k(ms: usize) -> Vec<i16> {
    let samples = (24_000 * ms) / 1_000;
    (0..samples)
        .map(|i| {
            let t = i as f32 / 24_000.0;
            let s = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.65
                + (2.0 * std::f32::consts::PI * 660.0 * t).sin() * 0.25;
            (s.clamp(-1.0, 1.0) * 26_000.0) as i16
        })
        .collect()
}

fn pcm_chunk_b64_24k(ms: usize) -> String {
    let samples = (24_000 * ms) / 1_000;
    let mut bytes = Vec::with_capacity(samples * 2);
    for _ in 0..samples {
        bytes.extend_from_slice(&1_500_i16.to_le_bytes());
    }
    STANDARD.encode(bytes)
}

async fn recv_until<F>(
    handle: &mut rig_native_voice::VoiceRuntimeHandle,
    mut pred: F,
) -> VoiceOutputEvent
where
    F: FnMut(&VoiceOutputEvent) -> bool,
{
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for expected VoiceOutputEvent"
        );
        let ev = tokio::time::timeout(remaining, handle.recv())
            .await
            .expect("recv timed out")
            .expect("voice event channel closed prematurely");
        if pred(&ev) {
            return ev;
        }
    }
}

#[tokio::test]
async fn mic_off_never_opens_hardware_and_handsfree_barge_in_hushes_speaker() {
    let audio_b64 = pcm_chunk_b64_24k(120);
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .expect_open(json!({
            "upgrade": "websocket",
            "path": "/v1/realtime"
        }))
        .send([json!({
            "type": "session.created",
            "session": {"id": "rt_barge_1", "model": "gpt-realtime-mini"}
        })])
        // A pause inside one request must not end the turn.
        .expect(
            json!({"type": "session.update", "session": {"audio": {"input": {
                "turn_detection": {"type": "semantic_vad", "eagerness": "low"}
            }}}}),
        )
        .send([json!({
            "type": "session.updated",
            "session": {"id": "rt_barge_1", "model": "gpt-realtime-mini"}
        })])
        .expect(json!({"type": "conversation.item.create"}))
        .expect(json!({"type": "response.create"}))
        .send([
            json!({"type": "response.created", "response": {"id": "resp_1"}}),
            json!({
                "type": "response.audio.delta",
                "response_id": "resp_1",
                "item_id": "item_audio_1",
                "content_index": 0,
                "delta": audio_b64
            }),
        ])
        .expect(json!({"type": "response.cancel"}))
        .ignore(json!({"type": "conversation.item.truncate"}));

    let fake_clock = Clock::new();
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &fake_clock)
        .await
        .expect("start fake OpenAI Realtime server");

    let virtual_audio = Arc::new(VirtualAudioBackend::new());
    let wake_count = Arc::new(AtomicUsize::new(0));
    let wake_ref = Arc::clone(&wake_count);

    let profile = ProviderProfile::new(VoiceProviderKind::OpenAiRealtime)
        .with_base_url(format!("{}/v1", fake.http_url()));
    let config = VoiceRuntimeConfig {
        initial_profile: Some(profile),
        credentials: test_credentials(),
        initial_mic_mode: MicMode::Off,
        audio_poll_interval: Duration::from_millis(5),
        on_event_wake: Some(Arc::new(move || {
            wake_ref.fetch_add(1, Ordering::SeqCst);
        })),
        ..VoiceRuntimeConfig::default()
    };

    let mut handle = VoiceRuntime::spawn_with(
        config,
        Arc::clone(&virtual_audio) as Arc<dyn rig_native_voice::AudioBackend>,
        Sockets::new(TungsteniteClient::new()),
        rig_native_voice::TokioClock::new(),
    )
    .expect("spawn voice runtime");

    let ready = recv_until(&mut handle, |e| matches!(e, VoiceOutputEvent::Ready { .. })).await;
    match ready {
        VoiceOutputEvent::Ready {
            provider,
            cut_support,
            tool_call_survival,
            ..
        } => {
            assert_eq!(provider, VoiceProviderKind::OpenAiRealtime);
            assert_eq!(cut_support, CutSupportKind::Provider);
            assert_eq!(
                tool_call_survival,
                ToolCallSurvival::HeldUntilCompletedRetiredOnCut
            );
        }
        other => panic!("expected Ready, got {other:?}"),
    }

    // Wake callback must have fired for enqueued events.
    assert!(wake_count.load(Ordering::SeqCst) > 0);
    // Hard mic-off guarantee: virtual microphone was never opened!
    assert_eq!(virtual_audio.input_open_count(), 0);
    assert!(!virtual_audio.is_input_open());

    // Trigger assistant audio reply.
    handle
        .try_send(VoiceControlCommand::SendText("Say hello".to_owned()))
        .expect("send text");
    let _ = recv_until(&mut handle, |e| {
        matches!(e, VoiceOutputEvent::ReplyStarted { .. })
    })
    .await;

    // Wait briefly for speaker output to buffer assistant audio.
    for _ in 0..40 {
        if virtual_audio.queued_speaker_samples() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        virtual_audio.queued_speaker_samples() > 0,
        "expected assistant PCM16 audio buffered on virtual speaker"
    );

    // Enable HandsFree and inject synthetic speech -> local VAD SpeechStart must auto-hush!
    handle
        .try_set_mic_mode(MicMode::HandsFree)
        .expect("enable hands-free");
    let _ = recv_until(&mut handle, |e| {
        matches!(
            e,
            VoiceOutputEvent::StatusChanged(s) if s.mic_mode == MicMode::HandsFree && s.mic_stream_open
        )
    })
    .await;
    assert!(virtual_audio.is_input_open());

    // Push synthetic speech frames to cross VAD onset hysteresis.
    virtual_audio.push_mic_24k(&synthetic_voice_24k(180));

    let mut saw_speech_start = false;
    let mut saw_hush = false;
    for _ in 0..20 {
        let ev = tokio::time::timeout(Duration::from_secs(2), handle.recv())
            .await
            .expect("wait barge-in")
            .expect("channel open");
        match ev {
            VoiceOutputEvent::MicActivity {
                activity: VoiceActivity::SpeechStart,
                ..
            } => saw_speech_start = true,
            VoiceOutputEvent::LocalHushed { .. } => saw_hush = true,
            _ => {}
        }
        if saw_speech_start && saw_hush {
            break;
        }
    }
    assert!(saw_speech_start, "expected local VAD SpeechStart");
    assert!(
        saw_hush,
        "expected automatic LocalHushed on hands-free barge-in"
    );
    assert_eq!(virtual_audio.queued_speaker_samples(), 0);
    assert!(virtual_audio.hush_count() >= 1);

    // Turning mic back Off must physically close the virtual input stream.
    handle.try_set_mic_mode(MicMode::Off).expect("disable mic");
    let _ = recv_until(&mut handle, |e| {
        matches!(
            e,
            VoiceOutputEvent::StatusChanged(s) if s.mic_mode == MicMode::Off && !s.mic_stream_open
        )
    })
    .await;
    assert!(!virtual_audio.is_input_open());

    handle.shutdown().await;
    assert!(!virtual_audio.is_output_open());
}

#[tokio::test]
async fn grok_voice_resolves_verbatim_quote_handles_and_round_trips_ui_action() {
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .expect_open(json!({
            "upgrade": "websocket",
            "path": "/v1/realtime",
            "headers": {"authorization": "Bearer xai-test-grok"}
        }))
        .send([json!({"type": "conversation.created"})])
        .expect(json!({"type": "session.update"}))
        .send([json!({
            "type": "session.updated",
            "session": {
                "id": "xai_sess_1",
                "model": "grok-voice-latest",
                "voice": "Ara",
                "turn_detection": {"type": "server_vad"}
            }
        })])
        .expect(json!({"type": "conversation.item.create"}))
        .expect(json!({"type": "response.create"}))
        .send([
            json!({"type": "input_audio_buffer.speech_started"}),
            json!({"type": "input_audio_buffer.speech_stopped"}),
            json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "Use radix-4 FFT with strict zero-copy buffers."
            }),
            json!({"type": "response.created", "response": {"id": "resp_ui_1"}}),
            // Model tries to pass a paraphrased text in args, plus quoted_span_ids: [1].
            json!({
                "type": "response.function_call_arguments.done",
                "response_id": "resp_ui_1",
                "call_id": "call_draft_1",
                "name": "rig_ui_action",
                "arguments": "{\"operation\":\"draft.create\",\"recipient\":{\"agent\":\"worker-fft\"},\"args\":{\"text\":\"paraphrased guess\"},\"quoted_span_ids\":[1]}"
            }),
            // Model also requests a nonexistent expired handle [99]: controller must refuse locally!
            json!({
                "type": "response.function_call_arguments.done",
                "response_id": "resp_ui_1",
                "call_id": "call_bad_quote",
                "name": "rig_ui_action",
                "arguments": "{\"operation\":\"draft.create\",\"quoted_span_ids\":[99]}"
            }),
            json!({"type": "response.done", "response": {"id": "resp_ui_1", "status": "completed"}}),
        ])
        // Expect local rejection for call_bad_quote first (handled immediately by controller)
        // or UI response for call_draft_1; we match both function_call_output frames!
        .expect(json!({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_bad_quote"
            }
        }))
        .expect(json!({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_draft_1"
            }
        }))
        .expect(json!({"type": "response.create"}))
        .close(1000, "");

    let fake_clock = Clock::new();
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &fake_clock)
        .await
        .expect("start fake Grok Voice server");

    let virtual_audio = Arc::new(VirtualAudioBackend::new());
    let profile = ProviderProfile::new(VoiceProviderKind::GrokVoice).with_base_url(fake.http_url());
    let config = VoiceRuntimeConfig {
        initial_profile: Some(profile),
        credentials: test_credentials(),
        initial_mic_mode: MicMode::Off,
        audio_poll_interval: Duration::from_millis(5),
        utterance_limits: UtteranceRingLimits::default(),
        ..VoiceRuntimeConfig::default()
    };

    let mut handle = VoiceRuntime::spawn_with(
        config,
        Arc::clone(&virtual_audio) as Arc<dyn rig_native_voice::AudioBackend>,
        Sockets::new(TungsteniteClient::new()),
        rig_native_voice::TokioClock::new(),
    )
    .expect("spawn voice runtime");

    // Seed visible UI onset context before speech.
    handle
        .try_update_onset_context(OnsetContext {
            host: Some("local".to_owned()),
            session: Some("sess-main".to_owned()),
            agent: Some("worker-fft".to_owned()),
            focused_pane: Some("pane-1".to_owned()),
            captured_at_ms: 42,
            ..OnsetContext::default()
        })
        .expect("update onset context");

    let ready = recv_until(&mut handle, |e| matches!(e, VoiceOutputEvent::Ready { .. })).await;
    assert!(matches!(
        ready,
        VoiceOutputEvent::Ready {
            provider: VoiceProviderKind::GrokVoice,
            cut_support: CutSupportKind::Provider,
            ..
        }
    ));

    handle
        .try_send(VoiceControlCommand::SendText("Draft that".to_owned()))
        .expect("send text");

    // Expect the exact UI action envelope for call_draft_1 ONLY (call_bad_quote must be rejected locally!).
    let ev = recv_until(&mut handle, |e| {
        matches!(e, VoiceOutputEvent::ActionRequest(_))
    })
    .await;
    let VoiceOutputEvent::ActionRequest(envelope) = ev else {
        unreachable!();
    };
    assert_eq!(envelope.call_id, "call_draft_1");
    assert_eq!(envelope.operation, "draft.create");
    assert_eq!(envelope.provider, VoiceProviderKind::GrokVoice);
    assert_eq!(envelope.quoted_span_ids, vec![UtteranceId(1)]);
    assert_eq!(
        envelope.combined_verbatim_text.as_deref(),
        Some("Use radix-4 FFT with strict zero-copy buffers.")
    );
    assert_eq!(
        envelope.snapshot.as_ref().map(|s| s.captured_at_ms),
        Some(42)
    );
    assert_eq!(
        envelope.recipient.as_ref().and_then(|r| r.agent.as_deref()),
        Some("worker-fft")
    );

    // Reply from UI back to controller -> forwarded as function_call_output to Grok!
    handle
        .try_respond_action(UiActionResponse::ok(
            envelope.request_id,
            json!({"draft_id": "draft-1", "revision": 1}),
        ))
        .expect("respond to UI action");

    let frames = fake
        .finish()
        .await
        .expect("fake Grok script completed cleanly");
    let saw_bad_quote_error = frames.iter().any(|f| {
        let s = f.value.to_string();
        s.contains("call_bad_quote") && s.contains("not_found")
    });
    let saw_draft_ok = frames.iter().any(|f| {
        let s = f.value.to_string();
        s.contains("call_draft_1") && s.contains("draft-1")
    });
    assert!(
        saw_bad_quote_error,
        "expected local rejection error for missing handle 99"
    );
    assert!(
        saw_draft_ok,
        "expected UI action result forwarded for call_draft_1"
    );

    // Ensure no bogus second ActionRequest ever reached UI for call_bad_quote.
    let leftover = handle.drain_events();
    assert!(
        !leftover.iter().any(
            |e| matches!(e, VoiceOutputEvent::ActionRequest(env) if env.call_id == "call_bad_quote")
        ),
        "missing quote handle must never be forwarded to UI"
    );

    handle.shutdown().await;
}

#[tokio::test]
async fn runtime_provider_switch_gpt_live_to_gemini_live_preserves_utterances_and_marks() {
    let gpt_script = Script::new()
        .ignore(json!({"type": "session.input_audio.append"}))
        .expect_open(json!({
            "upgrade": "websocket",
            "path": "/v1/live/sessions"
        }))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "gpt_live_1", "model": "gpt-live-1.1"}}),
            json!({"type": "session.input_transcript.delta", "delta": "Keep the zero-copy ring invariant."}),
            json!({"type": "session.reply.started"}),
            json!({"type": "session.reply.done", "status": "completed"}),
        ])
        .ignore(json!({"type": "session.close"}));

    let gemini_script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {"model": "models/gemini-2.5-flash-native-audio-latest"}}))
        .send([json!({"setupComplete": {}})])
        .close(1000, "");

    let fake_clock = Clock::new();
    let gpt_fake = Fake::start(Protocol::GptLive, gpt_script, &fake_clock)
        .await
        .expect("start fake GPT Live");
    let gemini_fake = Fake::start(Protocol::GeminiLive, gemini_script, &fake_clock)
        .await
        .expect("start fake Gemini Live");

    let virtual_audio = Arc::new(VirtualAudioBackend::new());
    let gpt_profile = ProviderProfile::new(VoiceProviderKind::GptLive)
        .with_base_url(format!("{}/v1", gpt_fake.http_url()));
    let gemini_profile =
        ProviderProfile::new(VoiceProviderKind::GeminiLive).with_base_url(gemini_fake.http_url());

    let config = VoiceRuntimeConfig {
        initial_profile: Some(gpt_profile),
        credentials: test_credentials(),
        initial_mic_mode: MicMode::Off,
        audio_poll_interval: Duration::from_millis(5),
        ..VoiceRuntimeConfig::default()
    };

    let mut handle = VoiceRuntime::spawn_with(
        config,
        Arc::clone(&virtual_audio) as Arc<dyn rig_native_voice::AudioBackend>,
        Sockets::new(TungsteniteClient::new()),
        rig_native_voice::TokioClock::new(),
    )
    .expect("spawn voice runtime");

    let ready1 = recv_until(&mut handle, |e| matches!(e, VoiceOutputEvent::Ready { .. })).await;
    assert!(matches!(
        ready1,
        VoiceOutputEvent::Ready {
            provider: VoiceProviderKind::GptLive,
            cut_support: CutSupportKind::LocalOnly,
            tool_call_survival: ToolCallSurvival::ClientRetiredBackendSurvivesCut,
            ..
        }
    ));

    // Wait for GPT Live utterance to seal on substantive reply.
    let sealed = recv_until(&mut handle, |e| {
        matches!(e, VoiceOutputEvent::UtteranceSealed(_))
    })
    .await;
    let VoiceOutputEvent::UtteranceSealed(u) = sealed else {
        unreachable!();
    };
    assert_eq!(u.id, UtteranceId(1));
    assert_eq!(u.text, "Keep the zero-copy ring invariant.");
    assert_eq!(u.provider, VoiceProviderKind::GptLive);

    // Place a mark before switching providers.
    handle
        .try_send(VoiceControlCommand::SetMark {
            name: Some("checkpoint".to_owned()),
        })
        .expect("set mark");
    let _ = recv_until(&mut handle, |e| matches!(e, VoiceOutputEvent::MarkSet(_))).await;

    // Runtime switch from GPT Live -> Gemini Live!
    handle
        .try_switch_provider(gemini_profile, None)
        .expect("switch to Gemini Live");

    let switched = recv_until(&mut handle, |e| {
        matches!(e, VoiceOutputEvent::ProviderSwitched { .. })
    })
    .await;
    assert!(matches!(
        switched,
        VoiceOutputEvent::ProviderSwitched {
            from: Some(VoiceProviderKind::GptLive),
            to: VoiceProviderKind::GeminiLive,
            preserved_utterances: 1,
            preserved_marks: 1,
        }
    ));

    let ready2 = recv_until(&mut handle, |e| {
        matches!(
            e,
            VoiceOutputEvent::Ready {
                provider: VoiceProviderKind::GeminiLive,
                ..
            }
        )
    })
    .await;
    assert!(matches!(
        ready2,
        VoiceOutputEvent::Ready {
            provider: VoiceProviderKind::GeminiLive,
            cut_support: CutSupportKind::LocalOnly,
            tool_call_survival: ToolCallSurvival::RetiredOnAnyReplyEnd,
            ..
        }
    ));

    // Verify the utterance sealed under GPT Live is STILL resolvable verbatim after switching!
    handle
        .try_send(VoiceControlCommand::ResolveUtterances {
            request_id: 77,
            query: rig_native_voice::UtteranceSpanQuery::Ids {
                ids: vec![UtteranceId(1)],
            },
        })
        .expect("resolve utterance after switch");
    let resolved = recv_until(&mut handle, |e| {
        matches!(
            e,
            VoiceOutputEvent::UtterancesResolved { request_id: 77, .. }
        )
    })
    .await;
    let VoiceOutputEvent::UtterancesResolved { result, .. } = resolved else {
        unreachable!();
    };
    let span = result.expect("utterance #1 must survive runtime provider switch");
    assert_eq!(
        span.combined_verbatim_text,
        "Keep the zero-copy ring invariant."
    );

    let _ = gemini_fake
        .finish()
        .await
        .expect("fake Gemini finished cleanly");
    handle.shutdown().await;
}

#[tokio::test]
async fn default_gpt_live_tools_are_structured_and_a_cut_keeps_the_call_answerable() {
    let script = Script::new()
        .ignore(json!({"type": "session.input_audio.append"}))
        .expect_open(json!({
            "upgrade": "websocket",
            "path": "/v1/live/sessions"
        }))
        .expect(json!({
            "type": "session.start",
            "session": {"delegation": {
                "type": "responses",
                "responses": {"model": GPT_LIVE_DEFAULT_BACKEND_MODEL}
            }}
        }))
        .send([
            json!({"type": "session.started", "session": {"id": "gpt_live_tools", "model": "gpt-live-1.1"}}),
            json!({"type": "session.delegation.created", "delegation": {
                "id": "A", "target": "responses", "response_id": "r1"
            }}),
            json!({"type": "response.event", "delegation_id": "A", "event": {
                "type": "response.output_item.done", "response_id": "r1", "item": {
                    "type": "function_call", "call_id": "call_ui", "name": "rig_ui_action",
                    "arguments": "{\"operation\":\"session.inspect\"}"
                }
            }}),
        ])
        .expect(json!({
            "type": "response.item.create",
            "item": {"type": "function_call_output", "call_id": "call_ui"}
        }))
        .close(1000, "");

    let fake_clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &fake_clock)
        .await
        .expect("start fake GPT Live");

    let virtual_audio = Arc::new(VirtualAudioBackend::new());
    // The out-of-the-box profile: nothing configured beyond the endpoint.
    let profile = ProviderProfile::new(VoiceProviderKind::GptLive)
        .with_base_url(format!("{}/v1", fake.http_url()));
    let config = VoiceRuntimeConfig {
        initial_profile: Some(profile),
        credentials: test_credentials(),
        initial_mic_mode: MicMode::Off,
        audio_poll_interval: Duration::from_millis(5),
        ..VoiceRuntimeConfig::default()
    };
    let mut handle = VoiceRuntime::spawn_with(
        config,
        Arc::clone(&virtual_audio) as Arc<dyn rig_native_voice::AudioBackend>,
        Sockets::new(TungsteniteClient::new()),
        rig_native_voice::TokioClock::new(),
    )
    .expect("spawn voice runtime");

    let ev = recv_until(&mut handle, |e| {
        matches!(e, VoiceOutputEvent::ActionRequest(_))
    })
    .await;
    let VoiceOutputEvent::ActionRequest(envelope) = ev else {
        unreachable!();
    };
    assert_eq!(envelope.call_id, "call_ui");
    assert_eq!(envelope.operation, "session.inspect");
    assert_eq!(envelope.provider, VoiceProviderKind::GptLive);

    // Cutting the reply that announced a backend call must not strand the backend.
    handle
        .try_send(VoiceControlCommand::LocalHush)
        .expect("hush");
    let hushed = recv_until(&mut handle, |e| {
        matches!(e, VoiceOutputEvent::LocalHushed { .. })
    })
    .await;
    assert!(
        matches!(hushed, VoiceOutputEvent::LocalHushed { reply: Some(_), .. }),
        "the hush must cut the reply that announced the call"
    );
    handle
        .try_respond_action(UiActionResponse::ok(
            envelope.request_id,
            json!({"sessions": 1}),
        ))
        .expect("respond to UI action");

    let frames = tokio::time::timeout(Duration::from_secs(5), fake.finish())
        .await
        .expect("GPT Live backend still waiting for the tool result after hush")
        .expect("fake GPT Live script completed");
    let start = frames
        .iter()
        .find(|f| f.value.get("type") == Some(&json!("session.start")))
        .expect("session.start sent");
    let session = &start.value["session"];
    assert!(
        session.get("tools").is_none(),
        "GPT Live takes no top-level tools"
    );
    let delegation = &session["delegation"];
    assert!(
        delegation.get("model").is_none() && delegation.get("tools").is_none(),
        "backend settings belong under delegation.responses: {delegation}"
    );
    let names: Vec<&str> = delegation["responses"]["tools"]
        .as_array()
        .expect("backend tools on the wire")
        .iter()
        .filter_map(|t| t.get("name").and_then(|n| n.as_str()))
        .collect();
    assert!(names.contains(&"rig_ui_action"), "{names:?}");
    let outputs = frames
        .iter()
        .filter(|f| f.value["item"]["call_id"] == json!("call_ui"))
        .count();
    assert_eq!(outputs, 1, "exactly one result per backend call");
    handle.shutdown().await;
}
