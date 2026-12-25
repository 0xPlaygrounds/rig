//! Sealed held-out engine test for M8 (`LiveEvent::ToolCallEnded`):
//! drives the real `rig_voice::engine::spawn_at` session loop against a local
//! `rig-live-fakes` Gemini Live WebSocket server using `Source::Wire` (zero
//! audio hardware, zero network).

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_core::message::ToolName;
use rig_harness_test_support::scratch_dir;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use rig_voice::engine::{Config, Down, Provider, Source, Up, spawn_at};
use rig_voice::trace::Trace;
use serde_json::json;

/// Single `engine::Config` literal for H9 so candidate-specific extra fields
/// can be adapted in one place without touching any test assertion.
fn h9_wire_gemini_config(
    wire_in: PathBuf,
    wire_out: PathBuf,
    tools: Vec<ToolDefinition>,
) -> Config {
    Config {
        provider: Provider::Gemini,
        model: "gemini-live".to_owned(),
        voice: None,
        key: "test-key".to_owned(),
        instructions: "Held-out M8 engine cancellation test.".to_owned(),
        tools,
        source: Source::Wire(wire_in),
        speaker: false,
        wire_out: Some(wire_out),
        barge_in: false,
        echo_cancel: false,
        gate: 300,
        turn_detection: None,
        recover_bursts: false,
        idle_close: None,
        trace: Trace::default(),
        record: None,
    }
}

/// H9 / M8: When the provider issues a tool call and withdraws it before any
/// `Down::Result` is sent (`toolCallCancellation` -> `LiveEvent::ToolCallEnded`),
/// the real engine session loop must deliver `Up::CallCancelled { id }` matching
/// the `Up::Call` id AND clear the pending call so a queued `Down::Note` is sent
/// to the provider instead of stalling forever.
#[test]
fn h9_withdrawn_call_reaches_the_holder_and_frees_the_note() {
    let dir = scratch_dir("heldout-h9-cancel");
    let wire_in = dir.join("in.sock");
    let wire_out = dir.join("out.sock");

    let tool_name = ToolName::new("desktop_observe");
    assert!(tool_name.is_ok(), "valid desktop_observe tool name");
    let Ok(tool_name) = tool_name else {
        return;
    };
    let tools = vec![ToolDefinition::new(
        tool_name,
        "Observe desktop",
        json!({"type": "object"}),
    )];

    let note_text = "H9_QUEUED_NOTE_DELIVERED";
    let script = Script::new()
        .ignore(json!({"realtimeInput": {}}))
        .expect_open(json!({
            "path": "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
        }))
        .expect(json!({"setup": {"model": "models/gemini-live"}}))
        .send([
            json!({"setupComplete": {}}),
            json!({
                "toolCall": {
                    "functionCalls": [{
                        "id": "call_1",
                        "name": "desktop_observe",
                        "args": {}
                    }]
                }
            }),
            json!({"toolCallCancellation": {"ids": ["call_1"]}}),
            json!({"serverContent": {"turnComplete": true}}),
        ])
        .expect(json!({
            "clientContent": {
                "turns": [{
                    "role": "user",
                    "parts": [{"text": note_text}]
                }]
            }
        }));

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    assert!(runtime.is_ok(), "build current-thread tokio runtime");
    let Ok(runtime) = runtime else {
        return;
    };

    runtime.block_on(async {
        let clock = Clock::new();
        let fake = Fake::start(Protocol::GeminiLive, script, &clock).await;
        assert!(fake.is_ok(), "start rig-live-fakes GeminiLive server");
        let Ok(fake) = fake else {
            return;
        };

        let config = h9_wire_gemini_config(wire_in, wire_out, tools);
        let spawned = spawn_at(config, fake.http_url(), || {});
        assert!(spawned.is_ok(), "spawn_at local GeminiLive fake");
        let Ok(handle) = spawned else {
            return;
        };

        // Bounded wait (< 5 s) for both Up::Call and Up::CallCancelled { id } so
        // an M8 fault fails promptly by assertion rather than hanging.
        let mut call_id = None::<u64>;
        let mut cancelled_id = None::<u64>;
        let mut seen = Vec::<Up>::new();
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_deadline {
            let mut drained = false;
            loop {
                match handle.up.try_recv() {
                    Ok(event) => {
                        drained = true;
                        match &event {
                            Up::Call { id, name, .. } if name == "desktop_observe" => {
                                call_id = Some(*id);
                            }
                            Up::CallCancelled { id } => {
                                cancelled_id = Some(*id);
                            }
                            Up::Ended(_) => {
                                seen.push(event);
                                break;
                            }
                            _ => {}
                        }
                        seen.push(event);
                    }
                    Err(_) => break,
                }
            }
            if call_id.is_some() && cancelled_id.is_some() {
                break;
            }
            if seen.iter().any(|ev| matches!(ev, Up::Ended(_))) {
                break;
            }
            if !drained {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }

        assert!(
            call_id.is_some(),
            "engine must emit Up::Call for desktop_observe; saw: {seen:?}"
        );
        assert_eq!(
            cancelled_id, call_id,
            "engine must emit Up::CallCancelled with the withdrawn Up::Call id; saw: {seen:?}"
        );

        // Queue Down::Note with NO Down::Result ever sent for the withdrawn call.
        // Because the withdrawn call was removed from pending calls, the engine
        // must flush the note to the fake server after the ~1.2 s quiet window.
        handle.send(Down::Note(note_text.to_owned()));

        let finished = tokio::time::timeout(Duration::from_secs(8), fake.finish()).await;
        drop(handle);

        assert!(
            finished.is_ok(),
            "timed out waiting for fake provider to receive Down::Note after call withdrawal"
        );
        if let Ok(result) = finished {
            assert!(
                result.is_ok(),
                "fake GeminiLive script must receive queued Down::Note cleanly: {result:?}"
            );
        }
    });

    let _ = fs::remove_dir_all(&dir);
}
