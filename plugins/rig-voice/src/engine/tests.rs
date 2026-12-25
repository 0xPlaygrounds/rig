use super::*;
use std::path::Path;

fn config(source: Source, wire_out: Option<PathBuf>) -> Config {
    Config {
        provider: Provider::OpenAi,
        model: String::new(),
        voice: None,
        key: String::new(),
        instructions: String::new(),
        tools: Vec::new(),
        source,
        wire_out,
        speaker: false,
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

fn endpoint(input: &Path, output: &Path) -> Result<Io, String> {
    let io = Io::open(&config(Source::Wire(input.into()), Some(output.into())))?;
    assert!(io.microphone.is_none() && io.speaker.is_none());
    Ok(io)
}

#[test]
fn wire_plays_resampled_pcm_one_frame_per_tick_without_loopback() -> Result<(), String> {
    let dir = rig_harness_test_support::scratch_dir("wire-pcm");
    let (a, b) = (dir.join("a"), dir.join("b"));
    let mut caller = endpoint(&a, &b)?;
    let mut operator = endpoint(&b, &a)?;
    // Four 40 ms frames at 16 kHz, transported at 24 kHz.
    let wave: Vec<i16> = (0..2560)
        .map(|i| ((i as f32 * 0.05).sin() * 5000.0) as i16)
        .collect();
    caller.play(
        &wave
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect::<Vec<_>>(),
        16000,
    )?;
    let start = Instant::now();
    let mut due = Duration::ZERO;
    let mut received = Vec::new();
    for _ in 0..4 {
        std::thread::sleep(due.saturating_sub(start.elapsed()));
        due = caller.next_tick(due, start.elapsed());
        assert!(caller.playing());
        assert!(caller.frame(16000, 640)?.iter().all(|n| *n == 0));
        received.extend(operator.frame(16000, 640)?);
    }
    assert!(!caller.playing());
    assert!(
        start.elapsed() >= Duration::from_millis(115) && start.elapsed() < Duration::from_secs(2)
    );
    assert_eq!(received.len(), wave.len());
    // Linear interpolation holds the final sample instead of extrapolating.
    // That edge can lose 1/6 of one step (at most 250 units here).
    for (i, (expected, actual)) in wave.iter().zip(received).enumerate() {
        let tolerance = if i + 1 == wave.len() { 44 } else { 10 };
        assert!(
            expected.abs_diff(actual) < tolerance,
            "sample {i}: {expected} vs {actual}"
        );
    }
    operator.play(&1000i16.to_le_bytes(), 24000)?;
    operator.frame(24000, 960)?;
    assert_eq!(caller.frame(24000, 960)?.first(), Some(&1000));
    drop((caller, operator));
    std::fs::remove_dir(dir).map_err(|e| e.to_string())
}

#[test]
fn missing_or_slow_wire_reader_never_stalls_playback() -> Result<(), String> {
    let dir = rig_harness_test_support::scratch_dir("wire-slow");
    let (a, b) = (dir.join("a"), dir.join("b"));
    let mut caller = endpoint(&a, &b)?;
    caller.play(&[1; 1920], 24000)?;
    assert!(caller.frame(24000, 960)?.iter().all(|n| *n == 0));
    let peer = endpoint(&b, &a)?;
    let (sent, received) = channel();
    let worker = std::thread::spawn(move || -> Result<(), String> {
        for _ in 0..512 {
            caller.play(&[1; 1920], 24000)?;
            caller.frame(24000, 960)?;
        }
        let _ = sent.send(());
        Ok(())
    });
    let finished = received.recv_timeout(Duration::from_secs(3));
    drop(peer);
    worker.join().map_err(|_| "writer failed")??;
    assert!(finished.is_ok());
    std::fs::remove_dir(dir).map_err(|e| e.to_string())
}

#[test]
fn hard_deadline_drops_even_a_stalled_session_and_its_socket() -> Result<(), String> {
    let dir = rig_harness_test_support::scratch_dir("wire-end");
    let (a, b) = (dir.join("a"), dir.join("b"));
    let io = endpoint(&a, &b)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let stalled = async move {
        let _io = io;
        std::future::pending().await
    };
    let end = Instant::now() + Duration::from_millis(40);
    let outcome = runtime.block_on(bounded(Some(end), stalled));
    assert!(outcome.is_err() && Instant::now() >= end);
    assert!(!a.exists());
    std::fs::remove_dir(dir).map_err(|e| e.to_string())
}

#[test]
fn only_openai_gets_semantic_vad_or_the_whole_override() -> Result<(), String> {
    let default = session_extra(Provider::OpenAi, None).ok_or("no default")?;
    assert_eq!(
        default["audio"]["input"]["turn_detection"],
        json!({"type":"semantic_vad"})
    );
    let vad = json!({"type":"server_vad", "silence_duration_ms":700, "interrupt_response":false});
    let extra = session_extra(Provider::OpenAi, vad.as_object()).ok_or("no override")?;
    assert_eq!(extra["audio"]["input"]["turn_detection"], vad);
    for provider in [Provider::Gemini, Provider::Xai] {
        assert_eq!(session_extra(provider, vad.as_object()), None);
    }
    Ok(())
}

fn heard(text: &str) -> LiveEvent {
    LiveEvent::Heard {
        item: None,
        content_index: None,
        text: text.into(),
        done: true,
    }
}

fn end(reply: u64, status: ReplyStatus) -> LiveEvent {
    LiveEvent::ReplyEnded {
        reply,
        status,
        why: rig_harness::rig_core::live::ReplyEndReason::Provider,
    }
}

fn said(reply: u64) -> LiveEvent {
    LiveEvent::Said {
        reply,
        item: None,
        content_index: None,
        text: "Yes.".into(),
        done: true,
    }
}

fn call(reply: u64, name: &str, arguments: &str) -> LiveEvent {
    LiveEvent::ToolCall {
        reply,
        call: reply.to_string(),
        name: name.into(),
        arguments: arguments.into(),
    }
}

#[test]
fn recover_permission_before_two_followups_once() -> Result<(), String> {
    let mut burst = Burst::default();
    let trace = Trace::default();
    for (reply, text) in [(6, "Yeah, allow it."), (7, "Hey bud, were you listening?")] {
        burst.observe(&LiveEvent::<()>::ReplyStarted { reply });
        burst.observe(&end(reply, ReplyStatus::Cut));
        burst.observe(&heard(text));
        assert_eq!(burst.settle(&trace), None);
    }
    burst.observe(&LiveEvent::<()>::ReplyStarted { reply: 8 });
    let caption = |text: &str, done| LiveEvent::<()>::Heard {
        item: Some("last".into()),
        content_index: Some(0),
        text: text.into(),
        done,
    };
    burst.observe(&caption("What did I just", false));
    burst.observe(&said(8));
    burst.observe(&caption(" ask him", false));
    burst.observe(&end(8, ReplyStatus::Completed));
    burst.observe(&caption("What did I just ask him to do?", true));
    let Some(FollowUp::Recover(note)) = burst.settle(&trace) else {
        return Err("missed permission".into());
    };
    assert!(note.contains("1. Yeah, allow it. 2. Hey bud, were you listening? 3. What did I just ask him to do? Since then you called: no tools"));
    assert_eq!(burst.settle(&trace), None);
    burst.observe(&said(9));
    burst.observe(&end(9, ReplyStatus::Completed));
    assert_eq!(burst.settle(&trace), None);
    Ok(())
}

#[test]
fn recover_switch_without_repeating_dispatch() -> Result<(), String> {
    let mut burst = Burst::default();
    for (reply, text) in (9..).zip([
        "OK.",
        "Go to agent four.",
        "While I'm here...",
        "Tell Agent 3 to print his working directory.",
    ]) {
        burst.observe(&LiveEvent::<()>::ReplyStarted { reply });
        burst.observe(&end(reply, ReplyStatus::Cut));
        burst.observe(&heard(text));
    }
    burst.observe(&heard("Don't switch."));
    burst.observe(&call(
        13,
        "send_prompt",
        r#"{"agent":3,"text":"Print your working directory."}"#,
    ));
    burst.observe(&end(13, ReplyStatus::Completed));
    burst.observe(&LiveEvent::<()>::ReplyStarted { reply: 14 });
    burst.observe(&said(14));
    burst.observe(&end(14, ReplyStatus::Completed));
    let Some(FollowUp::Recover(note)) = burst.settle(&Trace::default()) else {
        return Err("missed switch".into());
    };
    assert!(note.contains("2. Go to agent four."));
    assert!(note.contains(r#"5. Don't switch. Since then you called: send_prompt {"agent":3"#));
    Ok(())
}

#[test]
fn normal_turn_is_forgotten_and_fully_handled_burst_lists_both_calls() -> Result<(), String> {
    let mut burst = Burst::default();
    let trace = Trace::default();
    burst.observe(&heard("Hello"));
    burst.observe(&said(1));
    burst.observe(&end(1, ReplyStatus::Completed));
    assert_eq!(burst.settle(&trace), None);
    burst.observe(&heard("List agents."));
    burst.observe(&heard("Switch to two."));
    burst.observe(&call(2, "list_agents", "{}"));
    burst.observe(&call(2, "switch_agent", r#"{"agent":2}"#));
    burst.observe(&end(2, ReplyStatus::Completed));
    let Some(FollowUp::Recover(note)) = burst.settle(&trace) else {
        return Err("missing reconciliation".into());
    };
    assert!(!note.contains("Hello"));
    assert!(note.contains(r#"list_agents {}; switch_agent {"agent":2}"#));
    assert!(note.contains("If nothing is missing, say nothing."));
    Ok(())
}

#[test]
fn empty_cut_alone_is_enough_but_an_interrupted_spoken_reply_is_not() {
    for (spoke, expected) in [(true, false), (false, true)] {
        let mut burst = Burst::default();
        if spoke {
            burst.observe(&said(1));
        }
        burst.observe(&end(1, ReplyStatus::Cut));
        burst.observe(&heard("Switch to four."));
        burst.observe(&LiveEvent::<()>::ReplyStarted { reply: 2 });
        burst.observe(&said(2));
        burst.observe(&end(2, ReplyStatus::Completed));
        assert_eq!(burst.settle(&Trace::default()).is_some(), expected);
    }
}

#[test]
fn claims_are_direct_actions_not_recaps_questions_or_status() {
    for claim in [
        "All right, switching over to agent 2 now.",
        "Switched to agent 2, called \"api\".",
        "Sent that to agent 3.",
        "You're now on agent 4.",
        "Now on agent 4.",
        "I'm sending it now.",
        "I just stopped it.",
        "Stopping agent 4.",
        "Allowed it.",
        "DENIED.",
        "I’ve answered that question.",
        "Created agent 5.",
        "Closed agent 2.",
        "I’m closing agent 3.",
    ] {
        assert!(claims_action(claim), "{claim}");
    }
    for other in [
        "You asked agent 2 to run sleep 25…",
        "Agent 2 finished, and its answer was: pineapple.",
        "You're on agent 4 right now.",
        "Agent 3 is asking to run the pwd shell command. Do you want to allow it or deny it?",
        "You asked me to switch, so I switched to agent 2.",
        "I can send that to agent 3.",
        "Agent 2 stopped.",
    ] {
        assert!(!claims_action(other), "{other}");
    }
}

#[test]
fn check_a_completed_claim_once_unless_called_or_recovering() {
    let trace = Trace::default();
    let text = "All right, switching over to agent 2 now.";
    let mut burst = Burst::default();
    for (called, recovering, status) in [
        (false, false, ReplyStatus::Completed),
        (true, false, ReplyStatus::Completed),
        (false, true, ReplyStatus::Completed),
        (false, false, ReplyStatus::Cut),
    ] {
        burst.observe(&LiveEvent::<()>::ReplyStarted { reply: 1 });
        burst.observe(&heard("Switch to agent number two."));
        if recovering {
            burst.observe(&heard("Were you listening?"));
        }
        if called {
            burst.observe(&call(1, "switch_agent", r#"{"agent":2}"#));
        }
        burst.observe(&LiveEvent::<()>::Said {
            reply: 1,
            item: None,
            content_index: None,
            text: "All right,".into(),
            done: false,
        });
        burst.observe(&end(1, status.clone()));
        // The whole caption can arrive after response.done.
        burst.observe(&LiveEvent::<()>::Said {
            reply: 1,
            item: None,
            content_index: None,
            text: text.into(),
            done: true,
        });
        let action = burst.settle(&trace);
        if called || status == ReplyStatus::Cut {
            assert_eq!(action, None);
        } else if recovering {
            assert!(matches!(action, Some(FollowUp::Recover(_))));
        } else {
            assert_eq!(action, Some(FollowUp::Check(text.into())));
        }
        assert_eq!(burst.settle(&trace), None);
    }
}

#[test]
fn wire_reclaims_only_stale_sockets_and_drops_only_its_own() -> Result<(), String> {
    use std::os::unix::net::UnixDatagram;

    let dir = rig_harness_test_support::scratch_dir("wire-reuse");
    let (a, b) = (dir.join("a"), dir.join("b"));
    let bind = || UnixDatagram::bind(&a).map_err(|e| e.to_string());
    // Simulate a process exiting without Wire::drop.
    drop(bind()?);
    assert!(a.exists());
    let owner = endpoint(&a, &b)?;
    assert!(endpoint(&a, &b).is_err_and(|why| why.contains("live")));
    let probe = UnixDatagram::unbound().map_err(|e| e.to_string())?;
    probe.connect(&a).map_err(|e| e.to_string())?;
    std::fs::remove_file(&a).map_err(|e| e.to_string())?;
    let replacement = bind()?;
    drop(owner);
    probe.connect(&a).map_err(|e| e.to_string())?;
    drop(replacement);
    drop(endpoint(&a, &b)?);
    assert!(!a.exists());
    std::fs::write(&a, "keep").map_err(|e| e.to_string())?;
    assert!(endpoint(&a, &b).is_err());
    assert_eq!(std::fs::read(&a).map_err(|e| e.to_string())?, b"keep");
    std::fs::remove_file(&a).map_err(|e| e.to_string())?;
    std::fs::remove_dir(dir).map_err(|e| e.to_string())
}

/// M8: a call the provider ended without a result no longer holds back notes.
#[test]
fn a_call_the_provider_ended_is_cancelled_once_and_no_longer_waits() {
    let mut calls = Calls::default();
    let first = calls.announced(1, "a".to_owned());
    let second = calls.announced(2, "a".to_owned());
    assert_ne!(first, second);
    assert_eq!(calls.ended(3, "a"), None, "another reply's");
    assert_eq!(calls.ended(1, "a"), Some(Up::CallCancelled { id: first }));
    assert_eq!(calls.ended(1, "a"), None);
    assert_eq!(calls.answered(first), None, "too late");
    assert!(!calls.is_empty());
    // Ended because its result was sent: nothing was cancelled.
    assert_eq!(calls.answered(second), Some((2, "a".to_owned())));
    assert_eq!(calls.ended(2, "a"), None);
    assert!(calls.is_empty());
}

#[test]
fn a_level_rises_in_steps_and_never_overflows() {
    assert_eq!(level(0), 0);
    assert_eq!(level(100), 0, "a quiet room");
    assert!(level(1_000) < level(4_000));
    assert_eq!(level(u32::MAX), 255);
}

/// Without the zeroing the provider went on hearing the room after the key was
/// up, in the silence it is sent to end the turn. The room here is never quiet,
/// and the real loop talks to a local fake of the provider.
#[test]
fn once_the_key_is_up_the_provider_gets_only_silence() -> Result<(), String> {
    use rig_live_fakes::{Clock, Fake, Protocol, Script};

    let dir = rig_harness_test_support::scratch_dir("closed-mic");
    let room = dir.join("room.wav");
    let samples = [8_000_i16; 24_000].map(i16::to_le_bytes);
    let mut clip = WavWriter::create(&room, 24_000).map_err(|e| e.to_string())?;
    for _ in 0..60 {
        clip.write(samples.as_flattened());
    }
    drop(clip);
    let script = Script::new()
        .ignore(json!({"type": "input_audio_buffer.append"}))
        .expect_open(json!({"path": "/v1/realtime"}))
        .send([json!({"type": "session.created", "session": {}})])
        .expect(json!({"type": "session.update"}))
        .send([json!({"type": "session.updated", "session": {}})])
        // Nothing sends it: the script records until the session is dropped.
        .expect(json!({"type": "the end"}));
    let config = Config {
        model: "gpt-realtime".to_owned(),
        key: "test".to_owned(),
        ..config(Source::Clip(room), None)
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    runtime.block_on(async {
        let clock = Clock::new();
        let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock)
            .await
            .map_err(|e| e.to_string())?;
        // For each frame of the microphone, whether it holds any sound.
        let sent = || -> Vec<bool> {
            let sound = |audio: &str| audio.bytes().any(|byte| !matches!(byte, b'A' | b'='));
            let frames = fake.frames();
            let audio = frames.iter().filter_map(|frame| frame.value.get("audio")?.as_str());
            audio.map(sound).collect()
        };
        let until = async |done: &dyn Fn(&[bool]) -> bool| {
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let sent = sent();
                if done(&sent) {
                    return Ok(sent);
                }
                if Instant::now() > deadline {
                    return Err(format!("waited in vain: {sent:?}, {:?}", fake.settled(0).await));
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let handle = spawn_at(config, format!("{}/v1", fake.http_url()), || {})
            .map_err(|e| e.to_string())?;
        handle.send(Down::OpenMic(false));
        handle.send(Down::MicUntil(Instant::now() + Duration::from_secs(60)));
        // The control: while the key is held the room is heard.
        let held = until(&|sent| sent.iter().filter(|sound| **sound).count() >= 5).await?;
        assert!(held.ends_with(&[true]));
        handle.send(Down::MicUntil(Instant::now()));
        let released = until(&|sent| sent.ends_with(&[false; 20])).await?;
        let heard = released.iter().skip_while(|sound| !**sound);
        let mut after = heard.skip_while(|sound| **sound);
        assert!(after.all(|sound| !sound), "{released:?}");
        Ok::<(), String>(())
    })?;
    std::fs::remove_dir_all(dir).map_err(|e| e.to_string())
}
