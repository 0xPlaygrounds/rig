use super::*;
use std::path::Path;

fn config(source: Source) -> Config {
    Config {
        provider: Provider::OpenAi,
        model: String::new(),
        voice: None,
        key: String::new(),
        instructions: String::new(),
        tools: Vec::new(),
        source,
        wire_out: None,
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
    let mut config = config(Source::Wire(input.into()));
    config.wire_out = Some(output.into());
    let io = Io::open(&config)?;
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

#[test]
fn microphone_frames_join_without_a_seam_and_without_what_their_rate_cannot_hold()
-> Result<(), String> {
    let heard = |hz: f32| {
        let shared = Arc::new(std::sync::Mutex::new(audio::Shared::default()));
        let mut io = Io {
            microphone: Some(Device::pretend(48_000, &shared)),
            clip: None,
            low_pass: None,
            speaker: None,
            wire: None,
            echo: None,
        };
        let turn = |i: u16| f32::from(i) * std::f32::consts::TAU * hz / 48_000.0;
        let mut heard = Vec::new();
        for frame in 0..5_u16 {
            if let Ok(mut shared) = shared.lock() {
                let samples = (0..1920).map(|i| (turn(frame * 1920 + i).sin() * 8000.0) as i16);
                shared.samples.extend(samples);
            }
            heard.extend(io.frame(16_000, 640)?);
        }
        Ok::<_, String>(heard.split_off(640))
    };
    let step = |heard: &[i16]| {
        let steps = heard.windows(2).map(|pair| pair[0].abs_diff(pair[1]));
        steps.max().unwrap_or_default()
    };
    // The steepest step of 500 Hz at 16 kHz is 8000 * TAU * 500 / 16000.
    let speech = heard(500.0)?;
    assert!((1500..1600).contains(&step(&speech)), "{}", step(&speech));
    let whistle = heard(11_000.0)?;
    assert!(whistle.iter().all(|sample| sample.abs() < 10));
    Ok(())
}

#[test]
fn stop_before_open_never_attempts_the_device() {
    let (started, wait) = std::sync::mpsc::channel();
    let (resume, opening) = std::sync::mpsc::channel();
    let mut first = true;
    let gate = std::sync::Mutex::new(move || {
        if std::mem::take(&mut first) {
            started.send(()).expect("notify");
            opening.recv().expect("resume");
        }
    });
    // A missing clip makes an attempt to open the input observable without hardware.
    let call = spawn(
        config(Source::Clip("missing-input.wav".into())),
        move || {
            gate.lock().expect("gate")();
        },
    )
    .expect("start call");
    wait.recv_timeout(Duration::from_secs(3)).expect("opening");
    call.send(Down::Stop);
    resume.send(()).expect("resume");
    assert!(matches!(call.up.recv(), Ok(Up::Connecting)));
    let ended = call.up.recv_timeout(Duration::from_secs(3));
    assert!(matches!(ended, Ok(Up::Ended(Ok(())))));
}

/// Accept TCP but never answer the WebSocket handshake. The microphone has
/// already opened, but the first audio tick is not scheduled yet.
async fn stop_during_setup<T>(
    stop: impl FnOnce(Handle) -> T,
) -> Result<(), Box<dyn std::error::Error>> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let request = Request::get(format!("ws://{}/", listener.local_addr()?)).body(NoBody)?;
    let (handle, _up, downs, token) = Handle::channels();
    let shared = Arc::default();
    let microphone = Device::pretend(48_000, &shared);
    let held = Arc::downgrade(&shared);
    drop(shared);
    let call = async move {
        let mut io = Io {
            microphone: Some(microphone),
            speaker: None,
            wire: None,
            echo: None,
            clip: None,
            low_pass: None,
        };
        let machine = Realtime::new(LiveSetup::default());
        converse(
            machine,
            request,
            &config(Source::Microphone),
            &mut io,
            &downs,
            &|_| {},
        )
        .await
    };
    let mut call = Box::pin(Abortable::new(call, token));
    let _peer = tokio::select! {
        accepted = listener.accept() => accepted?,
        _ = &mut call => return Err("call ended before the handshake".into()),
        () = tokio::time::sleep(Duration::from_secs(3)) => return Err("no handshake".into()),
    };
    assert!(held.upgrade().is_some());
    let began = Instant::now();
    let _keep = stop(handle);
    let result = call.await;
    let elapsed = began.elapsed();
    assert!(held.upgrade().is_none());
    assert!(
        elapsed < Duration::from_secs(1),
        "microphone retained for {elapsed:?}"
    );
    assert!(result.is_err());
    Ok(())
}

#[tokio::test]
async fn dropping_a_connecting_call_releases_the_microphone()
-> Result<(), Box<dyn std::error::Error>> {
    stop_during_setup(drop).await
}

#[tokio::test]
async fn stopping_a_connecting_call_releases_the_microphone()
-> Result<(), Box<dyn std::error::Error>> {
    stop_during_setup(|handle| {
        handle.send(Down::Stop);
        handle
    })
    .await
}
