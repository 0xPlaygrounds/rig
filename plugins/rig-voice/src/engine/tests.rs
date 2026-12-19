use super::*;
use std::path::Path;

fn endpoint(input: &Path, output: &Path) -> Result<Io, String> {
    let io = Io::open(&Config {
        provider: Provider::OpenAi,
        model: String::new(),
        voice: None,
        key: String::new(),
        instructions: String::new(),
        tools: Vec::new(),
        source: Source::Wire(input.into()),
        wire_out: Some(output.into()),
        speaker: false,
        barge_in: false,
        gate: 300,
        idle_close: None,
        trace: Trace::default(),
        record: None,
    })?;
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
