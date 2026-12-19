use super::*;

#[test]
fn virtual_audio_tracks_open_drop_played_and_hush() {
    let backend = VirtualAudioBackend::new();
    assert!(!backend.is_input_open());
    assert!(!backend.is_output_open());

    {
        let mut input = backend.open_input(None).unwrap();
        let mut output = backend.open_output(None).unwrap();
        assert!(backend.is_input_open());
        assert!(backend.is_output_open());

        backend.push_mic_24k(&[100, -200, 300]);
        let mut captured = Vec::new();
        assert_eq!(input.take_pcm_24k(10, &mut captured).unwrap(), 3);
        assert_eq!(captured, vec![100, -200, 300]);

        // Push 200 ms of audio (4,800 samples at 24 kHz), play 50 ms, then hush.
        let reply_pcm = vec![500_i16; CANONICAL_RATE.samples_for_ms(200)];
        output.push_pcm_24k(&reply_pcm).unwrap();
        assert_eq!(output.queued_duration(), Duration::from_millis(200));

        let consumed = backend.advance_playback(Duration::from_millis(50));
        assert_eq!(consumed, CANONICAL_RATE.samples_for_ms(50));
        assert_eq!(output.played_duration(), Duration::from_millis(50));
        assert_eq!(output.queued_duration(), Duration::from_millis(150));

        let heard = output.hush();
        assert_eq!(heard, Duration::from_millis(50));
        assert_eq!(output.queued_duration(), Duration::ZERO);
        assert_eq!(output.played_duration(), Duration::ZERO);
        assert_eq!(backend.hush_count(), 1);
    }

    // Dropping streams physically releases virtual mic & speaker.
    assert!(!backend.is_input_open());
    assert!(!backend.is_output_open());
}

#[test]
fn mic_mode_contracts_distinguish_off_muted_sleep_ptt_handsfree() {
    assert!(!MicMode::Off.requires_input_stream());
    assert!(!MicMode::Off.runs_local_vad());
    assert!(!MicMode::Off.forwards_to_provider(true));

    assert!(MicMode::Muted.requires_input_stream());
    assert!(!MicMode::Muted.runs_local_vad());
    assert!(!MicMode::Muted.forwards_to_provider(true));

    assert!(MicMode::Sleep.requires_input_stream());
    assert!(MicMode::Sleep.runs_local_vad());
    assert!(!MicMode::Sleep.forwards_to_provider(true));

    assert!(MicMode::PushToTalk.requires_input_stream());
    assert!(MicMode::PushToTalk.runs_local_vad());
    assert!(!MicMode::PushToTalk.forwards_to_provider(false));
    assert!(MicMode::PushToTalk.forwards_to_provider(true));

    assert!(MicMode::HandsFree.requires_input_stream());
    assert!(MicMode::HandsFree.runs_local_vad());
    assert!(MicMode::HandsFree.forwards_to_provider(false));
}
