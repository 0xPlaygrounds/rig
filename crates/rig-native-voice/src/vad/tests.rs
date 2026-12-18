use std::f64::consts::PI;

use super::*;

fn silence(rate: PcmRate, duration_ms: u32) -> Vec<i16> {
    vec![0_i16; rate.samples_for_ms(duration_ms)]
}

fn synthetic_speech(rate: PcmRate, duration_ms: u32) -> Vec<i16> {
    let n = rate.samples_for_ms(duration_ms);
    let sr = f64::from(rate.hz());
    (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            let wave = 0.55 * (2.0 * PI * 220.0 * t).sin()
                + 0.35 * (2.0 * PI * 660.0 * t).sin()
                + 0.20 * (2.0 * PI * 1_450.0 * t).sin();
            (wave * 14_000.0).round() as i16
        })
        .collect()
}

#[test]
fn barge_in_onset_under_64ms_on_24k_stream() {
    let rate = PcmRate::Hz24000;
    let mut detector =
        BargeInDetector::offline_acoustic(rate, BargeInConfig::default()).unwrap();

    let onset_ms = 256_u32;
    let speech_ms = 320_u32;
    let mut stream = Vec::new();
    stream.extend(silence(rate, onset_ms));
    stream.extend(synthetic_speech(rate, speech_ms));
    stream.extend(silence(rate, 480));

    let chunk_ms = 16_u32;
    let chunk_len = rate.samples_for_ms(chunk_ms);
    let mut observed = Vec::new();

    for (idx, chunk) in stream.chunks(chunk_len).enumerate() {
        let chunk_end = Duration::from_millis(((idx as u64) + 1) * u64::from(chunk_ms));
        for ev in detector.push_pcm16_with_clock(chunk, chunk_end) {
            observed.push((chunk_end, ev));
        }
    }

    let start = observed
        .iter()
        .find(|(_, ev)| ev.activity == VoiceActivity::SpeechStart)
        .expect("expected SpeechStart");
    let end = observed
        .iter()
        .find(|(_, ev)| ev.activity == VoiceActivity::SpeechEnd)
        .expect("expected SpeechEnd");

    assert!(BargeInDetector::should_trigger_local_cut(start.1));
    let onset = Duration::from_millis(u64::from(onset_ms));
    assert!(start.0 >= onset);
    assert!(start.0.saturating_sub(onset) < Duration::from_millis(64));
    assert!(end.1.at >= Duration::from_millis(u64::from(onset_ms + speech_ms) - 32));
    assert!(!detector.is_speaking());
}
