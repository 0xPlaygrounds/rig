use super::*;

fn tone(hz: u32, rate: u32) -> Vec<i16> {
    let turn = |i: u32| f64::from(i) * 2.0 * PI * f64::from(hz) / f64::from(rate);
    (0..rate / 2)
        .map(|i| (turn(i).sin() * 8000.0) as i16)
        .collect()
}

/// How loud a tone of `hz` is once it went from one rate to the other.
fn loudness(hz: u32, from: u32, to: u32) -> f64 {
    let passed = LowPass::new(from, to).pass(&tone(hz, from));
    let heard = resample(&passed, from, to);
    // Without its start, where the filter fills.
    let settled = heard.get(heard.len() / 4..).unwrap_or_default();
    let sum: f64 = settled.iter().map(|&s| f64::from(s).powi(2)).sum();
    (sum / settled.len() as f64).sqrt()
}

#[test]
fn speech_passes_and_what_the_lower_rate_cannot_hold_does_not() {
    for (from, to) in [
        (48_000, 24_000),
        (44_100, 24_000),
        (48_000, 16_000),
        (96_000, 24_000),
    ] {
        let speech = loudness(3_000, from, to);
        assert!((5_300.0..5_800.0).contains(&speech), "{from}: {speech}");
        let above = loudness(to * 3 / 4, from, to);
        assert!(above < 20.0, "{from}: {above}");
    }
}

#[test]
fn a_stream_passes_the_same_in_parts_and_unchanged_to_a_higher_rate() {
    let stream = tone(3_000, 48_000);
    let whole = LowPass::new(48_000, 24_000).pass(&stream);
    assert_eq!(whole.len(), stream.len());
    let mut low_pass = LowPass::new(48_000, 24_000);
    let parts: Vec<i16> = stream
        .chunks(7)
        .flat_map(|part| low_pass.pass(part))
        .collect();
    assert_eq!(parts, whole);
    for to in [48_000, 96_000] {
        assert_eq!(LowPass::new(48_000, to).pass(&stream), stream);
    }
}

#[test]
fn a_gap_in_the_sound_is_no_failure_and_a_lost_device_is() {
    let shared = Arc::default();
    let device = Device::pretend(48_000, &shared);
    let mut fails = failing(&shared);
    fails(ErrorKind::Xrun.into());
    fails(ErrorKind::RealtimeDenied.into());
    assert_eq!(device.give(vec![1, 2]), Ok(()));
    fails(ErrorKind::DeviceNotAvailable.into());
    assert!(device.give(vec![3]).is_err());
}
