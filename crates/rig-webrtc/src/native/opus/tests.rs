use std::f64::consts::TAU;

use super::{Decoder, Encoder};

fn loudness(pcm: &[i16]) -> f64 {
    let power = pcm
        .iter()
        .map(|sample| f64::from(*sample).powi(2))
        .sum::<f64>();
    (power / pcm.len() as f64).sqrt()
}

#[test]
fn a_tone_comes_back_as_long_as_it_was_and_about_as_loud() {
    for rate in [8_000_u32, 48_000] {
        let frame = rate as usize / 50;
        let (mut encoder, mut decoder) = (
            Encoder::new(rate, 1).unwrap(),
            Decoder::new(rate, 1).unwrap(),
        );
        let tone = |at: usize| ((at as f64 * 440.0 * TAU / f64::from(rate)).sin() * 8_000.0) as i16;
        // Several frames: the codec's first ones ramp up.
        let frames = (0..10).map(|at| (at * frame..(at + 1) * frame).map(tone).collect::<Vec<_>>());
        let mut last = Vec::new();
        for pcm in frames {
            let packet = encoder.encode(&pcm).unwrap();
            // 32 kbit/s is 80 bytes a frame: a packet stays near it, far under the samples' 2 bytes each.
            assert!(
                packet.len() < 160,
                "{} bytes for {frame} samples",
                packet.len()
            );
            last = decoder.decode(&packet).unwrap();
            assert_eq!(last.len(), frame);
        }
        let (was, is) = (8_000.0 / 2.0_f64.sqrt(), loudness(&last));
        assert!(
            (was / 2.0..was * 2.0).contains(&is),
            "{rate} Hz: {is} for {was}"
        );
    }
}

#[test]
fn what_opus_does_not_have_is_refused() {
    assert!(Encoder::new(44_100, 1).is_err());
    assert!(Decoder::new(8_000, 3).is_err());
    let mut encoder = Encoder::new(8_000, 1).unwrap();
    assert!(
        encoder.encode(&[0; 100]).is_err(),
        "100 samples at 8 kHz is no frame length"
    );
}

#[test]
fn two_channels_and_the_longest_frame_come_back_whole() {
    for (channels, samples) in [(2, 1_920), (1, 2_880)] {
        let mut encoder = Encoder::new(48_000, channels).unwrap();
        let mut decoder = Decoder::new(48_000, channels).unwrap();
        let packet = encoder.encode(&vec![0; samples]).unwrap();
        assert_eq!(decoder.decode(&packet).unwrap().len(), samples);
    }
}
