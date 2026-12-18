use super::*;

fn sine_wave(rate: PcmRate, freq_hz: f64, amplitude: f64, duration_ms: u32) -> Vec<i16> {
    let n = rate.samples_for_ms(duration_ms);
    let sr = f64::from(rate.hz());
    (0..n)
        .map(|i| {
            let sample = amplitude * (2.0 * PI * freq_hz * (i as f64) / sr).sin();
            sample.round() as i16
        })
        .collect()
}

fn rms(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (sum_sq / (samples.len() as f64)).sqrt()
}

fn dft_magnitude(samples: &[i16], rate: PcmRate, freq_hz: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sr = f64::from(rate.hz());
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (n, &s) in samples.iter().enumerate() {
        let angle = 2.0 * PI * freq_hz * (n as f64) / sr;
        let v = f64::from(s);
        re += v * angle.cos();
        im -= v * angle.sin();
    }
    2.0 * (re * re + im * im).sqrt() / (samples.len() as f64)
}

#[test]
fn exact_ratios_and_chunk_invariance() {
    let rates = [PcmRate::Hz8000, PcmRate::Hz16000, PcmRate::Hz24000];
    for &from in &rates {
        for &to in &rates {
            let input = sine_wave(from, 440.0, 12_000.0, 120);
            let mut whole = Pcm16Resampler::new(from, to);
            let whole_out = whole.process_vec(&input);
            assert_eq!(
                whole_out.len(),
                Pcm16Resampler::exact_output_len(from, to, input.len()),
                "unexpected output length for {from:?} -> {to:?}"
            );

            // Chunked streaming must produce bit-identical output.
            let mut streamed = Pcm16Resampler::new(from, to);
            let mut streamed_out = Vec::new();
            for chunk in input.chunks(37) {
                let expected = streamed.expected_output_samples(chunk.len());
                let written = streamed.process(chunk, &mut streamed_out);
                assert_eq!(written, expected);
            }
            assert_eq!(streamed_out, whole_out);
        }
    }
}

#[test]
fn spectral_fidelity_and_anti_aliasing() {
    let high_tone = sine_wave(PcmRate::Hz24000, 10_000.0, 20_000.0, 200);
    let mut down = Pcm16Resampler::new(PcmRate::Hz24000, PcmRate::Hz16000);
    let out = down.process_vec(&high_tone);
    let in_rms = rms(&high_tone[64..high_tone.len() - 64]);
    let out_rms = rms(&out[64..out.len() - 64]);
    assert!(out_rms < in_rms * 0.01);

    let speech_tone = sine_wave(PcmRate::Hz24000, 750.0, 16_000.0, 200);
    down.reset();
    let out_speech = down.process_vec(&speech_tone);
    let steady = &out_speech[64..out_speech.len() - 64];
    let mag = dft_magnitude(steady, PcmRate::Hz16000, 750.0);
    assert!(mag > 14_000.0);
}

#[test]
fn arbitrary_rate_resampler_handles_hardware_rates() {
    assert_eq!(
        ArbitraryRateResampler::new(0, 24_000).unwrap_err(),
        ResampleError::InvalidRate {
            from_hz: 0,
            to_hz: 24_000
        }
    );

    for (from_hz, to_hz) in [
        (48_000_u32, 24_000_u32),
        (44_100, 24_000),
        (24_000, 48_000),
        (24_000, 44_100),
        (48_000, 48_000),
    ] {
        let in_len = (from_hz as usize) / 5; // 200 ms
        let input: Vec<i16> = (0..in_len)
            .map(|i| {
                let t = (i as f64) / f64::from(from_hz);
                (14_000.0 * (2.0 * PI * 600.0 * t).sin()).round() as i16
            })
            .collect();

        let mut r = ArbitraryRateResampler::new(from_hz, to_hz).unwrap();
        let out = r.process_vec(&input);
        let expected = (to_hz as usize) / 5;
        assert!(
            out.len().abs_diff(expected) <= 4,
            "len mismatch for {from_hz}->{to_hz}: got {}, expected ~{expected}",
            out.len()
        );

        // Chunked streaming produces identical output to whole-buffer call.
        let mut r_chunked = ArbitraryRateResampler::new(from_hz, to_hz).unwrap();
        let mut out_chunked = Vec::new();
        for chunk in input.chunks(113) {
            r_chunked.process(chunk, &mut out_chunked);
        }
        assert_eq!(out_chunked, out);
    }
}
