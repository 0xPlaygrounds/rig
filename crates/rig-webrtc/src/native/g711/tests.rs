use super::Law;

const LAWS: [Law; 2] = [Law::Mu, Law::A];

/// The largest error a law may make on `sample`: half a step of the segment
/// it falls in, and past the largest value a byte can say, the distance to it.
fn bound(law: Law, sample: i32) -> i32 {
    let magnitude = sample.abs();
    match law {
        Law::Mu => ((magnitude + 132) / 32).max(magnitude - 32_124),
        Law::A => (magnitude / 32).max(8),
    }
}

#[test]
fn every_byte_is_its_own_code() {
    for law in LAWS {
        for byte in 0..=u8::MAX {
            // Mu-law has two zeros, and a sample of zero is the positive one.
            let expected = if (law, byte) == (Law::Mu, 0x7f) {
                0xff
            } else {
                byte
            };
            assert_eq!(
                law.compress(law.expand(byte)),
                expected,
                "{law:?} {byte:#x}"
            );
        }
    }
}

#[test]
fn every_sample_comes_back_within_half_a_step() {
    for law in LAWS {
        for sample in i16::MIN..=i16::MAX {
            let back = i32::from(law.expand(law.compress(sample)));
            let (sample, error) = (i32::from(sample), (back - i32::from(sample)).abs());
            assert!(
                error <= bound(law, sample),
                "{law:?} {sample} came back as {back}"
            );
        }
    }
}

#[test]
fn a_louder_sample_never_decodes_quieter() {
    for law in LAWS {
        let decoded = (i16::MIN..=i16::MAX).map(|sample| law.expand(law.compress(sample)));
        assert!(decoded.is_sorted(), "{law:?}");
    }
}

#[test]
fn the_ends_of_each_scale_are_the_standards() {
    assert_eq!(Law::Mu.expand(0xff), 0);
    assert_eq!(Law::Mu.expand(0x7f), 0);
    assert_eq!(
        (Law::Mu.expand(0x80), Law::Mu.expand(0x00)),
        (32_124, -32_124)
    );
    assert_eq!((Law::A.expand(0xd5), Law::A.expand(0x55)), (8, -8));
    assert_eq!(
        (Law::A.expand(0xaa), Law::A.expand(0x2a)),
        (32_256, -32_256)
    );
    assert_eq!(Law::Mu.compress(0), 0xff);
    assert_eq!((Law::A.compress(0), Law::A.compress(-1)), (0xd5, 0x55));
}

/// G.711's digital milliwatt: eight bytes that are one period of a 1 kHz
/// tone at 0 dBm0, which is 3.17 dB under mu-law's overload point (8159 of
/// 14 bits) and 3.14 dB under A-law's (4096 of 13 bits).
// 3.14 dB is A-law's overload level, not a circle's.
#[allow(clippy::approx_constant)]
#[test]
fn the_digital_milliwatt_is_a_tone_at_its_level() {
    let tones = [
        (
            Law::Mu,
            [0x1e, 0x0b, 0x0b, 0x1e, 0x9e, 0x8b, 0x8b, 0x9e],
            8_159.0 * 4.0,
            3.17,
        ),
        (
            Law::A,
            [0x34, 0x21, 0x21, 0x34, 0xb4, 0xa1, 0xa1, 0xb4],
            4_096.0 * 8.0,
            3.14,
        ),
    ];
    for (law, bytes, overload, under) in tones {
        let tone = law
            .decode(&bytes)
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
        let power = tone.iter().map(|sample| sample * sample).sum::<f64>() / 8.0;
        let level = 10.0 * (power / (overload * overload / 2.0)).log10();
        assert!((level + under).abs() < 0.05, "{law:?} is at {level} dB");
        // A sine sampled an eighth of a period apart, starting a sixteenth in.
        let ideal = |at: usize| (std::f64::consts::PI * (2 * at + 1) as f64 / 8.0).sin();
        for (at, sample) in tone.iter().enumerate() {
            let amplitude = (2.0 * power).sqrt();
            let error = (sample.abs() - amplitude * ideal(at).abs()).abs();
            assert!(
                error <= f64::from(bound(law, *sample as i32)),
                "{law:?} sample {at}"
            );
            assert_eq!(sample.signum(), -ideal(at).signum(), "{law:?} sample {at}");
        }
        assert_eq!(law.encode(&law.decode(&bytes)), bytes);
    }
}

#[test]
fn encode_into_and_decode_into_reuse_buffers() {
    let samples: Vec<i16> = (-1000..1000).step_by(7).collect();
    let mut encoded = Vec::with_capacity(samples.len());
    let mut decoded = Vec::with_capacity(samples.len());
    let enc_ptr = encoded.as_ptr();
    let dec_ptr = decoded.as_ptr();
    for law in LAWS {
        law.encode_into(&samples, &mut encoded);
        law.decode_into(&encoded, &mut decoded);
        assert_eq!(encoded, law.encode(&samples));
        assert_eq!(decoded, law.decode(&encoded));
    }
    assert_eq!(encoded.as_ptr(), enc_ptr);
    assert_eq!(decoded.as_ptr(), dec_ptr);
}
