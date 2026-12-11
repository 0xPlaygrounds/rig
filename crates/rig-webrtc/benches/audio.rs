//! Real-time audio codec benchmarks for `rig-webrtc` (G.711 mu-law/A-law and Opus).
//!
//! Run with:
//! `cargo bench -p rig-webrtc --features opus --bench audio`

#[cfg(not(target_family = "wasm"))]
mod native_benches {
    use std::f64::consts::TAU;
    use std::fmt::Display;

    use divan::Bencher;
    use rig_webrtc::g711::Law;
    use rig_webrtc::opus::{Decoder, Encoder};

    #[global_allocator]
    static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

    fn or_exit<T, E: Display>(result: Result<T, E>, what: &str) -> T {
        result.unwrap_or_else(|err| {
            eprintln!("{what}: {err}");
            std::process::exit(1)
        })
    }

    fn tone(samples: usize, rate_hz: f64) -> Vec<i16> {
        (0..samples)
            .map(|at| ((at as f64 * 440.0 * TAU / rate_hz).sin() * 12_000.0) as i16)
            .collect()
    }

    #[divan::bench]
    fn g711_mu_encode_1s(bencher: Bencher<'_, '_>) {
        let pcm = tone(8_000, 8_000.0);
        bencher.bench_local(|| Law::Mu.encode(divan::black_box(&pcm)));
    }

    #[divan::bench]
    fn g711_a_encode_1s(bencher: Bencher<'_, '_>) {
        let pcm = tone(8_000, 8_000.0);
        bencher.bench_local(|| Law::A.encode(divan::black_box(&pcm)));
    }

    #[divan::bench]
    fn g711_mu_decode_1s(bencher: Bencher<'_, '_>) {
        let encoded = Law::Mu.encode(&tone(8_000, 8_000.0));
        bencher.bench_local(|| Law::Mu.decode(divan::black_box(&encoded)));
    }

    #[divan::bench]
    fn g711_a_decode_1s(bencher: Bencher<'_, '_>) {
        let encoded = Law::A.encode(&tone(8_000, 8_000.0));
        bencher.bench_local(|| Law::A.decode(divan::black_box(&encoded)));
    }

    #[divan::bench]
    fn opus_encode_20ms_48khz_mono(bencher: Bencher<'_, '_>) {
        let mut encoder = or_exit(Encoder::new(48_000, 1), "opus encoder");
        let pcm = tone(960, 48_000.0);
        // Warm encoder state past ramp-up.
        for _ in 0..5 {
            let _ = or_exit(encoder.encode(&pcm), "warm encode");
        }
        bencher.bench_local(|| or_exit(encoder.encode(divan::black_box(&pcm)), "encode"));
    }

    #[divan::bench]
    fn opus_decode_20ms_48khz_mono(bencher: Bencher<'_, '_>) {
        let mut encoder = or_exit(Encoder::new(48_000, 1), "opus encoder");
        let mut decoder = or_exit(Decoder::new(48_000, 1), "opus decoder");
        let pcm = tone(960, 48_000.0);
        let mut packet = Vec::new();
        for _ in 0..5 {
            packet = or_exit(encoder.encode(&pcm), "warm encode");
            let _ = or_exit(decoder.decode(&packet), "warm decode");
        }
        bencher.bench_local(|| or_exit(decoder.decode(divan::black_box(&packet)), "decode"));
    }

    #[divan::bench]
    fn opus_decode_20ms_48khz_stereo(bencher: Bencher<'_, '_>) {
        let mut encoder = or_exit(Encoder::new(48_000, 2), "opus encoder stereo");
        let mut decoder = or_exit(Decoder::new(48_000, 2), "opus decoder stereo");
        let pcm = tone(1_920, 48_000.0);
        let mut packet = Vec::new();
        for _ in 0..5 {
            packet = or_exit(encoder.encode(&pcm), "warm encode stereo");
            let _ = or_exit(decoder.decode(&packet), "warm decode stereo");
        }
        bencher.bench_local(|| or_exit(decoder.decode(divan::black_box(&packet)), "decode stereo"));
    }

    pub fn run() {
        divan::main();
    }
}

fn main() {
    #[cfg(not(target_family = "wasm"))]
    native_benches::run();
}
