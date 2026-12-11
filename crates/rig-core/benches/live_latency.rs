//! Per-frame latency and allocation benchmark for live voice machines
//! (`GptLive`, `Realtime`, `GeminiLive`) compared against direct raw base64 +
//! JSON framing on realistic 20 ms PCM16 audio frames.
//!
//! `cargo bench --locked -p rig-core --bench live_latency`.

#![allow(clippy::expect_used, clippy::indexing_slicing)]

use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use divan::{AllocProfiler, Bencher, black_box};
use rig_core::live::{LiveEvent, LiveInput, LiveLane, LiveMedia, LiveSetup, LiveSocket};
use rig_core::providers::gemini::live::GeminiLive;
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::providers::openai::realtime::Realtime;
use rig_core::session::{Input, Machine, Tx};

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

/// 20 ms of 24 kHz mono PCM16 (960 bytes, non-silent).
fn pcm24_20ms() -> Bytes {
    let mut buf = Vec::with_capacity(960);
    for i in 0..480_i16 {
        let sample = ((i.wrapping_mul(37)) % 4000).saturating_add(500);
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    Bytes::from(buf)
}

/// 20 ms of 16 kHz mono PCM16 (640 bytes, non-silent).
fn pcm16_20ms() -> Bytes {
    let mut buf = Vec::with_capacity(640);
    for i in 0..320_i16 {
        let sample = ((i.wrapping_mul(37)) % 4000).saturating_add(500);
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    Bytes::from(buf)
}

fn drain_tx(tx: &mut Tx<LiveSocket, LiveEvent>) {
    while tx.take().is_some() {}
    let _ = tx.clear(LiveLane::Audio);
}

#[divan::bench]
fn raw_encode_20ms_audio(bencher: Bencher) {
    let samples = pcm24_20ms();
    bencher.bench_local(|| {
        let prefix = r#"{"audio":""#;
        let suffix = r#"","type":"session.input_audio.append"}"#;
        let b64_len = base64::encoded_len(samples.len(), true).unwrap_or(0);
        let mut out = String::with_capacity(prefix.len() + b64_len + suffix.len());
        out.push_str(prefix);
        STANDARD.encode_string(&samples, &mut out);
        out.push_str(suffix);
        black_box(out)
    });
}

#[divan::bench]
fn raw_decode_20ms_audio_b64(bencher: Bencher) {
    let b64 = STANDARD.encode(pcm24_20ms());
    bencher.bench_local(|| {
        let bytes = Bytes::from(STANDARD.decode(&b64).expect("b64"));
        black_box(bytes)
    });
}

#[divan::bench]
fn gpt_live_outbound_mic_20ms(bencher: Bencher) {
    let mut machine = GptLive::new(LiveSetup {
        model: "gpt-live-1".into(),
        ..LiveSetup::default()
    });
    let mut tx = Tx::<LiveSocket, LiveEvent>::default();
    let started = r#"{"type":"session.started","session":{"id":"s1","model":"gpt-live-1"}}"#;
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, started.to_owned()),
        &mut tx,
    );
    drain_tx(&mut tx);
    let samples = pcm24_20ms();
    let mut now = Duration::from_millis(20);

    bencher.bench_local(|| {
        now += Duration::from_millis(20);
        let _ = machine.step(
            now,
            Input::Command(LiveInput::Media(LiveMedia::Audio(samples.clone()))),
            &mut tx,
        );
        let dropped = tx.clear(LiveLane::Audio);
        black_box(dropped)
    });
}

#[divan::bench]
fn gpt_live_inbound_audio_20ms(bencher: Bencher) {
    let mut machine = GptLive::new(LiveSetup {
        model: "gpt-live-1".into(),
        ..LiveSetup::default()
    });
    let mut tx = Tx::<LiveSocket, LiveEvent>::default();
    let started = r#"{"type":"session.started","session":{"id":"s1","model":"gpt-live-1"}}"#;
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, started.to_owned()),
        &mut tx,
    );
    drain_tx(&mut tx);
    let b64 = STANDARD.encode(pcm24_20ms());
    let frame = format!(r#"{{"type":"session.output_audio.delta","delta":"{b64}"}}"#);
    let mut now = Duration::from_millis(20);

    bencher.bench_local(|| {
        now += Duration::from_millis(20);
        let _ = machine.step(now, Input::Frame(LiveLane::Control, frame.clone()), &mut tx);
        let ev = tx.take();
        drain_tx(&mut tx);
        black_box(ev)
    });
}

#[divan::bench]
fn realtime_outbound_mic_20ms(bencher: Bencher) {
    let mut machine = Realtime::new(LiveSetup {
        model: "gpt-realtime".into(),
        ..LiveSetup::default()
    });
    let mut tx = Tx::<LiveSocket, LiveEvent>::default();
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"session.created"}"#.to_owned(),
        ),
        &mut tx,
    );
    let updated = r#"{"type":"session.updated","session":{"id":"s1","model":"gpt-realtime"}}"#;
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, updated.to_owned()),
        &mut tx,
    );
    drain_tx(&mut tx);
    let samples = pcm24_20ms();
    let mut now = Duration::from_millis(20);

    bencher.bench_local(|| {
        now += Duration::from_millis(20);
        let _ = machine.step(
            now,
            Input::Command(LiveInput::Media(LiveMedia::Audio(samples.clone()))),
            &mut tx,
        );
        let dropped = tx.clear(LiveLane::Audio);
        black_box(dropped)
    });
}

#[divan::bench]
fn realtime_inbound_audio_20ms(bencher: Bencher) {
    let mut machine = Realtime::new(LiveSetup {
        model: "gpt-realtime".into(),
        ..LiveSetup::default()
    });
    let mut tx = Tx::<LiveSocket, LiveEvent>::default();
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"session.created"}"#.to_owned(),
        ),
        &mut tx,
    );
    let updated = r#"{"type":"session.updated","session":{"id":"s1","model":"gpt-realtime"}}"#;
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, updated.to_owned()),
        &mut tx,
    );
    let created = r#"{"type":"response.created","response":{"id":"r1"}}"#;
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, created.to_owned()),
        &mut tx,
    );
    drain_tx(&mut tx);
    let b64 = STANDARD.encode(pcm24_20ms());
    let frame = format!(
        r#"{{"type":"response.output_audio.delta","response_id":"r1","item_id":"i1","content_index":0,"delta":"{b64}"}}"#
    );
    let mut now = Duration::from_millis(20);

    bencher.bench_local(|| {
        now += Duration::from_millis(20);
        let _ = machine.step(now, Input::Frame(LiveLane::Control, frame.clone()), &mut tx);
        let ev = tx.take();
        drain_tx(&mut tx);
        black_box(ev)
    });
}

#[divan::bench]
fn gemini_live_outbound_mic_20ms(bencher: Bencher) {
    let mut machine = GeminiLive::new(LiveSetup {
        model: "gemini-2.5-flash-native-audio-latest".into(),
        ..LiveSetup::default()
    });
    let mut tx = Tx::<LiveSocket, LiveEvent>::default();
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, r#"{"setupComplete":{}}"#.to_owned()),
        &mut tx,
    );
    drain_tx(&mut tx);
    let samples = pcm16_20ms();
    let mut now = Duration::from_millis(20);

    bencher.bench_local(|| {
        now += Duration::from_millis(20);
        let _ = machine.step(
            now,
            Input::Command(LiveInput::Media(LiveMedia::Audio(samples.clone()))),
            &mut tx,
        );
        let dropped = tx.clear(LiveLane::Audio);
        black_box(dropped)
    });
}

#[divan::bench]
fn gemini_live_inbound_audio_20ms(bencher: Bencher) {
    let mut machine = GeminiLive::new(LiveSetup {
        model: "gemini-2.5-flash-native-audio-latest".into(),
        ..LiveSetup::default()
    });
    let mut tx = Tx::<LiveSocket, LiveEvent>::default();
    let _ = machine.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, r#"{"setupComplete":{}}"#.to_owned()),
        &mut tx,
    );
    drain_tx(&mut tx);
    let b64 = STANDARD.encode(pcm24_20ms());
    let frame = format!(
        r#"{{"serverContent":{{"modelTurn":{{"parts":[{{"inlineData":{{"mimeType":"audio/pcm;rate=24000","data":"{b64}"}}}}]}}}}}}"#
    );
    let mut now = Duration::from_millis(20);

    bencher.bench_local(|| {
        now += Duration::from_millis(20);
        let _ = machine.step(now, Input::Frame(LiveLane::Control, frame.clone()), &mut tx);
        let ev = tx.take();
        drain_tx(&mut tx);
        black_box(ev)
    });
}
