//! Stream a 16 kHz mono 16-bit PCM WAV file through `rig_vad::Silero` in
//! 20 ms frames and print every emitted `rig_core::live::Activity` mark.
//!
//! Usage:
//! `cargo run -p vad_marks -- /path/to/silero_vad.onnx /path/to/audio_16k.wav`

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, bail};
use rig_core::live::{SpeechDetector, TrackAt};
use rig_vad::{SILERO_V5_SHA256, Silero, SileroConfig};

fn read_pcm16_wav(path: &std::path::Path) -> anyhow::Result<Vec<i16>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let mut offset = 12usize;
    while let Some(header) = bytes.get(offset..offset + 8) {
        let len_bytes = [
            header.get(4).copied().unwrap_or(0),
            header.get(5).copied().unwrap_or(0),
            header.get(6).copied().unwrap_or(0),
            header.get(7).copied().unwrap_or(0),
        ];
        let chunk_len = usize::try_from(u32::from_le_bytes(len_bytes)).unwrap_or(0);
        let payload_start = offset.saturating_add(8);
        if header.get(..4) == Some(b"data") {
            let Some(payload) = bytes.get(payload_start..payload_start.saturating_add(chunk_len))
            else {
                bail!("truncated WAV data chunk");
            };
            return Ok(payload
                .chunks_exact(2)
                .map(|pair| {
                    let lo = pair.first().copied().unwrap_or(0);
                    let hi = pair.get(1).copied().unwrap_or(0);
                    i16::from_le_bytes([lo, hi])
                })
                .collect());
        }
        offset = payload_start.saturating_add(chunk_len + (chunk_len & 1));
    }
    bail!("no `data` chunk found in {}", path.display())
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(model_path) = args.next().map(PathBuf::from) else {
        bail!("usage: vad_marks <silero_vad.onnx> <audio_16k.wav>");
    };
    let Some(wav_path) = args.next().map(PathBuf::from) else {
        bail!("usage: vad_marks <silero_vad.onnx> <audio_16k.wav>");
    };

    let mut vad =
        Silero::from_file_verified(&model_path, SILERO_V5_SHA256, SileroConfig::default())
            .context("initialize Silero VAD")?;
    let pcm = read_pcm16_wav(&wav_path)?;

    for (idx, chunk) in pcm.chunks(320).enumerate() {
        let at = TrackAt(Duration::from_millis(u64::try_from(idx).unwrap_or(0) * 20));
        for mark in vad.push(chunk, at) {
            println!("{:>6} ms  {mark:?}", at.as_duration().as_millis());
        }
    }
    for mark in vad.close() {
        println!("   end     {mark:?}");
    }
    Ok(())
}
