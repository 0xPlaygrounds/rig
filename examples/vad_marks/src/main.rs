//! Stream a 16 kHz mono 16-bit PCM WAV file through `vad_marks::Silero` in
//! 20 ms frames and print every emitted `rig_core::live::Activity` mark.
//!
//! Usage:
//! `cargo run -p vad_marks -- /path/to/silero_vad.onnx /path/to/audio_16k.wav`

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, bail};
use rig_core::live::{SpeechDetector, TrackAt};
use vad_marks::{SILERO_V5_SHA256, Silero, SileroConfig};

fn read_u16_le(slice: &[u8], offset: usize) -> Option<u16> {
    let bytes = slice.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([*bytes.first()?, *bytes.get(1)?]))
}

fn read_u32_le(slice: &[u8], offset: usize) -> Option<u32> {
    let bytes = slice.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([
        *bytes.first()?,
        *bytes.get(1)?,
        *bytes.get(2)?,
        *bytes.get(3)?,
    ]))
}

fn read_pcm16_mono_16k_wav(path: &std::path::Path) -> anyhow::Result<Vec<i16>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.get(..4) != Some(b"RIFF".as_slice()) || bytes.get(8..12) != Some(b"WAVE".as_slice()) {
        bail!("{} is not a RIFF/WAVE file", path.display());
    }

    let mut offset = 12usize;
    let mut fmt_seen = false;
    let mut pcm: Option<Vec<i16>> = None;

    while let Some(header) = bytes.get(offset..offset.saturating_add(8)) {
        if header.len() < 8 {
            break;
        }
        let chunk_id = header.get(..4);
        let chunk_len = usize::try_from(read_u32_le(header, 4).unwrap_or(0))
            .context("WAV chunk length exceeds platform usize")?;
        let payload_start = offset
            .checked_add(8)
            .context("WAV chunk header offset overflow")?;
        let payload_end = payload_start
            .checked_add(chunk_len)
            .context("WAV chunk payload end overflow")?;
        let Some(payload) = bytes.get(payload_start..payload_end) else {
            bail!("truncated WAV chunk in {}", path.display());
        };

        if chunk_id == Some(b"fmt ".as_slice()) {
            let audio_fmt = read_u16_le(payload, 0).context("truncated fmt audio_format")?;
            let channels = read_u16_le(payload, 2).context("truncated fmt channels")?;
            let sample_rate = read_u32_le(payload, 4).context("truncated fmt sample_rate")?;
            let bits = read_u16_le(payload, 14).context("truncated fmt bits_per_sample")?;
            if audio_fmt != 1 || channels != 1 || sample_rate != 16_000 || bits != 16 {
                bail!(
                    "expected 16 kHz mono 16-bit PCM WAV, got format={audio_fmt} channels={channels} rate={sample_rate} bits={bits}"
                );
            }
            fmt_seen = true;
        } else if chunk_id == Some(b"data".as_slice()) {
            if payload.len() % 2 != 0 {
                bail!("odd byte length in 16-bit PCM data chunk");
            }
            pcm = Some(
                payload
                    .chunks_exact(2)
                    .map(|pair| {
                        let lo = pair.first().copied().unwrap_or(0);
                        let hi = pair.get(1).copied().unwrap_or(0);
                        i16::from_le_bytes([lo, hi])
                    })
                    .collect(),
            );
        }

        let padded = chunk_len
            .checked_add(chunk_len & 1)
            .context("WAV chunk pad overflow")?;
        offset = payload_start
            .checked_add(padded)
            .context("WAV next chunk offset overflow")?;
    }

    if !fmt_seen {
        bail!("no `fmt ` chunk found in {}", path.display());
    }
    pcm.with_context(|| format!("no `data` chunk found in {}", path.display()))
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
    let pcm = read_pcm16_mono_16k_wav(&wav_path)?;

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
