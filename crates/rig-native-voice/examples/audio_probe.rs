//! Opt-in live-provider smoke check. Supply synthetic mono 24 kHz s16le on stdin.
//! Ask the provider to inspect the session. This checks for the request and
//! audio output, not successful execution: no UI or worker is connected.
//! Uses no hardware and emits aggregate counters only.
use rig_native_voice::{
    MicMode, ProviderProfile, UiActionResponse, VirtualAudioBackend, VoiceOutputEvent,
    VoiceProviderKind, VoiceRuntime, VoiceRuntimeConfig,
};
use std::{
    io::{self, Read},
    sync::Arc,
    time::{Duration, Instant},
};
/// The error text, truncated, with secret-looking words and URLs removed.
fn redacted(message: &str) -> String {
    message
        .split_whitespace()
        .map(|word| {
            let lower = word.to_ascii_lowercase();
            let secret = lower.contains("sk-")
                || lower.contains("bearer")
                || lower.contains("://")
                || lower.contains("key=")
                || (word.len() > 32
                    && word
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'));
            if secret { "[redacted]" } else { word }
        })
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(400)
        .collect()
}

fn main() -> io::Result<()> {
    let kind = std::env::args()
        .nth(1)
        .and_then(|s| VoiceProviderKind::parse(&s))
        .ok_or_else(|| io::Error::other("specify provider"))?;
    let mut config = VoiceRuntimeConfig::from_env();
    if !config.credentials.has_key(kind) {
        println!("{} unavailable: no credential", kind.as_str());
        return Err(io::Error::other("missing voice credential"));
    }
    let mut bytes = Vec::new();
    io::stdin().take(480001).read_to_end(&mut bytes)?;
    if bytes.is_empty() || bytes.len() % 2 != 0 {
        return Err(io::Error::other("need 1-10s synthetic PCM"));
    }
    let samples: Vec<_> = bytes
        .chunks_exact(2)
        .filter_map(|b| b.try_into().ok().map(i16::from_le_bytes))
        .collect();
    let mut profile = ProviderProfile::new(kind);
    // Like Canvas, take the backend model override but not arbitrary URL
    // overrides when handling real credentials.
    if kind == VoiceProviderKind::GptLive
        && let Ok(model) = std::env::var("RIG_VOICE_GPT_LIVE_BACKEND_MODEL")
        && !model.trim().is_empty()
    {
        profile = profile.with_gpt_live_backend_model(model.trim());
    }
    config.initial_profile = Some(profile);
    config.initial_mic_mode = MicMode::HandsFree;
    let audio = Arc::new(VirtualAudioBackend::new());
    audio.set_auto_play(true);
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut handle = VoiceRuntime::spawn_virtual_detached(config, audio.clone())
        .map_err(|_| io::Error::other("spawn error"))?;
    let start = Instant::now();
    let mut ready = false;
    let mut chunks = samples.chunks(480);
    let mut heard = 0;
    let mut sealed = 0;
    let mut inspect = false;
    let mut errors = 0;
    let mut fault = "none";
    let mut sent = 0;
    let mut actions = Vec::new();
    // Opt-in: print the provider's own error text, key-like words redacted.
    let diagnose = std::env::var_os("RIG_VOICE_PROBE_DIAGNOSE").is_some();
    while start.elapsed() < Duration::from_secs(22) {
        for event in handle.drain_events() {
            match event {
                VoiceOutputEvent::Ready { .. } => ready = true,
                VoiceOutputEvent::Heard { .. } => heard += 1,
                VoiceOutputEvent::UtteranceSealed(_) => sealed += 1,
                VoiceOutputEvent::ProviderDisconnected { reason, .. } => {
                    errors += 1;
                    if diagnose {
                        println!("diagnostic: disconnected: {}", redacted(&reason));
                    }
                    fault = "disconnected";
                }
                VoiceOutputEvent::Error { message } => {
                    errors += 1;
                    if diagnose {
                        println!("diagnostic: {}", redacted(&message));
                    }
                    // Never print arbitrary provider text, request bodies or URLs.
                    let normalized = message.to_ascii_lowercase();
                    fault = [
                        "invalid_request_error",
                        "unsupported_parameter",
                        "unknown_parameter",
                        "model_not_found",
                        "insufficient_quota",
                        "rate_limit_exceeded",
                        "invalid_api_key",
                        "invalid schema",
                        "tool result",
                        "no tool call",
                        "no reply",
                        "timed out",
                        "invalid",
                        "session closed",
                        "mic audio",
                        "not ready",
                        "audio",
                        "delegation",
                        "unsupported",
                        "provider refused",
                    ]
                    .into_iter()
                    .find(|label| normalized.contains(label))
                    .unwrap_or("other");
                }
                VoiceOutputEvent::ActionRequest(req) => {
                    inspect |= req.operation == "session.inspect";
                    // Operation names only, and only when they look like one:
                    // other model text is never printed.
                    let op = req.operation.as_str();
                    let named = (1..=40).contains(&op.len())
                        && op
                            .chars()
                            .all(|c| c.is_ascii_lowercase() || c == '.' || c == '_');
                    actions.push(if named {
                        op.to_owned()
                    } else {
                        "other".to_owned()
                    });
                    let _ = handle.try_respond_action(UiActionResponse::err(
                        req.request_id,
                        "No UI in audio probe",
                        serde_json::Value::Null,
                    ));
                }
                _ => {}
            }
        }
        if errors > 0 || sent >= samples.len() + 240_000 {
            break;
        }
        if ready && audio.is_input_open() {
            let block = chunks.next().unwrap_or(&[0; 480]);
            audio.push_mic_24k(block);
            sent += block.len();
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = handle.try_shutdown();
    let played = audio.total_played_samples();
    println!(
        "{} ready={ready} sent_samples={sent} captions={heard} sealed={sealed} inspect={inspect} actions={} output_samples={} errors={errors} fault={fault}",
        kind.as_str(),
        if actions.is_empty() {
            "none".to_owned()
        } else {
            actions.join(",")
        },
        played
    );
    if errors > 0 || !ready || sent < samples.len() || !inspect || played == 0 {
        return Err(io::Error::other("voice inspection probe failed"));
    }
    Ok(())
}
