//! Speaks a WAV clip to a provider's live model with rig's voice tools
//! declared, and prints what it heard, said and called. Tool calls are
//! answered "done". `probe <openai|gemini|xai> <clip.wav> [model]`, the key
//! in the provider's environment variable.
use std::time::Duration;

use rig_harness::rig_core::completion::ToolDefinition;
use rig_voice::engine::{Config, Down, Provider, Source, Up, spawn};
use rig_voice::trace as voice_trace;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let provider = args
        .next()
        .and_then(|name| Provider::named(&name))
        .ok_or("which provider?")?;
    let clip = args.next().ok_or("which clip?")?;
    let model = args
        .next()
        .unwrap_or_else(|| provider.default_model().to_owned());
    let line = serde_json::json!({"type": "object", "properties": {"line": {"type": "string"}}, "required": ["line"]});
    let tools = vec![ToolDefinition::new(
        "run_command".try_into()?,
        "Run a rig slash command, given without its slash, such as `reload` or `model gpt-5`.",
        line,
    )];
    let config = Config {
        provider,
        model,
        voice: Some(provider.default_voice().to_owned()),
        key: std::env::var(provider.key_env())?,
        instructions: "You operate the rig coding agent for the person speaking. Do what they ask \
            with your tools, then confirm in a few words."
            .to_owned(),
        tools,
        calls: Vec::new(),
        source: Source::Clip(clip.into()),
        wire_out: None,
        speaker: std::env::var_os("PROBE_SPEAKER").is_some(),
        barge_in: false,
        echo_cancel: false,
        gate: 300,
        turn_detection: None,
        recover_bursts: false,
        idle_close: Some(Duration::from_secs(6)),
        trace: std::env::var_os("PROBE_TRACE").map_or_else(Default::default, |file| {
            voice_trace::Trace::open(std::path::Path::new(&file))
        }),
        record: std::env::var_os("PROBE_RECORD").map(Into::into),
    };
    let started = std::time::Instant::now();
    let session = spawn(config, || {})?;
    for event in &session.up {
        println!("{:6.2}s {event:?}", started.elapsed().as_secs_f32());
        match event {
            // Nothing is kept here.
            Up::Save(_) => session.send(Down::Saved),
            Up::Call { id, .. } => session.send(Down::Result {
                id,
                output: "done".to_owned(),
            }),
            Up::Ended(_) => break,
            _ => {}
        }
    }
    Ok(())
}
