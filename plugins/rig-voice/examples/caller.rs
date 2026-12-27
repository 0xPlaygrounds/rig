//! The person in a spoken test. Start the operator first, configured with
//! `[voice] wire = "/private/dir"`, then run `caller` with that directory.
use std::path::PathBuf;
use std::time::{Duration, Instant};

use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_core::now_ms;
use rig_voice::engine::{Config, Down, Provider, Source, Up, spawn_until};
use rig_voice::trace::Trace;
use serde_json::{Value, json};

const USAGE: &str =
    "caller <openai|gemini|xai> MODEL DIR PERSONA TRACE [--idle 20] [--max-seconds 90]";

fn instructions(persona: &str) -> String {
    format!(
        "You are a person speaking to the voice operator of a coding tool. \
        Speak only short, natural sentences. Follow the agenda below in order, one step at a time. \
        Wait for the operator's spoken reply before the next step. A background update is not \
        necessarily an answer. If misunderstood, repeat or rephrase once, then report failure \
        if still misunderstood. Never invent steps, pretend to hear an answer, or narrate this test. \
        At the end call done once with your verdict and notes about what you actually heard.\n\n\
        Persona and agenda:\n{persona}"
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let provider = args.next().and_then(|s| Provider::named(&s)).ok_or(USAGE)?;
    let model = args.next().ok_or(USAGE)?;
    let dir = PathBuf::from(args.next().ok_or(USAGE)?);
    let persona = std::fs::read_to_string(args.next().ok_or(USAGE)?)?;
    let path = PathBuf::from(args.next().ok_or(USAGE)?);
    let (mut idle, mut max) = (20, 90);
    while let Some(option) = args.next() {
        let seconds = args.next().ok_or(USAGE)?.parse::<u64>()?;
        if seconds == 0 {
            return Err(USAGE.into());
        }
        match option.as_str() {
            "--idle" => idle = seconds,
            "--max-seconds" => max = seconds,
            _ => return Err(USAGE.into()),
        }
    }
    if persona.trim().is_empty() {
        return Err("empty persona".into());
    }
    let operator = dir.join("operator.sock");
    if !operator.exists() {
        return Err("start the wired operator first".into());
    }
    let trace = Trace::open(&path);
    if !trace.on() {
        return Err(format!("cannot open {}", path.display()).into());
    }
    let done = ToolDefinition::new(
        "done".try_into()?,
        "End the call. Report pass or fail and the evidence.",
        json!({
            "type":"object", "properties":{"verdict":{"type":"string"}, "notes":{"type":"string"}},
            "required":["verdict", "notes"]
        }),
    );
    let config = Config {
        provider,
        model,
        voice: Some(provider.default_voice().to_owned()),
        key: std::env::var(provider.key_env())
            .map_err(|_| format!("set {}", provider.key_env()))?,
        instructions: instructions(&persona),
        tools: vec![done],
        calls: Vec::new(),
        source: Source::Wire(dir.join("caller.sock")),
        wire_out: Some(operator),
        speaker: false,
        barge_in: false,
        echo_cancel: false,
        gate: 300,
        turn_detection: None,
        recover_bursts: false,
        idle_close: Some(Duration::from_secs(idle.min(max))),
        trace: trace.clone(),
        record: None,
    };
    let deadline = Instant::now()
        .checked_add(Duration::from_secs(max))
        .ok_or(USAGE)?;
    trace.record(
        "session_open",
        json!({"provider":provider.name(), "model":config.model,
        "instructions":config.instructions, "idle":idle, "max_seconds":max}),
    );
    let session = spawn_until(config, || {}, deadline)?;
    let mut done = false;
    for event in &session.up {
        println!("{} {event:?}", now_ms());
        match event {
            // Nothing is kept here.
            Up::Save(_) => session.send(Down::Saved),
            Up::Listening => session.send(Down::Note("Begin now. Speak the first request.".into())),
            Up::Heard(text) => trace.record("heard", json!({"text":text})),
            Up::Said(text) => trace.record("said", json!({"text":text})),
            Up::Call {
                id,
                name,
                arguments,
            } => {
                let args = serde_json::from_str::<Value>(&arguments).unwrap_or(Value::Null);
                trace.record("tool", json!({"id":id, "name":name, "arguments":args}));
                if name == "done" && args["verdict"].is_string() && args["notes"].is_string() {
                    done = true;
                    // response.done, with usage, can follow the tool call.
                    // The session thread continues to enforce the deadline.
                    std::thread::sleep(
                        Duration::from_millis(500)
                            .min(deadline.saturating_duration_since(Instant::now())),
                    );
                    session.send(Down::Stop);
                } else {
                    session.send(Down::Result {
                        id,
                        output: "Call done with verdict and notes.".into(),
                    });
                }
            }
            Up::Ended(result) => {
                result?;
                break;
            }
            Up::Expired => break,
            _ => {}
        }
    }
    if !done {
        return Err("caller ended without a verdict".into());
    }
    Ok(())
}
