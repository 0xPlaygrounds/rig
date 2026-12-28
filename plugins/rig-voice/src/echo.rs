//! PipeWire's echo canceller, loaded for as long as the devices are open:
//! a microphone that does not hear the speaker, so a person on
//! loudspeakers can talk over a reply. It is a module of the user's sound
//! server, loaded and unloaded with `pactl`; the default devices stay as
//! they are, and only this process's streams are moved to it.

use std::process::Command;
use std::time::Duration;

use rig_harness::rig_tools::process::{Process, Spawn};
use serde_json::Value;

/// How long the streams have to settle on the canceller.
const TRIES: u32 = 30;
const TRY_EVERY: Duration = Duration::from_millis(150);
/// How long the sound server has to answer.
const ANSWER: Duration = Duration::from_secs(5);

fn pactl(args: &[&str]) -> Result<String, String> {
    let mut command = Command::new("pactl");
    command.args(args);
    let output = Process::start(command, Spawn::default())
        .and_then(|process| process.output(Some(ANSWER)))
        .map_err(|error| format!("echo_cancel needs pactl: {error}"))?;
    if !output.status.success() {
        let said = String::from_utf8_lossy(&output.stderr);
        return Err(format!("pactl {}: {}", args.join(" "), said.trim()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn prefix(process: u32) -> String {
    format!("rig_echo_{process}_")
}

/// The ids of the cancellers in `modules` (`pactl list short modules`) left
/// by rig processes that `alive` says are gone.
pub fn stale(modules: &str, alive: impl Fn(u32) -> bool) -> Vec<String> {
    let lines = modules.lines().filter_map(|line| {
        let mut fields = line.splitn(3, '\t');
        let (id, name, args) = (fields.next()?, fields.next()?, fields.next()?);
        let owner = args.split_once("rig_echo_")?.1.split('_').next()?;
        let owner: u32 = owner.parse().ok()?;
        (name == "module-echo-cancel" && !alive(owner)).then(|| id.to_owned())
    });
    lines.collect()
}

fn text(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned)
}

/// The streams in `streams` that belong to `process`, by the clients in
/// `clients` (both as `pactl -f json list` prints them): each one's index
/// and the index of the device it is on, which `on` names (`sink`, `source`).
pub fn streams_of(process: u32, clients: &str, streams: &str, on: &str) -> Vec<(String, String)> {
    let list = |json: &str| -> Vec<Value> { serde_json::from_str(json).unwrap_or_default() };
    let process = process.to_string();
    let ours: Vec<String> = list(clients)
        .iter()
        .filter(|client| {
            let id = client.pointer("/properties/application.process.id");
            id.map(text).as_deref() == Some(&process)
        })
        .filter_map(|client| client.get("index").map(text))
        .collect();
    list(streams)
        .iter()
        .filter(|stream| {
            stream
                .get("client")
                .is_some_and(|client| ours.contains(&text(client)))
        })
        .filter_map(|stream| {
            Some((
                text(stream.get("index")?),
                stream.get(on).map(text).unwrap_or_default(),
            ))
        })
        .collect()
}

/// The index of the device called `name` in `devices` (`pactl -f json list sinks`).
pub fn index_of(name: &str, devices: &str) -> Option<String> {
    let devices: Vec<Value> = serde_json::from_str(devices).unwrap_or_default();
    let device = devices
        .iter()
        .find(|device| device.get("name").and_then(Value::as_str) == Some(name))?;
    device.get("index").map(text)
}

/// The loaded canceller. Dropping it unloads it.
pub struct EchoCancel {
    module: String,
    source: String,
    sink: String,
}

impl EchoCancel {
    /// Load the canceller between the default microphone and speaker.
    ///
    /// # Errors
    /// Says what `pactl` said when the sound server cannot load it.
    pub fn load() -> Result<Self, String> {
        let alive = |process: u32| std::path::Path::new(&format!("/proc/{process}")).exists();
        for module in stale(&pactl(&["list", "short", "modules"])?, alive) {
            let _ = pactl(&["unload-module", &module]);
        }
        let prefix = prefix(std::process::id());
        let (source, sink) = (format!("{prefix}source"), format!("{prefix}sink"));
        let module = pactl(&[
            "load-module",
            "module-echo-cancel",
            "aec_method=webrtc",
            "channels=1",
            &format!("source_name={source}"),
            &format!("sink_name={sink}"),
        ])?;
        Ok(Self {
            module,
            source,
            sink,
        })
    }

    /// Move this process's microphone stream, and its speaker stream when
    /// it has one, to the canceller. A stream moved while the sound server
    /// is still linking it can end on no device at all, so each is moved
    /// again until the server shows it there.
    ///
    /// # Errors
    /// Says which stream the sound server never showed on the canceller.
    pub fn adopt(&self, speaker: bool) -> Result<(), String> {
        let process = std::process::id();
        let settled = |kind: &str, on: &str, verb: &str, to: &str| -> Result<bool, String> {
            let devices = pactl(&["-f", "json", "list", &format!("{on}s")])?;
            let there = index_of(to, &devices).ok_or_else(|| format!("echo_cancel: no {to}"))?;
            let clients = pactl(&["-f", "json", "list", "clients"])?;
            let streams = pactl(&["-f", "json", "list", kind])?;
            let ours = streams_of(process, &clients, &streams, on);
            let astray = ours.iter().filter(|(_, device)| *device != there);
            let mut all = !ours.is_empty();
            for (stream, _) in astray {
                pactl(&[verb, stream, to])?;
                all = false;
            }
            Ok(all)
        };
        let mut heard = false;
        for _ in 0..TRIES {
            heard = settled(
                "source-outputs",
                "source",
                "move-source-output",
                &self.source,
            )?;
            let played = !speaker || settled("sink-inputs", "sink", "move-sink-input", &self.sink)?;
            if heard && played {
                return Ok(());
            }
            std::thread::sleep(TRY_EVERY);
        }
        let missing = if heard { "speaker" } else { "microphone" };
        Err(format!(
            "echo_cancel: this rig's {missing} stream never reached the canceller"
        ))
    }
}

impl Drop for EchoCancel {
    fn drop(&mut self) {
        let _ = pactl(&["unload-module", &self.module]);
    }
}

#[cfg(test)]
mod tests;
