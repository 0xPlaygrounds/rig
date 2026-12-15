//! Cargo's build event stream for an inline program. Direct Cargo calls
//! return the command's own output without interpreting it.

use std::ffi::OsStr;
use std::path::PathBuf;

use rig_tools::ShellCapture;
use rig_tools::process::{Ended, Launcher, OutputLine, Spawn};
use serde::Deserialize;

use crate::project::{Launched, Project, Slot};

/// Builds the program in `slot` with cargo, started as `launcher` says,
/// and returns a copy of it for one run, or why it did not build. Blocks
/// until cargo and what it started have ended; the slot is free after.
pub(super) fn compile(
    slot: Slot,
    launcher: &Launcher,
    project: &Project,
    mut diagnostics: ShellCapture,
) -> Result<(Launched, String), String> {
    let manifest = slot.dir().join("Cargo.toml");
    let args = [
        OsStr::new("build"),
        OsStr::new("--quiet"),
        OsStr::new("--message-format"),
        OsStr::new("json"),
        OsStr::new("--manifest-path"),
        manifest.as_os_str(),
    ];
    let mut process = launcher
        .spawn("cargo", args, Spawn::default())
        .map_err(|error| format!("Could not run cargo: {error}"))?;
    let mut binary = None;
    let mut partial = Vec::new();
    let ended = process.run(None, |line| {
        match line {
            OutputLine::Out(bytes) => {
                // The process reader can split one JSON record across chunks.
                partial.extend_from_slice(&bytes);
                if partial.ends_with(b"\n") {
                    event(&partial, slot.name(), &mut binary, &mut diagnostics);
                    partial.clear();
                }
            }
            err @ OutputLine::Err(_) => diagnostics.push(&err),
        }
        true
    });
    if !partial.is_empty() {
        event(&partial, slot.name(), &mut binary, &mut diagnostics);
    }
    let (diagnostics, _) = diagnostics.text();
    let ended =
        ended.map_err(|error| format!("Waiting for cargo failed: {error}\n{diagnostics}"))?;
    if !matches!(ended, Ended::Exited(status) | Ended::EndedJobs(status) if status.success()) {
        return Err(format!("The program did not build:\n{diagnostics}"));
    }
    let binary = binary.ok_or_else(|| format!("cargo reported no program\n{diagnostics}"))?;
    let launched = project
        .launch(&binary)
        .map_err(|error| format!("Could not copy the program to run: {error}"))?;
    Ok((launched, diagnostics))
}

#[derive(Deserialize)]
#[serde(tag = "reason", rename_all = "kebab-case")]
enum Event {
    CompilerArtifact {
        target: Target,
        executable: Option<PathBuf>,
    },
    CompilerMessage {
        message: Diagnostic,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct Target {
    name: String,
    kind: Vec<String>,
}

#[derive(Deserialize)]
struct Diagnostic {
    rendered: Option<String>,
    message: String,
}

fn event(json: &[u8], name: &str, binary: &mut Option<PathBuf>, diagnostics: &mut ShellCapture) {
    match serde_json::from_slice(json) {
        Ok(Event::CompilerArtifact {
            target,
            executable: Some(path),
        }) if target.name == name && target.kind.iter().any(|kind| kind == "bin") => {
            *binary = Some(path);
        }
        Ok(Event::CompilerMessage { message }) => {
            let text = message.rendered.unwrap_or(message.message);
            for line in text.lines() {
                diagnostics.push(&OutputLine::Out(format!("{line}\n").into_bytes()));
            }
        }
        Ok(_) => {}
        Err(_) => diagnostics.push(&OutputLine::Out(json.to_vec())),
    }
}
