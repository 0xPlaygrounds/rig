//! Cargo's build event stream for an inline program. Direct Cargo calls
//! return the command's own output without interpreting it.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rig_core::tool::ToolExecutionError;
use rig_tools::Shell;
use rig_tools::process::{Ended, OutputLine, Spawn};
use serde::Deserialize;
use serde_json::Value;

use super::{Launched, Project, prepare_error};

impl Project {
    /// Keep the lease through the copy, even when the caller drops the build future.
    pub(crate) async fn compile(
        self,
        shell: Shell,
        code: String,
        dependencies: BTreeMap<String, Value>,
    ) -> Result<(Launched, String), ToolExecutionError> {
        let slot = loop {
            match self.try_slot().map_err(prepare_error)? {
                Some(slot) => break slot,
                None => futures_timer::Delay::new(Duration::from_millis(50)).await,
            }
        };
        rig_tools::blocking(move || {
            let cwd = shell.launcher.cwd.as_deref().unwrap_or(Path::new("."));
            slot.write(&code, &dependencies, cwd)?;
            let manifest = slot.dir.join("Cargo.toml");
            let args = [
                OsStr::new("build"),
                OsStr::new("--quiet"),
                OsStr::new("--message-format=json-render-diagnostics"),
                OsStr::new("--manifest-path"),
                manifest.as_os_str(),
            ];
            let mut cargo = shell
                .launcher
                .clone()
                .with_env("CARGO_TARGET_DIR", self.root.join("target"))
                .with_env("CARGO_TERM_COLOR", "never")
                .spawn("cargo", args, Spawn::default())
                .map_err(|error| {
                    ToolExecutionError::other(format!("Could not run cargo: {error}"))
                })?;
            let mut binary = None;
            let (ended, diagnostics) = shell.capture(|emit| {
                let mut record = Vec::new();
                let end = cargo.run(None, |line| {
                    match line {
                        OutputLine::Out(bytes) => {
                            record.extend_from_slice(&bytes);
                            if record.ends_with(b"\n") {
                                artifact(&record, &slot.name, &mut binary, emit);
                                record.clear();
                            }
                        }
                        err => emit(err),
                    }
                    true
                });
                if !record.is_empty() {
                    artifact(&record, &slot.name, &mut binary, emit);
                }
                end
            });
            let ended = ended.map_err(|error| {
                ToolExecutionError::other(format!(
                    "Waiting for cargo failed: {error}\n{diagnostics}"
                ))
            })?;
            let ok = matches!(ended, Ended::Exited(s) | Ended::EndedJobs(s) if s.success());
            if !ok {
                return Err(ToolExecutionError::other(format!(
                    "The program did not build:\n{diagnostics}"
                )));
            }
            let binary = binary.ok_or_else(|| {
                ToolExecutionError::other(format!("cargo reported no program\n{diagnostics}"))
            })?;
            let launched = self.launch(&binary).map_err(|error| {
                ToolExecutionError::other(format!(
                    "Could not copy the program to run: {error}\n{diagnostics}"
                ))
            })?;
            Ok((launched, diagnostics))
        })
        .await
    }
}

#[derive(Deserialize)]
#[serde(tag = "reason", rename_all = "kebab-case")]
enum Event {
    CompilerArtifact {
        target: Target,
        executable: Option<PathBuf>,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct Target {
    name: String,
    kind: Vec<String>,
}

fn artifact(
    bytes: &[u8],
    name: &str,
    binary: &mut Option<PathBuf>,
    emit: &mut dyn FnMut(OutputLine),
) {
    match serde_json::from_slice(bytes) {
        Ok(Event::CompilerArtifact {
            target,
            executable: Some(path),
        }) if target.name == name && target.kind.iter().any(|k| k == "bin") => *binary = Some(path),
        Ok(_) => {}
        Err(_) => emit(OutputLine::Out(bytes.to_vec())),
    }
}
