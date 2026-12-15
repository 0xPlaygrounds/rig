//! Cargo's build event stream for an inline program. Direct Cargo calls
//! return the command's own output without interpreting it.

use std::collections::{BTreeMap, BTreeSet};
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
            let manifest = slot
                .dir
                .join("Cargo.toml")
                .canonicalize()
                .map_err(prepare_error)?;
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
            let mut artifacts = Artifacts::new(&manifest, &slot.name);
            let (ended, diagnostics) = shell.capture(|emit| {
                let end = cargo.run(None, |line| {
                    artifacts.push(line, emit);
                    true
                });
                artifacts.flush(emit);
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
            let binary = artifacts
                .executable()
                .map_err(|why| ToolExecutionError::other(format!("{why}\n{diagnostics}")))?;
            let launched = self.launch(binary).map_err(|error| {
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
        manifest_path: PathBuf,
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

/// Cargo records can span several process output pieces. Only stdout carries
/// the protocol. An interleaved compiler diagnostic never joins a JSON record.
struct Artifacts<'a> {
    manifest: &'a Path,
    name: &'a str,
    partial: Vec<u8>,
    programs: BTreeSet<PathBuf>,
}

impl<'a> Artifacts<'a> {
    fn new(manifest: &'a Path, name: &'a str) -> Self {
        Self {
            manifest,
            name,
            partial: Vec::new(),
            programs: BTreeSet::new(),
        }
    }

    fn push(&mut self, line: OutputLine, emit: &mut dyn FnMut(OutputLine)) {
        let OutputLine::Out(bytes) = line else {
            return emit(line);
        };
        if self.partial.is_empty() {
            self.partial = bytes;
        } else {
            self.partial.extend_from_slice(&bytes);
        }
        if self.partial.ends_with(b"\n") {
            self.flush(emit);
        }
    }

    fn flush(&mut self, emit: &mut dyn FnMut(OutputLine)) {
        if self.partial.is_empty() {
            return;
        }
        let bytes = std::mem::take(&mut self.partial);
        match serde_json::from_slice(&bytes) {
            Ok(Event::CompilerArtifact {
                manifest_path,
                target,
                executable: Some(path),
            }) if manifest_path == self.manifest
                && target.name == self.name
                && target.kind.iter().any(|k| k == "bin") =>
            {
                self.programs.insert(path);
            }
            Ok(_) => {}
            Err(_) => emit(OutputLine::Out(bytes)),
        }
    }

    fn executable(&self) -> Result<&Path, &'static str> {
        if self.programs.len() > 1 {
            return Err(
                "cargo reported multiple executables for the inline program; select a single build target or use `cargo` with `--target`",
            );
        }
        self.programs
            .first()
            .map(PathBuf::as_path)
            .ok_or("cargo reported no program")
    }
}

#[cfg(test)]
mod tests;
