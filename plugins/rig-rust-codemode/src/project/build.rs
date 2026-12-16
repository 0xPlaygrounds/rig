//! Select the requested home binary from Cargo's build stream.

use rig_core::tool::ToolExecutionError;
use rig_tools::Shell;
use rig_tools::process::{Ended, OutputLine, Spawn};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::{Launched, Project};

impl Project {
    pub(crate) async fn compile(
        self,
        shell: Shell,
        name: String,
        args: Vec<String>,
        deadline: Option<Instant>,
        lease: std::fs::File,
    ) -> Result<(Launched, String), ToolExecutionError> {
        rig_tools::blocking(move || {
            let _lease = lease;
            let root = shell.launcher.cwd.as_deref().unwrap_or(Path::new("."));
            let manifest = root
                .join("Cargo.toml")
                .canonicalize()
                .map_err(|e| ToolExecutionError::other(e.to_string()))?;
            let mut cargo = shell
                .launcher
                .clone()
                .with_env("CARGO_TERM_COLOR", "never")
                .spawn("cargo", args, Spawn::default())
                .map_err(|error| {
                    ToolExecutionError::other(format!("Could not run cargo: {error}"))
                })?;
            let ((ended, binary, source), mut diagnostics) = shell.capture(|emit| {
                let mut artifacts = Artifacts::new(&manifest, &name);
                let end = cargo.run(deadline, |line| {
                    artifacts.push(line, emit);
                    true
                });
                let binary = artifacts.finish(emit);
                (end, binary, artifacts.source)
            });
            let ended = ended.map_err(|error| {
                ToolExecutionError::other(format!(
                    "Waiting for cargo failed: {error}\n{diagnostics}"
                ))
            })?;
            if matches!(ended, Ended::TimedOut) {
                return Err(ToolExecutionError::other(format!(
                    "Cargo build timed out.\n{diagnostics}"
                )));
            }
            let ok = matches!(ended, Ended::Exited(s) | Ended::EndedJobs(s) if s.success());
            if !ok {
                return Err(ToolExecutionError::other(format!(
                    "The program did not build:\n{diagnostics}"
                )));
            }
            let binary =
                binary.map_err(|why| ToolExecutionError::other(format!("{why}\n{diagnostics}")))?;
            let launched = self.launch(&binary).map_err(|error| {
                ToolExecutionError::other(format!(
                    "Could not copy the program to run: {error}\n{diagnostics}"
                ))
            })?;
            if let Some(source) = source {
                let stamp = std::fs::metadata(&source)
                    .ok()
                    .filter(|m| m.is_file() && m.len() <= 4 * 1024 * 1024)
                    .and_then(|_| std::fs::read(&source).ok())
                    .map(|bytes| rig_core::tool::content_hash(&bytes).0);
                let label = source.strip_prefix(root).unwrap_or(&source);
                diagnostics.push_str(&format!(
                    "[entry at launch: {} · {}]\n",
                    label.display(),
                    stamp
                        .as_deref()
                        .and_then(|h| h.get(..12))
                        .unwrap_or("not hashed")
                ));
            }
            Ok((launched, diagnostics))
        })
        .await
    }
}

// Project only the fields we consume. An internally tagged enum would first
// buffer the rest of the record, including every dependency feature and file.
#[derive(Deserialize)]
struct Event {
    reason: String,
    manifest_path: Option<PathBuf>,
    target: Option<Target>,
    executable: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Target {
    name: String,
    kind: Vec<String>,
    src_path: Option<PathBuf>,
}

/// Cargo records can span several process output pieces. Only stdout carries
/// the protocol. An interleaved compiler diagnostic never joins a JSON record.
struct Artifacts<'a> {
    manifest: &'a Path,
    name: &'a str,
    partial: Vec<u8>,
    source: Option<PathBuf>,
    program: Result<Option<PathBuf>, &'static str>,
}

impl<'a> Artifacts<'a> {
    fn new(manifest: &'a Path, name: &'a str) -> Self {
        Self {
            manifest,
            name,
            partial: Vec::new(),
            source: None,
            program: Ok(None),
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
        let Ok(event) = serde_json::from_slice::<Event>(&bytes) else {
            return emit(OutputLine::Out(bytes));
        };
        if event.reason != "compiler-artifact" {
            return;
        }
        let (Some(manifest), Some(target)) = (event.manifest_path, event.target) else {
            return emit(OutputLine::Out(bytes));
        };
        if !self
            .manifest
            .parent()
            .is_some_and(|root| manifest.starts_with(root))
            || target.name != self.name
            || !target.kind.iter().any(|k| k == "bin")
        {
            return;
        }
        match (&self.program, event.executable) {
            (Ok(None), Some(path)) => {
                self.source = target.src_path;
                self.program = Ok(Some(path));
            }
            (Ok(Some(first)), Some(path)) if *first != path => {
                self.program = Err(
                    "cargo reported multiple executables for the home binary; select one build target",
                );
            }
            _ => {}
        }
    }

    fn finish(&mut self, emit: &mut dyn FnMut(OutputLine)) -> Result<PathBuf, &'static str> {
        self.flush(emit);
        self.program.clone()?.ok_or("cargo reported no program")
    }
}

#[cfg(test)]
mod tests;
