//! Rust code mode for Rig agents. [`RustCodeModePlugin`] registers
//! `run_rust`, which builds a Rust program with cargo, with any crates.io
//! dependencies it names, and runs it natively in the agent's working
//! directory, as `shell` runs a command: it can do anything Rust can, and
//! nothing about it is sandboxed or limited. The program calls the agent's
//! Rig tools with `rig_host::call_tool`, through the usual gates.
//!
//! Enable the plugin in `settings.toml`:
//!
//! ```toml
//! [plugins]
//! enable = ["rig_rust_codemode::RustCodeModePlugin"]
//! ```

#![cfg(unix)]

mod bridge;
mod project;

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_tasks::{AsyncComputeTaskPool, TaskPool};
use rig_core::tool::{ExitStatus, Scope, ToolExecutionError, ToolResult, Touches};
use rig_ecs::agent::AgentId;
use rig_ecs::caller::AgentCaller;
use rig_ecs::tasks::{Running, Wake};
use rig_ecs::tools::{AppToolsExt, ToolCalled, ToolOptions};
use rig_harness::prelude::{Processes, ProjectRoot, RigHome, Scratch, ShellOutput, WorkDir};
use rig_tools::process::{Ended, Launcher, OutputLine, Spawn};
use rig_tools::workspace::Local;
use rig_tools::{OutputLimit, Shell, ShellArgs, Spill};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::bridge::{Bridge, SOCKET_ENV};
use crate::project::{Launched, Project, Slot, WriteError};

const RUN_RUST: &str = "run_rust";

const DESCRIPTION: &str = "Build and run a Rust program natively with cargo, in the working \
     directory, as `shell` runs a command: it can do anything Rust can (files, network, \
     processes, threads, `unsafe`, FFI). `code` is a program with `fn main()`, or the body of \
     one, in which `?` works. `dependencies` adds crates.io crates as Cargo.toml does: \
     `{\"regex\": \"1\", \"tokio\": {\"version\": \"1\", \"features\": [\"full\"]}}`; builds \
     are cached, so a crate builds once. Call a Rig tool with \
     `rig_host::call_tool(name, rig_host::json!({...}))`, which blocks and returns its text or a \
     `rig_host::ToolError`. With task access, `rig_host::delegate(description, prompt)` blocks \
     for a new subagent's final report. Use `rig_host::delegate_on(model, description, prompt)` \
     for a specific vendor/model. `let [a, b] = rig_host::delegate_all([(title1, prompt1), \
     (title2, prompt2)]);` runs tasks in parallel. Each result is a `Result<String, rig_host::ToolError>`. \
     Give full instructions in each prompt, not the title. The body returns Result<(), Box<dyn \
     std::error::Error>>: use `?` directly (e.g. `let x: i64 = a?.trim().parse()?;`). Omit the \
     trailing `Ok(())`. Return early with `return Ok(())`. Returns build errors or the program's \
     interleaved stdout and \
     stderr and its exit code.";

/// How long a run waits before it looks for a free slot again.
const SLOT_POLL: Duration = Duration::from_millis(50);

/// The most of a failed build's diagnostics the model is shown.
const MAX_DIAGNOSTICS: usize = 64 * 1024;

/// The plugin that adds the `run_rust` tool.
#[derive(Default)]
pub struct RustCodeModePlugin;

impl Plugin for RustCodeModePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RigHome>()
            .init_resource::<ProjectRoot>()
            .init_resource::<Processes>()
            .init_resource::<ShellOutput>()
            .add_program_tool(
                RUN_RUST,
                DESCRIPTION,
                ToolOptions {
                    footprint: Some(Touches::Writes(Scope::Anything)),
                },
                on_call,
            );
    }
}

#[derive(Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct RustArgs {
    /// A Rust program with `fn main()`, or the body of one.
    code: String,
    /// Crates.io dependencies, as in Cargo.toml's `[dependencies]`: a crate
    /// name to a version (`"1"`) or a table (`{"version": "1", "features":
    /// ["full"]}`).
    #[serde(default)]
    dependencies: BTreeMap<String, Value>,
    /// Seconds before the program is stopped; none waits until it ends.
    timeout_secs: Option<u64>,
}

/// One run: what it builds, and where and how it builds and runs it.
struct Run {
    args: RustArgs,
    project: Project,
    launcher: Launcher,
    base: PathBuf,
    spill: Option<Spill>,
    cut: Option<OutputLimit>,
    caller: AgentCaller,
    agent: AgentId,
}

/// The services a run reads when it starts.
type Services<'w> = (
    Res<'w, RigHome>,
    Res<'w, ProjectRoot>,
    Res<'w, Processes>,
    Res<'w, ShellOutput>,
    Option<Res<'w, Scratch>>,
);

fn on_call(
    called: On<ToolCalled<RustArgs>>,
    caller: Res<AgentCaller>,
    (home, root, processes, output, scratch): Services,
    dirs: Query<&WorkDir>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    let run = Run {
        args: called.args.clone(),
        project: Project::new(home.0.root().join("cache/rust-codemode")),
        launcher: processes.launcher(),
        base: dirs
            .get(called.agent)
            .map_or_else(|_| root.0.clone(), |dir| dir.0.clone()),
        spill: scratch.and_then(|scratch| scratch.spill()),
        cut: output.cut(),
        caller: caller.within(called.call),
        agent: called.agent_id.clone(),
    };
    commands.entity(called.call).insert(Running::answering(
        AsyncComputeTaskPool::get_or_init(TaskPool::default),
        &wake,
        run.run(),
    ));
}

impl Run {
    /// Builds the program and runs it. Dropping the future, as a stop
    /// does, stops whichever of the two runs, with its process group.
    async fn run(self) -> ToolResult {
        if self.args.timeout_secs == Some(0) {
            return ToolResult::failed(ToolExecutionError::invalid_args(
                "timeout_secs must be at least 1; leave it out to wait until the program ends",
            ));
        }
        let slot = loop {
            match self.project.try_slot() {
                Ok(Some(slot)) => break slot,
                Ok(None) => futures_timer::Delay::new(SLOT_POLL).await,
                Err(error) => return failure(format!("Could not prepare the build: {error}")),
            }
        };
        match slot.write(&self.args.code, &self.args.dependencies) {
            Ok(()) => {}
            Err(WriteError::Invalid(why)) => {
                return ToolResult::failed(ToolExecutionError::invalid_args(why));
            }
            Err(WriteError::Io(error)) => {
                return failure(format!("Could not prepare the build: {error}"));
            }
        }
        // From the working directory, so its cargo configuration (a
        // registry mirror, vendored crates, offline builds) applies.
        let launcher = self
            .launcher
            .clone()
            .in_dir(&self.base)
            .with_env("CARGO_TARGET_DIR", self.project.target())
            .with_env("CARGO_TERM_COLOR", "never");
        // The build owns the slot: a stop ends cargo, and the slot is free
        // only once cargo and what it started are gone, so no other run
        // rewrites the package while it still builds. The program runs from
        // a copy of its own, so its slot is free while it runs.
        let project = self.project.clone();
        let launched = match rig_tools::blocking(move || Ok(build(slot, &launcher, &project))).await
        {
            Ok(Ok(launched)) => launched,
            Ok(Err(why)) => return failure(why),
            Err(error) => return failure(format!("Could not run cargo: {error}")),
        };
        let program = launched.program();
        let Some(binary) = program.to_str() else {
            return failure(format!(
                "The program's path is not UTF-8: {}",
                program.display()
            ));
        };
        let bridge = match Bridge::serve(self.caller.clone(), self.agent.clone()) {
            Ok(bridge) => bridge,
            Err(error) => return failure(format!("Could not open the tool socket: {error}")),
        };
        // `exec`, so a signal that ends the program is reported as its own.
        let program = ShellArgs {
            command: format!("exec {}", quote(binary)),
            timeout_secs: self.args.timeout_secs,
            cwd: None,
        };
        let ran = self
            .shell(
                self.launcher
                    .clone()
                    .in_dir(&self.base)
                    .with_env(SOCKET_ENV, bridge.socket()),
            )
            .run(program)
            .await;
        drop(bridge);
        drop(launched);
        match ran {
            Ok(ran) if ran.status == ExitStatus::Exited(0) => {
                ToolResult::success(ran.output.into())
            }
            Ok(ran) => failure(ran.output),
            Err(error) => failure(format!("Could not run the program: {error}")),
        }
    }

    /// The shell that starts the program as `launcher` says, its output cut
    /// and spilled as the `shell` tool's is.
    fn shell(&self, launcher: Launcher) -> Shell {
        Shell {
            workspace: Arc::new(Local),
            launcher,
            spill: self.spill.clone(),
            cut: self.cut,
            ..Shell::default()
        }
    }
}

/// Builds the program in `slot` with cargo, started as `launcher` says,
/// and returns a copy of it for one run, or why it did not build. Blocks
/// until cargo and what it started have ended; the slot is free after.
/// The warnings of a program that builds are not shown: it is run, not
/// kept.
fn build(slot: Slot, launcher: &Launcher, project: &Project) -> Result<Launched, String> {
    let manifest = slot.dir().join("Cargo.toml");
    let args = [
        OsStr::new("build"),
        OsStr::new("--quiet"),
        OsStr::new("--message-format"),
        OsStr::new("json-render-diagnostics"),
        OsStr::new("--manifest-path"),
        manifest.as_os_str(),
    ];
    let mut process = match launcher.spawn("cargo", args, Spawn::default()) {
        Ok(process) => process,
        Err(error) => return Err(format!("Could not run cargo: {error}")),
    };
    let (mut binary, mut diagnostics) = (None, String::new());
    let ended = process.run(None, |line| {
        match line {
            OutputLine::Out(json) => {
                if let Some(found) = executable(&json, slot.name()) {
                    binary = Some(found);
                }
            }
            OutputLine::Err(text) => diagnostics.push_str(&String::from_utf8_lossy(&text)),
        }
        true
    });
    let built = match (ended, binary) {
        (Ok(Ended::Exited(status) | Ended::EndedJobs(status)), Some(binary))
            if status.success() =>
        {
            Ok(binary)
        }
        (Ok(Ended::Exited(status) | Ended::EndedJobs(status)), None) if status.success() => {
            Err("cargo reported no program".to_owned())
        }
        (Ok(_), _) => Err(format!(
            "The program did not build:\n{}",
            cut(diagnostics.trim_end(), MAX_DIAGNOSTICS)
        )),
        (Err(error), _) => Err(format!("Waiting for cargo failed: {error}")),
    };
    built.and_then(|binary: PathBuf| {
        project
            .launch(&binary)
            .map_err(|error| format!("Could not copy the program to run: {error}"))
    })
}

/// The executable a line of cargo's JSON output reports for the binary
/// `name`, if it is that line.
fn executable(json: &[u8], name: &str) -> Option<PathBuf> {
    #[derive(Deserialize)]
    struct Artifact {
        reason: String,
        target: Target,
        executable: Option<PathBuf>,
    }
    #[derive(Deserialize)]
    struct Target {
        name: String,
        kind: Vec<String>,
    }
    let artifact: Artifact = serde_json::from_slice(json).ok()?;
    let ours = artifact.reason == "compiler-artifact"
        && artifact.target.name == name
        && artifact.target.kind.iter().any(|kind| kind == "bin");
    ours.then_some(artifact.executable).flatten()
}

/// `text`: its first `most` bytes and a note, when it is longer.
fn cut(text: &str, most: usize) -> String {
    let mut end = most.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    match text.get(..end) {
        Some(kept) if end < text.len() => {
            format!("{kept}\n[{} more bytes cut]", text.len() - end)
        }
        _ => text.to_owned(),
    }
}

/// `text` quoted for `sh`.
fn quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn failure(error: impl std::fmt::Display) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(error.to_string()))
}

#[cfg(test)]
mod tests;
