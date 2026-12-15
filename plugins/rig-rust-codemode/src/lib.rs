//! Rust code mode for Rig agents. [`RustCodeModePlugin`] registers
//! `run_rust`, which runs native Rust programs or Cargo commands. Neither
//! mode is sandboxed. Inline programs can call the agent's Rig tools through
//! `rig_host::call_tool`, subject to the usual gates.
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
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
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
use rig_tools::Shell;
use rig_tools::process::{Ended, Launcher, OutputLine, Spawn};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::bridge::{Bridge, SOCKET_ENV};
use crate::project::{Launched, Project, Slot, WriteError};

const RUN_RUST: &str = "run_rust";

const DESCRIPTION: &str = "Run native Rust or Cargo without a shell. Unsandboxed. Supply exactly one \
     of `cargo` (literal argv after cargo, e.g. [\"test\",\"--workspace\"] or [\"run\",\"--\",\"arg\"]) \
     or `code` (complete src/main.rs, compiled unchanged). Use `cwd` for project configuration. \
     For inline code only, `args` passes literal program arguments and `dependencies` adds \
     Cargo dependencies. Inline programs can call Rig tools with \
     `rig_host::call_tool(name, rig_host::json!({...}))`, which blocks and returns its text or a \
     `rig_host::ToolError`. With task access, `rig_host::delegate(description, prompt)` blocks \
     for a new subagent's final report. Use `rig_host::delegate_on(model, description, prompt)` \
     for a specific vendor/model. `let [a, b] = rig_host::delegate_all([(title1, prompt1), \
     (title2, prompt2)]);` runs tasks in parallel. Each result is a `Result<String, rig_host::ToolError>`. \
     Give full instructions in each prompt, not the title. Returns build errors or the program's \
     interleaved stdout and stderr and its exit code.";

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
    /// Complete Rust source for `src/main.rs`, including the entry point.
    code: Option<String>,
    /// Cargo arguments including the subcommand, instead of `code`. Pass program arguments after `--`.
    cargo: Option<Vec<String>>,
    /// Arguments for the compiled inline program only.
    #[serde(default)]
    args: Vec<String>,
    /// Text to send to the inline executable or Cargo command on standard input.
    stdin: Option<String>,
    /// Working directory relative to the agent's directory. Defaults to that directory.
    cwd: Option<String>,
    /// Crates.io dependencies, as in Cargo.toml's `[dependencies]`: a crate
    /// name to a version (`"1"`) or a table (`{"version": "1", "features":
    /// ["full"]}`).
    #[serde(default)]
    dependencies: BTreeMap<String, Value>,
    /// Timeout for the Cargo command or the inline executable (excluding its build).
    timeout_secs: Option<u64>,
}

fn on_call(
    called: On<ToolCalled<RustArgs>>,
    caller: Res<AgentCaller>,
    (home, root, processes, output, scratch): (
        Res<RigHome>,
        Res<ProjectRoot>,
        Res<Processes>,
        Res<ShellOutput>,
        Option<Res<Scratch>>,
    ),
    dirs: Query<&WorkDir>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    let base = dirs.get(called.agent).map_or(&root.0, |dir| &dir.0);
    let shell = Shell {
        launcher: processes.launcher().in_dir(
            called
                .args
                .cwd
                .as_ref()
                .map_or_else(|| base.clone(), |dir| base.join(dir)),
        ),
        spill: scratch.and_then(|scratch| scratch.spill()),
        cut: output.cut(),
        ..Shell::default()
    };
    let project = Project::new(home.0.root().join("cache/rust-codemode"));
    commands.entity(called.call).insert(Running::answering(
        AsyncComputeTaskPool::get_or_init(TaskPool::default),
        &wake,
        run(
            called.args.clone(),
            project,
            shell,
            caller.within(called.call),
            called.agent_id.clone(),
        ),
    ));
}

/// Builds the program and runs it. Dropping the future, as a stop
/// does, stops whichever of the two runs, with its process group.
async fn run(
    args: RustArgs,
    project: Project,
    mut shell: Shell,
    caller: AgentCaller,
    agent: AgentId,
) -> ToolResult {
    if args.timeout_secs == Some(0) {
        return ToolResult::failed(ToolExecutionError::invalid_args(
            "timeout_secs must be at least 1; leave it out to wait until the program ends",
        ));
    }
    let timeout = args.timeout_secs.map(Duration::from_secs);
    let stdin = args.stdin.map(String::into_bytes);
    let code = match (args.code, args.cargo) {
        (Some(code), None) => code,
        (None, Some(argv)) if !argv.is_empty() => {
            if !args.args.is_empty() || !args.dependencies.is_empty() {
                return ToolResult::failed(ToolExecutionError::invalid_args(
                    "`args` and `dependencies` only apply to `code`; use `cargo` with `--` for program arguments",
                ));
            }
            return execute(shell, "cargo".into(), argv, stdin, timeout).await;
        }
        _ => {
            return ToolResult::failed(ToolExecutionError::invalid_args(
                "supply exactly one of `code` or a nonempty `cargo` argument list",
            ));
        }
    };
    let slot = loop {
        match project.try_slot() {
            Ok(Some(slot)) => break slot,
            Ok(None) => futures_timer::Delay::new(SLOT_POLL).await,
            Err(error) => return failure(format!("Could not prepare the build: {error}")),
        }
    };
    match slot.write(&code, &args.dependencies) {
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
    let launcher = shell
        .launcher
        .clone()
        .with_env("CARGO_TARGET_DIR", project.target())
        .with_env("CARGO_TERM_COLOR", "never");
    // The build owns the slot: a stop ends cargo, and the slot is free
    // only once cargo and what it started are gone, so no other run
    // rewrites the package while it still builds. The program runs from
    // a copy of its own, so its slot is free while it runs.
    let launched = match rig_tools::blocking(move || Ok(build(slot, &launcher, &project))).await {
        Ok(Ok(launched)) => launched,
        Ok(Err(why)) => return failure(why),
        Err(error) => return failure(format!("Could not run cargo: {error}")),
    };
    let bridge = match Bridge::serve(caller, agent) {
        Ok(bridge) => bridge,
        Err(error) => return failure(format!("Could not open the tool socket: {error}")),
    };
    shell.launcher = shell.launcher.with_env(SOCKET_ENV, bridge.socket());
    execute(
        shell,
        launched.program().into_os_string(),
        args.args,
        stdin,
        timeout,
    )
    .await
}

async fn execute(
    shell: Shell,
    program: OsString,
    args: Vec<String>,
    stdin: Option<Vec<u8>>,
    timeout: Option<Duration>,
) -> ToolResult {
    let args = args.into_iter().map(OsString::from).collect();
    let ran = shell.run_program(program, args, stdin, timeout).await;
    match ran {
        Ok(ran) if ran.status == ExitStatus::Exited(0) => ToolResult::success(ran.output.into()),
        Ok(ran) => failure(ran.output),
        Err(error) => failure(format!("Could not run the program: {error}")),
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
    let mut process = launcher
        .spawn("cargo", args, Spawn::default())
        .map_err(|error| format!("Could not run cargo: {error}"))?;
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
    let ended = ended.map_err(|error| format!("Waiting for cargo failed: {error}"))?;
    if !matches!(ended, Ended::Exited(status) | Ended::EndedJobs(status) if status.success()) {
        return Err(format!(
            "The program did not build:\n{}",
            cut(diagnostics.trim_end(), MAX_DIAGNOSTICS)
        ));
    }
    let binary = binary.ok_or_else(|| "cargo reported no program".to_owned())?;
    project
        .launch(&binary)
        .map_err(|error| format!("Could not copy the program to run: {error}"))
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
    let end = text.floor_char_boundary(most);
    match text.get(..end) {
        Some(kept) if end < text.len() => {
            format!("{kept}\n[{} more bytes cut]", text.len() - end)
        }
        _ => text.to_owned(),
    }
}

fn failure(error: impl std::fmt::Display) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(error.to_string()))
}

#[cfg(test)]
mod tests;
