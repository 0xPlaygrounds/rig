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
mod build;
mod project;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::num::NonZeroUsize;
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
use rig_tools::{OutputLimit, Shell, ShellRun};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::bridge::{Bridge, SOCKET_ENV};
use crate::project::{Project, WriteError};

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
    /// Lower the byte budget for each output preview (build and execution). Excess spills when available.
    max_output_bytes: Option<NonZeroUsize>,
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
    let mut cut = output.cut();
    if let Some(bytes) = called.args.max_output_bytes {
        let limit = cut.get_or_insert(OutputLimit {
            lines: usize::MAX,
            bytes: usize::MAX,
        });
        limit.bytes = limit.bytes.min(bytes.get());
    }
    let shell = Shell {
        launcher: processes.launcher().in_dir(
            called
                .args
                .cwd
                .as_ref()
                .map_or_else(|| base.clone(), |dir| base.join(dir)),
        ),
        spill: scratch.and_then(|scratch| scratch.spill()),
        cut,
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
            let argv = argv.into_iter().map(OsString::from).collect();
            let ran = shell
                .run_program("cargo".into(), argv, stdin, timeout)
                .await;
            return outcome(ran, String::new(), 0);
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
    let diagnostics = shell.capture();
    let (launched, diagnostics) = match rig_tools::blocking(move || {
        Ok(build::compile(slot, &launcher, &project, diagnostics))
    })
    .await
    {
        Ok(Ok(launched)) => launched,
        Ok(Err(why)) => return failure(why),
        Err(error) => return failure(format!("Could not run cargo: {error}")),
    };
    let bridge = match Bridge::serve(caller, agent) {
        Ok(bridge) => bridge,
        Err(error) => return failure(format!("Could not open the tool socket: {error}")),
    };
    shell.launcher = shell.launcher.with_env(SOCKET_ENV, bridge.socket());
    let argv = args.args.into_iter().map(OsString::from).collect();
    let ran = shell
        .run_program(launched.program().into_os_string(), argv, stdin, timeout)
        .await;
    outcome(ran, diagnostics, bridge.close())
}

fn outcome(
    ran: Result<ShellRun, ToolExecutionError>,
    mut diagnostics: String,
    requests: usize,
) -> ToolResult {
    let success = match ran {
        Ok(ran) => {
            diagnostics.push_str(&ran.output);
            ran.status == ExitStatus::Exited(0)
        }
        Err(error) => {
            diagnostics.push_str(&format!("Could not run the program: {error}"));
            false
        }
    };
    if success {
        return ToolResult::success(diagnostics.into());
    }
    if requests > 0 {
        diagnostics.insert_str(
            0,
            &format!(
                "Rig tool requests attempted: {requests}. Check their effects before retrying.\n"
            ),
        );
    }
    failure(diagnostics)
}

fn failure(error: impl std::fmt::Display) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(error.to_string()))
}

#[cfg(test)]
mod tests;
