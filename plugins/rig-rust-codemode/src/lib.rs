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
mod private_dir;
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
use rig_tools::{OutputLimit, Shell};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::bridge::{Bridge, SOCKET_ENV};
use crate::private_dir::PrivateDir;
use crate::project::Project;

const RUN_RUST: &str = "run_rust";

const DESCRIPTION: &str = "Run native Rust or Cargo without a shell. Unsandboxed. Supply exactly one \
     of `cargo` (literal argv after cargo, e.g. [\"test\",\"--workspace\"] or [\"run\",\"--\",\"arg\"]) \
     or `code` (complete src/main.rs, compiled unchanged). Use `cwd` for project configuration. \
     For inline code only, `args` passes literal program arguments and `dependencies` adds \
     Cargo dependencies (relative paths start at `cwd`). Inline programs can call Rig tools with \
     `rig_host::call_tool(name, rig_host::json!({...}))`, which blocks and returns its text or a \
     `rig_host::ToolError`. With task access, `rig_host::delegate(description, prompt)` blocks \
     for a new subagent's final report. Use `rig_host::delegate_on(model, description, prompt)` \
     for a specific vendor/model. `let [a, b] = rig_host::delegate_all([(title1, prompt1), \
     (title2, prompt2)]);` runs tasks in parallel. Each result is a `Result<String, rig_host::ToolError>`. \
     For mixed tools or models, `rig_host::parallel(array, |item| ...)` preserves each result in input order. \
     `rig_host::Worker { model: Some(model), tools: Some(&[]), ..Default::default() }` can \
     `.delegate(title, prompt)` or `.report(title, prompt, &[&prior])` for declared links. \
     Workers started here cannot run code mode. Supply evidence in the prompt. \
     Empty tools retain only available messaging tools. \
     Give full instructions in each prompt, not the title. Returns build errors or the program's \
     interleaved stdout and stderr and its exit code. When a preview names a full output file, \
     inspect it with `std::fs` instead of repeating the command.";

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
    /// Cargo dependencies for inline code. Relative `path` entries resolve from `cwd`.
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
    let cwd = base.join(called.args.cwd.as_deref().unwrap_or(""));
    let shell = Shell {
        launcher: processes.launcher().in_dir(cwd),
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
    let launched;
    let mut bridge = None;
    let mut output = String::new();
    let (program, argv) = match (args.code, args.cargo) {
        (Some(code), None) => {
            (launched, output) = match project
                .compile(shell.clone(), code, args.dependencies)
                .await
            {
                Ok(built) => built,
                Err(error) => return ToolResult::failed(error),
            };
            let host = match Bridge::serve(caller, agent) {
                Ok(host) => host,
                Err(error) => {
                    return failure(format!("{output}Could not open the tool socket: {error}"));
                }
            };
            shell.launcher = shell.launcher.with_env(SOCKET_ENV, host.socket());
            bridge = Some(host);
            (launched.program().into_os_string(), args.args)
        }
        (None, Some(argv)) if !argv.is_empty() => {
            if !args.args.is_empty() || !args.dependencies.is_empty() {
                return ToolResult::failed(ToolExecutionError::invalid_args(
                    "`args` and `dependencies` only apply to `code`; use `cargo` with `--` for program arguments",
                ));
            }
            ("cargo".into(), argv)
        }
        _ => {
            return ToolResult::failed(ToolExecutionError::invalid_args(
                "supply exactly one of `code` or a nonempty `cargo` argument list",
            ));
        }
    };
    let argv = argv.into_iter().map(OsString::from).collect();
    let ran = shell.run_program(program, argv, stdin, timeout).await;
    let attempts = bridge.as_ref().map(Bridge::close);
    match ran {
        Ok(ran) => {
            output.push_str(&ran.output);
            if ran.status == ExitStatus::Exited(0) {
                return ToolResult::success(output.into());
            }
        }
        Err(error) => output.push_str(&format!("Could not run the program: {error}")),
    }
    if let Some(attempts) = attempts {
        output.insert_str(0, &attempts.failure_note());
    }
    failure(output)
}

fn failure(error: String) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(error))
}

#[cfg(test)]
mod tests;
