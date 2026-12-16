//! The `cargo` tool for ordinary projects and persistent home utilities.
//! Only home binaries run with a connection to the agent's gated tools.
//! Both modes run native code without a sandbox.
//!
//! ```toml
//! [plugins]
//! enable = ["rig_rust_codemode::RustCodeModePlugin"]
//! ```

#![cfg(unix)]

mod bridge;
mod private_dir;
mod project;

#[cfg(feature = "tui")]
mod looks;

use std::ffi::OsString;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_tasks::{AsyncComputeTaskPool, TaskPool};
use rig_core::message::ToolResultContent;
use rig_core::tool::{ExitStatus, Scope, ToolExecutionError, ToolOutput, ToolResult, Touches};
use rig_ecs::agent::AgentId;
use rig_ecs::caller::AgentCaller;
use rig_ecs::tasks::{Running, Wake};
use rig_ecs::tools::{AppToolsExt, CallerOnly, ToolCalled, ToolDef, ToolOptions};
use rig_harness::prelude::{AppPerCallExt, AppSettingsExt, CallOutput};
use rig_harness::prelude::{Processes, ProjectRoot, RigHome, Scratch, ShellOutput, WorkDir};
use rig_tools::{OutputLimit, Shell};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::bridge::{Bridge, SOCKET_ENV};
use crate::private_dir::PrivateDir;
use crate::project::Project;

const CARGO: &str = "cargo";

const DESCRIPTION: &str = "Run native Cargo, unsandboxed. Default project=current uses cwd. \
    For persistent utilities use project=home with the subcommand first. Discover or initialize \
    with [\"metadata\",\"--no-deps\",\"--format-version\",\"1\"]. Inspect README.md and existing \
    targets before creating another. Use read/write/edit on src/bin/NAME.rs. Parameterize and \
    reuse across sessions. [\"run\",\"-q\",\"--bin\",\"NAME\",\"--\",\"ARG\"] builds at home and \
    runs in caller cwd. Only home runs receive rig_host for gated call_tool, delegate, \
    delegate_all and Worker::report. Give joined workers self-contained briefs; they cannot \
    run program tools. Check effects before retrying.";

#[derive(Resource, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Settings {
    file_services: bool,
}

/// The plugin that adds the `cargo` tool.
#[derive(Default)]
pub struct RustCodeModePlugin;

impl Plugin for RustCodeModePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RigHome>()
            .init_resource::<ProjectRoot>()
            .init_resource::<Processes>()
            .init_resource::<ShellOutput>()
            .add_setting::<Settings>("rust_codemode");
        let mut description = DESCRIPTION.to_owned();
        if app.world().resource::<Settings>().file_services {
            register_services(app);
            description.push_str(" File operations are host services, not direct tools. Use project=home for the files CLI: run -q --bin files -- read PATH, image PATH, write PATH (stdin), or edit PATH (stdin JSON pairs). Paths resolve from the agent directory. Never bypass a refusal.");
        }
        let root = app.world().resource::<RigHome>().0.root().join("rust");
        let description = format!("{description} Home workspace: {}", root.display());
        app.add_program_tool(
            CARGO,
            &description,
            ToolOptions {
                footprint: Some(Touches::Writes(Scope::Anything)),
            },
            on_call,
        );
        #[cfg(feature = "tui")]
        looks::add(app);
    }
}

fn register_services(app: &mut App) {
    // Keep existing registrations and their gates. Supply the same workspace
    // operations when the model-facing file plugins are disabled.
    let world = app.world_mut();
    let mut defs = world.query::<&ToolDef>();
    let registered: Vec<_> = defs.iter(world).map(|d| d.0.name.to_string()).collect();
    if !registered.iter().any(|n| n == "read") {
        app.add_tool_per_call(rig_tools::Read::default(), ToolOptions::default());
    }
    if !registered.iter().any(|n| n == "write") {
        app.add_tool_per_call(rig_tools::Write::default(), ToolOptions::default());
    }
    if !registered.iter().any(|n| n == "edit") {
        app.add_tool_per_call(rig_tools::Edit::default(), ToolOptions::default());
    }
    let world = app.world_mut();
    let tools: Vec<_> = world
        .query::<(Entity, &ToolDef)>()
        .iter(world)
        .filter_map(|(entity, d)| {
            matches!(d.0.name.as_str(), "read" | "write" | "edit").then_some(entity)
        })
        .collect();
    for entity in tools {
        world.entity_mut(entity).insert(CallerOnly);
    }
}

#[derive(Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Location {
    #[default]
    Current,
    Home,
}

#[derive(Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct CargoArgs {
    #[serde(default)]
    project: Location,
    /// Literal Cargo arguments. Put program arguments after `--`.
    #[schemars(length(min = 1))]
    args: Vec<String>,
    /// Standard input for the command or home executable.
    stdin: Option<String>,
    /// Runtime directory relative to the agent. Home builds always run in the home workspace.
    cwd: Option<String>,
    /// Lower the byte budget for each output preview.
    max_output_bytes: Option<NonZeroUsize>,
    /// Limit the whole command including compilation.
    timeout_secs: Option<u64>,
}

fn on_call(
    called: On<ToolCalled<CargoArgs>>,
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
    let (progress, live) = CallOutput::new(&wake);
    let mut launcher = processes.launcher().in_dir(cwd).without_env([SOCKET_ENV]);
    launcher.env.retain(|(name, _)| name != SOCKET_ENV);
    let shell = Shell {
        launcher,
        live: Some(live),
        spill: scratch.and_then(|scratch| scratch.spill()),
        cut,
        ..Shell::default()
    };
    commands.entity(called.call).insert(progress);
    commands.entity(called.call).insert(Running::answering(
        AsyncComputeTaskPool::get_or_init(TaskPool::default),
        &wake,
        run(
            called.args.clone(),
            home.0.root().to_owned(),
            shell,
            caller.within(called.call),
            called.agent_id.clone(),
        ),
    ));
}

enum HomeCommand {
    Cargo(Vec<String>),
    Run {
        name: String,
        flags: Vec<String>,
        args: Vec<String>,
    },
}

fn home_command(mut argv: Vec<String>) -> Result<HomeCommand, &'static str> {
    let Some(command) = argv.first() else {
        return Err("expected Cargo arguments");
    };
    let flags = argv.iter().take_while(|arg| arg.as_str() != "--");
    if command.starts_with(['-', '+'])
        || flags.clone().any(|arg| {
            [
                "--manifest-path",
                "--directory",
                "-C",
                "--target-dir",
                "--config",
            ]
            .iter()
            .any(|key| arg.starts_with(key))
        })
    {
        return Err(
            "home requires a subcommand first and selects its own manifest, configuration and directories",
        );
    }
    if !matches!(command.as_str(), "run" | "r") {
        return Ok(HomeCommand::Cargo(argv));
    }
    let split = flags.count();
    let args = argv.drain(split..).skip(1).collect();
    let mut name = None;
    let mut flags = argv.iter().skip(1);
    while let Some(flag) = flags.next() {
        let option = flag.split_once('=').map_or(flag.as_str(), |(key, _)| key);
        if matches!(
            option,
            "--message-format"
                | "--lib"
                | "--test"
                | "--tests"
                | "--example"
                | "--examples"
                | "--bench"
                | "--benches"
                | "--all-targets"
                | "--bins"
                | "--workspace"
                | "--all"
        ) {
            return Err("home run builds one binary with Cargo JSON diagnostics");
        }
        let bin = if flag == "--bin" {
            flags.next().map(String::as_str)
        } else {
            flag.strip_prefix("--bin=")
        };
        if let Some(bin) = bin
            && name.replace(bin.to_owned()).is_some()
        {
            return Err("specify only one --bin");
        }
    }
    let Some(name) = name else {
        return Err("use run --bin NAME -- ARGS for a home utility");
    };
    let flags = ["build", "--message-format=json-render-diagnostics"]
        .map(String::from)
        .into_iter()
        .chain(argv.into_iter().skip(1))
        .collect();
    Ok(HomeCommand::Run { name, flags, args })
}

/// Builds the program and runs it. Dropping the future, as a stop
/// does, stops whichever of the two runs, with its process group.
async fn run(
    args: CargoArgs,
    home: PathBuf,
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
    let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
    let lease;
    let (program, argv) = match args.project {
        Location::Current if args.args.is_empty() => return invalid("expected Cargo arguments"),
        Location::Current => (OsString::from(CARGO), args.args),
        Location::Home => {
            let home_call = match home_command(args.args) {
                Ok(call) => call,
                Err(why) => return invalid(why),
            };
            let root = home.join("rust");
            lease = match project::acquire(&root, deadline).await {
                Ok(file) => file,
                Err(error) => {
                    return failure(format!("Cannot prepare {}: {error}", root.display()));
                }
            };
            let mut build = shell.clone();
            build.launcher = build
                .launcher
                .with_env("CARGO_TARGET_DIR", root.join("target"))
                .in_dir(root);
            match home_call {
                HomeCommand::Run { name, flags, args } => {
                    if let Some(live) = &shell.live {
                        live.line(&format!("Building {name}\n"));
                    }
                    let project = Project::new(home.join("cache/rust-codemode"));
                    (launched, output) = match project
                        .compile(build, name.clone(), flags, deadline, lease)
                        .await
                    {
                        Ok(built) => built,
                        Err(error) => return ToolResult::failed(error),
                    };
                    let host = match Bridge::serve(caller, agent) {
                        Ok(host) => host,
                        Err(error) => {
                            return failure(format!(
                                "{output}Could not open the tool socket: {error}"
                            ));
                        }
                    };
                    shell.launcher = shell.launcher.with_env(SOCKET_ENV, host.socket());
                    bridge = Some(host);
                    if let Some(live) = &shell.live {
                        live.line(&format!("Running {name}\n"));
                    }
                    (launched.program().into_os_string(), args)
                }
                HomeCommand::Cargo(argv) => {
                    shell = build;
                    (OsString::from(CARGO), argv)
                }
            }
        }
    };
    let timeout = deadline.map(|when| when.saturating_duration_since(Instant::now()));
    if timeout == Some(Duration::ZERO) {
        return failure(format!("{output}Cargo timed out before execution"));
    }
    let argv = argv.into_iter().map(OsString::from).collect();
    let ran = shell.run_program(program, argv, stdin, timeout).await;
    let attempts = bridge.as_ref().map(Bridge::close);
    match ran {
        Ok(ran) => {
            output.push_str(&ran.output);
            if ran.status == ExitStatus::Exited(0) {
                if let Some(image) = bridge.as_ref().and_then(Bridge::take_image) {
                    return match ToolOutput::content(vec![ToolResultContent::text(output), image]) {
                        Ok(blocks) => ToolResult::success(blocks),
                        Err(error) => ToolResult::failed(error),
                    };
                }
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

fn invalid(message: &str) -> ToolResult {
    ToolResult::failed(ToolExecutionError::invalid_args(message.to_owned()))
}

fn failure(error: String) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(error))
}

#[cfg(test)]
mod tests;
