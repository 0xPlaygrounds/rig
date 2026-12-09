//! Rust code mode for Rig agents on Linux. [`RustCodeModePlugin`] registers
//! `run_rust`, which compiles a Rust body or `fn main()` to WebAssembly and
//! returns its printed output. Nested tool calls use the caller's Rig tools
//! and go through the usual gates. A `fn main()` returning `Err` fails the tool call.
//!
//! Enable the plugin in `settings.toml`:
//!
//! ```toml
//! [plugins]
//! enable = ["rig_rust_codemode::RustCodeModePlugin"]
//! ```

#![cfg(target_os = "linux")]

mod compile;
mod guard;
mod runtime;

use std::num::{NonZeroU16, NonZeroU32, NonZeroU64};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{io, thread};

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_tasks::{AsyncComputeTaskPool, TaskPool};
use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::Shared;
use rig_core::tool::{Scope, ToolExecutionError, ToolResult, Touches};
use rig_ecs::agent::AgentId;
use rig_ecs::harness::{CODE_MODE_TOOLS, Harness};
use rig_ecs::tasks::{Running, Wake};
use rig_ecs::tools::{AppToolsExt, ToolCalled, ToolOptions};
use rig_harness::services::RigHome;
use rig_harness::settings::AppSettingsExt;
use schemars::JsonSchema;
use serde::Deserialize;

const RUN_RUST: &str = "run_rust";

/// The optional Linux plugin that adds the `run_rust` tool.
#[derive(Default)]
pub struct RustCodeModePlugin;

impl Plugin for RustCodeModePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RigHome>();
        app.add_setting::<Limits>("rust_codemode");
        app.add_open_tool(
            RUN_RUST,
            "Run a safe Rust function body or `fn main()` without extra crates. Use `println!` \
             to return text and `call_tool(name, args_json)` to call a Rig tool and receive its \
             text result. `json_str(s)` makes a quoted JSON string. Files, clocks, networking, \
             processes, and recursive code-mode calls are not available to the guest.",
            ToolOptions {
                footprint: Some(Touches::Writes(Scope::Anything)),
            },
            on_call,
        );
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct RustArgs {
    /// A Rust function body or a `fn main()` with optional local items.
    code: String,
}

#[derive(Resource, Deserialize, Clone, Copy)]
#[serde(default, deny_unknown_fields)]
struct Limits {
    max_seconds: NonZeroU32,
    max_calls: NonZeroU32,
    max_memory_mb: NonZeroU16,
    max_fuel: NonZeroU64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_seconds: NonZeroU32::new(30).unwrap_or(NonZeroU32::MIN),
            max_calls: NonZeroU32::new(100).unwrap_or(NonZeroU32::MIN),
            max_memory_mb: NonZeroU16::new(32).unwrap_or(NonZeroU16::MIN),
            max_fuel: NonZeroU64::new(100_000_000).unwrap_or(NonZeroU64::MIN),
        }
    }
}

type Cancelled = Shared<oneshot::Receiver<()>>;

#[derive(Clone)]
struct Control {
    stopped: Arc<AtomicBool>,
    cancelled: Cancelled,
}

impl Control {
    fn new() -> (Self, StopOnDrop) {
        let (stop, cancelled) = oneshot::channel();
        let stopped = Arc::new(AtomicBool::new(false));
        (
            Self {
                stopped: stopped.clone(),
                cancelled: cancelled.shared(),
            },
            StopOnDrop {
                stopped,
                _stop: stop,
            },
        )
    }

    fn check(&self) -> Result<(), RunError> {
        if self.stopped.load(Ordering::Acquire) {
            Err(RunError::Cancelled)
        } else {
            Ok(())
        }
    }
}

struct StopOnDrop {
    stopped: Arc<AtomicBool>,
    _stop: oneshot::Sender<()>,
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        // Dropping the sender also wakes a worker waiting on a child tool.
    }
}

#[derive(Debug, thiserror::Error)]
enum RunError {
    #[error(transparent)]
    Guard(#[from] guard::CompileGuardError),
    #[error("Rust code mode could not prepare or run the compiler ({})", .0.kind())]
    Io(#[from] io::Error),
    #[error("No usable rustc found. Install a Rust toolchain (for example, via rustup).")]
    MissingCompiler,
    #[error(
        "Rust target missing. Run `rustup target add wasm32-unknown-unknown` for the selected toolchain."
    )]
    MissingTarget,
    #[error(
        "Rust compiler isolation is unavailable. Install bubblewrap and enable Linux user namespaces."
    )]
    MissingSandbox,
    #[error("Rust compilation timed out after 15 seconds (including queue time)")]
    CompileTimeout,
    #[error("Rust compilation failed:\n{0}")]
    Compiler(String),
    #[error("Compiled WebAssembly exceeds 4 MiB")]
    ArtifactSize,
    #[error("Rust code mode cancelled")]
    Cancelled,
    #[error("Rust code mode reached its runtime time limit")]
    RuntimeTimeout,
    #[error("Rust code mode exhausted its fuel budget")]
    Fuel,
    #[error("Rust code mode worker exited without a result")]
    Worker,
}

fn on_call(
    called: On<ToolCalled<RustArgs>>,
    harness: Res<Harness>,
    home: Res<RigHome>,
    limits: Res<Limits>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    let run = run(
        called.args.code.clone(),
        home.0.root().join("cache/rust-codemode/runs"),
        harness.within(called.call),
        called.agent_id.clone(),
        *limits,
    );
    commands.entity(called.call).insert(Running::answering(
        AsyncComputeTaskPool::get_or_init(TaskPool::default),
        &wake,
        run,
    ));
}

async fn run(
    code: String,
    runs: PathBuf,
    harness: Harness,
    agent: AgentId,
    limits: Limits,
) -> ToolResult {
    let (control, _stop) = Control::new();
    let (done, result) = oneshot::channel();
    let worker = thread::Builder::new()
        .name("rig-rust-codemode".into())
        .spawn(move || {
            let output = (|| {
                let source = guard::check(&code)?;
                let wasm = compile::compile(source, &runs, &control)?;
                Ok::<_, RunError>(runtime::execute(&wasm, harness, agent, limits, control))
            })();
            let _ = done.send(output);
        });
    if let Err(error) = worker {
        return failure(RunError::Io(error));
    }
    match result.await {
        Ok(Ok(output)) => output,
        Ok(Err(error)) => failure(error),
        Err(_) => failure(RunError::Worker),
    }
}

fn failure(error: impl std::fmt::Display) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(error.to_string()))
}

#[cfg(test)]
mod tests;
