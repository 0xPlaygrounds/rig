//! JavaScript code mode for rig-ecs agents in the browser. [`JsCodeModePlugin`]
//! adds the `run_js` tool: the model writes one async JavaScript program
//! that calls its own tools as `await tools.<name>(args)`, fans them out
//! with `Promise.all`, and returns a value, which is the tool's output with
//! what it logged.
//!
//! In a browser build (`wasm32`) each run gets a fresh opaque-origin
//! `<iframe sandbox="allow-scripts">` whose Content-Security-Policy allows
//! no network, and a dedicated Worker inside it that runs the program
//! ([`worker_bootstrap.js`](WORKER_BOOTSTRAP)). The program cannot reach
//! the page, its storage or the network; its only way out is the message
//! protocol ([`protocol`]), and the host checks every message and enforces
//! every limit ([`bridge::Limits`]) in Rust: the code's size, the number of
//! tool calls in all and at once, message and output sizes, and a wall
//! clock timeout after which the iframe and its worker are removed. Tool
//! calls go through the kernel's [`Harness`] as
//! tool call effects of the `run_js` call: gated, recorded, and ended with
//! it. A worker has no memory limit, and the page's own CSP applies to the
//! iframe too, so it must allow inline scripts, `eval` and `blob:` workers.
//! Elsewhere `run_js` answers that it needs a browser, unless the app
//! inserts a [`WorkerSpawner`] of its own.
//!
//! ```no_run
//! use rig_ecs::prelude::*;
//! use rig_js::JsCodeModePlugin;
//!
//! let mut app = App::new();
//! app.add_plugins((AgentPlugin, JsCodeModePlugin::default()));
//! ```

pub mod bridge;
#[cfg(target_arch = "wasm32")]
mod browser;
pub mod protocol;

use std::sync::Arc;
use std::time::Duration;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_tasks::{AsyncComputeTaskPool, TaskPool};
use futures::channel::oneshot;
use rig_core::tool::{Scope, ToolResult, Touches};
use rig_core::wasm_compat::{WasmBoxedFuture, WasmCompatSend};
use rig_ecs::agent::{AgentId, ToolAccess};
use rig_ecs::harness::{CODE_MODE_TOOLS, Harness};
use rig_ecs::stage::Settled;
use rig_ecs::tasks::{Running, Wake};
use rig_ecs::tools::{AppToolsExt, ToolCalled, ToolDef, ToolOptions};
use schemars::JsonSchema;
use serde::Deserialize;

use bridge::{Bridge, Limits};

/// The tool that runs a program.
pub const RUN_JS: &str = "run_js";

/// The script a run's worker starts with: the `tools` proxy, captured
/// `console` and the protocol's worker side.
pub const WORKER_BOOTSTRAP: &str = include_str!("worker_bootstrap.js");

/// What the model reads of `run_js`.
const DESCRIPTION: &str = "Run a JavaScript program and return its value (a string as it is, \
    anything else as JSON) with what it logged. It suits tool calls tied together by logic: a \
    loop until a check passes, a branch on what a tool returned, many calls gathered into one \
    result; one tool call is simpler called directly.\n\n\
    The program is the body of an async function: use await, and return the result. Each of \
    your tools is `tools.<name>(args)`, args an object of its arguments; it returns a promise \
    of the tool's text output and rejects when the tool fails. Calls run at the same time \
    with Promise.all. console.log is captured. There is no network, DOM, storage or module \
    loading.\n\n\
    Read three files and gather their first lines:\n\
    const paths = [\"a/lib.rs\", \"b/lib.rs\", \"c/lib.rs\"];\n\
    const texts = await Promise.all(paths.map((path) => tools.read({ path, limit: 1 })));\n\
    return texts.join(\"\\n\");";

/// Adds the `run_js` tool, whose programs run within `limits`.
#[derive(Clone, Debug, Default)]
pub struct JsCodeModePlugin {
    /// The bounds each program runs within.
    pub limits: Limits,
}

impl Plugin for JsCodeModePlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(JsLimits(self.limits))
            .init_resource::<WorkerSpawner>()
            .add_open_tool(
                RUN_JS,
                DESCRIPTION,
                ToolOptions {
                    footprint: Some(Touches::Writes(Scope::Anything)),
                },
                on_run_js,
            )
            .add_observer(end_run);
    }
}

/// The [`Limits`] [`JsCodeModePlugin`] was given.
#[derive(Resource, Clone, Copy, Debug)]
struct JsLimits(Limits);

/// A worker that runs one program: the host's end of its message channel.
/// Dropping it kills the worker, as [`terminate`](Self::terminate) does.
pub trait JsWorker: WasmCompatSend {
    /// Sends `message`, one [`protocol::HostToWorker`] as JSON, to the
    /// worker; an error when it is gone.
    fn post(&mut self, message: String) -> Result<(), WorkerError>;

    /// The worker's next message, [`protocol::WorkerToHost`] as JSON, or
    /// `None` once it is gone. Dropping the future before it resolves
    /// loses no message.
    fn next(&mut self) -> WasmBoxedFuture<'_, Option<String>>;

    /// A future that resolves after `duration`, on the platform's clock,
    /// and clears its timer when dropped; an error when no timer was set.
    fn sleep(&self, duration: Duration) -> Result<WasmBoxedFuture<'static, ()>, WorkerError>;

    /// Kills the worker and everything it started. Later calls do nothing.
    fn terminate(&mut self);
}

/// Starts a [`JsWorker`] for each run.
pub trait SpawnWorker: Send + Sync + 'static {
    /// A new worker for a run within `limits`, which says it is ready once
    /// it started.
    fn spawn(&self, limits: &Limits) -> Result<Box<dyn JsWorker>, WorkerError>;
}

/// Why a worker did not start or took no message.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum WorkerError {
    /// This build has no browser to start a worker in.
    #[error("run_js needs a browser: this build has no JavaScript worker")]
    Unsupported,
    /// The browser refused to start it, for this reason.
    #[error("the JavaScript worker did not start: {0}")]
    Start(String),
    /// It was killed or went away.
    #[error("the JavaScript worker is gone")]
    Gone,
}

/// What starts `run_js`'s workers: in a browser build, a sandboxed iframe
/// with a worker in it per run; elsewhere none, so `run_js` answers
/// [`WorkerError::Unsupported`]. An app inserts its own, such as a test's
/// scripted worker.
#[derive(Resource, Clone)]
pub struct WorkerSpawner(Arc<dyn SpawnWorker>);

impl WorkerSpawner {
    /// Starts workers with `spawner`.
    pub fn new(spawner: impl SpawnWorker) -> Self {
        Self(Arc::new(spawner))
    }

    fn spawn(&self, limits: &Limits) -> Result<Box<dyn JsWorker>, WorkerError> {
        self.0.spawn(limits)
    }
}

impl Default for WorkerSpawner {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        let spawner = browser::SandboxedWorkers;
        #[cfg(not(target_arch = "wasm32"))]
        let spawner = NoWorkers;
        Self::new(spawner)
    }
}

/// No workers: a build without a browser.
#[cfg(not(target_arch = "wasm32"))]
struct NoWorkers;

#[cfg(not(target_arch = "wasm32"))]
impl SpawnWorker for NoWorkers {
    fn spawn(&self, _: &Limits) -> Result<Box<dyn JsWorker>, WorkerError> {
        Err(WorkerError::Unsupported)
    }
}

/// The arguments of a `run_js` call.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct JsArgs {
    /// The program: the body of an async function. Its return value is the
    /// result.
    code: String,
}

/// On a `run_js` call while its program runs: dropped with the call's
/// entity or once the call settled, which ends the run, on every target.
#[derive(Component)]
struct JsRun {
    _stop: oneshot::Sender<()>,
}

/// Ends a settled call's run: a settled call can stay for its siblings, and
/// its worker must not.
fn end_run(settled: On<Add<Settled>>, runs: Query<(), With<JsRun>>, mut commands: Commands) {
    if runs.contains(settled.entity) {
        commands.entity(settled.entity).try_remove::<JsRun>();
    }
}

/// Starts a `run_js` call's program as the call's [`Running`] task; its
/// result becomes the call's outcome. The program may call the calling
/// agent's tools but the code modes ([`CODE_MODE_TOOLS`]).
fn on_run_js(
    called: On<ToolCalled<JsArgs>>,
    harness: Res<Harness>,
    limits: Res<JsLimits>,
    spawner: Res<WorkerSpawner>,
    wake: Res<Wake>,
    tools: Query<&ToolDef>,
    access: Query<&ToolAccess>,
    mut commands: Commands,
) {
    let access = access.get(called.agent).ok();
    let mut names: Vec<String> = tools
        .iter()
        .map(|tool| tool.0.name.as_str().to_owned())
        .filter(|name| {
            !CODE_MODE_TOOLS.contains(&name.as_str())
                && access.is_none_or(|access| access.allows(name))
        })
        .collect();
    names.sort_unstable();
    names.dedup();
    let (stop, stopped) = oneshot::channel();
    let program = run(
        spawner.clone(),
        limits.0.max_output_bytes,
        Bridge::new(limits.0, called.args.code.clone(), names),
        harness.within(called.call),
        called.agent_id.clone(),
        stopped,
    );
    let pool = AsyncComputeTaskPool::get_or_init(TaskPool::default);
    commands.entity(called.call).insert((
        Running::answering(pool, &wake, program),
        JsRun { _stop: stop },
    ));
}

/// Starts a worker and runs the program `bridge` holds on it, unless its
/// call ended first.
async fn run(
    spawner: WorkerSpawner,
    max_output_bytes: usize,
    bridge: Result<Bridge, bridge::CodeTooLarge>,
    harness: Harness,
    agent: AgentId,
    mut stopped: oneshot::Receiver<()>,
) -> ToolResult {
    let bridge = match bridge {
        Ok(bridge) => bridge,
        Err(too_large) => {
            return bridge::failure_within(
                &format!("The program did not run: {too_large}."),
                max_output_bytes,
            );
        }
    };
    if stopped.try_recv().is_err() {
        return bridge.result(&bridge::Ended::Cancelled);
    }
    match spawner.spawn(bridge.limits()) {
        Ok(worker) => bridge::drive(worker, bridge, harness, agent, stopped).await,
        Err(error) => bridge::failure_within(
            &format!("The program did not run: {error}."),
            max_output_bytes,
        ),
    }
}

#[cfg(test)]
mod tests;
