//! JavaScript code mode for rig-ecs agents in the browser. [`JsCodeModePlugin`]
//! adds the `run_js` tool: the model writes one async JavaScript program
//! that calls its own tools as `await tools.<name>(args)`, fans them out
//! with `Promise.all`, and returns a value, which is the tool's output with
//! what it logged.
//!
//! In a browser build (`wasm32`), each run gets a fresh opaque-origin
//! `<iframe sandbox="allow-scripts">` whose own Content-Security-Policy allows
//! no network, and a dedicated Worker inside it that runs the program
//! ([`WORKER_BOOTSTRAP`]). The program cannot reach the page, its storage, or
//! the network; its only way out is the message protocol ([`protocol`]), and
//! the host checks every message and enforces every limit ([`bridge::Limits`])
//! in Rust: the code's size, the number of tool calls in all and at once,
//! message and output sizes, and a wall-clock timeout after which the iframe
//! and its worker are removed. Tool calls go through the kernel's [`AgentCaller`]
//! as tool call effects of the `run_js` call: gated, recorded, and ended with
//! it.
//!
//! Choose how the sandbox iframe is loaded:
//! - `JsCodeModePlugin::sandbox_url` (browser / `wasm32`, recommended): serves
//!   [`SANDBOX_HTML`] at a URL (for example `./sandbox.html` or a dedicated
//!   sandbox origin). A navigated URL iframe enforces its own CSP instead of
//!   inheriting the host page's CSP, so the host page stays strict (no
//!   `'unsafe-inline'`, `'unsafe-eval'`, or `blob:` on the host page).
//! - `JsCodeModePlugin::srcdoc` (browser / `wasm32`): embeds [`SANDBOX_HTML`]
//!   inline with zero extra hosted files. A `srcdoc` iframe inherits the host
//!   page's CSP, so the host page must allow inline scripts, `eval`, and
//!   `blob:` workers.
//! - [`JsCodeModePlugin::with_spawner`]: supplies an explicit [`WorkerSpawner`]
//!   for custom runtimes or native tests. There is no default spawner on native
//!   targets, so native builds never advertise a non-functional `run_js` tool.
//!
//! ```no_run
//! # #[cfg(target_arch = "wasm32")]
//! # {
//! use rig_ecs::prelude::*;
//! use rig_js_codemode::JsCodeModePlugin;
//!
//! let mut app = App::new();
//! app.add_plugins((AgentPlugin, JsCodeModePlugin::sandbox_url("./sandbox.html")));
//! # }
//! ```

pub mod bridge;
#[cfg(target_arch = "wasm32")]
mod browser;
pub mod protocol;

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_tasks::{AsyncComputeTaskPool, TaskPool};
use futures::channel::oneshot;
use rig_core::tool::{Scope, ToolResult, Touches};
use rig_core::wasm_compat::{WasmBoxedFuture, WasmCompatSend};
use rig_ecs::agent::{AgentId, ToolAccess};
use rig_ecs::caller::AgentCaller;
use rig_ecs::stage::Settled;
use rig_ecs::tasks::{Running, Wake};
use rig_ecs::tools::{AppToolsExt, HostsProgram, ToolCalled, ToolDef, ToolOptions};
use schemars::JsonSchema;
use serde::Deserialize;

use bridge::{Bridge, Limits};

/// The tool that runs a program.
pub const RUN_JS: &str = "run_js";

/// The script a run's worker starts with: the `tools` proxy, captured
/// `console` and the protocol's worker side.
pub const WORKER_BOOTSTRAP: &str = include_str!("worker_bootstrap.js");

/// The Content-Security-Policy applied inside the sandbox iframe: allows only
/// the relay script, `AsyncFunction` compilation (`'unsafe-eval'`), and `blob:`
/// workers, with all network access blocked.
pub const SANDBOX_CSP: &str = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; \
    worker-src blob:; connect-src 'none'";

/// The relay script hosted inside the sandbox iframe.
pub const SANDBOX_RELAY: &str = include_str!("sandbox_relay.js");

/// Self-contained HTML document for the sandbox iframe.
///
/// Serve this verbatim at the URL passed to `JsCodeModePlugin::sandbox_url`
/// (or `WorkerSpawner::sandbox_url`) on `wasm32`. That URL is part of the
/// trusted computing base: it must be an operator-controlled endpoint that
/// serves this document verbatim without untrusted redirects, and should send
/// `Content-Security-Policy: frame-ancestors 'self'` (or the host origin).
/// Because the iframe is loaded with `sandbox="allow-scripts"` (no
/// `allow-same-origin`), its origin is opaque (`window.origin === "null"`) and
/// its embedded `<meta>` CSP is independent of the host page's CSP. The relay
/// refuses to boot if framed without an opaque origin.
pub const SANDBOX_HTML: &str = concat!(
    "<!doctype html><meta charset=\"utf-8\">",
    "<meta http-equiv=\"Content-Security-Policy\" content=\"",
    "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; ",
    "worker-src blob:; connect-src 'none'",
    "\"><script>",
    include_str!("sandbox_relay.js"),
    "</script>",
);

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

/// Adds the `run_js` tool backed by a configured [`WorkerSpawner`] and [`Limits`].
#[derive(Clone)]
pub struct JsCodeModePlugin {
    limits: Limits,
    spawner: WorkerSpawner,
}

impl fmt::Debug for JsCodeModePlugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsCodeModePlugin")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl JsCodeModePlugin {
    /// Creates the plugin with an explicit [`WorkerSpawner`], for custom
    /// runtimes or native tests.
    pub fn with_spawner(spawner: WorkerSpawner) -> Self {
        Self {
            limits: Limits::default(),
            spawner,
        }
    }

    /// Creates the browser plugin loading [`SANDBOX_HTML`] from `url` inside a
    /// `<iframe sandbox="allow-scripts" src="...">`.
    ///
    /// Prefer this over [`Self::srcdoc`] whenever the host page enforces a
    /// strict Content-Security-Policy without `'unsafe-inline'`,
    /// `'unsafe-eval'`, or `blob:`. `url` is trusted deployment configuration:
    /// the host transfers the execution `MessagePort` to the loaded document
    /// without authenticating its body, so `url` must point to an
    /// operator-controlled endpoint serving [`SANDBOX_HTML`] verbatim without
    /// untrusted redirects.
    #[cfg(target_arch = "wasm32")]
    pub fn sandbox_url(url: impl Into<String>) -> Self {
        Self::with_spawner(WorkerSpawner::sandbox_url(url))
    }

    /// Creates the browser plugin embedding [`SANDBOX_HTML`] via `srcdoc`.
    ///
    /// Because a `srcdoc` iframe inherits the host page's CSP, the host page
    /// must allow inline scripts, `eval`, and `blob:` workers. Prefer
    /// [`Self::sandbox_url`] when the host page keeps a strict CSP.
    #[cfg(target_arch = "wasm32")]
    pub fn srcdoc() -> Self {
        Self::with_spawner(WorkerSpawner::srcdoc())
    }

    /// Overrides the [`Limits`] each program runs within.
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// The [`Limits`] each program runs within.
    pub fn limits(&self) -> Limits {
        self.limits
    }
}

impl Plugin for JsCodeModePlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(JsLimits(self.limits))
            .insert_resource(self.spawner.clone())
            .add_program_tool(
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
    /// The browser or runtime refused to start it, for this reason.
    #[error("the JavaScript worker did not start: {0}")]
    Start(String),
    /// It was killed or went away.
    #[error("the JavaScript worker is gone")]
    Gone,
}

/// What starts `run_js`'s workers: a browser sandboxed iframe spawner on
/// `wasm32` (`WorkerSpawner::sandbox_url` or `WorkerSpawner::srcdoc`), or a
/// caller-supplied [`SpawnWorker`] (for example, a scripted worker in native
/// tests).
#[derive(Resource, Clone)]
pub struct WorkerSpawner(Arc<dyn SpawnWorker>);

impl WorkerSpawner {
    /// Starts workers with `spawner`.
    pub fn new(spawner: impl SpawnWorker) -> Self {
        Self(Arc::new(spawner))
    }

    /// Starts browser workers inside `<iframe sandbox="allow-scripts" src="url">`
    /// serving [`SANDBOX_HTML`].
    #[cfg(target_arch = "wasm32")]
    pub fn sandbox_url(url: impl Into<String>) -> Self {
        Self::new(browser::SandboxedWorkers::url(url.into()))
    }

    /// Starts browser workers inside `<iframe sandbox="allow-scripts" srcdoc="...">`.
    #[cfg(target_arch = "wasm32")]
    pub fn srcdoc() -> Self {
        Self::new(browser::SandboxedWorkers::srcdoc())
    }

    fn spawn(&self, limits: &Limits) -> Result<Box<dyn JsWorker>, WorkerError> {
        self.0.spawn(limits)
    }
}

/// Checks that a sandbox iframe URL is a non-empty relative path or `http(s)://`
/// URL with no ASCII control characters, backslashes, empty authority, or
/// protocol-relative prefix. On `wasm32`, the browser backend additionally
/// resolves and validates the URL through the browser's `URL` parser.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn validate_sandbox_url(url: &str) -> Result<&str, WorkerError> {
    if url.is_empty() || url.trim() != url || url.bytes().any(|b| b.is_ascii_control()) {
        return Err(WorkerError::Start(
            "sandbox URL must be non-empty without surrounding whitespace or control characters"
                .to_owned(),
        ));
    }
    if url.contains('\\') {
        return Err(WorkerError::Start(
            "sandbox URL must not contain backslashes".to_owned(),
        ));
    }
    if url.starts_with("//") {
        return Err(WorkerError::Start(
            "sandbox URL must not be protocol-relative".to_owned(),
        ));
    }
    let prefix_end = url.find(['/', '?', '#']).unwrap_or(url.len());
    if let Some(colon) = url[..prefix_end].find(':') {
        let scheme = &url[..colon];
        let rest = &url[colon..];
        let Some(after_slashes) = rest.strip_prefix("://") else {
            return Err(WorkerError::Start(format!(
                "sandbox URL scheme `{scheme}` is not allowed; use an http(s) or relative URL"
            )));
        };
        if !(scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")) {
            return Err(WorkerError::Start(format!(
                "sandbox URL scheme `{scheme}` is not allowed; use an http(s) or relative URL"
            )));
        }
        let authority_end = after_slashes
            .find(['/', '?', '#'])
            .unwrap_or(after_slashes.len());
        if authority_end == 0 {
            return Err(WorkerError::Start(
                "sandbox URL must include a non-empty host".to_owned(),
            ));
        }
    }
    Ok(url)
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
/// agent's tools except those marked [`HostsProgram`].
fn on_run_js(
    called: On<ToolCalled<JsArgs>>,
    caller: Res<AgentCaller>,
    limits: Res<JsLimits>,
    spawner: Res<WorkerSpawner>,
    wake: Res<Wake>,
    tools: Query<&ToolDef, Without<HostsProgram>>,
    access: Query<&ToolAccess>,
    mut commands: Commands,
) {
    let access = access.get(called.agent).ok();
    let mut names: Vec<String> = tools
        .iter()
        .map(|tool| tool.0.name.as_str().to_owned())
        .filter(|name| access.is_none_or(|access| access.allows(name)))
        .collect();
    names.sort_unstable();
    names.dedup();
    let (stop, stopped) = oneshot::channel();
    let program = run(
        spawner.clone(),
        limits.0.max_output_bytes,
        Bridge::new(limits.0, called.args.code.clone(), names),
        caller.within(called.call),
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
    caller: AgentCaller,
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
        Ok(worker) => bridge::drive(worker, bridge, caller, agent, stopped).await,
        Err(error) => bridge::failure_within(
            &format!("The program did not run: {error}."),
            max_output_bytes,
        ),
    }
}

#[cfg(test)]
mod tests;
