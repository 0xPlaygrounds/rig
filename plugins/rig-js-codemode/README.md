# rig-js-codemode

JavaScript code mode plugin for [rig-ecs](../../crates/rig-ecs) agents in the
browser. `JsCodeModePlugin` adds the `run_js` tool: the model writes one async
JavaScript program that calls the agent's own tools as
`await tools.<name>(args)`, fans them out with `Promise.all`, logs with
`console.log`, and returns a value, which becomes the tool's output. A program
cannot call a code mode (`run_js`, `run_steel`, `run_rust`), so they never
nest.

```rust,no_run
# #[cfg(target_arch = "wasm32")]
# {
use rig_ecs::prelude::*;
use rig_js_codemode::JsCodeModePlugin;

let mut app = App::new();
app.add_plugins((AgentPlugin, JsCodeModePlugin::sandbox_url("./sandbox.html")));
# }
```

In a `wasm32` build each run gets a hidden `<iframe sandbox="allow-scripts">`
(an opaque origin, without `allow-same-origin`) whose Content-Security-Policy
is `default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:;
worker-src blob:; connect-src 'none'`, and a dedicated Worker in it that runs
the program. The program cannot read the page, its cookies or its storage, and
cannot reach the network. Its only way out is the JSON message protocol in
`protocol`, and the host checks every message and enforces every limit in
Rust (`bridge::Limits`): the code's size, tool calls in all and at once,
message and output sizes, and a wall-clock timeout, waits on tools included.
When the run ends, times out or its call is cancelled, the iframe is removed,
which kills the worker. Tool calls go through `rig_ecs::caller::AgentCaller` as
tool call effects of the `run_js` call: gated, recorded, and ended with it.

## Sandbox hosting and CSP

Prefer `JsCodeModePlugin::sandbox_url("./sandbox.html")` (or a dedicated
sandbox origin) serving `rig_js_codemode::SANDBOX_HTML`. Because a navigated
URL iframe enforces its own `<meta>` CSP instead of inheriting the host page's
policy, the host page can keep a strict CSP with no `'unsafe-inline'`,
`'unsafe-eval'`, or `blob:`:

```text
default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; style-src 'self'; frame-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'
```

Serve the sandbox document itself with `frame-ancestors 'self'` (or the
host's origin). The sandbox URL is trusted code: it must be an endpoint the
operator controls that serves `SANDBOX_HTML` verbatim, with no redirects an
attacker can influence. The relay answers only inside an opaque-origin
(`sandbox="allow-scripts"`) frame.

`JsCodeModePlugin::srcdoc()` is available when hosting a separate file is not
practical; a `srcdoc` iframe inherits the host page's CSP, so the host page
must allow inline scripts, `eval`, and `blob:` workers.

What the sandbox does not cover:

- A worker has no memory limit; a program can exhaust the tab's memory.
- The iframe can post messages to the page's window; code of the page that
  listens for window messages must ignore those from it.
- A tool call already made is not undone when the run stops.

Native builds have no default browser spawner and do not advertise a broken
`run_js` tool; pass an explicit `WorkerSpawner` via
`JsCodeModePlugin::with_spawner` for custom runtimes or native tests. The
worker's script, `src/worker_bootstrap.js`, is tested under Node with
`node --test plugins/rig-js-codemode/tests/worker_runtime.test.mjs`.
