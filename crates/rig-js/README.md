# rig-js

JavaScript code mode for [rig-ecs](../rig-ecs) agents in the browser.
`JsCodeModePlugin` adds the `run_js` tool: the model writes one async
JavaScript program that calls the agent's own tools as
`await tools.<name>(args)`, fans them out with `Promise.all`, logs with
`console.log`, and returns a value, which becomes the tool's output. A program
cannot call a code mode (`run_js`, `run_steel`, `run_rust`), so they never
nest.

```rust,no_run
use rig_ecs::prelude::*;
use rig_js::JsCodeModePlugin;

let mut app = App::new();
app.add_plugins((AgentPlugin, JsCodeModePlugin::default()));
```

In a `wasm32` build each run gets a hidden `<iframe sandbox="allow-scripts">`
(an opaque origin, without `allow-same-origin`) whose Content-Security-Policy
is `default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:;
worker-src blob:; connect-src 'none'`, and a dedicated Worker in it that runs
the program. The program cannot read the page, its cookies or its storage, and
cannot reach the network. Its only way out is the JSON message protocol in
`protocol`, and the host checks every message and enforces every limit in
Rust (`bridge::Limits`): the code's size, tool calls in all and at once,
message and output sizes, and a wall clock timeout, waits on tools included.
When the run ends, times out or its call is cancelled, the iframe is removed,
which kills the worker. Tool calls go through `rig_ecs::harness::Harness` as
tool call effects of the `run_js` call: gated, recorded, and ended with it.

What the sandbox does not cover:

- A worker has no memory limit; a program can exhaust the tab's memory.
- A srcdoc iframe inherits the page's CSP as well, so the page's own policy
  must allow inline scripts, `eval` and `blob:` workers for `run_js` to start.
- The iframe can post messages to the page's window; code of the page that
  listens for window messages must ignore those from it.
- A tool call already made is not undone when the run stops.

Outside a browser `run_js` answers that it needs one, unless the app inserts a
`WorkerSpawner` of its own. The worker's script, `src/worker_bootstrap.js`, is
tested under Node with `node --test crates/rig-js/tests/worker_runtime.test.mjs`.
