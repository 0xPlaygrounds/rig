# Browser WASM agent

A scripted Rig agent that runs entirely in the browser. No API key, model download,
JavaScript bundler, or backend is needed. Type a prompt and the agent reads two
virtual notes together, logs what it read, and saves `summary.txt` with the prompt
and both notes. The transcript shows the actual `run_js` result or error.

## Build and run

Install the workspace Rust toolchain, the browser target, Python 3, and either
`wasm-pack` or the `wasm-bindgen` CLI at the version in the workspace `Cargo.lock`.
From the repository root:

```sh
rustup target add wasm32-unknown-unknown
./examples/browser_wasm_agent/build.sh
./examples/browser_wasm_agent/serve.sh
```

Open <http://127.0.0.1:8080>. Set `PORT=8081` when running `serve.sh` to change
the port. Use HTTP rather than opening `index.html` as a local file so the browser
can load the ES module and `.wasm`.

Try two prompts, `/help`, an unknown command, and `/clear`. Clear resets the
conversation when idle, not the notes. Stop cancels the current turn. Reloading
the page resets both conversation and notes. Notes are in memory only, with at
most 32 entries and 4,096 bytes per note.

## How it works

`rig-ecs` runs the turn and tool effects, and handles slash commands through its
Gate. The stateless demo model emits a `run_js` call
with the prompt encoded as JSON data. `rig-js-codemode` creates a hidden
`<iframe sandbox="allow-scripts" src="./sandbox.html">` with an opaque origin.
Inside it, a `blob:` Web Worker executes the program and sends the two reads and
the write through the Rig tool bridge to the ECS notes workspace. The iframe's
own content security policy (CSP) blocks network access, and the worker cannot
access the page or its storage. A run times out after 15 seconds. This demo
exposes only virtual notes; it is not an isolation promise for arbitrary tools
or worker memory usage.

The WASM app stays on the window thread because `rig-js-codemode` needs the
page's document to create the iframe. A queued wake requests a frame without
re-entering the app, and a 50 ms interval pumps frames only during an active
turn. Native builds require an explicit `WorkerSpawner` to register `run_js`
and never advertise a non-functional browser tool.

Because `www/sandbox.html` is loaded by URL rather than `srcdoc`, it enforces
its own `<meta>` CSP without inheriting the host page's policy. `serve.sh`
serves the host page with a strict CSP (no `'unsafe-inline'`, `'unsafe-eval'`,
or `blob:`):

```text
default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; style-src 'self'; frame-src 'self'
```

For production deployments, host `sandbox.html` on a dedicated sandbox origin
and point `frame-src` at that origin.
