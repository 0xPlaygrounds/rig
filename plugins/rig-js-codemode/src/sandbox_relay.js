// Runs inside the sandboxed, opaque-origin iframe that holds one run_js
// worker. The host sends it, once, the worker's bootstrap source with a
// MessagePort; it starts the worker from a blob: URL and passes JSON text
// between the port and the worker. A worker failure becomes a failed
// `done`, and `terminate` kills the worker.
"use strict";
let started = false;
addEventListener("message", (event) => {
    // Refuse to run unless framed inside an opaque-origin sandbox
    // (`sandbox="allow-scripts"` without `allow-same-origin`). Otherwise an
    // unsandboxed cross-site iframe pointing at this URL would execute a
    // worker inside the host's real origin (IndexedDB/Cache/BroadcastChannel).
    if (window.origin !== "null") {
        return;
    }
    const port = event.ports[0];
    if (started || event.source !== parent || !port || typeof event.data !== "string") {
        return;
    }
    started = true;
    const fail = (error) => port.postMessage(JSON.stringify({ type: "done", ok: false, value: null, error }));
    let url = URL.createObjectURL(new Blob([event.data], { type: "text/javascript" }));
    // The worker's script is loaded once it sends or fails: the URL goes then.
    const revoke = () => {
        if (url !== null) {
            URL.revokeObjectURL(url);
            url = null;
        }
    };
    let worker;
    try {
        worker = new Worker(url);
    } catch (error) {
        revoke();
        fail(`the worker did not start: ${error}`);
        return;
    }
    worker.onmessage = (message) => {
        revoke();
        if (typeof message.data === "string") {
            port.postMessage(message.data);
        }
    };
    worker.onerror = (error) => {
        revoke();
        error.preventDefault();
        fail(`worker error: ${error.message || "the script did not load"}`);
    };
    worker.onmessageerror = () => fail("a worker message could not be read");
    port.onmessage = (message) => {
        if (typeof message.data !== "string") {
            return;
        }
        let type;
        try {
            type = JSON.parse(message.data).type;
        } catch (error) {
            return;
        }
        worker.postMessage(message.data);
        if (type === "terminate") {
            revoke();
            worker.terminate();
            port.close();
        }
    };
});
