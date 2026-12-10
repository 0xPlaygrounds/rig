// The worker side of rig-js-codemode's run_js protocol. It runs as a classic
// dedicated Worker inside a sandboxed, opaque-origin iframe, and talks to
// the host only through JSON text messages (plugins/rig-js-codemode/src/protocol.rs).
// Nothing here is trusted by the host: it re-checks every message and
// enforces every limit itself.
"use strict";
(function (scope) {
    const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
    const post = scope.postMessage.bind(scope);
    const pending = new Map();
    let lastId = 0;
    let started = false;
    let finished = false;

    function send(message) {
        post(JSON.stringify(message));
    }

    // A value as text: a string as it is, anything else as JSON.
    function text(value) {
        if (typeof value === "string") {
            return value;
        }
        try {
            const json = JSON.stringify(value);
            return json === undefined ? String(value) : json;
        } catch (error) {
            return String(value);
        }
    }

    function describe(error) {
        if (error instanceof Error) {
            return `${error.name}: ${error.message}`;
        }
        return text(error);
    }

    function finish(ok, value, error) {
        if (finished) {
            return;
        }
        finished = true;
        for (const waiter of pending.values()) {
            waiter.reject(new Error("the program ended"));
        }
        pending.clear();
        send({ type: "done", ok, value: ok ? value : null, error: ok ? null : error });
    }

    function log(...values) {
        if (!finished) {
            send({ type: "log", text: values.map(text).join(" ") });
        }
    }

    const captured = Object.freeze({ log, info: log, warn: log, error: log, debug: log });

    function tools(names) {
        const allowed = new Set(names);
        return new Proxy(Object.create(null), {
            get(_, name) {
                if (typeof name !== "string") {
                    return undefined;
                }
                return (args = {}) => {
                    if (!allowed.has(name)) {
                        return Promise.reject(new Error(`unknown tool \`${name}\``));
                    }
                    if (finished) {
                        return Promise.reject(new Error("the program ended"));
                    }
                    // Serialise user-controlled args before taking an id so a
                    // throwing getter or re-entrant `toJSON` neither leaves a
                    // gap nor collides on the same wire id.
                    let encodedArgs;
                    try {
                        encodedArgs = JSON.stringify(args === undefined ? null : args);
                    } catch (error) {
                        return Promise.reject(error);
                    }
                    if (encodedArgs === undefined) {
                        encodedArgs = "null";
                    }
                    if (finished) {
                        return Promise.reject(new Error("the program ended"));
                    }
                    const id = ++lastId;
                    const payload =
                        `{"type":"call_tool","id":${id},"name":${JSON.stringify(name)},"args":${encodedArgs}}`;
                    return new Promise((resolve, reject) => {
                        pending.set(id, { resolve, reject });
                        post(payload);
                    });
                };
            },
        });
    }

    async function exec(code, names) {
        let program;
        try {
            program = new AsyncFunction("tools", "console", code);
        } catch (error) {
            finish(false, null, describe(error));
            return;
        }
        try {
            const value = await program(tools(names), captured);
            finish(true, value === undefined ? "" : text(value), null);
        } catch (error) {
            finish(false, null, describe(error));
        }
    }

    function reply(id, result) {
        const waiter = pending.get(id);
        if (!waiter) {
            return;
        }
        pending.delete(id);
        if (result && result.status === "ok" && typeof result.text === "string") {
            waiter.resolve(result.text);
        } else {
            const message = result && typeof result.message === "string" ? result.message : "the tool failed";
            waiter.reject(new Error(message));
        }
    }

    function receive(raw) {
        let message;
        try {
            message = JSON.parse(raw);
        } catch (error) {
            return;
        }
        if (!message || typeof message !== "object") {
            return;
        }
        switch (message.type) {
            case "exec":
                if (!started) {
                    started = true;
                    exec(String(message.code), Array.isArray(message.tools) ? message.tools : []);
                }
                return;
            case "tool_reply":
                reply(message.id, message.result);
                return;
            case "terminate":
                finished = true;
                pending.clear();
                if (typeof scope.close === "function") {
                    scope.close();
                }
                return;
            default:
                return;
        }
    }

    scope.console = captured;
    scope.addEventListener("message", (event) => receive(event.data));
    scope.addEventListener("error", (event) => {
        finish(false, null, `uncaught error: ${event.message}`);
    });
    scope.addEventListener("unhandledrejection", (event) => {
        if (typeof event.preventDefault === "function") {
            event.preventDefault();
        }
        finish(false, null, `unhandled rejection: ${describe(event.reason)}`);
    });
    send({ type: "ready" });
})(self);
