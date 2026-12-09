// The run_js worker bootstrap (src/worker_bootstrap.js), run as a worker
// runs it: evaluated in a fresh context whose `self` records what it posts
// and delivers what the host sends.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../src/worker_bootstrap.js", import.meta.url), "utf8");

/// A worker on the bootstrap: what it posted, and a way to send it messages.
function worker() {
    const posted = [];
    const listeners = new Map();
    let waiting = [];
    const self = {
        postMessage(text) {
            posted.push(JSON.parse(text));
            const ready = waiting;
            waiting = [];
            ready.forEach((wake) => wake());
        },
        addEventListener(type, listener) {
            listeners.set(type, listener);
        },
        close() {},
    };
    vm.runInNewContext(source, { self });
    const send = (message) => listeners.get("message")({ data: JSON.stringify(message) });
    /// Resolves once a posted message matches `found`.
    async function until(found) {
        for (;;) {
            const match = posted.find(found);
            if (match) {
                return match;
            }
            await new Promise((wake) => waiting.push(wake));
        }
    }
    return { posted, send, until, listeners };
}

function exec(runtime, code, tools = ["read"]) {
    runtime.send({ type: "exec", code, tools });
}

const done = (message) => message.type === "done";

test("the worker says it is ready first", () => {
    const runtime = worker();
    assert.deepEqual(runtime.posted, [{ type: "ready" }]);
});

test("Promise.all fans out and replies resolve out of order", async () => {
    const runtime = worker();
    exec(
        runtime,
        `const [a, b] = await Promise.all([tools.read({ path: "a" }), tools.read({ path: "b" })]);
         return { a, b };`,
    );
    await runtime.until((message) => message.type === "call_tool" && message.id === 2);
    const calls = runtime.posted.filter((message) => message.type === "call_tool");
    assert.deepEqual(calls, [
        { type: "call_tool", id: 1, name: "read", args: { path: "a" } },
        { type: "call_tool", id: 2, name: "read", args: { path: "b" } },
    ]);
    runtime.send({ type: "tool_reply", id: 2, result: { status: "ok", text: "B" } });
    runtime.send({ type: "tool_reply", id: 1, result: { status: "ok", text: "A" } });
    const ended = await runtime.until(done);
    assert.deepEqual(ended, { type: "done", ok: true, value: '{"a":"A","b":"B"}', error: null });
});

test("a syntax error fails the program before it runs", async () => {
    const runtime = worker();
    exec(runtime, "return (;");
    const ended = await runtime.until(done);
    assert.equal(ended.ok, false);
    assert.match(ended.error, /^SyntaxError: /);
});

test("a thrown error and a failed tool fail the program with their message", async () => {
    const thrown = worker();
    exec(thrown, 'throw new TypeError("bad input");');
    assert.deepEqual(await thrown.until(done), {
        type: "done",
        ok: false,
        value: null,
        error: "TypeError: bad input",
    });
    const failed = worker();
    exec(failed, 'return await tools.read({ path: "gone" });');
    await failed.until((message) => message.type === "call_tool");
    failed.send({ type: "tool_reply", id: 1, result: { status: "error", message: "no such file" } });
    assert.equal((await failed.until(done)).error, "Error: no such file");
});

test("console.log is captured as log messages", async () => {
    const runtime = worker();
    exec(runtime, 'console.log("count", 2, { ok: true }); console.error("oops"); return "fine";');
    const ended = await runtime.until(done);
    const logs = runtime.posted.filter((message) => message.type === "log");
    assert.deepEqual(logs, [
        { type: "log", text: 'count 2 {"ok":true}' },
        { type: "log", text: "oops" },
    ]);
    assert.equal(ended.value, "fine");
});

test("an unknown tool rejects without reaching the host", async () => {
    const runtime = worker();
    exec(
        runtime,
        `try { await tools.shell({ command: "ls" }); return "called"; }
         catch (error) { return error.message; }`,
    );
    const ended = await runtime.until(done);
    assert.equal(ended.value, "unknown tool `shell`");
    assert.equal(runtime.posted.filter((message) => message.type === "call_tool").length, 0);
});

test("a second exec, a reply for no call and garbage are ignored", async () => {
    const runtime = worker();
    exec(runtime, 'return await tools.read({});');
    exec(runtime, 'return "second";');
    runtime.listeners.get("message")({ data: "not json" });
    runtime.send({ type: "tool_reply", id: 9, result: { status: "ok", text: "forged" } });
    await runtime.until((message) => message.type === "call_tool");
    runtime.send({ type: "tool_reply", id: 1, result: { status: "ok", text: "real" } });
    assert.equal((await runtime.until(done)).value, "real");
    assert.equal(runtime.posted.filter(done).length, 1);
});

test("a call whose args cannot be sent takes no id from the next", async () => {
    const runtime = worker();
    exec(
        runtime,
        `const circular = {}; circular.self = circular;
         for (const args of [{ n: 1n }, circular]) {
             try { await tools.read(args); } catch (error) { console.log("refused"); }
         }
         return await tools.read({ path: "a" });`,
    );
    const call = await runtime.until((message) => message.type === "call_tool");
    assert.deepEqual(call, { type: "call_tool", id: 1, name: "read", args: { path: "a" } });
    runtime.send({ type: "tool_reply", id: 1, result: { status: "ok", text: "A" } });
    assert.equal((await runtime.until(done)).value, "A");
    assert.equal(runtime.posted.filter((message) => message.type === "log").length, 2);
});

test("a re-entrant toJSON tool call gets distinct ids and resolves both calls", async () => {
    const runtime = worker();
    exec(
        runtime,
        `let innerPromise;
         const arg = {
             toJSON() {
                 innerPromise = tools.read({ path: "inner" });
                 return { path: "outer" };
             },
         };
         const outer = await tools.read(arg);
         const inner = await innerPromise;
         return outer + ":" + inner;`,
    );
    await runtime.until(() => runtime.posted.filter((m) => m.type === "call_tool").length === 2);
    const calls = runtime.posted.filter((m) => m.type === "call_tool");
    assert.deepEqual(calls, [
        { type: "call_tool", id: 1, name: "read", args: { path: "inner" } },
        { type: "call_tool", id: 2, name: "read", args: { path: "outer" } },
    ]);
    runtime.send({ type: "tool_reply", id: 2, result: { status: "ok", text: "OUT" } });
    runtime.send({ type: "tool_reply", id: 1, result: { status: "ok", text: "IN" } });
    assert.equal((await runtime.until(done)).value, "OUT:IN");
});
