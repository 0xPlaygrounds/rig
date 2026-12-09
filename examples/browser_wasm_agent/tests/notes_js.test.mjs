import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../src/notes.js", import.meta.url), "utf8");
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;

// As in run_js, compile notes.js as an async function body, with host tools.
test("notes.js reads both notes and writes a bounded summary", async () => {
  const prompt = "界".repeat(1100);
  const notes = new Map([["welcome.txt", "Welcome"], ["plan.txt", "The plan"]]);
  const reads = [];
  const logs = [];
  const run = new AsyncFunction("tools", "console", `const prompt = ${JSON.stringify(prompt)};\n${source}`);
  const result = await run({
    async note_read({ name }) {
      reads.push(name);
      assert.ok(notes.has(name));
      return notes.get(name);
    },
    async note_write({ name, content }) {
      const bytes = Buffer.byteLength(content);
      assert.ok(bytes <= 4096);
      notes.set(name, content);
      return String(bytes);
    },
  }, { log: (line) => logs.push(line) });
  assert.deepEqual(reads, ["welcome.txt", "plan.txt"]);
  assert.deepEqual(result.read, reads);
  assert.equal(result.written, "summary.txt");
  const summary = notes.get(result.written);
  assert.ok(summary.includes(prompt.slice(0, 1000)) && !summary.includes(prompt));
  assert.ok(summary.includes(notes.get("welcome.txt")) && summary.includes(notes.get("plan.txt")));
  assert.equal(result.bytes, Buffer.byteLength(summary));
  assert.ok(logs.some((line) => reads.every((name) => line.includes(name))));
});
