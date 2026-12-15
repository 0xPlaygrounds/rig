# Rig Rust code mode

`run_rust` builds a Rust program with cargo and runs it natively, in the
agent's working directory, the way `shell` runs a command. Nothing is
sandboxed or limited: the program can read and write files, use the network,
start processes and threads, use `unsafe` and FFI, and depend on any crate
from crates.io. It runs on Linux and macOS with a Rust toolchain on `PATH`,
and is off by default:

```sh
rig plugin enable rig_rust_codemode::RustCodeModePlugin
```

Rig writes `code` unchanged to `src/main.rs`. Supply a complete program.
For `?`, give `main` a compatible return type and return `Ok(())` on success.
`dependencies` names crates as Cargo.toml's `[dependencies]` does, and
`timeout_secs` stops a program that runs too long:

```json
{
  "code": "fn main() -> Result<(), regex::Error> { let re = regex::Regex::new(r\"\\d+\")?; println!(\"{}\", re.is_match(\"a1\")); Ok(()) }",
  "dependencies": {"regex": "1"}
}
```

Every program can call the agent's Rig tools with the `rig_host` crate. A
call goes through the same gates as the agent's own calls, and it ends when
the `run_rust` call ends. Calls from several threads run at once. Recursive
calls to `run_rust`, `run_steel` and `run_js` are refused.

```rust,ignore
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = rig_host::call_tool("read", rig_host::json!({"path": "Cargo.toml"}))?;
    println!("{}", text.lines().count());
    Ok(())
}
```

`call_tool` blocks until the tool answers; in async code, call it from
`spawn_blocking`. Its error says whether the tool failed
(`ToolError::Failed`) or the call could not be made (`ToolError::Unreachable`).

The tool returns cargo's errors when the program does not build, else its
stdout and stderr, interleaved, and its exit code. The output is cut and
spilled the way `shell`'s is. An exit code other than 0 fails the call.

Builds happen under `RIG_HOME/cache/rust-codemode`, in one target directory
every build shares, so a dependency builds once; cargo runs from the working
directory, so the project's cargo configuration applies. Up to four programs
build at once, also across rig processes, taking turns on the shared target
directory; each then runs from a copy of its own, so any number run at once. The first build fetches
`serde` and `serde_json` for `rig_host`, and needs crates.io. A launcher
wrapper set for every process (a sandbox with a private `/tmp`, say) also
wraps cargo and the program, which then may not reach the tool socket.

## Collecting native reports

Enable `rig_basics::subagents::SubagentsPlugin` as well, and allow `task`
for the calling agent. A program can hand out work through the ordinary
`task` gates. `delegate` uses the worker defaults; `delegate_on` chooses a
`vendor/model` from the catalog. Both wait for the accepted final report,
not just a turn ending. For example:

```rust,ignore
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let review = rig_host::delegate("Review reasoning", "Check whether 91 is prime. Explain.")?;
    println!("{review}");
    Ok(())
}
```

For a small batch, use one `(description, prompt)` per worker. The array
of results has the same length and order as the input, regardless of
completion order. One worker failing does not cancel its peers.

```rust,ignore
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let [a, b] = rig_host::delegate_all([
        ("Find factors", "Find the prime factors of 91."),
        ("Check arithmetic", "Compute 7 times 13."),
    ]);
    println!("{}; {}", a?, b?);
    Ok(())
}
```

These calls use `task` with `join: true`. The worker has its own conversation.
Use self-contained briefs: the calling agent cannot answer a question while
blocked. A stopped worker, failed turn or intercepted report gives an error.
The normal report still goes to the parent on delivery. If the program ends,
its pending tool calls end with it. Workers already started still belong to
the parent and remain visible in `/agents`. Stopping the parent's turn also
stops its subtree. Restart does not resume a native stack or prove an
external action never happened. Inspect the session before repeating work.

[Two reviews, one baseline](examples/teams) demonstrates parallel collection
with plain Rust or inline Bevy Scene Notation. The program decides which
worker gets which evidence. Only host effects are visible automatically in
`/team`, not arbitrary guest memory. `delegate_with_inputs(title, prompt,
&[])` returns a report with a `text` field. Pass `&[&report]` on a later
call to declare a public input link. You supply the prompt yourself.
An input link neither forwards text nor grants access. The optional
`task.public_inputs` wire argument accepts up to 64 handles from successful
joined tasks in the same program call and selects the JSON result format
(`handle` and `text`). Ordinary calls omit it. [Model routes](../../docs/agent/tools.md#choosing-models-and-handling-exhausted-quota)
are an operator decision, not a guest setting.
