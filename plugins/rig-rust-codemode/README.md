# Rig Rust code mode

`run_rust` runs a complete Rust source file or invokes Cargo directly.
Both modes run native code without sandboxing. They can access files, the
network and processes. Neither requires the shell plugin. On Linux or macOS
with a Rust toolchain on `PATH`, enable it with:

```sh
rig plugin enable rig_rust_codemode::RustCodeModePlugin
```

Supply exactly one of `code` and `cargo`. Both accept `cwd` (relative to the
agent's directory), `stdin` (text, closed after writing), and `timeout_secs`.
The timeout covers the whole Cargo command or the inline executable after
compilation. Arguments are literal strings, without shell expansion.

Use `max_output_bytes` to request a smaller preview. The byte budget applies
separately to inline build diagnostics and program output. It leaves the
session limits in force. Status lines and truncation notices are extra.
When a session spill directory is available, the `full output:` notice gives
the path to the full text. Pass it to a second program as an argument and
inspect it with `std::fs`. This works with only `run_rust` enabled and avoids
repeating a command that may already have changed files or started workers.

## Cargo projects

Pass the argument list after `cargo`. To create and reuse a library with
only `run_rust`, start in an empty directory and make these separate calls:

```json
{"cargo":["new","--lib","--vcs","none","probe"]}
```

```json
{
  "cwd": "probe",
  "code": "fn main() -> std::io::Result<()> { std::fs::write(\"src/lib.rs\", std::io::read_to_string(std::io::stdin())?) }",
  "stdin": "pub fn label() -> &'static str { \"project\" }\n"
}
```

```json
{"cwd":"probe","cargo":["check","--offline"]}
```

The next program can use that library without repeating its source:

```json
{
  "dependencies": {"sample": {"package": "probe", "path": "./probe"}},
  "code": "fn main() { println!(\"{}\", sample::label()); }"
}
```

For a binary package, use `{"cargo":["run","--","first argument","second"]}`.
Use ordinary project files for modules, workspaces, dependencies, profiles
and build scripts. Cargo owns the manifest, lockfile and build cache. Set
`cwd` to the project directory for Cargo's configuration discovery. Rig
does not inject `rig_host` or a tool socket into Cargo commands. Cargo's
output goes through the same output limits and spill handling as inline
programs. A nonzero exit fails the call.

## Inline programs

Rig writes `code` unchanged to `src/main.rs`. Supply a complete program.
For `?`, give `main` a compatible return type and return `Ok(())` on success.
`dependencies` names crates as Cargo.toml's `[dependencies]` does. `args`
passes arguments to the executable without changing its source:

```json
{
  "code": "fn main() -> Result<(), regex::Error> { let re = regex::Regex::new(r\"\\d+\")?; println!(\"{}\", re.is_match(&std::env::args().nth(1).unwrap_or_default())); Ok(()) }",
  "args": ["a1"],
  "dependencies": {"regex": "1"}
}
```

Relative `path` dependencies start at the call's working directory. Cargo
still builds the inline source in a generated package. To use a project's own
modules, build scripts or workspace dependencies, run `cargo` in that project.

Inline programs can call the agent's Rig tools with the `rig_host` crate. A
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

Inline builds read Cargo JSON and show compiler diagnostics, including
warnings, before the program's interleaved stdout, stderr and exit status.
Direct `cargo` commands keep their own output format. An exit code other
than 0 fails the call. If an inline program fails after contacting Rig, the
failure counts attempted requests and host results: successful, unsuccessful
(including refusals), or unconfirmed when the bridge closed. These counts
cannot establish which side effects committed or which replies reached the
guest. Check before retrying. Native operations outside the bridge are not
counted.

Inline builds share a Cargo target directory under `RIG_HOME/cache/rust-codemode`.
Up to four builds can hold slots across Rig processes. Cargo runs from the
working directory and may serialize access to the shared cache. A slot keeps
its generated lockfile across source edits. Changing its generated manifest
starts a fresh resolution without clearing compiled artifacts. For pinned
versions across calls use your own project with `cargo` and `--locked`.

Inline execution requires one distinct executable for the generated package's
binary. If `build.target` selects multiple platforms, use a single target or
pass `--target` to a direct Cargo command. Rig never chooses by event order.
Each program runs from a private copy after releasing its build slot.
The first build fetches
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

Use `rig_host::parallel(inputs, call)` when each call needs a different
model, a tool other than `task`, or a borrowed report. It runs one thread
per item in a small fixed array and returns one `Result` per input in order.
`delegate_all` uses this same operation for pairs of descriptions and prompts.

`Worker` combines model choice, effort and tool grants with either a plain
answer (`delegate`) or a linkable `Report` (`report`). Omitting `tools` uses
host defaults. `Some(&[])` requests no tools beyond the implicit `message`
and `wait` when available. Requests cannot widen the parent grant.

With `rig --tools=run_rust,task`, workers started by the program can reason
about evidence in their prompts. They cannot invoke `run_rust` recursively,
and `read` is outside this run's grants. Have the parent select the evidence:

```rust,ignore
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reviewer = rig_host::Worker { tools: Some(&[]), ..Default::default() };
    let readme = std::fs::read_to_string("README.md")?;
    let excerpt = readme.lines().take(20).collect::<Vec<_>>().join("\n");
    let question = format!("What does this excerpt promise?\n{excerpt}");
    let evidence = reviewer.report("Read contract", &question, &[])?;
    let question = format!("Which promise is ambiguous?\n{}", evidence.text);
    let decision = reviewer.report("Check wording", &question, &[&evidence])?;
    println!("{}", decision.text);
    Ok(())
}
```

To let workers inspect files themselves, include `read` in the run and
request `tools: Some(&["read"])`. Removing the tool does not restrict what
native Rust can do on the parent machine.

The input slice declares links. The prompt determines which text is sent.
Set `model: Some("vendor/model")` to request a catalog model. When comparing
models, check the recorded provider requests or per-agent usage: a configured
quota fallback can change the answering model. A report alone cannot verify
routing. Saved workflows have a separate, read-only worker interface.

Delegations use `task` with `join: true`. The worker has its own conversation.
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
