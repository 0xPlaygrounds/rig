# Rig Rust code mode

The `cargo` tool runs Cargo in the current project or in a persistent
workspace shared by sessions under `RIG_HOME/rust`. It requires Linux or
macOS and a Rust toolchain on `PATH`. Native programs and Cargo commands
are **unsandboxed**. They can access files, processes and the network,
even with the shell tool disabled. Use only trusted projects.

## Migration

Keep `rig_rust_codemode::RustCodeModePlugin` enabled. Replace `run_rust`
with `cargo` in tool lists, prompts and callers. There is no inline source
argument. Use the ordinary file tools to inspect and change programs.
The plugin never enables these tools for you. If they were disabled,
remove `rig_basics::coding_tools::ReadTool`, `rig_basics::coding_tools::WriteTool`
and `rig_basics::coding_tools::EditTool` from `[plugins].disable` in
`RIG_HOME/settings.toml`. Keep `ShellTool` disabled. Merge these entries
with unrelated settings rather than replacing your lists:

```toml
[plugins]
enable = ["rig_rust_codemode::RustCodeModePlugin"]
disable = ["rig_basics::coding_tools::ShellTool"]
```

Reload Rig. For a restricted run use `--tools=read,write,edit,cargo`.
A file tool confined to a different directory cannot edit home utilities.

## Write once, run from different repositories

The tool description names the absolute home workspace. Discover its
packages and targets before writing another utility:

```json
{"project":"home","args":["metadata","--no-deps","--format-version","1"]}
```

The first home command initializes the workspace. Existing files are not
replaced. An existing `Cargo.toml` means the workspace is already set up.
`rig_host/` is the bundled support crate. Upgrades leave that copy alone.
Keep reusable functions in `src/lib.rs`, binaries in `src/bin/` and notes
in `README.md`. Use ordinary Cargo workspace members for larger projects.
There is no inventory in the model prompt. Keep useful programs, retire
your own obsolete ones deliberately and never put secrets in source.

For example, write `src/bin/label.rs` under the home workspace:

```rust
fn main() -> std::io::Result<()> {
    let label = std::env::args().nth(1).unwrap_or_default();
    println!("{label}: {}", std::env::current_dir()?.display());
    Ok(())
}
```

```json
{"project":"home","args":["run","-q","--bin","label","--","first argument"]}
```

From another session, change only the argument. Cargo owns dependency
resolution, `Cargo.lock` and freshness. `clean` removes build artifacts,
not source. In the terminal the file tools show highlighted source and
diffs. Cargo output can also show unified diffs, JSON and fenced code
blocks. For numbered source, pass the filename after `--` and print each
line with a number and a tab or two spaces. The first non-option argument
with an extension after `--` supplies the language hint. No registration
or Rig dependency is required.

The run result records the entry path and a short SHA-256 of its
contents observed at launch when available. `read` shows the current file,
not a historical snapshot. Check earlier writes and edits in the transcript.
The hash is not a proof of build inputs or the contents of other modules.

## Command contract

- `project` defaults to `current`. `{"args":["test","--workspace"]}` passes
  literal arguments directly to Cargo in `cwd` (default: the agent directory).
  Cargo discovers configuration there. No shell expansion or host socket.
- `home` runs Cargo from the home workspace, including `add`, `metadata`,
  `test`, `fmt`, `clippy` and `bench` when installed. Relative build paths
  and Cargo config discovery start there, not in the caller repository.
  Put the subcommand first. Rig sets `CARGO_TARGET_DIR` to the workspace's
  `target/` and rejects manifest, directory, target directory and `--config`
  overrides. This is routing, not a restriction on what native code can do.
- Home `run` (or `r`) requires one `--bin NAME`. Use `-p PACKAGE` for a
  member below the workspace root. Before `--` use Cargo build flags, for
  example `--release` or `--locked`. Rig builds with JSON diagnostics,
  selects one binary artifact and runs a private copy directly in the
  caller's `cwd`. Use a native target. Cargo runners and Cargo's runtime
  environment adjustments are not applied. Arguments after `--` go only
  to the program. Other home commands run entirely at home.
- `stdin` sends text to the executable or direct Cargo command.
  `timeout_secs` includes the build. `max_output_bytes` lowers the preview
  budget separately for build diagnostics and execution. Inspect spilled
  output rather than repeating a command with possible side effects.
  A nonzero exit fails the call. Stopping ends the active process group.

## File services for programs

To let the model use one Cargo interface while retaining workspace checks,
copy [guest/files.rs](guest/files.rs) into the home package as
`src/bin/files.rs` and add `serde_json` version `1` there. Then opt in:

```toml
[rust_codemode]
file_services = true
```

This registers `read`, `write` and `edit` as host services even with their
model-facing plugins disabled. It uses existing registrations when present.
They are available through `AgentCaller`, including other code modes, and
not offered to models. A direct model call is refused. The run and agent
still need grants for each service. For example, `--tools=cargo,read` allows
nested reads only. `--tools=cargo,read,write,edit` grants all three and
advertises only `cargo`. `--tools=cargo` alone grants none of the services.
The setting is off by default. It does not enable approval or logging policy.
It also hides these tools from workers. A joined worker barred from program
execution cannot read files directly, even with a read grant. Supply its
evidence in the prompt or leave this setting off for read-only workflows.

```json
{"project":"home","args":["run","-q","--bin","files","--","read","src/lib.rs","1","40"]}
```

Use `image PATH` for an image, `write PATH` with the entire text on stdin,
or `edit PATH` with JSON pairs such as `[["old", "new"]]` on stdin. The
file calls use the agent's workspace and base, not the executable's `cwd`.
Configured `HOST:PATH` routes work as for a direct file call. The host
records read and change facts on the nested effects, not the outer command.
To retain them enable `rig_basics::telemetry::effect_log::EffectLogPlugin`.

A socket request for `read` can set `attach_image: true`. A successful
response with `attached: true` confirms one image was retained for the
outer tool result, returned only on successful program exit. The host
forwards the image from the settled read, never a path from stdout.

These checks cover service calls only. Native programs, including Cargo
build scripts, are not confined by tool grants. Do not grant Cargo to an
agent that must be restricted to approved filesystem access.

## Experimental request focus

The unpublished [Focus example](../../corpus/base/src/focus.rs) is not
a bundled plugin. In a test harness with `corpus_base::focus::FocusPlugin`
and Rust code mode registered, grant both `cargo` and `focus_memory`.
The service checks for a live parent named `cargo` on the active turn.
Use a trusted plugin set that reserves that name for Rust code mode. Copy [guest/focus.rs](guest/focus.rs)
to `src/bin/focus.rs` in the home package with `rig_host` enabled.

```json
{"project":"home","args":["run","-q","--bin","focus","--","read"]}
```

`read` lists eligible tool exchanges, estimated history sizes and the last
turn request's usage when reported. Leading message overlap is not a cache
hit measurement. Pass the returned `selection_version` as one argument in
`preview VERSION ID ...` or `set VERSION ID ...` with the complete set of
exchange IDs to hide on this branch. `set VERSION` with no IDs proposes
restoring all available exchanges. IDs are local to the current conversation.
The proposal requires every tool in the proposing reply to succeed and a
subsequent accepted model reply. Check `read` again after an interruption.

Focus is not a privacy boundary. Compaction still sees canonical messages and
can remove the originals. If `available` becomes false, use `reset VERSION` to clear
the selection. This cannot recover records lost to compaction.

## Calling Rig tools

Only the selected home executable gets the live `rig_host` connection.
It can pass its environment to children. This is not a sandbox. Cargo,
build scripts and test processes are not given the connection by Rig.
Calls go through the agent's gates and end with the outer call. Recursive
calls to program tools are refused. After failure, attempted requests and
host result counts do not establish which effects committed. Check before
retrying.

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

With `rig --tools=cargo,task`, workers started by the program can reason
about evidence in their prompts. They cannot invoke `cargo` recursively,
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
