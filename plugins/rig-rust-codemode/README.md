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

`code` is a whole program with `fn main()`, or the body of one, in which `?`
works. `dependencies` names crates as Cargo.toml's `[dependencies]` does, and
`timeout_secs` stops a program that runs too long:

```json
{
  "code": "let re = regex::Regex::new(r\"\\d+\")?; println!(\"{}\", re.is_match(\"a1\"));",
  "dependencies": {"regex": "1"}
}
```

Every program can call the agent's Rig tools with the `rig_host` crate. A
call goes through the same gates as the agent's own calls, and it ends when
the `run_rust` call ends. Calls from several threads run at once. Recursive
calls to `run_rust`, `run_steel` and `run_js` are refused.

```rust,ignore
let text = rig_host::call_tool("read", rig_host::json!({"path": "Cargo.toml"}))?;
println!("{}", text.lines().count());
```

`call_tool` blocks until the tool answers; in async code, call it from
`spawn_blocking`. Its error says whether the tool failed
(`ToolError::Failed`) or the call could not be made (`ToolError::Unreachable`).
In a body, return early with `return Ok(())`.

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
