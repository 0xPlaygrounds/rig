# Rig Rust code mode

`run_rust` compiles a Rust function body or `fn main()` to WebAssembly and
returns the text it prints. It runs on Linux and is off by default. Install
`bubblewrap` in a trusted system location (`/usr/bin/bwrap`, `/bin/bwrap`, or
`/usr/local/bin/bwrap`), enable Linux user namespaces, and install the Wasm
target for the Rust toolchain used by Rig. Every directory on the way to
`bwrap`, and any symlink it passes, must be owned by root and not group- or
world-writable; a group-writable `/usr/local/bin` (Debian's `staff` group)
is skipped, so install it in `/usr/bin` there:

```sh
rustup target add wasm32-unknown-unknown
rig plugin enable rig_rust_codemode::RustCodeModePlugin
```

A `fn main()` returning `Err` fails the tool call. A snippet can use the Rust
standard library but cannot load additional crates.
The guest has no filesystem, network, process, or clock access. Use
`call_tool(name, args_json)` to call a tool the agent already has permission to
use. The call goes through the same gates as a direct tool call; cancellation
cannot undo effects already performed. Recursive calls to `run_rust`,
`run_steel`, and `run_js` are refused.

```rust,ignore
match call_tool("inspect", "{}") {
    Ok(text) => println!("{text}"),
    Err(error) => eprintln!("{error}"),
}
```

`call_tool` accepts a JSON object and returns the tool's text or an error.
`json_str(s)` quotes a single JSON string. The prelude captures `print!`,
`println!`, `eprint!`, `eprintln!`, and panic messages.

```toml
[rust_codemode]
max_seconds = 30     # Runtime wall time, including waits for child tools
max_calls = 100
max_memory_mb = 32
max_fuel = 100000000
```

Compilation has a separate 15-second deadline, a two-compiler process-wide
limit, and 64 KiB source and 4 MiB artifact limits. The source gate rejects
compile-time file and environment access, FFI, and user-defined macros. The
compiler runs with a cleared environment, resource limits and a private mount
and network namespace, not in the guest VM. It sees its toolchain and system
libraries read-only and writes to a private directory under the Rig home cache.
Use a trusted Rust toolchain on `PATH` and a disk-backed `RIG_HOME`. If the
compiler sandbox is unavailable there is no unsandboxed fallback. Guest requests,
responses and accumulated output are each limited to 64 KiB.
