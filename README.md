<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="img/pixel-logo/blade-zoom-dark-still.webp">
  <source media="(prefers-color-scheme: light) and (prefers-reduced-motion: reduce)" srcset="img/pixel-logo/blade-zoom-light-still.webp">
  <source media="(prefers-color-scheme: dark)" srcset="img/pixel-logo/blade-zoom-dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="img/pixel-logo/blade-zoom-light.webp">
  <img src="img/pixel-logo/blade-zoom-dark.webp" width="288" height="120" alt="Rig logo">
</picture>
</p>

<p align="center">
  Rig is a harness: a Rust library for writing AI agents, and a coding agent built on top of it.
</p>

<p align="center">
  <a href="https://crates.io/crates/rig"><img src="https://img.shields.io/crates/v/rig.svg" alt="crates.io"></a>
  <a href="https://crates.io/crates/rig"><img src="https://img.shields.io/crates/d/rig-core.svg?label=downloads" alt="rig-core downloads"></a>
  <a href="https://docs.rs/rig"><img src="https://img.shields.io/docsrs/rig" alt="docs.rs"></a>
  <a href="https://discord.gg/playgrounds"><img src="https://img.shields.io/discord/511303648119226382?label=Discord" alt="Discord"></a>
  <a href="https://ryzome.ai"><img src="img/ryzome-badge.svg" alt="Ryzome"></a>
</p>

<p align="center">
  <a href="https://rig.rs/docs">Guides</a> ·
  <a href="https://docs.rs/rig">API reference</a> ·
  <a href="https://github.com/0xPlaygrounds/rig/blob/main/examples/README.md">Examples</a> ·
  <a href="https://github.com/0xPlaygrounds/rig/blob/main/docs/agent.md">Agent guide</a> ·
  <a href="https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-harness/PLUGINS.md">Plugin guide</a>
</p>

## The coding agent

A terminal coding agent you can take apart. Its tools, commands, sessions,
sign-in and terminal view are each a Bevy plugin, so any of them can be
turned off, replaced or added to. Change one, and `/reload` rebuilds the
agent around you while the session carries on.

```bash
cargo install rig
rig
```

It runs on Linux and macOS with Rust 1.97.1 or newer.

- `/plugins` lists the plugins and turns each one on or off.
- `rig plugin enable rig_tui::WindowPlugin` lets you open the
  same view with `rig --window`. With it enabled, bare `rig` in a desktop
  terminal opens a window too. Use `rig --terminal` to stay in the terminal.
- `/help` lists every command.
- In the terminal, drag to copy text. Double-click a word, path or URL,
  triple-click a logical line, or click four times to copy a transcript block.
- `rig -p "fix the failing test"` answers one prompt and exits. Add `--json`
  to get the run as JSON lines.
- `rig --json` stays running for a script or another agent to drive: one
  request per line on stdin, one event per line on stdout, until stdin
  closes. `rig help-agents` prints the whole protocol.
- Optional [native subagents](https://github.com/0xPlaygrounds/rig/blob/main/docs/agent/tools.md#subagents) work in the same
  session. Assign each an existing worktree with `task`'s `cwd` and use
  `/agents` to see what it is doing or send it a follow-up.

The [agent guide](https://github.com/0xPlaygrounds/rig/blob/main/docs/agent.md) covers the rest, and the
[plugin guide](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-harness/PLUGINS.md) shows how to write a plugin.

Already paying for another coding agent? The optional
[`rig-bridge`](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-bridge/README.md) plugin uses Claude Code, Codex, Grok
Build, Antigravity, Muse or Copilot CLI as a model provider, with that
program's own sign-in and no API key. Rig keeps the conversation and tools.

```bash
rig plugin enable rig_bridge::BridgePlugin
rig --model claude-code/claude-opus-5-5
```

## The library

Start with a model. Ask one question directly, keep a transcript with
`model.chat()`, or grant a Rust function as a tool with `model.with_tool`.
Switch providers by changing the model line.

```bash
cargo add rig
cargo add tokio --features macros,rt-multi-thread
```

```rust
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    let answer = model.ask("What is a fixed point?").await?;
    println!("{}", answer.output);
    Ok(())
}
```

For tools, allow the model a second call to use the result:

```rust
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};
use rig::tool::ToolExecutionError;

/// Add two numbers.
#[rig::rig_tool]
fn add(x: i64, y: i64) -> Result<i64, ToolExecutionError> {
    Ok(x + y)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Reads OPENAI_API_KEY.
    let model = OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    let response = model.with_tool(Add)
        .preamble("Use your tools to answer.")
        .max_turns(2)
        .prompt("What is 1234 + 4321?")
        .await?;
    println!("{response}");
    Ok(())
}
```

For Claude, import `rig::providers::anthropic::{self, Anthropic}` and the
model line becomes
`Anthropic::from_env()?.completion(anthropic::CLAUDE_SONNET_5_5)`. The agent
and the tool stay as they are.

For Sign in with ChatGPT inference, use
`rig::providers::chatgpt::siwc::from_env()` with `CHATGPT_SIWC_ACCESS_TOKEN`.
Your application must obtain and refresh the token through
[OpenAI's sign-in flow](https://developers.openai.com/siwc/token-sharing-open-source/sign-in).

- Prepare documents with `EmbeddingBatch::new(documents)?`. Extraction errors are local and send no requests. Use `batch.in_memory_index(model).await?` for a searchable index with automatic IDs or `batch.in_memory_index_with_id(model, |doc| doc.id.clone()).await?` for custom IDs. Both reuse the model for queries. For separate document and query models or another store, get the vectors with `batch.embed(model).await?`.
- A dozen vector stores behind one interface. Pass `rig::vector_store::VectorSearchRequest::new("guide", 5)` to `top_n_ids` for the five nearest matches.
- `.tool(...)` queues typed tools, runtime callbacks or existing registrations. The builder registers them at `.build()` or `.prompt(...)`. [`DynamicTool::typed`](https://github.com/0xPlaygrounds/rig/blob/main/examples/agent_with_tools/src/main.rs) derives the parameter schema from the callback argument.
- Import `rig::ModelExt` for direct `model.ask(input).await?` and `model.extract::<T>(input).await?` without an agent. Use `model.instruct(system).prompt(input).await?` for one agent run or `model.instruct(system).build()` for reuse. Use `.prompt(input).stream()` for tool events and retry boundaries.
- Use `model.drive(&mut run, &spec, &definitions).await?` for [externally answered tool calls](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-agent/README.md#the-run-protocol). A definition advertises work without granting the model a local executor. A call marked as cut off never gets an execution ticket, even when its arguments parse.
- Use `model.chat()` or `builder.build_chat()` for [local chat](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-agent/README.md#local-chat) across text, typed and streamed prompts. Explicit history takes precedence over automatic memory.
- Use `.max_turns(n)` on either the builder or a prompt. [Shared settings](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-agent/README.md#reusable-settings) let one policy configure either stage.
- Agents with tools, streaming and typed hooks. `rig::tool::Review` lets a supervisor answer once before a deadline, even when the agent is paused.
- Completion, embedding, transcription, audio and image models. Build media requests directly, for example `rig::image_generation::ImageGenerationRequest::new("A lake").width(512).height(512)`.
- `Streamed::partial()` keeps the latest usage published to an interrupted completion stream. Uncommitted attempts stay private. `Streamed::finish_with_omitted_retry_delay` reports when the driver skipped a retry because its delay would reach or exceed the total deadline.
- In live voice sessions, pass both `reply` and `call` from `LiveEvent::ToolCall` to `LiveControl::ToolResult`. `LiveEvent::ToolCallEnded` reports when the result is queued locally or the call closes without one.
- OpenTelemetry GenAI conventions.
- `rig-core` and `rig-agent` build for browser WASM.

Integrations such as vector stores, local models and saved conversations are
Cargo features, for example `cargo add rig --features memory,fastembed`.
[docs.rs lists every feature](https://docs.rs/crate/rig/latest/features).
For Qdrant and other vector stores, see [rig-vector-stores](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/README.md).
For scoped SQLite or PostgreSQL sessions, see [rig-memory](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-memory/README.md)
and the [rig-ecs persistence guide](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-ecs/README.md#rig-ecs).

On native targets, `websocket` exposes `rig::tungstenite::TungsteniteClient`
with rustls. `websocket-native-tls` adds native TLS alongside rustls. For
websockets without reqwest or with native TLS alone, use
[rig-http](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-http/README.md#native-websockets) directly.

## Community

Ask questions on [Discord](https://discord.gg/playgrounds).
[CONTRIBUTING.md](https://github.com/0xPlaygrounds/rig/blob/main/CONTRIBUTING.md) says how to contribute, and
[awesome-rig](https://github.com/0xPlaygrounds/awesome-rig) lists projects
built on Rig.

Rig is pre-1.0, so releases break APIs. The [changelog](https://github.com/0xPlaygrounds/rig/blob/main/CHANGELOG.md) and
[migration notes](https://github.com/0xPlaygrounds/rig/blob/main/MIGRATING.md) say what changed. Rig is MIT licensed.

<p align="center">
<a href="https://playgrounds.network/"><img src="img/built-by-playgrounds.svg" alt="Built by Playgrounds" width="30%"></a>
</p>
