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
- `/help` lists every command.
- `rig -p "fix the failing test"` answers one prompt and exits. Add `--json`
  to get the run as JSON lines.
- `rig --json` stays running for a script or another agent to drive: one
  request per line on stdin, one event per line on stdout, until stdin
  closes. `rig help-agents` prints the whole protocol.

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

One interface over more than 20 model providers. Give an agent a plain Rust
function as a tool, and switch providers by changing the model line.

```bash
cargo add rig
cargo add tokio --features macros,rt-multi-thread
```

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
    let agent = AgentBuilder::new(model)
        .preamble("Use your tools to answer.")
        .tool(Add)
        .build();

    // One model call to pick the tool, one to use its result.
    let response = agent.prompt("What is 1234 + 4321?").max_turns(2).await?;
    println!("{}", response.output());
    Ok(())
}
```

For Claude, import `rig::providers::anthropic::{self, Anthropic}` and the
model line becomes
`Anthropic::from_env()?.completion(anthropic::CLAUDE_SONNET_5_5)`. The agent
and the tool stay as they are.

- A dozen vector stores behind one interface.
- Agents with tools, streaming and typed hooks.
- Completion, embedding, transcription, audio and image models.
- OpenTelemetry GenAI conventions.
- `rig-core` and `rig-agent` build for browser WASM.

Integrations such as vector stores, local models and saved conversations are
Cargo features, for example `cargo add rig --features memory,fastembed`.
[docs.rs lists every feature](https://docs.rs/crate/rig/latest/features).

## Agent skills

This repo ships an agent-agnostic skills marketplace for coding agents that
read [`.agents/plugins/marketplace.json`](.agents/plugins/marketplace.json).
It lists one plugin, `rig`, with skills for library usage (agents, providers,
tools, RAG, extractors), MCP client wiring, and writing Bevy plugins for the
`rig` coding agent.

```sh
# Point your agent at this checkout or clone, add the marketplace, then install
# rig@rig-agent-marketplace
```

Codex and Claude Code manifests are included for those agents
(`.codex-plugin/`, `.claude-plugin/`). From the root of a checkout containing the marketplace files:

```sh
codex plugin marketplace add ./
codex plugin add rig@rig-agent-marketplace

claude plugin marketplace add ./
claude plugin install rig@rig-agent-marketplace
```

Manual: copy the folders under [`skills/`](skills/) into your agent's skills
directory.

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
