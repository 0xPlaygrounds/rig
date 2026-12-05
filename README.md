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
  Build LLM applications in Rust, and a terminal coding agent built with it.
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
  <a href="examples">Examples</a> ·
  <a href="docs/agent.md">Agent guide</a> ·
  <a href="crates/rig-harness/PLUGINS.md">Plugin guide</a>
</p>

## The coding agent

```bash
cargo install rig
rig
```

The first `rig` builds the agent, which takes several minutes, and opens it.
It needs Rust 1.97.1 or newer and runs on Linux and macOS.

- `/plugins` lists the plugins and turns each one on or off.
- `/login` signs in or saves an API key. An exported key such as
  `OPENAI_API_KEY` works too.
- `/help` lists every command.
- `/reload` rebuilds the agent with your changes and keeps the session.
- `/update` updates rig and restarts it on the same session.
- `rig -p "fix the failing test"` answers one prompt and exits. Add `--json`
  to get the run as JSON lines.
- `rig --json` stays running for a script or another agent to drive: one
  request per line on stdin, one event per line on stdout, until stdin
  closes. `rig help-agents` prints the whole protocol.

Its tools, commands, sessions, sign-in and terminal view are each a Bevy
plugin, so any of them can be turned off, replaced or added to. The
[agent guide](docs/agent.md) covers the rest, and the
[plugin guide](crates/rig-harness/PLUGINS.md) shows how to write one. Both
describe `main`; each release's guide is on its tag, such as
[0.47.0's](https://github.com/0xPlaygrounds/rig/blob/v0.47.0/docs/agent.md).

Already paying for another coding agent? The optional
[`rig-bridge`](plugins/rig-bridge) plugin uses Claude Code, Codex, Grok
Build, Antigravity, Muse or Copilot CLI as a model provider, with that
program's own sign-in and no API key. Rig keeps the conversation and tools.

```bash
rig plugin enable rig_bridge::BridgePlugin
rig --model claude-code/claude-opus-5-5
```

## The library

```bash
cargo add rig
cargo add tokio --features macros,rt-multi-thread
```

```rust
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Reads OPENAI_API_KEY.
    let model = OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    let agent = AgentBuilder::new(model)
        .preamble("You are a comedian.")
        .build();

    let response = agent.prompt("Entertain me!").await?;
    println!("{}", response.output());
    Ok(())
}
```

- Over 20 model providers and a dozen vector stores behind one interface.
- Agents with tools, streaming and typed hooks.
- Completion, embedding, transcription, audio and image models.
- OpenTelemetry GenAI conventions.
- `rig-core` and `rig-agent` build for browser WASM.

Integrations such as vector stores, local models and saved conversations are
Cargo features, for example `cargo add rig --features memory,fastembed`.
[docs.rs lists every feature](https://docs.rs/crate/rig/latest/features).

## Community

Ask questions on [Discord](https://discord.gg/playgrounds).
[CONTRIBUTING.md](CONTRIBUTING.md) says how to contribute, and
[awesome-rig](https://github.com/0xPlaygrounds/awesome-rig) lists projects
built on Rig.

Rig is pre-1.0, so releases break APIs. The [changelog](CHANGELOG.md) and
[migration notes](MIGRATING.md) say what changed. Rig is MIT licensed.

<p align="center">
<a href="https://playgrounds.network/"><img src="img/built-by-playgrounds.svg" alt="Built by Playgrounds" width="30%"></a>
</p>
