# The rig coding agent

`rig` is a terminal coding agent. It is a Bevy app built on the
[`rig-harness`](../crates/rig-harness) crate, and every part of it but the
harness is a plugin that you can turn off, replace or add to.

This page gets you running. The pages it links to cover each part in full.

## Install and run

```bash
curl -fsSL https://github.com/0xPlaygrounds/rig/releases/latest/download/install.sh | sh
rig
```

Or install with Cargo: `cargo install rig`.

1. A prebuilt binary opens immediately with no Rust or build. Cargo builds
   the agent on the first run (several minutes) only when installed with
   `cargo install` or when third-party plugins or `rig-inspect` are on;
   later starts rebuild only what changed.
2. `/login` signs in with a ChatGPT plan or saves a provider's API key. Or
   export a key, such as `OPENAI_API_KEY`, before starting `rig`.
3. `/model` picks a model.
4. Type a prompt and press Enter. `/help` lists the commands.

`rig -p "fix the failing test"` answers one prompt without the terminal view
and exits.

The agent runs on Linux and macOS (Windows is not supported). Built-in
plugins run without Rust; Rust 1.97.1 or newer is required for third-party
plugins, `rig-inspect`, or building from a checkout.

### Which version this describes

The installer and `cargo install rig` install the latest release. This
guide describes the branch or tag you read it on, and `main` can be ahead
of the release. Each release's guide is on its tag, at
`https://github.com/0xPlaygrounds/rig/blob/v<version>/docs/agent.md`.

To install `main`, build the launcher from a checkout. `--force` replaces a
`rig` installed by another crate or source:

```bash
git clone https://github.com/0xPlaygrounds/rig && cd rig
cargo install --locked --force --path .
```

## The guide

| Page | What it covers |
| --- | --- |
| [Models and sign-in](agent/models.md) | `/model`, `/effort`, `/login`, API keys, the ChatGPT plan, local servers |
| [The terminal view](agent/terminal.md) | Typing, keys, the status line, steering a running turn, attachments, copying |
| [Sessions](agent/sessions.md) | Resuming, naming, forks and rewind, redaction, what survives a quit or a crash |
| [Context](agent/context.md) | The project, `AGENTS.md`, skills, compaction, retries, what to do when rig seems stuck |
| [Tools and subagents](agent/tools.md) | The default tools, background jobs, remote hosts, subagents |
| [Scripting](agent/scripting.md) | `rig -p`, exit codes, `--json`, resuming from a script, helpers |
| [Plugins](agent/plugins.md) | `settings.toml`, `rig plugin`, `/plugins`, the optional plugins, code mode |
| [Updating and building](agent/builds.md) | `rig update`, `/reload`, build failures, safe mode, faster builds, running from a checkout |
| [Files](agent/files.md) | What lives in `RIG_HOME`, what is per project, what rig cleans up |

To write a plugin, read the
[plugin guide](../crates/rig-harness/PLUGINS.md).

## Commands at a glance

These are the commands this guide mentions. `/help` lists every command the
plugins you have on provide.

| Command | What it does | More |
| --- | --- | --- |
| `/help` | Lists the commands | |
| `/login`, `/logout` | Sign in, save or remove an API key | [Models](agent/models.md#api-keys) |
| `/model`, `/effort` | Pick a model and its reasoning setting | [Models](agent/models.md) |
| `/usage` | Break down tokens and cost | [Terminal view](agent/terminal.md#the-status-line) |
| `/new`, `/quit`, `/name` | Start, end or name a session | [Sessions](agent/sessions.md) |
| `/resume` | List earlier sessions and resume one | [Sessions](agent/sessions.md) |
| `/compact` | Summarize the older messages now | [Context](agent/context.md#compaction) |
| `/skill:<name>` | Send a skill with your message | [Context](agent/context.md#skills) |
| `/plugins` | Turn plugins on and off | [Plugins](agent/plugins.md#plugins-in-the-agent) |
| `/reload` | Rebuild the agent and keep the session | [Building](agent/builds.md#reload) |
| `/update` | Install the new version and restart | [Building](agent/builds.md#update) |

Optional plugins add more, such as `/fork` and `/agents`
([forks](agent/sessions.md#forks-and-rewind)), `/budget`
([budget](agent/terminal.md#budget)), `/mcp` and `/watch`
([optional plugins](agent/plugins.md#optional-plugins)).

## How it is put together

The `rig` command, the `rig` crate's binary, is the launcher. For built-in
plugins other than `rig-inspect`, it runs the prebuilt agent shipped
alongside the launcher. For extra plugins, `rig-inspect`, or checkout
installs, it generates a small Cargo project for the agent with the plugins
you turned on in `settings.toml`, builds it and runs it.

- The harness, the session and the launcher protocol, is
  [`rig-harness`](../crates/rig-harness).
- The coding tools come from [`rig-tools`](../crates/rig-tools), usable by
  any rig agent.
- The kernel is [`rig-ecs`](../crates/rig-ecs): agents, turns and tool calls
  as Bevy entities, one recorded effect path and session logs. Use it to
  build your own harness.
