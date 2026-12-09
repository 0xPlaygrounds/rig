# Files

Part of the [agent guide](../agent.md).

Every file rig keeps for itself lives under `RIG_HOME`, the home, which
defaults to `~/.rig`. Several `rig` processes can share one home. Set `RIG_HOME` to put
everything elsewhere, for example under a cache directory.

## Home and project

The project is the directory rig finds from where you start it
([The project](context.md#the-project)). Some things are read from the
home, some from the project, some from both:

| What | Home | Project |
| --- | --- | --- |
| Plugins (`[plugins]`) | `RIG_HOME/settings.toml` | no |
| Model and reasoning (`[model]`) and other settings | `RIG_HOME/settings.toml` | no: a project has no settings |
| Instructions | `RIG_HOME/AGENTS.md` | `AGENTS.md` from the working directory up to the project root |
| Skills | `RIG_HOME/skills`, `~/.agents/skills` | `.rig/skills` and `.agents/skills` from the working directory up to the project root |
| MCP servers, with the optional `rig-mcp-client` plugin | `RIG_HOME/mcp.json` | `.rig/mcp.json` |
| Sign-in, sessions, builds | `auth/`, `sessions/`, `target/` | no |

### A home per project

Plugins are compiled into one agent per home, so a repository you clone
cannot name crates for rig to build. To use other plugins for a project,
give it its own home.

A second home has its own sign-in, sessions and build, a few gigabytes.
With [direnv](https://direnv.net), an `.envrc` in the project sets it
whenever you enter the directory:

```bash
# .envrc
export RIG_HOME="$HOME/.rig-homes/myproject"
```

- Keep the home outside the repository, so the build is not in your
  working tree.
- Run `direnv allow` once. Then `rig plugin enable <type>` there changes
  only that home.
- An exported provider key works in every home. A `/login` is per home.

## The home directory

### Files you edit

| Path | What it holds |
| --- | --- |
| `settings.toml` | The one file you edit: which plugins run (`[plugins]`), the model a new session starts with (`[model]`), and settings, such as `[remote.hosts]`, `[traffic]` and `[activity]`. |
| `AGENTS.md`, `skills/` | Your own instructions and skills, read in every project. A new home gets the `writing-rig-plugins` skill once. |
| `plugins/` | The plugin crates `rig plugin new` makes. |
| `mcp.json` | The MCP servers of the optional `rig-mcp-client` plugin, in every project, with its locks `mcp.lock` and `mcp-approvals.lock`. |
| `.cargo/config.toml`, `rust-toolchain.toml` | Optional. cargo settings and the toolchain for rig's builds ([Faster builds](builds.md#faster-builds)). |

`settings.toml` is checked at start:

- A file that cannot be read or is not TOML refuses the start.
- A table that does not read, such as one with a misspelled key, refuses
  the start and names the key.
- A table no enabled plugin reads gets a notice at startup, and the agent
  still starts. The notice is an error, with a "did you mean" hint, when the
  name looks like a misspelling of a table, such as `[trafic]`.

The settings tables this guide describes:

| Table | Where it is described |
| --- | --- |
| `[plugins]` | [Plugins](plugins.md#settingstoml) |
| `[model]` | [Models](models.md#what-a-new-session-starts-with) |
| `[login]` | [Models](models.md#signing-in) |
| `[status]` | [The terminal view](terminal.md#hiding-parts) |
| `[activity]` | [The terminal view](terminal.md#other-rows-and-marks) |
| `[budget]` | [Budget](terminal.md#budget) |
| `[fold]` | [Folded output](terminal.md#folded-output) |
| `[compaction]` | [Context](context.md#compaction) |
| `[retry]`, `[tools]` | [Context](context.md#retries) |
| `[remote.hosts]` | [Remote hosts](tools.md#remote-hosts) |
| `[subagents]` | [Subagents](tools.md#subagents) |
| `[helpers]` | [Helpers](scripting.md#helpers) |
| `[steel]` | [Code mode](plugins.md#limits) |
| `[traffic]` | The [`rig-traffic` README](../../plugins/rig-traffic) |

### Sign-in and sessions

| Path | What it holds |
| --- | --- |
| `auth/` | `/login`'s credentials: `chatgpt.json` and the API keys in `keys/`. |
| `sessions/<id>/` | A session: the agent logs in `logs/`, the name `/name` gave it in `name`, its working directory in `directory`, and `files/`. |
| `sessions/<id>/files/` | `meta.json`, the images in `blobs/`, the effect log `effects.jsonl` with `EffectLogPlugin`, opt-in `traffic.jsonl` with `TrafficPlugin`, and plugins' files. |
| `sessions/<id>/spill/` | The whole output of a `shell` call that was cut. |
| `sessions/<id>/images/` | The images pasted into the input. |
| `sessions/<id>/agent.log` | The session's agent log. |
| `sessions/<id>/saved`, `started`, `launcher.lock` | Empty markers: the session is saved, an agent started in it, and the lock the launcher running it holds. |
| `names.lock` | Held while a rig checks and writes a session's name, so two never take one. |
| `data/` | Plugins' data across sessions and projects. |
| `projects/` | Plugins' data per project, such as the prompt history `projects/<name>-<key>/tui/history.jsonl`. |

### Builds

| Path | What it holds |
| --- | --- |
| `project/` | The generated agent project, regenerated before each build. |
| `project/prebuilt` | The prebuilt agent wrapper script. |
| `safe-project/` | The generated default-plugins project for `rig --safe`, apart from `project/`. |
| `safe-project/prebuilt` | The prebuilt agent wrapper script for safe mode. |
| `target/` | cargo's build of the agent project, a few gigabytes (only populated when Cargo builds run). |
| `bin/` | The builds, listed below. |
| `build.log` | The last build's whole output. |
| `safe-build.log` | The last `rig --safe` build's whole output. |
| `run/<pid>/` | One per running `rig`, named by its process id: its lock, the process groups its agent started, the builds it holds, and `agent.log` when a run with no saved session failed. |

What `bin/` holds:

| Name | What it is |
| --- | --- |
| `agent-<version>` | The prebuilt agent binary for that version. |
| `good` | The last build that started. |
| `staged` | A new build waiting for the next start. |
| `staged-<session>` | A build made for one session's `rig` by its start or its `/reload`. |
| `rejected` | The stamp of a build that stopped before it was ready, which starts skip until it changes. |
| `described/` | What each build reported about itself. |
| `lock` | The build lock. |
| `safe` | The build `rig --safe` starts. |
| `safe.version` | The launcher version and source the safe build was built by. |

### Installer locations

The GitHub release installer puts the launcher at `~/.local/bin/rig` and
the prebuilt agent at `~/.local/libexec/rig/agent-<version>`. Passing
`--root <root>` puts them under `<root>/bin/rig` and
`<root>/libexec/rig/agent-<version>`.

## What rig cleans up

Rig cleans up after itself in these places only.

**Rewritten by builds**

- `project/` is rewritten by every build of your plugins, and
  `safe-project/` by every `rig --safe` build.
- `build.log` is rewritten by every build of your plugins.
- `safe-build.log` is rewritten by every safe build that runs. With rig
  from crates.io a current safe build is started as it is. A safe build
  that succeeds rewrites `bin/safe` and `safe.version`.

**Removed when a rig exits**

- A `rig` removes its `run/<pid>/` when it exits. The next start removes
  those of a `rig` that was killed.
- The `run/<pid>/agent.log` of a run that failed, or that a signal ended
  before its session was saved, is kept until you delete it, unless
  the `rig` went back to another session and said why there.
- The next start after a session's `rig` is gone removes its
  `staged-<session>`.
- `described/` keeps only the reports of builds in `bin/` or held by a
  running `rig`.

**Removed with a session**

- A session that logged nothing is removed when it ends, with its `spill/`
  and `images/`. Its `agent.log` moves to `run/<pid>/` if the run failed.

Nothing else is removed on its own:

- `target/` keeps the builds of earlier versions.
- Saved sessions, `data/` and `projects/` stay.

A plugin can delete a saved session for you. A delete a crash cut short
finishes at the next start. Remove a session's directory only when no `rig`
runs it.

## Freeing space

`du -sh ~/.rig/*`, or the same for your `RIG_HOME`, shows what each
directory takes.

Deleting `target/` while no `rig` is building frees most of the space. The
next start then builds the agent from scratch, which takes minutes.
