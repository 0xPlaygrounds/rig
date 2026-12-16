# Plugins

Part of the [agent guide](../agent.md). This page covers turning plugins on
and off and adding other people's. To write one, read the
[plugin guide](../../crates/rig-harness/PLUGINS.md).

## What a plugin is

Plugins are Bevy plugins. Everything but the harness (the session and the
launcher protocol) is one: the project context, models, sign-in, sessions,
compaction, usage, activity, each tool, `@path` attachments, `/reload`,
`/update`, `/plugins`, the commands, `--print` and the terminal view.

Each comes from a plugin crate in [`plugins/`](../../plugins), most from
[`rig-basics`](../../plugins/rig-basics), so any of them can be turned off
or replaced. `rig plugin list` lists them, and the
[`rig-basics` README](../../plugins/rig-basics/README.md) lists its modules.

The agent is built with exactly the plugins that are on, which it adds as
one Bevy `PluginGroup`. So turning a plugin on or off, or changing an
`extra` crate, rebuilds the agent at the next start or `/reload`. Only the
generated crate compiles again, and a plugin's own crate the first time it
is on. Turning the terminal view on or off also rebuilds `rig-basics` and
what depends on it.

Only your `settings.toml` says which plugins run. A helper, `/reload` and
anything else a session starts run the same home's build, as the settings
are then.

## Quick reference

| Task | In a shell | In the agent |
| --- | --- | --- |
| See the plugins | `rig plugin list` | `/plugins` |
| Turn one on or off | `rig plugin enable <type>`, `rig plugin disable <type>` | `/plugins`, then Enter on its row |
| Go back to rig's defaults | | `/plugins defaults` |
| Start a plugin crate of your own | `rig plugin new hello` | |
| Add or remove someone else's | `rig plugin add`, `rig plugin remove` | |
| Check the list | `rig plugin check`, `rig plugin check --build` | |
| Apply the changes | `rig`, or `rig build` | `/reload` |

## settings.toml

`$RIG_HOME/settings.toml` is the one file you edit. Its `[plugins]` table
holds only your changes to rig's built-in list, so a plugin rig adds to its
defaults later reaches you without a change:

```toml
[plugins]
enable  = ["rig_basics::budget::BudgetPlugin"]
disable = ["rig_basics::skills::SkillsPlugin"]
off     = ["rig-basics/sessions"]  # branches: a crate, or one of its areas

[[plugins.extra]]                 # a crate that is not rig's
crate = "hello"                   # the package name
path = "plugins/hello"            # relative to RIG_HOME; or git = "..." (branch, rev), or version = "..."
plugin = "hello::HelloPlugin"     # implements Plugin + Default
```

### The tree

The plugins form a tree.

- Each crate is a branch, such as `rig-tui`.
- Each area in a crate is a branch too. An area is the module under the
  crate's root in a plugin's type path, so
  `rig_basics::sessions::forks::ForksPlugin` is in `rig-basics/sessions`.
- A plugin at a crate's root, such as `rig_basics::BasicCommandsPlugin`, is
  in no area.
- Moving a plugin to another module changes its area.

A plugin runs when its own choice is on and no branch in `off` holds it.
Its own choice is rig's default, then `disable`, then `enable`.

Turning a branch back on takes it out of `off`, so each of its plugins
comes back as you left it. A plugin rig adds to an off branch later stays
off.

### Plugins that depend on others

A plugin another adds in its own `build` runs whatever its choice.
Subagents adds Approvals, and Budget and Helpers add Usage.

Some plugins do nothing without another:

| Plugin | Does nothing without |
| --- | --- |
| Folded output, the status line, Key hints, the terminal title | The terminal view |
| The working animation | Activity and the terminal view |
| MCP approval | MCP servers |

With the terminal view off, rig builds none of the plugins of `rig-tui`,
such as the status line, Key hints and the terminal title.

### Mistakes in the file

Rig refuses a mistake in this file, naming it, and starts no agent until it
is fixed, because a build from before was built from other settings. These
are refused:

- a plugin or branch rig does not know,
- a branch in `enable` or `disable`,
- a plugin in `off`,
- an `extra` path that holds no crate,
- a file that is not TOML,
- a `RIG_SOURCE` that is not a rig checkout.

`rig plugin disable <name>` takes the name out of each list that cannot
hold it and changes nothing else.

A build that cargo cannot resolve or compile is different. It starts the
previous build, whose conversation is told why. Under `rig -p` it refuses
on stderr instead, with rig's explanation (such as a plugin's Bevy pin, by
file and line), else cargo's errors, and the path of the build log.
[Updating and building](builds.md#when-a-build-fails) says more.

Other tables in the file are settings. A table that does not read, such as
one with a misspelled key, refuses the start and names the key
([Files](files.md#the-home-directory)).

## The rig plugin command

### list, enable and disable

`rig plugin list` shows the tree: each crate, in it each area of more than
one plugin or in `off`, and each plugin, `on` or `off`, with what it adds.
A branch in `off` says so, and a plugin it keeps off says "off with its
branch".

It shows what the settings choose. Plugins can turn on others while rig
runs, and `/plugins`, while it is on, shows what runs.

`rig plugin enable <type>` and `rig plugin disable <type>` change
`[plugins]`, keeping every comment.

- Given a branch, such as `rig-basics/sessions`, they take it out of or put
  it in `off`.
- Turning off a branch that holds an essential plugin warns.
- Turning on a plugin a branch keeps off names that branch.

### new

`rig plugin new hello` makes that crate in `$RIG_HOME/plugins/hello`,
outside any workspace, and adds its `[[plugins.extra]]`, checked before
`settings.toml` is written. The `src/lib.rs` it writes is a working,
commented slash command.

### add and remove

`rig plugin add` adds another crate's plugin as its `[[plugins.extra]]`
table, keeping every comment, and `rig plugin remove` takes it out again:

```sh
rig plugin add my_save::SavePlugin --path ./save          # a local crate
rig plugin add my_save::SavePlugin --git https://example.com/save.git --branch main
rig plugin add my_save::SavePlugin --version 0.2          # from crates.io
rig plugin remove my_save::SavePlugin
```

- `--git` takes `--branch` or `--rev`.
- A relative `--path` is read against the directory you run it in and
  written as its full resolved path, since `settings.toml` reads relative
  paths against `RIG_HOME`.
- The package is the one at `--path`, else the type path's first segment
  (`my_save`). `--crate my-save` names a git or crates.io package whose
  name has a `-`.
- A plugin type the file has already, a second source, or a path that holds
  no crate is refused and the file stays as it was.

`remove` takes the comment lines right above the table with it, but not
those past a blank line. It also takes the type out of `enable` and
`disable`. It leaves the crate's files where they are, also for a crate
`rig plugin new` made.

### check

`rig plugin check` checks the list.

With `--build` it also builds the agent with its plugins in
`$RIG_HOME/target` without staging it. It then:

- names the plugins whose systems in one agent-loop stage use the same data
  with no order between them. A debug build of the agent warns of those at
  start.
- fails on a settings table the built plugins would refuse at start, such
  as a key no plugin reads any more, and says which key to delete.

## Plugins in the agent

`/plugins` reads `settings.toml` itself and opens at once as a folded tree:
the crates at the top, rig-basics' areas under it (such as `sessions` and
`coding_tools`), and each plugin by a short name, such as "Terminal view".
Your extras come last, by crate. A crate or an area of one plugin is that
plugin's row, unless `off` names it.

### Moving around

- → opens the highlighted branch. ← closes it, or goes up from a plugin to
  its branch.
- Typing finds plugins in folded branches too and shows them under their
  branch, by name or type path.

### What a row shows

- A plugin's tick is its own choice.
- A branch's tick says it is out of `off`. A branch with some of its
  plugins on shows `[~]`.
- Each plugin shows its state: on, off, or "off with its branch" when a
  branch in `off` holds it. Any of these comes with "next reload" while the
  running agent differs.
- A plugin another running plugin added shows "on, added by" that one, such
  as "on, added by Subagents".
- A row that differs from `settings.toml` shows `+ on` or `- off`, also a
  plugin that goes or comes with its branch. The list counts the changes.

The pane beside the list shows more about the highlighted row:

- **For a plugin:** its area, crate, type path (what `settings.toml` and
  `rig plugin enable` take), default, state in `settings.toml`, whether it
  runs now, what an essential one takes away when off, and what it adds.
- **For a branch:** the state its tick box shows, what Enter does there, an
  unticked branch above it, and then which plugins it holds.

### What Enter does

| On | Enter |
| --- | --- |
| A plugin | Ticks and unticks its own choice. On a plugin of an off branch it changes only that plugin. |
| A branch that is `[x]` or `[~]` | Puts it into `off`, each plugin keeping its own choice. |
| An unticked branch | Ticks the branch again, which takes it out of `off`. |
| A ticked `[ ]` branch, whose plugins are all unticked or held off by a branch | Ticks everything under it. |

### Leaving

Esc leaves. With changes, it first names:

- what turns on and off. A plugin turned on under an off branch
  "stays off with its branch".
- the plugins that go with a branch,
- what an essential plugin, such as `/plugins` itself, takes away, with
  every `rig plugin enable` command that brings it back,
- the plugins ticked on that this machine cannot build, which stay off.

Then it asks:

| Choice | What it does |
| --- | --- |
| Reload now | Writes the changes, then rebuilds and restarts once no turn runs. A failed build keeps the running one. Offered only when the Reload plugin is on and the `rig` launcher started rig. Otherwise it says which is missing. |
| Later, at the next start | Writes the changes. |
| Keep editing (Esc too) | Goes back to the list with the ticks. |
| Leave without writing | Drops the changes. |

Either of the first two writes every change into `settings.toml` in one
edit, or none when one is refused.

### Defaults, and without a terminal

`/plugins defaults` asks the same about going back to rig's defaults, with
every branch of `off` turned back on. "Keep editing" keeps those branches
for when you leave.

Without a terminal:

- `/plugins` prints each plugin's name, type path and state.
- `/plugins defaults` asks nothing and prints the `rig plugin enable` and
  `rig plugin disable` commands that do it from a shell. When there is
  something to go back to, `rig -p "/plugins defaults"` exits 2.

When `settings.toml` does not read, `/plugins` names the file, the error
and its fix instead of opening.

While the status line is on, `/plugins` also lists its parts
([Hiding parts](terminal.md#hiding-parts)).

## Writing a plugin

A plugin crate depends on `rig-harness`, and on another plugin crate whose
types it uses, such as `rig-tui` for a terminal panel. It registers tools,
slash commands, transcript render systems, terminal panels or a window the
way the built-in ones do, never by editing rig's crates.

The [plugin guide](../../crates/rig-harness/PLUGINS.md) has the basics,
with links to a working example of each kind. `rig plugin new` gives you a
working crate to start from.

When rig sets up a new home, at its first build, it writes the
`writing-rig-plugins` skill to
`$RIG_HOME/skills/writing-rig-plugins/SKILL.md` unless a file is there, so
the agent finds it (`/skill:writing-rig-plugins`). It names
`rig plugin new`, the plugin guide and the plugin examples. Rig never
writes it again: an edited or deleted skill stays that way.

## Optional plugins

These are off by default unless the table says otherwise. Each README has
the details.

| Plugin | Turn on with `rig plugin enable` | What it adds |
| --- | --- | --- |
| [`rig-bridge`](../../plugins/rig-bridge) | `rig_bridge::BridgePlugin` | `claude-code/*`, `grok-build/*`, `antigravity/*`, `codex/*`, `muse/*` and `copilot-cli/*` models, answered by the Claude Code, Grok Build, Antigravity, Codex, Meta AI Muse and GitHub Copilot programs with the sign-ins those programs already have. Each program is run for inference alone, without its own tools, instructions or memory, and calls rig's tools, which rig runs. Its README says what each program is left with. |
| [`rig-mcp-client`](../../plugins/rig-mcp-client) | `rig_mcp_client::McpPlugin` | The tools of MCP servers, stdio or streamable HTTP, named in `$RIG_HOME/mcp.json` and in the project's `.rig/mcp.json`, which start with no question. Its README covers the file format, `/mcp`, `--tools`, which can name an MCP server's tools in every front, and `approval::McpApprovalPlugin`, which asks before a project's server starts. |
| [`rig-acp`](../../plugins/rig-acp) | `rig_acp::AcpPlugin` | `rig acp`, which serves the Agent Client Protocol on stdin and stdout, so an editor such as Zed uses rig's models, tools, sessions and slash commands. Its README has the editor's settings. |
| [`rig-rust-codemode`](../../plugins/rig-rust-codemode) | `rig_rust_codemode::RustCodeModePlugin` | `cargo` runs project commands or persistent Rust utilities with tool calls and optional [joined teams](tools.md#subagents). Not sandboxed. |
| [`rig-steel`](../../plugins/rig-steel) | `rig_steel::SteelPlugin` | [Code mode](#code-mode): a `run_steel` tool whose program calls the model's tools. |
| [`rig-watch`](../../plugins/rig-watch) | `rig_watch::WatchPlugin` | The `watch` tool and `/watch`. The agent says which files it waits on and is woken when one changes, and every few minutes while none does, until it says it is done. |
| [`rig-db-sessions`](../../plugins/rig-db-sessions) | `rig_db_sessions::DbSessionsPlugin` | Sessions kept in a SQLite file or a Postgres database, named with `--session-db` or `[db_sessions]` in `settings.toml`. A password is taken only from a secret, `PGPASSWORD` or `~/.pgpass`. Nothing changes until a database is named. |
| [`rig-hidden-desktop-wayland`](../../plugins/rig-hidden-desktop-wayland) | `rig_hidden_desktop_wayland::HiddenDesktopWaylandPlugin` | The `desktop` and `screen` tools and `/desktop` (Linux). Launches and drives GUI apps and disposable Firefox profiles on an isolated headless Wayland desktop with persistent virtual input, inline PNG screenshots, and crash-safe teardown. |
| [`rig-inspect`](../../plugins/rig-inspect) | `rig_inspect::InspectPlugin` | The `inspect` tool, with which the agent reads its own Bevy world, read-only. |
| [`rig-linear`](../../plugins/rig-linear) | `rig_linear::LinearPlugin` | Shows a run on a Linear issue as an agent session: its plan, notes, tool calls and result. The people watching can write to the agent or stop it from the session, through the Linear webhooks a port of the run takes, and `--linear-claim` delegates the issue to the app and starts it. It sends nothing without a token and `--linear-issue` or `--linear-session`. Its README lists the secrets, settings, plan file and the webhooks it takes. |
| [`rig-devlog`](../../plugins/rig-devlog) | `rig_devlog::DevlogPlugin` | Persists cross-session devlogs and ordered task checklists under an out-of-band Git ref (`refs/rig/devlog/<ISSUE>` by default) plus uncommitted edits as Git WIP commits under `refs/rig/devlog-wip/<ISSUE>`, restoring saved branches and WIP changes onto clean checkouts on resume and syncing with `SessionPlan` and `SessionLink`. Its README lists the `[devlog]` settings and `RIG_DEVLOG_*` environment variables. |
| [`rig-fold`](../../plugins/rig-fold) | `rig_fold::FoldPlugin` | [Folded output](terminal.md#folded-output) in the terminal view. |
| [`rig-traffic`](../../plugins/rig-traffic) | On by default | Optionally records provider HTTP exchanges in the session's `traffic.jsonl`. Its README covers `--traffic-log`, persistent settings, transport coverage, and joining traffic with the separately enabled effect log. |

Some of `rig-basics`' own optional plugins:

| Plugin | Type path | Where it is described |
| --- | --- | --- |
| Subagents | `rig_basics::subagents::SubagentsPlugin` | [Subagents](tools.md#subagents) |
| Review desk | `rig_basics::review_desk::ReviewDeskPlugin` | [Read-only review workflows](tools.md#review-workflows). Adds Subagents. |
| Forks | `rig_basics::sessions::forks::ForksPlugin` | [Forks and rewind](sessions.md#forks-and-rewind) |
| Redaction | `rig_basics::redact::RedactPlugin` | [Redaction](sessions.md#redaction) |
| Budget | `rig_basics::budget::BudgetPlugin` | [Budget](terminal.md#budget) |
| Helpers | `rig_basics::helpers::HelpersPlugin` | [Helpers](scripting.md#helpers) |
| Effect log | `rig_basics::telemetry::effect_log::EffectLogPlugin` | [Files](files.md#sign-in-and-sessions) |

## Code mode

[Rust code mode](../../plugins/rig-rust-codemode) adds `cargo` for the
current project and persistent utilities in `$RIG_HOME/rust`. Use `read`,
`write` and `edit` for the source. With Subagents, a program can collect a worker's final report even when the
worker delegates again. See the [shared evidence example](../../plugins/rig-rust-codemode/examples/teams)
for a Rust plan and the equivalent Bevy Scene Notation composition.

For Scheme, use the optional [`rig-steel`](../../plugins/rig-steel) plugin: a
`run_steel` tool whose [Steel](https://github.com/mattwparas/steel)
(Scheme) program calls the model's tools, loops and branches on what they
return, in a sandbox. Enable it with
`rig plugin enable rig_steel::SteelPlugin`, or:

```toml
[plugins]
enable = ["rig_steel::SteelPlugin"]
```

A program that reads three files and gathers their first lines:

```scheme
(define paths (list "crates/a/src/lib.rs" "crates/b/src/lib.rs" "crates/c/src/lib.rs"))
(string-join (map (lambda (path) (call-tool "read" (hash 'path path 'limit 1))) paths) "\n")
```

### With subagents

With Subagents on as well
(`rig plugin enable rig_basics::subagents::SubagentsPlugin`), a program
also spawns agents (`spawn-agent`), sends them requests (`send`) and waits
for their answers (`reply`), and `/agents` shows them. Without Subagents
those functions refuse and the tool's description leaves them out.

A fan-out that reviews three directories at once and gathers the findings:

```scheme
(define dirs (list "crates/a" "crates/b" "crates/c"))
(define requests (map (lambda (dir) (send (spawn-agent "reviewer") (string-append "Review the error handling in " dir ". List each finding as file:line and one sentence."))) dirs))
(string-join (map reply requests) "\n\n")
```

### Limits

`[steel]` in `RIG_HOME/settings.toml` changes each limit, with no upper
bound (`max_seconds` is at least 1):

| Key | Default | What it bounds |
| --- | --- | --- |
| `max_seconds` | 60 | Seconds of execution. Waits on agents and tools are not counted. |
| `max_calls` | 1000 | Calls to agents and tools. |
| `max_output_bytes` | `65536` (64 KiB) | What the program prints and returns. |

Esc stops a program sooner.
