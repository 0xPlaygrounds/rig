# rig-basics

The default plugins of the [rig coding agent](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-harness), and
the services only some plugins add. One crate, one module per area, all on
rig-harness's public API. Each plugin is its own name in `[plugins]` of
`settings.toml`, so each can be turned off alone.

- the root: `BasicCommandsPlugin` (`/help`, `/quit`);
- `prompt`: rig's fixed system prompt for an agent without one
  (`DefaultPromptPlugin`, `DEFAULT_SYSTEM_PROMPT`);
- `agents_md`: the project's and the user's `AGENTS.md` files in the system
  prompt (`AgentsMdPlugin`);
- `skills`: the skills listed in the system prompt, and `/skill:<name>`
  (`SkillsPlugin`);
- `models`: `/model`, `/effort` and the model picker (`ModelsPlugin`), and
  the model a new session starts on (`defaults::DefaultsPlugin`);
- `login`: `/login` and `/logout` for the ChatGPT plan's models and the
  providers' API keys (`LoginPlugin`), and `[login] app_name`, the app the
  ChatGPT sign-in pages send the user back to;
- `session_picker`: the session and conversation lists of `/resume` and
  `/fork at` (`SessionPickerPlugin`, which the plugins of those commands
  add, so it is not listed on its own);
- `agent_picker`: `/agents`, which lists the session's agents and shows one
  (`AgentPickerPlugin`, off by default; forks and subagents add it);
- `sessions`: `/new`, `/resume` and `/name` (`SessionsPlugin`), and `/tree`, `/fork`
  and rewind (`forks::ForksPlugin`, off by default);
- `compaction`: summarizing a conversation near the model's window, after an
  overflow and on `/compact`, as the pi coding agent does (`CompactionPlugin`);
- `telemetry`: what model calls cost and `/usage` (`usage::UsagePlugin`),
  the effect log (`effect_log::EffectLogPlugin`), and warnings and errors
  as data (`diagnostics::DiagnosticsPlugin`);
- `activity`: what the agent is doing, in the status line: writing,
  running tools or the question it waits on (`ActivityPlugin`), and the
  working animation, the bars before its status and the welcome mark's
  pulse (`animation::WorkingAnimationPlugin`);
- `coding_tools`: the `read`, `edit`, `write` and `shell` tools (`ReadTool`,
  `EditTool`, `WriteTool`, `ShellTool`), `@path` attachments
  (`AttachPlugin`), and `HOST:PATH` paths on other machines
  (`RemoteHostsPlugin`, below);
- `redact`: API keys, tokens and private keys become placeholders where
  they come in, the model's reply, tool output and results, and messages,
  so no model, log or view holds them, while a tool call naming one runs
  with the real value (`RedactPlugin`); without it nothing is redacted;
- `approval`: one question for every effect a plugin wants approved
  (`ApprovalPlugin`);
- `preview`: what a tool call would change on disk, before it runs
  (`PreviewPlugin`);
- `reload`: `/reload` (`ReloadPlugin`), `/update` (`update::UpdatePlugin`)
  and `/plugins` (`plugins::PluginsPlugin`);
- `print`: `--print` and `--json`, the fronts of a run with `-p`, piped
  stdin or JSON lines (`PrintPlugin`), and the loop of any run nobody sits
  at (`AppHeadlessExt`);
- `helpers`: the `helper` tool, which runs `rig -p --json` children
  (`HelpersPlugin`), whose spend is the caller's as they report it;
- `budget`: `[budget]` and `/budget`, which bound what the session spends,
  helpers included, in dollars (priced calls only) or tokens
  (`BudgetPlugin`);
- `subagents`: the `task`, `message` and `wait` tools (`SubagentsPlugin`).
  Give `task` an existing local directory by absolute path in `cwd` to
  set the worker's `WorkDir`. Nested tasks inherit it. `/agents` shows
  assigned directories and live activity, including open tool names.
  `/team` shows a live, read-only team overview. Esc returns to chat.
  `/team inspect` follows dependencies, open calls and retained message metadata.
  `join: true` waits for a final report. Each worker can use a different
  model. See [quota fallback](../../docs/agent/tools.md#choosing-models-and-handling-exhausted-quota)
  for explicit opt-in routes.
- `review_desk`: `evidence_review` and `trace_claim` for the main agent
  (`ReviewDeskPlugin`, off by default). Adds Subagents. Workers have only
  `read`. See [review workflows](../../docs/agent/tools.md#review-workflows).
- `workflow`: register a typed async Rust policy with `register_read_only`.
  `Workflow::join` dispatches a native task and returns a report usable as
  evidence within that call. `probe` exercises the same policy with synthetic replies.
- `workflow_writer`: draft, test, propose and run [saved Rust workflows](../../docs/agent/tools.md#saved-rust-workflows).
  Adds Subagents. The worker tool limit does not sandbox native code.

In TUI, print and JSON runs, `--tools=read,write` limits that run to those
tools, and `--tools=` leaves it none. Each agent keeps its own access within
them, at its first request and at execution. The limit is never saved, so a
later run without `--tools` has every tool the session kept.
The harness owns this check (`rig_harness::run`), the same in every front:
once every plugin finished and no `rig_harness::run::Starting` entity is
left, a run refuses a name no registered tool has, with exit code 2, before
any model or tool call: a print or JSON run with its lines, a TUI run as its
view closes. A plugin whose tools come in the background, such as
rig-mcp-client's MCP servers, holds the start until they are in, so their
tools can be named; until then the agent runs no turn, request or prompt.
This limit also applies to subagents, including their normally supplied
`message` and `wait` tools: include those names when children need them. A
subagent never has a tool its parent lacks: it gets `message` and `wait`
only when its parent keeps them, and asking for another tool is refused. A
tool its parent keeps but the run leaves out is given, and cannot be called
in that run.
The kernel keeps every agent within the run's tools (`rig_ecs::agent::RunTools`)
before anything is admitted, as it keeps each within its parents.

A turn's request asks for its own output limit, else the model's, fitted to
the room its input leaves in the window, as pi asks; compaction keeps
`[compaction] reserve_tokens` of the model's input limit free for the reply.
A history checkpoint targets under 2,000 tokens and replaces earlier progress
rather than listing every step. On non-reasoning models the requested output
is capped at 4,096 tokens when a limit is known. A provider can ignore it.
The activity line distinguishes compacting history and a split turn's prefix.

`/usage` reports what the agent, the agents below it (despawned ones
included) and the session spent: provider-supplied cost when available, otherwise API list-price
estimates. These are not subscription charges or verified invoices. Missing
usage details or prices leave a partial estimate; previously saved estimates
are not retroactively recalculated.

`settings.toml` names a plugin by its type's path through the module that
defines it, the one path the type has, which `/plugins` and inspect show too:

```toml
[plugins]
disable = ["rig_basics::compaction::CompactionPlugin"]
```

`rig plugin disable rig_basics::compaction::CompactionPlugin` writes that,
and `rig plugin enable <type>` takes it back out; `/plugins` does the same
from inside the agent. Each module is an area of the plugin tree:
`rig plugin disable rig-basics/sessions` turns off every plugin of
`sessions` in one line (`[plugins] off`), and `enable` brings each back as
it was. `ApprovalPlugin`, `PreviewPlugin`, `HelpersPlugin`, `BudgetPlugin`, `SubagentsPlugin`,
`ReviewDeskPlugin`, `WorkflowWriterPlugin`, `EffectLogPlugin`, `DiagnosticsPlugin` and `RedactPlugin` are off by
default. A plugin that needs another adds it when it is missing, as
`SessionsPlugin` adds `SessionPickerPlugin`, `SubagentsPlugin` adds
`ApprovalPlugin`, and `HelpersPlugin` and `BudgetPlugin` add `UsagePlugin`.

With the default `tui` feature, each plugin also draws its part in the
terminal view; `default-features = false` leaves that out.

`coding_tools::remote::RemoteHostsPlugin` makes a path written `HOST:PATH` another
machine's for every tool: `read bench:~/app/src/lib.rs`, `edit` and `write`
there, and `shell` with `cwd: "bench:~/app"`, which runs the command there.
Other paths stay on this machine. Each host is a transport, a command that
runs its last argument (a shell line) on the host, in
`RIG_HOME/settings.toml`:

```toml
[remote.hosts]
# ssh's options go in the command.
box = ["ssh", "-o", "BatchMode=yes", "dev@box"]
# koh exec runs the line given to `--sh` with the remote shell.
bench = ["koh", "exec", "bench", "--sh"]
```

With hosts configured, the system prompt names them and the path form, and
the tools' `path` and `cwd` arguments say they take it. Exit status 255 from
a transport means the transport failed: a file operation fails saying so,
and a `shell` call ends with that status. A transport must forward its stdin
and close it there when it ends: a `shell` command on the host stops when
that stdin closes, so a call stopped at its timeout, interrupted, or cut off
by a transport killed on this machine leaves nothing running there. `ssh`
does this; `koh exec` does on a stop or when its stdin closes.
