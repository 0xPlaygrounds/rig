# Tools and subagents

Part of the [agent guide](../agent.md).

## The default tools

The default tools are `read`, `edit`, `write` and `shell`, each its own
plugin.

The [`rig-tools`](../../crates/rig-tools) library also provides `search`,
`list` and `delete`. The stock agent leaves those operations to `shell`.

Optional plugins add more tools, such as `task`, `inspect` and `watch`
([Plugins](plugins.md#optional-plugins)).

## The shell tool

A `shell` call runs until its command ends, unless the model sets
`timeout_secs` or you interrupt it. Either stops the command, on a remote
host too.

- A command finds no editor and no pager. `git commit` without `-m` fails
  at once, saying to pass `-m` or `--no-edit`.
- The whole output of a `shell` call that was cut is kept in
  `RIG_HOME/sessions/<id>/spill/`. The model reads it by the path the cut
  output names.

### Background jobs

What happens to a job a command leaves running depends on how it was
started:

| How the job is started | What happens to it |
| --- | --- |
| In the background with its output elsewhere, `server > log 2>&1 &` | Keeps running between calls and through an interrupt of a later one. Ends when rig exits. |
| Still holding the call's output open | Ended with the call. The result says so. |
| With `setsid`, `setsid server > log 2>&1 &` | Keeps running after rig. |
| On a remote host | Keeps running after the call. |

macOS has no `setsid` command. Use
`perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' server > log 2>&1 &` there.

`/update` restarts rig, which ends the background jobs the agent started.
`/reload` does not ([Updating and building](builds.md#update)).

## Remote hosts

Remote hosts are off by default. Turn them on with `/plugins` or:

```bash
rig plugin enable rig_basics::coding_tools::remote::RemoteHostsPlugin
```

`[remote.hosts]` in `RIG_HOME/settings.toml` names hosts and the command
that reaches each:

```toml
[remote.hosts]
bench = ["koh", "exec", "bench", "--sh"]
box = ["ssh", "dev@box"]
```

A path written `HOST:PATH`, such as `bench:~/app/src/lib.rs`, is then that
host's for every default coding tool:

- `read`, `edit` and `write` act on the file there,
- `shell` with `cwd: "box:~/app"` runs the command there, through the
  host's command.

Other paths stay on the machine rig itself runs on, also when you reached that
one over SSH. `@bench:~/notes.md` in a message is not attached: the agent reads
it with `read`. The
[rig-basics README](../../plugins/rig-basics/README.md) has the details.

## Subagents

Subagents are on by default. Turn them off with `/plugins` or:

```bash
rig plugin disable rig_basics::subagents::SubagentsPlugin
```

The model can hand work to subagents with the `task` tool. Each is a
new agent in the same process with its own conversation.

- If the call asks, a subagent gets another model, another reasoning
  setting or a subset of the tools.
- A call that names no model or tools gets `[subagents] model` and `tools`
  from `settings.toml` when they are set, else the parent's. `task`'s
  description says which.
- `task` can give a worker `cwd`, the absolute path of an existing local
  directory. For parallel edits, create separate Git worktrees first and
  pass one to each worker. Rig neither creates nor removes them. The file
  tools stay inside that directory. Shell commands start there but are not
  sandboxed. Without `cwd` the worker inherits its parent's directory.
  Once assigned, a directory also applies to nested tasks. They cannot
  replace it.
- `task` returns the subagent's id at once. Its final report arrives as a
  message, which wakes the caller if its turn has ended.
- `message` sends one of the model's own subagents a follow-up, which it
  reads with its conversation kept.
- A subagent can start subagents of its own, as deep as they go.

### Reports

A successful `task` opens a request. A `message` to a worker or peer
normally opens another. A message back to someone you owe a report is
not a request. It can ask a question without settling the original work.
A final answer reports on all open requests from each asker in one
message to that asker.

- The report starts a turn of an idle agent or follows the running one. A
  stopped subagent's report is a note that starts no turn.
- Workers report independently. More than one report can arrive together.
- Nothing waits for them, so you can keep talking to the main agent, or
  steer it, meanwhile.

Ending your turn while subagents work wakes you automatically when a
worker finishes or messages you (a stopped worker's note starts no
turn). `wait` keeps the current turn open for a message. Any incoming
steering message (from another agent, a plugin, or the user) also
releases `wait` so nothing blocks behind it. So does the late result of
a background call, which leaves the turn's other calls running. An
unrelated waiter is released when the target ends its turn without a
message. An asker still owed a report can keep waiting across turns. Rig
refuses a wait or request that would create a cycle. Use the full ID if a
short ID is ambiguous.

A subagent whose turn ends while a request it made is open is waiting, not
done. A stopped worker's note does not wake it. It keeps waiting if other
workers can still answer. If the last worker stops without waking it, it
reports the interruption to its own askers.

### Peers

Subagents started with `peers` can also send each other requests with
`message` and `wait` for each other. A request or `wait` that would make
agents wait on each other is refused.

### Choosing models and handling exhausted quota

Give each `task` its own `model` as `vendor/model`. For example, a reviewer
can use Claude Code and a second reviewer can use Codex. They need not
use the parent's provider. Use `/model` to check the available names.

The optional `[subagent_fallback]` table in `settings.toml` authorizes
**sharing the worker's conversation and tools with other providers** when
a model exhausts its quota. It is empty by default. Check the destination
accounts, included credits and overage settings first. Rig cannot verify
that a CLI will not bill you. These are example catalog names, not a
promise of availability:

```toml
[subagent_fallback]
"claude-code/claude-fable-5" = ["claude-code/claude-opus-5-5", "grok-build/grok-4.7"]
"claude-code/claude-opus-5-5" = ["grok-build/grok-4.7"]
```

Each key is a worker's configured primary. Its list is the whole route,
not a chain of lookups. Only registered bridge models that support tools
are eligible. Unavailable destinations are skipped. On a final, classified
quota failure the next model continues the **same turn** with the results
of completed tools. Rig does not rewind those tools. A replacement model
can still request more work, so check effects before trying anything again.
The parent and worker receive notices. The next turn uses the configured
model again. A generic rate limit, sign-in problem, refusal or unclassified
error does not trigger this switch. Without an eligible replacement the
failure stands. This policy does not switch the main agent.

### Watching and stopping them

`/agents` shows orchestrators and active subagents. It keeps the agent you're
reading and the path to each visible worker. Use `/agents --all` to browse
idle or finished workers, or `/agents <id>` to jump directly to one.
Each row lists the agent's number if it has one, model, state (such as whom it
waits for, or that its last turn failed), assigned directory and what it
and the agents below it spent. With the Activity plugin it shows open tool
calls by name. Pick an agent to see its transcript and send it a correction
or follow-up. Subagents and forks add the Agent picker in `/plugins`.

In the conversation, Esc stops the shown agent's turn and the turns of
every subagent below it, even when the shown agent is idle. Stopping
follows who started whom.

In the effect log, a subagent's model calls name the call that gave it its
work as their parent.
