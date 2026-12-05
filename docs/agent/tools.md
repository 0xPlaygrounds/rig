# Tools and subagents

Part of the [agent guide](../agent.md).

## The default tools

The default tools are `read`, `edit`, `write` and `shell`, each its own
plugin.

The [`rig-tools`](../../crates/rig-tools) library also provides `search`,
`list` and `delete`. The stock agent leaves those operations to `shell`.

Optional plugins add more tools, such as `task`, `helper`, `inspect`,
`watch` and `run_steel` ([Plugins](plugins.md#optional-plugins)).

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

Other paths stay on this machine. `@bench:~/notes.md` in a message attaches
that host's file. The
[rig-basics README](../../plugins/rig-basics/README.md) has the details.

## Subagents

Subagents are off by default. Turn them on with `/plugins` or:

```bash
rig plugin enable rig_basics::subagents::SubagentsPlugin
```

The model can then hand work to subagents with the `task` tool. Each is a
new agent in the same process with its own conversation.

- If the call asks, a subagent gets another model, another reasoning
  setting or a subset of the tools.
- A call that names no model or tools gets `[subagents] model` and `tools`
  from `settings.toml` when they are set, else the parent's. `task`'s
  description says which.
- `task` returns the subagent's id at once.
- `message` sends one of the model's own subagents a follow-up, which it
  reads with its conversation kept.
- A subagent can start subagents of its own, as deep as they go.

### Reports

Each `task` or `message` call is a request. Exactly one report for it
(done, failed or stopped) arrives later as a message to the agent that
asked.

- The report starts a turn of an idle agent or follows the running one. A
  stopped subagent's report is a note that starts no turn.
- The reports of one reply's `task` calls reach it together.
- Nothing waits for them, so you can keep talking to the main agent, or
  steer it, meanwhile.

An agent that needs a message before it goes on calls `wait`, which keeps
its turn open until that agent sends it one.

A subagent whose turn ends while a request it made is open is waiting, not
done. It reports the answer it gives once that request is answered.

### Peers

Subagents started with `peers` can also send each other requests with
`message` and `wait` for each other. A request or `wait` that would make
agents wait on each other is refused.

### Watching and stopping them

`/agents` lists every agent with its model, state and what it and the
agents below it spent, and shows the one picked: its transcript, and what
you type then goes to it. It is the Agent picker in `/plugins`, which
subagents and forks add.

Esc stops the shown agent's turn and the turns of every subagent below it,
even when the shown agent is idle. Stopping follows who started whom.

In the effect log, a subagent's model calls name the call that gave it its
work as their parent.

### Other ways to hand out work

- [Helpers](scripting.md#helpers) hand tasks to separate one-shot `rig`
  processes.
- [Code mode](plugins.md#code-mode) lets one program spawn agents and gather
  their answers.
