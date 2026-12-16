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
- `task` can give a worker `cwd`, the absolute path of an existing local
  directory. For parallel edits, create separate Git worktrees first and
  pass one to each worker. Rig neither creates nor removes them. The file
  tools stay inside that directory. Shell commands start there but are not
  sandboxed. Without `cwd` the worker inherits its parent's directory.
  Once assigned, a directory also applies to nested tasks. They cannot
  replace it.
- By default `task` returns the subagent's id at once. For self-contained
  work, `join: true` keeps the tool call open until the final report reaches
  the caller and returns its text. The caller still receives the ordinary
  report. A question or the end of an intermediate turn does not complete
  a join. The caller cannot answer questions meanwhile. Failure, stop or
  intercepted delivery fails the call.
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
releases `wait` so nothing blocks behind it. An unrelated waiter is
released when the target ends its turn without a message. An asker still
owed a report can keep waiting across turns. Rig refuses a wait or
request that would create a cycle. Use the full ID if a short ID is
ambiguous.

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
failure stands. This policy does not switch the main agent or helpers.

### Review workflows

Enable the optional Review desk with
`rig plugin enable rig_basics::review_desk::ReviewDeskPlugin`. It adds
Subagents and two tools for the main agent. If you restrict tools, include
`read`, `task` and the workflow names you need. No code mode is required.

Ask the main agent, for example, “Check this shortcut against `parser.rs`
and `stream.rs`. Get independent readings and have someone try to break
the proposal without seeing those reports.” The main agent gives each
reader its question and the relative source paths to inspect.

- `evidence_review` collects a baseline and, for a nonblank `comparison`,
  a second reading in parallel. Only after all readings succeed do two
  reviewers get both questions and the same `claim`. The contract reviewer
  gets the reports. The challenger gets them only with `share_baseline: true`.
- `trace_claim` takes one `question` containing the claim. A worker finds
  a concrete example. A second gets that report and checks its assumptions.

Each invocation runs at most two workers at once. They can use only `read`.
The paths in the question are instructions, not a filesystem sandbox.
Declared inputs show which reports were supplied, not what a worker used.
A blocked or invalid report fails the action without dropping successful
siblings. There is no automatic retry. The terminal summarizes successful
reviews. Use `/agents` to see individual reports.

### Saved Rust workflows

Enable `rig_basics::workflow_writer::WorkflowWriterPlugin` with `rig plugin enable`
and restart Rig. Keep Reload enabled. The writer adds Subagents. It does not
require Review desk or Rust code mode. For a restricted run, include
`write_workflow,activate_workflow,run_workflow,read,task` in `--tools`.
The stable `run_workflow` grant covers all selected workflows in this home,
including future installations. For a separate grant per action, write a
plugin with `rig_basics::workflow::register_read_only` instead.

Try asking the main agent: “We compare two release notes against the same
change every Friday. Get independent readings. Only if they disagree, have
someone check both accounts against the diff. Keep the method for next week.”
Give it the paths. The main agent writes the policy, tests it, and integrates
the reports. You can watch in `/team`. You don't need to schedule workers.

1. `write_workflow` wraps an async Rust body in a new, unregistered crate.
   Review the source and fixtures before allowing the probe. Cargo runs
   offline and needs cached dependencies. The probe calls the same function
   with synthetic worker replies. It checks the full expected JSON and
   completion status. Inspect the request prompts and completion order too.
   Passing examples do not establish that workers will understand the task.
2. `activate_workflow` asks separately to build and select that checked
   revision. Rig waits for the turn to end, then tries the new agent in the
   same session. The launcher updates `[[plugins.extra]]` only after the
   restored agent confirms the workflow, owner and grants. A changed draft
   or settings can invalidate the attempt. A failed build or refused trial
   leaves the previous selection in place.
3. After confirmation the main agent gets a message to continue. That is
   a new turn, not a restored Rust future. If interrupted, check the selected
   revision and previous results before asking it to continue. An install can
   succeed without the acknowledgement reaching the agent. Never infer that
   an external effect was undone or should be retried.
4. `run_workflow` takes a loaded name and fresh JSON input. Reuse does not
   compile a new policy. Workers have at most `read`. There are six joined
   calls per invocation, two at a time. A failed join makes the result
   incomplete even if the policy returns a value. Check `reports` and
   `blockers` before acting. Chat summarizes successful calls and their
   accepted reports. Open `/agents` for the individual conversations.
   Failed and stopped calls stay expanded. Propose revisions under the same name, rather
   than editing the selected crate in place.

Generated manifests pin the Rig version used for the check. Before upgrading
Rig, record each selected path and remove its registration with `rig plugin
remove rig_workflow_NAME::WorkflowPlugin` (replace `NAME` with the workflow
name). This keeps the source files. Ask the main agent to check the old
bodies as new drafts against the new release and review them before installing.
The launcher does not migrate policy source or its dependencies.

**Trust boundary:** Both probes and builds run native code with process
permissions. Neither a tool list nor the synthetic caller is a sandbox.
Use a trusted development environment. `[workflow_writer]` with
`trust_native_checks = true` permits native probes without asking each time;
it does not authorize installation. Keep sensitive material out of source,
examples and reports. Each draft is saved under
`RIG_HOME/plugins/workflows/<name>/<revision>/` and may remain after a failed
check or declined installation. Approvals govern this authoring path, not
other tools or programs that can write files or run native code.

### Watching and stopping them

`/agents` lists each agent's model, state, assigned directory and what it
and the agents below it spent. With the Activity plugin it shows open tool
calls by name. Pick an agent to see its transcript and send it a correction
or follow-up. Subagents and forks add the Agent picker in `/plugins`.

Give the main agent a goal and any constraints. It can use an installed
workflow, collect reports and handle follow-ups. A reusable workflow can
be an ordinary [native plugin](../../crates/rig-harness/PLUGINS.md) in the
agent's existing world. Review its source before enabling it. `/reload`
rebuilds the agent after a policy change. New inputs to the same action
need no reload. Native plugins run with the permissions of the process.

In the terminal, `/team` opens a read-only overview. The tree shows who
started whom. Live links show waits and public plugin relations separately.
The view updates itself and switches to a compact tree when space is tight.
Esc closes it without stopping work or switching conversations.

For the optional detailed view, use `/team inspect`. Filter by typing,
press Enter to inspect a participant or follow a link and Right to see
its evidence.
Select **Links** to filter all current edges by endpoint or relation.
A pending request is not necessarily blocking the caller. A wait for a
message and a join for a final report are different links. A parked agent
may have more than one outstanding request. Follow the links to see held
work, then choose **Open live conversation** to steer the right worker.
**History** shows metadata for retained messages, not when they were read.
It cannot recover a discarded event or prove who saw an answer. A stale
selection cannot open a replacement worker. Reopen `/team inspect` to discard
stale rows. Plugin facts are public annotations, not permissions.

In the conversation, Esc stops the shown agent's turn and the turns of
every subagent below it, even when the shown agent is idle. Stopping
follows who started whom.

In the effect log, a subagent's model calls name the call that gave it its
work as their parent.

### Other ways to hand out work

- [Helpers](scripting.md#helpers) hand tasks to separate one-shot `rig`
  processes.
- [Code mode](plugins.md#code-mode) lets one program spawn agents and gather
  their answers.
