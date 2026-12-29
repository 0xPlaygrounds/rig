# Context

Part of the [agent guide](../agent.md). This page covers what the model is
sent: the system prompt, your instructions and skills, how a long
conversation is compacted, and what happens when a model call fails.

## The system prompt

The system prompt is the same on every request of a session, so the
provider's prompt cache keeps the whole conversation behind it. It holds no
date and no tool rules. Each tool says in its own description when to pick
it.

Models whose catalog entry lists a prompt cache get it, with the agent's id
as the cache key where the provider takes one. By default, a root agent
requests `long` retention where `short` is brief (`1h` on Anthropic, Bedrock,
Vertex, OpenRouter, OpenCode and OpenCode Go; `24h` on pre-5.6 OpenAI and
ChatGPT) and `short` (`30m`) on GPT-5.6 and later Responses models; short-lived
subagents default to `short` when the model supports it. Use `/cache` to pick
or override retention (`default`, `off`, `short`, `long`, or a tier duration
such as `5m`, `30m`, `1h`, `12h` or `24h`), or set `cache` under `[model]` in
`RIG_HOME/settings.toml`.

## The project

The project is the working directory, or the nearest directory above it
that holds `.git` or a `.rig` directory, below your home directory.

- Rig started anywhere inside a project reads the same `.rig/mcp.json` and
  per-project data. It reads `AGENTS.md` files and skills from the working
  directory up to the project's root, so a subdirectory can add its own.
- A project has no settings. Rig never reads a `.rig/settings.toml`.
- Your home directory is not a project. Started there, rig reads only
  `RIG_HOME`'s MCP servers.
- Commands still start in the working directory.

[Files](files.md#home-and-project) lists what is per home and what is per
project.

## Instructions

`AgentsMdPlugin`, on by default, adds your instructions when the agent
starts, in this order:

1. your own `RIG_HOME/AGENTS.md`,
2. the `AGENTS.md` files of each directory from the project's root down to
   the working directory, nearest last.

`CLAUDE.md` is not read. A repository that has only one can link
`AGENTS.md` to it.

The files are read once, so an edit takes effect on `/reload` or `/new`.

## Skills

`SkillsPlugin`, on by default, lists your skills. A skill is a directory
with a `SKILL.md` in the Agent Skills format: a `name` and a `description`
in its frontmatter. Rig looks in:

- `.rig/skills` and `.agents/skills` of the working directory and of each
  directory above it up to the project's root,
- `RIG_HOME/skills`,
- `~/.agents/skills`.

Each directory is searched once, and a link that leads back to one being
searched is named once.

- The model reads a skill's file when a task matches its description.
- `/skill:<name> [text]` sends one with your message.
- A skill with `disable-model-invocation: true` is left out of the list and
  only sent by hand.

Skills are read once, so an edit takes effect on `/reload` or `/new`.

## Compaction

When a conversation nears the model's input limit, rig summarizes its older
messages and sends the summary in their place. It works as in the
[pi coding agent](https://github.com/badlogic/pi-mono), with the
differences named below.

### Settings

`[compaction]` in `RIG_HOME/settings.toml`:

| Key | Default | What it does |
| --- | --- | --- |
| `enabled` | on | Every automatic compaction. `/compact` works either way. |
| `reserve_tokens` | 16384 | Compact when less than this is free of the model's input limit. |
| `keep_recent_tokens` | 20000 | About this much of the newest messages stays as it is. |

`/compact` compacts now. `/compact <instructions>` says what the summary
should focus on.

### When it compacts

Rig counts each request as it is sent:

- the tokens the provider reported for the last reply, plus an estimate of
  the messages after it, at 3.5 characters a token,
- or, when no usage was reported, an estimate of the system prompt, the
  tools and the messages.

It compacts when that leaves less than `reserve_tokens` free of the model's
input limit: its context window, or the smaller input limit some models
have. The same count fits the request's output limit to the room left in
the window.

It checks before each request of a turn that sends the agent's
conversation, against the model that request goes to:

- **Before a prompt is sent.** The prompt is counted, where pi leaves it
  out, and is never summarized. So a large paste that takes the request over
  the limit is compacted for before it is sent, not refused first.
- **After tool results.**

It does not compact right after an answer, where pi does. The next prompt
compacts first, and waits for the summary. The request waits while the
summary is written, and is built again once it is in.

### What the summary holds

The model summarizes the older messages in a separate call, into a
structured checkpoint: goal, constraints, progress, decisions, next steps
and critical context. The files read and changed follow it.

- About `keep_recent_tokens` of the newest messages stay as they are, a
  prompt about to be sent counted among them. The cut never falls between a
  tool call and its result.
- When the cut falls inside a turn, that turn's earlier part gets a summary
  of its own.
- A later compaction updates the previous summary with the new messages.

The summarized messages stay in the transcript, under a line that shows the
summary. A resumed session starts from the messages the summary kept.

After a compaction the status line shows the context as unknown (`ctx ?`)
until the next reply reports it, as pi does.

### When a request is too long anyway

When the provider refuses a request as too long, or the window cuts a reply
short (it stopped at a limit having written less than the request asked
for), rig drops that attempt, runs none of its tool calls, compacts and
sends the request once more.

- When there is nothing to compact, or that summary fails or is cancelled,
  the turn fails there with a notice, as a failure that sending the same
  request again does not fix (`failure_class` `final`). The user's prompt
  and its attachments stay in the conversation.
- A reply cut short that is left out stays in the saved session, where no
  request sends it.
- One request is recovered once. A second refusal fails the turn, also as
  `final`, until a message of yours goes into the turn or a whole reply
  comes.

### When a summary fails

- A summary that fails, is cut short or is blank replaces nothing. So does
  one whose messages changed while it was written. A notice says why.
- A summary call that fails is retried as a turn's own model calls are, by
  `[retry]` and after the wait the provider asks for. Each summary call has
  a count of its own.
- A summary request bigger than the model, such as after a switch to a
  smaller one, fails with the provider's reason.

### Messages sent while a summary is written

- A message sent while `/compact` writes its summary goes on once it ends,
  as after any reply: steering ones and late results first, queued ones
  after, in the order they were sent, attachments and all.
- Stopping the turn with Esc cancels a summary being written, and with it
  the turn. A message waiting behind it comes back to the input as its text
  only, without its attachments.

### Limits

As in pi, compaction summarizes only what lies before the newest
`keep_recent_tokens`.

- A small window near its limit compacts again whenever something lies
  before them.
- A conversation that fits inside them has nothing to summarize. That
  happens with very dense content, or a keep larger than the window leaves.
- A single tool result bigger than the window stays with its call. Recovery
  can summarize only what came before it, and the request is refused again.

With nothing to summarize, `/compact` says one of two things:

- right after a compaction, as pi does:
  "Compaction failed: Already compacted",
- else, as no failure: "Nothing to compact yet: the session fits in what
  `[compaction] keep_recent_tokens` keeps".

### The record

The summary's entry is the compaction's only record. What it replaced is
read from the session's log. So once a plugin puts a whole other
conversation in the agent's place, the messages summarized before that are
no longer shown, in the terminal or to an ACP client.

## Retries

A model call that fails on a rate limit, an overloaded provider or a
dropped connection is retried up to four times.

- It waits as long as the provider's `Retry-After` asks, up to 60 seconds.
  A longer requested wait ends retries.
- Without a retry delay, it waits 2, 4, 8, then 16 seconds, and 30 seconds
  for any retry after that, each shortened at random by up to a quarter.

`[retry]` in `RIG_HOME/settings.toml` changes two of these, with no upper
bound: `max_retries`, the number of retries, and `max_wait_secs`, the longest
wait a provider may ask for (60 seconds by default). The 30-second cap stays.

A model that calls a tool it does not have three times in a turn fails the
turn. `[tools] max_unavailable_calls` changes that.

A reply waits for its tool calls until a steering message comes: yours,
another agent's, a watch firing, or the nudge Rig posts when a call has been
unfinished for 15 seconds (`[tools] patience_secs`). The late result of a call
left behind does not hurry it: it goes with the next model call. The model
then gets a receipt for each unfinished call and can continue. A call left behind goes
on as it was: one that waits for another call of its reply still runs after
it, and one held for approval stays held. A `wait` is not nudged. Steering lets the reply's unfinished calls continue in the
background and skips none; a stop cancels them. A later reply's calls do not
wait for calls left running.

A result goes back to the original agent and can start a new turn. A worker
that ends a turn while it still owes a result has not finished its task.
Stopping an agent also stops its background work; a cancellation note alone
does not wake it. `/reload` and `/update` wait for outstanding results as
well as turns, unless given `now`, which cuts background calls off and wakes
their agents after the restart. Switching sessions is refused while results are pending,
as is forking or rewinding affected agents. Quitting cancels background
calls; a receipt is not a crash-durable job.

When a turn fails, your message goes back into the input. Press Enter to
send it again, or switch models first.

## If rig seems stuck

The status line says what the agent is doing. Once a step has lasted 5
seconds it also says for how long, such as `thinking… 1m12s` or
`running tools… 4m03s`.

That clock covers all the tools that run. Each call left in the background
and each wait of the `watch` tool have rows of their own above the input, such as
`shell 34m02s · 20s ago: in_progress 9/11 jobs · gh run view…`:

- An error that comes again and again shows there. A call that prints
  nothing says `no output yet`, which does not tell a quiet wait from a hang.
- A command that discards its errors (`2>/dev/null`) hides them here too.

The clock starts again when the step changes. So `thinking… 4m10s` means
the model has written no answer or tool call for that long. It may still be
reasoning.

Esc stops the turn at any time. What the reply had streamed stays.

### A provider that stops answering

A model call whose provider streams no event for 5 minutes fails and is
retried like a dropped connection, showing `retry 1/4 in 2s…`.

- With the default four retries, a provider that never answers takes about
  25 minutes (5 tries of 5 minutes) to end in an error.
- The status line's clock starts again after each retry. It climbs to about
  `5m00s`, shows `retry n/4`, then starts over.
- Only an event the provider streams restarts the 5 minutes, a ping event
  included. An event stream's comment lines do not.

### Logs

| File | What it holds |
| --- | --- |
| `RIG_HOME/sessions/<id>/agent.log` | The session's log |
| `RIG_HOME/run/<pid>/agent.log` | The log of a failed run whose session was never saved. Such a session is removed when rig exits. |
| `RIG_HOME/build.log` | The last build's output |

Start rig with `RUST_LOG=debug` for a more detailed log.
