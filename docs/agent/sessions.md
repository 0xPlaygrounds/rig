# Sessions

Part of the [agent guide](../agent.md).

## Starting, naming and resuming

Each `rig` starts a new session.

| Command | What it does |
| --- | --- |
| `/new` | Starts a new session |
| `/name` | Names the session |
| `/quit` | Ends it |
| `/resume` | Lists the earlier sessions and resumes the one picked, in its own directory |
| `/resume <id or name>` | Resumes a given session |
| `rig --resume <id or name>` | Resumes a given session from the shell, such as after a crash |

`/resume` shows each session's name or first message, what it spent, its
main agent's context, the end of its directory and its age. → shows the
whole directory.

A resumed session shows the agent that was shown last, or the top-level
agent above it when that was a subagent, with forks on or off.

### Which sessions are listed

- A session is listed while it has a user or assistant message.
- One that logged nothing is removed when it ends.
- One that only changed settings stays on disk when it ends, but offers no
  `rig --resume`, and `/resume` never lists it. The same goes for one whose
  only message failed and came back to the input, such as when a model
  refuses it.

### Other versions

Sessions resume while their format is the same. A session in another
format, written by another version of rig, is refused, unchanged, with
`this session was made by another version of rig; start a new session`.

## Forks and rewind

Forks are off by default. Turn them on with `/plugins` or:

```bash
rig plugin enable rig_basics::sessions::forks::ForksPlugin
```

`/tree` browses the shown agent’s branch family. Pick a branch tip to switch
without making a copy. Pick a reply to start a branch there, or a user prompt to
start just before it with its text back in the editor. Alt+Up and Enter do the
same in the transcript. Attachments are not restored to the editor.

Use `/tree all`, `/tree no-tools`, `/tree user`, or `/tree labeled` to change
which messages are listed. `/tree label m4 Important decision` labels a message;
omit the ID to label the current tip, or omit the text to clear the label.
When leaving a branch with unshared history, you can ask a connected model to
summarize that history for the destination. Cancelling the model call leaves
you on the destination without adding a summary.

`/fork` extracts the shown agent’s history into an independent session and
prints its ID and resume command. Use `/fork m4` to cut at or before a message,
or `/fork at` to pick one. The new session keeps image blobs, compaction
history, and portable model settings, not other agents or scratch files.

`/agents` shows active workers and groups idle sibling branches under their
family’s active row. `/agents --all` includes inactive workers and ungrouped
branches. `/agents <id>` can still show a named branch.

## Redaction

Rig redacts nothing unless you turn redaction on, then `/reload` or start
again:

```bash
rig plugin enable rig_basics::redact::RedactPlugin
```

With it, API keys, tokens, private keys and the values of secret-named
variables (`GITHUB_TOKEN=…`) become placeholders, `‹SECRET_1›`, one per
distinct secret. They are replaced where they come in:

- in the model's reply as it streams,
- in each tool's output and result,
- in your messages and the files they name.

The model, the session's logs, the terminal view, `--json`, ACP, subagents
and a resumed session see only the placeholders. So an image or audio link
that holds a key, such as a presigned URL, reaches the model with its
placeholder and no longer fetches.

### Using a secret without seeing it

A tool call that names a placeholder runs with the real value, so the model
can still put your key in a file or a command without seeing it.

- A shell command naming a placeholder whose value the shell would read as
  code, such as a quote, a space or `$`, is refused.
- The values are kept in memory for the run only. After a restart, `/reload`
  or `/resume`, a call naming an old placeholder is refused, and you give
  the value again.
- A file that already holds text such as `‹SECRET_1›` is not told apart. A
  call that writes it gets this run's first secret, or is refused.

### Turning it on and off

- What a session saved while redaction was off stays as it was.
- A session saved while it was on keeps its placeholders after you turn it
  off, where a tool call writes them as they are.
- Resuming such a session with redaction off writes to `agent.log`, with no
  notice on screen, that no plugin saves
  `rig_basics::redact::Issued`, the count of placeholders handed out. The
  count is kept for when you turn redaction on again.

## What is saved

The session is written as it happens, under `RIG_HOME/sessions/<id>/`
([Files](files.md#the-home-directory)).

- Each agent, subagents included, has a log,
  `logs/<agent-id>.jsonl`, of its messages, settings, usage and compactions.
- Each tool result is saved with what its call published for its row, such
  as an edit's diff, a read's lines and a command's exit status. So a
  resumed session draws its calls as they were drawn.
- A log is appended to as the agent runs and rewritten only through
  rig-memory. A plugin's redaction, say, keeps each record's place and time.
- Images are stored once in `files/blobs/`.
- `files/meta.json` caches what `/resume` lists.

## Quitting in the middle of a turn

Quitting mid-turn stops the turn as Esc does. That covers Ctrl+D, `/quit`,
closing the terminal, and a signal to a headless run.

- The reply so far is kept.
- Each unfinished tool call says it was stopped.
- The model is told the request was stopped.

Resuming shows it so and runs nothing until you send a message. A message
you had queued comes back in the input.

A plugin may carry a turn across the quit instead, such as one waiting on a
batch API.

## After a crash

A tool call that may change something starts only once the reply that asked
for it, and a mark that it started, are on disk.

After a crash, resuming the session reads the logs back and stops the turn
the crash cut short in the same way:

- a tool call that had finished keeps its result,
- one that had started is answered as cut short by the restart,
- nothing runs again.

The text the model was streaming is lost. A plugin may carry such a turn on
instead, such as by asking you first.
