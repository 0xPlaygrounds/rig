# Your other machines

Use one browser tab to read and write to the agents of all your paired machines.
Sessions started from the page keep working with no window open. It needs Linux or macOS. It is off until you turn it on.

## Start

```sh
rig plugin enable rig_node::RigNodePlugin
rig
```

Run `rig` in each project. Each session appears on the same machine in the
browser. With the plugin enabled, interactive starts such as `rig --model ollama/qwen3 --terminal`
are held like plain `rig`. Print mode, JSON streams and one-shot commands are not sessions.
Once Rig says it is held, closing the terminal or losing SSH disconnects only
that view. Press Ctrl+\ twice to detach, or `/quit` to end the session.
Use `rig node attach` for a numbered list or `rig node attach <id or name>`
to move a live local terminal view here, including one started from the page.
The previous terminal stays open. Press Enter there to take the session back,
or Ctrl+D to leave it here. Only one local terminal controls a session at a time.
When started inside a Linux systemd user unit, the automatic node and each
session request separate transient scopes via `/usr/bin/busctl`. When systemd
refuses or the user bus is outside the PID namespace, startup continues without
a scope. Stopping the terminal service can then end them. Even a separate scope
does not guarantee survival across logout.
`rig --window` starts a separate native window with the window plugin. Use
`rig node attach` on that desktop to show it again. For a stopped session,
`rig -r <id or name>` resumes saved history. The first start builds
the agent. The launcher starts the node for you.

`rig node open` opens the page. Choose **New session**, a machine, a folder that is
there, such as `~/project`, and a model. These sessions
run without a window. Closing the browser does not stop them. **New agent** makes
another one in the session in sight, with the same model and an empty conversation.
**End session** ends it. Both ask first only if something is working.

A session goes by the name that `/name` gave it, or by its folder and the first thing
it was asked, as in `rig · fix the login page`. Its number is added where that does not tell two apart.

Enter sends what you typed now, and Tab once the agent's turn is over. Rig keeps what you write, for each agent apart, also
when it restarts or you load the tab again. What you write while Rig is away is lost if
you close the tab before Rig is back; your browser asks first. Messages to one
agent go in the order in which you sent them, and by themselves only within a minute.
Later, or if nobody knows whether one arrived, the page asks you. Opening another tab
ends the one before. If an agent changed the page and
it is no good, `rig node open --built-in` brings back the one that Rig came with.

`rig node status` shows the running local sessions. `rig node stop <id or name>` asks
before stopping a session. In a script append `--yes`. `rig node shutdown`
ends the daemon, not the sessions. `rig node serve` starts it in the foreground.
`rig node status` also reports a connected node running a different build or one
that cannot report its version. After updating the launcher restart the daemon
to load the new version.

## From a shell

`rig node json` prints one JSON value on success. Add `--node MACHINE`
before the verb for a paired machine. Use a live session ID or unique name.
`rig node json start reports --model ollama/qwen3` overrides the default for that session.

```sh
start=$(rig node json start reports | jq -r .start)
# Once the session appears:
session=$(rig node json list | jq -r --arg s "$start" '.[] | select(.start == $s) | .id')
receipt=$(rig node json send "$session" 'Summarize the failures')
rig node json wait "$session" "$(echo "$receipt" | jq -r .id)" "$(echo "$receipt" | jq -r .agent)"
printf '%s\n' '{"op":"settings"}' | rig node json call "$session"
rig node json stop "$session" --yes
```

`start` takes a folder that is there and returns a `start` token. Match it to the `start` field in `list` once
that session appears and use its `id` for `session`. `send` queues literal
program input, not user instructions or slash commands. The receiver labels
it with the sending machine’s name. Append an agent ID to
`send` or `wait` to choose another agent instead of the first. `wait` reads
the saved answer row for that message after the agent goes idle. Answers over
8 MiB of JSON are refused. Errors go to stderr with a nonzero exit. Retry `wait`,
not an uncertain send. Stopping requires `--yes`.

## Another machine

Turn the plugin on there too. Pairing works even before the first session:

1. On one machine, run `rig node invite`. It shows a code that works once, for ten
   minutes.
2. On the other, run `rig node pair` and enter the code.
3. Both show a name and two words. If they are the same, say yes on the first.

A paired machine can have your agents run commands, change your files and use your logins without asking.

`rig node attach --node MACHINE` lists that machine's live sessions. Choose a
number or append a session ID or quoted name and, optionally, an agent ID.
With no agent ID the first agent opens. This is a conversation view, not a
remote shell. Enter sends a message, Tab queues it, Ctrl-X with an empty draft
cancels the displayed turn and Esc detaches. PgUp and PgDn scroll the received
rows. Reattach to see work completed while away. A lost receipt is not retried.
If the owner changed or the machines paired anew, attach again.

`rig node status` lists them. `rig node unpair <name>` takes one out, also while no
Rig runs. From then on neither reaches the other. What an agent has begun for it
goes on. What still waited is dropped at once, or when Rig starts again. What you
had written to it stays on the page until you delete or dismiss it, and is not sent,
also if you pair it again.

Before you turn the plugin off, take the machines out, and then start each session
that they wrote to once with it still on. Without it nothing drops what a removed
machine had waiting there.

Machines speak directly where they can, and otherwise through the public relays of
Iroh. All of it is encrypted from one machine to the other. A relay can see which
machines speak and how much, but not what.

## Picking an agent

Choose an agent in the browser and click **Talk to this one**. The daemon saves the
pick separately from the conversation you are viewing. If its machine goes away,
the pick does not switch to another agent. Picking an agent does not open a microphone.

## After a crash or a power cut

- **Nothing starts by itself.** Run `rig -r <id or name>` again.
- **Rig repeats nothing by itself.** A message that is sent again is recognized and
  runs once. An agent can still decide to do something again when you have it go on.
- **A tool that was cut off is marked as uncertain.** It may have done its work, or
  a part of it. Look before you have it done again.
- **A message that was accepted and still waited is there.** The page says that it
  goes with your next message. One that the page calls "sending" or "unknown" may
  not have arrived. One that was refused or is unknown stays there until you dismiss
  it.
- The last moments before a power cut can be missing. Rig has written to the disk
  what it accepted from another machine before it says so, and that a tool begins
  before it does. A disk that loses what it reported as written can lose these too.

## Limits

- A Rig that you start with plain `rig` ends with its window. Nothing starts when
  you log in.
- A question that an agent asks is answered at its own machine.
- Images are not shown elsewhere. A very long text is shortened. Up to 8 MiB of it are
  shown if you ask for it. A message can have about 60,000 plain letters, and fewer
  with line breaks, quotes, accents or emoji.
- Up to 16 machines.

## If it does not work

- **"The identity of this machine is damaged":** Rig changed nothing. Put
  `$RIG_HOME/node/self` back from a backup, or move it away and pair every machine
  again. Until then what other machines sent and no agent began waits.
- **The page says "reconnecting":** Rig keeps dialing that machine by itself. After
  one of them slept this often takes about 20 seconds, and can take longer. It cannot
  get there while that machine sleeps, is offline or runs no Rig. What the page shows
  of it can be out of date until then.
- **"Not answered":** the model failed for good, as with a login that has expired. The
  message is out of the conversation and never goes out by itself. Its full text stands
  there, so that you can send it again.
- **An agent "begins once … is ready or failed":** Rig waits for the MCP servers, for
  each at most 30 seconds unless you set it otherwise. An agent then begins also if
  one failed, without its tools. A Rig started with plain `rig` does not wait.
- **The tab says that it is not connected:** run `rig node open` again.

`rig help node` lists every command. How an agent can change the page is in
[web/README.md](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-cli/web/README.md).
