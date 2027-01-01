# Your other machines

With this plugin your agents keep working with no window open, and you can read
them, write to them and stop them from any of your machines, in a terminal or in a
tab of your browser. It needs Linux or macOS. It is off until you turn it on.

## Start

```sh
rig plugin enable rig_node::RigNodePlugin
rig node start
```

The first start builds Rig, which takes minutes. Then you see Rig as usual. Press
`Ctrl+\` twice, or close the window, and the agents go on. `rig node attach` shows
them again.

**To go on with a session you have open now**, quit that Rig first, with Ctrl+D on
an empty line. Then run `rig node start -r <its id or name>`.

**In the browser:** `rig node open` shows, in a tab, the agents of the session that
each of your machines has open to the others. Enter sends what you typed now, and
Tab once the agent's turn is over. Rig keeps what you write, for each agent apart, also
when it restarts or you load the tab again. What you write while Rig is away is lost if
you close or reload the tab before Rig is back; your browser asks first. Messages to one
agent go in the order in which you sent them, and by themselves only within a minute.
Later, or if nobody knows whether one arrived, the page asks you. Opening another tab
ends the one before. If an agent changed the page and
it is no good, `rig node open --built-in` brings back the one that Rig came with.

**After `rig update` in another terminal**, the running Rig still uses the old
version. Run `rig node attach` if needed and type `/reload` in Rig. It builds
with the new launcher, which can take several minutes, then restarts on the same
session. Leave the browser tab open. It reconnects on its own.

**To end it:** `rig node stop`. It asks first if agents are working. In a script,
add `--yes`.

## Another machine

Turn the plugin on there too, and start Rig on both. Then:

1. On one machine, run `rig node invite`. It shows a code that works once, for ten
   minutes.
2. On the other, run `rig node pair` and enter the code.
3. Both show a name and two words. If they are the same, say yes on the first.

**A paired machine can do all that you can.** It can have your agents run any
command, change your files and use your logins, without asking. Pair only machines
that are yours.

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

## Talk to one of them

The [fox](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-computer-use/README.md#the-fox)
and the [voice](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-voice/README.md)
are for agent 33 until you pick another agent, on any of your machines. In the
browser, choose it and click "Talk to this one". "(fox)" is then next to its name.

- **What you say goes to whoever was picked as you began**, also if you pick another
  while you speak. What you type to the fox goes to whoever was picked as the line
  opened. While you do either she says "To", the agent and its machine.
- You hear and see its answer to what you said. Once you pick another agent, nothing
  more of it is spoken.
- **Hold the talk key or the fox while you speak**, or tap the key before and after.
  The microphone is closed in between. Your speech is transcribed first, as
  [without a live model](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-voice/README.md#without-a-live-model),
  which needs an OpenAI key or speech services of your own.
- **To go back to 33, pick it the same way.** It is called "orchestrator". Or type
  `/talk-to-33` in Rig, which also works where the page does not show that Rig. Its live
  call stays closed until you press the key. If you pick another agent during a call,
  words that you were just saying may not have reached 33.
- If 33 asks you something meanwhile, the fox says so. You answer it once you picked
  33 again.
- **If your words cannot be sent, she says so** and does not send them later. They are
  in `$RIG_HOME/node/not-sent.txt`, which you can delete. If several fail at once she
  shows only the last, and the file has them all. If she does not know whether
  they arrived, look there before you say them again.
- If its machine restarts before it began with your words, they wait there and go
  with its next message. Once you picked another agent, she does not tell you that.
- An agent that cannot be reached stays picked, also after a restart. Nothing goes to
  33 in its place.
- When Rig ends or restarts, words that were not sent yet can be lost without a word.
  Wait until they are in the conversation.

## After a crash or a power cut

- **Nothing starts by itself.** Run `rig node start -r <id or name>` again.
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

- One Rig on a machine can be reached: the first that starts with the plugin. Others
  work as usual and say so once.
- A Rig that you start with plain `rig` ends with its window. Nothing starts when
  you log in.
- A question that an agent asks is answered at its own machine.
- Images are not shown elsewhere. A very long text is shortened. Up to 8 MiB of it are
  shown if you ask for it. A message can have about 60,000 plain letters, and fewer
  with line breaks, quotes, accents or emoji.
- Up to 16 machines. Terminals that are attached at the same time share one size.

## If it does not work

- **"Another rig has the links":** `rig node status` says which process. Quit that
  one first.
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
[web/README.md](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-node/web/README.md).
