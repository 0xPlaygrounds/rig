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

**In the browser:** `rig node open` shows the agents of all your machines in a tab.
Enter sends what you typed now, and Tab once the agent's turn is over. What you
have typed stays when Rig restarts or you load the tab again. Opening another tab
ends the one before. If an agent changed the page and it is no good,
`rig node open --built-in` brings back the one that Rig came with.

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
Rig runs. What an agent has begun for it goes on, and what still waited is
dropped.

Machines speak directly where they can, and otherwise through the public relays of
Iroh. All of it is encrypted from one machine to the other. A relay can see which
machines speak and how much, but not what.

## After a crash or a power cut

- **Nothing starts by itself.** Run `rig node start -r <id or name>` again.
- **Nothing is done twice.** A message that was sent again is recognized.
- **A tool that was cut off is marked as uncertain.** It may have done its work, or
  a part of it. Look before you have it done again.
- **A message that was waiting is still there.** The page says that it goes with
  your next message.
- The last moments before a power cut can be missing. What an agent was told from
  another machine, and that a tool began, is not.

## Limits

- One Rig on a machine can be reached: the first that starts with the plugin. Others
  work as usual and say so once.
- A Rig that you start with plain `rig` ends with its window. Nothing starts when
  you log in.
- A question that an agent asks is answered at its own machine.
- Images are not shown elsewhere. A very long text is shortened, and shown whole if
  you ask for it. A message can have about 60,000 characters.
- Up to 16 machines. Terminals that are attached at the same time share one size.

## If it does not work

- **"Another rig has the links":** `rig node status` says which process. Quit that
  one first.
- **"The identity of this machine is damaged":** Rig changed nothing. Put
  `$RIG_HOME/node/self` back from a backup, or move it away and pair every machine
  again.
- **The page says "reconnecting":** Rig dials that machine again by itself. After
  one of them slept this can take about 20 seconds, sometimes longer. What the page
  shows of it can be out of date until then.
- **An agent "begins once … is ready or failed":** Rig waits for the MCP servers, for
  each at most 30 seconds unless you set it otherwise, so that no agent works
  without its tools. A Rig started with plain `rig` does not wait.
- **The tab says that it is not connected:** run `rig node open` again.

`rig help node` lists every command. How an agent can change the page is in
[web/README.md](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-node/web/README.md).
