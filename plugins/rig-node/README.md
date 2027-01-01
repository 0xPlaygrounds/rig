# rig-node

An optional plugin of the Rig agent, on Linux and macOS. It lets your other
machines read the agents of a session, write to them and stop their turns, and
shows all of them in a tab of your browser. It is off by default, and nothing of
it is compiled then.

```sh
rig plugin enable rig_node::RigNodePlugin
rig node start        # the agents go on with no window open
rig node open         # all agents, in a tab of your browser
rig node invite       # on one machine, and on the other:
rig node pair
```

`rig help node` lists every command. To go on with a session that is open in a
terminal, quit that Rig first, then run `rig node start -r <id or name>`.

- **A paired machine can do what you can.** Its agents can have yours run any
  command. `rig node unpair <name>` takes it out again: what an agent has begun
  goes on, and what still waits is dropped. `rig machines unpair <name>` does so
  while no Rig runs.
- **One Rig of a machine has the links**, the first that starts with the plugin.
  Others work as usual and say so once.
- **Nothing is done twice.** A message that is sent again after a lost link is
  recognized, also after a restart. What was cut off while it ran is marked as
  uncertain, and nothing starts by itself after a crash.
- **Its own folder** is `$RIG_HOME/node`. `self/` in it is the identity of the
  machine. If that is damaged, Rig says so and changes nothing: put it back from a
  backup, or move it away and pair every machine again.

How the page is served, and how to have an agent change it, is in
[web/README.md](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-node/web/README.md).
