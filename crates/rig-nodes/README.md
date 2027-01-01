# rig-nodes

What a client and a machine that runs Rig agents say to each other. Without
features it is the protocol, `Reader`, which keeps one conversation up to date,
and `Page`, which stands between any window and the links. `network` adds the links
over Iroh, and `pairing` an identity that stays and the machines it is paired with,
on Unix.

What whoever serves agents has to keep to:

- **Pass `Pending` on whole**, and call `Pending::accept` as the session takes it
  from its queue, right before it is done. A right that was taken away ends what
  waits under it, also if it is given again.
- **Save the id of a command with what it asked** before it is accepted. The same
  id with the same words is the same command, and with others a conflict.
- **A lost reply says nothing** of what happened. Ask again with the same id, and
  never do it anew.
- **Answer within the limits**: 64 KiB for a request, 512 KiB for a reply, 8
  requests at once on a link and 20 links.

The plugin [`rig-node`](https://crates.io/crates/rig-node) is the one user of it.
