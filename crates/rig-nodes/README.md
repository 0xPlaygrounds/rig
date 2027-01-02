# rig-nodes

What a client and a machine that runs Rig agents say to each other. Without
features it is the protocol, `Reader`, which keeps one conversation up to date,
and `Page`, which stands between any window and the links. `network` adds the links
over Iroh, and `pairing` an identity that stays and the machines it is paired with,
on Unix.

What whoever serves agents has to keep to:

- **Call `Pending::accept` before dispatch**. Across a process boundary recheck
  the pairing ID when the owner dequeues and before taking any waiting turn. A right that was taken away ends what
  waits under it, also if it is given again.
- **Save the id of a command with what it asked** before it is accepted. The same
  id with the same words is the same command, and with others a conflict.
- A person's unqueued `Submit` can name the earlier submission it `continues`.
  If only this peer supplied the running turn, the named request is last and no
  tool began, the owner stops the draft and sends both entries together.
  Otherwise it marks the new words as a continuation and steers normally.
  Each part has its own receipt. An ordinary submission omits `continues`.
- **A lost reply says nothing** of what happened. Ask again with the same id, and
  never do it anew.
- **Answer within the limits**: 64 KiB for a request, 512 KiB for a reply, 8
  requests at once on a link and 20 links.

The launcher daemon routes requests to the session plugin [`rig-node`](https://crates.io/crates/rig-node).
