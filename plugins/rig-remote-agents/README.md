# Remote agents

This plugin is checkout-only. From the matching Rig checkout, run:

```sh
export RIG_SOURCE="$PWD"
rig plugin add rig_remote_agents::RemoteAgentsPlugin --path plugins/rig-remote-agents
```

Keep `RIG_SOURCE` set when launching Rig from a registry installation.

`rig_remote_agents::RemoteAgentsPlugin` lets two running Rig sessions on Unix exchange messages without sharing a screen. Run the link daemon and enable the plugin on both sides. Only one Rig per home serves `$RIG_HOME/link/services/agents.sock`. A second Rig gives a notice and can still ask other peers.

- `/remote` lists enrolled peers and their agents. Each agent is `idle`, `working`, or `asking` a question.
- `/remote send box2 1 Review my branch` sends the text to agent 1 on `box2`. The report goes to the local agent where you typed the command.
- The model can call `remote_list` with `{"peer":"box2"}` and `remote_send` with `{"peer":"box2","agent":1,"text":"Review my branch"}`.

`/remote` prints a live address like `box2/…` above each roster. In Rig's terminal view, double-click the address to copy it. Paste it after `/remote send `, then type the agent number and message. Use the **whole listed address**: the suffix identifies a live stream in this Rig, not a peer ID or credential. If it expires, list again. Even the same machine may now serve a different session.

For the same guarantee in tools, call `remote_list` with `{"peer":"box2","addressed":true}`. It returns JSON with `peer` (the live address) and `agents` (the roster). Pass that `peer` unchanged to `remote_send`. If it expires, list again before choosing an agent.

A bare alias selects the current service, which may have changed since listing. Omitting `addressed` or setting it to `false` preserves the original `box2: <roster JSON>` output.

Only top-level agents get numbers. They start at 1 and match the local multiplexer. Install the plugin before creating agents to number them in creation order. Roots already present at installation are numbered in query order unless restored from the session. Retiring an agent leaves a gap, even if nobody listed the agents before it closed. Resuming the same session preserves the numbers. List again before sending to a different session.

A send returns a request ID when the other Rig accepts the message. It does not wait for the answer. The message starts a turn or steers one already in progress. The final answer of that turn is the report. Several requests can share a turn and each gets its own report. A stopped or failed turn reports why. The report wakes the asking agent, even if it has already finished its own turn.

Once a list or send starts writing, the peer has ten seconds to acknowledge it. A timeout means delivery is unknown. Check before resending: Rig does not retry, and ignores late acknowledgments and their reports. Accepted requests have no turn deadline. If a target disappears before finishing, its caller receives a failure report.

Each service stream has 128 reply slots. A request reserves one for its receipt; a send also needs one for its report. If that second slot is unavailable the service rejects the message before delivery. A full queue pauses reads. A reply that cannot finish writing within ten seconds closes the stream.

Requests to a peer share a stream through `$RIG_HOME/link/control.sock`. If it breaks, the other Rig can keep working but drops reports it can no longer send. Each accepted request still waiting for a report leaves a note on the asking agent without waking it. There is no replay after a disconnect or restart. If the link broke before acceptance was confirmed, check before resending: the message may have arrived.

Treat enrolled peers as trusted users of this machine. The daemon authenticates the peer and forwards an opaque stream. The `from` label is self-declared, not proof of identity. Rig uses the daemon's `whoami` alias, falling back to `HOSTNAME`, `/etc/hostname`, then `remote`. Messages are literal text, not slash commands. The addressed model can act on them with its usual tools.
