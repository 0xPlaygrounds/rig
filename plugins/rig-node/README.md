# rig-node

An optional plugin of the Rig agent. It lets the user's other machines read the
agents of a session, write to them and stop their turns, over the links of
`rig-nodes`. It is off by default and not published.

One `Session` owns the app. `Owner` runs it and answers the clients. While an
agent works it takes what waits every 5 ms, so many readers cost no more than
one. A command has places of its own that reads cannot fill.

What a peer may do is set by the session, for each agent. No peer can answer a
question of a tool: without a person at the machine such a question is refused,
and says so.
