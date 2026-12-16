# rig-ecs

The kernel of the rig coding agent, on [Bevy](https://bevy.org) and
[Rig](https://github.com/0xPlaygrounds/rig)'s rig-core, for building your own
agent harness. It holds only what every agent needs, whatever its interface.
Subagents, compaction, usage and the effect log are plugins on its public API.

- `agent`: an agent is an entity whose components hold its conversation, model,
  reasoning setting, system prompt and tool access. A running turn is an entity
  `TurnOf` its agent, and its calls are entities `CallOf` the turn.
- `stage`: every step of an agent's work is an effect entity. Each frame the
  `AgentPass` schedule runs its stages (Arrive, Review, Commit, Admit, Prepare,
  Gate, Start) until nothing moves, and a plugin steps in with an ordinary
  system in a stage.
- `turn`: the turn loop: model requests, tool calls, retries, stops, and how a
  turn ends (`TurnOutcome`).
- `tools`, `prompt`: tools and system-prompt sections are entities plugins
  register.
- `inbox`: a message to an agent is an effect too (`Incoming`, sent by
  `Deliver`).
- `model`: the agent's catalog model and how it is connected.
- `tasks`, `effects`: work off the main thread on Bevy's task pools, and the
  one path every effect is dispatched and recorded through.
- `harness`: `Harness`, the handle a code mode drives agents with from async
  code: it spawns agents, sends them requests, awaits their replies and calls
  their tools, each a job the next frame runs, so it never blocks the loop.
- `session_log`, `restore`: the session log in any rig-memory `Store`, the
  restore after a restart, and state kept with the session (`Saved`).

Link replacement tools with `SupersededBy` before they start. One tool can
answer several original calls. Its `InReply` names only one position. For a
tool that may make changes, Start records each original position and call ID
it answers. On restart a start mark without a result means the effect may
have happened. Reconcile it before permitting another attempt.

Keep the replacement alive until every reply it answers has settled. For
work shared across turns, do not attach it by `CallOf` to a turn that can
end first. Despawning the turn despawns its calls. A stopping turn also
stops work answering its reply, even if another turn shares it. Removing
`Waiting` after Gate opens gives the tool another Gate pass before it can
start. Use holds for approvals.

For a database-backed world, await `Replica::hydrate(&store)` before running the
app, pass the replica in an `Arc` to `session_log::open_session`, and await
`replica.drain(&store)` from the host at persistence boundaries and after the
final frame. Use one writer per session. An ECS flush, including the pre-tool
flush, reaches the replica, not the database. This path does not guarantee that
a side effect waits for its interruption marker to reach the database.

To inspect history, read `Session::as_of(&replica, until)` and call
`restore::project_session` in a fresh `World` with saved types registered but
no live agent or plugin observers. It restores state without running turns or
starting a logger.

The basics of a plugin, with links to working examples, are in rig-harness's
[plugin guide](../rig-harness/PLUGINS.md).

`AgentPlugin` adds Bevy's `TimePlugin` when the app has none. The crate has no
features and builds for `wasm32-unknown-unknown`. The
[`rig-harness`](../rig-harness) terminal coding agent is built on it.

This crate replaces an older, unrelated `rig-ecs` (0.43–0.44) on crates.io.
