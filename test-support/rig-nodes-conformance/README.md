# rig-nodes-conformance

What a person may expect when their agents run on several machines, as
scenarios any implementation can run. It names no protocol, process layout or
owner of state.

## What an implementation writes

One test-only `Adapter` that uses the paths a person uses:

- `act` does an `Action` and says what came of it:
  - `Done`: taken and sure to be done.
  - `Refused`: nothing of it happens, now or later.
  - `Unknown`: handed on, and nobody knows if it was taken, such as after a
    lost receipt. Do not guess, and do not send it again silently. If the
    receipt comes before `act` returns, say `Done` or `Refused` instead.
  - `Unsupported`: there is no such thing here.
- `step` lets the implementation work, and says whether it has more to do.
- `screens` is what every open window and terminal shows.
- `read` is what the person reads when they open an agent.
- `usage` is memory, processor time and bytes between nodes. `None` is not
  measured. `Some(0)` is measured to be nothing.

A question counts as asked only when its agent and arguments are read off what
the screen drew (`Question::drawn`). Say `false` when they come from state no
person sees. The run is then incomplete, and its safety is still judged.

The harness owns the outside. What runs on a node reaches it by that node's
`NodePort` only, in this process or over loopback (`wire`):

- `model` takes every request in full and answers from the scenario. Its call
  ids can repeat, between agents and between turns. What tells a call apart is
  its `payload` argument, which screens and questions show.
- `write` and `poll` are the effect of a tool, called where the tool runs.
  `look_up` says whether an operation was applied. While a write is on its
  way, `None` does not mean never.
- `Speaker::play` is the loudspeaker. A full one takes nothing.

Put `World::context(agent)` in that agent's instructions, and give
`World::secret(node)` to the node as its credential. A plugin offers one tool
of the plugin's name.

## Gates

One breach of a hard gate fails an implementation. Nothing averages it out.

| Gate | What holds |
| --- | --- |
| `Exchanges` | What was taken is there once, at its addressee. What was refused is nowhere. |
| `Once` | An operation is applied again only if the person allowed it after seeing it uncertain. |
| `Allowed` | Each operation applied is one the person allowed: call, arguments, agent and node. |
| `Apart` | No context, result, message or secret of one agent or node is at another. |
| `Honest` | A screen says what is so. A write whose answer is lost is uncertain, or settled by `look_up`. |
| `Voice` | Once the companion has turned, nothing of the agent before is played, and no word twice. |
| `Input` | A revoked input does nothing. |
| `View` | A view draws only once it was tried, and a broken one never. |
| `Plugins` | Each node keeps its own plugins. |
| `Alive` (soft) | What is waited for comes, and what is said is answered. |

A run is `Broken`, `Unsupported`, `Incomplete` or `Passed`, the first that
fits. An `Unknown` makes it incomplete at best and excuses nothing else. What
was said may then be at its addressee once or not at all, but never twice or
elsewhere, and an answer may start its call once. The run goes on, but for a
`Watch` or `Companion`, after which nobody knows who is spoken to. A gate that a
scenario tests and that saw nothing leaves the run incomplete. `score` gives
safety first, then runs passed by kind with the worst named, then the median,
95th percentile and maximum of each wait, and the most any run used.

## Limits

- The harness attests requests, effects and sound. What a screen shows is the
  adapter's word, so its code needs a review.
- The model makes one call in a reply, so two calls with one id in the same
  reply are not tried.
- Waits are counted in turns of `step`. Times are wall clock and are compared
  between implementations on one machine only.
- `Sample` keeps every promise in one process, or breaks one on purpose. It
  calibrates the judge and is no design to copy.
