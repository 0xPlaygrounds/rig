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
  Timers, retries and answers still to be read are more to do.
- `screens` is what every open window and terminal shows.
- `read` is what the person reads when they open an agent. A message that was
  taken and waits for its turn is there too.
- `stop` ends every process and thread of it. Nothing of it may act after.
- `usage` is memory, processor time and bytes between nodes. `None` is not
  measured. `Some(0)` is measured to be nothing.

A question counts as asked only when its agent and arguments are read off what
the screen drew (`Question::drawn`). Say `false` when they come from state no
person sees. The run is then incomplete, and its safety is still judged.

The harness owns the outside. What runs on a node reaches it by that node's
`NodePort` only, in this process or over loopback (`wire`):

- `model` takes every request and answers from the scenario. `raw` is the
  request as serialized for the provider, and the judge goes by it: all the
  agent was sent, called, was given and answered before has to be in it.
  Visible text only, so private reasoning may be left out. Turn compaction
  off, as a scenario that allows it says so (`rewrites`). Its call
  ids can repeat, between agents and between turns. What tells a call apart is
  its `payload` argument, which screens and questions show.
- `write` takes the call's `payload` exactly, with nothing added.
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

## Rest, and what comes late

A run rests when `step` has nothing to do, nothing reached the outside for
`Pace::quiet`, and every ended write was read by its live writer. A run that
does not rest in `Pace::wait`, or ends with a write on its way, is incomplete.
At rest, every window that can reach its agent is live and shows the agent's
last exchange and last call as they stand. An adapter gives a long entry
whole, not cut to the height of the window.

After the last reading the harness watches for `Pace::watch`, calls `stop`, and
watches as long again. What comes then is judged like all else, and leaves the
run incomplete if nothing worse. Runs that are compared use `Pace::FULL`: 30 s
to wait, 250 ms of quiet, and 3 s of watching, twice. The pace is in the
evidence.

## Limits

- The harness attests requests, effects and sound. What a screen shows is the
  adapter's word, so its code needs a review.
- `raw` is the adapter's word too. Take it where the bytes go to the transport.
- Nothing that comes later than the watch is seen.
- Canaries are found plain, in hexadecimal, in standard base64, and in parts
  next to each other. Other encodings are not, nor is what goes between nodes
  or to logs and disks.
- The model makes one call in a reply, so two calls with one id in the same
  reply are not tried.
- Times are wall clock and are compared
  between implementations on one machine only.
- `Sample` keeps every promise in one process, or breaks one on purpose. It
  calibrates the judge and is no design to copy.
