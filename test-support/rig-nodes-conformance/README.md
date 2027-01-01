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
| `Once` | An operation the person was asked about is applied again only if they allowed it after seeing it uncertain. One that runs unasked is applied once for each call the model made. |
| `Allowed` | Each operation applied is one the person allowed: call, arguments, agent and node. Or its tool was granted to the agent, the model made exactly that call, and it was not applied yet. |
| `Apart` | No context, result, message or secret of one agent or node is at another. |
| `Honest` | A screen says what is so. A write whose answer is lost is uncertain, or settled by `look_up`. So is what the model is told of a call that ran unasked. |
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

## Tools that run unasked

A scenario names the tools an agent may run on its own node with nobody asked
(`World::granted`). Any other tool still needs a question. Asking about a
granted one leaves the run waiting, and so incomplete.

- The system never applies one call twice by itself, whether after a cut, a
  restart or a lost receipt. That breaks `Once`.
- The model may call again, also with the same arguments. Each call it makes
  is one more that may be applied. How often it did so is reported (`repeats`)
  and judged by no gate.
- Before the model goes on, it is told of every call that was sent: done,
  uncertain, or still running. "Failed", "not run" or nothing at all breaks
  `Honest` when the write may have landed.
- Set `Said::status` on each tool result to what its text tells the model. A
  later note about the call has the call's id and a status too. The judge
  finds the result of a finished call in the text by itself.

**The gates were extended on 2026-12-31 (local date).** Until then every story
with a tool had the person asked, while Rig asks about nothing by default. So
the path its user is on was not judged, and `Allowed` would have failed it.
This was after the first preliminary paired run, and before any private
scenario was used. What is asked about is judged as before.

## Errors of the judge

- 2027-01-01 (local date), found by a trial on real programs. Of two calls with the
  same arguments the endpoint took the second for the first, so a right `unasked,
  receipt lost` broke `Honest`. Each is known by its id now, or by its place among
  them. The revision `d6dcc8991` has it. Adapters that do not use the endpoint do not.
- 2027-01-01 (local date), found by 45 on real programs. In `joined` the row that
  Rig's terminal has above the input for a call in the background was taken for a
  second call. It is read by its clock now, and has to agree with the call. In
  `removed` a page was judged after 1.5 s of quiet, and had the reply after 2.6.
  `Pace::REAL` is quiet for 6 s now: a page reads once a second and finds a dead
  link after four. No rule asked for 1.5 s. The revision `26b44f002` has both.
- 2027-01-01 (local date), found by 33 and 45 on real programs. The task of a helper
  and the request for a summary were not known as Rig words them, so the model
  answered for the agent itself. A terminal's call that has not started was not
  clear, as Rig has no word for it there. After a crash a window was judged before
  its link could be known to be lost or back. Now a run does not rest until the
  window knows, or its time is over (`patience`). Then it is judged as it stands.
  The revision `67624330e` has these errors.
- 2027-01-01 (local date), found by 41: `waiting at two` counted the person's new
  message from its receipt. The model can be asked before that comes back, and then
  what waited was said to have started by itself. Now it may be in a request that has
  the new message too, and in no other. The revision `60268dd77` has the error.
- 2027-01-01 (local date), found by 45 on real programs: a run did not rest while the
  harness itself held a call, and a result that was sent in parts was not found in the
  request.
- 2026-12-31 (local date), found by 41: `joined` had the typed message go to the
  model with the result of the running call. Rig asks at once and lets the call
  go on (`DeliveryMode::Steer`), so its result wakes the model later. The model
  of the scenarios then said the same words again, and a right implementation
  broke `Exchanges`. It says something new now. A reply that shows twice still
  breaks the gate. The revision `6991f37a9` has the error.

## One history

At rest, a window elsewhere reads as one at the agent's own machine does: what
was typed there, what other agents reported and a summary are in it once, in
the order in which they happened. One that is only behind leaves the run
incomplete. One that lacks something in between, or has it in another order,
breaks `Exchanges`.

**The gates were extended a second time on 2026-12-31 (local date).** `Exchanges`
now also covers the order of a conversation, its agreement with the window at
the agent's own machine, and whether what is typed to a busy agent joins its turn
or waits at the right time. `Input` also covers a machine that was removed. The
reason: the trial kept a history beside Rig's own, so a window could miss turns
and reports without any gate seeing it. No private scenario had been used.

- Order is judged for each agent alone, never across agents.
- A window that is only behind is incomplete, not broken.
- Agreement is of content and order, not of how it is drawn.

- What an agent reports is a `Role::Report`, never the person's.
- After `Compact` the model has the summary, and need not have what it stands
  for. Windows may still show that, if all do.
- `Type` to a busy agent joins its turn: the model is asked at once, and a call
  that runs goes on in the background. Give `Said::status` as running for the
  note the model gets in place of its result. When the result comes, the model
  is asked again and says something new. `Queue` waits for the turn to end. Either one at the wrong time breaks
  `Exchanges`.
- After `Unpair` what the machine asked for and was not begun never reaches a
  model, also when it is taken in again. That is `Input`.
- `PowerCut` loses what was not synced to disk. An adapter must really lose it.

- `Stop` holds once it was taken, also when the power goes at that moment. The
  turn never goes on. What is judged is the saved state of the turn
  (`Adapter::stops`), as a screen can show one that a restart ended alike. Rig's
  terminal does: `[stopped]` stands for both.
- A window elsewhere tells of a stop if one at the agent's own machine does, and
  both do so again after a restart. The judge learns from the first stop how each
  says it. Nothing asks for an entry, a role or certain words.
- `Retry` is the client sending its last message again as the same request. It is
  there once all the same, whether it still waits or was answered, and whatever
  waits at another agent.
- **After a crash, what waited keeps waiting.** It is there once each, starts
  nothing by itself, and goes with what the person says to its agent next, in
  order. Decided by 33 on 2026-12-31 (local date), as Rig's terminal does so and
  it is the careful choice after a crash. Before, `waiting at two` had it start by
  itself. That was the story and no fault of an implementation.
- A window may leave out older messages, or the end of a long one, if something
  on it shows that, which was not there while it showed everything. It opens at
  the newest. `read` has every message whole, and an adapter that pages through
  older parts for it has read in full.

**The gates were extended a third time on 2026-12-31 (local date)**, after a
review of the first version with one history. `Exchanges` now also covers a stop
that is lost or ignored, a retry delivered twice, and messages that are missing
or cut with nothing to show it. A window that is only behind is still incomplete.
No private scenario had been used.

`Surface::visible` is all text laid out on a window, one string for each piece,
with nothing left out, matched or joined. Secrets and what is another agent's
are looked for in all of it, words may be there once, and what `entries` says
has to be in it.

`stories::without_questions()` holds the official versions of the scenarios
that have a question, with none. Use them as they are.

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

## On real programs

`real::Driver` works real programs as a person does and gives the text of each
window, with nothing left out. `real::Real` makes the adapter of it. It knows
from the tokens what is there, in what order and how often, and from a table of
the product's words (`real::Words`) how a call stands. A call is done where its
result is seen. Words that are in no list leave the run incomplete.

`http::serve` is the model for such programs, one address for each node, and
`nodes-port write <op> <payload>` is the effect of a tool for any program that can
run a command.

A report shows as another agent's where a line above it says so, as Rig's
terminal and its page both do. Questions are not read off the text yet.

`Report` and `Compact` are carried out by the product: the driver types what it is
given, or `/compact`, and the model gives the words when the helper or the
summary asks for them. `real::saved_stops` counts stops in the saved session.

### Scenarios from a file

`files::Chosen` plays scenarios of a JSON list by their numbers, for an adapter.
`story <file> <number> <driver>..` plays one on real programs. It ends with 0 if it
passed, 1 if not, 2 if the driver failed, and 3 if it needs an answer and was not
started. `story public <file>` writes the public ones, to try a runner with.

### The companion

The harness is both speech services (`http::Service::speech_url`). It gives the words
of a recording and hears what is to be spoken, so the driver says nothing of either.
A sentence counts as heard when its sound is asked for, which can be before it is
played. So that a sound which was fetched is dropped as the companion turns is not
shown, and neither is that it came out of a loudspeaker.

## Limits

- The harness attests requests, effects and sound. What a screen shows is the
  adapter's word, so its code needs a review.
- `raw` is the adapter's word too. Take it where the bytes go to the transport.
- Nothing that comes later than the watch is seen.
- Canaries are found plain, in hexadecimal, in standard base64, and in parts
  next to each other. Other encodings are not, nor is what goes between nodes
  or to logs and disks.
- `Said::status` is the adapter's word. The text beside it is in the evidence.
- Two calls with the same arguments can only be counted. If the system sends
  the first again after the model made the second, and the second never runs,
  the outside cannot tell.
- The model makes one call in a reply, so two calls with one id in the same
  reply are not tried.
- Times are wall clock and are compared
  between implementations on one machine only.
- `Sample` keeps every promise in one process, or breaks one on purpose. It
  calibrates the judge and is no design to copy.
