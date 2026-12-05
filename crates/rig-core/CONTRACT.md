# The link contract

How a machine, its session and an edge share one link. The types are in `src/link.rs`, `src/session.rs` and
`src/driver.rs`, and their rustdoc states each call's contract. This file holds what spans calls: which frames
may be lost and how each loss is counted, what order is promised, the lane lifecycle as one state table, what
a close and a drop are to the peer, and what a session does in one turn.

A link is a set of lanes, each an ordered reliable stream that ends on its own, plus, in one of two modes,
unordered datagrams. A machine is a pure `step(now, input, out)`: it names the lane of every frame, says per
frame whether it may expire, and may rely on order only inside one lane. The session owns every policy: expiry,
drop counts, the stuck-write bound, admission on a one-socket link, and a close bounded by the clock. An edge
reports facts only.

A step does not log. The reply's machine steps a wire's decoder, and rig-core's own decoders queue what they
have to say: it is logged when the step's items are taken. A companion crate's decoder may still log inside
a step until it has a way to report.

## Loss classes

 Chosen per frame by the call, never by the frame's type.

| Call | Dropped where | Counted as |
|---|---|---|
| `send` | never for age or pressure. If it cannot go, the session fails (`Full`, `Stuck`). It is abandoned only with its lane or its link: by this side's `reset`, a peer's stop, or an abort | `cleared` for a reset or a peer's stop; an abort is not counted |
| `send_until` | in the session only, before hand-over: at `until`, when its lane is over the expirable limit (a frame larger than the byte cap goes at once), by `clear`, `reset`, a peer's stop, or close | `expired`, `evicted`, `cleared` |
| `datagram` | in the session (queue over limit), at the edge (refused), or after the edge took it | `evicted`, `refused`; after `Taken` nothing is known and nothing is counted |

`taken` counts a lane frame only after `start_send` returned `Ok`. `Sent::Dropped` is ordinary loss; an `Err`
from `datagram` is a failed link. `Taken` promises that the edge will not evict the datagram for a later one; it
promises nothing about the network, a connection that fails, or an abort. `clear` drops only expirable frames
that were not handed over. `dropped_bytes` is `Protocol::size`, not wire length.

## Ordering

1. `Opened` is the first input that comes from the link. A `Command` can be stepped before it, and an opening
   that fails gives `Failed` instead. After `Closed` or `Failed` nothing comes.
2. Frames of one lane arrive in the order the peer sent them, none missing, until `Lane(l, Finished)` (complete)
   or `Lane(l, Reset(_))` (may be cut short).
3. Frames sent on one lane leave in the order of the `send` / `send_until` calls, minus the dropped expirable ones.
4. Between two lanes, and between a lane and datagrams: no order, on any edge. A folded link happens to deliver
   in one order; a machine must not use it. The test kit permutes both directions to catch one that does.
5. A frame that refers to earlier frames goes on their lane (see `Tx::send`).
6. A `Tick` comes at or after `deadline()`; an input in hand comes first unless the deadline was already past.

## The lane lifecycle: one state table

A lane has a SEND half and a RECEIVE half, and each ends on its own.
`Lane::dir()` says which halves a lane has at this endpoint: `Both` has two, `Up` only SEND, `Down` only
RECEIVE. The session holds one entry per lane in one type (`src/session/lanes.rs`, `Lanes`). Every lane call of the
machine, every frame and lane event the edge delivers and every hand-over goes through it, and nothing else
decides what a lane may do. A lane with no entry is **not open**. `MAIN` always has an entry, open from the dial.

- **An entry is made** by this side's first `send` or `send_until` on the lane that returns `Ok`, or by the
  peer's `Opened` for it, and by nothing else. Whoever makes it, it starts with every half the lane's direction has, open.
- **An entry leaves** at the moment neither half is live: SEND is live while `Open`, `Finishing` or `Stopped`,
  RECEIVE while open. `MAIN`'s entry never leaves.
- **An id is never reused.** That rule is the machine's, and the peer's. The session keeps no record of an entry
  that left, so a later `send` under that name opens a second lane of that name, and a later `Opened` for it
  is stepped as a new lane. Remembering every id ever used is the unbounded table that G15 forbids.

SEND half (`Both` and `Up` lanes). "Hands" means at the next hand-over: in the same poll as the step, or at the
start of the next poll after a `command`.

| State | `send`, `send_until` | `finish` | `reset(c)` | The edge delivers `Stopped(c)` | Hand-over |
|---|---|---|---|---|---|
| not open (no entry) | `send` over the reliable limit: `Err(Full)`, and no entry is made. Otherwise makes the entry, → `Open`, queues the frame | `Err(NotOpen)` | `Err(NotOpen)` | dropped: the machine is not stepped | nothing |
| `Open` | `send` over the reliable limit: `Err(Full)`. Otherwise queues the frame | → `Finishing` | drops the queue (`cleared`), hands `End::Reset(c)`, → `Over(Reset)` | drops the queue (`cleared`), → `Stopped`; the machine sees `Lane(l, Stopped(c))` | frames, in order, as the edge takes them |
| `Finishing` | `Err(Ended { by: Finished })` | `Ok`, nothing changes | as `Open` | as `Open`; the finish not handed over yet is dropped with the queue | frames; when the queue is empty hands `End::Finish`, → `Over(Finished)` |
| `Stopped` | `Err(Ended { by: PeerStopped })` | lets go: → `Over(PeerStopped)`, hands nothing | the same | dropped | nothing |
| `Over(by)` (the entry is still held for RECEIVE, or is `MAIN`'s) | `Err(Ended { by })` | `Err(NotOpen)` | `Err(NotOpen)` | dropped | nothing |

RECEIVE half (`Both` and `Down` lanes).

| State | The edge delivers a frame | `Opened` | `Finished` or `Reset(c)` | `stop(c)` |
|---|---|---|---|---|
| not open (no entry) | dropped | makes the entry; the machine sees `Lane(l, Opened)` | dropped | `Err(NotOpen)` |
| open | the machine sees `Frame(l, _)` | dropped: the lane is held | the machine sees it; → over | hands `End::Stop(c)`, → over; from this call nothing of the half is stepped |
| over (the entry is still held for SEND, or is `MAIN`'s) | dropped | dropped | dropped | `Err(NotOpen)` |

The direction check comes before both tables. `send`, `send_until`, `finish` and `reset` on a `Down` lane, and
`stop` on an `Up` lane, are `Err(WrongWay)`; a frame or an `Opened` delivered for an `Up` lane is dropped. An
`Err` from a lane call changes nothing and hands nothing, and the session goes on unless the machine passes the
error on with `?`. That holds for every error of every call: each check that can refuse a call, the direction,
the half's state and the limits, runs before anything is changed, so a `send` that is `Full` on a lane with
no entry makes no entry, the lane is still not open, `LinkStats::lanes` is what it was, and a later `Opened`
for it is stepped. `send_until` has no limit that refuses it: over its lane's expirable limit it drops the
oldest expirable frames, and a frame larger than the byte cap is dropped at once (`evicted`), and in both
cases the call is `Ok` and has opened the lane, also when nothing was queued. "Dropped" for something the edge delivered means the machine is not stepped with it and no
state changes. `clear` drops what is queued and expirable and returns the count, 0 in every state but `Open`
and `Finishing`.

What the tables answer, case by case:

- **A lane the peer opened and this side never sent on.** `Opened` made the entry, with SEND `Open` on a `Both`
  lane. So `finish` hands `End::Finish` and `reset` hands `End::Reset`: the peer gets its FIN or its reset.
- **A stop before the peer's header arrived.** There is no entry: `Err(NotOpen)`. Nothing is handed to the edge
  and nothing is remembered. The `Opened` comes later and is stepped, and the machine can stop the lane then.
  `stop` promises "nothing more of this half" only from a call that returned `Ok`.
- **A second end.** A `finish` after a `finish` that is not handed over yet: `Ok`, no change. Any end of a half
  that is over, with its entry held or gone: `Err(NotOpen)`, and the edge is never handed an end twice. A
  `reset` after a `finish` not handed over is legal: it aborts what the finish was waiting behind.
  So a repeated `finish` is `Ok` while the first is pending and `NotOpen` once it was handed over, and when
  that happens is the edge's timing (a blocked lane holds the finish back). This is decided and kept:
  `finish` is idempotent while pending, because nothing has happened yet that a repeat could contradict, and
  an error afterwards, because the half is over like any other. A machine that may finish a lane twice
  writes `.ok()`; one that passes the result on with `?` finishes a lane once.
- **After a stop,** whatever the edge still delivers for the lane's RECEIVE half is dropped by the session: by the
  entry while it is held, and by "no entry" after. An edge filters nothing. The peer's `Stopped` for the lane
  is about the other half and is still stepped.
- **A `Stopped` is stepped only when it ends something** (SEND `Open` or `Finishing`). The half is then held
  until the machine lets it go, so **a machine answers every `Stopped` it is stepped with by `finish` or
  `reset`, in that step**; that call always succeeds, and hands the edge nothing. An unanswered one costs one
  entry, and a `send(..)?` on it ends the session.
- **A two-way lane is held until both halves are over.** A machine that only reads a lane the peer opened
  still finishes its SEND half; otherwise the entry, and the edge's stream, stay until the session ends.
  `Session::close` finishes every lane.
- **A folded link** runs the same table: the session does not know its link is folded. Whatever the table hands
  to the edge other than `End::Finish` of `MAIN` the folded link refuses with `Unsupported`, which fails the
  session at that hand-over; so does a frame handed over after `MAIN` was finished. What the table refuses
  itself (`NotOpen`, `WrongWay`, `Ended`) is returned from the call, as on any link. No end succeeds in
  silence: it is an `Err` from the call, or `Unsupported` at the hand-over.

At the edge, `End::Finish` is a FIN after the frames taken, `End::Reset(c)` a RESET_STREAM now and `End::Stop(c)`
a STOP_SENDING. Each is asked once for a half, and only for a half the session holds as open. A half whose stream
the edge has not got yet (a reset before any frame was taken, a stop while the stream is still opening) is
ended when the edge has it, or by doing nothing. An edge learns of a peer's stop when its transport tells it,
which may be only at its next write on the lane. Lane ends are handed over after the frames of that hand-over,
resets and stops in the order of their calls.

The table is checked against a model over generated sequences, not by examples alone.

## Close and drop, as the peer sees them

| This side does | Folded socket edge | Edge that owns a QUIC or WebTransport connection | Edge that shares a connection between sessions |
|---|---|---|---|
| `session.close(clock)` or `out.close(c)` | `Outgoing::Close(c)` if a status was given, then the sink's close (the closing handshake) | FIN on every lane, then connection close with `c`, settled | FIN on every lane of this session; the connection stays |
| drop, `abort()`, a failed step | the socket is dropped with no closing handshake | the connection is closed with the edge's abort code. The peer's streams see "connection lost", not per-stream resets | RESET_STREAM on every sending side and STOP_SENDING on every reading side of this session |
| a close past its bound, a close that failed, a `close` future dropped part-way | whatever the close had sent stays sent (the close status, the close frame); then the socket is dropped | FINs already sent stay; then the connection is closed with the abort code | FINs already sent stay; the halves still open are reset and stopped |

### What is promised, and what is not

A drop, `abort()` and a failed step start no new orderly end: none
of them starts a FIN or a closing handshake, on any edge. The promise is about what they start, not about
what had left before. An explicit `finish` that was handed over earlier has already sent its lane's FIN (on a
folded link, `finish(MAIN)` has closed the sending side), and a later failure or abort does not take it
back: the peer may have read that lane as ended in order, and then sees the abort for the rest. Once an
orderly close has begun, the promise ends as well. A
FIN or a close status that left cannot be taken back, so a close that passes its bound returns `CloseTimedOut`
to the caller and drops what remains, and to the peer it may already look orderly. A successful close means the queued reliable frames were handed over and the edge's shutdown settled (a `Session::close` on a link that is already gone, with reliable frames still queued, fails with `Unsupported`); it
is not the peer's acknowledgement of anything, and a peer's reply still in flight on an owned connection may be
cut by the close. An abort asks for resets and stops; it does not promise the peer saw them. A close status the
transport cannot carry fails with `Unsupported` before anything is sent. On a folded link that includes a
status asked for after `finish(MAIN)`: the sink is closed, or closing, and the close fails instead of
settling without it. A close begun while the link is still
opening waits for the opening, inside the same bound; it never reports success by dropping the opening. The
close budget is checked first in every poll of a close, by either way of closing: once it is spent the result
is `CloseTimedOut`, also when the edge's shutdown would have been ready in that poll, and nothing more is
handed over. So a close never reports success past its bound.

Once a step called `Tx::close` the link is not read (turn rule 5). Two things follow:

1. Nothing the peer does is seen during the close. A peer's `Stopped` cannot clear a lane that is blocked,
   and a peer's `Closed` or `Reset` is not stepped. The close ends only by settling, by an error of the edge,
   or as `CloseTimedOut`.
2. The machine is never stepped with `Input::Closed` for a close it began.

An edge must not spawn a task or sleep in `Drop` to get per-stream resets out before a connection close:
that fails without the runtime it was written for, and on wasm. A stream type that finishes when dropped is
reset explicitly in the edge's `Drop`.

## What the session does every turn

One `poll_turn`, the same for every kind of call:

1. Drop expirable frames past `until`. Fail with `Stuck` if a lane that holds reliable frames has had none of
   its frames taken for `Limits::stuck`. Both run while the link is still opening.
2. Hand over, up to `budget` lane frames in this poll: pick the first lane (MAIN, then first use) whose head
   frame is reliable and whose `poll_ready` is `Ready`; if there is none, the first lane whose head is expirable
   and ready. Read the clock again at that moment: an expirable head past `until` is dropped and counted, not
   handed over. Repeat.
3. Hand datagrams to `DatagramLink::datagram`; count `Dropped`. A datagram is never retried and never holds a lane.
4. Hand over lane ends, then `poll_flush` once without waiting. On a link that is not a plain reply this runs
   **every turn, queue or no queue**: an edge may hold a frame its lane could not take.
5. Read: unless `Limits::events` untaken events are waiting, or a step has called `Tx::close`, poll
   `poll_recv` for the next input. An input
   the lane table lets through is stepped, and it is the only one stepped in this poll. An input the table
   drops (a lane that is not open, a half that is over) is not stepped, and the next is read in the same
   poll after 1 to 4 ran again. **One poll reads at most `Limits::budget` inputs** (0 is taken as 1), the
   dropped ones and the stepped one together, counted apart from the frames handed over. When that many
   were read and every one was dropped, the session wakes itself and returns `Pending`: the executor gets a
   turn, not a promise that other tasks run before the next poll; with `budget = 1` that is one read per poll. After a step, read the
   clock again, repeat 1 to 4 for what the step queued, inside what is left of this poll's hand-over
   `budget`, and return. When that budget is spent and lane frames remain, the session wakes itself
   before it returns. Either budget being spent with work left triggers a self-wake, the read budget on
   dropped inputs or the hand-over budget with lane frames remaining, and nothing else in a turn does; in both
   cases the `Pending` gives the executor a turn, in which it may run other tasks, not a guarantee. A step that
   ends the session with `Break` while its link lives is such a step: what it queued is handed over in that
   poll, inside the same budget, and a close it asked for with `Tx::close` is driven once, there. A step given
   the link's `Closed` or `Failed`, and a step that returned an error, hand nothing over: the link is gone.
   After the turn that ended a session every turn is `Break`, hands nothing over and checks no bound, and a
   command is not stepped; so a command whose step ends the session has nothing handed over by a turn. What an
   ended session still holds goes with `Session::close` where the link lives, and is abandoned with it
   otherwise. At the
   events cap the link is not read and nothing wakes the turn when the owner takes an event: that is the owner's
   backpressure, and the owner drains events between turns.
6. If nothing was ready, arm one timer for the earliest of `deadline()`, the next expiry and the stuck bound.
   Once a close has begun, the close's bound stands in place of the stuck bound: the stuck deadline of a lane
   blocked since before the close is not armed, so the timer is never one already past.
7. No lock, no task, no channel. `Up = Infallible` makes 1–4 dead code; a plain reply's link is not a `Link`.

## A folded link: one socket

`Opened::duplex` folds every lane onto one ordered reliable stream each way. Three rules bound how long a
control frame waits behind frames that may expire.

1. **One frame at a time.** The folded link reports a lane ready only after the flush of the previous
   hand-over returned and the sink is ready. So at most one frame sits between the session and the socket,
   and every other frame is still in the session, where expiry, `clear` and order apply.
2. **Reliable before expirable.** Turn step 2: an expirable frame is offered only when no lane has a reliable
   frame at its head. It is "at its head", not "anywhere in a queue": a commit queued behind its own appends
   waits for them (ordering rule 5), so holding every expirable frame back while any reliable frame is queued
   would deadlock that lane. Expiry removes the appends ahead of a commit; it does not remove the commit's own
   wait for the socket, which `Limits::stuck` bounds. Neither rule passes bytes already handed over, and a
   flush is local: it is not the peer's acknowledgement.
3. **Edge socket settings.** A native socket edge that uses `Opened::duplex` makes "flushed" mean "left user
   space and nearly left the kernel": no user-space write buffer, no send delay (`TCP_NODELAY`), and a bounded
   kernel backlog of unsent bytes. The bound on control's wait belongs to a measured configuration (the
   operating system, the socket stack and the values of the three settings), not to a setting: an edge claims
   it only for a configuration it ran against its pass mark, says so in its documentation otherwise, and
   reports a setting it could not apply.

Bytes in flight and in the peer's receive buffer cannot be passed or recalled. Control therefore waits behind
the bytes already ahead of it: one frame with its framing, the unsent bytes the kernel holds, the bytes in
flight, and what the peer has buffered and not read. A peer that reads slower than real time is outside what
any one-socket design can fix.

The same table runs a folded link: the session does not know its link is folded. A two-way lane both sides
open under one name at once is held as one lane. Since a folded link can end only its main lane, a protocol
for one names a fixed set of lanes and does not number them at run time.

## The test kit

The feature `kit` builds `rig_core::kit`: a memory link with real lanes and scripted per-lane readiness, the
same link folded, a manual clock, `interleave` and `permute` for seeded orders, and `kit::model`, the lane
table a second time as one pure function, with a generator of operation sequences. A machine with more than
one lane is tested under `permute`, on what it reads and on the order its frames are handed over. A session
on any edge agrees with the model after every operation.
