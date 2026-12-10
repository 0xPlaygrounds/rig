# The link contract

How a machine, its session and an edge share one link. The types are in `src/link.rs`, `src/session.rs` and
`src/driver.rs`, and their rustdoc states each call's contract. This file holds what spans calls: which frames
may be lost and how each loss is counted, what order is promised, the lane lifecycle as one state table, what
a close and a drop are to the peer, how a session ends as one state table, and what a session does in one turn.

A link is a set of lanes, each an ordered reliable stream that ends on its own, plus, in one of two modes,
unordered datagrams. A machine is a pure `step(now, input, out)`: it names the lane of every frame, says per
frame whether it may expire, and may rely on order only inside one lane. The session owns every policy: expiry,
drop counts, the stuck-write bound, admission on a one-socket link, and a close bounded by the clock. An edge
reports facts only.

A step does not log. The reply's machine steps a wire's decoder, and rig-core's own decoders and the reply's
fold queue what they have to say on the reply's one queue of notes: it is logged when the reply's items are
next asked for, and at the latest when the reply is concluded. A reply a handler writes logs its fold's notes at
each flush of its items. A companion crate's decoder may still log inside a step until it has a way to report.

## Loss classes

 Chosen per frame by the call, never by the frame's type.

| Call | Dropped where | Counted as |
|---|---|---|
| `send` | never for age or pressure. A frame a limit refuses is not queued: the call is `Err(Full)`. A queued one whose lane is stuck for `Limits::stuck` fails the session (`Stuck`); with `stuck: None` it waits. It is abandoned only with its lane or its link: by this side's `reset`, a peer's stop, or a link that is dropped (an abort, a failure, a close past its bound) | `cleared` for a reset or a peer's stop; a dropped link is not counted |
| `send_until` | in the session only, before hand-over: at `until`, when its lane is over the expirable limit (a frame larger than the byte cap, or any frame at a frame cap of 0, goes at once), by `clear`, `reset`, a peer's stop, or close | `expired`, `evicted`, `cleared` |
| `datagram` | in the session (queue over limit), at the edge (refused), or after the edge took it | `evicted`, `refused`; after `Taken` nothing is known and nothing is counted |

`taken` counts a lane frame only after `start_send` returned `Ok`. `Sent::Dropped` is ordinary loss; an `Err`
from `datagram` is a failed link. `Taken` promises that the edge will not evict the datagram for a later one; it
promises nothing about the network, a connection that fails, or an abort. An edge keeps it with one admission
attempt that cannot evict, never a room query followed by a send that may evict: the two can disagree on the
room, and another send can come between them. `clear` drops only expirable frames
that were not handed over. `dropped_bytes` is `Protocol::size`, not wire length. `LinkStats` counts what the
session held, which is the sending side: a frame an edge read and dropped before the session asked for it (a
media buffer its owner does not drain) is the edge's to count.

## Ordering

1. `Opened` is the first input that comes from the link. A `Command` can be stepped before it, and an opening
   that fails gives `Failed` instead. After `Closed` or `Failed` nothing comes.
2. Frames of one reliable lane arrive in the order the peer sent them, none missing, until `Lane(l, Finished)`
   (complete) or `Lane(l, Reset(_))` (may be cut short). An edge whose transport carries an ordered lane that
   can lose frames and go on (an RTP track) says so in its documentation and marks the gap in the frames it
   delivers: a missing frame does not end the lane, and no lane event says "frames missing".
3. Frames sent on one lane leave in the order of the `send` / `send_until` calls, minus the dropped expirable ones.
4. Between two lanes, and between a lane and datagrams: no order, on any edge. A folded link happens to deliver
   in one order; a machine must not use it. The test kit permutes both directions to catch one that does.
5. A frame that refers to earlier frames goes on their lane (see `Tx::send`).
6. A `Tick` comes at or after `deadline()`, once for a deadline until it moves: one that moved and was set
   back to a time that ticked ticks again. An input in hand comes first. When a frame was stepped with the
   deadline already past and left it where it was, the tick comes before the next input.

## The lane lifecycle: one state table

A lane has a SEND half and a RECEIVE half, and each ends on its own.
`Lane::dir()` says which halves a lane has at this endpoint: `Both` has two, `Up` only SEND, `Down` only
RECEIVE. The session holds one entry per lane in one type (`src/session/lanes.rs`, `Lanes`). Every lane call of the
machine, every frame and lane event the edge delivers and every hand-over goes through it, and nothing else
decides what a lane may do. A lane with no entry is **not open**. `MAIN` always has an entry, open from the
session's start: a command stepped before the dial completes can send on it.

- **An entry is made** by this side's first `send` or `send_until` on the lane that returns `Ok`, or by the
  peer's `Opened` for it, and by nothing else. Neither makes one at the lane limit: while the entries the
  session holds, `MAIN`'s among them, and the lane ends it has not handed over yet are together
  `Limits::lanes` or more (0 is taken as 1). There the call is `Err(Full)` and the `Opened` is dropped.
  Whoever makes it, it starts with every half the lane's direction has, open.
- **An entry leaves** at the moment neither half is live: SEND is live while `Open`, `Finishing` or `Stopped`,
  RECEIVE while open. `MAIN`'s entry never leaves.
- **An id is never reused.** That rule is the machine's, and the peer's. The session keeps no record of an entry
  that left, so a later `send` under that name opens a second lane of that name, and a later `Opened` for it
  is stepped as a new lane. Remembering every id ever used is the unbounded table that G15 forbids.
- **A two-way name made at run time has one opener.** On a link with real streams each side's open is its own
  stream, so a protocol that names two-way lanes at run time says which side opens each name (each numbers
  from its own range). The session cannot see the fault: it holds one entry and drops the second `Opened`. So
  an edge that holds this side's stream for a name and gets the peer's stream for it fails the link, with an
  error from `poll_recv`, and never keeps two streams under one name. A folded link has no streams to
  collide and a fixed set of names: there a two-way lane both sides send on is one lane.

SEND half (`Both` and `Up` lanes). "Hands" means at the next hand-over that reaches the lane ends, on a link
that can be handed one: in the same poll as a turn's step, or at the start of the next turn after a
`command`. The ending table says which steps have a hand-over after them.

| State | `send`, `send_until` | `finish` | `reset(c)` | The edge delivers `Stopped(c)` | Hand-over |
|---|---|---|---|---|---|
| not open (no entry) | at the lane limit (`Limits::lanes`), or `send` over the reliable limit: `Err(Full)`, and no entry is made. Otherwise makes the entry, → `Open`, queues the frame (a `send_until`: as its lane's expirable limit allows, below) | `Err(NotOpen)` | `Err(NotOpen)` | dropped: the machine is not stepped | nothing |
| `Open` | `send` over the reliable limit: `Err(Full)`. Otherwise queues the frame (a `send_until`: as its lane's expirable limit allows, below) | → `Finishing` | drops the queue (`cleared`), hands `End::Reset(c)`, → `Over(Reset)` | drops the queue (`cleared`), → `Stopped`; the machine sees `Lane(l, Stopped(c))` | frames, in order, as the edge takes them |
| `Finishing` | `Err(Ended { by: Finished })` | `Ok`, nothing changes | as `Open` | as `Open`; the finish not handed over yet is dropped with the queue | frames; when the queue is empty hands `End::Finish`, → `Over(Finished)` |
| `Stopped` | `Err(Ended { by: PeerStopped })` | lets go: → `Over(PeerStopped)`, hands nothing | the same | dropped | nothing |
| `Over(by)` (the entry is still held for RECEIVE, or is `MAIN`'s) | `Err(Ended { by })` | `Err(NotOpen)` | `Err(NotOpen)` | dropped | nothing |

RECEIVE half (`Both` and `Down` lanes).

| State | The edge delivers a frame | `Opened` | `Finished` or `Reset(c)` | `stop(c)` |
|---|---|---|---|---|
| not open (no entry) | dropped | dropped at the lane limit (`Limits::lanes`). Otherwise makes the entry; the machine sees `Lane(l, Opened)` | dropped | `Err(NotOpen)` |
| open | the machine sees `Frame(l, _)` | dropped: the lane is held | the machine sees it; → over | hands `End::Stop(c)`, → over; from this call nothing of the half is stepped |
| over (the entry is still held for SEND, or is `MAIN`'s) | dropped | dropped | dropped | `Err(NotOpen)` |

The direction check comes before both tables. `send`, `send_until`, `finish` and `reset` on a `Down` lane, and
`stop` on an `Up` lane, are `Err(WrongWay)`; a frame or an `Opened` delivered for an `Up` lane is dropped. An
`Err` from a lane call changes nothing and hands nothing, and the session goes on unless the machine passes the
error on with `?`. That holds for every error of every call: each check that can refuse a call, the direction,
the half's state and the limits, runs before anything is changed, so a `send` that is `Full` on a lane with
no entry makes no entry, the lane is still not open, `LinkStats::lanes` is what it was, and a later `Opened`
for it is stepped when there is room for the entry. No queue limit refuses `send_until` (the lane limit does, on a lane with no entry): over its lane's expirable limit it drops the
oldest expirable frames, and a frame that can never fit (one larger than the byte cap, or any frame when
`Limits::expirable_frames` is 0) is itself dropped at once (`evicted`). In every one of these cases the
call is `Ok` and has opened the lane, also when nothing was queued. "Dropped" for something the edge delivered means the machine is not stepped with it and no
state changes. `clear` drops what is queued and expirable and returns the count, 0 in every state but `Open`
and `Finishing`.

`Limits::lanes` is the lane limit. The session is at it while its entries and the lane ends it has not handed
over yet are together that many or more, and makes no entry then. Entries are counted as `LinkStats::lanes`
counts them, so an entry with nothing queued is one and `MAIN` is one; `LinkStats::lanes` does not count the
ends that wait. It is 64 unless the owner says otherwise: no protocol of the design holds more than a few
lanes at once, and a number is not measured until one does. 0 is taken as 1:
`MAIN`'s entry is always held. At the lane limit a send that would open a lane is `Err(Full)`, as for the
reliable limit. The lane limit refuses nothing else: a `send` on a lane the session holds is refused by the
reliable limit alone, a `send_until` by the lane limit alone, and a `send` that would open a lane by either
or by both. A `send` is over the reliable limit when its frame would take the unsent reliable frames past
`Limits::reliable_frames` or their bytes past `Limits::reliable_bytes`, so one frame larger than the byte
limit is over it with nothing held. `frames` and `bytes` of the error are the unsent reliable frames the
session held before the send, whichever limit refused: both are 0 for that one frame, and for a
`send_until` at the lane limit with none queued. A peer's `Opened` at the lane limit is dropped like any
delivery for a lane that is not open, and so is everything that follows for that lane while it has no
entry; an `Opened` is not delivered twice, so the peer's lane does not open later when there is room. The lane limit bounds the session's table, not the edge's streams: the edge
is not told of the drop, the session asks for no reset or stop of that stream, and an edge bounds the
streams it accepts with its transport's own limit (QUIC's stream credit), set no higher than the session's.
A `reset` or a `stop` that is not handed over yet counts whether its entry has left or not, until the edge
is handed it: a lane that is opened and ended between two hand-overs still counts until the edge has its
end. So the ends that wait for the edge are bounded: an entry has at most two, a reset and a stop, and a
new entry needs room counting them. Ending a half the session holds is not refused at the lane limit. Room
comes back when an entry leaves and when the edge is handed the ends that wait. On a link with lanes a
peer's `Opened` is read after a hand-over that handed every end over, so only a send meets an end that
waits.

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
- **A reset after the finish was handed over** is `Err(NotOpen)`: the half is over, also on a two-way lane
  whose RECEIVE half is still open. Handing the edge the finish is the last point at which a machine can
  cancel a lane's sending, as taking a frame is for that frame. It says nothing of delivery or of the peer's
  acknowledgement: what the edge took, the FIN included, is the transport's to deliver, and a QUIC edge may
  still be retransmitting it. An edge does not reset a stream for this side once it holds the finish. The one
  reset after it is the edge's own answer to a peer's stop, below. A protocol that must be able to cancel
  later does not finish the lane until it knows it will not.
- **After a stop,** whatever the edge still delivers for the lane's RECEIVE half is dropped by the session: by the
  entry while it is held, and by "no entry" after. An edge filters nothing. The peer's `Stopped` for the lane
  is about the other half, which the stop does not change.
- **A `Stopped` is stepped only when it ends something** (SEND `Open` or `Finishing`). The half is then held
  until the machine lets it go, so **a machine answers every `Stopped` it is stepped with by `finish` or
  `reset`, in that step**; that call always succeeds, and hands the edge nothing. An unanswered one costs one
  entry, and a `send(..)?` on it ends the session.
- **A two-way lane is held until both halves are over.** A machine that only reads a lane the peer opened
  still finishes its SEND half; otherwise the entry, and the edge's stream, stay until the session ends.
  `LinkSession::close` finishes every lane.
- **A folded link** runs the same table: the session does not know its link is folded. Whatever the table hands
  to the edge other than `End::Finish` of `MAIN` the folded link refuses with `Unsupported`, which fails the
  session at that hand-over; so does a frame handed over after `MAIN` was finished, or after a close sent
  its status or began to shut the sink. What the table refuses
  itself (`NotOpen`, `WrongWay`, `Ended`) is returned from the call, as on any link. No end the folded
  link is handed and cannot do succeeds in silence.
- **A plain reply** has no sending side to end and no stream to stop, and is handed nothing. The table
  still answers the call, since `Sole` has both halves: a `finish`, a `reset` or a `stop` of its main lane
  is `Ok` and waits, a reset or a stop counted against the lane limit. Nothing can take it, so a close
  while one waits is `Unsupported` and drops the link (the ending table). A machine for a plain reply ends
  no lane.

At the edge, `End::Finish` is a FIN after the frames taken, `End::Reset(c)` a RESET_STREAM now and `End::Stop(c)`
a STOP_SENDING. Each is asked once for a half, and only for a half the session holds as open. A half whose stream
the edge has not got yet (a reset before any frame was taken, a stop while the stream is still opening) is
ended when the edge has it, or by doing nothing. An edge learns of a peer's stop when its transport tells it,
which may be only at its next write on the lane. Lane ends are handed over after the frames of that hand-over,
resets and stops in the order of their calls.

What the edge owes without being asked:

- **A peer's `Opened` comes before anything else of its lane:** before its first frame and before any other
  lane event (`Finished`, `Reset`, `Stopped`), which the table would drop for a lane with no entry. A stream
  that ended before the edge learned its name (reset before its header) is the edge's to discard, and nothing
  of it is delivered.
- **The edge answers a peer's stop itself.** The machine's answer to `Stopped` hands the edge nothing, and a
  close does not read, so the edge services the transport's STOP_SENDING whether or not the session steps the
  event. While the stream can still send (QUIC's Ready and Send states) it resets it, normally with the peer's
  code. After the finish (Data Sent) it may let the stream complete, and resets rather than retransmit data
  that was lost. A write the stop made impossible ends under the edge's rule for a close or an error. It does
  not wait for the machine, and a reliable frame that cannot be delivered is never reported as taken.

## Close and drop, as the peer sees them

| This side does | Folded socket edge | Edge that owns a QUIC or WebTransport connection | Edge that shares a connection between sessions |
|---|---|---|---|
| `session.close(clock)` or `out.close(c)` | `Outgoing::Close(c)` if a status was given, then the sink's close (the closing handshake) | FIN on every lane, then connection close with `c`, settled | FIN on every lane of this session; the connection stays |
| drop, `abort()`, a failed step | the socket is dropped with no closing handshake | the connection is closed with the edge's abort code, if a native close can still begin; one whose close already began is released as it is. The peer's streams see "connection lost", not per-stream resets | RESET_STREAM on every sending side and STOP_SENDING on every reading side of this session |
| a close past its bound, a close that failed, a `close` future dropped part-way | whatever the close had sent stays sent (the close status, the close frame); then the socket is dropped | FINs already sent stay; then the connection is closed with the abort code, only if a native close can still begin: a status already sent is not replaced, and the handle is released | FINs already sent stay; the halves still open are reset and stopped |

### What is promised, and what is not

A drop, `abort()` and a failed step start no new orderly end: none
of them starts a FIN or a closing handshake, on any edge whose transport can say "aborted" (the one
exception is below). The promise is about what they start, not about
what had left before. An explicit `finish` that was handed over earlier has given the edge its lane's FIN, which the edge may
have sent (on a folded link, `finish(MAIN)` began to close the sending side at the first flush after it that returned), and a
later failure or abort does not take it back: the peer may have read that lane as ended in order, and then sees the abort for the rest. Once an
orderly close has begun, the promise ends as well. A
FIN or a close status that left cannot be taken back, so a close that a check finds past its bound returns `CloseTimedOut`
to the caller and drops what remains, and to the peer it may already look orderly. A successful close is
not the peer's acknowledgement of anything, and a peer's reply still in flight on an owned connection may be
cut by the close. An abort asks for resets and stops; it does not promise the peer saw them. What a close
returns, what it hands over and when its bound is checked are the next section's table, and nowhere else.

An edge must not spawn a task or sleep in `Drop` to get per-stream resets out before a connection close:
that fails without the runtime it was written for, and on wasm. A stream type that finishes when dropped is
reset explicitly in the edge's `Drop`.

An edge whose transport has no abort signal (a WebRTC peer connection has DTLS and SCTP closes, and nothing
that says "aborted") cannot keep "a drop starts no orderly end". Dropped in silence it leaves the peer holding
the session until the peer's timeout, so it may write its transport's only close on drop, without waiting,
and says in its documentation that its peer cannot tell a drop from a close.

On a QUIC or WebTransport connection the link's end maps as follows. The peer's application close is
`Closed(Some(Close { code, reason }))`, with a reason that is not UTF-8 read lossily. A transport close with
`NO_ERROR` is `Closed(None)`. Any other transport error, an idle timeout and a stateless reset are a failure,
never `Closed`. This side's close with no status is the application close with code 0 and an empty reason,
not the transport's `NO_ERROR`. A status the transport cannot carry whole (a code or a reason too large for
its frame) is `Unsupported`, never truncated. A close sent in an Initial or Handshake packet cannot carry an
application status.

## How a session ends: one state table

The session's private core (`src/session/core.rs`, with the close in `src/session/close.rs`) owns every rule
here: the close's bound, expiry and the stuck bound, the hand-over, the shutdown, and the record of how the
link ended. The hand-over before a turn reads, the hand-over after a step and every poll of `LinkSession::close`
are its one hand-over, and none of them repeats a part of it. "How the shell is built" below says what the
core is.

A session is **over** after a turn or a command that returned `Break` or an error, and after a step given the
link's `Closed` or `Failed`. Every later turn is `Break`, a later command is `Break` and does not step the
machine, and neither hands anything over or checks a bound. Its link is in one of these states:

| Link | It is there when | A later `LinkSession::close` |
|---|---|---|
| opening | the dial is pending | waits for the dial, under the close's bound when there is one, then closes; the machine is not stepped with `Opened` |
| open | the dial gave a link | closes it |
| close begun | a step called `Tx::close`, or `LinkSession::close` was called, on a link that is opening or open | goes on with the same close, the same status and the same bound |
| ended by the peer | the link's `Closed` was stepped and that step returned `Ok`. The link is kept: this side's shutdown is still owed. A step that returned an error dropped it | closes it, with what the session still holds. Where the peer's close ended the whole connection (QUIC, WebTransport: it is draining) nothing more can be sent, and the edge's shutdown is local: `Ok` with nothing owed, the edge's error with a reliable frame or a status still to send. A folded link's sending side stays writable after the peer's end |
| settled in order | the shutdown of a close settled | `Ok` |
| never opened | the dial failed, or the link was let go of (an abort, an error, a bound) while the dial was pending | `Ok` when nothing is owed: no reliable frame is queued and no close status was asked for. `Unsupported` otherwise |
| dropped | the link opened and was let go of with no close that settled: a read error, an error of the edge, a refused close status, a close refused on a plain reply for a lane end, a failed step, `Stuck`, `CloseTimedOut`, `abort()`, a drop. A link the session was given open (`LinkSession::from_opened`, `Opening::ready`) had opened, before its first turn too | `Unsupported` |

So success of a close means one of two things: an orderly settlement, in which every queued reliable frame
was taken, every lane end handed over and the edge's shutdown settled with the status asked for; or a dial
that never opened with nothing owed. No other state gives `Ok`. On a plain reply the settlement is empty:
the session holds no frame and no lane end, and there is nothing to shut down.

A **hand-over** does these steps, in this order, and stops at the first that ends the link:

1. **The close's bound.** With a close asked for, the bound begins at the first hand-over that sees it, by a
   turn or by `LinkSession::close`, and there is one bound for the one close. A check made once `Limits::stuck`
   has passed since ends the close as `CloseTimedOut`: nothing more is handed over, the dial is not polled
   and no shutdown is polled, also when it would have been ready. `Some(ZERO)` is spent as the close
   begins. `None` is no bound: no check ends the close, and it waits as long as the edge does. The bound is
   asked again with the time of each later step: before each frame, datagram and lane end, before the flush
   and before the shutdown. A hand-over that began inside the bound stops at the first of them the clock
   has passed it by, as `CloseTimedOut`, and what the edge took before stays taken. The bound is asked
   before an act and not after it: the answer of a shutdown that was polled inside the bound is taken as it
   comes, and its `Ok` settles the close though the clock reads the bound or later by then. A shutdown that
   is pending is polled again only by a later hand-over, after that hand-over's checks.
2. **Expiry and the stuck bound.** A close drops every expirable frame and stops the stuck bound; otherwise
   frames at or past `until` are dropped, and a lane stuck for `Limits::stuck`, when that is set, is `Stuck`.
3. **The dial**, in `LinkSession::close` only: a link that opened is taken without stepping the machine, and a
   dial that failed ends the close with its error.
4. **Frames, lane ends, a flush**, as turn steps 2 to 4 say, on an open link with lanes. A plain reply and
   a link that is still opening are handed nothing: what the session holds for them waits.
5. **The shutdown**, with a close asked for, the link open, nothing left queued and the flush of step 4
   returned: the edge's `poll_close` with the status. A flush that is pending keeps the close waiting, under
   the bound of step 1. So, with a bound, one that never returns ends the close as `CloseTimedOut`; with
   `Limits::stuck` `None` the close stays pending. Either way the edge is not asked to shut down. A plain
   reply has nothing to flush or shut down: its close settles here, unless it cannot carry what was asked
   of it. A status asked for it is `Unsupported`, and so is a close while the session holds a lane end: nothing can take one. It holds no frame for a
   plain reply, whose `Up` is `Infallible`.

A close status the link cannot carry is `Unsupported` before that status is sent or the transport's shutdown
begins, and the link is dropped. Frames, lane ends, datagrams and the flush of that hand-over come before the
call that finds it, and may have gone. It is found on a plain reply at step 5; on a folded link whose sink refuses it, or whose main lane was finished
so that the sink is closed or closing; on a link with real lanes from its `poll_close`. It is never a success
without the status. The first `Tx::close` decides the status; a later one, and `LinkSession::close`, change
nothing.

A folded link's sink is given things in one order: frames, then the close status, then its close. Once the
status went to it, or its close was first polled (by a close, or by the flush after `finish(MAIN)`), it is
asked for nothing but that close: no frame, no flush, no second status. A frame the session hands over from
then on is `Unsupported`, as after `finish(MAIN)`, and that drops the link. A flush does not wait for the
sink's close after `finish(MAIN)`: it polls it, and a close status asked for meanwhile is refused at once.
The folded link holds its sending side as one state value, and one function of it answers every call; its
reading side is a second value, which says whether the stream is polled again.

Every way a session's ending moves, with what that call hands over, what the caller gets and what the peer
can have seen. "Hand-over" is the five steps above, so the bound is checked before anything in it, and again
before each thing it asks of the edge.

| What happens | Handed over in that call | The caller gets | The link after | The peer can have seen |
|---|---|---|---|---|
| A turn on a session that is over, or whose link is gone | nothing, and no bound is checked | `Break` | as it was | nothing new |
| A turn, before it reads | a hand-over: always on an open link with lanes, and on a plain reply or a pending dial when a frame, a datagram, a lane end or a close waits | the turn goes on to its input: the tick a late frame left owed (ordering rule 6), or a read of the link unless a close was asked for or the events cap is met; `Break` if the close settled there; the error that ended the link | open; settled; dropped | the frames and ends taken; a close in order if it settled |
| A step returns `Continue`, on any input but `Closed` or `Failed` | a hand-over when a frame, a datagram, a lane end or a close waits, with the clock read again, inside the poll's budget | `Continue`; `Break` if a close settled there; the error | open or close begun; settled; dropped | the same |
| A step returns `Break`, on any input but `Closed` or `Failed` | the same hand-over | `Break`; the error | kept, and the session is over; settled; dropped | the same |
| A step returns an error | nothing | the error | dropped (never opened, if the dial was pending) | an abort, after what was taken before |
| `command`, however its step returns | nothing: a command hands nothing over | the step's result; `Break`, unstepped, on a session that is over | `Continue`: as it was. `Break`: kept, and the session is over. An error: dropped | nothing new; an abort for an error |
| A step calls `Tx::close`, with or without a status | from the hand-over after that step, when it has one (a turn's step that returned `Ok` on an input other than `Closed` or `Failed`): the reliable frames, the lane ends, the flush, then the shutdown with the status. A command's step that returned `Continue`: from the next turn's hand-over. A step that left the session over with its link kept (a command's `Break`, a step given `Closed`): only from `LinkSession::close`'s. A step that failed, or was given `Failed`: never, the link is dropped | the turn in which it settles is `Break`; one that ends it otherwise is `CloseTimedOut`, `Unsupported` or the edge's error | close begun, then settled or dropped | frames, FINs, the status; an abort after them if it did not settle |
| A close whose frames the edge took, with its flush pending | the frames and lane ends; the flush is polled, and no shutdown is asked for | pending; `CloseTimedOut` once a check finds the bound spent, which with `stuck: None` none does | close begun; dropped | what the edge pushed on, then an abort if the bound passed |
| A frame is offered to a folded link after its close status went, or after its sink began to shut | nothing | `Unsupported`, at that hand-over | dropped | the status if it went, then an abort |
| `LinkSession::close` on a link that is opening or open | a hand-over in every poll | `Ok` with the machine once it settled; `CloseTimedOut`; `Unsupported` for a status the link cannot carry, or for a lane end on a plain reply; the dial's or the edge's error; pending otherwise | settled; dropped; never opened | the same |
| `LinkSession::close` on a link that is gone | nothing, and no bound is checked | as the state table says | as it was | nothing new |
| `abort()`, a drop, a `close` future dropped | nothing | nothing | never opened if the dial was pending; dropped if open, or given open and not turned yet; as it was if gone | an abort; what a close or a `finish` had sent stays sent |
| The dial fails | nothing | what the step given `Failed` returns; from `LinkSession::close`, the dial's error | never opened | nothing |
| The link's `Closed` is read | the hand-over before the read; nothing after the step | what the step given `Closed` returns, and the session is over | kept if the step returned `Ok`: ended by the peer. Dropped if it returned an error | what was taken before the read; an abort for an error |
| A read fails | the hand-over before the read; nothing after the step | what the step given `Failed` returns, and the session is over | dropped, before the step | an abort, after what was taken before |
| The edge fails in a hand-over: readiness, a send, a lane end, a datagram, a flush, the shutdown, a status it refuses | what went before the error | the error | dropped | what was taken, then an abort |
| The edge refuses at readiness and `Link::holds` says it has a frame, a datagram or a lane event to read, in a turn's hand-over with no close asked for and no step that returned `Break` | what went before the refusal, and nothing after it | the turn goes on: to its input before a read, `Continue` after a step. The refusal waits: every later hand-over asks that lane's readiness again, with a frame queued or none, and a step has a hand-over after it for that alone | open | what was taken |
| A lane is stuck, with no close begun | nothing in that hand-over | `Stuck` | dropped (never opened, if the dial was pending) | an abort |
| A check of the close's bound finds it spent | nothing more: a hand-over in progress stops before its next act, and the next hand-over, of a turn or of `LinkSession::close`, ends at once. An act asked inside the bound keeps its answer: a shutdown's `Ok` settles the close | `CloseTimedOut` | dropped (never opened, if the dial was pending) | what the close had sent, then an abort |

What follows from the table:

- No act of a hand-over begins once a check has found a close's bound spent, on any path: a turn before it reads, a turn after a
  step that returned `Continue` or `Break`, and `LinkSession::close` all run the one hand-over, and a later turn
  on a session that is over hands nothing over.
- A turn's step that ends a session with `Break`, on an input other than `Closed` or `Failed`, still has what
  it queued offered to the edge in that turn's hand-over, as readiness and the poll's budget allow, and a
  close it asked for driven there, under the bound. What the edge did not take then, and a close that did
  not settle, no later turn drives: `LinkSession::close` does, under the bound that began in that turn.
- A step given the link's `Closed` or `Failed`, a step that fails and a command's step have nothing handed
  over after them, whatever they return and whatever they asked for: the hand-overs before a turn's reads are
  the only ones in that call, and a command has none. What a command's step queued with `Continue` is offered
  at the next turn's hand-over, as readiness and budget allow. After a command's `Break`, and after a step given `Closed` that returned `Ok`, the link is
  kept, so what was queued is handed over by `LinkSession::close`. After `Failed`, a failed step (one given
  `Closed` too) or an abort the link is dropped, and it is abandoned.
- A completed dial and a stream that ended or failed are not polled again, by a later close either.
- An edge that learns of its connection's end before its session read what came before it refuses at
  readiness and holds those reads. A session that reads again is given them first, one a turn, and the edge
  refuses again at each hand-over: the session ends with the refusal at the first one that finds nothing
  held. A close, and a step that returned `Break`, read no more: there the refusal ends the session at once.
  A refusal that waits outlives the frame it was for: the frame may expire, be cleared or be dropped by a
  close, and the lane's readiness is still asked at each hand-over until the edge answers otherwise. The
  error the session ends with is the one the edge gives then. A command hands nothing over, so after a
  command's `Break` the refusal is `LinkSession::close`'s.
  A folded link learns of its end by reading it and a plain reply is offered nothing, so neither ever holds.

Once a step called `Tx::close` the link is not read (turn rule 5). Two things follow:

1. Nothing the peer does is stepped during the close. A peer's `Stopped` cannot clear a lane that is blocked,
   and a peer's `Closed` or `Reset` is not stepped. The close ends by the edge's shutdown settling (a folded
   link's waits for the peer's close or its stream's end), by an error (the edge's, or `Unsupported`), as
   `CloseTimedOut`, or by an abort or a drop.
2. The machine is never stepped with `Input::Closed` for a close it began.

The table is checked against a model over generated sequences, not by examples alone: the crate's own test
`src/kit/ending.rs` holds it a second time as one pure state, and a session on the kit's memory links
(plain, folded and with real lanes) must agree with it after every operation and at every point a close
could begin. The model is not part of the kit: its operations script the memory link.

## What the session does every turn

One `poll_turn`, the same for every kind of call:

1. Drop expirable frames at or past `until`. With `Limits::stuck` set, fail with `Stuck` if a lane that holds
   reliable frames has had none of its frames taken for that long, counted from when the lane came to hold
   such a frame, having held none, or last had a frame taken, whichever is later. Both run while the link is
   still opening.
2. Hand over, up to `budget` lane frames in this poll: pick the first lane (MAIN, then first use) whose head
   frame is reliable and whose `poll_ready` is `Ready`; if there is none, the first lane whose head is expirable
   and ready. Read the clock again at that moment: an expirable head at or past `until` is dropped and counted, not
   handed over. Repeat.
3. Hand datagrams to `DatagramLink::datagram`; count `Dropped`. A datagram is never retried and never holds a lane.
4. Hand over lane ends, then `poll_flush` once without waiting. On an open link that is not a plain reply
   this runs in **every turn of a running session, queue or no queue**, unless the hand-over ended the
   link before it: an edge may hold a frame its lane could not take.
5. Read: unless `Limits::events` or more untaken events are waiting (so never at 0), or a step has called
   `Tx::close`, poll `poll_recv` for the next input. An input
   the lane table lets through is stepped, and it is the only one stepped in this poll. An input the table
   drops (a lane that is not open, a half that is over) is not stepped, and the next is read in the same
   poll after 1 to 4 ran again. **One poll reads at most `Limits::budget` inputs** (0 is taken as 1), the
   dropped ones and the stepped one together, counted apart from the frames handed over. When that many
   were read and every one was dropped, the session wakes itself and returns `Pending`: the executor gets a
   turn, not a promise that other tasks run before the next poll; with `budget = 1` that is one read per poll. After a step that leaves a frame, a
   datagram, a lane end or a close waiting, read the
   clock again, repeat 1 to 4, inside what is left of this poll's hand-over
   `budget`, and return. When that budget is spent and lane frames remain, the session wakes itself
   before it returns: here too the executor gets a turn, not a promise. Nothing else in a turn wakes the
   session. Which steps have this hand-over after them, and what it does to a close, is the ending table's: a step that
   returned `Ok` on an input other than the link's `Closed` or `Failed` has it, `Break` included, and a
   session that is over has no turn that hands anything over. At the
   events cap the link is not read and nothing wakes the turn when the owner takes an event: that is the owner's
   backpressure, and the owner drains events between turns.
6. If nothing was ready, arm one timer for the earliest of `deadline()`, the next expiry and the stuck bound,
   and none when there is no such time.
   Once a close has begun, the close's bound stands in place of the stuck bound: the stuck deadline of a lane
   blocked since before the close, which may be past, is not armed. A timer already made for an earlier time
   than the one wanted is waited out first, and gives no tick.
7. No lock, no task, no channel. With `Up = Infallible` no frame and no datagram can be made, so 1 to 3 have
   nothing to do. A plain reply's link is not a `Link`: nothing is handed to it and it is not flushed, and a
   lane end called for it waits until a close refuses it.

## A folded link: one socket

`Opened::duplex` folds every lane onto one ordered reliable stream each way. Three rules bound how long a
control frame waits behind frames that may expire.

1. **One frame at a time.** The folded link reports a lane ready only after the flush of the previous
   hand-over returned and the sink is ready. So at most one frame sits between the session and the socket,
   and every other frame is still in the session, where expiry, `clear` and order apply.
2. **Reliable before expirable.** Turn step 2: an expirable frame is handed over only when no lane has a reliable
   frame at its head that the link is ready for, and a folded link is ready for every lane or for none. It is "at its head", not "anywhere in a queue": a commit queued behind its own appends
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

On a folded link a two-way lane both sides open under one name at once is held as one lane; a link with
real streams gives each such name one opener (the lane lifecycle). Since a folded link can end only
its main lane, a protocol for one names a fixed set of lanes and does not number them at run time.

## How the shell is built

Nothing in this section is public: it says where the rules above are kept. Every decision a session makes is
in one private core, `src/session/core.rs`. It is a function of the session's state, one event and the time:
`advance(now, what happened)` returns the one thing to do next (poll the dial, ask a lane's readiness, hand
over a frame, flush, shut down, make or poll the timer, wake the task, or return) and does no I/O itself.
`LinkSession::poll_turn` and `LinkSession::close` are a driver: a loop that reads the clock, performs the act the
core returned on the link, the timer or the waker, and gives the answer back. The driver holds no state of
its own and chooses nothing. The lane table (`src/session/lanes.rs`) and the two sides of a folded link
(`src/link/fold.rs`) are pure in the same way, so each rule is tested by plain calls as well as through a
session.

Three steps cannot be reached without the check before them, because the step takes a value only that check
makes: every act of a hand-over needs the close's bound to have been asked at the time of the event before
it; the edge's shutdown needs a flush that returned in that hand-over; and a close reports success only with
the value of the one function that says a link ended in order. Each of the three values is alone in a private
module with the check that makes it (`src/session/close.rs`), so code outside that module cannot make one.

## The test kit

The feature `kit` builds `rig_core::kit`: a memory link with real lanes and scripted per-lane readiness, the
same link folded, a manual clock, `interleave` and `permute` for seeded orders, and `kit::model`: the lane
table a second time as one pure function, with a generator of operation sequences. The memory link can be
scripted to block a lane, fail its sending side, fail a read, hold a flush, refuse a close status, settle
late, and know of its connection's end while it holds what was not read (`Script::gone`). It records a read
after its end, and, as a folded link's sink, anything but its close asked of it after its close status or
after its shutdown began. A machine with more than one lane is tested under `permute`, on what it reads and
on the order its frames are handed over. A session on any edge agrees with the lane model after every
operation of a run inside the model's preconditions, which
`Model::with_limits` lists: no stuck bound, events taken, a budget the run does not spend, no expiry.
