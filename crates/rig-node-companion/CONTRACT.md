# What the companion keeps

An experiment for the Rig nodes brief. Nothing in the product uses it yet.

`Companion::step(Input) -> Vec<Effect>` decides whom the person speaks to. The devices, the voice provider and the network are the caller's, which carries out the effects in order and reports back as inputs.

## Rules

1. Only `Pin` changes the target. What is on display is no input.
2. An `Epoch` names one voice context. It is not the target: after A, B, A the third context is new, and what the first still says is as stale as it was with B.
3. What is asked in a context waits in that context and ends with it. An answer goes to the context that asked, or nowhere. The remote work itself goes on, and its answer is in the agent's own conversation.
4. `Open` carries a target and an epoch. It carries no history, roster, selection or trace of another context.
5. A switch silences first. The next context opens once the last one's devices are released. If that is never said, the microphone stays closed.
6. Words that arrive between `Close` and `Released` belong to the agent they were said to. They are a request if the person only closed the microphone, and a `Record`, which starts no work, if they switched, the provider ended the context or the agent was lost since. Later ones are discarded.
7. A lost target stays the target, and nothing is sent. Its return does not open the microphone.
8. An interruption silences every reply begun so far, also one not heard yet. Sound plays only for a reply whose `Replying` came after it. Answers to tool calls still go to the same context, because the tool ran and the model would otherwise run it again.
9. A lease to use this computer belongs to an agent, whoever the person speaks to. A touch ends it with `Disarm` in the same step, before the network is told with `Revoked`, and no answer is waited for. An ended lease is never valid again.
10. `Playback` holds sound for a loudspeaker that is full. A piece is played once or dropped, and a silence drops all of them, so nothing of one context waits behind the next.
11. `Discarded` says what kind of thing was dropped, never what was in it.

## Seam

Needed from transport:

- A submit with a client-chosen command id, unique per peer and safe to resend. `CommandId` is unique within one `Companion`; the sender adds what makes it unique across restarts.
- Every answer names its command and full target.
- "Gone", with a reason, distinct from a quiet connection, and "back again".
- `Record` as a message that starts no turn.
- `Revoked` as a notice nobody answers. The node refuses later acts under that lease.
- Whether an agent's id survives a restart of its session. If not, an incarnation belongs in `Target`.

Needed from the session owner:

- Which agent is the first ordinary one of a fresh session. It is an input here, never a guess.

The caller also keeps what this cannot see:

- Epochs, commands and leases mean nothing to another `Companion`. Inputs for one that was replaced must not reach the next.
- `Act` names no sender. Check that the authenticated agent holds the lease before the step, and the lease again before a queued `Perform`.
- `Gone` is for agents the person chose or allowed, since each is remembered until `Back`. Unanswered commands are remembered until their context closes.

The caller must bound the wait for `Released`, and must not log the content of inputs or effects across contexts.

## Traces

`traces/*.trace` play on anything that implements `traces::Stage`: this companion, and the integrated voice in `plugins/rig-voice/src/plugin/tests/target.rs`, which looks up another agent than 33 and changes nothing else. The traces cover words and what the voice context is told. Playback, late answers and leases are tested here only: the integrated voice plays sound inside its engine thread and runs its tools at once.
