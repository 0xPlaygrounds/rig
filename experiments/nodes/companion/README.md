# Companion crossing trial

`rig-nodes-companion` joins `crates/rig-node-companion` to the frozen protocol in `../transport`. It is unpublished, opens no device and no connection, and uses the protocol alone, without Iroh.

An answer is matched by command, target and voice context. The session owner promises that the receipt of a submit is the number of its prompt and that one turn runs at a time, so the turn is followed from there to its end. Only its own `answer` is told to the voice. A failed or cancelled turn, another prompt or a gap is shown to the person instead. A reply asked for in a closed context changes nothing in the open one.

Limits: 16 texts of at most 16 KiB wait for a reply or for the person, over all agents, each with the agent it was for. More are not sent, and the person is told. They are in memory alone. Sound is bounded by `Companion::sound`.

## What the protocol cannot say

- There is no record that starts no turn. Words said to an agent just before a switch stay on this computer. They are never sent as a submit.
- There is no lease and no revocation. Nothing remote may act on this computer in this trial. A touch ends control here, and later acts are refused here. The node is not told.
- There is no tool call for a live voice model. It is told at once that nothing was done.
- There is no "gone" or "back" event. A failed call, `Missing`, `Denied` and `Uncertain` count as gone. The caller says `Back` after a read of that agent succeeded, which does not open the microphone.
- Events are only read, never pushed, so the caller chooses how often to ask. `reads` is empty while nothing is waited for, so a loss is noticed then only if the caller reads by itself.
- A busy agent refuses a second submit. The words are shown as not taken, and not queued.

After a lost receipt nothing is sent again. `unsettled` keeps the words as pending, and as uncertain once no reply came, until the person dismisses them, never as sent or as failed. The owner would recognize the id, but words that never arrived would start work long after they were said.
