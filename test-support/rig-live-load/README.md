# rig-live-load

How many live voice calls one process carries before a person on one of them hears it.

```sh
cargo run --release -p rig-live-load -- --provider realtime --threads 2
```

Every call is a Rig live session with a fake of [`rig-live-fakes`](../rig-live-fakes) that speaks without a pause, in
real time, while the person's microphone runs. The fakes are in a process of their own. No provider is called.

- **Calls arrive at a fixed rate**, whether or not the ones before them keep up. A driver that waits for a free slot
  hides the delays it causes.
- **`gap`** is how long a player that holds 100 ms ran dry. `broken` counts the calls in which one lasted 30 ms.
- **`mic`** is how late a microphone frame was sent.
- **`cpu %`** is one processor's time for a call, and `KiB/call` the memory at the peak for each.
- **`bare`** is a socket that does the same with no Rig. Where it breaks too, the machine or the fakes are at their
  limit, and the numbers of `rig` say nothing about Rig.

It tells the capacity of this side, never a provider's. Compare two revisions on the same quiet machine, by turns.
