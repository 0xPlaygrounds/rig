# Node transport trial

`rig-nodes-transport` is an unpublished, standalone package. Default builds expose only the serde protocol. The native `network` feature adds Iroh. The experiment uses ephemeral identities on IPv4 loopback. Exchange `Node::address()` and the allowed peer's `Node::id()` through a trusted channel. Never take the peer identity from a request. Pairing does not assign any session privileges by itself.

## Crossing contract

- Negotiate `rig/nodes/1` via Iroh ALPN. Each bidirectional stream carries one JSON request and one JSON reply, each terminated by FIN. No event stream survives reconnection. There are no raw harness records, file transfers, or command interpreters in this protocol.
- Start `Node::serve` once with fixed target grants. `write` admits mutations to the handler. The session owner must additionally authorize the exact operation and projected data for the authenticated peer, including distinct approval rights. It must treat submitted text literally. An approval identifies one pending challenge; cancellation identifies one turn. Never reuse a target across incarnations.
- Persist the association between `(peer, target, command ID)`, full operation and receipt before reporting acceptance. Retries must match the original operation. A lost reply leaves the outcome unknown. Reconcile against the owner; never infer that an external effect is safe to repeat. The owner must outlive the handler and record uncertain effects after a crash.
- Read with `after: None` for a snapshot. Keep the applied cursor per target. Apply only contiguous deltas starting at cursor + 1. Replace state on a snapshot, including when the owner cannot serve the supplied cursor. On a gap, request another snapshot. Discard responses for an obsolete selection. An acceptance watermark is not a read cursor.
- The server admits 16 connections and 8 concurrent streams per connection. Request and reply limits are 64 KiB and 512 KiB. Oversized frames fail the call. The owner must bound projections before serialization. Handshakes and client calls time out after 10 seconds. Idle connections have no application deadline. Handler completion is independent of client timeout. Handlers must promptly enqueue work and return, not wait for tool or model completion.

## Evidence boundary

The draft workflow runs the same synthetic exchange directly over localhost and through an ephemeral localhost Iroh relay with IP transports disabled. It verifies the observed path type, interrupts a submit before its reply, reconnects using the same peer identity, reads the result and retries the command. The test ledger is in memory. It does not test disk recovery, live pairing, revocation, WAN latency or real tool execution.

Each path logs one reconnect-plus-read duration and 32 alternating pairs of warm in-process handler calls and Iroh reads. Pairs on one connection are not independent runs. These are debug-build diagnostics, not a performance gate. The workflow archives its resolved lockfile and headless dependency tree.
