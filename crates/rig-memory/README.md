# rig-memory

Saved conversations for [Rig](https://github.com/0xPlaygrounds/rig): recent messages,
compaction, and sessions saved as JSON-lines logs (`rig-session/4`) that can be resumed,
rewritten, and an agent's log forked up to a turn boundary. With default features it is pure data and builds for wasm32;
feature `fs` adds `DirStore` and `DirFiles`. `load_async` and `save_async` keep a conversation in
any `AsyncStore`, such as a database or IndexedDB, and every local store is one; rig-agent's
`AgentBuilder::memory` keeps an agent's conversation there. A store appends to a log only if the
log is still as long as the writer read it, checking and appending in one step, so of two saves
that read one log the second is refused. Database stores ship in `rig-sqlite` (`SqliteSessionStore`)
and `rig-postgres` (`PostgresSessionStore`) behind their `memory` feature. Feature `test-utils`
adds `conformance::check_store`, the contract suite every store's tests run against it.

For multi-agent sessions, `Session::read_async` and `Session::save_async` use a
`Replica`. The replica is a synchronous `Store`, even when the async backend
cannot be shared across threads. Hydrate before starting a writer and await a
FIFO drain to persist local writes. If a drain fails or is cancelled in flight,
reopen from the remote instead of retrying. Drain is not an atomic session commit.
`Session::as_of` folds records strictly before a stamp for inspection;
`active_agents` excludes retired agents and the descendants they spawned.
A new fork that copies a retirement record marks the inherited prefix with
`copied_through` in its header. The new agent is live until retired locally.
Upgrade readers and rewriters before making these forks. Older readers can
hide the child, and older rewriters can discard the marker. Forks created
without the marker cannot be distinguished from locally retired logs.

A session in another format is refused untouched. See the crate docs for the API.
