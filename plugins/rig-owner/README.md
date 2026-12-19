# rig-owner

`rig_owner::OwnerPlugin` adds `rig --native-owner`, a front with no screen.
It keeps a session running and serves it to clients that attach and detach
on a private Unix socket. Unix only.

The launcher names the socket in `RIG_OWNER_SOCKET`. Its directory must
belong to the user and be closed to everyone else (mode 0700). The owner
refuses a path another owner listens on, and a peer of another user.

## Protocol

`rig_owner::wire` defines the lines: newline-delimited JSON, version 1.

- **Attach:** send `hello` with an id for the client instance. The owner
  answers `welcome`, the latest `state`, and the outcomes it keeps for that id.
- **State:** each `state` replaces the one before. It holds a bounded, recent
  window of what a person may see: agents, transcripts, the reply in flight,
  commands, operations, pickers and notices. System prompts and plugin records are left out.
- **Requests:** `message`, `command`, `invoke`, `stop`, `pick` and
  `close_picker`, each with an id. A repeated id returns the outcome it has. Use `status` to ask
  after a lost reply.
- **Operations:** a plugin offers one with `add_operation`
  (`rig_owner::operations`): a system with typed parameters and a typed
  result, listed with their JSON Schemas. `invoke` names it by scope, name
  and the revision listed, and is refused once that revision is gone.
- **Outcomes:** `delivered` is not done, and a completed command may have
  started work that goes on.

A client that detaches stops nothing, and a slow one skips states. The owner
does not exit when idle.

## Limits

- Requests are remembered in memory. A reload is a new `incarnation`, which
  refuses requests meant for the old one and answers `unknown` about them.
- Questions (`Ask`), such as approvals, are not served. A plugin that checks
  for someone to answer finds nobody, as in any headless run.
- Older transcript items are counted, not served.
