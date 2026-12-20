# rig-link

`rig-link` requires Unix. It runs one foreground daemon per `RIG_HOME` (default `~/.rig`). It
connects private Unix sockets over authenticated iroh streams. Only this crate
links iroh. Services and clients speak their own protocols, not iroh or Rust.

## Pair two homes

Run `rig-link serve --name box2 --relay none` on the host and
`rig-link serve --name laptop --relay none` on the laptop. Leave them running.
From the laptop, pipe the invitation over a trusted SSH connection. Make sure
both commands use the same `RIG_HOME` as their respective daemons:

```sh
ssh -T box2 'rig-link invite' | rig-link join -
```

This keeps the ticket out of shell history and process arguments. Don't log
or tee the pipe. `rig-link peers` shows the enrolled keys and aliases on each
machine. Run `rig-link services box2` on the laptop to check the connection
and list the host's service names. If a service on box2 listens on
`$RIG_HOME/link/services/term-main.sock`, run `rig-link connect box2 term-main`
on the laptop to pipe its raw bytes to stdin and stdout.

**Treat an enrolled peer as yourself.** It can list and open every service in
this home. There are no roles. The ticket grants this access to its first user.
It contains the host key, addresses and a random 32-byte secret. It expires
after ten minutes or on daemon exit. Don't share tickets in logs or chat;
command arguments can appear in shell history and process listings. A lost
reply can leave only the host enrolled. Check both peer lists before retrying.

## Commands

- `rig-link serve [--name ALIAS] [--relay default|none]` prints the public key
  when ready. The name defaults to the hostname. `default` uses iroh's N0
  relays and address discovery. `none` disables both. Use it on both machines
  for a direct-only LAN connection.
- `rig-link id` prints the local public key, creating it if needed. It does not
  require a running daemon. The following commands do.
- `rig-link invite` prints a single-use ticket.
- `rig-link join - [--name ALIAS]` reads one invitation from a pipe or file,
  not an interactive terminal. LF, CRLF and EOF end the line. The complete
  JSON request including its newline must fit in 65,536 bytes.
  `rig-link join TICKET [--name ALIAS]` still accepts a positional ticket but
  exposes it in process arguments. `--name` overrides
  the name sent to the host for this pairing, not the local daemon's name.
  Aliases are 1 to 128 ASCII letters, digits, dots, underscores or hyphens.
  A new key cannot replace an existing alias. Revoke the old one first.
- `rig-link peers` prints JSON. A peer can be enrolled but disconnected. A
  service request opens a connection if needed.
- `rig-link services PEER` contacts the enrolled alias and prints JSON with
  `services`, the authenticated peer `id` and `direct`. An empty list means
  the peer answered but has no matching socket files. Listing does not open
  a service or check that its listener is alive.
- `rig-link revoke ALIAS` removes the key locally and closes its live links.
  To remove the entry on both machines, revoke on each.
- `rig-link connect PEER SERVICE` pipes stdin and stdout. Input EOF propagates
  to the service so it can send its final reply. Service EOF ends the stream.

## Files

Everything lives in `RIG_HOME/link/` (0700):

- `key` (0600) holds the 32-byte secret key and is locked by the daemon.
- `peers` (0600) is the allow list, one `<public-key> <alias>` per line.
  It is read at startup. Use `join` and `revoke` while running.
- `<public-key>.json` remembers a peer's ticket or observed addresses.
  `bind.json` remembers our UDP ports so direct peers can redial after restart.
  If both machines change addresses without discovery, pair again.
- `services/` (0700) holds `<service>.sock` Unix sockets managed by other
  processes. Names must match `[a-z0-9-]{1,64}`. Listing checks socket files,
  not whether their listeners are alive. Keep paths short enough for Unix.
- `control.sock` (0600) is the local daemon API.

## Local protocol

Send one newline-terminated JSON request per control connection. Read one JSON
line, either `{"error":"..."}` or a success like these:

| Request | Reply |
| --- | --- |
| `{"whoami":{}}` | `{"alias":"laptop","id":"<key>"}` |
| `{"invite":{}}` | `{"ticket":"..."}` |
| `{"join":{"ticket":"...","name":"laptop"}}` (name optional) | `{"ok":true,"alias":"box2"}` |
| `{"peers":{}}` | `{"peers":[{"alias":"box2","id":"<key>","connected":true,"direct":true}]}` |
| `{"services":{"peer":"box2"}}` | `{"services":["term-main"],"id":"<key>","direct":true}` |
| `{"open":{"peer":"box2","service":"term-main"}}` | `{"ok":true,"id":"<key>","direct":true}` |
| `{"revoke":{"alias":"box2"}}` | `{"ok":true}` |

For `services` and `open`, use `"peer":{"alias":"box2","id":"<key>"}` to
pin the alias to the exact `id` returned by `peers`. If the alias changes
hands, the request fails instead of following it. Older daemons reject this
form. Do not retry with just the alias if identity matters. Both replies
report the authenticated remote `id` and the connection's `direct` status.

Only successful `open` switches to a raw duplex stream immediately after the
newline. Keep any buffered bytes. `direct` describes the currently selected
path, not whether a direct candidate exists. Disconnected peers report false.

The daemon checks the authenticated key before reading any `rig/link/1`
streams. Only the separate `rig/link-pair/1` protocol accepts unknown keys
for enrollment. No service is accessible on that protocol.
