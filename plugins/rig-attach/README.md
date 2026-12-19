# rig-attach

`rig attach`: the terminal presentation of a persistent Native Rig session.
The session runs in a detached owner (`rig --native-owner`, started by
`rig_native_client::spawn_session` in its own POSIX session) — the same owner
the Canvas client attaches to, over the same `rig_session_protocol` lines and
the same `rig_native_client::Connection`. This front runs no agent, tools or
model; it renders the owner's published state and sends requests.

```text
rig attach              this directory's live session, or a new one if none runs
rig attach --new [DIR]  start a new session and attach
rig attach ID           a local session; HOST/ID dials one over iroh
rig attach --list       list live local sessions
```

Register with `App::add_plugins(rig_attach::AttachPlugin)` (a sessionless
command front, like `rig host`). For tests without the harness:
`cargo run -p rig-attach --example attach -- ARGS` (spawning needs
`RIG_LAUNCHER` naming the `rig` launcher).

## Input

| Typed | Meaning |
|---|---|
| plain text | message to the viewed agent, always `literal: true` |
| `/name args` | the **owner's** slash command, only if in the published catalog |
| `//text` | message starting with `/` |
| `:detach` `:q`, Ctrl-D on empty draft | leave; the session keeps running |
| `:agent NAME\|ID` | view and talk to another agent (client-only) |
| `:stop` | `Op::Stop` naming the turn shown |
| `:pick N[,M] [TEXT]`, `:close` | answer the open picker at the revision shown |
| `:invoke scope/name@revision [JSON]` | `Op::Invoke` of a published operation, refused locally if absent, unavailable or at another revision; params default to `{}` |
| `::text` | message starting with `:` |

Unknown `/` or `:` commands are refused locally and the draft is kept —
never guessed at or sent as text. Owner commands and client view operations
live in separate namespaces, so no owner command can shadow `:detach`.

Keys: Enter send · Alt-Enter / Ctrl-J newline · bracketed paste · Tab
completes a unique `/command` · Ctrl-A/E/U/W · arrows move by grapheme and
display column (wide CJK, ZWJ emoji, combining marks) · Up/Down past the
draft and PgUp/PgDn scroll · Ctrl-C clears the draft.

The screen shows the viewed agent's transcript (wrapped to real rows), the
replaceable live tail and running calls, queued messages, the open picker,
each of this client's last six requests with its correlated outcome
(`sending → accepted/delivered → completed/refused/failed/stopped/unknown`),
the latest owner notices, and a status bar (link, direct/relayed, agent,
model, working).

## Ephemeral by construction

The crate has no filesystem writes. Drafts, outcomes and notes are in memory,
bounded, and dropped on detach; a reattached client starts with none. An
interrupted receipt becomes `unknown` and the client asks the owner for the
status on reconnect — it never resends (that logic is `rig_native_client`'s).

## Owner-next-to-TUI vs attached terminal client

| | owner + in-process `rig-tui` front | `rig attach` client (this crate) |
|---|---|---|
| Executor | one, in the same process as the screen | one, in the owner; the client has none |
| Window lifetime | the session dies with the terminal unless the TUI also becomes the owner front | detach drops a subscription; owner and launcher untouched |
| Plugin UI parity | full (every `rig-tui` renderer, picker, editor) | only what the owner publishes (`State`); no plugin renderers |
| Same view as Canvas | no — a second presentation path over the ECS world | yes — identical protocol, outcomes and refusals |
| Remote | no | `HOST/ID` over iroh with the same code |
| Cost | `rig-tui` needs the ECS world, so mirroring it needs a shadow kernel (rejected by the plan) | small (~1k lines): plain-text transcript, no markdown/diff rendering |

Recommendation: keep ordinary `rig` (TUI in-process) for local sessions that
end with the terminal, and use `rig attach` for owner sessions. Reaching TUI
parity for attached sessions should go through a read-only presentation
interface in `rig-tui` fed by `State`, not by running `rig-tui` beside the
owner.

## Verifying in a PTY

Unit tests: `cargo test -p rig-attach` (draft graphemes/columns/wrapping,
command parsing and refusals, picker/stop revisions, outcome correlation and
bounds, transcript row widths).

Interactive, in a Doom `vterm` buffer (e.g. `*rig-attach*`):

```sh
export RIG_HOME=$HOME/.cache/native-rig/home TMPDIR=$HOME/.cache/native-rig/tmp
RIG_LAUNCHER=$PWD/target/debug/rig target/debug/examples/attach --new "$(mktemp -d)"
# or, once registered and rebuilt: rig attach --new DIR
```

1. Status bar turns `● live`; `/nosuch` → local refusal, draft kept.
2. `/model` → `#id /model → completed` and a numbered picker; `:close`.
3. Type `héllo 漢字 👨‍👩‍👧`, move with arrows/Up/Down, Ctrl-C, Ctrl-D → prints
   `Detached; … rig attach ID`; the socket in `$RIG_HOME/native/sessions`
   still accepts connections.
4. `rig attach ID` → same session, no prior outcomes shown.
5. Terminate the owner explicitly (its launcher's PID, found with
   `ss -xlpn | grep ID`), not by detaching.

Scripted equivalents used during development (not part of the crate):
a real-owner PTY driver and a scripted-owner PTY driver that checks the
literal wire form, `delivered → completed`, and a lost receipt shown as
`unknown` with a status query and no resend.
