# rig-workspaces

`rig-workspaces` lets a running Rig terminal UI display another Rig process held
in a pseudo-terminal, either locally or on a linked remote peer, inside a
full-area pane above the multiplexer bar, and forward keystrokes and pastes to
it.

Remote panes need a matching **local** [rig-link daemon](../../crates/rig-link/README.md#pair-two-homes).
`show` uses the peer ID from the current selection or a previous listing.
Only an unbound alias is pinned on the first successful open. Reconnecting
or switching terminals on the same alias keeps that ID. After changing a
pairing, return to the local Rig and wait for `/workspace` to list the peer
successfully before reopening it. This identifies the peer, not the program:
the same machine can restart a held terminal under the same name.

## What it does

- Connects off-thread to local held terminals (`$RIG_HOME/link/services/term-<name>.sock`)
  or remote held terminals through the link daemon (`$RIG_HOME/link/control.sock`).
- Emulates the remote terminal screen with `vt100` (cells, 256-color and truecolor,
  bold, dim, italic, underline, inverse, and cursor highlight) inside a
  `Placement::Cover` panel that covers Rig's transcript and input while leaving
  `BelowInput` bars (such as the multiplexer bar on the last row) visible.
- Sends a resize frame as the first frame on every connection and whenever the
  pane size changes.
- Keeps the local Rig responsive if a connection stalls or drops, showing a plain
  status banner in the pane and retrying with exponential backoff.
- Holds no open socket for a workspace that is not currently on screen (v1).

## From a laptop to a box

**Both Unix machines:** start at the root of the same Rig checkout on each
machine. Keep these shells open. Use a fresh home so you don't expose your
usual Rig services; stop if `mkdir` fails. The laptop needs the audio library
headers for `rig-voice` (ALSA on Linux), even for keyboard-only use.

```sh
export RIG_HOME="$HOME/.rig-ws" RIG_SOURCE="$PWD"
mkdir -m 700 "$RIG_HOME" &&
cargo build --locked --target-dir "$RIG_HOME/tools" --no-default-features \
  --features rig/cli -p rig -p rig-link -p rig-hold --bins &&
bin="$RIG_HOME/tools/debug"
```

**Laptop only:** add the viewer and the keyboard menu. No microphone or model
is needed. For messaging instead of screen sharing, see the separate
[remote agents plugin](../rig-remote-agents/README.md) to enable on both ends.

```sh
"$bin/rig" plugin add rig_workspaces::WorkspacesPlugin --path plugins/rig-workspaces
"$bin/rig" plugin add rig_voice::MultiplexerPlugin --path plugins/rig-voice
"$bin/rig" plugin check
"$bin/rig" build
```

**Box:** start a [held Rig](../../crates/rig-hold/README.md) and its link daemon.

```sh
"$bin/rig" build
"$bin/rig-hold" start main --cwd "$HOME" -- "$bin/rig"
"$bin/rig-hold" list
"$bin/rig-link" serve --name box2 &
link_pid=$!
```

**Laptop:** replace `box2` after `ssh -T` with your trusted SSH destination.
Wait for each daemon to print its public key before pairing. Pairing grants
access to **all services in both homes**. Never log or tee the invitation.

```sh
"$bin/rig-link" serve --name laptop &
link_pid=$!
```

Once both daemons are ready, still on the laptop:

```sh
ssh -T box2 'export RIG_HOME="$HOME/.rig-ws"; "$RIG_HOME/tools/debug/rig-link" invite' | "$bin/rig-link" join -
"$bin/rig-link" peers
"$bin/rig"
```

In the laptop Rig, press `Ctrl+B w` and type `box2:main`. When the terminal
appears, press Enter to open it. You can also run `/workspace show box2:main`.
`Ctrl+B W` detaches without stopping it.

**Revoke** while the daemons are running: `"$bin/rig-link" revoke box2` on
the laptop and `"$bin/rig-link" revoke laptop` on the box. Check
`"$bin/rig-link" peers` on both. To end the held Rig too, run
`"$bin/rig-hold" stop main` on the box. Stop each daemon with
`kill "$link_pid"` in the shell that started it.

## Commands

- `/workspace`: List held terminals and their connection status in the local
  transcript. If a held terminal covers it, open the picker instead.
- `/workspace pick`: Search terminals from the local Rig or a held pane.
  With the multiplexer, `Ctrl+B w` opens the picker from either view. Without
  it, the shortcut works only inside a held pane. Type immediately. Each peer’s
  terminals appear as it responds, without waiting for slower peers. New rows
  append below existing choices. Enter switches, Esc cancels without changing
  your draft. Closing the picker leaves the background refresh running.
  Transcript listings and cycling use alias order, not arrival order.
- `/workspace show [PEER:]NAME`: Show a local workspace (`NAME`) or a remote
  workspace (`PEER:NAME`).
- `/workspace local`: Close the active workspace connection and return to the
  local Rig.
- `/workspace next`: Cycle `local Rig -> each known workspace -> local Rig`
  using local terminals and the last completed remote list. Local terminals
  can open while discovery runs. With no known choices, wait for discovery.
- `/workspace prev`: Cycle in reverse order.

A local draft, answer or agent switch cancels a pending cycle. Selecting a
local agent or answering a question in the main editor reveals the local Rig.

## Keys

While a workspace is shown (and no local picker, question, or overlay menu is
open), every key press and paste is encoded as terminal bytes and sent to the
remote terminal instead of the local Rig:

- Printable ASCII and UTF-8 text, Enter, Tab, Shift+Tab, Backspace, Esc.
- Arrows (honoring application-cursor mode), Home, End, PageUp, PageDown,
  Insert, Delete, and F1–F12.
- `Ctrl+<letter>` and `Alt+<key>` (as an ESC prefix or xterm modifier).
- Bracketed paste when the remote terminal enabled it (`CSI ? 2004 h`).

With the multiplexer, press `Ctrl+B` to open the local menu, then `W` to
return to this Rig. Press `Ctrl+B` twice to send it once to the held terminal.
Changing or disabling `[multiplexer].prefix` also applies while viewing a workspace.

Without the multiplexer, press `Ctrl+B`, then `w` to pick a workspace or
`W` to detach. Press the prefix twice to send one copy to the program.
Set `[workspaces].prefix` in `$RIG_HOME/settings.toml` to change this chord.
The standalone prefix cannot be `w` or `W`, which select the two commands.
With the multiplexer, a distinct value reserves an additional local chord;
it does not replace the menu prefix. Set `""` to disable the standalone
chord only if you have another way to return to the local Rig.

```toml
[workspaces]
prefix = "ctrl+b"
```

## Plugin coordination

Other plugins (such as a multiplexer) can check whether a workspace is currently
on screen with `rig_workspaces::is_workspace_shown(world)` or by reading the
`rig_workspaces::ActiveWorkspace` resource (or querying `&WorkspacePane`). Key
pass-through runs in `TuiKeys` under `rig_workspaces::WorkspaceInput` inside
`rig_tui::ForwardInput`, after `InputSystems::Filter`. Local menus consume keys
and pastes in the filter; drawing a panel alone does not claim input.
Opening a workspace takes focus from a side editor it covers. Focusing that
editor again reveals the local Rig. An editor above the cover can keep focus.

The input queue holds at most 8 MiB, including writes in flight. A paste
that will not fit is refused in full. After any refusal, including typing
during a disconnect, reopen the workspace
to resume typing; otherwise a later Enter could submit a partial command.
Disconnects never replay input. Check the remote state before resending.

## Limits (v1)

- **No mouse forwarding:** mouse clicks, drags, and scroll-wheel events are not
  forwarded to the remote terminal.
- **No inline images:** terminal image protocols (Kitty, Sixel, iTerm2) are not
  rendered inside the pane.
- **Typing latency:** every keystroke travels over the socket and waits for the
  remote process to echo back before appearing on screen.
- **No local scrollback:** the embedded `vt100` screen uses zero scrollback
  lines; scrolling relies on the remote program itself.
- **One live connection:** only the workspace currently on screen stays
  connected; switching away cancels the task that owns the socket.
