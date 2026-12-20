# rig-workspaces

`rig-workspaces` lets a running Rig terminal UI display another Rig process held
in a pseudo-terminal, either locally or on a linked remote peer, inside a
full-area pane above the multiplexer bar, and forward keystrokes and pastes to
it.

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

## Commands

- `/workspace`: List held terminals and their connection status. While a pane
  covers the transcript, `Ctrl+B w` opens a searchable picker instead. Search
  immediately, even while remote peers connect. Enter switches, Esc cancels.
  Closing the picker cancels selection, not the background refresh.
- `/workspace show [PEER:]NAME`: Show a local workspace (`NAME`) or a remote
  workspace (`PEER:NAME`).
- `/workspace local`: Close the active workspace connection and return to the
  local Rig.
- `/workspace next`: Cycle `local Rig -> each known workspace -> local Rig`
  (triggering remote discovery first when the cache is empty).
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

Without the multiplexer, `Ctrl+B` and the next command key stay local by
default. Set `[workspaces].prefix` in `$RIG_HOME/settings.toml` to change this
chord (`""` disables it). With the multiplexer, a distinct explicit value
reserves an additional local chord; it does not replace the menu prefix.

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
