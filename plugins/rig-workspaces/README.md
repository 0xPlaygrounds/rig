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

- `/workspace`: List local held terminals and remote peers' terminals (with
  connected/disconnected and direct/relayed status).
- `/workspace show [PEER:]NAME`: Show a local workspace (`NAME`) or a remote
  workspace (`PEER:NAME`).
- `/workspace local`: Close the active workspace connection and return to the
  local Rig.
- `/workspace next`: Cycle `local Rig -> each known workspace -> local Rig`.
- `/workspace prev`: Cycle in reverse order.

## Keys

While a workspace is shown (and no local picker, question, or overlay menu is
open), every key press and paste is encoded as terminal bytes and sent to the
remote terminal instead of the local Rig:

- Printable ASCII and UTF-8 text, Enter, Tab, Shift+Tab, Backspace, Esc.
- Arrows (honoring application-cursor mode), Home, End, PageUp, PageDown,
  Insert, Delete, and F1–F12.
- `Ctrl+<letter>` and `Alt+<key>` (as an ESC prefix or xterm modifier).
- Bracketed paste when the remote terminal enabled it (`CSI ? 2004 h`).

One chord is reserved for the local Rig, defaulting to `ctrl+b` (the multiplexer
prefix). Pressing it once reaches the local Rig (and any command key immediately
following it, or any open corner/overlay menu). Pressing the reserved chord twice
in a row sends one copy of that chord to the remote terminal.

Configure the reserved chord in `$RIG_HOME/settings.toml` (set to `""` to
disable):

```toml
[workspaces]
prefix = "ctrl+b"
```

## Plugin coordination

Other plugins (such as a multiplexer) can check whether a workspace is currently
on screen with `rig_workspaces::is_workspace_shown(world)` or by reading the
`rig_workspaces::ActiveWorkspace` resource (or querying `&WorkspacePane`). Key
pass-through runs in `TuiKeys` under `rig_workspaces::WorkspaceInput` inside
`InputSystems::Filter`.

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
  connected; switching away closes the socket immediately.
