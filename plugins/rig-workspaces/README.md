# rig-workspaces

Run a program in a local terminal with `rig-hold`. View it inside Rig,
detach with `Ctrl+B W` and return with `/workspace pick`. The program keeps
running while detached. See the [holder commands and protocol](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-workspaces/HOLD.md).

## Install on Linux or macOS

From crates.io, install the holder without the viewer dependencies, then
add the plugin to Rig. Replace `<version>` with the version from
`rig --version`. Use a release that includes `rig-hold`:

```sh
cargo install rig-workspaces --no-default-features --version '=<version>'
rig plugin add rig_workspaces::WorkspacesPlugin --crate rig-workspaces --version '=<version>'
```

Or run these commands from a matching Rig checkout:

```sh
cargo install --locked --path plugins/rig-workspaces --no-default-features
export RIG_SOURCE="$PWD"
rig plugin add rig_workspaces::WorkspacesPlugin --path plugins/rig-workspaces
```

Keep `RIG_SOURCE` set when launching a registry installation with a checkout
plugin. Rig loads the plugin with default features. Only the `plugin` feature
builds the viewer, Bevy and terminal UI. Stop running holders before
upgrading: sockets now live in `$RIG_HOME/hold`.

## Try it on one machine

Start at the root of the Rig checkout on Linux or macOS. This uses a fresh
Rig home, does not install anything and needs no model, microphone or audio libraries. The first build can take several minutes.

```sh
(
  set -e
  RIG_HOME=$(mktemp -d "$HOME/rig-demo.XXXXXXXX")
  export RIG_HOME RIG_SOURCE="$PWD"
  echo "Demo files: $RIG_HOME"
  cargo build --locked --target-dir "$RIG_HOME/tools" --no-default-features \
    --features rig/cli -p rig -p rig-workspaces --bins
  export PATH="$RIG_HOME/tools/debug:$PATH"
  rig plugin add rig_workspaces::WorkspacesPlugin --path plugins/rig-workspaces
  rig-hold start demo -- /bin/cat
  trap 'rig-hold stop demo' EXIT
  rig
)
```

1. In Rig, run `/workspace pick`, type `demo` and press Enter. Wait for
   **Attached to demo**. This program waits for input instead of printing a prompt.
2. Type `hello` and press Enter. Expect two copies: the terminal echoes your
   typing, then `cat` writes the line back. No model is involved.
3. Press `Ctrl+B`, then uppercase `W` to detach. Run `/workspace show demo`
   to reopen the same program. Previously printed lines are not replayed.
4. Detach again and press `Ctrl+D` on an empty local input to quit. The
   subshell stops `demo` and restores your environment. The printed directory
   contains the demo build and session files; remove it when no longer needed.

To hold an actual Rig instead, use `rig-hold start main -- rig` in a shell
with the same `RIG_HOME` and both binaries on `PATH`. `rig-hold list` shows
what is running. `rig-hold stop main` ends the held program.

## What it does

- Connects off-thread to a local terminal at `$RIG_HOME/hold/term-<name>.sock`.
- Emulates the held terminal screen with `vt100` (cells, 256-color and truecolor,
  bold, dim, italic, underline, inverse, and cursor highlight) inside a
  `Placement::Cover` panel that covers Rig's transcript and input while leaving
  `BelowInput` bars (such as the multiplexer bar on the last row) visible.
- Sends a resize frame as the first frame on every connection and whenever the
  pane size changes.
- Keeps the local Rig responsive if a connection stalls or drops, showing a plain
  status banner in the pane and retrying with exponential backoff. A burst of
  output can disconnect a slow viewer. The holder does not replay missed
  output. Rig warns once per selection in the local transcript, even when
  the program repaints immediately after reconnecting.
- Holds no open socket for a workspace that is not currently on screen (v1).

For a terminal on another machine, hold an SSH client locally, for example
`rig-hold start server -- ssh -t user@host`, then `/workspace show server`.

## Commands

- `/workspace`: List held terminals in the local transcript and mark the one
  shown. If a held terminal covers the transcript, open the picker instead.
- `/workspace pick`: Search terminals from the local Rig or a held pane.
  With the multiplexer, `Ctrl+B w` opens the picker from either view. Without
  it, the shortcut works only inside a held pane. Enter switches, Esc cancels
  without changing your draft.
- `/workspace show NAME`: Show a held terminal by its local name.
- `/workspace local`: Close the active workspace connection and return to the
  local Rig.
- `/workspace next`: Cycle from the local Rig through the held terminals in
  name order and back to the local Rig.
- `/workspace prev`: Cycle in reverse order.

Selecting a local agent or answering a question in the main editor reveals
the local Rig.

## Keys

While a workspace is shown (and no local picker, question, or overlay menu is
open), every key press and paste is encoded as terminal bytes and sent to the
held terminal instead of the local Rig:

- Printable ASCII and UTF-8 text, Enter, Tab, Shift+Tab, Backspace, Esc.
- Arrows (honoring application-cursor mode), Home, End, PageUp, PageDown,
  Insert, Delete, and F1–F12.
- `Ctrl+<letter>` and `Alt+<key>` (as an ESC prefix or xterm modifier).
- Bracketed paste when the held terminal enabled it (`CSI ? 2004 h`).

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
on screen with `rig_workspaces::plugin::is_workspace_shown(world)` or by reading the
`rig_workspaces::plugin::ActiveWorkspace` resource (or querying `&WorkspacePane`). Key
pass-through runs in `TuiKeys` under `rig_workspaces::plugin::WorkspaceInput` inside
`rig_tui::ForwardInput`, after `InputSystems::Filter`. Local menus consume keys
and pastes in the filter; drawing a panel alone does not claim input.
Use `rig_tui::PrepareInput` to set focus before the view captures `InputContext`
for a key or frame. Opening a workspace takes focus from a side editor it covers. Focusing that
editor again reveals the local Rig. An editor above the cover can keep focus.

The input queue holds at most 8 MiB, including writes in flight. A paste
that will not fit is refused in full. After any refusal, including typing
during a disconnect, reopen the workspace
to resume typing; otherwise a later Enter could submit a partial command.
Disconnects never replay input. Check the held terminal before resending.

## Limits (v1)

- **No mouse forwarding:** mouse clicks, drags, and scroll-wheel events are not
  forwarded to the held terminal.
- **No inline images:** terminal image protocols (Kitty, Sixel, iTerm2) are not
  rendered inside the pane.
- **Typing latency:** every keystroke travels over the socket and waits for the
  held process to echo back before appearing on screen.
- **No local scrollback:** the embedded `vt100` screen uses zero scrollback
  lines; scrolling relies on the held program itself.
- **One live connection:** only the workspace currently on screen stays
  connected; switching away cancels the task that owns the socket.
