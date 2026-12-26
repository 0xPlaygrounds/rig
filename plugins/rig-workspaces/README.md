# rig-workspaces

This plugin is checkout-only. From the matching Rig checkout, run:

```sh
export RIG_SOURCE="$PWD"
rig plugin add rig_workspaces::WorkspacesPlugin --path plugins/rig-workspaces
```

Keep `RIG_SOURCE` set when launching Rig from a registry installation.

Open a program running here or on a linked machine inside Rig. Detach with
`Ctrl+B W` and the program keeps running. Use `/workspace pick` to return.

## Try it on one machine

Start at the root of the Rig checkout on Linux or macOS. This uses a fresh
Rig home, does not install anything and needs no daemon, pairing, model,
microphone or audio libraries. The first build can take several minutes.

```sh
(
  set -e
  RIG_HOME=$(mktemp -d "$HOME/rig-demo.XXXXXXXX")
  export RIG_HOME RIG_SOURCE="$PWD"
  echo "Demo files: $RIG_HOME"
  cargo build --locked --target-dir "$RIG_HOME/tools" --no-default-features \
    --features rig/cli -p rig -p rig-hold --bins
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

- Connects off-thread to local held terminals (`$RIG_HOME/link/services/term-<name>.sock`)
  or remote held terminals through the link daemon (`$RIG_HOME/link/control.sock`).
- Emulates the remote terminal screen with `vt100` (cells, 256-color and truecolor,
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

## From a laptop to a box

**Before pairing:** an enrolled peer can use **every service in the other
home**, including typing into its terminals. Use two trusted machines, each
with a fresh home. Start in the same Rig checkout on both machines and keep
both shells open. Stop if `mkdir` fails. Nothing needs to be installed.

**Both machines:**

```sh
export RIG_HOME="$HOME/.rig-ws" RIG_SOURCE="$PWD"
mkdir -m 700 "$RIG_HOME" &&
cargo build --locked --target-dir "$RIG_HOME/tools" --no-default-features \
  --features rig/cli -p rig -p rig-link -p rig-hold --bins &&
export PATH="$RIG_HOME/tools/debug:$PATH"
```

**Box:** start a [held Rig](../../crates/rig-hold/README.md) and its daemon.

```sh
rig build && rig-hold start main --cwd "$HOME" -- rig
rig-hold list
rig-link serve --name box2 &
link_pid=$!
```

**Laptop:** add just the viewer. The keyboard multiplexer is optional.

```sh
rig plugin add rig_workspaces::WorkspacesPlugin --path plugins/rig-workspaces
rig-link serve --name laptop &
link_pid=$!
```

Wait for each daemon to print its public key. On the laptop replace `box2`
after `ssh -T` with your trusted SSH destination. Do not log or tee the pipe.

```sh
ssh -T box2 'export RIG_HOME="$HOME/.rig-ws"; "$RIG_HOME/tools/debug/rig-link" invite' | rig-link join -
rig-link services box2
```

Look for `term-main`. Unlike `rig-link peers`, this contacts the other daemon.
If the list is empty, check `rig-hold list` on the box and make sure both
programs there use the same `RIG_HOME`. A socket name alone does not prove
the program is responsive.

Run `rig` on the laptop. In `/workspace pick`, filter to `box2:main` and
press Enter, or use `/workspace show box2:main`. `Ctrl+B W` detaches.

**Revoke** while both daemons are running: `rig-link revoke box2` on the
laptop and `rig-link revoke laptop` on the box. Check `rig-link peers` on
both. Run `rig-hold stop main` on the box and `kill "$link_pid"` in each
shell that started a daemon.

Remote panes need a matching **local** [rig-link daemon](../../crates/rig-link/README.md#pair-two-homes).
`show` uses the peer ID from the current selection or a previous listing.
Only an unbound alias is pinned on the first successful open. Reconnecting
or switching terminals on the same alias keeps that ID. After changing a
pairing, return to the local Rig and wait for `/workspace` to list the peer
successfully before reopening it. This identifies the peer, not the program:
the same machine can restart a held terminal under the same name.

For the optional keyboard menu, run `rig plugin add rig_voice::MultiplexerPlugin
--path plugins/rig-voice` on the laptop before launching Rig. This plugin
requires the audio library headers (ALSA on Linux), even in keyboard-only
mode. For messaging instead of driving a terminal, enable the separate
[remote agents plugin](../rig-remote-agents/README.md) on both machines.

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
Use `rig_tui::PrepareInput` to set focus before the view captures `InputContext`
for a key or frame. Opening a workspace takes focus from a side editor it covers. Focusing that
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
