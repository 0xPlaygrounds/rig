# rig-hidden-desktop-wayland

`rig_hidden_desktop_wayland::HiddenDesktopWaylandPlugin` lets the rig agent
launch, see, and drive graphical applications and browsers on an isolated,
invisible desktop on Linux, headless Wayland by default or a private X11 server, without disturbing the user's real
display, focus, clipboard, or browser profile. It is off by default. Turn it on
with `rig plugin enable rig_hidden_desktop_wayland::HiddenDesktopWaylandPlugin`,
in `/plugins`, or in `$RIG_HOME/settings.toml`:

```toml
[plugins]
enable = ["rig_hidden_desktop_wayland::HiddenDesktopWaylandPlugin"]
```

## What it adds

- **`desktop` tool:** manages the agent's isolated Wayland desktop.
  - `launch`: starts an executable by exact `argv` array (no shell). Starts the
    compositor lazily on first call.
  - `browser`: starts Firefox on a fresh disposable profile, or an
    approval-gated disposable reflink copy (`copy_profile`, deleted on close
    with all symlinks stripped and Sync disabled).
  - `windows` / `focus`: lists open windows and focuses one by container id.
  - `clipboard_get` / `clipboard_set`: reads and writes exact UTF-8 text on the
    isolated desktop's clipboard. `secret_file` and `secret_env` inject secrets
    without echoing them back on `clipboard_get`.
  - `launch` and `browser` take `backend: "x11"` when they start the desktop, for
    programs that cannot run on Wayland. It is fixed until `close`.
  - `close`: tears down the compositor, child processes, and temporary profiles.
- **`screen` tool:** inspects and drives the desktop at 1:1 screenshot pixel
  coordinates (`screenshot`, `click`, `move`, `drag`, `scroll`, `key`, `type`).
  - Returns inline PNG screenshots directly to vision-capable models.
  - Uses a persistent in-process `zwp_virtual_keyboard_v1` (dynamic ASCII and
    Unicode XKB keymap) and `zwlr_virtual_pointer_v1`, avoiding one-shot input
    utilities that drop initial keystrokes.
  - Refuses batched `screen` calls in one model reply so each action is checked
    before the next.
  - Keeps only the newest `keep_screenshots` desktop PNGs in model request
    history.
- **`/desktop` command:** prints desktop status; `/desktop close` tears it down.

## Live previews

When `RIG_OWNER_SOCKET` names the session owner's socket, the plugin listens at
that path plus `.desktop` (mode `0600`, same user only) and shows this process's
running desktops to at most 8 viewers. Previews are view-only, kept in memory,
and never sent to the model. `/desktop` reports the socket's state.

Every record, both ways, is two little-endian `u32` lengths, then that much JSON
and that much payload. A request is at most 4096 bytes of JSON with no payload; a
reply's payload is at most 16 MiB.

| Viewer sends | Meaning |
|---|---|
| `{"type":"subscribe","v":1,"sub":7,"desktop":ID,"encoding":"png","max_fps":10}` | Watch one desktop, replacing any earlier subscription. `sub` is the viewer's own number, `encoding` is `png` or `raw`, and `max_fps` is `1..=30`. |
| `{"type":"ack","sub":7,"seq":1}` | Frame `seq` arrived; send the next. |
| `{"type":"unsubscribe"}` | Stop capturing, such as for a hidden pane. |

| Viewer receives | Meaning |
|---|---|
| `{"type":"desktops","v":1,"desktops":[{"id","agent","backend","width","height"}]}` | Every running desktop, on connecting and on each change. |
| `{"type":"frame","sub","desktop","seq","width","height","encoding","age_ms"}` | A whole frame: an RGB PNG, or packed opaque RGBA8 from the top row down. |
| `{"type":"closed","sub","desktop"}` | That desktop is gone. |
| `{"type":"pointer","sub","desktop","x","y","buttons","presses"}` | Where the agent's input last put the pointer, in desktop pixels; `buttons` held (1 left, 2 middle, 4 right) and `presses` so far, so a click is seen however briefly held. Sent once the agent first moves it, on each change, and to a new subscriber; never while a frame awaits its ack. |
| `{"type":"error","sub","message"}` | The subscription failed, or with `sub` null the connection is about to close. |

The next frame is captured only once the last is acknowledged, and only when the
desktop changed, so a slow viewer sees fewer frames, never old ones. A forwarder
must pass on its far end's acks rather than send its own, and should ask for
`png`. Each start of a desktop has a new id, which a viewer subscribes to itself.
A viewer ignores record types and fields it does not know, so later additions such
as `pointer` keep version 1.

## Settings

Optional `[desktop]` table in `$RIG_HOME/settings.toml`:

```toml
[desktop]
width = 1280
height = 800
keep_screenshots = 3
max_desktops = 4
```

## Linux requirements

Requires `sway` (headless wlroots compositor with `zwp_virtual_keyboard_v1`,
`zwlr_virtual_pointer_v1`, `zwlr_screencopy_manager_v1`, and
`zwlr_data_control_manager_v1`) and `dbus-run-session`. When `systemd-run
--user` is available, compositor and app processes run in transient user scopes.
A detached pipe-EOF watchdog stops the compositor and scopes if rig dies, and
each session holds an exclusive lock on its state directory, so a later start
removes only sessions whose owner is gone. The X11 backend needs `Xvfb`,
`openbox`, and `dbus-run-session` instead of `sway`. On other targets the plugin adds
nothing.
