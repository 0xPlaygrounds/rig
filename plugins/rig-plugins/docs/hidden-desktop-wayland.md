# rig-hidden-desktop-wayland

`rig_plugins::hidden_desktop_wayland::HiddenDesktopWaylandPlugin` lets the rig agent
launch, see, and drive graphical applications and browsers on an isolated,
invisible headless Wayland desktop on Linux without disturbing the user's real
display, focus, clipboard, or browser profile. It is off by default. Turn it on
with `rig plugin enable rig_plugins::hidden_desktop_wayland::HiddenDesktopWaylandPlugin`,
in `/plugins`, or in `$RIG_HOME/settings.toml`:

```toml
[plugins]
enable = ["rig_plugins::hidden_desktop_wayland::HiddenDesktopWaylandPlugin"]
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
  - `close`: tears down the compositor, child processes, and temporary profiles.
- **`screen` tool:** inspects and drives the desktop at 1:1 screenshot pixel
  coordinates (`screenshot`, `click`, `move`, `drag`, `scroll`, `key`, `type`).
  - Returns inline PNG screenshots directly to vision-capable models.
  - Uses a persistent in-process `zwp_virtual_keyboard_v1` (dynamic ASCII and
    Unicode XKB keymap) and `zwlr_virtual_pointer_v1`, avoiding one-shot input
    utilities that drop initial keystrokes.
  - Refuses batched `screen` calls in one model reply so each action is checked
    before the next.
  - For stateless models, keeps only the newest `keep_screenshots` desktop
    PNGs in request history. Handlers that require stable history, such as
    `rig-bridge`, choose which images to replay themselves.
- **`/desktop` command:** prints desktop status; `/desktop close` tears it down.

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
removes only sessions whose owner is gone. On other targets the plugin adds
nothing.
