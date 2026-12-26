# rig-virtual-desktop

`rig_virtual_desktop::VirtualDesktopPlugin` gives each agent a desktop of its own, and shows it to you
live beside the terminal in Rig's window (`rig --window`). The agent opens programs and browsers there and
uses them with a mouse and keyboard that are not yours.

On Linux, install from [crates.io](https://crates.io/crates/rig-virtual-desktop)
using the release that matches your Rig installation:

```sh
rig plugin add rig_virtual_desktop::VirtualDesktopPlugin --crate rig-virtual-desktop --version '=0.48.0-rc.3'
```

Or, from the matching [Rig checkout](https://github.com/0xPlaygrounds/rig), run:

```sh
export RIG_SOURCE="$PWD"
rig plugin add rig_virtual_desktop::VirtualDesktopPlugin --path plugins/rig-virtual-desktop
```

Keep `RIG_SOURCE` set when launching Rig from a registry installation.
If editing `settings.toml` instead of running `rig plugin add`, use the absolute path:

```toml
[[plugins.extra]]
crate = "rig-virtual-desktop"
plugin = "rig_virtual_desktop::VirtualDesktopPlugin"
path = "/path/to/rig/plugins/rig-virtual-desktop"
```

- **The agent** has one tool, `virtual_desktop`: `open`, `look`, `click`, `move`, `drag`, `scroll`, `type`,
  `key`, `focus` and `close`. Each answers with the screen once it changed and held still, so the agent
  need not guess how long a page takes.
  A key is down for 50 ms, or `hold_ms`, so that games see it; `hold` keeps keys such as `ctrl` or `space`
  down during a mouse act and always lets go; `steps` does up to five acts in one call, stopping if another
  window comes to the front or a place that should be `unchanged` is not; and `look` enlarges a `region`.
- **You** see the desktop of the agent you look at, as it works. It appears when the agent opens it, with a
  program or empty, and goes with it. `/virtual-desktop` hides and shows it. In the terminal view the tool works
  too, but there is nothing to see it in.

It needs Linux with `sway`, `dbus-run-session`, and `unshare` and `setpriv` (util-linux), and user
namespaces for everyone; Ubuntu allows those with
`sysctl kernel.apparmor_restrict_unprivileged_userns=0`.

The graphics card draws the desktop and the programs on it. Where there is none, or it gives no picture,
the processor does, which is slow for 3D; `open` tells the agent which.

## What it is and is not

Everything on a desktop is in a process space of its own that ends with it, and with Rig, however Rig ends.
Programs get an empty home folder and none of your environment's keys. It is **not a sandbox**: they run as
you and can read and write your files.

`rig-hidden-desktop-wayland` does similar work without a view. Use one of them, or an agent has two
desktops to choose from.
