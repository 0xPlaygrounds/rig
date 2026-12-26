# rig-computer-use

Two optional plugins that let agents use graphical programs:

| | `virtual_desktop` | `computer` |
|---|---|---|
| **Whose** | the agent's own, one each | yours |
| **You meanwhile** | go on working, and can watch it live in `rig --window` | hands off: a touch ends it |
| **Signed in** | to nothing | as you |
| **On** | Linux | Linux and macOS |
| **Turn it on** | `rig plugin enable rig_computer_use::VirtualDesktopPlugin` | `rig plugin enable rig_computer_use::ComputerPlugin` |

Both take the same actions: `open`, `look`, `click`, `move`, `drag`, `scroll`, `type`, `key`, `focus`, `steps` and
`close`. On `computer`, `close` only releases control. On `virtual_desktop`, it ends that desktop and all its
programs. Both tools name themselves in their replies. Except for `close`, they return a picture of the
screen once it changed and held still, so the agent need not guess how long
a page takes. A key is down for 50 ms, or `hold_ms`, so that games see it; `hold` keeps keys such as `ctrl` or
`space` down during a mouse act and always lets go; `steps` does up to ten acts in one call, stopping if another
window comes to the front or a place that should be `unchanged` is not; and `look` enlarges a `region`.

## Your computer

The agent sees what you see and does what you could do, with nothing asked in between. It is told to ask you in the
conversation before it sends, posts, deletes, buys, merges or signs in; nothing enforces that.

- **Touch the mouse or keyboard and it stops,** its turn with it, also in the middle of typing. It
  hears that someone is there, not what you press.
- **A small fox in the corner** shows that an agent has your computer: blue while it looks, orange while it acts,
  violet while it thinks, and red when you stopped it. Clicks go through it.
- **One agent has it at a time,** until its turn ends. Others are told who, those in another Rig too.
- Whatever is on your screen goes to the model. Close what it should not see.

It uses the first monitor, and works on:

- **Linux,** with a compositor that has wlr's virtual pointer, screencopy, foreign toplevel and layer shell
  protocols and `ext-idle-notify`, such as Hyprland or sway. It needs no permission. A compositor does not say
  whose input it was, so it goes by when it came.
- **macOS** 14 and later. In System Settings > Privacy & Security, turn on **Screen & System Audio Recording**,
  **Accessibility** and **Input Monitoring** for the program Rig runs in, such as your terminal, and start it
  again; the tool says which are missing. Each event of the agent's is marked, so any other is yours. While you or
  it type into a password field, macOS hides keys from every other program, so touch the mouse to stop it there.
  Shortcuts go by the places of keys on a US keyboard: on another layout, `cmd+a` may be another letter's. Text
  comes out right on all.

## A virtual desktop

Only on Linux: a Mac has one desktop, whose mouse and keyboard an agent would share with you.

It appears when the agent opens it, with a program or empty, and goes with it. `/virtual-desktop` hides and
shows it. In the terminal view the tool works too, but there is nothing to see it in.

It needs `sway`, `dbus-run-session`, and `unshare` and `setpriv` (util-linux), and user namespaces for everyone;
Ubuntu allows those with `sysctl kernel.apparmor_restrict_unprivileged_userns=0`. The graphics card draws the
desktop and the programs on it. Where there is none, or it gives no picture, the processor does, which is slow
for 3D; `open` tells the agent which.

Everything on it is in a process space of its own that ends with it, and with Rig, however Rig ends. Programs get an
empty home folder and none of your environment's keys. It is **not a sandbox**: they run as you and can read and write
your files.
