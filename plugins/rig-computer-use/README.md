# rig-computer-use

Optional plugins that let agents use graphical programs, and [a fox](#the-fox) who calls agent 33:

| | `virtual_desktop` | `computer` |
|---|---|---|
| **Whose** | the agent's own, one each | yours |
| **You meanwhile** | go on working, and can watch it live in `rig --window` | hands off: a touch ends it |
| **Signed in** | to nothing | as you |
| **On** | Linux | Linux and macOS |
| **Turn it on** | `rig plugin enable rig_computer_use::VirtualDesktopPlugin` | `rig plugin enable rig_computer_use::ComputerPlugin` |

On Linux, building it needs the Wayland client library: `libwayland-dev` on Debian and Ubuntu,
`wayland-devel` on Fedora.

Both take the same actions: `open`, `look`, `click`, `move`, `drag`, `scroll`, `type`, `key`, `focus`, `steps` and
`close`. On `computer`, `close` only releases control. On `virtual_desktop`, it ends that desktop and all its
programs. Both tools name themselves in their replies. Except for `close`, they return a picture of the
screen once it changed and held still, so the agent need not guess how long
a page takes. A key is down for 50 ms, or `hold_ms`, so that games see it; `hold` keeps keys such as `ctrl` or
`space` down during a mouse act and always lets go; `steps` does up to ten acts in one call, stopping if another
window comes to the front or a place that should be `unchanged` is not; and `look` enlarges a `region`.

## Your computer

The agent sees what you see and does what you could do, with nothing asked in between: not before it sends,
posts, deletes, buys, merges or signs in either.

- **Touch the mouse or keyboard and it stops,** its turn with it, also in the middle of typing. It
  hears that someone is there, not what you press.
- **A small fox** shows that an agent has your computer, [your own](#the-fox) or one in the corner: blue while it looks, orange while it acts,
  violet while it thinks, and red when you stopped it. Clicks go through it.
- **One agent has it at a time,** until its turn ends. Others are told who, those in another Rig too.
- Whatever is on your screen goes to the model. Close what it should not see.

With several monitors it sees one at a time, at full detail: the one with the window in front, or another that it
asks for. A place is always one on the monitor it saw last. It works on:

- **Linux,** with a compositor that has wlr's virtual pointer, screencopy, foreign toplevel and layer shell
  protocols and `ext-idle-notify`, such as Hyprland or sway. It needs no permission. A compositor does not say
  whose input it was, so it goes by when it came.
- **macOS** 14 and later, where several monitors are untested. In System Settings > Privacy & Security, turn on **Screen & System Audio Recording**,
  **Accessibility** and **Input Monitoring** for the program Rig runs in, such as your terminal, and start it
  again; the tool says which are missing. Each event of the agent's is marked, so any other is yours. While you or
  it type into a password field, macOS hides keys from every other program, so touch the mouse to stop it there.
  Shortcuts go by the places of keys on a US keyboard: on another layout, `cmd+a` may be another letter's. Text
  comes out right on all.

## The fox

`rig plugin enable rig_computer_use::FoxPlugin` keeps a small fox on your desktop for agent 33, the orchestrator, while
Rig runs, in its own window or in a terminal. Of several Rigs, one has her.

In a browser or any other application, call her and one line opens: `33 ›`. Enter sends it to agent 33 as your
own message, Escape closes it, and your application has the keys again. Agent 33 is also told the application and
title of the window you were in, so "unsubscribe me from this" is enough. With `ComputerPlugin` it can then use
that window; it may begin at once, and a later touch of yours stops it as ever.

With your agents in the browser you can [pick another agent](../rig-node/README.md#talk-to-one-of-them) for her, also
on another of your machines. She then says whom your words are for.

While it works she thinks along, her ears twitching. Its answer shows beside her, formatted, and stays until you
call her again and send or close the line; the end of a very long one is in its conversation. So do its questions,
and the line answers one that takes text. What you ask agent 33 in Rig itself is answered only there. While an
agent has your computer she is its fox, with its number below her if it is not 33.

Drag her where you like, with the mouse or a finger: she stays there until Rig ends, and never takes the keys but
for the open line. To call her, click or tap her, or use a key:

- **Hyprland:** choose one, `hl.bind("SUPER + space", hl.dsp.global("rig:33"))` in a Lua configuration or
  `bind = SUPER, space, global, rig:33` in one of the older kind. Other compositors have no such way yet.
- **macOS:** Control+Option+Command+Space. She needs no permission of her own.

With voice on, hold her still to talk to agent 33: she is the talk key then.

A second key talks to agent 33, with the [voice plugin](../rig-voice/README.md#the-talk-key): `rig:talk` on Hyprland,
"Talk to agent 33" under Rig in the shortcuts of Plasma's System Settings once Rig ran with her there, and
Control+Option+Command+T on macOS.

The line has the keys of Rig's own input, your bindings included, and Ctrl+V or Cmd+V pastes. On Linux, dead keys
and Compose work, and so do input methods and keyboards on the screen, but what they write shows only once it is
done; on macOS input methods work as anywhere.

She is a window of Rig's own app, drawn by Bevy. Beside Rig's window she costs next to nothing; a run in a terminal
loads a renderer for her. Where there is no graphics card, no desktop, as over SSH, or on Linux a compositor without
wlr's layer shell, such as GNOME's, there is no fox, and Rig runs as without the plugin.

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
