# rig-companion

A desktop companion for the Rig coding agent. The plugin links no renderer and touches no
desktop: it starts `rig-companion-hud`, which draws, and `rig-companion-seat`, which alone can see
or act, and decides what the model may ask of them.

| Mode | The agent may |
|---|---|
| `guide` (default) | look at the screen and draw on the overlay |
| `background` | also go to a workspace, application, link or folder, and press, focus and type into numbered interface elements (AT-SPI2) |
| `drive` | also move the pointer, click, drag, scroll and type anywhere |

`/companion [status | stop | pause | guide | background | drive]`. The agent may ask for a higher
mode with `companion_mode`; you approve it. Drive also needs `allow_drive` or `mode = "drive"`, and
the overlay on screen, with its Stop, and belongs to one agent. It ends in `guide` on a stop, a takeover, 15 idle
minutes, when the overlay or the seat dies, or on a restart.

```toml
[companion]
mode = "guide"
allow_drive = false
confirm_unknown_click = true   # ask before pressing what neither an accessible name nor the agent identifies
idle_minutes = 15
# hud_bin = "/path/to/rig-companion-hud"
# seat_bin = "/path/to/rig-companion-seat"

[privacy]                      # these replace the defaults, which name common password managers
excluded_apps = ["org.keepassxc.KeePassXC"]
excluded_layers = ["swaync*"]
```

Without both binaries on `PATH`, beside rig or named above, the tools say so. Over SSH, without a
terminal or without a Wayland display, nothing starts and no tool is offered.

A click, a drag's two ends, a held button and a pressed element are all judged by the name of what
they land on: the accessible one, and what the agent says it is. What sends, deletes, pays and the
like asks first. In a terminal, `Return`, `Ctrl+J`, `Ctrl+M` and `Ctrl+O` ask, and show the line they
run. The terminal that shows the agent is off limits, also through tmux, screen or zellij; when it
cannot be told apart, every terminal is.

An approval on the overlay that nobody answers in two minutes leaves the overlay and stays open in
the terminal. So does one too long to show whole: it is approved in the terminal only. While one is
open the agent draws, says and moves nothing on the overlay.

## Speaking to it

`/operate <task>` has the desktop operator do something on your screen: an agent of its own, on a
fast model, with the desktop's tools and no others. The next task goes to the same one, a task given
while it works corrects it, and `/operate stop` ends it.

```toml
[operator]
model = "chatgpt/gpt-6.2-sol"  # left out, the main agent's
effort = "low"
```

With `mode = "drive"` under `[companion]`, it has the pointer and the keyboard for every task you
give it, without asking for the mode each time; Stop takes them away until the next one.

Applications share their elements only with accessibility on
(`gsettings set org.gnome.desktop.interface toolkit-accessibility true`, then restart them). Without
it the agent works from the picture alone, and a password field cannot be told from another.

With rig-voice on, say it instead: the companion shows how loud you are and what was said, and Stop
ends the talking too. To open the microphone from anywhere, bind the seat's other shortcut:

```
bind = SUPER, space, global, rig-companion:talk
```

A yes by voice never answers an approval; a no does.

## Taking over

If the seat can read every physical keyboard and pointer in `/dev/input` (the `input` group),
touching any of them during a Drive action stops the agent's turn and returns the companion to
`guide`, as Stop does, and approvals can be given on the overlay.
Otherwise bind Escape to the seat's global shortcut, without consuming it:

```
bindn = , escape, global, rig-companion:stop
```

Then Escape twice stops everything, but touching the mouse or keyboard does not, and holds are
capped at 250 ms. With neither, Drive is refused.

After you approve an act in the terminal, the companion returns to the window it was for. The act
happens only if the windows, and what is under the pointer, are as they were.
