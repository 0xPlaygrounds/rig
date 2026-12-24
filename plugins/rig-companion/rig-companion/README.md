# rig-companion

A desktop companion for the Rig coding agent. The plugin links no renderer and touches no
desktop: it starts `rig-companion-hud`, which draws, and `rig-companion-seat`, which alone can see
or act, and decides what the model may ask of them.

| Mode | The agent may |
|---|---|
| `guide` (default) | look at the screen and draw on the overlay |
| `background` | also press, focus and type into numbered interface elements (AT-SPI2) |
| `drive` | also move the pointer, click, drag, scroll and type anywhere |

`/companion [status | stop | pause | guide | background | drive]`. The agent may ask for a higher
mode with `companion_mode`; you approve it. Drive also needs `allow_drive` and the overlay on
screen, with its Stop, and belongs to one agent. It ends in `guide` on a stop, a takeover, 15 idle
minutes, when the overlay or the seat dies, or on a restart.

```toml
[companion]
mode = "guide"
allow_drive = false
confirm_unknown_click = true   # ask before pressing what no accessible name identifies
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
they land on. In a terminal, `Return`, `Ctrl+J`, `Ctrl+M` and `Ctrl+O` ask, and show the line they
run. The terminal that shows the agent is off limits, also through tmux, screen or zellij; when it
cannot be told apart, every terminal is.

An approval on the overlay that nobody answers in two minutes leaves the overlay and stays open in
the terminal. So does one too long to show whole: it is approved in the terminal only. While one is
open the agent draws, says and moves nothing on the overlay.

## With voice

Where `rig-voice` is loaded, its live model may use the desktop through the same modes and rules:
`desktop_observe`, `desktop_act`, `overlay_draw`, `companion_mode`, `focus_window` and
`delegate_screen_to_agent`. Your spoken yes approves nothing: raising the mode and risky acts wait
for your click on the overlay or your keys in the terminal, and so does a spoken
`/companion drive`. The overlay shows what you and the voice say, and the terminal's voice panel
makes room for it unless you ask for it with `/voice log`.

The seat registers global shortcuts for the voice, which you bind as you like:

```
bind = SUPER, V, global, rig-companion:voice-toggle
bind = SUPER, space, global, rig-companion:voice-ptt
bind = SUPER, X, global, rig-companion:voice-interrupt
```

Where the seat hears the keyboard, these are touches of it too: pressing one while the voice drives
takes the desktop back.

## Taking over

If the seat can read every physical keyboard and pointer in `/dev/input` (the `input` group),
touching any of them during a Drive action stops the agent's turn and returns the companion to
`guide`, as Stop does, and approvals can be given on the overlay.
Otherwise bind Escape to the seat's global shortcut, without consuming it:

```
bindn = , escape, global, rig-companion:stop
```

Then Escape twice stops everything, every Drive action asks in the terminal, and holds are capped
at 250 ms. With neither, Drive is refused.

A question in the terminal takes the keyboard focus to the terminal, and an observation made
before that is then stale. So with only the shortcut, clicks work when the terminal was focused as
the agent looked, and typing into another window is refused.
