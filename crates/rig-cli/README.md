# rig-cli

The library of the `rig` command, the launcher of the rig coding agent, a
terminal coding agent built on [rig-harness](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-harness).

`cargo install rig` installs the command; the `rig` crate's binary calls this
crate. `cargo install rig-cli` installs no binary. The
[agent guide](https://github.com/0xPlaygrounds/rig/blob/main/docs/agent.md#install-and-run)
says how to install it.

To update, run `rig update` (`/update` in the agent): it reinstalls `rig`
from where it came from, crates.io or the checkout as it is now (`git pull`
first is yours; `rig update main` and `rig update rc` get the repository's main
or its newest release or candidate), printing the cargo command first, and builds the agent at the
new version. It also replaces a launcher an older `rig-cli` installed.
`/update` then resumes the session on it.

It generates a small Cargo project for the agent under `RIG_HOME` (default
`~/.rig`) with the plugins `RIG_HOME/settings.toml` turns on, builds it, and
runs it. `settings.toml` is the one file you edit: its `[plugins]` table holds
only your changes to rig's built-in list (`enable`, `disable`, the branches
of the plugin tree in `off`, such as `rig-basics/sessions`, and
`[[plugins.extra]]` crates). Turning a plugin on or off rebuilds the agent at
the next start. Plugins sharing a crate rebuild together when its features
change.

On Linux and macOS, `rig plugin enable rig_tui::WindowPlugin` adds the graphical
backend to the generated agent. `rig --window` opens it even without a
terminal. With this plugin enabled, bare `rig` on a terminal also opens a
window: on Linux when `WAYLAND_DISPLAY` or `DISPLAY` is set, on a Mac when it
runs at its screen, not over SSH. If the local display socket is unavailable,
it stays on the terminal. Use `rig --terminal` to
stay in that terminal, for example over SSH with display forwarding.
Piped input alone does not open a window.

`rig --window` alone and `rig node start` share one holder per Rig home. The launcher
returns once the agent is ready. Start it again to show the same window.
`rig node status`, `rig node attach` and `rig node stop` address either kind.
A different desktop is told where the window runs instead of opening another.
Give `--yes` after `stop` to skip confirmation. A command, a prompt or a
named session always goes through the ordinary launcher, not to that window.

The first close offers **Keep running** (selected) and **Quit Rig**. Esc leaves
the window open. Another close request leaves the question open.
`/window keep`, `/window quit` and `/window ask` change the choice
for this home. Keeping Rig running closes the microphone, not the session.
Reopening does not start recording. `/quit` and Cmd+Q still quit. The
window can stay closed across a reload, including after a launcher update.
A replacement build without window support gives way to the previous build.
This is not a service that survives logout.

`rig node start` runs one Rig per `RIG_HOME` in a held terminal. Use
`rig node start -r <id-or-name>` to resume a saved session in its working
folder. An ordinary Rig and a held Rig cannot both open the same session.
Keep the terminal open through the first build and any secret prompts. Until
Rig says it is held, closing the terminal can cancel the start and status
can say `none`. `rig node stop --yes` does not cancel a foreground build.
At a terminal, start shows Rig. Otherwise it waits for Rig to signal ready.
`rig node status` says `none`, `starting`, `running`, `stopping` or `not answering`.

Press `Ctrl+\` twice in a second to detach, or close the terminal. The agents
keep running. Detaching closes the microphone. Attaching or resuming a session
does not turn it back on. Return with `rig node attach`, or `ssh -t <machine> rig node attach`
from another machine with `rig` on the remote shell's `PATH`. Attaching moves
the view here and ends the old view. The starting view ignores input until
Rig signals ready. A held terminal reports `running` only once the holder
accepts input. Ctrl+C leaves that view. If a failed build starts an older
build that may lack the signal, the launcher announces that input is enabled.
Once enabled, input stays on, including in terminal programs run by plugins.
This is the terminal interface, not `--window`.

Start asks for missing secrets on the caller's terminal, never in the shared
session. For unattended starts, set the named environment variables first.
A reload requiring a new secret is refused. Restart with that secret to use
the new build.

Closing a view is not the same as logging out. A system with `KillUserProcesses`
can end Rig at logout. To keep working after logout, use a persistent user
service with lingering enabled, or ask your administrator about the policy.
`rig node stop` asks before stopping even if the agents seem idle. Without a
terminal use `rig node stop --yes`.

Only closing the view is covered. A crash stops work as it would in ordinary
Rig. Resume a saved session explicitly and check what a tool did before
asking for it again.

`rig help` lists the commands, `rig plugin --help` the plugin commands, and
`rig help-agents` how a script drives rig headless. The
[agent guide](https://github.com/0xPlaygrounds/rig/blob/main/docs/agent.md)
describes using it, from the
[quick start](https://github.com/0xPlaygrounds/rig/blob/main/docs/agent.md#install-and-run) on.
