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
`[[plugins.extra]]` crates). Ordinary installs rebuild the agent at the next start when the plugin
selection changes. A launcher built with `prebuilt-agent` instead selects
from the built-ins compiled into its packaged agent. Adding a missing plugin
requires a new build.

On Linux and macOS, `rig plugin enable rig_tui::WindowPlugin` adds the graphical
backend to the generated agent. `rig --window` opens it even without a
terminal. With the window plugin enabled and the node plugin off, bare `rig` on a terminal also opens a
window: on Linux when `WAYLAND_DISPLAY` or `DISPLAY` is set, on a Mac when it
runs at its screen, not over SSH. If the local display socket is unavailable,
it stays on the terminal. Use `rig --terminal` to
stay in that terminal, for example over SSH with display forwarding.
Piped input alone does not open a window.

`rig help` lists the commands, `rig plugin --help` the plugin commands, and
`rig help-agents` how a script drives rig headless. The
[agent guide](https://github.com/0xPlaygrounds/rig/blob/main/docs/agent.md)
describes using it, from the
[quick start](https://github.com/0xPlaygrounds/rig/blob/main/docs/agent.md#install-and-run) on.

On Linux and macOS, `rig node serve` hosts pairing, session routing and the
browser page. `rig node open` starts it if needed. Enable
`rig_node::RigNodePlugin` on each machine to register interactive sessions and
start sessions from the page. Plain `rig` starts a new session that survives
terminal loss. Return with `rig node attach [id or name]`. `/quit` ends it. See [Your other machines](https://github.com/0xPlaygrounds/rig/blob/main/plugins/rig-node/README.md).
