# Local and remote sessions in one window

On Linux, enable the session owner and open the graphical client:

```sh
rig plugin enable rig_mux::OwnerPlugin
rig --window
```

The first start builds a separate client under `$RIG_HOME/client` (by
default `~/.rig/client`). It needs a working Wayland or X11 display and a
Bevy-compatible graphics driver. With the owner enabled, bare `rig` from
an interactive terminal also tries the window when it can reach a display.
Use `rig --terminal` for the standalone terminal. `rig --window --resume ID`
opens a local session. `rig mux list` lists the sessions in this Rig home.

## Choose where to work

The status line names the environment and session. Press **F5** or enter
`/sessions` to open the session picker. Choose a running session, a saved
one to resume, or a new one. **F6** and **F7** switch to the previous and
next open sessions. `/agents` selects an agent inside the current session.
`/older` fetches an earlier history window and `/latest` returns to recent
messages. Paging within the loaded messages does not contact the owner.

`/detach` closes a view. Closing the window detaches all views. A session
with work keeps running, including tools, even without an SSH connection.
To end it, choose **Stop this session** in the picker before detaching.
If the connection drops during a stop, check `rig mux list` on the owning
host. A disconnected view is not evidence of a successful stop.

## Add an SSH environment

Use a trusted machine with its own Rig launcher, Rust toolchain, plugins,
model settings and workspace. Enable `rig_mux::OwnerPlugin` there too.
For a dedicated headless owner, use a separate Rig home and leave the
terminal plugins out of its `settings.toml`:

```toml
[plugins]
enable = ["rig_mux::OwnerPlugin"]
off = ["rig-tui"]
```

The default configuration keeps the terminal available. A plugin that
itself depends on `rig-tui` still brings that dependency into the build.
Use `rig plugin check --build` on the host to check its configuration.

Verify noninteractive SSH access and the host key first. Run `rig mux list`
there with the intended `RIG_HOME`. Copy the environment ID from the last
field of the first line into `$RIG_HOME/client/environments.json` on the
client machine, for example:

```json
{
  "build": {
    "ssh": "build-host",
    "environment": "replace-with-the-remote-environment-id",
    "directory": "/home/dev/work",
    "launcher": "/home/dev/.cargo/bin/rig",
    "home": "/home/dev/.rig"
  }
}
```

Use absolute remote paths. For a checkout, add `"source"` with its remote
path. Restart the client to read the file. SSH uses batch mode, strict
host-key checking and no PTY. Nothing installs or updates Rig on that host.
The client requests session data over the bridge, not terminal images.
Remote paths and tool approvals concern the remote workspace. Only connect
to hosts you trust with the prompts and answers you send.

## Rebuild one side

- `/reload` rebuilds the selected agent on its owning host. The window and
  other agents stay running. Agent plugins come from that host's
  `$RIG_HOME/settings.toml`.
- `/client reload` rebuilds the local window even when a remote session is
  selected. The window can reopen. The client hands off open sessions,
  drafts, cursors, transcript positions and pending operation IDs. It asks
  owners about pending operations rather than resending them. An unknown
  outcome requires checking the work before repeating it.

For a custom panel, key binding or tool decoration, put its trusted local
`[[plugins.extra]]` entry in `$RIG_HOME/client/settings.toml`. A plugin
that also executes tools needs its execution part enabled on the owner.
No remote plugin is loaded into the client automatically. Custom rendering
and key handling require corresponding client code. Secret picker input
is not transferred during a client rebuild.
