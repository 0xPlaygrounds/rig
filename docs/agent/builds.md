# Updating and building

Part of the [agent guide](../agent.md). Rig uses a prebuilt binary when
installed from a GitHub release with built-in plugins (other than
`rig-inspect`), or compiles the agent on your machine from the plugins you
have on. This page covers updating rig, rebuilding after a change, and
what to do when a build fails.

## Update

`rig update` reinstalls the launcher where it is installed, then runs
`rig build` with the new one (Cargo builds take 2-3 minutes after a change;
prebuilt installs need no compile for built-in plugins). It prints the
command before running it:

| Installed from | Command it runs |
| --- | --- |
| GitHub release installer (`~/.local/bin/rig` with `libexec/rig/agent-<version>`) | Downloads and runs `install.sh --root <root> --no-modify-path` |
| crates.io | `cd <root> && cargo install --force --locked rig --root <root>` |
| A checkout | `cd <checkout> && cargo install --force --locked --path <checkout> --root <root>`, with the checkout's own Rust |

- `<root>` is the directory above the running `rig`'s `bin`.
- `--force` replaces a `rig` that another crate, such as an older
  `rig-cli`, installed.
- From a checkout, it rebuilds the checkout as it is. `git pull` first is
  yours.
- cargo runs in the checkout, or for crates.io in the install root, not in
  the directory rig was started in. So a `rust-toolchain.toml` there
  pinning an older Rust does not apply.
- A failed install, such as one offline, leaves the installed rig as it was
  and exits 1.
- An install that succeeds but whose agent build fails also exits 1, with
  the new rig installed. `rig build` tries the build again.

### In the agent

`/update` runs `rig update`, showing its lines and cargo's latest one, and
then restarts. The launcher, whose own file was replaced, starts the new
one on the same session.

Unlike `/reload`, the restart ends the background jobs the agent started.
The new launcher keeps the keys you typed at the terminal and asks only for
ones it does not have yet.

`/update` comes from `rig_basics::reload::update::UpdatePlugin`, on by
default. With it off, `rig update` in a shell still works.

### By hand

Installing by hand works too. The next start, or the next `/reload`, `/new`
or `/resume`, runs the new launcher.

`RIG_HOME/target` keeps the old version's build too
([Files](files.md#what-rig-cleans-up)).

A headless run does not pick up a new launcher
([Scripting](scripting.md#reloads-in-a-headless-run)).

### Coming from an older version

- **Sessions.** A session written by another version of rig in another
  format is refused, unchanged ([Sessions](sessions.md#other-versions)).
- **0.46.0 has no `rig update`.** Reinstall it by hand, as in
  [Install and run](../agent.md#install-and-run).
- **0.46.0 settings.** It kept the plugin list in `RIG_HOME/plugins.toml`
  and the saved model in `RIG_HOME/defaults.json`. This version reads
  neither. Each start warns, for the plugin list until `settings.toml` has
  `[plugins]` and for the model until it has `[model]`, and prints the
  `rig plugin` commands and `[model]` lines that move them into
  `settings.toml`
  ([Plugins](plugins.md#settingstoml)). The
  [0.46 → 0.47 migration guide](../../MIGRATING.md#046--047) lists every
  step.

## Reload

`/reload` rebuilds the agent when the plugins `settings.toml` turns on or a
plugin crate changed, and restarts it on the same session.

The agent holds only the plugins that are on, so turning one on or off
rebuilds it. Only the generated crate compiles again, and a plugin's own
crate the first time it is on. Turning the terminal view on or off also
rebuilds `rig-basics` and what depends on it, since it changes that crate's
`tui` feature.

- Typed while a turn runs, it waits until no turn runs. `/reload cancel`
  drops it.
- A turn started during the build delays the restart until it ends.
- It shows cargo's latest line.
- It keeps the current build running if the new one does not compile. Its
  error notice names the build log.
- It rolls back to the current build if the new one crashes during startup.

`rig build` regenerates and builds the agent without starting it.

`CARGO_BUILD_JOBS` sets cargo's `-j` for these builds, as for any cargo
build.

## When a build fails

Every build, the one before each start and `/reload`'s, writes its whole
output (the launcher's and cargo's) to `RIG_HOME/build.log`. A failure
message names its reason and first compiler error.

The agent sees build failures too. The reason, the first errors and the
path of `build.log` go into its conversation as a message from the `build`
plugin. That message starts no turn when the agent is idle and is saved
with the session.

Ask the agent why the build failed and it can read the log and fix the
cause. `/reload` then tries again.

## Safe mode

When a plugin keeps rig from building or starting, `rig --safe` starts a
build of rig's default plugins alone. The agent says it is in safe mode.

- It ignores `[plugins]` in `settings.toml`, `off` included. The rest of
  the file, such as the model and sign-in, still applies.
- `--safe` counts only as the first word, before any option. So
  `rig --safe -r <id>` works, and a prompt or an option value that reads
  `--safe` stays the agent's.
- The safe build is kept in `RIG_HOME/bin/safe` with its own log,
  `RIG_HOME/safe-build.log`, so `build.log` keeps the failed build's
  output.

How often it runs cargo depends on where rig came from:

| Rig from | What `rig --safe` does |
| --- | --- |
| GitHub release installer (prebuilt agent) | Writes and reuses the prebuilt safe script without running cargo, since safe mode runs built-in defaults alone. |
| crates.io | The next `rig --safe` starts the safe build without running cargo, while the launcher is the same and the build still describes itself. |
| A checkout (`RIG_SOURCE`, or a launcher installed from one) | Every `rig --safe` runs cargo, which rebuilds only what changed in the checkout. |

### Getting back out

Fix the cause, for example with `/plugins`. Then either:

- `/reload` builds and starts your own plugins again. It rolls back to the
  safe build if that build crashes during startup, also when the reload
  restarts on a newly installed launcher.
- Quit and run `rig`. That first plain start rebuilds your plugins and
  tries the result once as a new build, even one that stopped during
  startup before.

## Faster builds

The agent's dependencies build once, optimized and with no debug info,
which keeps `RIG_HOME/target` smaller and links shorter.

The crates `/reload` rebuilds keep line tables, so their backtraces show
file and line. Those are rig's own crates from a checkout, plugins by path
or git, and the path dependencies of plugins by path.

### What cargo reads

cargo runs in `RIG_HOME/project` and keeps your environment, so
`RUSTC_WRAPPER`, `RUSTFLAGS` and most cargo variables apply to these
builds.

- Rig ignores `CARGO_TARGET_DIR`.
- The build target and target directory must stay unset, since rig starts
  the build it finds in `RIG_HOME/target/debug`.
- cargo also reads `RIG_HOME/.cargo/config.toml`, which applies to builds
  under `RIG_HOME` and nothing else.

For example, to cache compiled crates with
[sccache](https://github.com/mozilla/sccache) and link with
[mold](https://github.com/rui314/mold):

```toml
# RIG_HOME/.cargo/config.toml
[build]
rustc-wrapper = "sccache"

[target.x86_64-unknown-linux-gnu]
rustflags = ["-C", "link-arg=-fuse-ld=mold"]
```

- A `RUSTFLAGS` variable replaces the `rustflags` there.
- On x86_64 Linux Rust already links with `rust-lld`, so another linker
  gains less.
- A `[profile.dev]` table in that file overrides the generated one. Set
  `[profile.dev.package."*"] debug = "line-tables-only"` to get dependency
  backtraces back.

### Toolchain

A `rust-toolchain.toml` in `RIG_HOME` picks the toolchain for these builds,
unless `RUSTUP_TOOLCHAIN` is set. It must be at least rig's minimum Rust
version.

The Cranelift backend can compile debug builds faster, but it needs nightly
and is experimental. To try it:

1. Add the `rustc-codegen-cranelift-preview` component.
2. Set `[unstable] codegen-backend = true` and
   `[profile.dev] codegen-backend = "cranelift"` in the config file.

Changing the toolchain or the flags rebuilds everything once.

## Running from a checkout

The agent builds from rig's crates on crates.io, at the launcher's version,
or from the rig checkout the launcher was installed from.

To run the agent from a rig checkout instead of crates.io, install the
launcher from it or point `RIG_SOURCE` at it:

```bash
cd rig && cargo install --path . --root /some/dir
RIG_HOME=/some/dir/home RIG_SOURCE=$PWD /some/dir/bin/rig
```

A `RIG_SOURCE` that is not a rig checkout is refused, and `rig` starts no
agent until it is fixed.
