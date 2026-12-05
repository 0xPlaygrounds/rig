---
name: writing-rig-plugins
description: Write, change or debug a plugin for the rig coding agent, a Bevy plugin crate built into it. Use when asked to add a slash command, tool, panel or other behaviour to rig, or when working on a crate in RIG_HOME/plugins.
---

# Writing rig plugins

Packaged from the skill the `rig` launcher writes under a home when it sets up
plugins. Prefer the live guide in the checkout you are building against.

1. Read the plugin guide first: `PLUGINS.md` of the `rig-harness` crate the
   agent is built from, which `RIG_HOME/project/Cargo.toml` names. For
   `rig-harness = { path = "<dir>" }` it is `<dir>/PLUGINS.md`; for a version
   from crates.io (`version = "=<version>"`) it is
   `https://docs.rs/rig-harness/<version>/rig_harness/plugin_guide/`. It
   explains the basics and links a working example of each extension point.
2. `rig plugin new <name>` makes a plugin crate in `RIG_HOME/plugins/<name>`,
   with a working, commented slash command, and adds it to
   `[[plugins.extra]]` in `RIG_HOME/settings.toml`.
3. Copy from working plugins in `corpus/` of that rig checkout (next to its
   `crates/`), or `https://github.com/0xPlaygrounds/rig/tree/v<version>/corpus`
   for a crates.io version: one plugin per module, `src/<plugin>.rs`, with its
   tests in `src/<plugin>/tests.rs`.
4. `rig plugin check --build` builds the agent with the plugin, names
   systems that use the same data in no order, and fails on settings a
   start would refuse. `/reload` in the agent, or
   the next start, runs the new build. `rig plugin list` shows every plugin.

A plugin is `Plugin + Default` on `rig-harness`. Load dependencies with
`rig_harness::load::<P>` so `/plugins` can see them. Turn crates or areas off
with `[plugins] off` in `settings.toml`. Do not confuse these Bevy agent
plugins with the agent-skills marketplace under `.agents/plugins/` at the
repo root.
