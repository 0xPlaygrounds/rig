---
name: writing-rig-plugins
description: Write or debug the Rust crate of a Rig plugin by hand, such as adding a slash command, panel or tool.
---

# Writing rig plugins

Rig wrote this file when it set up this home, and never writes it again:
change it or delete it as you like.

1. Read the plugin guide first: `PLUGINS.md` of the `rig-harness` crate the
   agent is built from, which `RIG_HOME/project/Cargo.toml` names. For
   `rig-harness = { path = "<dir>" }` it is `<dir>/PLUGINS.md`; for a version
   from crates.io (`version = "=<version>"`) it is
   `https://docs.rs/rig-harness/<version>/rig_harness/plugin_guide/`. It
   explains the basics and links a working example of each extension point.
2. `rig plugin new <name>` makes a plugin crate in `RIG_HOME/plugins/<name>`,
   with a working, commented slash command, and adds it to
   `[[plugins.extra]]` in `RIG_HOME/settings.toml`.
3. Copy from the small plugins in `examples/plugins/` of that rig checkout
   (next to its `crates/`), or
   `https://github.com/0xPlaygrounds/rig/tree/v<version>/examples/plugins` for a
   crates.io version: one plugin per module, `src/<plugin>.rs`, with its tests
   in `src/<plugin>/tests.rs`. Rig's own plugins, in `plugins/` beside it, use
   the same API and are larger.
4. `rig plugin check --build` builds the agent with the plugin, names
   systems that use the same data in no order, and fails on settings a
   start would refuse. `/reload` in the agent, or
   the next start, runs the new build. `rig plugin list` shows every plugin.
