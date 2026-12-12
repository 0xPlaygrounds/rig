# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.1](https://github.com/0xPlaygrounds/rig/compare/rig-cli-v0.47.2...rig-cli-v0.48.0-rc.1) - 2026-12-12

### Added

- rig-db-sessions plugin, scoped destroy_async, and rig replay ([#3643](https://github.com/0xPlaygrounds/rig/pull/3643)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3643
- *(rig-rust-codemode)* add sandboxed Rust code mode plugin ([#3639](https://github.com/0xPlaygrounds/rig/pull/3639)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-harness, rig-js)* move WASM-clean Harness into rig-ecs, feature-gate rig-harness, and add browser JS code mode ([#3638](https://github.com/0xPlaygrounds/rig/pull/3638)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- typed provider failure classification end to end ([#3632](https://github.com/0xPlaygrounds/rig/pull/3632)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3632

### Fixed

- *(session, cli, mcp, acp)* harden lock ownership, fail-closed persistence, and ACP lifecycle ([#3625](https://github.com/0xPlaygrounds/rig/pull/3625)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics)* a --json run whose stdin ended at once still says why it cannot start ([#3571](https://github.com/0xPlaygrounds/rig/pull/3571)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- release v0.48.0-rc.1 ([#3710](https://github.com/0xPlaygrounds/rig/pull/3710)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3710
- *(rig-ecs, rig-harness)* [**breaking**] rename Harness to AgentCaller, move commands to rig-ecs, drop native feature ([#3650](https://github.com/0xPlaygrounds/rig/pull/3650)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* build safe mode in its own project directory ([#3622](https://github.com/0xPlaygrounds/rig/pull/3622)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(xtask, plugins, rig-cli)* functional simplification and watch, linear, describe, promote, and xtask fixes ([#3610](https://github.com/0xPlaygrounds/rig/pull/3610)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(providers, net, harness, cli)* functional simplification and bedrock, reqwest, webrtc, and RunStart fixes ([#3604](https://github.com/0xPlaygrounds/rig/pull/3604)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness, rig-cli, plugins)* functional simplification and stamp, legacy, reload, history, keys, and bridge fixes ([#3602](https://github.com/0xPlaygrounds/rig/pull/3602)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- corrections to the agent guide and help-agents from an audit against the code ([#3576](https://github.com/0xPlaygrounds/rig/pull/3576)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3576
- *(rig-cli)* correct help-agents on stop, recalled messages and stopped-call usage ([#3568](https://github.com/0xPlaygrounds/rig/pull/3568)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.2](https://github.com/0xPlaygrounds/rig/compare/rig-cli-v0.47.1...rig-cli-v0.47.2) - 2026-12-02

### Fixed

- *(rig-cli)* keep no-op agent builds quiet ([#3476](https://github.com/0xPlaygrounds/rig/pull/3476)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-cli-v0.47.0...rig-cli-v0.47.1) - 2026-11-24

### Other

- remove the rig-claude-cloak plugin ([#3452](https://github.com/0xPlaygrounds/rig/pull/3452)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3452

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-cli-v0.46.0...rig-cli-v0.47.0) - 2026-11-20

### Added

- *(rig-basics, rig-tui, rig-harness, rig-harness-protocol, rig-cli, rig-steel, rig-ecs)* [**breaking**] plugin tree, forks off by default, one first-model rule, and release fixes ([#3425](https://github.com/0xPlaygrounds/rig/pull/3425)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol, rig-cli, rig-basics)* [**breaking**] plugins say what they add and what they work only with ([#3405](https://github.com/0xPlaygrounds/rig/pull/3405)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol, rig-cli, rig-basics)* [**breaking**] plugin tree areas and branch switches in [plugins] off ([#3404](https://github.com/0xPlaygrounds/rig/pull/3404)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* rig plugin add and remove write [[plugins.extra]] ([#3398](https://github.com/0xPlaygrounds/rig/pull/3398)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-tui, rig-harness)* [**breaking**] /plugins ticks with Enter and asks to reload now or later on Esc ([#3382](https://github.com/0xPlaygrounds/rig/pull/3382)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* rig --safe runs a cached build of rig's default plugins ([#3376](https://github.com/0xPlaygrounds/rig/pull/3376)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* shorten the warning for a 0.46 home's plugins.toml and defaults.json ([#3245](https://github.com/0xPlaygrounds/rig/pull/3245)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* warn once per start of a 0.46 home's plugins.toml and defaults.json ([#3239](https://github.com/0xPlaygrounds/rig/pull/3239)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* [**breaking**] rig update reinstalls rig and /update restarts the session on it ([#3224](https://github.com/0xPlaygrounds/rig/pull/3224)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* rig plugin list groups rig's plugins and yours; a new home gets a writing-rig-plugins skill ([#3218](https://github.com/0xPlaygrounds/rig/pull/3218)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness,cli,mcp-client)* [**breaking**] one settings file, plugins from the home list, full trust in projects, and the launcher in its own crate ([#3005](https://github.com/0xPlaygrounds/rig/pull/3005)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-tui, rig-cli, rig-basics, rig-harness-protocol)* a pasted /plugins filter, the upgrade warning, the Bevy refusal and /compact's notice tell the truth ([#3438](https://github.com/0xPlaygrounds/rig/pull/3438)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-basics, rig-harness, rig-harness-protocol, rig-cli, rig-tui)* [**breaking**] right wording for missing keys, /plugins branches and plugin refusals ([#3432](https://github.com/0xPlaygrounds/rig/pull/3432)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* a plugin on another Bevy gets the advice before anything compiles ([#3431](https://github.com/0xPlaygrounds/rig/pull/3431)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-cli, rig-harness-protocol)* /reload's notice carries the cause rig build explains ([#3429](https://github.com/0xPlaygrounds/rig/pull/3429)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli, rig)* [**breaking**] the rig package alone owns the `rig` binary, and `rig update` installs it ([#3389](https://github.com/0xPlaygrounds/rig/pull/3389)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig)* the rig crate installs the rig launcher again ([#3385](https://github.com/0xPlaygrounds/rig/pull/3385)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- launcher, tools, plugin and memory bugs from the idiom audit (F5) ([#3365](https://github.com/0xPlaygrounds/rig/pull/3365)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3365
- minor bugs before the release: background jobs ended silently, refused lines after Ctrl+C, path prompts, @file notes to the model, Bevy-pin error ([#3332](https://github.com/0xPlaygrounds/rig/pull/3332)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3332
- release blockers from the v0.46.0 upgrade test: /mcp approve recall, /fork context, Bevy pins, 0.46 home warnings, restore notice ([#3330](https://github.com/0xPlaygrounds/rig/pull/3330)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3330
- *(rig-cli)* a staged file that is not a program is passed over on macOS too ([#3307](https://github.com/0xPlaygrounds/rig/pull/3307)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* a staged build that cannot be started gives way to the previous build ([#3297](https://github.com/0xPlaygrounds/rig/pull/3297)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* a signal at a secret prompt puts the terminal back before the launcher ends ([#3281](https://github.com/0xPlaygrounds/rig/pull/3281)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* [**breaking**] hold one build from describe to spawn and roll back per session ([#3266](https://github.com/0xPlaygrounds/rig/pull/3266)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* install rig from crates.io with --locked ([#3267](https://github.com/0xPlaygrounds/rig/pull/3267)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* bound the describe wait including its stderr ([#3262](https://github.com/0xPlaygrounds/rig/pull/3262)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* keep exported secrets out of rig update's cargo install and rebuild ([#3265](https://github.com/0xPlaygrounds/rig/pull/3265)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* run rig update's cargo install away from the directory rig started in ([#3260](https://github.com/0xPlaygrounds/rig/pull/3260)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* say the command line that runs a launcher word given after options ([#3259](https://github.com/0xPlaygrounds/rig/pull/3259)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* write the writing-rig-plugins skill once, when rig sets up a new home ([#3247](https://github.com/0xPlaygrounds/rig/pull/3247)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* pass the home and RIG_SOURCE on absolute to processes started elsewhere ([#3254](https://github.com/0xPlaygrounds/rig/pull/3254)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* keep each launcher warning whole when it holds a line break ([#3258](https://github.com/0xPlaygrounds/rig/pull/3258)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* `rig plugin check --build` refuses settings a start would refuse ([#3253](https://github.com/0xPlaygrounds/rig/pull/3253)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* keep the session when the new launcher's agent refuses a /resume ([#3250](https://github.com/0xPlaygrounds/rig/pull/3250)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* the version names its commit, the lock follows the checkout, and a source mismatch is refused ([#3221](https://github.com/0xPlaygrounds/rig/pull/3221)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* plugin check says why a plugin's Cargo.toml can't be read ([#3214](https://github.com/0xPlaygrounds/rig/pull/3214)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* keep prompt history and run logs private to the user ([#3164](https://github.com/0xPlaygrounds/rig/pull/3164)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* never discard a session whose agent logs hold a conversation ([#3143](https://github.com/0xPlaygrounds/rig/pull/3143)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* a Ctrl-C'd trial build is not rejected, and running the previous build instead of a rejected one is said ([#3139](https://github.com/0xPlaygrounds/rig/pull/3139)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* the wheel scrolls the transcript and a drag copies the text under it ([#3104](https://github.com/0xPlaygrounds/rig/pull/3104)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* rig -p refuses a plugin that does not compile, and plugin disable takes out an unknown plugin ([#3094](https://github.com/0xPlaygrounds/rig/pull/3094)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* an unknown plugin in settings refuses the start instead of running the previous build ([#3057](https://github.com/0xPlaygrounds/rig/pull/3057)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(rig-harness, rig-ecs, rig-tui)* a short, generic plugin guide that points at examples ([#3401](https://github.com/0xPlaygrounds/rig/pull/3401)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* build agent dependencies without debug info, and document faster builds ([#3372](https://github.com/0xPlaygrounds/rig/pull/3372)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- minimal root README ([#3371](https://github.com/0xPlaygrounds/rig/pull/3371)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3371
- *(rig-ecs, rig-harness, rig-basics, rig-tools, rig-cli)* [**breaking**] one copy of each kernel and harness rule, and the shell's forwarding wrapper goes ([#3369](https://github.com/0xPlaygrounds/rig/pull/3369)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one copy of each duplicated rule in rig-tools, the launcher, MCP and the Claude plugin ([#3346](https://github.com/0xPlaygrounds/rig/pull/3346)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3346
- *(rig-harness-protocol)* [**breaking**] file errors name the path and step; only NotFound is absent ([#3275](https://github.com/0xPlaygrounds/rig/pull/3275)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* launch decides each step from what the agent left; a guard restores the screen ([#3276](https://github.com/0xPlaygrounds/rig/pull/3276)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* [**breaking**] one AgentEnd record says how the agent ended ([#3274](https://github.com/0xPlaygrounds/rig/pull/3274)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* [**breaking**] one Launch type builds every child the launcher starts ([#3271](https://github.com/0xPlaygrounds/rig/pull/3271)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig)* an install line that works, a quick start, how to update, and what is per home ([#3217](https://github.com/0xPlaygrounds/rig/pull/3217)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove duplicated tests, dead code and doc bloat across the workspace ([#3202](https://github.com/0xPlaygrounds/rig/pull/3202)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3202
- *(rig-cli)* help-agents says a settings.toml the launcher can't read exits 1 ([#3134](https://github.com/0xPlaygrounds/rig/pull/3134)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
