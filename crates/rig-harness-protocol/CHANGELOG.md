# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.48.0](https://github.com/0xPlaygrounds/rig/compare/v0.47.2...v0.48.0) - 2027-01-01

### Added

- *(rig-harness-protocol)* [**breaking**] subagents, the agent bar and watch are on by default ([#3992](https://github.com/0xPlaygrounds/rig/pull/3992)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-plugins, rig-basics)* [**breaking**] wait on any command, and show what runs outside the turn ([#3964](https://github.com/0xPlaygrounds/rig/pull/3964)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli, rig-basics)* update to main or to the newest candidate ([#3953](https://github.com/0xPlaygrounds/rig/pull/3953)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics)* /fast, an optional plugin for faster answers at a higher price ([#3938](https://github.com/0xPlaygrounds/rig/pull/3938)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] 33, an orchestrator you type to, talk to, or call through a fox on your desktop ([#3903](https://github.com/0xPlaygrounds/rig/pull/3903)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-desktop)* the computer tool on macOS ([#3896](https://github.com/0xPlaygrounds/rig/pull/3896)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-desktop)* [**breaking**] the user's own computer in an agent's hands ([#3894](https://github.com/0xPlaygrounds/rig/pull/3894)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* present the shared Rig screen in a native Bevy window ([#3872](https://github.com/0xPlaygrounds/rig/pull/3872)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-devlog)* add git-ref devlog plugin with out-of-band WIP commits ([#3606](https://github.com/0xPlaygrounds/rig/pull/3606)) (by [mateobelanger](https://github.com/mateobelanger))
- rig-db-sessions plugin, scoped destroy_async, and rig replay ([#3643](https://github.com/0xPlaygrounds/rig/pull/3643)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-harness-protocol)* say what a renamed plugin is called now ([#3976](https://github.com/0xPlaygrounds/rig/pull/3976)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol, rig-bridge)* update ForksPlugin description and cap Antigravity opening prompt bytes ([#3640](https://github.com/0xPlaygrounds/rig/pull/3640)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(session, cli, mcp, acp)* harden lock ownership, fail-closed persistence, and ACP lifecycle ([#3625](https://github.com/0xPlaygrounds/rig/pull/3625)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] one source for agents, their state and their actions ([#3944](https://github.com/0xPlaygrounds/rig/pull/3944)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] give errors a type to act on and keep their cause ([#3940](https://github.com/0xPlaygrounds/rig/pull/3940)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] rename rig-issues to rig-linear ([#3900](https://github.com/0xPlaygrounds/rig/pull/3900)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] rename rig-stores, rig-desktop and rig-workflow for what they hold ([#3897](https://github.com/0xPlaygrounds/rig/pull/3897)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] rig-virtual-desktop takes the place of rig-hidden-desktop-wayland ([#3893](https://github.com/0xPlaygrounds/rig/pull/3893)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove workflows, code-mode plugins, and legacy helpers (-15.5k lines) ([#3757](https://github.com/0xPlaygrounds/rig/pull/3757)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness, rig-cli, plugins)* functional simplification and stamp, legacy, reload, history, keys, and bridge fixes ([#3602](https://github.com/0xPlaygrounds/rig/pull/3602)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

## [0.48.0-rc.5](https://github.com/0xPlaygrounds/rig/compare/rig-harness-protocol-v0.48.0-rc.4...rig-harness-protocol-v0.48.0-rc.5) - 2026-12-30

### Fixed

- *(rig-harness-protocol)* say what a renamed plugin is called now ([#3976](https://github.com/0xPlaygrounds/rig/pull/3976)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.4](https://github.com/0xPlaygrounds/rig/compare/rig-harness-protocol-v0.48.0-rc.3...rig-harness-protocol-v0.48.0-rc.4) - 2026-12-30

### Added

- *(rig-plugins, rig-basics)* [**breaking**] wait on any command, and show what runs outside the turn ([#3964](https://github.com/0xPlaygrounds/rig/pull/3964)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli, rig-basics)* update to main or to the newest candidate ([#3953](https://github.com/0xPlaygrounds/rig/pull/3953)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics)* /fast, an optional plugin for faster answers at a higher price ([#3938](https://github.com/0xPlaygrounds/rig/pull/3938)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] 33, an orchestrator you type to, talk to, or call through a fox on your desktop ([#3903](https://github.com/0xPlaygrounds/rig/pull/3903)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3903
- *(rig-desktop)* the computer tool on macOS ([#3896](https://github.com/0xPlaygrounds/rig/pull/3896)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-desktop)* [**breaking**] the user's own computer in an agent's hands ([#3894](https://github.com/0xPlaygrounds/rig/pull/3894)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* present the shared Rig screen in a native Bevy window ([#3872](https://github.com/0xPlaygrounds/rig/pull/3872)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] one source for agents, their state and their actions ([#3944](https://github.com/0xPlaygrounds/rig/pull/3944)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3944
- [**breaking**] give errors a type to act on and keep their cause ([#3940](https://github.com/0xPlaygrounds/rig/pull/3940)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3940
- [**breaking**] rename rig-issues to rig-linear ([#3900](https://github.com/0xPlaygrounds/rig/pull/3900)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3900
- [**breaking**] rename rig-stores, rig-desktop and rig-workflow for what they hold ([#3897](https://github.com/0xPlaygrounds/rig/pull/3897)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3897
- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3890
- [**breaking**] rig-virtual-desktop takes the place of rig-hidden-desktop-wayland ([#3893](https://github.com/0xPlaygrounds/rig/pull/3893)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3893
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3887

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.3](https://github.com/0xPlaygrounds/rig/compare/rig-harness-protocol-v0.48.0-rc.2...rig-harness-protocol-v0.48.0-rc.3) - 2026-12-21

### Added

- *(rust-codemode)* [**breaking**] replace run_rust with persistent Cargo utilities ([#3747](https://github.com/0xPlaygrounds/rig/pull/3747)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* write, verify and reuse native Rust subagent workflows ([#3734](https://github.com/0xPlaygrounds/rig/pull/3734)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* show passive team activity and add native review workflows ([#3732](https://github.com/0xPlaygrounds/rig/pull/3732)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] remove workflows, code-mode plugins, and legacy helpers (-15.5k lines) ([#3757](https://github.com/0xPlaygrounds/rig/pull/3757)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3757
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3737
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3731

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.2](https://github.com/0xPlaygrounds/rig/compare/rig-harness-protocol-v0.47.1...rig-harness-protocol-v0.47.2) - 2026-12-02

### Added

- *(rig-linear)* mirror a run into a Linear agent session (redaction always on) ([#3474](https://github.com/0xPlaygrounds/rig/pull/3474)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-harness-protocol-v0.47.0...rig-harness-protocol-v0.47.1) - 2026-11-24

### Added

- *(rig-watch)* rig-watch, an optional plugin that wakes the agent when a file it waits on changes ([#3462](https://github.com/0xPlaygrounds/rig/pull/3462)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* other coding agents' CLIs as model providers ([#3445](https://github.com/0xPlaygrounds/rig/pull/3445)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* add StickyPromptPlugin to pin off-screen user messages over top row ([#3451](https://github.com/0xPlaygrounds/rig/pull/3451)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-bridge)* rename Copilot CLI bridge vendor to copilot-cli to avoid built-in copilot catalog collision ([#3459](https://github.com/0xPlaygrounds/rig/pull/3459)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- remove the rig-claude-cloak plugin ([#3452](https://github.com/0xPlaygrounds/rig/pull/3452)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3452

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-harness-protocol-v0.46.0...rig-harness-protocol-v0.47.0) - 2026-11-20

### Added

- *(rig-basics, rig-tui, rig-harness, rig-harness-protocol, rig-cli, rig-steel, rig-ecs)* [**breaking**] plugin tree, forks off by default, one first-model rule, and release fixes ([#3425](https://github.com/0xPlaygrounds/rig/pull/3425)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics)* [**breaking**] /update is its own plugin, apart from /reload ([#3406](https://github.com/0xPlaygrounds/rig/pull/3406)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol, rig-cli, rig-basics)* [**breaking**] plugins say what they add and what they work only with ([#3405](https://github.com/0xPlaygrounds/rig/pull/3405)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol, rig-cli, rig-basics)* [**breaking**] plugin tree areas and branch switches in [plugins] off ([#3404](https://github.com/0xPlaygrounds/rig/pull/3404)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* rig plugin add and remove write [[plugins.extra]] ([#3398](https://github.com/0xPlaygrounds/rig/pull/3398)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* draw tool output whole by default ([#3395](https://github.com/0xPlaygrounds/rig/pull/3395)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-tui, rig-harness)* [**breaking**] /plugins ticks with Enter and asks to reload now or later on Esc ([#3382](https://github.com/0xPlaygrounds/rig/pull/3382)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* [**breaking**] fs::replace creates a new file private; drop replace_private ([#3370](https://github.com/0xPlaygrounds/rig/pull/3370)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-agent)* [login] app_name names the app on the ChatGPT sign-in pages; document live tool items after a sibling fails ([#3317](https://github.com/0xPlaygrounds/rig/pull/3317)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* warn once per start of a 0.46 home's plugins.toml and defaults.json ([#3239](https://github.com/0xPlaygrounds/rig/pull/3239)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* [**breaking**] rig update reinstalls rig and /update restarts the session on it ([#3224](https://github.com/0xPlaygrounds/rig/pull/3224)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(fold)* [**breaking**] rig-fold, an optional plugin that folds finished tool calls in the terminal view ([#3223](https://github.com/0xPlaygrounds/rig/pull/3223)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools,basics)* [**breaking**] remove the unused move tool and the checkpoint plugin ([#3048](https://github.com/0xPlaygrounds/rig/pull/3048)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness,cli,mcp-client)* [**breaking**] one settings file, plugins from the home list, full trust in projects, and the launcher in its own crate ([#3005](https://github.com/0xPlaygrounds/rig/pull/3005)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(usage,helpers,budget)* [**breaking**] one agent tree's spend is counted, and an opt-in budget holds ([#2994](https://github.com/0xPlaygrounds/rig/pull/2994)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-tui, rig-cli, rig-basics, rig-harness-protocol)* a pasted /plugins filter, the upgrade warning, the Bevy refusal and /compact's notice tell the truth ([#3438](https://github.com/0xPlaygrounds/rig/pull/3438)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-basics, rig-harness, rig-harness-protocol, rig-cli, rig-tui)* [**breaking**] right wording for missing keys, /plugins branches and plugin refusals ([#3432](https://github.com/0xPlaygrounds/rig/pull/3432)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-cli, rig-harness-protocol)* /reload's notice carries the cause rig build explains ([#3429](https://github.com/0xPlaygrounds/rig/pull/3429)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- launcher, tools, plugin and memory bugs from the idiom audit (F5) ([#3365](https://github.com/0xPlaygrounds/rig/pull/3365)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3365
- *(rig-harness-protocol)* a settings edit is synced before it replaces the file ([#3278](https://github.com/0xPlaygrounds/rig/pull/3278)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* move a process-group list a reload cannot read aside instead of writing over it ([#3263](https://github.com/0xPlaygrounds/rig/pull/3263)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* [**breaking**] hold one build from describe to spawn and roll back per session ([#3266](https://github.com/0xPlaygrounds/rig/pull/3266)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* say the command line that runs a launcher word given after options ([#3259](https://github.com/0xPlaygrounds/rig/pull/3259)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* keep each launcher warning whole when it holds a line break ([#3258](https://github.com/0xPlaygrounds/rig/pull/3258)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* `rig plugin check --build` refuses settings a start would refuse ([#3253](https://github.com/0xPlaygrounds/rig/pull/3253)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* the version names its commit, the lock follows the checkout, and a source mismatch is refused ([#3221](https://github.com/0xPlaygrounds/rig/pull/3221)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* settings edits write through a dangling settings.toml symlink instead of replacing it ([#3225](https://github.com/0xPlaygrounds/rig/pull/3225)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* an existing private file's staged copy is never readable by others ([#3166](https://github.com/0xPlaygrounds/rig/pull/3166)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* keep prompt history and run logs private to the user ([#3164](https://github.com/0xPlaygrounds/rig/pull/3164)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* never discard a session whose agent logs hold a conversation ([#3143](https://github.com/0xPlaygrounds/rig/pull/3143)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* create session directories private to the user ([#3137](https://github.com/0xPlaygrounds/rig/pull/3137)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* rig -p refuses a plugin that does not compile, and plugin disable takes out an unknown plugin ([#3094](https://github.com/0xPlaygrounds/rig/pull/3094)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cli)* an unknown plugin in settings refuses the start instead of running the previous build ([#3057](https://github.com/0xPlaygrounds/rig/pull/3057)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] every limit on asked work is a settings.toml key with a sensible default, and rig says what it changes ([#2995](https://github.com/0xPlaygrounds/rig/pull/2995)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2995
- *(io)* [**breaking**] input and output are bounded; a stop is never blocked by output ([#2974](https://github.com/0xPlaygrounds/rig/pull/2974)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* [**breaking**] every child process has one owner, enforced by a lint ([#2970](https://github.com/0xPlaygrounds/rig/pull/2970)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(session)* [**breaking**] resume draws what live drew; an empty session is not kept ([#2964](https://github.com/0xPlaygrounds/rig/pull/2964)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(ecs)* [**breaking**] a stopped turn keeps what streamed, and a stop is never an error ([#2966](https://github.com/0xPlaygrounds/rig/pull/2966)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] one copy of each duplicated rule in rig-tools, the launcher, MCP and the Claude plugin ([#3346](https://github.com/0xPlaygrounds/rig/pull/3346)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3346
- *(rig-core, rig-basics)* the caller supplies the ChatGPT sign-in's browser opener ([#3294](https://github.com/0xPlaygrounds/rig/pull/3294)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* [**breaking**] file errors name the path and step; only NotFound is absent ([#3275](https://github.com/0xPlaygrounds/rig/pull/3275)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* [**breaking**] one AgentEnd record says how the agent ended ([#3274](https://github.com/0xPlaygrounds/rig/pull/3274)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* [**breaking**] one Launch type builds every child the launcher starts ([#3271](https://github.com/0xPlaygrounds/rig/pull/3271)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- fix stale claims and commands in the library READMEs ([#3219](https://github.com/0xPlaygrounds/rig/pull/3219)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3219
- [**breaking**] remove duplicated tests, dead code and doc bloat across the workspace ([#3202](https://github.com/0xPlaygrounds/rig/pull/3202)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3202
- *(deps)* update rmcp, bevy, base64, signal-hook, testcontainers, surrealdb, similar, sha2 and syn ([#3089](https://github.com/0xPlaygrounds/rig/pull/3089)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.46.0](https://github.com/0xPlaygrounds/rig/compare/v0.45.0...v0.46.0) - 2026-10-31

### Added

- *(acp)* rig acp, an ACP v1 front with a rig process per session, on rig-mcp-client ([#2948](https://github.com/0xPlaygrounds/rig/pull/2948)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(agent)* [**breaking**] headless runs hear SIGTERM in any setup, stop when nobody reads, and leave no tool processes behind ([#2942](https://github.com/0xPlaygrounds/rig/pull/2942)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui, harness)* one Ctrl+D quits; a session with no messages isn't saved ([#2909](https://github.com/0xPlaygrounds/rig/pull/2909)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.45.0](https://github.com/0xPlaygrounds/rig/compare/rig-harness-protocol-v0.44.0...rig-harness-protocol-v0.45.0) - 2026-10-19

### Added

- *(rig-basics)* [**breaking**] rig over its pipes: --json, -p as the same front, and the helper tool ([#2854](https://github.com/0xPlaygrounds/rig/pull/2854)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] beat Pi, part 2: deletions, forks are agents, one recovery path, Esc stops subagents ([#2841](https://github.com/0xPlaygrounds/rig/pull/2841)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- [**breaking**] everything the pre-0.45 API review found ([#2848](https://github.com/0xPlaygrounds/rig/pull/2848)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2848

### Other

- *(harness)* [**breaking**] beat Pi, part 5: a smaller core, more plugins, fewer crates ([#2844](https://github.com/0xPlaygrounds/rig/pull/2844)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
