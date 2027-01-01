# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.48.0](https://github.com/0xPlaygrounds/rig/compare/v0.47.2...v0.48.0) - 2027-01-01

### Added

- *(rig-ecs)* [**breaking**] a message can wait for the running calls and still join the turn ([#3955](https://github.com/0xPlaygrounds/rig/pull/3955)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] 33, an orchestrator you type to, talk to, or call through a fox on your desktop ([#3903](https://github.com/0xPlaygrounds/rig/pull/3903)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* the window ships JetBrains Mono ([#3886](https://github.com/0xPlaygrounds/rig/pull/3886)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* find slash commands by their help text ([#3882](https://github.com/0xPlaygrounds/rig/pull/3882)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* present the shared Rig screen in a native Bevy window ([#3872](https://github.com/0xPlaygrounds/rig/pull/3872)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- integrate agent multiplexing, background tools and remote workspaces ([#3778](https://github.com/0xPlaygrounds/rig/pull/3778)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* highlight structured command output across Cargo and shell ([#3748](https://github.com/0xPlaygrounds/rig/pull/3748)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* plugins can append keys to the hints row ([#3525](https://github.com/0xPlaygrounds/rig/pull/3525)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-memory, rig-tui)* /tree branch navigation, labels, LCA branch summarization, and /fork session extraction ([#3635](https://github.com/0xPlaygrounds/rig/pull/3635)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- typed provider failure classification end to end ([#3632](https://github.com/0xPlaygrounds/rig/pull/3632)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* add multi-click and unit-wise text selection ([#3631](https://github.com/0xPlaygrounds/rig/pull/3631)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-ecs)* [**breaking**] a call settles once, also across a restart ([#3972](https://github.com/0xPlaygrounds/rig/pull/3972)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* keep the sticky prompt visible across compaction ([#3877](https://github.com/0xPlaygrounds/rig/pull/3877)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] preserve tool images, session continuity and atomic saves without leaking diagnostics ([#3791](https://github.com/0xPlaygrounds/rig/pull/3791)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* enforce completion, scroll, pane layout, picker, and editor invariants ([#3623](https://github.com/0xPlaygrounds/rig/pull/3623)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-tui)* a first start with no model names /login, and a refused command promises no model that is not connected ([#3575](https://github.com/0xPlaygrounds/rig/pull/3575)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(rig-ecs, rig-basics)* [**breaking**] a message never waits, and only its gates let it through ([#3970](https://github.com/0xPlaygrounds/rig/pull/3970)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one source for agents, their state and their actions ([#3944](https://github.com/0xPlaygrounds/rig/pull/3944)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one window setup, one system prompt, and no script language in rig-voice ([#3941](https://github.com/0xPlaygrounds/rig/pull/3941)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove duplicated code and redundant public API ([#3934](https://github.com/0xPlaygrounds/rig/pull/3934)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- deduplicate test harnesses across rig-ecs, rig-basics, rig-tui, rig-core providers, rig-cli, rig-linear, and rig-bridge (-8.8k lines) ([#3756](https://github.com/0xPlaygrounds/rig/pull/3756)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-harness)* [**breaking**] rename Harness to AgentCaller, move commands to rig-ecs, drop native feature ([#3650](https://github.com/0xPlaygrounds/rig/pull/3650)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs)* add AppPluginExt::ensure_plugin and clarify Conversation vs Session docs ([#3633](https://github.com/0xPlaygrounds/rig/pull/3633)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui, rig-basics)* simplify state machines and fix completion, title, picker, selection, budget, helper, and model bugs ([#3605](https://github.com/0xPlaygrounds/rig/pull/3605)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness, rig-cli, plugins)* functional simplification and stamp, legacy, reload, history, keys, and bridge fixes ([#3602](https://github.com/0xPlaygrounds/rig/pull/3602)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

## [0.48.0-rc.4](https://github.com/0xPlaygrounds/rig/compare/rig-tui-v0.48.0-rc.3...rig-tui-v0.48.0-rc.4) - 2026-12-30

### Added

- *(rig-ecs)* [**breaking**] a message can wait for the running calls and still join the turn ([#3955](https://github.com/0xPlaygrounds/rig/pull/3955)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] 33, an orchestrator you type to, talk to, or call through a fox on your desktop ([#3903](https://github.com/0xPlaygrounds/rig/pull/3903)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3903
- *(rig-tui)* the window ships JetBrains Mono ([#3886](https://github.com/0xPlaygrounds/rig/pull/3886)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* find slash commands by their help text ([#3882](https://github.com/0xPlaygrounds/rig/pull/3882)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* present the shared Rig screen in a native Bevy window ([#3872](https://github.com/0xPlaygrounds/rig/pull/3872)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-ecs)* [**breaking**] a call settles once, also across a restart ([#3972](https://github.com/0xPlaygrounds/rig/pull/3972)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* keep the sticky prompt visible across compaction ([#3877](https://github.com/0xPlaygrounds/rig/pull/3877)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] preserve tool images, session continuity and atomic saves without leaking diagnostics ([#3791](https://github.com/0xPlaygrounds/rig/pull/3791)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3791

### Other

- *(rig-ecs, rig-basics)* [**breaking**] a message never waits, and only its gates let it through ([#3970](https://github.com/0xPlaygrounds/rig/pull/3970)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one source for agents, their state and their actions ([#3944](https://github.com/0xPlaygrounds/rig/pull/3944)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3944
- [**breaking**] one window setup, one system prompt, and no script language in rig-voice ([#3941](https://github.com/0xPlaygrounds/rig/pull/3941)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3941
- [**breaking**] remove duplicated code and redundant public API ([#3934](https://github.com/0xPlaygrounds/rig/pull/3934)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3934
- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3890
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3887
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3856

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.3](https://github.com/0xPlaygrounds/rig/compare/rig-tui-v0.48.0-rc.2...rig-tui-v0.48.0-rc.3) - 2026-12-21

### Added

- integrate agent multiplexing, background tools and remote workspaces ([#3778](https://github.com/0xPlaygrounds/rig/pull/3778)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3778
- *(tui)* highlight structured command output across Cargo and shell ([#3748](https://github.com/0xPlaygrounds/rig/pull/3748)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* show passive team activity and add native review workflows ([#3732](https://github.com/0xPlaygrounds/rig/pull/3732)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- deduplicate test harnesses across rig-ecs, rig-basics, rig-tui, rig-core providers, rig-cli, rig-linear, and rig-bridge (-8.8k lines) ([#3756](https://github.com/0xPlaygrounds/rig/pull/3756)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3756
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3739
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3737
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3731
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3727

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-tui-v0.47.0...rig-tui-v0.47.1) - 2026-11-24

### Added

- *(rig-tui)* add StickyPromptPlugin to pin off-screen user messages over top row ([#3451](https://github.com/0xPlaygrounds/rig/pull/3451)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* recall waiting inbox message on Up when input is empty ([#3449](https://github.com/0xPlaygrounds/rig/pull/3449)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* scroll half a page on PageUp and PageDown ([#3446](https://github.com/0xPlaygrounds/rig/pull/3446)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-tui-v0.46.0...rig-tui-v0.47.0) - 2026-11-20

### Added

- *(rig-basics, rig-tui, rig-harness, rig-harness-protocol, rig-cli, rig-steel, rig-ecs)* [**breaking**] plugin tree, forks off by default, one first-model rule, and release fixes ([#3425](https://github.com/0xPlaygrounds/rig/pull/3425)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs)* [**breaking**] spawn_root takes the agent's bundle, so Add<Agent> observers see it ([#3399](https://github.com/0xPlaygrounds/rig/pull/3399)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-tui, rig-harness)* [**breaking**] /plugins ticks with Enter and asks to reload now or later on Esc ([#3382](https://github.com/0xPlaygrounds/rig/pull/3382)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs)* [**breaking**] the kernel owns the last save and the persistence barrier ([#3268](https://github.com/0xPlaygrounds/rig/pull/3268)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(fold)* [**breaking**] rig-fold, an optional plugin that folds finished tool calls in the terminal view ([#3223](https://github.com/0xPlaygrounds/rig/pull/3223)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(print)* [**breaking**] rig -p draws and word-wraps its answer on a terminal ([#3226](https://github.com/0xPlaygrounds/rig/pull/3226)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-tui, rig-cli, rig-basics, rig-harness-protocol)* a pasted /plugins filter, the upgrade warning, the Bevy refusal and /compact's notice tell the truth ([#3438](https://github.com/0xPlaygrounds/rig/pull/3438)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-basics, rig-harness, rig-harness-protocol, rig-cli, rig-tui)* [**breaking**] right wording for missing keys, /plugins branches and plugin refusals ([#3432](https://github.com/0xPlaygrounds/rig/pull/3432)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui, rig-fold)* a refused key binding is shown once in the terminal view ([#3397](https://github.com/0xPlaygrounds/rig/pull/3397)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core, rig-markdown, rig-tui, rig-steel)* tabs, token labels, private-use text and cut UTF-8 display correctly ([#3394](https://github.com/0xPlaygrounds/rig/pull/3394)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-tui)* report a thread that fails to start instead of panicking ([#3387](https://github.com/0xPlaygrounds/rig/pull/3387)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools, rig-tui)* paste JPEG and WebP images, and drops of several or percent-encoded image files ([#3383](https://github.com/0xPlaygrounds/rig/pull/3383)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools, rig-tui)* Ctrl+V says why it failed and pastes text, a drag says Copied ([#3378](https://github.com/0xPlaygrounds/rig/pull/3378)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* Enter after a paste sends it ([#3373](https://github.com/0xPlaygrounds/rig/pull/3373)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-harness, rig-basics, rig-memory, rig-tui)* [**breaking**] twelve kernel, harness and plugin bugs ([#3361](https://github.com/0xPlaygrounds/rig/pull/3361)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- minor bugs before the release: background jobs ended silently, refused lines after Ctrl+C, path prompts, @file notes to the model, Bevy-pin error ([#3332](https://github.com/0xPlaygrounds/rig/pull/3332)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3332
- *(tui)* wrap the input at spaces, end a cut key-hint row in …, hang read and /help rows under their text ([#3231](https://github.com/0xPlaygrounds/rig/pull/3231)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* the wheel scrolls the transcript and a drag copies the text under it ([#3104](https://github.com/0xPlaygrounds/rig/pull/3104)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui,tools)* the status line stays while typing, and a failed pipe read is told ([#2998](https://github.com/0xPlaygrounds/rig/pull/2998)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] every limit on asked work is a settings.toml key with a sensible default, and rig says what it changes ([#2995](https://github.com/0xPlaygrounds/rig/pull/2995)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2995
- *(ecs)* [**breaking**] one spawn path for agents, with no depth limit, and requests owned by what made them ([#2991](https://github.com/0xPlaygrounds/rig/pull/2991)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(ecs)* [**breaking**] a call is known by its reply and place; every stop goes through one owner ([#2985](https://github.com/0xPlaygrounds/rig/pull/2985)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(models)* [**breaking**] only an explicit choice becomes the default; /model offers only models that answer ([#2973](https://github.com/0xPlaygrounds/rig/pull/2973)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* [**breaking**] every child process has one owner, enforced by a lint ([#2970](https://github.com/0xPlaygrounds/rig/pull/2970)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] one run contract for every front; unknown input is refused out loud ([#2972](https://github.com/0xPlaygrounds/rig/pull/2972)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* [**breaking**] an @ reference attaches exactly the file that was picked ([#2962](https://github.com/0xPlaygrounds/rig/pull/2962)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(session)* [**breaking**] resume draws what live drew; an empty session is not kept ([#2964](https://github.com/0xPlaygrounds/rig/pull/2964)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] one current agent per session; a fork says what it copies ([#2967](https://github.com/0xPlaygrounds/rig/pull/2967)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* [**breaking**] tool results show what they found ([#2965](https://github.com/0xPlaygrounds/rig/pull/2965)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(ecs)* [**breaking**] a stopped turn keeps what streamed, and a stop is never an error ([#2966](https://github.com/0xPlaygrounds/rig/pull/2966)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(rig-harness, rig-ecs, rig-tui)* a short, generic plugin guide that points at examples ([#3401](https://github.com/0xPlaygrounds/rig/pull/3401)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui, rig-basics, rig-core)* [**breaking**] less TUI and rig-basics surface, and one tool-result accessor ([#3366](https://github.com/0xPlaygrounds/rig/pull/3366)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] callers use the existing helpers (R8) ([#3362](https://github.com/0xPlaygrounds/rig/pull/3362)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3362
- *(rig-ecs, rig-harness, rig-basics, rig-tools, rig-cli)* [**breaking**] one copy of each kernel and harness rule, and the shell's forwarding wrapper goes ([#3369](https://github.com/0xPlaygrounds/rig/pull/3369)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core, rig-http)* [**breaking**] drop the websocket cargo feature; fold infra repeats; one json_len ([#3357](https://github.com/0xPlaygrounds/rig/pull/3357)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* [**breaking**] one type per render input; TranscriptSlot loses its unused Ord ([#3345](https://github.com/0xPlaygrounds/rig/pull/3345)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-tui, rig-basics)* [**breaking**] NoticeLevel derives serde and Hash; kernel errors derive thiserror; DroppedOptions goes ([#3336](https://github.com/0xPlaygrounds/rig/pull/3336)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness-protocol)* [**breaking**] one AgentEnd record says how the agent ended ([#3274](https://github.com/0xPlaygrounds/rig/pull/3274)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* [**breaking**] one listing rule for both watch backends, and typed watch events ([#3270](https://github.com/0xPlaygrounds/rig/pull/3270)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(core)* [**breaking**] rename message::Document to DocumentContent ([#3242](https://github.com/0xPlaygrounds/rig/pull/3242)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove duplicated tests, dead code and doc bloat across the workspace ([#3202](https://github.com/0xPlaygrounds/rig/pull/3202)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3202
- *(redact)* [**breaking**] redaction is one optional plugin; secrets become placeholders a tool call can still use ([#2990](https://github.com/0xPlaygrounds/rig/pull/2990)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.46.0](https://github.com/0xPlaygrounds/rig/compare/v0.45.0...v0.46.0) - 2026-10-31

### Added

- *(rig-basics)* [**breaking**] AGENTS.md and skills as plugins, /login with API keys ([#2873](https://github.com/0xPlaygrounds/rig/pull/2873)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(tui)* [**breaking**] Up never loses what you typed, and a recalled command opens no list ([#2947](https://github.com/0xPlaygrounds/rig/pull/2947)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* [**breaking**] headless runs hear SIGTERM in any setup, stop when nobody reads, and leave no tool processes behind ([#2942](https://github.com/0xPlaygrounds/rig/pull/2942)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* a diff in tool output ends its hunk at the first line that cannot be in it ([#2941](https://github.com/0xPlaygrounds/rig/pull/2941)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* [**breaking**] fix picker layout, status text, edit diffs and paging ([#2917](https://github.com/0xPlaygrounds/rig/pull/2917)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(corpus, tui)* [**breaking**] editor commands run through the shell, and their failures show ([#2914](https://github.com/0xPlaygrounds/rig/pull/2914)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(chatgpt, tui)* ask ChatGPT for a reasoning summary, draw reasoning as markdown ([#2912](https://github.com/0xPlaygrounds/rig/pull/2912)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* [**breaking**] Esc keeps the partial reply, /compact keeps history, accurate summaries, ctx ? after compaction ([#2918](https://github.com/0xPlaygrounds/rig/pull/2918)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* [**breaking**] prompt history per project, the shown conversation's prompts first ([#2916](https://github.com/0xPlaygrounds/rig/pull/2916)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui, harness)* one Ctrl+D quits; a session with no messages isn't saved ([#2909](https://github.com/0xPlaygrounds/rig/pull/2909)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* [**breaking**] a failed message goes back into the input ([#2895](https://github.com/0xPlaygrounds/rig/pull/2895)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(tui)* [**breaking**] resume and big streamed tool calls are fast: code is colored only on screen ([#2952](https://github.com/0xPlaygrounds/rig/pull/2952)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* [**breaking**] extension points as ECS data and systems ([#2900](https://github.com/0xPlaygrounds/rig/pull/2900)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- provider knowledge out of generic code, typed lookups ([#2897](https://github.com/0xPlaygrounds/rig/pull/2897)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2897

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.45.0](https://github.com/0xPlaygrounds/rig/compare/rig-tui-v0.44.0...rig-tui-v0.45.0) - 2026-10-19

### Added

- *(rig-basics)* a welcome at the top of the transcript: rig's mark, version, model and directory ([#2861](https://github.com/0xPlaygrounds/rig/pull/2861)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tui)* [**breaking**] a flat look: no box drawing, call rows tinted by state, the status line in the input ([#2859](https://github.com/0xPlaygrounds/rig/pull/2859)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] beat Pi, part 4: fix what the benchmark found ([#2843](https://github.com/0xPlaygrounds/rig/pull/2843)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] beat Pi, part 2: deletions, forks are agents, one recovery path, Esc stops subagents ([#2841](https://github.com/0xPlaygrounds/rig/pull/2841)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] beat Pi, part 1: fail closed, one fixed system prompt, keys redacted, /plugins, kernel tests ([#2838](https://github.com/0xPlaygrounds/rig/pull/2838)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* smaller defaults, whole color-coded transcript, syntax highlighting ([#2832](https://github.com/0xPlaygrounds/rig/pull/2832)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* [**breaking**] a thin coding agent over rig libraries, with rig-ecs and rig-tools ([#2771](https://github.com/0xPlaygrounds/rig/pull/2771)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig)* [**breaking**] triobench round 1: subagent messages and reports, remote HOST:PATH paths, shell streams and cuts, search paths, OSC 133 turn marks ([#2849](https://github.com/0xPlaygrounds/rig/pull/2849)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] everything the pre-0.45 API review found ([#2848](https://github.com/0xPlaygrounds/rig/pull/2848)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2848

### Other

- *(harness)* [**breaking**] beat Pi, part 5: a smaller core, more plugins, fewer crates ([#2844](https://github.com/0xPlaygrounds/rig/pull/2844)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* publish rig-ecs, rig-harness, rig-tools and the plugin crates (onto main) ([#2836](https://github.com/0xPlaygrounds/rig/pull/2836)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- faster, simpler, smaller rig (one PR) ([#2835](https://github.com/0xPlaygrounds/rig/pull/2835)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2835
- *(rig)* [**breaking**] measured performance pass on rig's libraries, with benchmarks ([#2796](https://github.com/0xPlaygrounds/rig/pull/2796)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
