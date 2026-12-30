# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.5](https://github.com/0xPlaygrounds/rig/compare/rig-bridge-v0.48.0-rc.4...rig-bridge-v0.48.0-rc.5) - 2026-12-30

### Other

- release v0.48.0-rc.5 ([#3981](https://github.com/0xPlaygrounds/rig/pull/3981)) (by [github-actions[bot]](https://github.com/github-actions[bot])) - #3981

### Contributors

* [github-actions[bot]](https://github.com/github-actions[bot])
## [0.48.0-rc.4](https://github.com/0xPlaygrounds/rig/compare/rig-bridge-v0.48.0-rc.3...rig-bridge-v0.48.0-rc.4) - 2026-12-30

### Added

- *(rig-basics)* /fast, an optional plugin for faster answers at a higher price ([#3938](https://github.com/0xPlaygrounds/rig/pull/3938)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* discover Claude Code models during initialization ([#3801](https://github.com/0xPlaygrounds/rig/pull/3801)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- [**breaking**] preserve tool images, session continuity and atomic saves without leaking diagnostics ([#3791](https://github.com/0xPlaygrounds/rig/pull/3791)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3791

### Other

- [**breaking**] give errors a type to act on and keep their cause ([#3940](https://github.com/0xPlaygrounds/rig/pull/3940)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3940
- [**breaking**] remove duplicated code and redundant public API ([#3934](https://github.com/0xPlaygrounds/rig/pull/3934)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3934
- [**breaking**] rig-virtual-desktop takes the place of rig-hidden-desktop-wayland ([#3893](https://github.com/0xPlaygrounds/rig/pull/3893)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3893
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3887
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3856

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.3](https://github.com/0xPlaygrounds/rig/compare/rig-bridge-v0.48.0-rc.2...rig-bridge-v0.48.0-rc.3) - 2026-12-21

### Added

- *(compaction)* unify request fit projection and serializable compaction runs ([#3745](https://github.com/0xPlaygrounds/rig/pull/3745)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(subagents)* coordinate native workers from Rust, inspect teams and handle quota exhaustion ([#3726](https://github.com/0xPlaygrounds/rig/pull/3726)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- deduplicate test harnesses across rig-ecs, rig-basics, rig-tui, rig-core providers, rig-cli, rig-linear, and rig-bridge (-8.8k lines) ([#3756](https://github.com/0xPlaygrounds/rig/pull/3756)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3756
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3739
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3737
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3731
- [**breaking**] simplify Rig’s public type boundaries ([#3728](https://github.com/0xPlaygrounds/rig/pull/3728)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3728
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3727

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.2](https://github.com/0xPlaygrounds/rig/compare/rig-bridge-v0.48.0-rc.1...rig-bridge-v0.48.0-rc.2) - 2026-12-13

### Fixed

- *(rig-bridge)* preserve active images and live limits during cold replay ([#3716](https://github.com/0xPlaygrounds/rig/pull/3716)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-bridge-v0.47.0...rig-bridge-v0.47.1) - 2026-11-24

### Added

- *(rig-bridge)* Esc stops the program's turn, and a new process goes on from the session the program saved ([#3463](https://github.com/0xPlaygrounds/rig/pull/3463)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-watch)* rig-watch, an optional plugin that wakes the agent when a file it waits on changes ([#3462](https://github.com/0xPlaygrounds/rig/pull/3462)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* refresh model catalog (Gemini 4 Neon, Copilot MAI-Code 2, Bedrock/Azure/Copilot GPT-6.2) ([#3458](https://github.com/0xPlaygrounds/rig/pull/3458)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* populate reasoning effort controls and reuse warm sessions across effort changes ([#3455](https://github.com/0xPlaygrounds/rig/pull/3455)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* add live quota probes for Grok, Antigravity, and Copilot in /bridge usage ([#3454](https://github.com/0xPlaygrounds/rig/pull/3454)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* other coding agents' CLIs as model providers ([#3445](https://github.com/0xPlaygrounds/rig/pull/3445)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-bridge)* rename Copilot CLI bridge vendor to copilot-cli to avoid built-in copilot catalog collision ([#3459](https://github.com/0xPlaygrounds/rig/pull/3459)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* emit per-turn Copilot usage deltas, tighten scratch-dir note, and share nested TMPDIR guard ([#3457](https://github.com/0xPlaygrounds/rig/pull/3457)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* harden handshakes, probe isolation, Codex 0.171 flags, and warm recovery ([#3453](https://github.com/0xPlaygrounds/rig/pull/3453)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
