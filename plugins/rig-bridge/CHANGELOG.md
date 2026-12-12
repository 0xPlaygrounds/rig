# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.1](https://github.com/0xPlaygrounds/rig/compare/rig-bridge-v0.47.2...rig-bridge-v0.48.0-rc.1) - 2026-12-12

### Added

- typed provider failure classification end to end ([#3632](https://github.com/0xPlaygrounds/rig/pull/3632)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3632

### Fixed

- *(rig-harness-protocol, rig-bridge)* update ForksPlugin description and cap Antigravity opening prompt bytes ([#3640](https://github.com/0xPlaygrounds/rig/pull/3640)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- budgeted chunked compaction and coherent rig-bridge cold replay ([#3636](https://github.com/0xPlaygrounds/rig/pull/3636)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3636
- *(rig-bridge)* use Codex dynamicTools instead of loopback MCP and simplify bridge state ([#3630](https://github.com/0xPlaygrounds/rig/pull/3630)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- release v0.48.0-rc.1 ([#3710](https://github.com/0xPlaygrounds/rig/pull/3710)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3710
- *(rig-http, rig-reqwest, rig-core)* [**breaking**] unify HttpClientExt to one status-as-data send method ([#3616](https://github.com/0xPlaygrounds/rig/pull/3616)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* pure step decoders, typed RPC errors, explicit settle state, and 8 bug fixes ([#3612](https://github.com/0xPlaygrounds/rig/pull/3612)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness, rig-cli, plugins)* functional simplification and stamp, legacy, reload, history, keys, and bridge fixes ([#3602](https://github.com/0xPlaygrounds/rig/pull/3602)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-bridge)* list a harness's models with one type ([#3524](https://github.com/0xPlaygrounds/rig/pull/3524)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] delete the unread Serve::Family, Served and family::Dynamic ([#3512](https://github.com/0xPlaygrounds/rig/pull/3512)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3512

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
