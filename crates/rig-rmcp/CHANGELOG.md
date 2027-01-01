# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.48.0](https://github.com/0xPlaygrounds/rig/compare/v0.47.2...v0.48.0) - 2027-01-01

### Fixed

- [**breaking**] preserve tool images, session continuity and atomic saves without leaking diagnostics ([#3791](https://github.com/0xPlaygrounds/rig/pull/3791)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] stabilize RC4 persistence, tool values and provider protocols ([#3789](https://github.com/0xPlaygrounds/rig/pull/3789)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify Rig across application and execution boundaries ([#3735](https://github.com/0xPlaygrounds/rig/pull/3735)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(providers, net, harness, cli)* functional simplification and bedrock, reqwest, webrtc, and RunStart fixes ([#3604](https://github.com/0xPlaygrounds/rig/pull/3604)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] delete the unread Serve::Family, Served and family::Dynamic ([#3512](https://github.com/0xPlaygrounds/rig/pull/3512)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

## [0.48.0-rc.4](https://github.com/0xPlaygrounds/rig/compare/rig-rmcp-v0.48.0-rc.3...rig-rmcp-v0.48.0-rc.4) - 2026-12-30

### Fixed

- [**breaking**] preserve tool images, session continuity and atomic saves without leaking diagnostics ([#3791](https://github.com/0xPlaygrounds/rig/pull/3791)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3791
- [**breaking**] stabilize RC4 persistence, tool values and provider protocols ([#3789](https://github.com/0xPlaygrounds/rig/pull/3789)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3789

### Other

- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3856

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.3](https://github.com/0xPlaygrounds/rig/compare/rig-rmcp-v0.48.0-rc.2...rig-rmcp-v0.48.0-rc.3) - 2026-12-21

### Other

- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3739
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3737
- [**breaking**] simplify Rig across application and execution boundaries ([#3735](https://github.com/0xPlaygrounds/rig/pull/3735)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3735
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3731
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3727

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-rmcp-v0.47.0...rig-rmcp-v0.47.1) - 2026-11-25

### Other

- release v0.47.1 ([#3442](https://github.com/0xPlaygrounds/rig/pull/3442)) (by [github-actions[bot]](https://github.com/github-actions[bot])) - #3442

### Contributors

* [github-actions[bot]](https://github.com/github-actions[bot])
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-rmcp-v0.46.0...rig-rmcp-v0.47.0) - 2026-11-20

### Fixed

- *(rig-rmcp)* a server that declares no tools is not asked for them ([#3296](https://github.com/0xPlaygrounds/rig/pull/3296)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-rmcp)* client_config offers the released MCP protocol; examples and docs use it ([#3289](https://github.com/0xPlaygrounds/rig/pull/3289)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] one copy of each duplicated rule in rig-tools, the launcher, MCP and the Claude plugin ([#3346](https://github.com/0xPlaygrounds/rig/pull/3346)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3346
- [**breaking**] remove duplicated tests, dead code and doc bloat across the workspace ([#3202](https://github.com/0xPlaygrounds/rig/pull/3202)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3202

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.45.0](https://github.com/0xPlaygrounds/rig/compare/rig-rmcp-v0.44.0...rig-rmcp-v0.45.0) - 2026-10-19

### Added

- *(harness)* [**breaking**] beat Pi, part 1: fail closed, one fixed system prompt, keys redacted, /plugins, kernel tests ([#2838](https://github.com/0xPlaygrounds/rig/pull/2838)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rmcp)* rmcp 3 and MCP feature pass ([#2812](https://github.com/0xPlaygrounds/rig/pull/2812)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* [**breaking**] a thin coding agent over rig libraries, with rig-ecs and rig-tools ([#2771](https://github.com/0xPlaygrounds/rig/pull/2771)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- faster, simpler, smaller rig (one PR) ([#2835](https://github.com/0xPlaygrounds/rig/pull/2835)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2835

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.44.0](https://github.com/0xPlaygrounds/rig/compare/rig-rmcp-v0.43.0...rig-rmcp-v0.44.0) - 2026-10-07

### Other

- [**breaking**] type tool definition and tool choice names as ToolName ([#2689](https://github.com/0xPlaygrounds/rig/pull/2689)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2689
- [**breaking**] stop flattening tool and MCP failures into strings ([#2687](https://github.com/0xPlaygrounds/rig/pull/2687)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2687

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.43.0](https://github.com/0xPlaygrounds/rig/compare/rig-rmcp-v0.0.0...rig-rmcp-v0.43.0) - 2026-09-30

### Added

- [**breaking**] the effect-bus critical path — one protocol, one channel, typed views ([#2443](https://github.com/0xPlaygrounds/rig/pull/2443)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2443
- [**breaking**] lower ModelHandle and the erased tool set into rig-core; pure rig_run::prepare_request ([#2405](https://github.com/0xPlaygrounds/rig/pull/2405)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2405
- *(agent)* run_channel/RunEvents, static Send+Sync pins, bevy_tasks example, dependency-graph guard ([#2399](https://github.com/0xPlaygrounds/rig/pull/2399)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] rig-rmcp — move MCP tool support out of rig-agent into its own crate ([#2398](https://github.com/0xPlaygrounds/rig/pull/2398)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2398

### Fixed

- pre-0.43 release fixes (docs.rs, opt-in rig::cassette, rust-version, READMEs) ([#2638](https://github.com/0xPlaygrounds/rig/pull/2638)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2638

### Other

- [**breaking**] remove duplicated tool and error surface from rig-core ([#2589](https://github.com/0xPlaygrounds/rig/pull/2589)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2589
- finish the comment cleanup across the workspace ([#2575](https://github.com/0xPlaygrounds/rig/pull/2575)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2575
- [**breaking**] one run type in rig-agent ([#2438](https://github.com/0xPlaygrounds/rig/pull/2438)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2438
- move every inline test module to a sibling file ([#2433](https://github.com/0xPlaygrounds/rig/pull/2433)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2433
- idiomatic Rust sweep, round 2 ([#2410](https://github.com/0xPlaygrounds/rig/pull/2410)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2410
- idiomatic Rust sweep across the workspace ([#2409](https://github.com/0xPlaygrounds/rig/pull/2409)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2409

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
