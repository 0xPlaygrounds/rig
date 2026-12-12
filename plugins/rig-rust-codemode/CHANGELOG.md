# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.1](https://github.com/0xPlaygrounds/rig/releases/tag/rig-rust-codemode-v0.48.0-rc.1) - 2026-12-12

### Added

- *(rig-rust-codemode)* [**breaking**] replace the WebAssembly sandbox with native cargo builds, crates.io dependencies, and rig_host tool calls ([#3652](https://github.com/0xPlaygrounds/rig/pull/3652)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-rust-codemode)* add sandboxed Rust code mode plugin ([#3639](https://github.com/0xPlaygrounds/rig/pull/3639)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-rust-codemode)* keep the body wrapper warning-free under a user's -D warnings ([#3653](https://github.com/0xPlaygrounds/rig/pull/3653)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- release v0.48.0-rc.1 ([#3710](https://github.com/0xPlaygrounds/rig/pull/3710)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3710
- *(rig-ecs, rig-harness)* [**breaking**] rename Harness to AgentCaller, move commands to rig-ecs, drop native feature ([#3650](https://github.com/0xPlaygrounds/rig/pull/3650)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
