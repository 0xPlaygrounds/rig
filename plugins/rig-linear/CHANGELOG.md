# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.3](https://github.com/0xPlaygrounds/rig/compare/rig-linear-v0.48.0-rc.2...rig-linear-v0.48.0-rc.3) - 2026-12-21

### Added

- *(rig-linear)* move the issue to a pull request state when a run o… ([#3741](https://github.com/0xPlaygrounds/rig/pull/3741)) (by [marieaurore123](https://github.com/marieaurore123))

### Other

- deduplicate test harnesses across rig-ecs, rig-basics, rig-tui, rig-core providers, rig-cli, rig-linear, and rig-bridge (-8.8k lines) ([#3756](https://github.com/0xPlaygrounds/rig/pull/3756)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3756
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3739
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3737
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3731
- [**breaking**] simplify Rig’s public type boundaries ([#3728](https://github.com/0xPlaygrounds/rig/pull/3728)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3728
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3727

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
* [marieaurore123](https://github.com/marieaurore123)
## [0.47.2](https://github.com/0xPlaygrounds/rig/compare/rig-linear-v0.47.1...rig-linear-v0.47.2) - 2026-12-02

### Added

- *(rig-linear)* expose external session plan, outcome, and close seams ([#3475](https://github.com/0xPlaygrounds/rig/pull/3475)) (by [mateobelanger](https://github.com/mateobelanger))
- *(rig-linear)* mirror a run into a Linear agent session (redaction always on) ([#3474](https://github.com/0xPlaygrounds/rig/pull/3474)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [mateobelanger](https://github.com/mateobelanger)
* [gold-silver-copper](https://github.com/gold-silver-copper)
