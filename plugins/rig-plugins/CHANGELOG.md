# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.48.0](https://github.com/0xPlaygrounds/rig/compare/v0.47.2...v0.48.0) - 2026-12-31

### Added

- *(rig-plugins, rig-basics)* [**breaking**] wait on any command, and show what runs outside the turn ([#3964](https://github.com/0xPlaygrounds/rig/pull/3964)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-harness-protocol)* say what a renamed plugin is called now ([#3976](https://github.com/0xPlaygrounds/rig/pull/3976)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs)* [**breaking**] a call settles once, also across a restart ([#3972](https://github.com/0xPlaygrounds/rig/pull/3972)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

## [0.48.0-rc.5](https://github.com/0xPlaygrounds/rig/compare/rig-plugins-v0.48.0-rc.4...rig-plugins-v0.48.0-rc.5) - 2026-12-30

### Fixed

- *(rig-harness-protocol)* say what a renamed plugin is called now ([#3976](https://github.com/0xPlaygrounds/rig/pull/3976)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.4](https://github.com/0xPlaygrounds/rig/compare/rig-plugins-v0.48.0-rc.3...rig-plugins-v0.48.0-rc.4) - 2026-12-30

### Added

- *(rig-plugins, rig-basics)* [**breaking**] wait on any command, and show what runs outside the turn ([#3964](https://github.com/0xPlaygrounds/rig/pull/3964)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-ecs)* [**breaking**] a call settles once, also across a restart ([#3972](https://github.com/0xPlaygrounds/rig/pull/3972)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(rig-plugins)* the first check of a wait is not asked for twice ([#3967](https://github.com/0xPlaygrounds/rig/pull/3967)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] rename rig-issues to rig-linear ([#3900](https://github.com/0xPlaygrounds/rig/pull/3900)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3900
- [**breaking**] rename rig-stores, rig-desktop and rig-workflow for what they hold ([#3897](https://github.com/0xPlaygrounds/rig/pull/3897)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3897
- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3890

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
