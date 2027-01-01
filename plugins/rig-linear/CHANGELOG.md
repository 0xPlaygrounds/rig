# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.48.0](https://github.com/0xPlaygrounds/rig/compare/v0.47.2...v0.48.0) - 2027-01-01

### Added

- *(rig-linear)* move the issue to a pull request state when a run opened one ([#3741](https://github.com/0xPlaygrounds/rig/pull/3741)) (by [marieaurore123](https://github.com/marieaurore123))
- *(rig-linear)* pre-fetch issue context, manage workflow states, and harden session close ([#3549](https://github.com/0xPlaygrounds/rig/pull/3549)) (by [mateobelanger](https://github.com/mateobelanger))
- *(rig-linear)* preserve session trace history, init empty plans, and surface model ([#3498](https://github.com/0xPlaygrounds/rig/pull/3498)) (by [mateobelanger](https://github.com/mateobelanger))

### Fixed

- *(rig-harness-protocol)* say what a renamed plugin is called now ([#3976](https://github.com/0xPlaygrounds/rig/pull/3976)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(plugins)* mark commutative PrepareSystems::Edit systems order-independent ([#3682](https://github.com/0xPlaygrounds/rig/pull/3682)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-linear)* format SessionPlan in rig-linear and clarify SessionCloseSystems ([#3494](https://github.com/0xPlaygrounds/rig/pull/3494)) (by [mateobelanger](https://github.com/mateobelanger))

### Other

- *(rig-ecs)* [**breaking**] an effect's answer is kept once ([#3973](https://github.com/0xPlaygrounds/rig/pull/3973)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] rename rig-issues to rig-linear ([#3900](https://github.com/0xPlaygrounds/rig/pull/3900)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- deduplicate test harnesses across rig-ecs, rig-basics, rig-tui, rig-core providers, rig-cli, rig-linear, and rig-bridge (-8.8k lines) ([#3756](https://github.com/0xPlaygrounds/rig/pull/3756)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify Rig’s public type boundaries ([#3728](https://github.com/0xPlaygrounds/rig/pull/3728)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-http, rig-reqwest, rig-core)* [**breaking**] unify HttpClientExt to one status-as-data send method ([#3616](https://github.com/0xPlaygrounds/rig/pull/3616)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(xtask, plugins, rig-cli)* functional simplification and watch, linear, describe, promote, and xtask fixes ([#3610](https://github.com/0xPlaygrounds/rig/pull/3610)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-linear)* close the plan from the ending activity's outcome (drop plan::End) ([#3533](https://github.com/0xPlaygrounds/rig/pull/3533)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-linear)* fold Content and Activity into one enum ([#3527](https://github.com/0xPlaygrounds/rig/pull/3527)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-linear)* reuse OutcomeKind and SessionLink from rig-basics ([#3517](https://github.com/0xPlaygrounds/rig/pull/3517)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

## [0.48.0-rc.5](https://github.com/0xPlaygrounds/rig/compare/rig-linear-v0.48.0-rc.4...rig-linear-v0.48.0-rc.5) - 2026-12-30

### Fixed

- *(rig-harness-protocol)* say what a renamed plugin is called now ([#3976](https://github.com/0xPlaygrounds/rig/pull/3976)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.4](https://github.com/0xPlaygrounds/rig/compare/rig-linear-v0.48.0-rc.3...rig-linear-v0.48.0-rc.4) - 2026-12-30

### Other

- *(rig-ecs)* [**breaking**] an effect's answer is kept once ([#3973](https://github.com/0xPlaygrounds/rig/pull/3973)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] rename rig-issues to rig-linear ([#3900](https://github.com/0xPlaygrounds/rig/pull/3900)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3900
- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3890
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3887
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3856

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
