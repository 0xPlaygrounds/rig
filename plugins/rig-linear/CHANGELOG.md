# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.1](https://github.com/0xPlaygrounds/rig/compare/rig-linear-v0.47.2...rig-linear-v0.48.0-rc.1) - 2026-12-12

### Added

- *(rig-linear)* pre-fetch issue context, manage workflow states, and harden session close ([#3549](https://github.com/0xPlaygrounds/rig/pull/3549)) (by [mateobelanger](https://github.com/mateobelanger))
- *(rig-linear)* preserve session trace history, init empty plans, and surface model ([#3498](https://github.com/0xPlaygrounds/rig/pull/3498)) (by [mateobelanger](https://github.com/mateobelanger))

### Fixed

- *(plugins)* mark commutative PrepareSystems::Edit systems order-independent ([#3682](https://github.com/0xPlaygrounds/rig/pull/3682)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-linear)* format SessionPlan in rig-linear and clarify SessionCloseSystems ([#3494](https://github.com/0xPlaygrounds/rig/pull/3494)) (by [mateobelanger](https://github.com/mateobelanger))

### Other

- release v0.48.0-rc.1 ([#3710](https://github.com/0xPlaygrounds/rig/pull/3710)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3710
- *(rig-http, rig-reqwest, rig-core)* [**breaking**] unify HttpClientExt to one status-as-data send method ([#3616](https://github.com/0xPlaygrounds/rig/pull/3616)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(xtask, plugins, rig-cli)* functional simplification and watch, linear, describe, promote, and xtask fixes ([#3610](https://github.com/0xPlaygrounds/rig/pull/3610)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-linear)* close the plan from the ending activity's outcome (drop plan::End) ([#3533](https://github.com/0xPlaygrounds/rig/pull/3533)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-linear)* fold Content and Activity into one enum ([#3527](https://github.com/0xPlaygrounds/rig/pull/3527)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-linear)* reuse OutcomeKind and SessionLink from rig-basics ([#3517](https://github.com/0xPlaygrounds/rig/pull/3517)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
* [mateobelanger](https://github.com/mateobelanger)
## [0.47.2](https://github.com/0xPlaygrounds/rig/compare/rig-linear-v0.47.1...rig-linear-v0.47.2) - 2026-12-02

### Added

- *(rig-linear)* expose external session plan, outcome, and close seams ([#3475](https://github.com/0xPlaygrounds/rig/pull/3475)) (by [mateobelanger](https://github.com/mateobelanger))
- *(rig-linear)* mirror a run into a Linear agent session (redaction always on) ([#3474](https://github.com/0xPlaygrounds/rig/pull/3474)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [mateobelanger](https://github.com/mateobelanger)
* [gold-silver-copper](https://github.com/gold-silver-copper)
