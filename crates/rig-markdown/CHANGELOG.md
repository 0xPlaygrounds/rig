# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.1](https://github.com/0xPlaygrounds/rig/compare/rig-markdown-v0.47.2...rig-markdown-v0.48.0-rc.1) - 2026-12-12

### Other

- remove over-engineered perf fast paths and duplicate visitors ([#3684](https://github.com/0xPlaygrounds/rig/pull/3684)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3684
- *(rig-markdown)* add printable-ASCII wrap fast path and cut render allocations ([#3669](https://github.com/0xPlaygrounds/rig/pull/3669)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(stores, rig-markdown, rig-core)* functional simplification and sqlite, markdown, neo4j, mongodb, and OAuth auth fixes ([#3608](https://github.com/0xPlaygrounds/rig/pull/3608)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-markdown-v0.46.0...rig-markdown-v0.47.0) - 2026-11-20

### Added

- *(print)* [**breaking**] rig -p draws and word-wraps its answer on a terminal ([#3226](https://github.com/0xPlaygrounds/rig/pull/3226)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-core, rig-markdown, rig-tui, rig-steel)* tabs, token labels, private-use text and cut UTF-8 display correctly ([#3394](https://github.com/0xPlaygrounds/rig/pull/3394)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-harness, rig-basics, rig-memory, rig-tui)* [**breaking**] twelve kernel, harness and plugin bugs ([#3361](https://github.com/0xPlaygrounds/rig/pull/3361)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* wrap the input at spaces, end a cut key-hint row in …, hang read and /help rows under their text ([#3231](https://github.com/0xPlaygrounds/rig/pull/3231)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
