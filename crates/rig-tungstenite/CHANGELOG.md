# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.1](https://github.com/0xPlaygrounds/rig/compare/rig-tungstenite-v0.47.2...rig-tungstenite-v0.48.0-rc.1) - 2026-12-12

### Added

- *(rig-core)* [**breaking**] one machine-to-link contract, Responses over WebSocket, and live voice over a WebSocket and WebRTC ([#3582](https://github.com/0xPlaygrounds/rig/pull/3582)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- release v0.48.0-rc.1 ([#3710](https://github.com/0xPlaygrounds/rig/pull/3710)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3710
- *(rig-core, rig-tungstenite, rig-webrtc)* eliminate DOM allocations and copies on live voice hot paths ([#3656](https://github.com/0xPlaygrounds/rig/pull/3656)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-tungstenite-v0.47.0...rig-tungstenite-v0.47.1) - 2026-11-25

### Other

- release v0.47.1 ([#3442](https://github.com/0xPlaygrounds/rig/pull/3442)) (by [github-actions[bot]](https://github.com/github-actions[bot])) - #3442

### Contributors

* [github-actions[bot]](https://github.com/github-actions[bot])
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-tungstenite-v0.46.0...rig-tungstenite-v0.47.0) - 2026-11-20

### Fixed

- *(http)* [**breaking**] an error keeps its retry class from where it was made ([#2969](https://github.com/0xPlaygrounds/rig/pull/2969)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(rig-core, rig-http)* [**breaking**] drop the websocket cargo feature; fold infra repeats; one json_len ([#3357](https://github.com/0xPlaygrounds/rig/pull/3357)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove duplicated tests, dead code and doc bloat across the workspace ([#3202](https://github.com/0xPlaygrounds/rig/pull/3202)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3202

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.45.0](https://github.com/0xPlaygrounds/rig/compare/rig-tungstenite-v0.44.0...rig-tungstenite-v0.45.0) - 2026-10-19

### Other

- faster, simpler, smaller rig (one PR) ([#2835](https://github.com/0xPlaygrounds/rig/pull/2835)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2835

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.44.0](https://github.com/0xPlaygrounds/rig/compare/rig-tungstenite-v0.43.0...rig-tungstenite-v0.44.0) - 2026-10-07

### Other

- shape-matched cassettes, encoder snapshots, and a coverage gate ([#2720](https://github.com/0xPlaygrounds/rig/pull/2720)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2720

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.43.0](https://github.com/0xPlaygrounds/rig/compare/rig-tungstenite-v0.0.0...rig-tungstenite-v0.43.0) - 2026-09-30

### Added

- feat!(core): Usage counters are Option<u64> — an absent counter is representable ([#2535](https://github.com/0xPlaygrounds/rig/pull/2535)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2535
- [**breaking**] the effect-bus critical path — one protocol, one channel, typed views ([#2443](https://github.com/0xPlaygrounds/rig/pull/2443)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2443

### Fixed

- pre-0.43 release fixes (docs.rs, opt-in rig::cassette, rust-version, READMEs) ([#2638](https://github.com/0xPlaygrounds/rig/pull/2638)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2638

### Other

- [**breaking**] provider clients own their transport; conversations use plain values ([#2611](https://github.com/0xPlaygrounds/rig/pull/2611)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2611
- *(rig-core)* [**breaking**] unify provider operation errors ([#2582](https://github.com/0xPlaygrounds/rig/pull/2582)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify production comments and preserve contract rationale ([#2568](https://github.com/0xPlaygrounds/rig/pull/2568)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2568
- [**breaking**] establish host-owned assembly and execution lifetimes ([#2567](https://github.com/0xPlaygrounds/rig/pull/2567)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2567
- Unify every provider onto one wire model ([#2538](https://github.com/0xPlaygrounds/rig/pull/2538)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2538
- delete the reflect and replay features and the source-shape guards ([#2523](https://github.com/0xPlaygrounds/rig/pull/2523)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2523
- forbid inline test modules via cargo xtask check-test-layout ([#2434](https://github.com/0xPlaygrounds/rig/pull/2434)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2434
- move every inline test module to a sibling file ([#2433](https://github.com/0xPlaygrounds/rig/pull/2433)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2433
- [**breaking**] make websockets transport-agnostic — protocol to rig-core, socket to rig-tungstenite ([#2426](https://github.com/0xPlaygrounds/rig/pull/2426)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2426

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
