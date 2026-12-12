# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.1](https://github.com/0xPlaygrounds/rig/releases/tag/rig-webrtc-v0.48.0-rc.1) - 2026-12-12

### Added

- *(rig-core)* add live command receipts, error policy, raw events, and LinkObserver ([#3688](https://github.com/0xPlaygrounds/rig/pull/3688)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] one machine-to-link contract, Responses over WebSocket, and live voice over a WebSocket and WebRTC ([#3582](https://github.com/0xPlaygrounds/rig/pull/3582)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- release v0.48.0-rc.1 ([#3710](https://github.com/0xPlaygrounds/rig/pull/3710)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3710
- *(live)* speed up G.711 codecs, reuse Opus scratch buffers, and cut WebRTC/WebSocket waker overhead ([#3673](https://github.com/0xPlaygrounds/rig/pull/3673)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core, rig-tungstenite, rig-webrtc)* eliminate DOM allocations and copies on live voice hot paths ([#3656](https://github.com/0xPlaygrounds/rig/pull/3656)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] rename rig_core::session::Session to LinkSession ([#3648](https://github.com/0xPlaygrounds/rig/pull/3648)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(providers, net, harness, cli)* functional simplification and bedrock, reqwest, webrtc, and RunStart fixes ([#3604](https://github.com/0xPlaygrounds/rig/pull/3604)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
