# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
## [0.48.0-rc.3](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.48.0-rc.2...rig-qdrant-v0.48.0-rc.3) - 2026-12-21

### Other

- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3739
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3737
- [**breaking**] simplify Rig across application and execution boundaries ([#3735](https://github.com/0xPlaygrounds/rig/pull/3735)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3735
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3731
- [**breaking**] simplify Rig’s public type boundaries ([#3728](https://github.com/0xPlaygrounds/rig/pull/3728)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3728

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.47.0...rig-qdrant-v0.47.1) - 2026-11-25

### Other

- release v0.47.1 ([#3442](https://github.com/0xPlaygrounds/rig/pull/3442)) (by [github-actions[bot]](https://github.com/github-actions[bot])) - #3442

### Contributors

* [github-actions[bot]](https://github.com/github-actions[bot])
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.46.0...rig-qdrant-v0.47.0) - 2026-11-20

### Fixed

- *(rig-core)* read the catalog and effect logs under serde_json/arbitrary_precision ([#3414](https://github.com/0xPlaygrounds/rig/pull/3414)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.44.0](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.43.0...rig-qdrant-v0.44.0) - 2026-10-07

### Other

- *(vector_store)* [**breaking**] named VectorStoreIndex search results ([#2688](https://github.com/0xPlaygrounds/rig/pull/2688)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(vector_store)* [**breaking**] tighten the VectorSearchRequest surface ([#2683](https://github.com/0xPlaygrounds/rig/pull/2683)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.43.0](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.42.0...rig-qdrant-v0.43.0) - 2026-09-30

### Added

- [**breaking**] the effect-bus critical path — one protocol, one channel, typed views ([#2443](https://github.com/0xPlaygrounds/rig/pull/2443)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2443
- [**breaking**] rig-reqwest — cut the bundled transport into its own crate; rig-core has no default transport and no reqwest/tokio ([#2397](https://github.com/0xPlaygrounds/rig/pull/2397)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2397
- [**breaking**] finish the type-erasure sweep — normalize transcription/image/audio responses, move construction off every model trait, erase the embedding model in vector stores ([#2385](https://github.com/0xPlaygrounds/rig/pull/2385)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2385

### Fixed

- pre-0.43 release fixes (docs.rs, opt-in rig::cassette, rust-version, READMEs) ([#2638](https://github.com/0xPlaygrounds/rig/pull/2638)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2638
- honour the WASM bounds in every vector store ([#2545](https://github.com/0xPlaygrounds/rig/pull/2545)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2545

### Other

- [**breaking**] provider clients own their transport; conversations use plain values ([#2611](https://github.com/0xPlaygrounds/rig/pull/2611)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2611
- finish the comment cleanup across the workspace ([#2575](https://github.com/0xPlaygrounds/rig/pull/2575)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2575
- Unify every provider onto one wire model ([#2538](https://github.com/0xPlaygrounds/rig/pull/2538)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2538
- [**breaking**] retire five clippy heuristics and unbox everything they made us write ([#2536](https://github.com/0xPlaygrounds/rig/pull/2536)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2536
- ownership sweep round 4 — avoidable clones, dead public items, is_false dedup ([#2416](https://github.com/0xPlaygrounds/rig/pull/2416)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2416
- idiomatic Rust sweep across the workspace ([#2409](https://github.com/0xPlaygrounds/rig/pull/2409)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2409
- [**breaking**] ownership audit — borrow-shaped signatures, dead clones, clone_from in accumulators, minimal bounds ([#2391](https://github.com/0xPlaygrounds/rig/pull/2391)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2391

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.42.0](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.41.0...rig-qdrant-v0.42.0) - 2026-08-16

### Other

- workspace-wide LOC consolidation pass 6 (net −3,424 lines) ([#2308](https://github.com/0xPlaygrounds/rig/pull/2308)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2308
- [**breaking**] `OneOrMany<T>` becomes `Vec<T>` — the fake is deleted, the enforcement moves ([#2273](https://github.com/0xPlaygrounds/rig/pull/2273)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2273

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)

### Changed

- *(vector-store)* [**breaking**] `InsertDocuments::insert_documents` takes `Vec<(Doc, Vec<Embedding>)>` instead of `Vec<(Doc, OneOrMany<Embedding>)>`, following rig-core's removal of the non-empty container — a source-only signature change; serialized embeddings are unchanged

## [0.38.1](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.2.7...rig-qdrant-v0.38.1) - 2026-06-02

### Other

- unify workspace crate versions ([#1853](https://github.com/0xPlaygrounds/rig/pull/1853)) (by @gold-silver-copper) - #1853

### Contributors

* @gold-silver-copper
## [0.2.7](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.2.6...rig-qdrant-v0.2.7) - 2026-06-02

### Other

- update Cargo.toml dependencies
## [0.2.6](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.2.5...rig-qdrant-v0.2.6) - 2026-05-13

### Other

- fix "a ancient" grammar in glarb-glarb sample text ([#1755](https://github.com/0xPlaygrounds/rig/pull/1755)) (by @abhicris) - #1755
- qdrant filter fixes ([#1727](https://github.com/0xPlaygrounds/rig/pull/1727)) (by @gold-silver-copper) - #1727
- AGENTS.MD, CONTRIBUTING.MD, and docs ([#1714](https://github.com/0xPlaygrounds/rig/pull/1714)) (by @gold-silver-copper) - #1714
- improve project organization and create rig crate ([#1699](https://github.com/0xPlaygrounds/rig/pull/1699)) (by @gold-silver-copper) - #1699

### Contributors

* @abhicris
* @gold-silver-copper
## [0.2.5](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.2.4...rig-qdrant-v0.2.5) - 2026-04-28

### Other

- Add clippy no panic lints ([#1663](https://github.com/0xPlaygrounds/rig/pull/1663)) (by @gold-silver-copper) - #1663
- standardize required fields handling across builders ([#1611](https://github.com/0xPlaygrounds/rig/pull/1611)) (by @isSerge) - #1611

### Contributors

* @gold-silver-copper
* @isSerge
## [0.2.4](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.2.3...rig-qdrant-v0.2.4) - 2026-04-12

### Other

- updated the following local packages: rig-core

## [0.2.3](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.2.2...rig-qdrant-v0.2.3) - 2026-03-29

### Other

- updated the following local packages: rig-core

## [0.2.2](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.2.1...rig-qdrant-v0.2.2) - 2026-03-17

### Other

- updated the following local packages: rig-core


## [0.2.1](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.2.0...rig-qdrant-v0.2.1) - 2026-03-05

### Other

- updated the following local packages: rig-core

## [0.1.37](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.36...rig-qdrant-v0.1.37) - 2026-02-17

### Other

- updated the following local packages: rig-core

## [0.1.36](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.35...rig-qdrant-v0.1.36) - 2026-02-03

### Other

- update Cargo.toml dependencies

## [0.1.35](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.34...rig-qdrant-v0.1.35) - 2026-01-20

### Added

- improve vector store documentation and filter ergonomics (breaking) ([#1258](https://github.com/0xPlaygrounds/rig/pull/1258))
- make integration filters available to be used as rig agent rag store ([#1249](https://github.com/0xPlaygrounds/rig/pull/1249))

## [0.1.34](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.33...rig-qdrant-v0.1.34) - 2026-01-06

### Other

- updated the following local packages: rig-core

## [0.1.33](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.32...rig-qdrant-v0.1.33) - 2025-12-15

### Other

- *(rig-1090)* crate re-org ([#1145](https://github.com/0xPlaygrounds/rig/pull/1145))

## [0.1.32](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.31...rig-qdrant-v0.1.32) - 2025-12-04

### Other

- updated the following local packages: rig-core

## [0.1.31](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.30...rig-qdrant-v0.1.31) - 2025-12-01

### Added

- *(rig-985)* Consolidate provider clients ([#1050](https://github.com/0xPlaygrounds/rig/pull/1050))

### Fixed

- *(rig-1050)* Inconsistent model/agent initialisation methods ([#1069](https://github.com/0xPlaygrounds/rig/pull/1069))
- handle errors in document serialization and upsert ([#1047](https://github.com/0xPlaygrounds/rig/pull/1047))

## [0.1.30](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.29...rig-qdrant-v0.1.30) - 2025-11-10

### Other

- updated the following local packages: rig-core

## [0.1.29](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.28...rig-qdrant-v0.1.29) - 2025-10-28

### Other

- updated the following local packages: rig-core

## [0.1.28](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.27...rig-qdrant-v0.1.28) - 2025-10-27

### Added

- *(rig-976)* support filters for `VectorSearchRequest` ([#952](https://github.com/0xPlaygrounds/rig/pull/952))

### Fixed

- *(rig-1006)* text-embedding-ada-002 doesn't support custom dimensions ([#967](https://github.com/0xPlaygrounds/rig/pull/967))

### Other

- Dependent packages no longer force unnecessary features on rig-core ([#964](https://github.com/0xPlaygrounds/rig/pull/964))

## [0.1.27](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.26...rig-qdrant-v0.1.27) - 2025-10-14

### Added

- *(rig-951)* generic HTTP client ([#875](https://github.com/0xPlaygrounds/rig/pull/875))

### Fixed

- trying to fix test regressions part 2 ([#913](https://github.com/0xPlaygrounds/rig/pull/913))

## [0.1.26](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.25...rig-qdrant-v0.1.26) - 2025-09-29

### Other

- updated the following local packages: rig-core

## [0.1.25](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.24...rig-qdrant-v0.1.25) - 2025-09-15

### Other

- update Cargo.toml dependencies

## [0.1.24](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.23...rig-qdrant-v0.1.24) - 2025-09-02

### Other

- *(rig-907)* use where clause for trait bounds ([#749](https://github.com/0xPlaygrounds/rig/pull/749))

## [0.1.23](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.22...rig-qdrant-v0.1.23) - 2025-08-20

### Other

- updated the following local packages: rig-core

## [0.1.22](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.21...rig-qdrant-v0.1.22) - 2025-08-19

### Other

- updated the following local packages: rig-core

## [0.1.21](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.20...rig-qdrant-v0.1.21) - 2025-08-19

### Other

- updated the following local packages: rig-core

## [0.1.20](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.19...rig-qdrant-v0.1.20) - 2025-08-05

### Other

- updated the following local packages: rig-core

## [0.1.19](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.18...rig-qdrant-v0.1.19) - 2025-08-05

### Added

- *(rig-845)* cosine similarity for vector search ([#664](https://github.com/0xPlaygrounds/rig/pull/664))

## [0.1.18](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.17...rig-qdrant-v0.1.18) - 2025-07-30

### Added

- *(rig-819)* vector store index request struct ([#623](https://github.com/0xPlaygrounds/rig/pull/623))

### Other

- Refactor clients with builder pattern ([#615](https://github.com/0xPlaygrounds/rig/pull/615))

## [0.1.17](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.16...rig-qdrant-v0.1.17) - 2025-07-16

### Other

- updated the following local packages: rig-core

## [0.1.16](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.15...rig-qdrant-v0.1.16) - 2025-07-14

### Other

- updated the following local packages: rig-core

## [0.1.15](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.14...rig-qdrant-v0.1.15) - 2025-07-07

### Added

- support inserting documents as a trait ([#563](https://github.com/0xPlaygrounds/rig/pull/563))

### Other

- Migrate all crates to Rust 2024 ([#539](https://github.com/0xPlaygrounds/rig/pull/539))
- Declare shared dependencies in workspace ([#538](https://github.com/0xPlaygrounds/rig/pull/538))
- Make clippy happy on all targets ([#542](https://github.com/0xPlaygrounds/rig/pull/542))

## [0.1.14](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.13...rig-qdrant-v0.1.14) - 2025-06-09

### Other

- Introduce Client Traits and Testing ([#440](https://github.com/0xPlaygrounds/rig/pull/440))

## [0.1.13](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.12...rig-qdrant-v0.1.13) - 2025-04-29

### Other

- updated the following local packages: rig-core

## [0.1.12](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.11...rig-qdrant-v0.1.12) - 2025-04-12

### Other

- Fix Clippy warnings for doc indentation and Error::other usage ([#364](https://github.com/0xPlaygrounds/rig/pull/364))

## [0.1.11](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.10...rig-qdrant-v0.1.11) - 2025-03-31

### Other

- updated the following local packages: rig-core

## [0.1.10](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.9...rig-qdrant-v0.1.10) - 2025-03-17

### Other

- updated the following local packages: rig-core

## [0.1.9](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.8...rig-qdrant-v0.1.9) - 2025-03-03

### Added

- upsert documents into qdrant ([#301](https://github.com/0xPlaygrounds/rig/pull/301))

## [0.1.8](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.7...rig-qdrant-v0.1.8) - 2025-02-17

### Other

- updated the following local packages: rig-core

## [0.1.7](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.6...rig-qdrant-v0.1.7) - 2025-02-10

### Other

- updated the following local packages: rig-core

## [0.1.6](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.5...rig-qdrant-v0.1.6) - 2025-01-27

### Other

- update Cargo.lock dependencies

## [0.1.5](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.4...rig-qdrant-v0.1.5) - 2025-01-13

### Other

- Mock provider API in vector store integration tests (#186)

## [0.1.4](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.3...rig-qdrant-v0.1.4) - 2024-12-19

### Other

- update Cargo.lock dependencies

## [0.1.3](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.2...rig-qdrant-v0.1.3) - 2024-12-03

### Added

- embeddings API overhaul ([#120](https://github.com/0xPlaygrounds/rig/pull/120))

### Other

- *(integration test)* Neo4J ([#133](https://github.com/0xPlaygrounds/rig/pull/133))
- *(integration test)* Qdrant ([#134](https://github.com/0xPlaygrounds/rig/pull/134))

## [0.1.2](https://github.com/0xPlaygrounds/rig/compare/rig-qdrant-v0.1.1...rig-qdrant-v0.1.2) - 2024-11-13

### Other

- updated the following local packages: rig-core
