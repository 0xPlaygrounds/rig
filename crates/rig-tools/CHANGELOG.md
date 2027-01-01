# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.48.0](https://github.com/0xPlaygrounds/rig/compare/v0.47.2...v0.48.0) - 2027-01-01

### Fixed

- *(rig-tools)* a confined tool does not leave a remote home ([#3975](https://github.com/0xPlaygrounds/rig/pull/3975)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* generation-guarded process groups, fail-closed batch read, and guarded edit fallback ([#3627](https://github.com/0xPlaygrounds/rig/pull/3627)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* [**breaking**] decide whether a capped read was cut from its bytes (drop fs::Prefix) ([#3521](https://github.com/0xPlaygrounds/rig/pull/3521)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(rig-ecs, rig-basics)* [**breaking**] a message never waits, and only its gates let it through ([#3970](https://github.com/0xPlaygrounds/rig/pull/3970)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] give errors a type to act on and keep their cause ([#3940](https://github.com/0xPlaygrounds/rig/pull/3940)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- remove over-engineered perf fast paths and duplicate visitors ([#3684](https://github.com/0xPlaygrounds/rig/pull/3684)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools, rig-core)* SIMD search/diff/edit, single-stat reads, and single-alloc content_hash ([#3660](https://github.com/0xPlaygrounds/rig/pull/3660)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-ecs, rig-tools)* functional simplification and stopped-call, overlay, ledger, and reference fixes ([#3601](https://github.com/0xPlaygrounds/rig/pull/3601)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

## [0.48.0-rc.5](https://github.com/0xPlaygrounds/rig/compare/rig-tools-v0.48.0-rc.4...rig-tools-v0.48.0-rc.5) - 2026-12-30

### Fixed

- *(rig-tools)* a confined tool does not leave a remote home ([#3975](https://github.com/0xPlaygrounds/rig/pull/3975)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.4](https://github.com/0xPlaygrounds/rig/compare/rig-tools-v0.48.0-rc.3...rig-tools-v0.48.0-rc.4) - 2026-12-30

### Other

- *(rig-ecs, rig-basics)* [**breaking**] a message never waits, and only its gates let it through ([#3970](https://github.com/0xPlaygrounds/rig/pull/3970)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] give errors a type to act on and keep their cause ([#3940](https://github.com/0xPlaygrounds/rig/pull/3940)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3940
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3887
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3856

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.3](https://github.com/0xPlaygrounds/rig/compare/rig-tools-v0.48.0-rc.2...rig-tools-v0.48.0-rc.3) - 2026-12-21

### Added

- *(agent)* [**breaking**] run Cargo projects and compile inline Rust verbatim ([#3736](https://github.com/0xPlaygrounds/rig/pull/3736)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3739
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3737
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3731
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3727

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-tools-v0.47.0...rig-tools-v0.47.1) - 2026-11-24

### Other

- *(rig-basics, rig-tools)* tighten system prompt, framing, and tool descriptions ([#3447](https://github.com/0xPlaygrounds/rig/pull/3447)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-tools-v0.46.0...rig-tools-v0.47.0) - 2026-11-20

### Added

- *(tools,basics)* [**breaking**] remove the unused move tool and the checkpoint plugin ([#3048](https://github.com/0xPlaygrounds/rig/pull/3048)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(usage,helpers,budget)* [**breaking**] one agent tree's spend is counted, and an opt-in budget holds ([#2994](https://github.com/0xPlaygrounds/rig/pull/2994)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-tools, rig-tui)* paste JPEG and WebP images, and drops of several or percent-encoded image files ([#3383](https://github.com/0xPlaygrounds/rig/pull/3383)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools, rig-tui)* Ctrl+V says why it failed and pastes text, a drag says Copied ([#3378](https://github.com/0xPlaygrounds/rig/pull/3378)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- launcher, tools, plugin and memory bugs from the idiom audit (F5) ([#3365](https://github.com/0xPlaygrounds/rig/pull/3365)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3365
- minor bugs before the release: background jobs ended silently, refused lines after Ctrl+C, path prompts, @file notes to the model, Bevy-pin error ([#3332](https://github.com/0xPlaygrounds/rig/pull/3332)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3332
- *(rig-tools)* write no longer overwrites a file changed since the model read it ([#3331](https://github.com/0xPlaygrounds/rig/pull/3331)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* a watch the system cannot arm lists every second instead of going unavailable ([#3282](https://github.com/0xPlaygrounds/rig/pull/3282)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* report the files an edited ignore file hides or shows ([#3256](https://github.com/0xPlaygrounds/rig/pull/3256)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* give a directory moved into a watched tree its own ignore rules ([#3248](https://github.com/0xPlaygrounds/rig/pull/3248)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* a recursive watch reports the files of a directory moved into it ([#3240](https://github.com/0xPlaygrounds/rig/pull/3240)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* wrap the input at spaces, end a cut key-hint row in …, hang read and /help rows under their text ([#3231](https://github.com/0xPlaygrounds/rig/pull/3231)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* an existing private file's staged copy is never readable by others ([#3166](https://github.com/0xPlaygrounds/rig/pull/3166)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* a local watch of a relative path reports its events ([#3120](https://github.com/0xPlaygrounds/rig/pull/3120)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* remote writes refuse links, say a later mismatch proves nothing, and git listings hold only files there ([#3041](https://github.com/0xPlaygrounds/rig/pull/3041)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools,memory)* [**breaking**] a confined write never leaves its base, and a stale session save is refused ([#2999](https://github.com/0xPlaygrounds/rig/pull/2999)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui,tools)* the status line stays while typing, and a failed pipe read is told ([#2998](https://github.com/0xPlaygrounds/rig/pull/2998)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] every limit on asked work is a settings.toml key with a sensible default, and rig says what it changes ([#2995](https://github.com/0xPlaygrounds/rig/pull/2995)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2995
- *(tools)* [**breaking**] every child process has one owner, enforced by a lint ([#2970](https://github.com/0xPlaygrounds/rig/pull/2970)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] one run contract for every front; unknown input is refused out loud ([#2972](https://github.com/0xPlaygrounds/rig/pull/2972)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* [**breaking**] an @ reference attaches exactly the file that was picked ([#2962](https://github.com/0xPlaygrounds/rig/pull/2962)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* [**breaking**] tool results show what they found ([#2965](https://github.com/0xPlaygrounds/rig/pull/2965)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] callers use the existing helpers (R8) ([#3362](https://github.com/0xPlaygrounds/rig/pull/3362)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3362
- *(rig-ecs, rig-harness, rig-basics, rig-tools, rig-cli)* [**breaking**] one copy of each kernel and harness rule, and the shell's forwarding wrapper goes ([#3369](https://github.com/0xPlaygrounds/rig/pull/3369)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one copy of each duplicated rule in rig-tools, the launcher, MCP and the Claude plugin ([#3346](https://github.com/0xPlaygrounds/rig/pull/3346)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3346
- *(rig-core)* content accessors, to_text, json_in_text and Aside::read replace about 45 copies ([#3335](https://github.com/0xPlaygrounds/rig/pull/3335)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* [**breaking**] one listing rule for both watch backends, and typed watch events ([#3270](https://github.com/0xPlaygrounds/rig/pull/3270)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove duplicated tests, dead code and doc bloat across the workspace ([#3202](https://github.com/0xPlaygrounds/rig/pull/3202)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3202
- *(tools)* confinement on another machine compares path text and cannot see links there ([#3163](https://github.com/0xPlaygrounds/rig/pull/3163)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(deps)* update rmcp, bevy, base64, signal-hook, testcontainers, surrealdb, similar, sha2 and syn ([#3089](https://github.com/0xPlaygrounds/rig/pull/3089)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(redact)* [**breaking**] redaction is one optional plugin; secrets become placeholders a tool call can still use ([#2990](https://github.com/0xPlaygrounds/rig/pull/2990)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.46.0](https://github.com/0xPlaygrounds/rig/compare/v0.45.0...v0.46.0) - 2026-10-31

### Added

- *(acp)* rig acp, an ACP v1 front with a rig process per session, on rig-mcp-client ([#2948](https://github.com/0xPlaygrounds/rig/pull/2948)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* [**breaking**] shell commands run to their end, and a remote command stops with its call ([#2874](https://github.com/0xPlaygrounds/rig/pull/2874)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(agent)* [**breaking**] headless runs hear SIGTERM in any setup, stop when nobody reads, and leave no tool processes behind ([#2942](https://github.com/0xPlaygrounds/rig/pull/2942)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* [**breaking**] a tool path starting with ~ is in the home directory ([#2940](https://github.com/0xPlaygrounds/rig/pull/2940)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tools)* [**breaking**] read returns images, long lines can be read on, a clearer timeout hint ([#2913](https://github.com/0xPlaygrounds/rig/pull/2913)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tui)* [**breaking**] prompt history per project, the shown conversation's prompts first ([#2916](https://github.com/0xPlaygrounds/rig/pull/2916)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* [**breaking**] a failed message goes back into the input ([#2895](https://github.com/0xPlaygrounds/rig/pull/2895)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(corpus, tools, xtask)* shared policies, typed lookups ([#2898](https://github.com/0xPlaygrounds/rig/pull/2898)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.45.0](https://github.com/0xPlaygrounds/rig/compare/rig-tools-v0.44.0...rig-tools-v0.45.0) - 2026-10-19

### Added

- *(harness)* [**breaking**] beat Pi, part 4: fix what the benchmark found ([#2843](https://github.com/0xPlaygrounds/rig/pull/2843)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] beat Pi, part 1: fail closed, one fixed system prompt, keys redacted, /plugins, kernel tests ([#2838](https://github.com/0xPlaygrounds/rig/pull/2838)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* smaller defaults, whole color-coded transcript, syntax highlighting ([#2832](https://github.com/0xPlaygrounds/rig/pull/2832)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* [**breaking**] a thin coding agent over rig libraries, with rig-ecs and rig-tools ([#2771](https://github.com/0xPlaygrounds/rig/pull/2771)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-tools)* [**breaking**] triobench round 8: a read of part of a small remote file gets it whole so an edit after it is one call, an edit's reply shows the changed lines and a few around them ([#2860](https://github.com/0xPlaygrounds/rig/pull/2860)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* triobench round 6: shell output drops terminal escape codes, a cut keeps the first and last errors, a remote write cut off mid-way says whether it happened, an edit after a write is one call ([#2858](https://github.com/0xPlaygrounds/rig/pull/2858)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* triobench round 4: edits apply in order, an edit of a file seen whole is one transport call, a stopped command says how it was stopped ([#2857](https://github.com/0xPlaygrounds/rig/pull/2857)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* triobench round 3: one transport call per remote write, remote reads sent only their lines, killed commands name the signal ([#2855](https://github.com/0xPlaygrounds/rig/pull/2855)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-tools)* [**breaking**] triobench round 2: one transport call per remote file operation, a per-host cap and read retries, SIGTERM before SIGKILL, quiet calls, readable cuts, edit misses, long-line reads ([#2852](https://github.com/0xPlaygrounds/rig/pull/2852)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig)* [**breaking**] triobench round 1: subagent messages and reports, remote HOST:PATH paths, shell streams and cuts, search paths, OSC 133 turn marks ([#2849](https://github.com/0xPlaygrounds/rig/pull/2849)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] everything the pre-0.45 API review found ([#2848](https://github.com/0xPlaygrounds/rig/pull/2848)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2848

### Other

- *(rig-tools)* [**breaking**] the koh transport is koh exec HOST --sh, as koh/8 takes argv after -- ([#2850](https://github.com/0xPlaygrounds/rig/pull/2850)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* publish rig-ecs, rig-harness, rig-tools and the plugin crates (onto main) ([#2836](https://github.com/0xPlaygrounds/rig/pull/2836)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- faster, simpler, smaller rig (one PR) ([#2835](https://github.com/0xPlaygrounds/rig/pull/2835)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2835
- *(rig)* [**breaking**] measured performance pass on rig's libraries, with benchmarks ([#2796](https://github.com/0xPlaygrounds/rig/pull/2796)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
