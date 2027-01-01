# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.48.0](https://github.com/0xPlaygrounds/rig/compare/v0.47.2...v0.48.0) - 2026-12-31

### Added

- *(speech,vertexai)* add HTTP credential signing, streaming TTS, STT MIME/language, Google TTS, and Vertex headers/streaming/embeddings ([#3697](https://github.com/0xPlaygrounds/rig/pull/3697)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] one machine-to-link contract, Responses over WebSocket, and live voice over a WebSocket and WebRTC ([#3582](https://github.com/0xPlaygrounds/rig/pull/3582)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(live)* [**breaking**] rules every live voice call keeps, a search for calls that break them, and the bugs they led to ([#3865](https://github.com/0xPlaygrounds/rig/pull/3865)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] preserve tool images, session continuity and atomic saves without leaking diagnostics ([#3791](https://github.com/0xPlaygrounds/rig/pull/3791)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(effect, rig-agent, rig-ecs)* check custom effect kind at bind, dispatch, and ECS ([#3536](https://github.com/0xPlaygrounds/rig/pull/3536)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] give errors a type to act on and keep their cause ([#3940](https://github.com/0xPlaygrounds/rig/pull/3940)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] simplify Rig’s public type boundaries ([#3728](https://github.com/0xPlaygrounds/rig/pull/3728)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- freeze stopped turn answers once and finish perf cleanup ([#3685](https://github.com/0xPlaygrounds/rig/pull/3685)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cassette)* eliminate quadratic local-id canonicalization and replay value allocations ([#3661](https://github.com/0xPlaygrounds/rig/pull/3661)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] rename rig_core::session::Session to LinkSession ([#3648](https://github.com/0xPlaygrounds/rig/pull/3648)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cassette)* typed recording fixture, shared replay verdict, exhaustive scrub, and JSONL tail safety ([#3629](https://github.com/0xPlaygrounds/rig/pull/3629)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-http, rig-reqwest, rig-core)* [**breaking**] unify HttpClientExt to one status-as-data send method ([#3616](https://github.com/0xPlaygrounds/rig/pull/3616)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cassette)* simplify state machines, lift http lint allow, and fix 6 bugs ([#3609](https://github.com/0xPlaygrounds/rig/pull/3609)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(effect)* [**breaking**] implement Family on request types and remove family markers ([#3555](https://github.com/0xPlaygrounds/rig/pull/3555)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cassette)* parse replay interactions once at load ([#3539](https://github.com/0xPlaygrounds/rig/pull/3539)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] collapse RowGap into RowDiff ([#3530](https://github.com/0xPlaygrounds/rig/pull/3530)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-http)* [**breaking**] inline RecordedSseEvent into SseBatch ([#3529](https://github.com/0xPlaygrounds/rig/pull/3529)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] delete the unread Serve::Family, Served and family::Dynamic ([#3512](https://github.com/0xPlaygrounds/rig/pull/3512)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] read a handler key's parts from the key itself (drop KeyParts) ([#3511](https://github.com/0xPlaygrounds/rig/pull/3511)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

## [0.48.0-rc.4](https://github.com/0xPlaygrounds/rig/compare/rig-cassette-v0.48.0-rc.3...rig-cassette-v0.48.0-rc.4) - 2026-12-30

### Added

- *(catalog)* [**breaking**] refresh from models.dev (Claude Opus 5.6, Claude Sonnet 5.6, Gemini Helium) ([#3808](https://github.com/0xPlaygrounds/rig/pull/3808)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(live)* hold tool results through long speech and report Gemini voiceActivity ([#3876](https://github.com/0xPlaygrounds/rig/pull/3876)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(live)* [**breaking**] rules every live voice call keeps, a search for calls that break them, and the bugs they led to ([#3865](https://github.com/0xPlaygrounds/rig/pull/3865)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(chatgpt)* send the output schema ([#3858](https://github.com/0xPlaygrounds/rig/pull/3858)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] preserve typed decisions and live reply and receipt ownership ([#3792](https://github.com/0xPlaygrounds/rig/pull/3792)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] preserve tool images, session continuity and atomic saves without leaking diagnostics ([#3791](https://github.com/0xPlaygrounds/rig/pull/3791)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3791
- [**breaking**] stabilize RC4 persistence, tool values and provider protocols ([#3789](https://github.com/0xPlaygrounds/rig/pull/3789)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3789

### Other

- *(rig-agent)* [**breaking**] a streamed reply's calls are judged once it is whole ([#3956](https://github.com/0xPlaygrounds/rig/pull/3956)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] give errors a type to act on and keep their cause ([#3940](https://github.com/0xPlaygrounds/rig/pull/3940)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3940
- *(live-fakes)* the refused Realtime turn, and docs on when to act on a tool call ([#3939](https://github.com/0xPlaygrounds/rig/pull/3939)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove duplicated code and redundant public API ([#3934](https://github.com/0xPlaygrounds/rig/pull/3934)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3934
- [**breaking**] rename rig-stores, rig-desktop and rig-workflow for what they hold ([#3897](https://github.com/0xPlaygrounds/rig/pull/3897)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3897
- [**breaking**] group optional plugins and vector stores into feature-gated crates ([#3890](https://github.com/0xPlaygrounds/rig/pull/3890)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3890
- [**breaking**] one owner for each fact, and types that cannot hold the wrong state ([#3887](https://github.com/0xPlaygrounds/rig/pull/3887)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3887
- one owner for each duplicated fact, and 32 bug fixes ([#3856](https://github.com/0xPlaygrounds/rig/pull/3856)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3856

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.3](https://github.com/0xPlaygrounds/rig/compare/rig-cassette-v0.48.0-rc.2...rig-cassette-v0.48.0-rc.3) - 2026-12-21

### Other

- unify model identity, erase single attempts, and unify DynModel policy/fallback ([#3752](https://github.com/0xPlaygrounds/rig/pull/3752)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3752
- shard broad test runs 3-way, parallelize cassette safety, and align clippy caches ([#3755](https://github.com/0xPlaygrounds/rig/pull/3755)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3755
- deduplicate cassette provider suites, openai/gemini internals, and rig-agent test harnesses (-16.7k lines) ([#3754](https://github.com/0xPlaygrounds/rig/pull/3754)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3754
- simplify execution and durable tool handoff across Rig ([#3739](https://github.com/0xPlaygrounds/rig/pull/3739)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3739
- simplify Rig from application workflows to execution primitives ([#3737](https://github.com/0xPlaygrounds/rig/pull/3737)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3737
- [**breaking**] simplify Rig across application and execution boundaries ([#3735](https://github.com/0xPlaygrounds/rig/pull/3735)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3735
- [**breaking**] simplify production inference, execution and replay across Rig ([#3731](https://github.com/0xPlaygrounds/rig/pull/3731)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3731
- [**breaking**] simplify Rig’s public type boundaries ([#3728](https://github.com/0xPlaygrounds/rig/pull/3728)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3728
- [**breaking**] remove standalone Rust type aliases across Rig ([#3727](https://github.com/0xPlaygrounds/rig/pull/3727)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3727
- [**breaking**] simplify Rig’s public API and execution model ([#3721](https://github.com/0xPlaygrounds/rig/pull/3721)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3721

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.48.0-rc.2](https://github.com/0xPlaygrounds/rig/compare/rig-cassette-v0.48.0-rc.1...rig-cassette-v0.48.0-rc.2) - 2026-12-13

### Other

- *(live)* held-out v0.48 surface redesign (startup language, ready audio, transcript identity, shared admission) ([#3711](https://github.com/0xPlaygrounds/rig/pull/3711)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.47.1](https://github.com/0xPlaygrounds/rig/compare/rig-cassette-v0.47.0...rig-cassette-v0.47.1) - 2026-11-25

### Other

- release v0.47.1 ([#3442](https://github.com/0xPlaygrounds/rig/pull/3442)) (by [github-actions[bot]](https://github.com/github-actions[bot])) - #3442

### Contributors

* [github-actions[bot]](https://github.com/github-actions[bot])
## [0.47.0](https://github.com/0xPlaygrounds/rig/compare/rig-cassette-v0.46.0...rig-cassette-v0.47.0) - 2026-11-20

### Added

- *(typesafeai)* send OpenRouter provider preferences from JevConfig ([#3118](https://github.com/0xPlaygrounds/rig/pull/3118)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-core)* read the catalog and effect logs under serde_json/arbitrary_precision ([#3414](https://github.com/0xPlaygrounds/rig/pull/3414)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- launcher, tools, plugin and memory bugs from the idiom audit (F5) ([#3365](https://github.com/0xPlaygrounds/rig/pull/3365)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3365
- *(rig-agent)* [**breaking**] eight bugs from the idiom audit (ChatBot EOF, hook observes, denied disposition, ...) ([#3364](https://github.com/0xPlaygrounds/rig/pull/3364)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-agent)* [**breaking**] a tool call cut at the output limit is answered as cut off, never run ([#3300](https://github.com/0xPlaygrounds/rig/pull/3300)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* a tool call the provider's stream closed unfinished is one of the reply's unfinished calls ([#3298](https://github.com/0xPlaygrounds/rig/pull/3298)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(gemini)* send the API key in the x-goog-api-key header, never in the URL ([#3111](https://github.com/0xPlaygrounds/rig/pull/3111)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(gemini)* replace expired shared-prefix caches, spare replacements from late cache callbacks, batch embeddings by 100, send transcription prompt and language ([#3096](https://github.com/0xPlaygrounds/rig/pull/3096)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cassette)* xAI recordings send `store: false` on Responses requests ([#3090](https://github.com/0xPlaygrounds/rig/pull/3090)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] schema runs fail on answers that miss the schema, and gateway Claude ids take the model's facts ([#3050](https://github.com/0xPlaygrounds/rig/pull/3050)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3050
- *(cassette,xtask,test-support)* scrub team ids, price one-hour cache writes, close the guard's and registry's gaps ([#3045](https://github.com/0xPlaygrounds/rig/pull/3045)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(ci)* main builds again after #3005 and #3014 crossed ([#3040](https://github.com/0xPlaygrounds/rig/pull/3040)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(usage,budget)* [**breaking**] model calls ended by a stop count toward spend and the budget ([#3003](https://github.com/0xPlaygrounds/rig/pull/3003)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(io)* [**breaking**] input and output are bounded; a stop is never blocked by output ([#2974](https://github.com/0xPlaygrounds/rig/pull/2974)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(models)* [**breaking**] only an explicit choice becomes the default; /model offers only models that answer ([#2973](https://github.com/0xPlaygrounds/rig/pull/2973)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(http)* [**breaking**] an error keeps its retry class from where it was made ([#2969](https://github.com/0xPlaygrounds/rig/pull/2969)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- *(rig-agent)* [**breaking**] one run setup, one response identity, one turn state; drop test-only API ([#3367](https://github.com/0xPlaygrounds/rig/pull/3367)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] callers use the existing helpers (R8) ([#3362](https://github.com/0xPlaygrounds/rig/pull/3362)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3362
- *(rig-core)* [**breaking**] drop rig-core surface only tests call, RunId as a plain newtype ([#3358](https://github.com/0xPlaygrounds/rig/pull/3358)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] one public path for the shared sign-in types ([#3356](https://github.com/0xPlaygrounds/rig/pull/3356)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-basics, rig-harness, rig-core)* [**breaking**] dedup the harness and rig-basics helpers ([#3347](https://github.com/0xPlaygrounds/rig/pull/3347)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] drop the dependency-free audio and image cargo features ([#3351](https://github.com/0xPlaygrounds/rig/pull/3351)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] Cohere chat is two explicit wires, as Ollama's is ([#3348](https://github.com/0xPlaygrounds/rig/pull/3348)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] OpenAI provider leftovers: one usage rule, serde tags instead of tag enums, shared cost and tier rules ([#3338](https://github.com/0xPlaygrounds/rig/pull/3338)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove harness, memory and cassette surface only tests used, and merge rig-memory's repeated rules ([#3337](https://github.com/0xPlaygrounds/rig/pull/3337)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3337
- *(rig-agent)* [**breaking**] one ChatBot, PreparedRequest holds its CompletionRequest, drop test-only API ([#3344](https://github.com/0xPlaygrounds/rig/pull/3344)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] one Gemini replay target, shared listing and verify wires, Copilot on the dialect listing ([#3339](https://github.com/0xPlaygrounds/rig/pull/3339)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* one copy each of small internal rules; one poison-tolerant lock per crate ([#3343](https://github.com/0xPlaygrounds/rig/pull/3343)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-http)* [**breaking**] HttpClientExt takes and returns Bytes; dead rig-http and rig-core surface ([#3341](https://github.com/0xPlaygrounds/rig/pull/3341)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* content accessors, to_text, json_in_text and Aside::read replace about 45 copies ([#3335](https://github.com/0xPlaygrounds/rig/pull/3335)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] move CacheCost and CacheRates to rig-test-support ([#3333](https://github.com/0xPlaygrounds/rig/pull/3333)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(core)* [**breaking**] rename message::Document to DocumentContent ([#3242](https://github.com/0xPlaygrounds/rig/pull/3242)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove duplicated tests, dead code and doc bloat across the workspace ([#3202](https://github.com/0xPlaygrounds/rig/pull/3202)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3202
- [**breaking**] PRs run what the change can break, one test binary per crate, one required check ([#3014](https://github.com/0xPlaygrounds/rig/pull/3014)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #3014
- *(redact)* [**breaking**] redaction is one optional plugin; secrets become placeholders a tool call can still use ([#2990](https://github.com/0xPlaygrounds/rig/pull/2990)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.46.0](https://github.com/0xPlaygrounds/rig/compare/v0.45.0...v0.46.0) - 2026-10-31

### Added

- *(rig-traffic)* record every provider HTTP exchange, on rig-cassette's engine ([#2893](https://github.com/0xPlaygrounds/rig/pull/2893)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(core)* [**breaking**] stop forcing serde_json features ([#2934](https://github.com/0xPlaygrounds/rig/pull/2934)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(chatgpt, tui)* ask ChatGPT for a reasoning summary, draw reasoning as markdown ([#2912](https://github.com/0xPlaygrounds/rig/pull/2912)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* a 64k output budget, unknown-tool feedback, honest failed summaries, ordered headless JSON ([#2894](https://github.com/0xPlaygrounds/rig/pull/2894)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.45.0](https://github.com/0xPlaygrounds/rig/compare/rig-cassette-v0.44.0...rig-cassette-v0.45.0) - 2026-10-19

### Added

- *(harness)* [**breaking**] beat Pi, part 2: deletions, forks are agents, one recovery path, Esc stops subagents ([#2841](https://github.com/0xPlaygrounds/rig/pull/2841)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(harness)* [**breaking**] beat Pi, part 1: fail closed, one fixed system prompt, keys redacted, /plugins, kernel tests ([#2838](https://github.com/0xPlaygrounds/rig/pull/2838)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(gemini)* Gemini 3 image, text-to-speech, current deep research ([#2809](https://github.com/0xPlaygrounds/rig/pull/2809)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(auth)* pluggable token storage ([#2815](https://github.com/0xPlaygrounds/rig/pull/2815)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(transcription)* segments, word timings and speakers ([#2814](https://github.com/0xPlaygrounds/rig/pull/2814)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-harness)* [**breaking**] a thin coding agent over rig libraries, with rig-ecs and rig-tools ([#2771](https://github.com/0xPlaygrounds/rig/pull/2771)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* [**breaking**] stream tool items as a projection of committed history ([#2763](https://github.com/0xPlaygrounds/rig/pull/2763)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- [**breaking**] everything the pre-0.45 API review found ([#2848](https://github.com/0xPlaygrounds/rig/pull/2848)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2848
- [**breaking**] API review follow-up: defects, async storage, restored capabilities ([#2845](https://github.com/0xPlaygrounds/rig/pull/2845)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2845
- *(rig-typesafeai)* [**breaking**] read OpenRouter's numeric usage.cost instead of failing the reply ([#2800](https://github.com/0xPlaygrounds/rig/pull/2800)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(catalog)* [**breaking**] overrides reach every wire, one lookup and reference rule, connect from the environment ([#2769](https://github.com/0xPlaygrounds/rig/pull/2769)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-agent)* [**breaking**] runs survive a restart at any point: one answer owner, resumable in-flight steps, executable-only CallTools ([#2762](https://github.com/0xPlaygrounds/rig/pull/2762)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] one TurnPolicy per model turn owns its tool choice; Skip, hooks and the ECS checks read it ([#2757](https://github.com/0xPlaygrounds/rig/pull/2757)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2757
- *(rig-core)* [**breaking**] one meaning for a document's text on every wire (DocumentSourceKind::String becomes DocumentData::Text) ([#2754](https://github.com/0xPlaygrounds/rig/pull/2754)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(core)* classify an in-band provider error envelope in one place ([#2758](https://github.com/0xPlaygrounds/rig/pull/2758)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(observe)* [**breaking**] observe usage once, from the usage the decoder normalized ([#2755](https://github.com/0xPlaygrounds/rig/pull/2755)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] remove the coverage gate ([#2837](https://github.com/0xPlaygrounds/rig/pull/2837)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2837
- faster, simpler, smaller rig (one PR) ([#2835](https://github.com/0xPlaygrounds/rig/pull/2835)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2835
- *(rig)* [**breaking**] measured performance pass on rig's libraries, with benchmarks ([#2796](https://github.com/0xPlaygrounds/rig/pull/2796)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] remove the rig-ecs crate and its tests, goldens and fixtures ([#2761](https://github.com/0xPlaygrounds/rig/pull/2761)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2761

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
## [0.44.0](https://github.com/0xPlaygrounds/rig/compare/rig-cassette-v0.43.0...rig-cassette-v0.44.0) - 2026-10-07

### Added

- typed generation options, model catalog, provider extensions and normalized replies ([#2750](https://github.com/0xPlaygrounds/rig/pull/2750)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2750
- *(ollama)* [**breaking**] native `/api/chat` route with `options`, `num_ctx`, `keep_alive`, `think` and the inline `<think>` split ([#2730](https://github.com/0xPlaygrounds/rig/pull/2730)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cohere)* [**breaking**] native documents, citations and tool_plan ([#2729](https://github.com/0xPlaygrounds/rig/pull/2729)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-agent)* [**breaking**] offer malformed tool arguments to the invalid-call hook and bound their retries ([#2727](https://github.com/0xPlaygrounds/rig/pull/2727)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] stream tool-call arguments as they arrive ([#2721](https://github.com/0xPlaygrounds/rig/pull/2721)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2721
- *(rig-cassette)* add non-panicking try_start_at and try_finish ([#2701](https://github.com/0xPlaygrounds/rig/pull/2701)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Fixed

- *(rig-agent)* [**breaking**] RunSpec carries accept_unknown_finish_reasons; one clearable malformed-call limit; RunSpec::default matches new ([#2733](https://github.com/0xPlaygrounds/rig/pull/2733)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(telemetry)* record streaming as gen_ai.request.stream, not an operation ([#2724](https://github.com/0xPlaygrounds/rig/pull/2724)) (by [mateobelanger](https://github.com/mateobelanger))
- [**breaking**] unknown finish reasons are one outcome, a caller's choice, and never silent ([#2726](https://github.com/0xPlaygrounds/rig/pull/2726)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2726
- deserialize StreamEvent and MultiTurnStreamItem again ([#2723](https://github.com/0xPlaygrounds/rig/pull/2723)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2723

### Other

- [**breaking**] non-exhaustive enums that are expected to grow ([#2735](https://github.com/0xPlaygrounds/rig/pull/2735)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2735
- shape-matched cassettes, encoder snapshots, and a coverage gate ([#2720](https://github.com/0xPlaygrounds/rig/pull/2720)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2720
- *(message)* [**breaking**] item-shaped assistant history with provenance ([#2713](https://github.com/0xPlaygrounds/rig/pull/2713)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(agent)* [**breaking**] derive PromptResponse output from content, tighten extractor ([#2690](https://github.com/0xPlaygrounds/rig/pull/2690)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(vector_store)* [**breaking**] named VectorStoreIndex search results ([#2688](https://github.com/0xPlaygrounds/rig/pull/2688)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] type tool definition and tool choice names as ToolName ([#2689](https://github.com/0xPlaygrounds/rig/pull/2689)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2689
- *(ecs)* [**breaking**] typed checkpoint save/restore errors ([#2692](https://github.com/0xPlaygrounds/rig/pull/2692)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(vector_store)* [**breaking**] tighten the VectorSearchRequest surface ([#2683](https://github.com/0xPlaygrounds/rig/pull/2683)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] consistent media content constructors ([#2685](https://github.com/0xPlaygrounds/rig/pull/2685)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2685
- *(agent)* [**breaking**] plain run results and streamed tool results ([#2686](https://github.com/0xPlaygrounds/rig/pull/2686)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- leftovers sweep (bedrock text helper, derive trybuild, one-impl traits) ([#2680](https://github.com/0xPlaygrounds/rig/pull/2680)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2680
- *(rig-cassette)* one scripted long-loop suite instead of five ([#2678](https://github.com/0xPlaygrounds/rig/pull/2678)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(ecs)* [**breaking**] one request-assembly pass and no hand-kept mirrors in rig-ecs ([#2672](https://github.com/0xPlaygrounds/rig/pull/2672)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-cassette)* one scripted ECS fault suite instead of six ([#2671](https://github.com/0xPlaygrounds/rig/pull/2671)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(openrouter)* [**breaking**] read OpenRouter replies through OpenAI's chat types ([#2664](https://github.com/0xPlaygrounds/rig/pull/2664)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] read DeepSeek and Mistral replies through OpenAI's chat types ([#2661](https://github.com/0xPlaygrounds/rig/pull/2661)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2661
- [**breaking**] share structured-output policy between rig-agent and rig-ecs ([#2660](https://github.com/0xPlaygrounds/rig/pull/2660)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2660
- *(test-utils)* one tracing capture layer for span and event assertions ([#2659](https://github.com/0xPlaygrounds/rig/pull/2659)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] drop mirror types kept in step by hand-written conversions ([#2656](https://github.com/0xPlaygrounds/rig/pull/2656)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2656
- *(rig-agent)* [**breaking**] one agent-run error type that keeps what it knows ([#2644](https://github.com/0xPlaygrounds/rig/pull/2644)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
* [mateobelanger](https://github.com/mateobelanger)
## [0.43.0](https://github.com/0xPlaygrounds/rig/compare/rig-cassette-v0.0.1...rig-cassette-v0.43.0) - 2026-09-30

### Added

- *(providers)* base support for the new Anthropic and OpenAI models ([#2632](https://github.com/0xPlaygrounds/rig/pull/2632)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(gemini)* automatic explicit caching for long runs ([#2628](https://github.com/0xPlaygrounds/rig/pull/2628)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cassette)* [**breaking**] refuse account failures and stored state, keep failed attempts, and move recording tooling into xtask ([#2587](https://github.com/0xPlaygrounds/rig/pull/2587)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(core)* [**breaking**] signature slots, upstream reasoning provenance and the legacy fixture corpus ([#2580](https://github.com/0xPlaygrounds/rig/pull/2580)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(core)* [**breaking**] stateful handle round-trips and reasoning provenance ([#2578](https://github.com/0xPlaygrounds/rig/pull/2578)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cassette)* [**breaking**] record provider-opaque fields verbatim ([#2577](https://github.com/0xPlaygrounds/rig/pull/2577)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cassette)* skip non-recordable tests during live re-recording ([#2556](https://github.com/0xPlaygrounds/rig/pull/2556)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(ecs)* add durable tool-turn checkpoint boundaries ([#2514](https://github.com/0xPlaygrounds/rig/pull/2514)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] the effect-bus critical path — one protocol, one channel, typed views ([#2443](https://github.com/0xPlaygrounds/rig/pull/2443)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2443

### Fixed

- *(openai)* preserve assistant message phase across streamed and multi-message turns ([#2639](https://github.com/0xPlaygrounds/rig/pull/2639)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- pre-0.43 release fixes (docs.rs, opt-in rig::cassette, rust-version, READMEs) ([#2638](https://github.com/0xPlaygrounds/rig/pull/2638)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2638
- *(openai)* preserve reasoning and citations across response decoding ([#2636](https://github.com/0xPlaygrounds/rig/pull/2636)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(usage)* [**breaking**] one meaning for Usage on every provider ([#2631](https://github.com/0xPlaygrounds/rig/pull/2631)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- repair eleven downstream consumer conformance defects ([#2561](https://github.com/0xPlaygrounds/rig/pull/2561)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2561
- *(rig-cassette)* restore start_at and checkpoint_recording for consumers that stage candidates ([#2498](https://github.com/0xPlaygrounds/rig/pull/2498)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Other

- [**breaking**] replace NonEmpty<T> with Vec<T>, check empty turns at the request boundary ([#2640](https://github.com/0xPlaygrounds/rig/pull/2640)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2640
- *(caching)* long-run cache coverage for realistic workloads on GPT-6 and Claude Opus 5 ([#2633](https://github.com/0xPlaygrounds/rig/pull/2633)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] the driver alone writes provider, request id and raw ([#2626](https://github.com/0xPlaygrounds/rig/pull/2626)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cache)* long-run cache proof and one cache cost report across providers ([#2629](https://github.com/0xPlaygrounds/rig/pull/2629)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] archimpro — one typed decoder and one fold per wire ([#2617](https://github.com/0xPlaygrounds/rig/pull/2617)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2617
- *(rig-core)* [**breaking**] a smaller model layer (Operation, Fold, Wire, Decoder, Transport) ([#2613](https://github.com/0xPlaygrounds/rig/pull/2613)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- [**breaking**] provider clients own their transport; conversations use plain values ([#2611](https://github.com/0xPlaygrounds/rig/pull/2611)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2611
- *(rig-core)* [**breaking**] classify every request-building failure as a request error ([#2586](https://github.com/0xPlaygrounds/rig/pull/2586)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] standardize modality request builders and unify GenAI spans ([#2583](https://github.com/0xPlaygrounds/rig/pull/2583)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(rig-core)* [**breaking**] unify provider operation errors ([#2582](https://github.com/0xPlaygrounds/rig/pull/2582)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cassette)* guard history round-trips and fix Groq and Ollama replay ([#2576](https://github.com/0xPlaygrounds/rig/pull/2576)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cassette)* cover long native ECS tasks and cache accounting ([#2573](https://github.com/0xPlaygrounds/rig/pull/2573)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(ecs)* pin every native cell to its own world golden ([#2572](https://github.com/0xPlaygrounds/rig/pull/2572)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(tests)* stop comparing effect logs across runtimes in the ECS parity harness ([#2571](https://github.com/0xPlaygrounds/rig/pull/2571)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- simplify production comments and preserve contract rationale ([#2568](https://github.com/0xPlaygrounds/rig/pull/2568)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2568
- [**breaking**] establish host-owned assembly and execution lifetimes ([#2567](https://github.com/0xPlaygrounds/rig/pull/2567)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2567
- [**breaking**] remove backwards-compatibility shims and rename aliases ([#2557](https://github.com/0xPlaygrounds/rig/pull/2557)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2557
- [**breaking**] consolidate record/replay in rig-cassette ([#2552](https://github.com/0xPlaygrounds/rig/pull/2552)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2552
- *(tests)* one cassette response-header reader, one raw-capture harness ([#2549](https://github.com/0xPlaygrounds/rig/pull/2549)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- Reduce test-suite compilation and duplicated fixtures ([#2518](https://github.com/0xPlaygrounds/rig/pull/2518)) (by [gold-silver-copper](https://github.com/gold-silver-copper)) - #2518
- *(ecs)* the ECS contract under faults on six wires — setup, retryable statuses, truncated and error-bearing streams, refusals, failing tools, stops, scenes ([#2503](https://github.com/0xPlaygrounds/rig/pull/2503)) (by [gold-silver-copper](https://github.com/gold-silver-copper))
- *(cassette)* make rig-cassette publishable ([#2497](https://github.com/0xPlaygrounds/rig/pull/2497)) (by [gold-silver-copper](https://github.com/gold-silver-copper))

### Contributors

* [gold-silver-copper](https://github.com/gold-silver-copper)
