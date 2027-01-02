# Development verification

`xtask/src/verify/checks.rs` defines the available checks shared by CI and
the optional local planner. Review the diff, push when authorized, and let
GitHub PR CI build and test. Monitor checks for the exact PR head SHA.
Do not duplicate CI before pushing.

Run local builds or tests only when explicitly requested. For local debugging,
see [Local builds](#local-builds) or use the optional planner commands below.
`--affected` leaves Docker and macOS jobs to CI. Add `--dry-run` to see the
selection without running the checks.

```sh
cargo xtask verify --affected --base origin/main   # run selected local checks
cargo xtask verify --plan --base origin/main       # print the plan CI would run
cargo xtask verify --full                          # every check; assess its cost first
cargo xtask verify --check core-all                # one check by id, in full
```

Every selected check executes, every time; nothing is reused or recorded
between runs. Locally a failed step stops the run and prints which checks did
not run; a CI job runs each of its selected checks and fails naming every
failed one.
Verification always replays cassettes (`RIG_PROVIDER_TEST_MODE=replay`), never
records, and never regenerates goldens.

## Choosing a focused check

For explicitly requested local debugging:

| Change | Useful local evidence |
| --- | --- |
| Documentation or agent instructions only | Full diff, relative links, and consistency with the referenced code/configuration; no Rust build |
| Test implementation | Run the affected tests; use package-scoped Clippy for new lint-sensitive patterns |
| Public API or feature boundary | Focused behavior test and compilation of known consumers in the affected configuration |
| Target-specific implementation | Inspect both branches; check the affected target when available, and distinguish source review from executed checks |
| CI failure | Read the failed job's diagnostics, fix the cause, then run the narrow owning check |

These are selection guidelines, not a checklist to run in full. Command recipes
and test-specific pitfalls live in [tests/README.md](tests/README.md#core-tests).
Serialize Cargo commands sharing a target directory unless they can make real
progress independently; concurrent commands often just wait for the build lock.

## Reading CI failures

Start with check names and status on the current PR head, then inspect only
failed-job diagnostics and enough surrounding context to understand the failure.
Retain the fetched log outside the repository; search it instead of repeatedly
fetching or printing the entire workflow log.

If `gh run view --log-failed` cannot read a completed job while its workflow is
still running, fetch that job directly:

```sh
gh api repos/0xPlaygrounds/rig/actions/jobs/JOB_ID/logs
```

Capture the response before extracting diagnostics; replace `JOB_ID` with the
failed job's ID. A truncated log is not evidence that later errors are absent.

## What the plan selects

`xtask/src/verify/plan.rs` reads the diff from the merge base of `--base`
(staged, unstaged and untracked files) and the workspace's `cargo metadata`:

- Each changed path belongs to the package whose directory holds it; the
  facade owns only `src/`, `tests/`, `benches/` and `README.md` at the root.
  A path in no package, or a shared input, runs every check in full. Markdown
  files at the root (but README.md), `docs/` and `prompts/` run only the tree
  guards. Workspace packages under `test-support/` follow normal ownership;
  the standalone crates (the arbitrary-precision fixture and
  `plugins/rig-voice` and `plugins/rig-servo`) each select the check that builds them, and
  an edit to their `Cargo.toml` also selects the dependency floors and every
  compile guard, as a member manifest does.
- The root `Cargo.toml` is compared with its merge-base version. Edits to
  workspace dependency entries select the members that inherit them; edits
  to facade-owned tables select the facade. Both select dependency floors
  and compile guards. Whitespace and comments alone do not select packages.
  Other changes, including release versions and workspace-wide settings,
  or a failed manifest comparison run the full plan.
- A `Cargo.lock` change selects dependency floors and treats changed workspace
  entries and workspace users of changed external entries as changed packages.
  To find users, the plan walks both lockfiles by package name and deliberately
  overestimates which packages are affected. As with member manifest changes,
  the merge queue's full plan covers feature-unification effects.
  An unreadable or invalid lockfile, or a format version change, runs the full plan.
- The tests (`tests`), doctests, docs and Clippy run over every package that
  can observe a changed one: a changed package with all its features; any
  other package with its default features plus each feature that brings in a
  package depending on a changed one, or adds features to a changed package.
  Dev-dependencies count for a package's own tests only, never transitively.
  Clippy enables every feature of each selected plugin bundle in `EACH_FEATURE`
  for both the all-targets and the headless pass.
- `tests` never compiles a vector store (`plan::STORES`): it drops every
  feature that brings one in, and leaves out the examples that declare no
  test, which Clippy compiles instead. The stores' own tests run with the
  Docker suites in `service-tests`, so a vector-store change runs the store's
  tests in the `stable / services` job, with that store's suite of
  `rig-service-tests` when it has one (surrealdb, milvus, helixdb, s3vectors
  and fastembed have none), and the facade's default tests in `tests`.
  In `rig-vector-stores`, changes confined to `src/<feature>/` select just that
  store and the suites enabling it. Keep shared code outside those folders.
  Edits across modules or to shared files keep the whole package selected.
  See [Adding a store](crates/rig-vector-stores/README.md#adding-a-store) and
  [Adding a plugin](plugins/rig-plugins/README.md#adding-a-plugin).
- `doctests` runs over the packages and features `tests` runs, so the cache
  `stable / test` saves covers it: no store, no store feature, nor
  rig-derive, whose doctests run in `derive`. `cargo test --doc` skips the
  packages with no library, and an example with a library counts as tested.
  The stores' doctests run in `store-doctests` in the `stable / services`
  job, over exactly the packages and features `service-tests` builds, so
  they reuse its build. A facade doctest gated on a store feature runs
  nowhere.
- A package whose sources name a path outside it (`"../rig-cassette/fixtures"`
  from its manifest directory, or an `include_str!`) reads it: a change there
  runs that package's own tests with all features.
- Every other check names what it builds in `plan::builds` and runs when one
  of those packages compiles a changed one. A member manifest also selects the
  dependency floors and the compile guards.

The PR plan is an approximation the full plan completes: a consumer's own
code behind a feature that brings in nothing the change touches (rig-core's
`pdf`, say, for a rig-http change) is linted on the merge queue, not on the
PR. The merge queue, the nightly schedule, manual dispatch and every push to
`main` run the full plan. A source-only change that starts using an API newer
than a declared floor is caught there rather than on its own PR; that tradeoff
is deliberate.

## Local builds

- For focused tests, use `cargo nextest run --locked --profile local -p <crate> [filter]`.
  The `local` profile has no retries, stops at the first failure, and
  skips the service suites and the trybuild cases (`--ignore-default-filter`
  runs them). The nested-Cargo builds are `guard-*` checks: the facade's
  runs its fixture's `cargo check`s directly, and the others are `#[ignore]`d
  tests their check runs with `--run-ignored only`. `guard-each-feature`
  builds each feature of the packages in `EACH_FEATURE`
  (`xtask/src/verify/checks.rs`) alone; list a crate there when its optional
  parts are features.
- The dev profile keeps line tables for workspace code and no debuginfo for
  dependencies. For a debugger, add `--config 'profile.dev.debug=true' --config
  'profile.dev.package."*".debug=true'`; `CARGO_PROFILE_DEV_DEBUG` alone does
  not reach dependencies.
- Keep incremental compilation on; CI sets `CARGO_INCREMENTAL=0` because its
  runners start fresh.
- Worktrees of this repository can share one target directory: set
  `build.target-dir` in a `.cargo/config.toml` above them. Dependencies then
  build once instead of once per worktree; builds that run at the same time
  wait on the directory's lock.
- Give rust-analyzer its own target directory
  (`rust-analyzer.cargo.targetDir: true`) so it does not hold that lock while
  you build.
- On macOS, add your terminal to System Settings > Privacy & Security >
  Developer Tools; otherwise each new test binary is scanned on its first run.

## The kernel laws

`crates/rig-ecs/tests/laws` plays cases drawn from seeds on the kernel and holds
its laws; a failure prints the seed and the shortest case that breaks the law.

- Replay seed 1234: `RIG_LAWS_FROM=1234 RIG_LAWS_SEEDS=1 cargo nextest run --locked -p rig-ecs --test laws every_law_holds_in_runs`.
- Search longer: `RIG_LAWS_SEEDS=100000 cargo nextest run --locked --profile laws --cargo-profile laws -p rig-ecs --test laws`.
- Pin a case: paste the printed shortest case into `pinned()` in `seeded.rs`, with a comment on what broke.
- `kernel-laws` runs on a PR that changes what rig-ecs is built from, with the
  number of seeds in `xtask/src/verify/checks.rs`; `kernel-laws.yaml` searches fresh seeds each night and blocks no merge.

## Prerequisites

The repository toolchain (`rust-toolchain.toml`), nextest (0.9.130 or newer,
for the profile inheritance in `.config/nextest.toml` and the thread count it
gives tests), Clippy, rustfmt, protoc, Docker for the
storage suites, Node, wasm-bindgen-test-runner at the lock file's
`wasm-bindgen` version, and Python 3.12+ for the floor checker and its
isolation tests. The planner probes for what the selected checks need before
compiling anything; a missing tool is a failed run.

## Hosted CI

- `ci.yaml`, the gate: a plan job (`verify --plan`) and one job per group of
  checks (`checks::job`): guards, the release-document freeze, the runtime
  suite (`stable / test`, split into three nextest hash partitions when it runs
  the facade or rig-cassette, each shard building the same scope), the Docker
  suites (`stable / services`), the
  cross-crate tripwires (`stable / test guards`), the effect corpus, the
  compile guards, doctests, docs, Clippy, the default-feature type check, the
  wasm checks, kernel-only rig-ecs, the kernel laws, the dependency floors and
  macOS. Each job
  runs `cargo xtask verify --job <id>`, and is skipped when the plan selects
  none of its checks. `stable / required` fails unless every planned job
  succeeded and every other job was skipped: it is the one context branch
  protection and the merge queue require. A manual dispatch with a `base`
  input runs the plan a PR from that branch into `base` would get.
- `cd.yaml`: the full gate on every push to `main`, then release-plz. Only
  these pushes save caches; PRs restore their base branch's entries.
  Jobs that cache run rust-cache at job level, so a failed or cancelled job
  saves nothing. Only the jobs on or near the slowest path cache, to stay
  within the repository's 10 GB. A toolchain or manifest change saves a new
  generation of entries beside the old one, and GitHub evicts the least
  recently accessed entries, the old generation's, once the total passes
  10 GB.

Each package links its integration tests into one binary, `integration`, with
one module per suite (see [tests/README.md](tests/README.md)). Every
cassette-backed test source lives in `crates/rig-cassette`: the provider
suites, the agent corpus cells inside them, the cache-prefix guard, the
verification suite `verify`, and the effect-log and runtime-adapter library
regressions. The unpublished `rig-cassette-minimal` runner in
`tests/minimal/Cargo.toml` shares the verification suite and the
effect-log/classic-replay regression sources. It enables only cassette's
`agent` feature, without native HTTP, the facade or provider helpers.
The facade keeps live-only provider suites, `core`, feature guards and
integrations; it re-exports cassette's logs and enables its classic adapter
with the facade's `agent` feature. The agent runtime remains free of normal
dependencies on the concrete cassette/log implementation.

`effect-corpus` owns the corpus cells (both configurations, including the
extracted `corpus_` regressions in `rig-test-support`) and the golden pairing
guard that stayed in the facade's `core` suite; `bus-verification` owns
`verify` and the minimal `effect_log` regression suite. `core-all` retains
the migrated classic replay unit tests under its all-features graph. The
corpus filter excludes the `verify` suite from the `corpus_` pattern, whose
module names would otherwise match. Minimal verification executions select
`package(rig-cassette-minimal)`, whose graph has no native HTTP engine, facade
or provider helpers. The dependency-graph guard checks the resolved features
of the packages selected by the CI commands, not just their names.
Default-member executions and the standalone corpus run retain two retries;
minimal verification retains zero. The minimal runner is outside
default-members and excluded from `tests`, where its shared sources
already execute through `rig-cassette`. `wasm-rig-cassette` builds the minimal library
and the `agent` integration; the HTTP engine is native-only. The wasm checks
retain their distinct configuration coverage even when test names overlap. The standalone default-feature type check selects both the facade and
`rig-test-support`, so extracted helper regression bodies still compile
there.

Tokens are read-only except release-plz. No job receives provider secrets:
cassettes replay with a dummy key and live tests are `#[ignore]`.

## Adding a check

Add it to `checks::all()` with a stable id, give it a job in `checks::job`
(a new job also goes in ci.yaml and in `stable / required`'s `needs`), and
say what it builds in `plan::builds` (or make it package-scoped in
`plan::SCOPED`, or always-on in `plan::always`). The tests in
`xtask/src/verify/plan/tests.rs` check that every check's job runs it. A test
that shells out to a nested Cargo build is `#[ignore]`d with a `guard-*`
check of its own (`checks::guard`), or its builds become the check's steps.

## Refreshing the model catalog

`cargo xtask catalog sync` regenerates `crates/rig-core/src/catalog/models.json`
from models.dev and `xtask/src/catalog/review.json` (module docs:
`xtask/src/catalog.rs`; the schema: `crates/rig-core/TYPED_OPTIONS.md`
section 4). Save models.dev once, so every run reads the same data:

```sh
curl -sSfL https://models.dev/api.json -o ../api.json   # curl.exe in PowerShell
cargo xtask catalog sync --from ../api.json
```

- **A lost capability stops the sync**, which then writes nothing and names
  each row and the key that answers it. Answer it in review.json on that row:
  set the key to the old value if models.dev is wrong, or to the new one if it
  is right, with a `source`. A value a join copies (Bedrock and Vertex from
  Anthropic, OpenRouter's reasoning translation, `gemini-grpc` from Gemini)
  is no answer, so each of those rows needs its own. Keeping the old value
  makes the loss disappear. For a row models.dev lists, a kept value that
  differs from models.dev's shows under "Reviewed values models.dev
  disagrees with"; a mirror row's or a `rig` fact's does not.
- **A `source`** says what proved the fact: a doc URL, a cassette, a live
  check. Or it starts with `unverified:` and says where the fact came from
  (`unverified: copied from openai/gpt-6.1-sol`). Never claim a check that was
  not made. Every review row a change adds or edits needs its own when it
  sets a capability, `limit` or a `rig` fact; one that only copies a row with
  `from` may take the copied row's. The old rows `unsourced.txt` lists are
  held to it once they change.
- **Check each list under "Reasoning controls now listed"**: rig sent any
  reasoning control to those models before and now refuses what the list
  lacks, so a wrong list there is a new refusal.
- **Paste the report** sync prints into the PR under "Catalog changes". It
  goes to stdout and refusals to stderr, so
  `cargo xtask catalog sync --from ../api.json > ../catalog-changes.md`
  captures the report alone. A later sync reports only what changed since
  the last one; to see the whole refresh again, restore main's catalog
  first: `git checkout origin/main -- crates/rig-core/src/catalog/models.json`.
- **Decide every removed row in the PR**: retired (say how you know), or kept
  with a review row that carries its facts and a `name`. A public model
  constant naming it is deleted or kept to match;
  `tests/core/catalog_constants.rs` enforces it.
- **A reviewed fact that changes what rig sends or refuses** gets a focused
  behaviour test.

## PR completion

Finish implementation, examples, tests, migration notes, and scope review.
Inspect the complete intended diff against its actual merge base, including
staged, unstaged, and relevant untracked files. Review formatting and
whitespace in the diff. Preserve unrelated changes and complete independent
full-diff review before authorized publication.
Validate findings; fix confirmed P0/P1 and in-scope lower-severity issues, or
document why lower-severity findings should remain. Repeat independent review
after fixes.

Commit/push/open a PR promptly when the task authorizes it; do not delay
publication to duplicate CI locally. This policy does not independently
authorize commits, pushes, PR creation, merging, or comments on PRs/issues.
Do not comment on PRs/issues unless asked.

After each push, monitor required checks for the exact PR head SHA and inspect
actionable review feedback. CI is the comprehensive verification gate. Confirm
selected jobs cover the task's acceptance criteria; report and address missing
coverage within scope — absent or skipped coverage is not successful
verification. Preserve CI coverage, required checks, feature-isolation
matrices, regression tests, and assertions; never disable jobs or skip failing
checks to speed publication. Fix in-scope failures and push when authorized;
report unrelated failures or missing prerequisites without broadening scope.

Report publication and verification separately. Use "PR opened; CI pending"
while monitoring the current head. Never claim fully verified or ready to
merge with required checks pending
or failing, confirmed P0/P1 findings, or unresolved required work. Keep the
handoff concise: PR link, review findings, local checks actually run, CI status,
and concrete blockers. Keep one verification ledger outside the repository
when needed; reuse its commands/results in the PR and handoff rather than
maintaining duplicate progress reports. Generated release documents stay
untouched (see `AGENTS.md`).
