//! Check definitions shared by local plans and CI's independently scheduled jobs.
//! `tests/core/mod.rs` includes this file by path for its dependency and
//! conformance guards, so it must stay std-only and free of
//! `crate::` references.
use std::collections::BTreeMap;
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub(crate) program: String,
    pub(crate) args: Vec<String>,
    pub(crate) env: BTreeMap<String, String>,
}
impl Step {
    pub(crate) fn new(program: &str, args: &[&str]) -> Self {
        Self {
            program: program.into(),
            args: args.iter().map(|s| (*s).into()).collect(),
            env: BTreeMap::new(),
        }
    }
    pub(crate) fn env(mut self, k: &str, v: &str) -> Self {
        self.env.insert(k.into(), v.into());
        self
    }
}
#[derive(Clone, Debug)]
pub(crate) struct Check {
    pub(crate) id: String,
    pub(crate) steps: Vec<Step>,
    pub(crate) reason: String,
}

fn cargo(args: &[&str]) -> Step {
    Step::new("cargo", args)
}

/// One bench of `package`, compiled and not run.
fn bench(package: &str, name: &str, features: Option<&str>) -> Step {
    let mut args = vec!["check", "--locked", "-p", package];
    if let Some(features) = features {
        args.extend(["--features", features]);
    }
    args.extend(["--bench", name]);
    cargo(&args)
}
/// The rig agent's packages outside `plugins/`, none of them a default member.
pub(crate) const HARNESS_PACKAGES: &[&str] = &[
    "rig-ecs",
    "rig-tools",
    "rig-markdown",
    "rig-harness",
    "rig-harness-protocol",
    "rig-cli",
    "rig-harness-test-support",
    "rig-defaults-test-support",
    "example_plugins",
];
/// The packages whose optional features must each build alone
/// (`guard-each-feature`), and for each the sets of features that must also
/// build together, such as `sqlite,memory`. A crate that merges several
/// optional parts belongs here: with no default features, publishing it
/// compiles none of them.
pub(crate) const EACH_FEATURE: &[(&str, &[&str])] = &[
    ("rig-http", &[]),
    ("rig-plugins", &[]),
    ("rig-linear", &[]),
    ("rig-workspaces", &[]),
    ("rig-mcp-client", &[]),
    (
        "rig-vector-stores",
        &[
            "helixdb,rustls",
            "helixdb,native-tls",
            "milvus,rustls",
            "milvus,native-tls",
            "vectorize,rustls",
            "vectorize,native-tls",
        ],
    ),
];
/// How many seeds `kernel-laws` draws cases from, for about a minute of tests
/// on CI's four cores. The nightly search
/// (`.github/workflows/kernel-laws.yaml`) has a number of its own.
const LAWS_SEEDS: &str = "10000";
/// The voice plugin's manifest: a workspace of its own, built as a plugin
/// copied out of the checkout is, so no workspace command reaches it.
const VOICE: &str = "plugins/rig-voice/Cargo.toml";
/// The Servo window's plugin, built the same way, and the program it starts,
/// which `.github/workflows/rig-servo.yaml` builds: Servo takes too long for
/// the gate.
const SERVO: &str = "plugins/rig-servo/Cargo.toml";
const SERVO_SHELL: &str = "plugins/rig-servo/shell/Cargo.toml";

fn guard_step(package: &str, module: &str) -> Step {
    let filter = format!("test(/^{module}/)");
    cargo(&[
        "nextest",
        "run",
        "--locked",
        "-p",
        package,
        "--test",
        "integration",
        "--run-ignored",
        "only",
        "--no-tests",
        "fail",
        "-E",
        &filter,
    ])
}

/// Lints and tests a plugin that is a workspace of its own, with Clippy's
/// defaults and `plugins/clippy.toml`, not the workspace lints.
fn standalone_plugin(manifest: &str, target: &str) -> Vec<Step> {
    let run = |head: &[&str], tail: &[&str]| {
        let mut args = head.to_vec();
        args.extend(["--manifest-path", manifest, "--target-dir", target]);
        args.extend(tail);
        cargo(&args)
    };
    let lock = manifest.replace("Cargo.toml", "Cargo.lock");
    vec![
        Step::new("@copy", &["Cargo.lock", &lock]),
        run(&["clippy"], &["--all-targets", "--", "-D", "warnings"]),
        run(
            &["nextest", "run"],
            &["--retries", "2", "--no-tests", "fail"],
        ),
    ]
}

/// The ignored tests of `package`'s integration binary under `module`, run
/// alone.
fn guard(id: &str, package: &str, module: &str) -> Check {
    check(id, vec![guard_step(package, module)])
}
fn check(id: &str, steps: Vec<Step>) -> Check {
    Check {
        id: id.into(),
        steps,
        reason: String::new(),
    }
}
pub(super) fn all() -> Vec<Check> {
    let mut checks = vec![
        check(
            "fmt",
            vec![
                cargo(&["fmt", "--all", "--", "--check"]),
                cargo(&["fmt", "--manifest-path", VOICE, "--", "--check"]),
                cargo(&["fmt", "--manifest-path", SERVO, "--", "--check"]),
                cargo(&["fmt", "--manifest-path", SERVO_SHELL, "--", "--check"]),
            ],
        ),
        check(
            "source-guards",
            vec![
                Step::new(
                    "bash",
                    &[".github/scripts/check-migrating-guide-preamble.sh"],
                ),
                Step::new("@fixture-paths", &[]),
                Step::new("@ecs-boundary", &[]),
                Step::new("@redact-boundary", &[]),
                Step::new("@options-guards", &[]),
                Step::new("@driver-adoption", &[]),
                Step::new("@random-ids", &[]),
                Step::new("@typed-errors", &[]),
                Step::new("@stage-order", &[]),
                Step::new(
                    "node",
                    &[
                        "--test",
                        "examples/candle_wasm_chat/www/worker-runtime.test.mjs",
                    ],
                ),
            ],
        ),
        check(
            "tooling",
            vec![
                Step::new("@layout", &[]),
                Step::new("@catalog", &[]),
                Step::new("@packaging", &[]),
                Step::new("@wires", &[]),
                Step::new("@bevy-sources", &[]),
                Step::new(
                    "python3",
                    &[
                        "-B",
                        "-m",
                        "unittest",
                        "discover",
                        "-s",
                        "scripts",
                        "-p",
                        "test_dependency_floors.py",
                    ],
                ),
                cargo(&["test", "--locked", "-p", "xtask"]),
                cargo(&[
                    "clippy",
                    "--locked",
                    "-p",
                    "xtask",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ]),
            ],
        ),
        check(
            "clippy",
            vec![cargo(&[
                "clippy",
                "--locked",
                "--all-features",
                "--all-targets",
                "--",
                "-D",
                "warnings",
            ])],
        ),
        check(
            "default-check",
            vec![
                // The facade's test targets do not compile a dependency's
                // #[cfg(test)] bodies, so rig-test-support's tests build here.
                cargo(&[
                    "check",
                    "--locked",
                    "-p",
                    "rig",
                    "-p",
                    "rig-test-support",
                    "--tests",
                ]),
                // `cargo install rig` installs the launcher: the facade has a
                // `rig` binary, and its default features turn on every
                // feature it requires, or cargo refuses `--bin rig`.
                cargo(&["check", "--locked", "-p", "rig", "--bin", "rig"]),
                // The divan benches compile here and run nowhere in CI.
                bench("rig-candle", "inference_overhead", None),
                bench("rig-cassette", "wire", Some("http,jsonl")),
                bench("rig-sqlite", "sqlite", Some("memory")),
                bench("rig-cassette", "agent", Some("http")),
                bench("rig-bedrock", "streaming", None),
                bench("rig-memory", "session", Some("fs")),
                bench("rig-gemini-grpc", "rest", None),
                bench("rig-tools", "tools", None),
                bench("rig-markdown", "markdown", None),
                bench("rig-core", "vector_search", None),
                bench("rig-core", "stream_framing", None),
                bench("rig-core", "live_latency", None),
                bench("rig-webrtc", "audio", Some("opus")),
            ],
        ),
        // The agent's signals, closed-pipe check and process groups, and the
        // launcher's cleanup of what a killed agent left (its groups' members
        // read in rig-harness-protocol), which use each platform's own calls
        // and commands.
        check(
            "process-tests",
            vec![cargo(&[
                "nextest",
                "run",
                "--locked",
                "-p",
                "rig-tools",
                "-p",
                "rig-harness",
                "-p",
                "rig-cli",
                "-p",
                "rig-harness-protocol",
                "--lib",
                "--bins",
                "--no-fail-fast",
                "--no-tests",
                "fail",
                "-E",
                "test(/^process::tests::/) | test(/^host::(signals|launcher)::tests::/) \
                 | (package(rig-cli) & test(/^(run|locks|run::stop)::tests::/)) \
                 | test(/^tests::a_group_whose_leader_left/)",
            ])],
        ),
        // Exercise Darwin PTYs and socket shutdown without pulling the whole
        // launcher suite into a holder-only change.
        check(
            "holder-process-tests",
            vec![cargo(&[
                "nextest",
                "run",
                "--locked",
                "-p",
                "rig-workspaces",
                "--no-default-features",
                "--test",
                "integration",
                "--test",
                "pressure",
                "--no-fail-fast",
                "--no-tests",
                "fail",
            ])],
        ),
        // The effect-corpus cells, in the two dependency graphs they must hold
        // in. Each cell replays its cassette and compares the agent's log
        // with its committed golden. The predicate is `package(rig-cassette)`,
        // qualified away from the `verify` binary whose `corpus_` module names
        // would otherwise match it. The golden-pairing guard stays in the
        // facade's `core` target. Excluding them never costs the cassette
        // engine's own unit tests their default owner. Distinct feature/target
        // runs (core-all, wasm) remain separate coverage.
        check(
            "effect-corpus",
            vec![
                cargo(&[
                    "nextest",
                    "run",
                    "--locked",
                    "-p",
                    "rig",
                    "-p",
                    "rig-cassette",
                    // rig-test-support's corpus regressions run in this graph too.
                    "-p",
                    "rig-test-support",
                    "--features",
                    "bedrock",
                    // The same retries as `test`: a stale golden is
                    // deterministic and fails every attempt, while a handful
                    // of cells carry wall-clock deadlines (a 30 s session
                    // budget, a stream drained at the replay's pace) that a
                    // loaded machine can miss once. Without retries one such
                    // miss cancels the lane mid-run.
                    "--retries",
                    "2",
                    "-E",
                    "(package(rig-cassette) and test(/(^|::)corpus_/) and not test(/^verify::/)) or (package(rig-test-support) and test(/(^|::)corpus_/)) or (package(rig) and test(golden_pairing))",
                ]),
                // The default-member graph enables different dependency
                // implementations (including JSON/allocator features). Keep
                // that execution separately from the standalone root graph.
                cargo(&[
                    "nextest",
                    "run",
                    "--locked",
                    "--features",
                    "bedrock",
                    "--retries",
                    "2",
                    "-E",
                    "(package(rig-cassette) and test(/(^|::)corpus_/) and not test(/^verify::/)) or (package(rig) and test(golden_pairing))",
                ]),
            ],
        ),
        check(
            "core-all",
            vec![cargo(&[
                "nextest",
                "run",
                "--locked",
                "-p",
                "rig-core",
                "-p",
                "rig-http",
                "-p",
                "rig-reqwest",
                "-p",
                "rig-agent",
                "-p",
                "rig-rmcp",
                // The bus regressions run in this feature graph rather than
                // enabling cassette's HTTP dev-dependencies.
                "-p",
                "rig-cassette-minimal",
                "--all-features",
                "--profile",
                "guards",
                "-E",
                "not package(rig-cassette-minimal) or test(/^effect_log::agent_replay::/)",
            ])],
        ),
        check(
            "bus-verification",
            vec![
                cargo(&[
                    "nextest",
                    "run",
                    "--locked",
                    "-p",
                    "rig-cassette-minimal",
                    "--all-features",
                    "--retries",
                    "0",
                    "-E",
                    "package(rig-cassette-minimal) and (test(/^verify::/) or test(/^effect_log::/))",
                ]),
                // The `verify` suite under the default sweep's dependency
                // graph and retry policy: the nested runner above has no
                // native HTTP engine, and this run also exercises the unified
                // allocator.
                cargo(&[
                    "nextest",
                    "run",
                    "--locked",
                    "--features",
                    "bedrock",
                    "--retries",
                    "2",
                    "-E",
                    "package(rig-cassette) and test(/^verify::/)",
                ]),
            ],
        ),
        // The builds that start a nested Cargo: a fixture crate's `cargo check`
        // under each feature set, so they assert what compiles, not what
        // runs. The facade's runs as these steps; the others are ignored
        // tests run on their own.
        //
        // The portable tool facade compiles under each feature set of a
        // standalone consumer (`tests/fixtures/tool_facade`, whose `all_root`
        // names every facade feature), against the workspace's lockfile.
        check("guard-facade-features", {
            let fixture = |args: &[&str]| {
                let mut all = vec![
                    "check",
                    "--quiet",
                    "--manifest-path",
                    "tests/fixtures/tool_facade/Cargo.toml",
                    "--target-dir",
                    "target/tool-facade-fixture",
                ];
                all.extend(args);
                cargo(&all)
            };
            vec![
                Step::new(
                    "@copy",
                    &["Cargo.lock", "tests/fixtures/tool_facade/Cargo.lock"],
                ),
                fixture(&["--no-default-features"]),
                fixture(&["--no-default-features", "--features", "agent"]),
                fixture(&[]),
                fixture(&["--all-features"]),
            ]
        }),
        // Rig's data read by a consumer that turns on serde_json's
        // `arbitrary_precision`, built alone so the feature reaches no other
        // build: as a workspace member it would unify into every one.
        check(
            "guard-arbitrary-precision",
            vec![
                Step::new(
                    "@copy",
                    &[
                        "Cargo.lock",
                        "test-support/rig-arbitrary-precision/Cargo.lock",
                    ],
                ),
                cargo(&[
                    "nextest",
                    "run",
                    "--manifest-path",
                    "test-support/rig-arbitrary-precision/Cargo.toml",
                    "--target-dir",
                    "target/arbitrary-precision-fixture",
                    "--no-tests",
                    "fail",
                ]),
            ],
        ),
        // The examples of rig-voice need a sound device or a key: they compile
        // here and run nowhere in CI.
        check("guard-voice", standalone_plugin(VOICE, "target/voice")),
        check(
            "guard-servo",
            standalone_plugin(SERVO, "target/servo-plugin"),
        ),
        guard(
            "guard-middleware-features",
            "rig-reqwest",
            "middleware_features::",
        ),
        // Seed the standalone fixture's gitignored lockfile from the root
        // lockfile so release version bumps do not leave a stale lock behind.
        check(
            "guard-agent-stepper",
            vec![
                Step::new(
                    "@copy",
                    &["Cargo.lock", "tests/fixtures/agent_run_stepper/Cargo.lock"],
                ),
                guard_step("rig", "core::agent_run_stepper::"),
            ],
        ),
        check(
            "guard-each-feature",
            EACH_FEATURE
                .iter()
                .map(|(package, sets)| {
                    let args: Vec<&str> =
                        [*package].into_iter().chain(sets.iter().copied()).collect();
                    Step::new("@each-feature", &args)
                })
                .collect(),
        ),
        guard("guard-macro-hygiene", "rig-core", "macro_hygiene::"),
        guard(
            "guard-dependency-rename",
            "rig-derive",
            "dependency_rename::",
        ),
        check(
            "conformance",
            vec![cargo(&[
                "nextest",
                "run",
                "--locked",
                "-p",
                "rig-core",
                "-p",
                "rig-candle",
                "-p",
                "rig-gemini-grpc",
                "-p",
                "rig-bedrock",
                "-p",
                "rig-vertexai",
                "--all-features",
                // nextest -E filters execution after Cargo compilation. Select
                // the integration binaries, and rig-bedrock's one target,
                // before compiling their harnesses.
                "--test",
                "integration",
                "--test",
                "history_conformance",
                "--retries",
                "0",
                "--no-tests",
                "fail",
                "-E",
                "test(/^streaming_conformance::/) + test(/^streaming_conformance_websocket::/) + test(/^history_conformance::/) + binary(history_conformance)",
            ])],
        ),
        // Every request fact Rig sends has a live recording: the corpus
        // and its request snapshots against crates/rig-cassette/fixtures/
        // acceptance.toml. Reads files only.
        check(
            "acceptance",
            vec![cargo(&["xtask", "cassette", "acceptance", "--check"])],
        ),
        // The reply bank is what the corpus gives: crates/rig-cassette/
        // fixtures/bank against the cassettes. Reads files only.
        check(
            "bank",
            vec![cargo(&["xtask", "cassette", "bank", "--check"])],
        ),
        check(
            "derive",
            // nextest runs each test in its own process; doctests are cargo's.
            vec![
                cargo(&[
                    "nextest",
                    "run",
                    "--locked",
                    "-p",
                    "rig-derive",
                    "--no-tests",
                    "fail",
                ]),
                cargo(&["test", "--locked", "-p", "rig-derive", "--doc"]),
            ],
        ),
        // In full the planner runs both over `plan::scoped`'s packages:
        // `doctests` in the test run's graph, `store-doctests` in the
        // service suites' graph, in the services job.
        check(
            "doctests",
            vec![cargo(&[
                "test",
                "--locked",
                "--doc",
                "--workspace",
                "--all-features",
            ])],
        ),
        check(
            "store-doctests",
            vec![cargo(&["test", "--locked", "--doc"])],
        ),
        check(
            "docs",
            vec![
                cargo(&[
                    "doc",
                    "--locked",
                    "--workspace",
                    "--no-deps",
                    "--all-features",
                ])
                .env("RUSTDOCFLAGS", "-D warnings"),
            ],
        ),
        // The runtime suite under all features: every workspace member's lib,
        // bin, test and example targets (Cargo's default `test` selection),
        // but the packages with checks of their own. In full the planner runs
        // it over `plan::scoped`'s packages: no vector store, no store
        // feature, no example without tests.
        check(
            "tests",
            vec![cargo(&[
                "nextest",
                "run",
                "--locked",
                "--workspace",
                "--exclude",
                "rig-cassette-minimal",
                "--exclude",
                "rig-derive",
                "--exclude",
                "rig-service-tests",
                "--exclude",
                "xtask",
                "--all-features",
                "--retries",
                "2",
            ])],
        ),
        // The Docker-backed storage suites, one feature per store. In full
        // the planner adds the stores' own tests (`plan::STORES`).
        check(
            "service-tests",
            vec![cargo(&[
                "nextest",
                "run",
                "--locked",
                "-p",
                "rig-service-tests",
                "--all-features",
                "--retries",
                "2",
                "--no-tests",
                "fail",
            ])],
        ),
        // No separate `cargo check --workspace --all-features --all-targets`:
        // `tests` compiles workspace lib, bin, test and example targets
        // under the same feature set (Cargo's default `test` target selection),
        // `service-tests` the stores', and Clippy the default members' and the
        // test-less examples' --all-targets. Every bench has an explicit locked
        // compile-only owner, enforced by the verification planner tests.
        // The dependency-floor checker is Python; new verification tooling is Rust.
        check(
            "dependency-floors",
            vec![
                Step::new("python3", &["scripts/check-dependency-floors.py"])
                    .env("PYTHONUNBUFFERED", "1"),
            ],
        ),
    ];
    for package in [
        "rig-core",
        "rig-http",
        "rig-cassette",
        "rig-reqwest",
        "rig-agent",
        "rig-memory",
        "rig",
        "rig-candle",
        "candle_wasm_chat",
    ] {
        let mut steps = vec![cargo(&[
            "check",
            "--locked",
            "--package",
            package,
            "--target",
            "wasm32-unknown-unknown",
        ])];
        if package == "rig-cassette" {
            steps.push(cargo(&[
                "check",
                "--locked",
                "-p",
                package,
                "--no-default-features",
                "--features",
                "agent",
                "--lib",
                "--target",
                "wasm32-unknown-unknown",
            ]));
        }
        // The middleware client's errors cross wasm without `Send`.
        if package == "rig-reqwest" {
            steps.push(cargo(&[
                "check",
                "--locked",
                "-p",
                package,
                "--features",
                "reqwest-middleware",
                "--target",
                "wasm32-unknown-unknown",
            ]));
        }
        // A store that is not `Send`, as one over a JavaScript promise is.
        if package == "rig-memory" {
            steps.push(cargo(&[
                "check",
                "--locked",
                "-p",
                package,
                "--test",
                "integration",
                "--target",
                "wasm32-unknown-unknown",
            ]));
        }
        if ["rig-core", "rig-http"].contains(&package) {
            steps.push(cargo(&[
                "check",
                "--locked",
                "--package",
                package,
                "--all-features",
                "--target",
                "wasm32-unknown-unknown",
            ]));
        }
        checks.push(check(&format!("wasm-{package}"), steps));
    }
    // The kernel alone (rig-ecs has no features): it builds natively and
    // for the web, and a headless app of only the kernel and Bevy's task
    // pools runs a turn with a tool call on a scripted model.
    checks.push(check(
        "kernel-only",
        vec![
            cargo(&["check", "--locked", "--package", "rig-ecs"]),
            cargo(&[
                "check",
                "--locked",
                "--package",
                "rig-ecs",
                "--target",
                "wasm32-unknown-unknown",
            ]),
            cargo(&[
                "nextest",
                "run",
                "--locked",
                "--package",
                "rig-ecs",
                "--test",
                "integration",
                "--no-tests",
                "fail",
                "-E",
                "test(/^kernel_only::/)",
            ]),
        ],
    ));
    // The kernel's laws over many more seeds than `tests` plays, optimised.
    // nextest gives each test a process, and so task pools, of its own. A
    // failure is the same on every run, so there are no retries.
    checks.push(check(
        "kernel-laws",
        vec![
            cargo(&[
                "nextest",
                "run",
                "--locked",
                "--cargo-profile",
                "laws",
                "--package",
                "rig-ecs",
                "--test",
                "laws",
                "--no-fail-fast",
                "--retries",
                "0",
                "--no-tests",
                "fail",
            ])
            .env("RIG_LAWS_SEEDS", LAWS_SEEDS),
        ],
    ));
    for (package, message) in [
        ("rig-rmcp", "the `rmcp` feature is native-only"),
        ("rig-webrtc", "rig-webrtc is a native WebRTC edge"),
        ("vad_marks", "vad_marks uses the native ONNX runtime"),
        ("rig-mcp-client", "rig-mcp-client needs a native target"),
    ] {
        let mut steps = vec![Step::new("@native-only", &[package, message])];
        if package == "rig-mcp-client" {
            steps.push(Step::new("@native-only", &[package, message, "acp"]));
        }
        checks.push(check(&format!("native-only-{package}"), steps));
    }
    checks
}
/// The CI job (a job id in `.github/workflows/ci.yaml`) that runs check `id`.
pub(crate) fn job(id: &str) -> &'static str {
    match id {
        "fmt" | "source-guards" | "tooling" | "acceptance" | "bank" => "guards",
        "tests" => "test",
        "service-tests" | "store-doctests" => "services",
        "doctests" => "doctest",
        "docs" => "doc",
        "clippy" => "clippy",
        "core-all" | "bus-verification" | "conformance" | "derive" => "test-guards",
        "effect-corpus" => "effect-corpus",
        "default-check" => "check-default",
        "kernel-only" => "kernel-only",
        "kernel-laws" => "kernel-laws",
        "dependency-floors" => "floors",
        "process-tests" | "holder-process-tests" => "macos",
        "guard-each-feature" => "features",
        id if id.starts_with("guard-") => "compile-guards",
        _ => "wasm",
    }
}

/// The steps of a package-scoped check (`plan::SCOPED`) over `packages`,
/// given as `-p`/`--features` arguments; `names` are the selected packages.
pub(crate) fn scoped(id: &str, packages: &[String], names: &[&str]) -> Vec<Step> {
    let with = |head: &[&str], tail: &[&str]| {
        let mut args: Vec<&str> = head.to_vec();
        args.extend(packages.iter().map(String::as_str));
        args.extend(tail);
        cargo(&args)
    };
    match id {
        // A package may have no tests; a selected Docker suite that runs
        // none is a gap, not a pass.
        "tests" | "service-tests" => {
            let suite = id == "service-tests" && names.contains(&"rig-service-tests");
            let none = if suite { "fail" } else { "warn" };
            vec![with(
                &[
                    "nextest",
                    "run",
                    "--locked",
                    "--retries",
                    "2",
                    "--no-tests",
                    none,
                ],
                &[],
            )]
        }
        "doctests" | "store-doctests" => vec![with(&["test", "--locked", "--doc"], &[])],
        "docs" => {
            vec![with(&["doc", "--locked", "--no-deps"], &[]).env("RUSTDOCFLAGS", "-D warnings")]
        }
        _ => vec![with(
            &["clippy", "--locked", "--all-targets"],
            &["--", "-D", "warnings"],
        )],
    }
}
