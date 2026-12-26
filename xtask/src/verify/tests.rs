use super::*;

use std::collections::{BTreeMap, BTreeSet};

#[test]
fn check_ids_are_unique() {
    let all = checks::all();
    assert_eq!(
        all.len(),
        all.iter().map(|c| &c.id).collect::<BTreeSet<_>>().len()
    );
}

#[test]
fn telemetry_retry_policy_is_not_overridden() {
    let all = checks::all();
    let c = all.iter().find(|c| c.id == "core-all").unwrap();
    assert!(c.steps[0].args.contains(&"guards".into()));
    assert!(!c.steps[0].args.contains(&"--retries".into()));
}

#[test]
fn verification_commands_force_replay_shape_matching_and_snapshot_checks_and_preserve_retry_contracts()
 {
    let step = Step::new("cargo", &["test"])
        .env("RIG_PROVIDER_TEST_MODE", "record")
        .env("RIG_CASSETTE_MATCHING", "exact")
        .env("RIG_REGENERATE_GOLDEN", "1")
        .env("RIG_CASSETTE_SNAPSHOTS", "write")
        .env("NEXTEST_RETRIES", "5");
    let command = execute::command(Path::new("/repo"), &step, Path::new("/repo/target"));
    let env: BTreeMap<_, _> = command.get_envs().collect();
    assert_eq!(
        env[std::ffi::OsStr::new("RIG_PROVIDER_TEST_MODE")],
        Some(std::ffi::OsStr::new("replay"))
    );
    assert_eq!(env[std::ffi::OsStr::new("RIG_REGENERATE_GOLDEN")], None);
    assert_eq!(
        env[std::ffi::OsStr::new("RIG_CASSETTE_SNAPSHOTS")],
        Some(std::ffi::OsStr::new("check"))
    );
    assert_eq!(
        env[std::ffi::OsStr::new("RIG_CASSETTE_MATCHING")],
        Some(std::ffi::OsStr::new("shape"))
    );
    assert_eq!(env[std::ffi::OsStr::new("NEXTEST_RETRIES")], None);
}

#[test]
fn conformance_compiles_exactly_its_executed_targets() {
    let all = checks::all();
    let c = all.iter().find(|c| c.id == "conformance").unwrap();
    let targets: BTreeSet<_> = c.steps[0]
        .args
        .windows(2)
        .filter(|w| w[0] == "--test")
        .map(|w| w[1].as_str())
        .collect();
    assert_eq!(
        targets,
        BTreeSet::from(["integration", "history_conformance"])
    );
    assert!(c.steps[0].args.windows(2).any(|w| w == ["--retries", "0"]));
    assert!(c.steps[0].args.contains(&"--all-features".into()));
}

#[test]
fn full_covers_workspace_and_example_targets() {
    let all = checks::all();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let metadata: Value = serde_json::from_str(
        &output(
            root,
            "cargo",
            &["metadata", "--locked", "--no-deps", "--format-version", "1"],
        )
        .expect("cargo metadata --no-deps for the bench guard"),
    )
    .unwrap();
    // The commands full runs: every member is in exactly one of the test run,
    // the service check (the stores among them), its own check, or Clippy (the
    // examples with no tests). The test run compiles no store, and keeps
    // Cargo's default target selection, which a narrowing flag would drop.
    assert_eq!(
        plan::STORES.join(" "),
        "rig-db-sessions rig-fastembed rig-lancedb rig-postgres rig-sqlite rig-surrealdb rig-vector-stores"
    );
    let graph = graph::Graph::from_metadata(&metadata).unwrap();
    let checked = ["tests", "service-tests", "clippy"];
    let resolved = resolve(root, &graph, &all, &plan::full(&all), |id| {
        checked.contains(&id)
    })
    .unwrap();
    let args = |id: &str| -> Vec<String> {
        let check = resolved.iter().find(|c| c.id == id).unwrap();
        check.steps.iter().flat_map(|s| s.args.clone()).collect()
    };
    let pairs = |args: &[String], flag: &str| -> BTreeSet<String> {
        let pairs = args.windows(2).filter(|w| w[0] == flag);
        pairs.map(|w| w[1].clone()).collect()
    };
    let (tests, services) = (args("tests"), args("service-tests"));
    let clippy = resolved.iter().find(|c| c.id == "clippy").unwrap();
    let plugins: BTreeMap<_, _> = graph
        .packages
        .iter()
        .filter(|p| {
            p.dir
                .strip_prefix(root)
                .is_ok_and(|dir| dir.starts_with("plugins"))
        })
        .map(|p| (p.name.clone(), graph::Features::All))
        .collect();
    assert!(!plugins.is_empty());
    let expected_harness: BTreeSet<_> = [
        "rig-ecs",
        "rig-tools",
        "rig-markdown",
        "rig-harness",
        "rig-harness-protocol",
        "rig-cli",
        "rig-harness-test-support",
        "rig-defaults-test-support",
        "corpus-*",
    ]
    .into_iter()
    .map(str::to_owned)
    .chain(plugins.keys().cloned())
    .collect();
    let scoped = BTreeMap::from([("clippy".to_owned(), plan::Scope::Packages(plugins.clone()))]);
    let scoped = resolve(root, &graph, &all, &scoped, |id| id == "clippy").unwrap();
    let expected_plugins: BTreeSet<_> = plugins.keys().cloned().collect();
    let bundles: BTreeSet<_> = graph
        .packages
        .iter()
        .filter(|p| {
            plugins.contains_key(&p.name)
                && checks::EACH_FEATURE.iter().any(|&(name, _)| name == p.name)
        })
        .flat_map(|p| {
            p.feature_names()
                .map(move |feature| format!("{}/{feature}", p.name))
        })
        .collect();
    assert!(bundles.contains("rig-mcp-client/acp"));
    assert!(bundles.contains("rig-linear/linear"));
    assert!(bundles.contains("rig-plugins/watch"));
    for (check, expected) in [
        (clippy, &expected_harness),
        (scoped.first().unwrap(), &expected_plugins),
    ] {
        for flag in ["--all-targets", "--no-default-features"] {
            let step = check
                .steps
                .iter()
                .find(|s| {
                    s.args.iter().any(|arg| arg == flag)
                        && pairs(&s.args, "-p").contains("rig-plugins")
                })
                .unwrap();
            assert_eq!(&pairs(&step.args, "-p"), expected, "Clippy {flag}");
            let features = pairs(&step.args, "--features");
            assert!(bundles.is_subset(&features), "Clippy {flag}: {features:?}");
            if flag == "--no-default-features" {
                assert!(!features.contains("rig-basics/tui"));
            }
        }
    }
    let examples = clippy.steps.iter().find(|s| {
        s.args.iter().any(|arg| arg == "--all-features") && s.args.iter().any(|arg| arg == "-p")
    });
    let clippy = pairs(&examples.unwrap().args, "-p");
    let (tested, serviced) = (pairs(&tests, "-p"), pairs(&services, "-p"));
    for (id, selected) in [("tests", &tested), ("service-tests", &serviced)] {
        let Some(plan::Scope::Packages(home)) = full_scope(&graph, id) else {
            panic!("{id} has no full scope");
        };
        assert!(home.keys().eq(selected.iter()), "{id}: {selected:?}");
    }
    for flag in [
        "--workspace",
        "--all-features",
        "--lib",
        "--bins",
        "--bin",
        "--tests",
        "--test",
        "--examples",
        "--example",
        "--benches",
    ] {
        assert!(!tests.contains(&flag.into()), "{flag}");
        assert!(!services.contains(&flag.into()), "{flag}");
    }
    let features = pairs(&tests, "--features");
    let service_features = pairs(&services, "--features");
    for (p, package) in graph.packages.iter().enumerate() {
        let name = package.name.as_str();
        let homes = [
            tested.contains(name),
            serviced.contains(name),
            plan::OWN_CHECK.contains(&name) && name != "rig-service-tests",
            package.untested_example && (package.default_member || clippy.contains(name)),
        ];
        assert_eq!(homes.iter().filter(|h| **h).count(), 1, "{name}: {homes:?}");
        let store = |f: BTreeSet<String>| {
            let compiled = graph.resolve(p, &graph::Features::Default(f), true);
            compiled
                .keys()
                .any(|&q| plan::STORES.contains(&graph.name(q)))
        };
        let prefix = format!("{name}/");
        let own = features.iter().filter_map(|f| f.strip_prefix(&prefix));
        let own: BTreeSet<String> = own.map(str::to_owned).collect();
        assert!(
            !tested.contains(name) || !store(own.clone()),
            "{name} compiles a store"
        );
        // Every feature still runs: in the test run unless it brings in a
        // store, and every feature of a package the service check runs.
        for f in package.feature_names() {
            if tested.contains(name) {
                let kept = own.contains(f) || store(BTreeSet::from([f.to_owned()]));
                assert!(kept, "tests drops {name}/{f}");
            }
            if serviced.contains(name) {
                let kept = service_features.contains(&format!("{name}/{f}"));
                assert!(kept, "service-tests drops {name}/{f}");
            }
        }
    }
    assert!(features.contains("rig/bedrock"));
    assert!(tested.contains("candle_wasm_chat") && tested.contains("rig"));
    assert_eq!(
        all.iter()
            .find(|c| c.id == "wasm-candle_wasm_chat")
            .map(|c| c.steps.as_slice()),
        Some(
            [Step::new(
                "cargo",
                &[
                    "check",
                    "--locked",
                    "--package",
                    "candle_wasm_chat",
                    "--target",
                    "wasm32-unknown-unknown",
                ]
            )]
            .as_slice()
        )
    );
    assert!(!all.iter().any(|c| c.id == "workspace-check"));
    // Bench targets are outside cargo test's default selection. Each needs
    // an explicit locked compilation owner that does not execute it.
    let packages = metadata["packages"].as_array().unwrap();
    assert!(packages.len() > 20, "workspace members not found");
    for package in packages {
        for bench in package["targets"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|target| {
                target["kind"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|kind| kind == "bench")
            })
        {
            let package_name = package["name"].as_str().unwrap();
            let bench_name = bench["name"].as_str().unwrap();
            let owned = all.iter().flat_map(|check| &check.steps).any(|step| {
                step.program == "cargo"
                    && step.args.first().is_some_and(|arg| arg == "check")
                    && step.args.iter().any(|arg| arg == "--locked")
                    && step
                        .args
                        .windows(2)
                        .any(|pair| pair == ["-p", package_name])
                    && step
                        .args
                        .windows(2)
                        .any(|pair| pair == ["--bench", bench_name])
            });
            assert!(
                owned,
                "{package_name} bench {bench_name} has no locked compilation owner"
            );
        }
    }
}

/// In full, `doctests` runs the test run's packages and features,
/// `store-doctests` the service suites', and every library's doctests run in
/// exactly one `cargo test --doc` step, each feature once: the stores' in the
/// services job, rig-derive's with its other tests. The facade's store
/// features run in none.
#[test]
fn full_runs_every_library_doctest_once() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let metadata = output(
        root,
        "cargo",
        &["metadata", "--locked", "--no-deps", "--format-version", "1"],
    )
    .unwrap();
    let graph = graph::Graph::from_metadata(&serde_json::from_str(&metadata).unwrap()).unwrap();
    let all = checks::all();
    let resolved = resolve(root, &graph, &all, &plan::full(&all), |_| true).unwrap();
    let flag = |id: &str, flag: &str| -> Vec<String> {
        let check = resolved.iter().find(|c| c.id == id).unwrap();
        let args = check.steps.iter().flat_map(|s| s.args.windows(2));
        args.filter(|w| w[0] == flag)
            .map(|w| w[1].clone())
            .collect()
    };
    for f in ["-p", "--features"] {
        assert_eq!(flag("doctests", f), flag("tests", f), "{f}");
        assert_eq!(flag("store-doctests", f), flag("service-tests", f), "{f}");
    }
    let mut runs: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut features = Vec::new();
    let steps = resolved
        .iter()
        .flat_map(|c| c.steps.iter().map(|s| (&c.id, s)));
    for (id, step) in steps.filter(|(_, s)| s.args.contains(&"--doc".into())) {
        for w in step.args.windows(2) {
            match w[0].as_str() {
                "-p" => runs.entry(w[1].as_str()).or_default().push(checks::job(id)),
                "--features" => features.push(w[1].clone()),
                _ => {}
            }
        }
    }
    let libs = graph.packages.iter().filter(|p| p.lib);
    for package in libs.filter(|p| p.name != "rig-service-tests") {
        let name = package.name.as_str();
        let own = features
            .iter()
            .filter_map(|f| f.strip_prefix(&format!("{name}/")));
        let mut own: Vec<&str> = own.collect();
        own.sort_unstable();
        let mut declared: Vec<&str> = package.feature_names().collect();
        declared.sort_unstable();
        if name != "rig" {
            assert_eq!(own, declared, "{name}");
        }
        let jobs = runs.get(name).cloned().unwrap_or_default();
        assert_eq!(jobs.len(), 1, "{name}: {jobs:?}");
        let services = plan::STORES.contains(&name);
        assert_eq!(jobs[0] == "services", services, "{name}: {jobs:?}");
    }
}

struct Repo(std::path::PathBuf);
impl Repo {
    fn new() -> Self {
        static SEQUENCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "rig-planner-repo-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        output(&path, "git", &["init", "--quiet"]).unwrap();
        let hooks = path.join(".git/empty-hooks");
        std::fs::create_dir(&hooks).unwrap();
        output(&path, "git", &["config", "commit.gpgsign", "false"]).unwrap();
        output(
            &path,
            "git",
            &["config", "core.hooksPath", hooks.to_str().unwrap()],
        )
        .unwrap();
        std::fs::write(path.join(".gitignore"), "target/\n").unwrap();
        std::fs::write(path.join("file.rs"), "original").unwrap();
        output(&path, "git", &["add", "."]).unwrap();
        output(
            &path,
            "git",
            &[
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "--quiet",
                "-m",
                "fixture",
            ],
        )
        .unwrap();
        Self(path)
    }
}

#[test]
fn plan_survives_metadata_failure_from_edited_root_manifest() {
    let repo = Repo::new();
    std::fs::write(repo.0.join("Cargo.toml"), "[").unwrap();
    let args = || vec!["--plan".into(), "--base".into(), "HEAD".into()];
    run(&repo.0, args()).expect("an invalid root manifest must fall back to the full plan");
    let all = checks::all();
    let opts = Options::parse(args()).unwrap();
    let failed = Err("cargo metadata failed".to_owned());
    let plan = metadata_fallback(&repo.0, &opts, &all, &failed).unwrap();
    assert_eq!(plan, Some(plan::full(&all)));
}

#[test]
fn staged_then_undone_and_untracked_inputs_are_not_lost() {
    let repo = Repo::new();
    std::fs::write(repo.0.join("file.rs"), "staged").unwrap();
    output(&repo.0, "git", &["add", "file.rs"]).unwrap();
    std::fs::write(repo.0.join("file.rs"), "original").unwrap();
    std::fs::write(repo.0.join("new.rs"), "new").unwrap();
    std::fs::create_dir_all(repo.0.join("target")).unwrap();
    std::fs::write(repo.0.join("target/out"), "ignored").unwrap();
    let (_, paths) =
        selection::changes(&repo.0, &Options::parse(vec!["--full".into()]).unwrap()).unwrap();
    assert!(paths.contains("file.rs"));
    assert!(paths.contains("new.rs"));
    assert!(!paths.iter().any(|p| p.starts_with("target")));
}

fn fake_check(id: &str, script: &str) -> Check {
    Check {
        id: id.into(),
        reason: "fake execution".into(),
        steps: vec![Step::new("bash", &["-c", script])],
    }
}

#[test]
fn failed_required_command_stops_later_checks() {
    let repo = Repo::new();
    let metadata = serde_json::json!({"target_directory": repo.0.join("target")});
    let later = fake_check("later", "touch target/later");
    std::fs::create_dir_all(repo.0.join("target")).unwrap();
    let error = execute::run(
        &repo.0,
        &metadata,
        &[fake_check("first", "exit 3"), later.clone()],
        false,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("required check first failed"),
        "{error}"
    );
    assert!(!repo.0.join("target/later").exists());
    execute::run(&repo.0, &metadata, &[later], false).unwrap();
    assert!(repo.0.join("target/later").exists());
}

#[cfg(unix)]
#[test]
fn a_step_that_cannot_spawn_fails_only_its_check_when_keeping_going() {
    let repo = Repo::new();
    let metadata = serde_json::json!({"target_directory": repo.0.join("target")});
    std::fs::create_dir_all(repo.0.join("target")).unwrap();
    let tool = repo.0.join("tool");
    std::fs::write(&tool, "#!/bin/sh\n").unwrap();
    let mut permissions = std::fs::metadata(&tool).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut permissions, 0o755);
    std::fs::set_permissions(&tool, permissions).unwrap();
    let vanished = Check {
        id: "vanished".into(),
        reason: "test".into(),
        steps: vec![Step::new(tool.to_str().unwrap(), &[])],
    };
    let plan = [
        fake_check("first", "rm tool"),
        vanished,
        fake_check("later", "touch target/later"),
    ];
    let error = execute::run(&repo.0, &metadata, &plan, true).unwrap_err();
    assert_eq!(error.to_string(), "failed checks: vanished");
    assert!(repo.0.join("target/later").exists());
}

#[test]
fn missing_prerequisite_stops_before_any_check() {
    let repo = Repo::new();
    let metadata = serde_json::json!({"target_directory": repo.0.join("target")});
    let first = fake_check("first", "touch target/executed");
    let missing = Check {
        id: "missing".into(),
        reason: "test".into(),
        steps: vec![Step::new("rig-nonexistent-tool-for-test", &[])],
    };
    let error = execute::run(&repo.0, &metadata, &[first, missing], false).unwrap_err();
    assert!(error.to_string().contains("no checks executed"));
    assert!(error.to_string().contains("rig-nonexistent-tool-for-test"));
    assert!(!repo.0.join("target/executed").exists());
}

impl Drop for Repo {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn tool_versions_require_the_exact_pinned_version() {
    assert!(preflight::version_matches(
        "rustc 1.95.0 (abc 2026-04-14)",
        "1.95.0"
    ));
    assert!(!preflight::version_matches(
        "rustc 1.95.0 (abc 2026-04-14)",
        "1.95"
    ));
}

#[test]
fn workflows_carry_no_toolchain_copy() {
    // rust-toolchain.toml is the single toolchain source. A literal
    // `toolchain:` or a RUST_VERSION copy in any workflow or action would
    // build one job on a stale compiler; jobs that run no check (release-plz,
    // the plan job) never reach the planner's rustc probe, so scan the text.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files: Vec<_> = std::fs::read_dir(root.join(".github/workflows"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .collect();
    files.push(root.join(".github/actions/rust-setup/action.yml"));
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        for line in text.lines() {
            let trimmed = line.trim();
            assert!(
                !trimmed.starts_with("RUST_VERSION:"),
                "{}: RUST_VERSION copy",
                file.display()
            );
            if let Some(value) = trimmed.strip_prefix("toolchain:") {
                assert!(
                    value.contains("${{"),
                    "{}: literal toolchain pin {value:?}",
                    file.display()
                );
            }
        }
    }
}

#[test]
fn default_check_compiles_extracted_regressions_without_extra_features() {
    let all = checks::all();
    let check = all
        .iter()
        .find(|check| check.id == "default-check")
        .unwrap();
    let args = &check.steps[0].args;
    for package in ["rig", "rig-test-support"] {
        assert!(args.windows(2).any(|pair| pair == ["-p", package]));
    }
    assert!(args.iter().any(|arg| arg == "--tests"));
    for flag in ["--features", "--all-features", "--no-default-features"] {
        assert!(!args.iter().any(|arg| arg == flag), "{flag}");
    }
}

#[test]
fn default_check_builds_the_facade_rig_binary() {
    let all = checks::all();
    let check = all.iter().find(|check| check.id == "default-check");
    let builds_it = check.is_some_and(|check| {
        check.steps.iter().any(|step| {
            step.args.windows(2).any(|pair| pair == ["-p", "rig"])
                && step.args.windows(2).any(|pair| pair == ["--bin", "rig"])
        })
    });
    assert!(
        builds_it,
        "default-check runs `cargo check -p rig --bin rig`"
    );
}

#[test]
fn standalone_types_include_local_items_but_not_associated_types() {
    let source = "pub type Public = u8;
        trait Contract { type Output; }
        impl Contract for () { type Output = u8; }
        #[cfg(test)] fn test() { type Local = u16; }";
    let findings = guards::standalone_types("tests/example.rs", source).unwrap();
    assert_eq!(findings.len(), 2);
    assert!(findings.iter().any(|line| line.contains("`Public`")));
    assert!(findings.iter().any(|line| line.contains("`Local`")));
}

#[test]
fn standalone_types_skip_generated_files_but_fail_on_invalid_rust() {
    let generated = "// @generated\ntype Generated = u8;";
    let findings = guards::standalone_types("generated.rs", generated).unwrap();
    assert!(findings.is_empty());
    assert!(guards::standalone_types("lib.rs", "type Broken = ;").is_err());
}

/// The findings of the typed-options guards in `source`, as a listed
/// completion-wire file.
fn guarded(source: &str) -> Vec<String> {
    super::guards::offenders("crates/rig-core/src/providers/openai/wire/chat.rs", source)
        .unwrap_or_else(|error| panic!("the source parses: {error}"))
}

#[test]
fn a_match_on_a_set_option_takes_no_catch_all_arm() {
    for source in [
        "use crate::completion::options::SetOption;
         fn map(option: SetOption<'_>) { match option { SetOption::Seed(seed) => send(seed), _ => no() } }",
        "use crate::completion::options::{SetOption as O};
         fn map(option: O<'_>) { match option { O::Seed(seed) => send(seed), other => no(other) } }",
        "use crate::completion::options::SetOption::*;
         fn map(option: Any) { match option { TopP(_) | (Seed(_) | _) => no() } }",
        "fn map(option: Any) { match option { options::SetOption::Seed(_) => no(), all @ _ => no() } }",
    ] {
        let findings = guarded(source);
        assert_eq!(findings.len(), 1, "{source}: {findings:?}");
        assert!(findings[0].contains("catch-all"), "{findings:?}");
    }
    for source in [
        "use crate::completion::options::SetOption;
         fn map(option: SetOption<'_>) {
             match option { SetOption::Seed(_) | SetOption::Stop(_) => no(), set @ SetOption::TopP(_) => send(set) }
         }",
        "fn map(tier: Tier) { match tier { Tier::Auto => send(), _ => no() } }",
    ] {
        assert!(guarded(source).is_empty(), "{source}");
    }
}

/// A mapping may read the typed options its answer depends on.
#[test]
fn a_mapping_reads_the_requests_other_options() {
    let read = "request.options.reasoning.is_some()";
    let mapping = format!(
        "fn map(request: &CompletionRequest, option: SetOption<'_>) -> Mapping {{ {read} }}"
    );
    assert!(guarded(&mapping).is_empty());
    // Naming `SetOption` alone makes no mapping.
    for source in [
        "fn encode(request: &CompletionRequest) -> bool { request.options.reasoning.is_some() }",
        "fn encode(mut request: CompletionRequest) { let _ = request.options.seed.take().map(SetOption::Seed); }",
        "fn encode(request: &CompletionRequest, option: SetOption<'_>) -> Body { send(request.options.seed) }",
        "fn encode(request: &CompletionRequest) -> Mapping { SetOption::Seed(request.options.seed) }",
        "use crate::completion::options::SetOption::*;
         fn encode(request: &CompletionRequest) -> Mapping { Seed(request.options.seed) }",
    ] {
        let findings = guarded(source);
        assert_eq!(findings.len(), 1, "{source}: {findings:?}");
        assert!(
            findings[0].contains("reads a request's options"),
            "{findings:?}"
        );
    }
}

/// A helper file outside the wire list is held to the arm check alone.
#[test]
fn a_shared_refusal_takes_no_catch_all_arm() {
    let findings = |arm: &str| {
        super::guards::catch_all_arms(
            "crates/rig-core/src/providers/internal/mod.rs",
            &format!(
                "fn refuse_all(option: SetOption<'_>) -> Mapping {{
                     match option {{ SetOption::CacheKey(_) => unrouted(), {arm} => no() }}
                 }}
                 fn session(request: &CompletionRequest) -> bool {{ request.options.cache_key.is_some() }}"
            ),
        )
        .unwrap_or_else(|error| panic!("the source parses: {error}"))
    };
    assert_eq!(findings("_").len(), 1);
    assert!(findings("SetOption::Seed(_)").is_empty());
}

#[test]
fn a_wire_neither_builds_nor_rewrites_a_requests_options() {
    for source in [
        "fn encode(request: CompletionRequest) { let copy = CompletionRequest::new(\"hi\"); }",
        "fn encode(request: CompletionRequest) { let copy = request.options(GenerationOptions::default()); }",
        "fn encode(mut request: CompletionRequest) { request.options = GenerationOptions::default(); }",
        "fn encode(request: &CompletionRequest) -> bool { request.options.seed.is_some() }",
    ] {
        let findings = guarded(source);
        assert!(
            findings
                .iter()
                .all(|finding| finding.starts_with("options-mapping: ")),
            "{source}: {findings:?}"
        );
        assert!(!findings.is_empty(), "{source}");
    }
}

#[test]
fn a_mapping_cannot_defer_to_a_raw_key() {
    let findings = guarded(
        "use crate::completion::options::{self, SetOption};
         fn map(request: &CompletionRequest, option: SetOption<'_>) {
             let SetOption::Seed(seed) = option else { return };
             let raw = options::param(self, request, \"thinking\");
         }",
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("options::param"), "{findings:?}");
    let findings = guarded(
        "use crate::completion::options::{self, OptionPolicy, SetOption};
         static POLICY: Policy = OptionPolicy(|wire, request, option| {
             let SetOption::Seed(seed) = option else { return };
             let raw = options::param(wire, request, \"thinking\");
         });",
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("options::param"), "{findings:?}");
    let findings = guarded(
        "use crate::completion::options::{any_param as has, SetOption};
         fn map(request: &CompletionRequest, option: SetOption<'_>) {
             let SetOption::Seed(seed) = option else { return };
             let raw = has(self, request, [\"input\"]);
         }",
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("options::any_param"), "{findings:?}");
    assert!(
        guarded(
            "use crate::completion::options;
             fn continues_stored(request: &CompletionRequest) -> bool {
                 options::param(self, request, \"store\").is_some()
             }"
        )
        .is_empty()
    );
}

#[test]
fn a_wire_reads_no_raw_params_and_builds_no_body_of_its_own() {
    for source in [
        "fn encode(request: CompletionRequest) { let raw = request.additional_params.clone(); }",
        "use crate::wire::Body;
         fn encode(body: Value) -> Body { Body::Bytes(serde_json::to_vec(&body).unwrap_or_default()) }",
        "use crate::wire::{Body as B};
         fn encode(form: Form) -> B { B::Multipart(form) }",
        "fn encode(builder: Builder, body: Vec<u8>) { builder.body(body); }",
        "fn encode(body: FinalBody) { let copy = body.deserialize::<serde_json::Value>(); }",
        "fn encode(request: &CompletionRequest) { let bytes = serde_json::to_vec(request); }",
    ] {
        let findings = guarded(source);
        assert!(
            findings.iter().any(|finding| finding.starts_with("options-precedence: ")),
            "{source}: {findings:?}"
        );
    }
    for source in [
        "fn encode(builder: Builder, body: FinalBody) { builder.body(body.into_body()); }",
        "fn encode(builder: Builder) { builder.body(crate::wire::Body::empty()); }",
    ] {
        assert!(guarded(source).is_empty(), "{source}");
    }
    // A document part's own `additional_params` is another field, allowed
    // where a wire reads it.
    let document =
        "fn part(document: &Document) { let params = document.additional_params.as_ref(); }";
    let anthropic = super::guards::offenders(
        "crates/rig-core/src/providers/anthropic/completion.rs",
        document,
    );
    assert_eq!(anthropic, Ok(Vec::new()));
    assert_eq!(guarded(document).len(), 1);
}

/// Whether `source`, as a listed completion-wire file, fails the precedence
/// guard.
fn fails_precedence(source: &str) -> bool {
    guarded(source)
        .iter()
        .any(|finding| finding.starts_with("options-precedence: "))
}

#[test]
fn a_wire_opens_no_body_in_a_pattern() {
    for source in [
        "fn rewrite(body: &mut crate::wire::Body) {
             if let crate::wire::Body::Bytes(bytes) = body { bytes.clear(); }
         }",
        "use crate::wire::{Body as B};
         fn rewrite(body: B) -> usize { match body { B::Multipart(_) => 0, _ => 1 } }",
        "fn rewrite(body: &crate::wire::Body) -> bool { matches!(body, crate::wire::Body::Bytes(_)) }",
        "use crate::wire::Body;
         type Sent = Body;
         fn rewrite(body: Sent) -> bool { if let Sent::Bytes(_) = body { true } else { false } }",
    ] {
        assert!(fails_precedence(source), "{source}");
    }
    assert!(!fails_precedence(
        "use crate::wire::Body;
         fn send(body: FinalBody) -> Body { body.into_body() }"
    ));
}

#[test]
fn a_wire_writes_to_no_built_body() {
    assert!(fails_precedence(
        "fn rewrite(mut built: http::Request<Body>) { let body = built.body_mut(); }"
    ));
}

#[test]
fn a_wire_destructures_no_raw_params() {
    for source in [
        "fn encode(request: CompletionRequest) { let CompletionRequest { additional_params, .. } = request; }",
        "fn encode(request: CompletionRequest) { let CompletionRequest { additional_params: raw, .. } = request; }",
        "fn encode(requests: Vec<CompletionRequest>) { requests.into_iter().map(|CompletionRequest { additional_params, .. }| additional_params); }",
    ] {
        assert!(fails_precedence(source), "{source}");
    }
    // The allowlist holds for a pattern as for a field read: a document
    // part's own `additional_params` is another field.
    let document =
        "fn part(document: Document) { let Document { additional_params, .. } = document; }";
    let anthropic = super::guards::offenders(
        "crates/rig-core/src/providers/anthropic/completion.rs",
        document,
    );
    assert_eq!(anthropic, Ok(Vec::new()));
    assert!(fails_precedence(document));
}

#[test]
fn a_glob_import_of_body_resolves() {
    for source in [
        "use crate::wire::Body::*;
         fn rewrite(body: &mut crate::wire::Body) { if let Bytes(bytes) = body { bytes.clear(); } }",
        "use crate::wire::Body::*;
         fn encode(bytes: Vec<u8>) -> crate::wire::Body { Bytes(bytes) }",
        "use crate::wire::{Body as B};
         use B::*;
         fn encode(form: Form) -> B { Multipart(form) }",
    ] {
        assert!(fails_precedence(source), "{source}");
    }
    // A glob of another module does not make every `Bytes` a body.
    assert!(!fails_precedence(
        "use crate::types::*;
         fn size(bytes: Bytes) -> usize { bytes.len() }"
    ));
}

/// `Self` in an `impl` of `Body`, a qualified `<Body>::X` and a macro that
/// splices a variant after `Body` all reach `Body::Bytes` without naming it.
#[test]
fn a_body_reached_without_its_variant_path_fails() {
    for source in [
        "impl crate::wire::Body {
             pub(crate) fn raw(bytes: Vec<u8>) -> Self { Self::Bytes(bytes) }
         }",
        "use crate::wire::Body;
         impl From<Vec<u8>> for Body { fn from(bytes: Vec<u8>) -> Self { Self::Bytes(bytes) } }",
        "fn encode(bytes: Vec<u8>) -> crate::wire::Body { <crate::wire::Body>::Bytes(bytes) }",
        "use crate::wire::{Body as B};
         fn encode(form: Form) -> B { <B>::Multipart(form) }",
        "macro_rules! b { ($v:ident, $x:expr) => { crate::wire::Body::$v($x) } }
         fn encode(bytes: Vec<u8>) -> crate::wire::Body { b!(Bytes, bytes) }",
        "macro_rules! b { ($t:path, $x:expr) => { $t($x) } }
         fn encode(bytes: Vec<u8>) { b!(crate::wire::Body, bytes); }",
    ] {
        assert!(fails_precedence(source), "{source}");
    }
    // A macro that names `Body::empty()` sends no body, and another type's
    // `impl` is not `Body`'s.
    for source in [
        "fn send(builder: Builder) { builder.body(crate::wire::Body::empty()); }",
        "macro_rules! on_route { ($c:expr) => { match $c { Self::Chat(w) => w } } }",
        "impl Payload { fn bytes(&self) -> usize { 0 } }",
    ] {
        assert!(!fails_precedence(source), "{source}");
    }
}

#[test]
fn test_items_are_not_guarded() {
    assert!(
        guarded(
            "#[cfg(test)]
             mod tests { fn build() { let raw = request.additional_params.clone(); } }"
        )
        .is_empty()
    );
}

#[test]
fn a_file_with_a_completion_wire_is_found() {
    use super::guards::holds_a_completion_wire;
    let wire = "impl Wire for Chat { type Op = crate::operation::Completion; }";
    assert_eq!(holds_a_completion_wire(wire), Ok(true));
    let target = "impl crate::completion::ReplayTarget for Chat {}";
    assert_eq!(holds_a_completion_wire(target), Ok(true));
    let embeddings = "impl Wire for Embeddings { type Op = crate::operation::Embed; }";
    assert_eq!(holds_a_completion_wire(embeddings), Ok(false));
    let tested = "#[cfg(test)] impl ReplayTarget for Fake {}";
    assert_eq!(holds_a_completion_wire(tested), Ok(false));
}

#[test]
fn a_wire_reads_and_sets_no_provider_options() {
    for source in [
        "fn encode(request: &CompletionRequest) -> bool { request.provider_options.is_empty() }",
        "fn encode(request: CompletionRequest) { let CompletionRequest { provider_options, .. } = request; }",
        "fn encode(request: CompletionRequest) { let copy = request.provider_options(ProviderOptions::new()); }",
        "fn encode(mut request: CompletionRequest) { request.provider_options = ProviderOptions::new(); }",
    ] {
        assert!(fails_precedence(source), "{source}");
    }
}

/// The findings of the `extras-off-decode-path` guard in `source`, as the
/// decode-path file `file`.
fn decoding(file: &str, source: &str) -> Vec<String> {
    super::extras::offenders(file, source, true)
        .unwrap_or_else(|error| panic!("the source parses: {error}"))
}

const CHAT: &str = "crates/rig-core/src/providers/openai/wire/chat.rs";

#[test]
fn a_decoder_names_no_extension_module_in_any_import_form() {
    for source in [
        "use crate::providers::openrouter::{extension as ext};",
        "use crate::providers::openrouter::{self, extension::*};",
        "use super::super::openrouter::extension;",
        "use crate::providers::openrouter::extension::reply::COST as Cost;",
        "use crate::providers::openrouter as or;
         fn read(schema: or::extension::OpenRouterShared) {}",
        "use crate::providers::*;
         fn read(schema: openrouter::extension::OpenRouterShared) {}",
        "type Schema = crate::providers::openrouter::extension::OpenRouterShared;",
        "fn read(reply: &CompletionResponse) {
             let cost = reply.extra(crate::providers::openrouter::extension::reply::COST);
         }",
        "macro_rules! extras { ($i:ident) => { crate::providers::openrouter::extension::$i } }",
        "macro_rules! extras { ($i:ident) => { super::extension::$i } }",
        "pub use super::extension::OpenRouterExt;",
    ] {
        let findings = decoding(CHAT, source);
        assert!(!findings.is_empty(), "{source}");
        assert!(
            findings
                .iter()
                .all(|finding| finding.starts_with("extras-off-decode-path: ")),
            "{findings:?}"
        );
    }
}

#[test]
fn a_decoder_names_no_extension_trait_in_any_import_form() {
    for source in [
        "use crate::completion::provider_options::ProviderExtension as Ext;",
        "use crate::completion::{ProviderExtension, CompletionResponse};",
        "use crate::completion::provider_options::{self as po};
         fn read<P: po::ProviderExtension>(raw: &Value) {}",
        "use crate::completion::*;
         fn read<P: ProviderExtension>(raw: &Value) {}",
        "use crate::completion::*;
         impl ProviderExtension for Usage {}",
    ] {
        assert!(!decoding(CHAT, source).is_empty(), "{source}");
    }
    // An alias is followed to its use.
    let aliased = decoding(
        CHAT,
        "use crate::completion::provider_options::ProviderExtension as Ext;
         fn read<P: Ext>(raw: &Value) {}",
    );
    assert_eq!(aliased.len(), 2, "{aliased:?}");
}

#[test]
fn a_decoder_reads_no_reply_key_through_a_generic_helper() {
    for source in [
        "use crate::completion::ExtraKey as Key;",
        "fn read<T: crate::completion::KeyTarget>() {}",
        "type Bound<P, V> = crate::completion::ExtraKey<crate::completion::On<P>, V>;",
        "macro_rules! key { ($t:ty, $v:ty) => { crate::completion::ExtraKey<$t, $v> } }",
        "fn read<S, V>(key: crate::completion::ExtraKey<crate::completion::Schema<S>, V>) {}",
        "use crate::completion::*;
         fn read<V>(response: &CompletionResponse, key: ExtraKey<impl KeyTarget, V>) {
             let _ = response.extra(key);
         }",
    ] {
        assert!(!decoding(CHAT, source).is_empty(), "{source}");
    }
    // A test module reads reply keys freely.
    assert_eq!(
        decoding(
            CHAT,
            "#[cfg(test)]
             mod tests {
                 use crate::completion::{ExtraKey, KeyTarget};
                 fn read<V>(response: &CompletionResponse, key: ExtraKey<impl KeyTarget, V>) {
                     let _ = response.extra(key);
                 }
             }",
        ),
        Vec::<String>::new()
    );
}

#[test]
fn a_decoder_writes_no_citation_past_the_fold() {
    for source in [
        "use crate::message::Citation;
         fn cite() -> Citation { Citation { span: None, sources: Vec::new() } }",
        "use crate::message::{citation::Span as S};
         fn span() -> S { S { start: 0, end: 4 } }",
        "use crate::message::Text;
         fn cite(text: Text) -> Text { Text::with_citations(text, []) }",
        "use crate::message::Text as T;
         fn span(text: &T) { let _ = T::span(text, 0..4); }",
        "fn spans(texts: &[crate::message::Text]) { texts.iter().map(crate::message::Text::span); }",
        "fn cite(text: Text) -> Text { text.with_citations([]) }",
        "fn span(text: &Text) { let _ = text.span(0..4); }",
        "use crate::completion::message::citation;
         fn cite(text: &mut Text) { citation::attach(text, Vec::new(), Vec::new(), \"p\", 0); }",
    ] {
        let findings = decoding(CHAT, source);
        assert!(!findings.is_empty(), "{source}");
        assert!(
            findings
                .iter()
                .all(|finding| finding.starts_with("extras-off-decode-path: ")),
            "{findings:?}"
        );
    }
    // Handing a citation to the fold, or a tracing span, passes.
    for source in [
        "use crate::wire::{SpanUnit, WireCitation, WireSpan};
         fn cite(out: &mut Out<'_, Completion>) {
             out.cite(0, WireCitation::new(Some(WireSpan::new(0, 4, SpanUnit::Chars)), Vec::new()));
         }",
        "fn trace() { let span = tracing::Span::current(); let _ = span.id(); }",
    ] {
        assert_eq!(decoding(CHAT, source), Vec::<String>::new(), "{source}");
    }
}

#[test]
fn a_companion_crates_extension_is_off_its_decode_path_too() {
    let findings = decoding(
        "crates/rig-bedrock/src/completion.rs",
        "use crate::extension::BedrockExt;",
    );
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("crates/rig-bedrock/src/completion.rs:1"),
        "{findings:?}"
    );
    use super::extras::in_extension_module;
    for file in [
        "crates/rig-bedrock/src/extension.rs",
        "crates/rig-bedrock/src/extension/options.rs",
        "crates/rig-core/src/providers/openrouter/extension.rs",
        "crates/rig-core/src/providers/openai/extension/responses.rs",
    ] {
        assert!(in_extension_module(file), "{file}");
    }
    assert!(!in_extension_module(
        "crates/rig-core/src/providers/openrouter/mod.rs"
    ));
}

#[test]
fn what_the_decode_path_may_still_write() {
    for source in [
        "pub mod extension;",
        "mod extension {
             use crate::completion::ProviderExtension;
             pub struct OpenRouter;
         }",
        "fn suffix(path: &std::path::Path) -> bool {
             let extension = path.extension();
             extension.is_some()
         }",
        "#[cfg(test)]
         mod tests { use super::extension::OpenRouterExt; }",
        "use crate::completion::{CompletionResponse, ProviderOptions};",
    ] {
        assert_eq!(decoding(CHAT, source), Vec::<String>::new(), "{source}");
    }
}

#[test]
fn an_extension_item_is_re_exported_nowhere() {
    let reexports = |source: &str| {
        super::extras::offenders("src/lib.rs", source, false)
            .unwrap_or_else(|error| panic!("the source parses: {error}"))
    };
    for source in [
        "pub use rig_core::providers::openrouter::extension::OpenRouterExt;",
        "pub use rig_core::providers::openrouter::{extension::*};",
        "pub(crate) use rig_core::providers::openrouter::extension;",
        "pub type OpenRouter = rig_core::providers::openrouter::extension::OpenRouterExt;",
    ] {
        assert_eq!(reexports(source).len(), 1, "{source}");
    }
    for source in [
        "use rig_core::providers::openrouter::extension::OpenRouterExt;",
        "pub use rig_core::completion::{ExtraKey, ProviderExtension};",
        "pub use rig_core::providers;",
    ] {
        assert!(reexports(source).is_empty(), "{source}");
    }
}

/// The directory names under the workspace's `folder`.
fn member_dirs(folder: &str) -> Vec<String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(folder);
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect()
}

/// CI selects the corpus by the glob [`checks::CORPUS_PACKAGES`], so every
/// corpus crate must be named by it, and none may be published.
#[test]
fn every_corpus_crate_is_selected_by_the_corpus_glob_and_unpublished() {
    let prefix = checks::CORPUS_PACKAGES.trim_end_matches('*');
    let dirs = member_dirs("corpus");
    assert!(dirs.len() > 5, "found {dirs:?}");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../corpus");
    for dir in &dirs {
        let manifest = std::fs::read_to_string(root.join(dir).join("Cargo.toml"))
            .unwrap_or_else(|error| panic!("{dir}: {error}"));
        let package = manifest.split("\n[").next().unwrap_or_default();
        let lines: Vec<&str> = package.lines().map(str::trim).collect();
        assert!(
            lines.contains(&format!("name = \"{prefix}{dir}\"").as_str()),
            "corpus/{dir} must be the package `{prefix}{dir}`"
        );
        assert!(
            lines.contains(&"publish = false"),
            "corpus/{dir} must be `publish = false`"
        );
    }
}

/// The redaction guard finds the library named however an import is laid
/// out, and nothing that only looks like it.
#[test]
fn the_redact_guard_finds_every_way_to_name_the_library() {
    use super::execute::names_redact;

    let named = [
        "use rig_core::redact;",
        "let shown = rig_core::redact::text(line);",
        "use rig_core::{message, redact};",
        "use rig_core::{\n    message,\n    redact,\n};",
        "use rig_core::{\n    completion::{Message, Usage},\n    redact as secrets,\n};",
        "use rig_harness::rig_core::{\n    effect::Answered,\n    redact\n};",
        "let found = crate::redact::find(text);",
    ];
    for source in named {
        assert!(names_redact(source).is_some(), "{source}");
    }
    let not = [
        "fn redact(text: &str) {}",
        "self.redact_model_feedback()",
        "/// See [`rig_core::redact`].",
        "use rig_core::{message, tool};\nlet redact = 1;",
        ".after(rig_basics::redact::RedactSystems)",
    ];
    for source in not {
        assert_eq!(names_redact(source), None, "{source}");
    }
    assert_eq!(
        names_redact("use std::io;\nuse rig_core::{\n    redact,\n};"),
        Some(3)
    );
}

#[test]
fn guard_agent_stepper_seeds_its_lockfile_from_the_workspace_root() {
    let all = checks::all();
    let check = all
        .iter()
        .find(|check| check.id == "guard-agent-stepper")
        .unwrap();
    let first = &check.steps[0];
    assert_eq!(first.program, "@copy");
    assert_eq!(
        first.args,
        ["Cargo.lock", "tests/fixtures/agent_run_stepper/Cargo.lock"]
    );

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let extra_locks: Vec<String> = execute::tracked_inputs(root)
        .unwrap()
        .into_iter()
        .filter(|path| path.ends_with("/Cargo.lock"))
        .collect();
    assert!(
        extra_locks.is_empty(),
        "standalone fixtures must gitignore Cargo.lock and seed from the root lockfile: {extra_locks:?}"
    );
}

#[test]
fn a_shard_of_the_plan_partitions_only_the_test_run() {
    use plan::Shards::{One, Three};
    let args = |shard: Option<&str>, shards| {
        let mut checks = vec![fake_check("tests", "true"), fake_check("clippy", "true")];
        partition(&mut checks, shard, shards).map(|()| {
            checks
                .iter()
                .flat_map(|c| &c.steps)
                .map(|s| s.args.clone())
                .collect::<Vec<_>>()
        })
    };
    let plain = ["-c", "true"];
    let first = ["-c", "true", "--partition", "hash:1/3"];
    let second = ["-c", "true", "--partition", "hash:2/3"];
    let third = ["-c", "true", "--partition", "hash:3/3"];
    assert_eq!(
        args(Some("1/3"), Three).ok(),
        Some(vec![
            first.map(str::to_owned).to_vec(),
            plain.map(str::to_owned).to_vec()
        ])
    );
    assert_eq!(
        args(Some("2/3"), Three).ok(),
        Some(vec![
            second.map(str::to_owned).to_vec(),
            plain.map(str::to_owned).to_vec()
        ])
    );
    assert_eq!(
        args(Some("3/3"), Three).ok(),
        Some(vec![
            third.map(str::to_owned).to_vec(),
            plain.map(str::to_owned).to_vec()
        ])
    );
    for (shard, shards) in [(Some("1/1"), One), (None, One), (None, Three)] {
        assert_eq!(
            args(shard, shards).ok(),
            Some(vec![
                plain.map(str::to_owned).to_vec(),
                plain.map(str::to_owned).to_vec()
            ])
        );
    }
    // A leg that disagrees with the plan about the split fails.
    for (shard, shards) in [
        ("", One),
        ("", Three),
        ("1/1", Three),
        ("1/2", Three),
        ("1/3", One),
        ("2/3", One),
        ("3/3", One),
        ("4/3", Three),
    ] {
        assert!(args(Some(shard), shards).is_err(), "{shard}");
    }
}

#[test]
fn broad_clippy_uses_warmed_groups_and_narrow_clippy_stays_scoped() {
    let Some(root) = Path::new(env!("CARGO_MANIFEST_DIR")).parent() else {
        panic!("xtask manifest has a workspace root parent");
    };
    let all = checks::all();
    let Ok(raw_metadata) = output(
        root,
        "cargo",
        &["metadata", "--locked", "--no-deps", "--format-version", "1"],
    ) else {
        panic!("cargo metadata should succeed");
    };
    let Ok(metadata): Result<Value, _> = serde_json::from_str(&raw_metadata) else {
        panic!("cargo metadata should parse as JSON");
    };
    let Ok(graph) = graph::Graph::from_metadata(&metadata) else {
        panic!("graph should parse from metadata");
    };
    let resolve_clippy = |plan: &BTreeMap<String, plan::Scope>| -> Vec<Step> {
        let Ok(checks) = resolve(root, &graph, &all, plan, |id| id == "clippy") else {
            panic!("clippy plan should resolve");
        };
        let Some(check) = checks.into_iter().next() else {
            panic!("clippy check should be present");
        };
        check.steps
    };
    let full_clippy = resolve_clippy(&plan::full(&all));

    // Broad PR touching rig-core + harness + an untested example matches Scope::Full steps.
    let Some(example_name) = graph
        .packages
        .iter()
        .find(|p| p.untested_example && !p.default_member)
        .map(|p| p.name.clone())
    else {
        panic!("workspace should contain an untested non-default example");
    };
    let broad_all = BTreeMap::from([(
        "clippy".to_owned(),
        plan::Scope::Packages(BTreeMap::from([
            ("rig-core".to_owned(), graph::Features::All),
            ("rig-harness".to_owned(), graph::Features::All),
            (example_name, graph::Features::All),
        ])),
    )]);
    assert_eq!(resolve_clippy(&broad_all), full_clippy);

    // Broad core/cassette PR without harness or untested examples runs only the warmed default-members step.
    let core_only = BTreeMap::from([(
        "clippy".to_owned(),
        plan::Scope::Packages(BTreeMap::from([
            ("rig-core".to_owned(), graph::Features::All),
            ("rig-cassette".to_owned(), graph::Features::All),
        ])),
    )]);
    assert_eq!(
        resolve_clippy(&core_only),
        full_clippy.get(..1).unwrap_or_default()
    );

    // Facade-only PR runs only the warmed default-members step when neither harness nor untested examples are selected.
    let facade_only = BTreeMap::from([(
        "clippy".to_owned(),
        plan::Scope::Packages(BTreeMap::from([("rig".to_owned(), graph::Features::All)])),
    )]);
    assert_eq!(
        resolve_clippy(&facade_only),
        full_clippy.get(..1).unwrap_or_default()
    );

    // Narrow store PR keeps package-scoped clippy so store test targets are still linted.
    let store_only = BTreeMap::from([(
        "clippy".to_owned(),
        plan::Scope::Packages(BTreeMap::from([
            (
                "rig".to_owned(),
                graph::Features::Default(BTreeSet::from(["qdrant".to_owned()])),
            ),
            (
                "rig-vector-stores".to_owned(),
                graph::Features::Default(BTreeSet::from(["qdrant".to_owned()])),
            ),
            (
                "rig-service-tests".to_owned(),
                graph::Features::Default(BTreeSet::from(["qdrant".to_owned()])),
            ),
        ])),
    )]);
    let steps = resolve_clippy(&store_only);
    assert_eq!(steps.len(), 1);
    assert!(
        steps
            .first()
            .is_some_and(|step| step.args.contains(&"rig-vector-stores/qdrant".to_owned()))
    );
}

#[test]
fn a_package_checked_feature_by_feature_declares_some() {
    let metadata = serde_json::json!({"packages": [
        {"name": "stores", "features": {"default": [], "one": ["dep:one"], "two": []}},
        {"name": "plain", "features": {"default": []}},
    ]});
    let features = execute::features_of(&metadata, "stores").unwrap();
    assert_eq!(features, ["one", "two"]);
    for empty in ["plain", "renamed-away"] {
        assert!(execute::features_of(&metadata, empty).is_err(), "{empty}");
    }
}
