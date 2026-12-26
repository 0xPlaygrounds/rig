use super::*;
use crate::{support::output, verify::checks};
use std::{path::PathBuf, sync::OnceLock};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

/// The plan for `paths` over this checkout.
fn planned(paths: &[&str]) -> BTreeMap<String, Scope> {
    planned_with(paths, |_| Err(invalid("unexpected comparison"))).0
}

fn planned_with(
    paths: &[&str],
    read_pair: impl Fn(&str) -> Result<(String, String), Error>,
) -> (BTreeMap<String, Scope>, Vec<String>) {
    let (graph, files) = checkout();
    let paths = paths.iter().map(|p| (*p).to_owned()).collect();
    plan(&root(), graph, &checks::all(), files, &paths, read_pair).unwrap()
}

/// This checkout's graph and tracked files, read once per test process.
fn checkout() -> &'static (Graph, Vec<String>) {
    static CHECKOUT: OnceLock<(Graph, Vec<String>)> = OnceLock::new();
    CHECKOUT.get_or_init(|| {
        let root = root();
        let metadata: serde_json::Value = serde_json::from_str(
            &output(
                &root,
                "cargo",
                &["metadata", "--locked", "--no-deps", "--format-version", "1"],
            )
            .unwrap(),
        )
        .unwrap();
        let files = output(&root, "git", &["ls-files"])
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        (Graph::from_metadata(&metadata).unwrap(), files)
    })
}

fn packages<'a>(plan: &'a BTreeMap<String, Scope>, id: &str) -> &'a BTreeMap<String, Features> {
    match plan.get(id) {
        Some(Scope::Packages(packages)) => packages,
        other => panic!("{id}: {other:?}"),
    }
}

fn with(features: &[&str]) -> Features {
    Features::Default(features.iter().map(|f| (*f).to_owned()).collect())
}

#[test]
fn a_store_change_runs_the_store_and_its_docker_suite_in_the_service_check() {
    let plan = planned(&["crates/rig-stores/src/qdrant.rs"]);
    let services = packages(&plan, "service-tests");
    assert_eq!(services.get("rig-stores"), Some(&with(&["qdrant"])));
    assert_eq!(services.get("rig-service-tests"), Some(&with(&["qdrant"])));
    assert_eq!(services.len(), 2, "{services:?}");
    // A store change beside a launcher change keeps the facade's default
    // tests, and alone runs them too (over-selected), without the store.
    let both = planned(&[
        "crates/rig-cli/src/run.rs",
        "crates/rig-stores/src/qdrant.rs",
    ]);
    assert_eq!(packages(&both, "tests").get("rig"), Some(&with(&[])));
    let tests = BTreeMap::from([("rig".to_owned(), with(&[]))]);
    assert_eq!(packages(&plan, "tests"), &tests);
    for skipped in [
        "core-all",
        "conformance",
        "effect-corpus",
        "kernel-only",
        "default-check",
        "dependency-floors",
        "wasm-rig-core",
    ] {
        assert!(!plan.contains_key(skipped), "{skipped}");
    }
    // The facade guard builds every facade feature, the store's among them.
    assert_eq!(plan.get("guard-facade-features"), Some(&Scope::Full));
}

/// A core change's doctests build what the test run builds, and its store
/// doctests what the service suites build, so each reuses that build.
#[test]
fn a_core_change_leaves_the_store_doctests_to_the_services_job() {
    let plan = planned(&["crates/rig-core/src/lib.rs"]);
    let tests = packages(&plan, "tests");
    assert!(tests.contains_key("rig-core"));
    assert_eq!(packages(&plan, "doctests"), tests);
    let services = packages(&plan, "service-tests");
    assert!(services.contains_key("rig-lancedb"));
    assert_eq!(packages(&plan, "store-doctests"), services);
}

#[test]
fn a_shared_input_or_a_path_in_no_package_runs_everything() {
    let full = full(&checks::all());
    for path in [
        ".github/workflows/ci.yaml",
        ".config/nextest.toml",
        "xtask/src/main.rs",
        "test-support/unowned.txt",
        "LICENSE",
    ] {
        assert_eq!(planned(&[path]), full, "{path}");
    }
}

#[test]
fn documentation_outside_the_packages_runs_only_the_tree_guards() {
    let plan = planned(&["DEVELOPING.md", "docs/guide.md"]);
    let ids: Vec<&str> = plan.keys().map(String::as_str).collect();
    assert_eq!(
        ids,
        ["acceptance", "bank", "fmt", "source-guards", "tooling"]
    );
}

#[test]
fn a_member_manifest_runs_the_floors_and_the_compile_guards() {
    let plan = planned(&["crates/rig-stores/Cargo.toml"]);
    for id in [
        "dependency-floors",
        "guard-facade-features",
        "guard-dependency-rename",
    ] {
        assert_eq!(plan.get(id), Some(&Scope::Full), "{id}");
    }
}

#[test]
fn a_file_read_from_another_package_runs_the_readers_own_tests_only() {
    // rig-core's tests read the cassettes; its dependents do not.
    let plan = planned(&["crates/rig-cassette/fixtures/cassettes/openai/chat.yaml"]);
    let tests = packages(&plan, "tests");
    assert_eq!(tests.get("rig-core"), Some(&Features::All));
    assert_eq!(tests.get("rig-cassette"), Some(&Features::All));
    assert!(!tests.contains_key("rig-stores"), "{tests:?}");
}

#[test]
fn the_kernel_alone_runs_its_own_checks() {
    let kernel = planned(&["crates/rig-ecs/src/lib.rs"]);
    assert!(kernel.contains_key("kernel-only"));
    assert!(!kernel.contains_key("core-all"));
    assert!(!planned(&["crates/rig-stores/src/qdrant.rs"]).contains_key("kernel-only"));
}

/// The browser build of a wasm example runs when its package changes.
#[test]
fn the_browser_builds_run_for_their_packages() {
    let candle = planned(&["examples/candle_wasm_chat/src/lib.rs"]);
    assert!(candle.contains_key("wasm-candle_wasm_chat"));
    assert!(!planned(&["crates/rig-stores/src/qdrant.rs"]).contains_key("wasm-candle_wasm_chat"));
}

#[test]
fn a_core_change_runs_the_isolated_graphs_and_every_store() {
    let plan = planned(&["crates/rig-core/src/lib.rs"]);
    for id in [
        "core-all",
        "conformance",
        "effect-corpus",
        "guard-arbitrary-precision",
        "guard-macro-hygiene",
        "wasm-rig-core",
    ] {
        assert!(plan.contains_key(id), "{id}");
    }
    // xtask dev-depends on rig-core; its tests run once, in `tooling`.
    assert!(!packages(&plan, "tests").contains_key("xtask"));
    let Features::Default(stores) = packages(&plan, "service-tests")
        .get("rig-service-tests")
        .unwrap()
        .clone()
    else {
        panic!("the service suite runs with its store features");
    };
    for store in ["mongodb", "neo4j", "postgres", "qdrant", "sqlite"] {
        assert!(stores.contains(store), "{store}: {stores:?}");
    }
}

/// Every service suite sits behind a store feature, so a change no store
/// feature observes leaves the suites out instead of running zero tests; a
/// store whose own tests observe it (rig-lancedb's dev-dependency on
/// rig-agent) still runs them there, not in `tests`.
#[test]
fn a_change_no_store_observes_skips_the_service_suite() {
    let plan = planned(&["crates/rig-agent/src/lib.rs"]);
    let services = packages(&plan, "service-tests");
    assert!(!services.contains_key("rig-service-tests"), "{services:?}");
    assert!(services.keys().all(|name| STORES.contains(&name.as_str())));
    assert!(!packages(&plan, "tests").contains_key("rig-lancedb"));
}

/// The launcher's process tests run on macOS whenever the launcher changes.
#[test]
fn a_launcher_change_runs_the_process_tests() {
    assert!(planned(&["crates/rig-cli/src/run.rs"]).contains_key("process-tests"));
    assert!(!planned(&["crates/rig-stores/src/qdrant.rs"]).contains_key("process-tests"));
}

#[test]
fn holder_process_tests_run_on_macos_beside_the_normal_linux_suite() {
    let id = "holder-process-tests";
    assert_eq!(checks::job(id), "macos");
    for path in [
        "crates/rig-hold/src/pty.rs",
        "crates/rig-hold/tests/pressure.rs",
    ] {
        let plan = planned(&[path]);
        assert!(plan.contains_key(id));
        assert!(packages(&plan, "tests").contains_key("rig-hold"));
        assert!(!plan.contains_key("process-tests"));
    }
    assert!(!planned(&["crates/rig-cli/src/run.rs"]).contains_key(id));
    assert!(!planned(&["crates/rig-stores/src/qdrant.rs"]).contains_key(id));
}

#[test]
fn the_plan_round_trips_through_its_ci_encoding() {
    let plan = planned(&["crates/rig-stores/src/qdrant.rs"]);
    assert_eq!(decode(&encode(&plan)).unwrap(), plan);
}

/// Every job a check belongs to is a job of `ci.yaml` running
/// `cargo xtask verify --job <job>`, and the aggregator waits on every job.
#[test]
fn every_check_job_is_a_workflow_job_the_aggregator_needs() {
    let text = std::fs::read_to_string(root().join(".github/workflows/ci.yaml")).unwrap();
    let workflow: serde_yaml::Value = serde_yaml::from_str(&text).unwrap();
    let jobs = workflow.get("jobs").unwrap().as_mapping().unwrap();
    let needs: Vec<&str> = jobs
        .get("required")
        .and_then(|job| job.get("needs"))
        .and_then(|needs| needs.as_sequence())
        .unwrap()
        .iter()
        .filter_map(|need| need.as_str())
        .collect();
    for (name, _) in jobs {
        let name = name.as_str().unwrap();
        assert!(name == "required" || needs.contains(&name), "{name}");
    }
    for check in checks::all() {
        let job = checks::job(&check.id);
        let runs = jobs
            .get(job)
            .and_then(|job| job.get("steps"))
            .and_then(|steps| steps.as_sequence())
            .is_some_and(|steps| {
                steps.iter().any(|step| {
                    step.get("run").and_then(|run| run.as_str())
                        == Some(&format!("cargo xtask verify --job {job}"))
                })
            });
        assert!(runs, "{}: job {job} does not run it", check.id);
    }
    let macos = jobs.get("macos").and_then(|job| job.get("runs-on"));
    assert_eq!(macos.and_then(|r| r.as_str()), Some("macos-latest"));
}

#[test]
fn a_file_library_code_compiles_in_changes_that_package_and_its_dependents() {
    // rig-test-support embeds the image with `include_bytes!`; the cassette
    // suites that send it depend on rig-test-support.
    let plan = planned(&["tests/data/red_square.png"]);
    let tests = packages(&plan, "tests");
    assert_eq!(tests.get("rig-test-support"), Some(&Features::All));
    assert!(tests.contains_key("rig-cassette"), "{tests:?}");
    // A read names a path, not a string prefix of one.
    let sibling = planned(&["tests/data/red_square.png.orig"]);
    let tests = packages(&sibling, "tests");
    assert!(!tests.contains_key("rig-test-support"), "{tests:?}");
}

fn lock_plan(lockfiles: Result<(String, String), Error>) -> (BTreeMap<String, Scope>, Vec<String>) {
    let root = Path::new("/repo");
    let graph = Graph::from_metadata(&serde_json::json!({"packages": [
        {"name": "member", "manifest_path": "/repo/member/Cargo.toml"},
        {"name": "observer", "manifest_path": "/repo/observer/Cargo.toml",
         "dependencies": [{"name": "member", "path": "/repo/member"}]},
        {"name": "unrelated", "manifest_path": "/repo/unrelated/Cargo.toml"}
    ]}));
    let Ok(graph) = graph else {
        panic!("invalid test graph")
    };
    let result = plan(
        root,
        &graph,
        &checks::all(),
        &[],
        &BTreeSet::from(["Cargo.lock".into()]),
        |_| match &lockfiles {
            Ok(pair) => Ok(pair.clone()),
            Err(error) => Err(invalid(error.to_string())),
        },
    );
    let Ok(result) = result else {
        panic!("could not plan lockfile change")
    };
    result
}

#[test]
fn a_lockfile_member_bump_runs_its_observers() {
    let base = r#"version = 4
[[package]]
name = 'middle'
version = '0.1.0'
source = 'registry+https://example.com'
[[package]]
name = 'member'
version = '1.0.0'
"#;
    for (current, detail) in [
        (base.replace("1.0.0", "1.0.1"), "1.0.0 -> 1.0.1"),
        (
            format!("{base}dependencies = ['middle']\n"),
            "(dependencies changed)",
        ),
    ] {
        let (plan, why) = lock_plan(Ok((base.into(), current)));
        let tests = packages(&plan, "tests");
        assert_eq!(tests.get("member"), Some(&Features::All));
        assert_eq!(tests.get("observer"), Some(&with(&[])));
        assert!(!tests.contains_key("unrelated"));
        assert_eq!(plan.get("dependency-floors"), Some(&Scope::Full));
        let reason = format!("member {detail} (affects member)");
        assert!(why.iter().any(|line| line.contains(&reason)), "{why:?}");
    }
}

#[test]
fn a_lockfile_external_bump_reaches_members_through_external_edges() {
    let base = r#"version = 4
[[package]]
name = 'member'
version = '0.1.0'
dependencies = ['middle']
[[package]]
name = 'middle'
version = '0.1.0'
source = 'registry+https://example.com'
dependencies = ['leaf 1.0.0', 'leaf 2.0.0']
[[package]]
name = 'leaf'
version = '1.0.0'
source = 'registry+https://example.com'
checksum = 'aaa'
[[package]]
name = 'leaf'
version = '2.0.0'
source = 'git+https://example.com/leaf#bbb'
"#;
    for (current, detail) in [
        (base.replace("1.0.0", "1.0.1"), "1.0.0 -> 1.0.1"),
        (base.replace("'aaa'", "'ccc'"), "(checksum changed)"),
        (base.replace("#bbb", "#ccc"), "(source changed)"),
        (
            base.replace("dependencies = ['middle']\n", "")
                .replace("'aaa'", "'ccc'"),
            "(checksum changed)",
        ),
    ] {
        let (plan, why) = lock_plan(Ok((base.into(), current)));
        let tests = packages(&plan, "tests");
        assert_eq!(tests.get("member"), Some(&Features::All));
        assert!(tests.contains_key("observer"));
        assert!(!tests.contains_key("unrelated"));
        // Dropping middle also changes the member entry, so pin leaf's own reach.
        let reason = format!("leaf {detail} (affects member)");
        assert!(why.iter().any(|line| line.contains(&reason)), "{why:?}");
    }
}

#[test]
fn an_unusable_lockfile_comparison_runs_every_check_in_full() {
    let valid = "version = 4\n[[package]]\nname = 'member'\nversion = '1.0.0'\n";
    for (lockfiles, reason) in [
        (
            Err(invalid("missing base lockfile")),
            "missing base lockfile",
        ),
        (
            Ok(("not TOML".into(), valid.into())),
            "cannot parse base lockfile",
        ),
        (
            Ok((valid.into(), "not TOML".into())),
            "cannot parse working tree lockfile",
        ),
        (
            Ok((valid.replace("version = 4", "version = 3"), valid.into())),
            "format version changed from 3 to 4",
        ),
    ] {
        let (plan, why) = lock_plan(lockfiles);
        assert_eq!(plan, full(&checks::all()));
        assert!(
            why.iter().any(|line| line.contains("Cargo.lock:")
                && line.contains(reason)
                && line.contains("every check in full")),
            "{reason}: {why:?}"
        );
    }
}

fn root_manifest(base: &str, current: &str) -> (BTreeMap<String, Scope>, Vec<String>) {
    planned_with(&["Cargo.toml"], |_| {
        Ok((base.to_owned(), current.to_owned()))
    })
}

#[test]
fn workspace_dependency_edits_change_only_inheritors() {
    for (base, current) in [
        ("candle-core = '0.11'", "candle-core = '0.11.1'"),
        (
            "candle-core = { version = '0.11', features = [] }",
            "candle-core = { version = '0.11', features = ['cuda'] }",
        ),
        ("", "candle-core = '0.11'"),
        ("candle-core = '0.11'", ""),
    ] {
        let (plan, why) = root_manifest(
            &format!("[workspace.dependencies]\n{base}"),
            &format!("[workspace.dependencies]\n{current}"),
        );
        assert!(
            why.iter()
                .any(|line| line.starts_with("changed packages [\"rig-candle\"]")),
            "{why:?}"
        );
        assert_eq!(plan.get("dependency-floors"), Some(&Scope::Full));
        assert_eq!(plan.get("guard-dependency-rename"), Some(&Scope::Full));
    }
    let doc: toml::Table =
        "[target.'cfg(unix)'.build-dependencies]\nalias = { workspace = true }\nother = '1'"
            .parse()
            .unwrap();
    assert!(manifest::inherits(&doc, &BTreeSet::from(["alias"])));
    assert!(!manifest::inherits(&doc, &BTreeSet::from(["other"])));
}

#[test]
fn facade_table_edits_act_like_a_member_manifest() {
    let (plan, why) = root_manifest("[features]\nfoo = []", "[features]\nfoo = ['bar']");
    assert!(
        why.iter()
            .any(|line| line.starts_with("changed packages [\"rig\"]")),
        "{why:?}"
    );
    assert_eq!(packages(&plan, "clippy").get("rig"), Some(&Features::All));
    assert_eq!(plan.get("dependency-floors"), Some(&Scope::Full));
    assert_eq!(plan.get("guard-dependency-rename"), Some(&Scope::Full));
    assert_eq!(
        root_manifest("[features]\nfoo=[]", "[features] # comment\nfoo = []\n").0,
        planned(&[])
    );
}

#[test]
fn global_or_unusable_manifest_edits_run_every_check_in_full() {
    for (base, current, reason) in [
        (
            "[workspace]\nmembers=[]",
            "[workspace]\nmembers=['new']",
            "workspace.members",
        ),
        ("", "[profile.dev]\nopt-level=1", "profile"),
        ("", "[patch.crates-io]\nfoo={path='foo'}", "patch"),
        (
            "",
            "[workspace.lints.rust]\nunsafe_code='deny'",
            "workspace.lints",
        ),
        (
            "",
            "[workspace.package]\nedition='2024'",
            "workspace.package",
        ),
        (
            "[package]\nversion='1'",
            "[package]\nversion='2'",
            "package.version",
        ),
        ("[", "", "cannot parse base manifest"),
        ("", "[", "cannot parse working tree manifest"),
    ] {
        let (plan, why) = root_manifest(base, current);
        assert_eq!(plan, full(&checks::all()), "{reason}");
        assert!(why.iter().any(|line| line.contains(reason)), "{why:?}");
    }
    assert_eq!(planned(&["Cargo.toml"]), full(&checks::all()));
}

#[test]
fn test_support_members_select_observers_and_the_fixture_selects_its_guard() {
    let plan = planned(&["test-support/rig-test-support/src/lib.rs"]);
    let tests = packages(&plan, "tests");
    assert_eq!(tests.get("rig-test-support"), Some(&Features::All));
    assert!(tests.contains_key("rig-cassette"), "{tests:?}");
    assert!(!tests.contains_key("rig-core"), "{tests:?}");
    let mut expected = planned(&[]);
    expected.insert("guard-arbitrary-precision".into(), Scope::Full);
    assert_eq!(
        planned(&["test-support/rig-arbitrary-precision/src/lib.rs"]),
        expected
    );
    let fixture_manifest = planned(&["test-support/rig-arbitrary-precision/Cargo.toml"]);
    assert_eq!(
        fixture_manifest.get("dependency-floors"),
        Some(&Scope::Full)
    );
    assert_eq!(
        fixture_manifest.get("guard-arbitrary-precision"),
        Some(&Scope::Full)
    );
    assert_ne!(fixture_manifest, full(&checks::all()));
}

#[test]
fn a_facade_or_cassette_test_run_is_split_in_three_shards() {
    let tests_of = |name: &str| {
        BTreeMap::from([(
            "tests".to_owned(),
            Scope::Packages(BTreeMap::from([(name.to_owned(), Features::All)])),
        )])
    };
    assert_eq!(Shards::of(&tests_of("rig")), Shards::Three);
    assert_eq!(Shards::of(&tests_of("rig-cassette")), Shards::Three);
    assert_eq!(Shards::of(&full(&checks::all())), Shards::Three);
    assert_eq!(Shards::of(&BTreeMap::new()), Shards::One);
    let plugin = planned(&["plugins/rig-plugins/src/linear.rs"]);
    assert!(plugin.contains_key("tests"), "{plugin:?}");
    assert_eq!(Shards::of(&plugin), Shards::One);
    assert_eq!(Shards::Three.names(), ["1/3", "2/3", "3/3"]);
    assert_eq!(Shards::One.names(), ["1/1"]);
    assert_eq!(
        serde_json::to_string(Shards::Three.names()).ok().as_deref(),
        Some(r#"["1/3","2/3","3/3"]"#)
    );
    assert_eq!(
        serde_json::to_string(Shards::One.names()).ok().as_deref(),
        Some(r#"["1/1"]"#)
    );
}

#[test]
fn merged_rig_plugins_narrows_by_module_and_fails_closed_on_shared_files() {
    let linear = planned(&["plugins/rig-plugins/src/linear/api.rs"]);
    assert_eq!(
        packages(&linear, "tests").get("rig-plugins"),
        Some(&Features::Default(BTreeSet::from(["linear".to_owned()])))
    );
    assert!(linear.contains_key("guard-each-feature"), "{linear:?}");
    assert!(
        !linear.contains_key("native-only-rig-plugins-acp"),
        "{linear:?}"
    );
    assert!(
        !linear.contains_key("native-only-rig-plugins-bridge"),
        "{linear:?}"
    );

    // Shared `McpCorePlugin` pulls `acp` and its wasm native-only check.
    let mcp = planned(&["plugins/rig-plugins/src/mcp_client/config.rs"]);
    assert_eq!(
        packages(&mcp, "tests").get("rig-plugins"),
        Some(&Features::Default(BTreeSet::from([
            "acp".to_owned(),
            "mcp-client".to_owned(),
        ])))
    );
    assert!(mcp.contains_key("native-only-rig-plugins-acp"), "{mcp:?}");

    // Joint bridge + wayland test pulls both features in either direction.
    for joint_file in [
        "plugins/rig-plugins/src/hidden_desktop_wayland/plugin.rs",
        "plugins/rig-plugins/src/bridge/session.rs",
    ] {
        let plan = planned(&[joint_file]);
        assert_eq!(
            packages(&plan, "tests").get("rig-plugins"),
            Some(&Features::Default(BTreeSet::from([
                "bridge".to_owned(),
                "hidden-desktop-wayland".to_owned(),
            ]))),
            "{joint_file}"
        );
        assert!(
            plan.contains_key("native-only-rig-plugins-bridge"),
            "{joint_file}: {plan:?}"
        );
    }

    // Shared root source or manifest fails closed to all features.
    for shared_file in [
        "plugins/rig-plugins/src/lib.rs",
        "plugins/rig-plugins/Cargo.toml",
    ] {
        let plan = planned(&[shared_file]);
        assert_eq!(
            packages(&plan, "tests").get("rig-plugins"),
            Some(&Features::All),
            "{shared_file}"
        );
        assert!(
            plan.contains_key("native-only-rig-plugins-acp"),
            "{shared_file}"
        );
        assert!(
            plan.contains_key("native-only-rig-plugins-bridge"),
            "{shared_file}"
        );
    }

    // An upstream rig-core change still tests rig-plugins with all features.
    let core = planned(&["crates/rig-core/src/lib.rs"]);
    assert_eq!(
        packages(&core, "tests").get("rig-plugins"),
        Some(&Features::All)
    );
}

#[test]
fn merged_rig_stores_narrows_by_module_and_fails_closed_on_shared_files() {
    for qdrant_file in [
        "crates/rig-stores/src/qdrant.rs",
        "crates/rig-stores/src/qdrant/filter.rs",
    ] {
        let plan = planned(&[qdrant_file]);
        let services = packages(&plan, "service-tests");
        assert_eq!(
            services.get("rig-stores"),
            Some(&with(&["qdrant"])),
            "{qdrant_file}"
        );
        assert_eq!(
            services.get("rig-service-tests"),
            Some(&with(&["qdrant"])),
            "{qdrant_file}"
        );
        assert_eq!(services.len(), 2, "{qdrant_file}: {services:?}");
        assert!(plan.contains_key("guard-each-feature"), "{qdrant_file}");
    }

    // A store without a Docker suite in rig-service-tests only runs its own feature.
    let helix = planned(&["crates/rig-stores/src/helixdb.rs"]);
    let helix_services = packages(&helix, "service-tests");
    assert_eq!(helix_services.get("rig-stores"), Some(&with(&["helixdb"])));
    assert!(
        !helix_services.contains_key("rig-service-tests"),
        "{helix_services:?}"
    );

    // Shared root source or manifest fails closed to all features.
    for shared_file in [
        "crates/rig-stores/src/lib.rs",
        "crates/rig-stores/Cargo.toml",
    ] {
        let plan = planned(&[shared_file]);
        let services = packages(&plan, "service-tests");
        assert_eq!(
            services.get("rig-stores"),
            Some(&Features::All),
            "{shared_file}"
        );
        assert_eq!(
            services.get("rig-service-tests"),
            Some(&with(&[
                "mongodb",
                "neo4j",
                "qdrant",
                "scylladb",
                "vectorize",
            ])),
            "{shared_file}"
        );
        assert!(plan.contains_key("guard-each-feature"), "{shared_file}");
    }

    // An upstream rig-core change still tests rig-stores with all features and every service suite.
    let core = planned(&["crates/rig-core/src/lib.rs"]);
    let core_services = packages(&core, "service-tests");
    assert_eq!(core_services.get("rig-stores"), Some(&Features::All));
    assert_eq!(
        core_services.get("rig-service-tests"),
        Some(&with(&[
            "lancedb",
            "mongodb",
            "neo4j",
            "postgres",
            "qdrant",
            "scylladb",
            "sqlite",
            "vectorize",
        ]))
    );
}
