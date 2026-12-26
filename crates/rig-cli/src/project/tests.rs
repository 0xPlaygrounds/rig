#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]

use crate::LONG_VERSION;
use crate::test_support::{TempDir, TempHome, manifest_at};
use rig_harness_protocol::config::SettingsFile;

use super::*;

fn checkout() -> PathBuf {
    std::path::absolute(CHECKOUT).unwrap_or_default()
}

fn extra(plugin: &str, krate: &str, directory: PathBuf) -> Extra {
    Extra {
        plugin: plugin.to_owned(),
        krate: krate.to_owned(),
        source: Source::Path(directory),
    }
}

/// `extras`, each on, and none of rig's plugins.
fn only(extras: &[Extra]) -> Plugins {
    Plugins {
        on: extras.iter().map(|extra| extra.plugin.clone()).collect(),
        extra: extras.to_vec(),
        ..Plugins::default()
    }
}

/// The plugins of a home whose `settings.toml` is `text`.
fn home_with(text: &str) -> std::result::Result<Plugins, rig_harness_protocol::config::Error> {
    let file = SettingsFile::parse(PathBuf::from("/home/rig/settings.toml"), text)?;
    rig_harness_protocol::config::plugins(&file)
}

/// How the generated program adds the plugin of rig's named `plugin`.
fn added(plugin: &str) -> String {
    let path = built_in(plugin).map_or(plugin, |it| it.path);
    format!(".add(rig_harness::Loaded::<{path}>::new(")
}

/// The line of `manifest` that depends on `package`.
fn line<'a>(manifest: &'a str, package: &str) -> &'a str {
    let key = format!("{package} = ");
    (manifest.lines())
        .find(|line| line.starts_with(&key))
        .unwrap_or_default()
}

/// The rig dependencies of the crate in `directory` with its default features.
fn named(directory: &Path) -> BTreeSet<String> {
    dependencies(directory, &[DEFAULT.to_owned()].into())
        .unwrap_or_default()
        .into_iter()
        .map(|it| it.name)
        .filter(|name| name == "rig" || name.starts_with("rig-"))
        .collect()
}

#[test]
fn the_core_crates_are_rig_harness_and_its_rig_dependencies() {
    let mut core = named(&checkout().join("crates/rig-harness"));
    core.insert("rig-harness".to_owned());
    assert_eq!(core, CORE_CRATES.map(str::to_owned).into());
}

#[test]
fn a_home_without_plugins_builds_exactly_rigs_defaults() {
    let checkout = checkout();
    let source = RigSource::Local(checkout.clone());
    let plugins = home_with("[tui]\n").unwrap_or_default();
    let home = Home::at("/home/rig");
    let main = main_rs(&home, &plugins, &source);
    for built_in in BUILT_IN {
        assert_eq!(
            main.contains(&added(built_in.plugin)),
            built_in.on,
            "{}: {main}",
            built_in.plugin
        );
    }
    assert!(main.contains("rig_harness::PluginGroupBuilder::start::<Self>()"));
    let (manifest, used) = manifest(&home, &plugins, &source).unwrap_or_default();
    assert!(manifest.contains("\nrig-tui = "), "{manifest}");
    assert_eq!(line(&manifest, "rig-plugins"), "", "off: {manifest}");
    assert!(
        line(&manifest, "rig-basics")
            .ends_with("default-features = false, features = [\"basics\", \"traffic\", \"tui\"] }"),
        "{manifest}"
    );
    for name in ["rig-memory", "rig-reqwest", "rig-tui", "rig-basics"] {
        assert!(used.contains(name), "{name} is used");
    }
    assert!(!used.contains("rig-plugins") && !used.contains("rig-agent"));
    // No SQL driver in the default agent: the session stores come only
    // with rig-db-sessions.
    for sql in ["rig-db-sessions", "rig-sqlite", "rig-postgres"] {
        assert!(!used.contains(sql), "{sql} is not used by default");
        assert!(
            !manifest.contains(&format!("\n{sql} = ")),
            "off: {manifest}"
        );
    }
    let patch = rig_patch(&checkout, &used);
    assert_eq!(patch.lines().count(), used.len() + 1);
    let tui = quoted_path(&checkout.join("plugins/rig-tui"));
    assert!(patch.contains(&format!("\nrig-tui = {{ path = {tui} }}\n")));
    assert_eq!(
        rig_source(&source, "rig-tui").ok(),
        Some(format!("path = {tui}"))
    );
    assert!(rig_source(&source, "rig-nothing").is_err());
    assert_eq!(
        rig_source(&RigSource::Registry, "rig-tui").ok(),
        Some(format!("version = \"={VERSION}\""))
    );
}

/// Enabling the database sessions plugin adds it, and its session stores,
/// to the agent's build.
#[test]
fn enabling_database_sessions_builds_the_sql_stores() {
    const DB: &str = "rig_db_sessions::DbSessionsPlugin";
    let checkout = checkout();
    let source = RigSource::Local(checkout.clone());
    let home = Home::at("/home/rig");
    let plugins = home_with(&format!("[plugins]\nenable = [\"{DB}\"]\n"));
    assert!(plugins.is_ok(), "{plugins:?}");
    let plugins = plugins.unwrap_or_default();
    assert!(main_rs(&home, &plugins, &source).contains(&added(DB)));
    let (manifest, used) = manifest(&home, &plugins, &source).unwrap_or_default();
    assert!(manifest.contains("\nrig-db-sessions = "), "{manifest}");
    for name in ["rig-db-sessions", "rig-sqlite", "rig-postgres"] {
        assert!(used.contains(name), "{name} is used");
    }
}

#[test]
fn enable_and_disable_change_the_programs_plugin_group() {
    const FOLD: &str = "rig_fold::FoldPlugin";
    const SKILLS: &str = "rig_basics::skills::SkillsPlugin";
    let source = RigSource::Registry;
    let home = Home::at("/home/rig");
    let plugins = home_with(&format!(
        "[plugins]\nenable = [\"{FOLD}\"]\ndisable = [\"{SKILLS}\"]\n"
    ));
    assert!(plugins.is_ok(), "{plugins:?}");
    let plugins = plugins.unwrap_or_default();
    let main = main_rs(&home, &plugins, &source);
    assert!(main.contains(&added(FOLD)), "{main}");
    assert!(!main.contains(&added(SKILLS)), "{main}");
    let (manifest, _) = manifest(&home, &plugins, &source).unwrap_or_default();
    assert!(line(&manifest, "rig-tui").ends_with("default-features = false }"));
    // Its settings name and branch are what it is reported as.
    assert!(
        main.contains("Loaded::<rig_tui::fold::FoldPlugin>::new(\"rig-fold\", "),
        "{main}"
    );
    // Without the terminal view, nothing builds rig-tui, though its parts,
    // such as Key hints and the terminal title, stay on.
    let headless = home_with(&format!("[plugins]\ndisable = [\"{TUI}\"]\n")).unwrap_or_default();
    let main = main_rs(&home, &headless, &source);
    assert!(!main.contains("rig_tui::"), "{main}");
    let (manifest, _) = super::manifest(&home, &headless, &source).unwrap_or_default();
    assert!(
        !manifest.contains("rig-tui") && !manifest.contains("\"tui\""),
        "{manifest}"
    );
    assert!(
        line(&manifest, "rig-basics").ends_with("features = [\"basics\", \"traffic\"] }"),
        "{manifest}"
    );
    let refused = home_with("[plugins]\nenable = [\"rig_basics::nope::NopePlugin\"]\n")
        .err()
        .map(|why| why.to_string())
        .unwrap_or_default();
    assert!(
        refused.contains("rig_basics::nope::NopePlugin"),
        "{refused}"
    );
}

#[test]
fn a_path_plugin_gets_the_rig_crates_it_depends_on() {
    let checkout = checkout();
    // A crate outside rig that depends on what rig-tui depends on.
    let viz = [extra(
        "viz::VizPlugin",
        "viz",
        checkout.join("plugins/rig-tui"),
    )];
    let source = RigSource::Local(checkout);
    let (profile, used) =
        manifest(&Home::at("/home/rig"), &only(&viz), &source).unwrap_or_default();
    assert!(used.contains("rig-harness") && used.contains("rig-ecs"));
    assert!(!used.contains("viz"));
    // What /reload rebuilds stays at opt-level 1 with line tables; the rest
    // builds at 3 with no debug info.
    assert!(profile.contains("[profile.dev.package.\"*\"]\nopt-level = 3\ndebug = false\n"));
    for name in ["viz", "rig-harness", "rig-ecs"] {
        assert!(profile.contains(&format!(
            "\n[profile.dev.package.{name}]\nopt-level = 1\ndebug = \"line-tables-only\"\n"
        )));
    }
}

/// A path dependency of an extra by path, written out or inherited from its
/// workspace, is rebuilt when it changes, as the extra is, so it keeps line
/// tables too, from crates.io as from a checkout.
#[test]
fn a_path_plugins_own_path_dependencies_keep_line_tables() {
    let root = TempDir::new("rig-path-deps", "lines");
    for (directory, manifest) in [
        (
            "outer",
            "[package]\nname = \"outer\"\n[dependencies]\ninner = { path = \"../inner\" }\n",
        ),
        (
            "inner",
            "[package]\nname = \"inner-pkg\"\n[dependencies]\ndeep = { path = \"../deep\" }\n",
        ),
        (
            "deep",
            "[package]\nname = \"deep\"\n[dependencies]\nshared.workspace = true\n",
        ),
        (
            "",
            "[workspace]\n[workspace.dependencies]\nshared = { path = \"shared\" }\n",
        ),
        ("shared", "[package]\nname = \"shared\"\n"),
    ] {
        manifest_at(&root.join(directory), manifest);
    }
    let outer = [extra("outer::OuterPlugin", "outer", root.join("outer"))];
    let (profile, _) =
        manifest(&Home::at("/home/rig"), &only(&outer), &RigSource::Registry).unwrap_or_default();
    for name in ["outer", "inner-pkg", "deep", "shared"] {
        assert!(
            profile.contains(&format!(
                "\n[profile.dev.package.{name}]\nopt-level = 1\ndebug = \"line-tables-only\"\n"
            )),
            "{name}: {profile}"
        );
    }
}

#[test]
fn a_crate_of_another_rig_checkout_by_path_is_refused() {
    let checkout = checkout();
    let own = extra(
        "rig_plugins::x::X",
        "rig-plugins",
        checkout.join("plugins/rig-plugins"),
    );
    assert_eq!(
        foreign_rig_crate(&own, &RigSource::Local(checkout.clone())),
        None
    );
    let problem = foreign_rig_crate(&own, &RigSource::Registry).unwrap_or_default();
    assert!(
        problem.contains("name them in `[plugins] enable` instead"),
        "{problem}"
    );
    // A crate rig does not ship has no plain entry to point at.
    let renamed = extra("x::X", "mine", checkout.join("plugins/rig-plugins"));
    let problem = foreign_rig_crate(&renamed, &RigSource::Registry).unwrap_or_default();
    assert!(
        problem.contains("rig ships no crate of that name") && !problem.contains("enable"),
        "{problem}"
    );
    let home = Home::at("/home/rig");
    assert!(
        manifest(
            &home,
            &only(std::slice::from_ref(&own)),
            &RigSource::Registry
        )
        .is_err()
    );
    // An alias of the same directory is the same crate.
    let alias = extra(
        "x::X",
        "rig-plugins",
        checkout.join("plugins/rig-plugins/src/.."),
    );
    assert!(foreign_rig_crate(&alias, &RigSource::Registry).is_some());
    assert_eq!(
        foreign_rig_crate(&alias, &RigSource::Local(checkout.join("crates/.."))),
        None
    );
    // A crate outside every rig checkout is the user's own.
    let viz = extra("viz::VizPlugin", "viz", PathBuf::from("/home/viz"));
    assert_eq!(foreign_rig_crate(&viz, &RigSource::Registry), None);
    // Nor is a directory that is not there.
    let gone = extra("x::X", "acp", checkout.join("plugins/acp"));
    assert_eq!(foreign_rig_crate(&gone, &RigSource::Registry), None);
}

/// The project's `Cargo.lock` starts from the checkout's, and again
/// whenever the checkout's changes, such as after a pull or a switch to
/// another checkout, or a start from crates.io came between; otherwise it
/// keeps what cargo resolved.
#[test]
fn the_lock_is_seeded_again_when_the_checkouts_changes() {
    let root = TempDir::new("rig-lock", "seed");
    let checkout = root.join("checkout");
    manifest_at(&checkout.join("crates/rig-harness"), "");
    let home = Home::at(root.join("home"));
    let source = RigSource::Local(checkout.clone());
    let lock = home.project().join("Cargo.lock");
    let generated = |checkouts: &str| {
        fs::write(checkout.join("Cargo.lock"), checkouts).ok();
        generate(&home, &home.project(), &only(&[]), &source, || {})
            .map_err(|why| why.to_string())?;
        Ok::<_, String>(fs::read_to_string(&lock).unwrap_or_default())
    };
    let first = generated("first");
    fs::write(&lock, "first, resolved").ok();
    let kept = generated("first");
    let pulled = generated("pulled");
    // A start from crates.io in between resolves the lock to its graph.
    let registry = generate(
        &home,
        &home.project(),
        &only(&[]),
        &RigSource::Registry,
        || {},
    )
    .map_err(|why| why.to_string());
    fs::write(&lock, "crates.io's").ok();
    let back = generated("pulled");
    assert_eq!(first.as_deref(), Ok("first"));
    assert_eq!(kept.as_deref(), Ok("first, resolved"));
    assert_eq!(pulled.as_deref(), Ok("pulled"));
    assert_eq!(registry, Ok(CORE_CRATES.map(str::to_owned).into()));
    assert_eq!(back.as_deref(), Ok("pulled"));
}

/// A launcher built from a commit of a checkout that is gone builds no
/// agent from crates.io, whose release is other code; it says what to do.
#[test]
fn a_launcher_from_a_commit_does_not_build_from_crates_io() {
    // No commit: a crates.io package, whatever its version.
    assert!(RigSource::Registry.check("").is_ok());
    assert!(RigSource::Local(checkout()).check("b1321662b").is_ok());
    let refused = RigSource::Registry.check("b1321662b").err();
    let refused = refused.map(|why| why.to_string()).unwrap_or_default();
    assert!(
        refused.contains(LONG_VERSION) && refused.contains("cargo install --path"),
        "{refused}"
    );
    assert_eq!(refused.lines().count(), 1, "{refused}");
}

/// Built in a rig checkout, the launcher's version names the checkout's
/// commit, the one checked out now; built elsewhere, it is the version.
#[test]
fn the_version_names_the_commit_of_the_checkout_it_was_built_in() {
    let git = |args: &[&str]| {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(checkout())
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())?;
        Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    let root = git(&["rev-parse", "--show-toplevel"]).map(PathBuf::from);
    let in_checkout =
        root.and_then(|root| root.canonicalize().ok()) == checkout().canonicalize().ok();
    let expected = match git(&["rev-parse", "--short=9", "HEAD"]) {
        Some(head) if in_checkout => format!("{VERSION} ({head})"),
        _ => VERSION.to_owned(),
    };
    assert_eq!(LONG_VERSION, expected);
}

#[test]
fn a_quoted_string_reads_back_as_written() {
    let texts = [
        "plain",
        r"C:\Users\me",
        "say \"hi\"",
        "two\nlines",
        "tab\tand \u{7f}",
        "'single' and \\",
    ];
    for text in texts {
        let toml = format!(
            "key = {}\ntable = {{ key = {} }}\n",
            quoted(text),
            quoted(text)
        );
        let parsed = toml.parse::<Document<String>>();
        let read = parsed.as_ref().ok().map(|parsed| {
            let table = parsed.get("table").and_then(|table| table.get("key"));
            (
                parsed.get("key").and_then(Item::as_str),
                table.and_then(Item::as_str),
            )
        });
        assert_eq!(read, Some((Some(text), Some(text))), "{toml}");
    }
}

/// A RIG_HOME with a line break stays on the header line of the generated
/// Cargo.toml and main.rs, so both still parse.
#[test]
fn a_home_with_a_line_break_still_generates_a_manifest_that_parses() {
    let source = RigSource::Local(checkout());
    let plugins = home_with("[tui]\n").unwrap_or_default();
    let home = Home::at("/home/r\nig");
    let manifest = manifest(&home, &plugins, &source).map_err(|why| why.to_string());
    let parsed = manifest.clone().and_then(|(text, _)| {
        text.parse::<rig_harness_protocol::config::toml_edit::DocumentMut>()
            .map(|_| ())
            .map_err(|why| why.to_string())
    });
    let main = main_rs(&home, &plugins, &source);
    let second = main.lines().nth(1).unwrap_or_default().to_owned();
    assert_eq!(parsed, Ok(()), "{manifest:?}");
    assert!(second.starts_with("fn main"), "main.rs line 2: {second}");
}

/// A RIG_HOME with a line break is refused before anything is written, as
/// cargo cannot build there: build scripts' paths go through its
/// line-based output.
#[test]
fn a_home_with_a_line_break_is_refused_before_building() {
    let home = TempHome::new("rig-line\nbreak", "refused");
    let generated = generate(
        &home,
        &home.project(),
        &only(&[]),
        &RigSource::Registry,
        || {},
    )
    .map_err(|why| why.to_string());
    let written = home.project().exists();
    assert!(
        generated
            .as_ref()
            .is_err_and(|why| why.contains("holds a line break")),
        "{generated:?}"
    );
    assert!(!written, "the project was written");
}

#[test]
fn the_safe_build_holds_rigs_defaults_and_no_extra() {
    let source = RigSource::Local(checkout());
    let home = Home::at("/home/rig");
    let extra =
        "[[plugins.extra]]\ncrate = \"mine\"\npath = \"/mine\"\nplugin = \"mine::MinePlugin\"\n";
    let chosen = home_with(extra).unwrap_or_default();
    assert!(chosen.on.iter().any(|plugin| plugin == "mine::MinePlugin"));
    let main = main_rs(&home, &defaults(), &source);
    assert!(!main.contains("mine"), "{main}");
    let plain = home_with("").unwrap_or_default();
    assert_eq!(defaults().on, plain.on);
}

#[test]
fn the_generated_program_leaves_out_a_branch_turned_off() {
    let source = RigSource::Local(checkout());
    let home = Home::at("/home/rig");
    let off = home_with("[plugins]\noff = [\"rig-basics\"]\n");
    assert!(off.is_ok(), "{off:?}");
    let off = off.unwrap_or_default();
    assert!(
        !off.on
            .iter()
            .any(|plugin| plugin.starts_with("rig_basics::"))
    );
    let main = main_rs(&home, &defaults(), &source);
    assert!(
        main.contains(&added("rig_basics::prompt::DefaultPromptPlugin")),
        "{main}"
    );
    // The generated program is the same list of plugins, without the branch.
    let main = main_rs(&home, &off, &source);
    let left: Vec<&str> = main
        .lines()
        .filter(|it| it.contains("rig_basics::"))
        .collect();
    // The traffic log has a branch of its own.
    assert!(
        matches!(left.as_slice(), [one] if one.contains(&added("rig_traffic::TrafficPlugin"))),
        "{main}"
    );
    // Without the view too, only the log's own dependencies are left.
    let off = home_with("[plugins]\noff = [\"rig-basics\", \"rig-tui\"]\n").unwrap_or_default();
    let (manifest, used) = manifest(&home, &off, &source).unwrap_or_default();
    assert!(
        line(&manifest, "rig-basics")
            .ends_with("default-features = false, features = [\"traffic\"] }"),
        "{manifest}"
    );
    assert!(!used.contains("rig-markdown"), "{used:?}");
}

/// Every plugin of rig's is built from a package of the checkout that
/// declares each feature it needs, and registered under its settings branch.
#[test]
fn every_built_in_plugin_names_a_package_and_its_features() {
    let source = RigSource::Local(checkout());
    let home = Home::at("/home/rig");
    for it in BUILT_IN {
        let package = crate_dir(&checkout(), it.package)
            .and_then(|directory| Manifest::read(&directory).ok());
        assert!(package.is_some(), "{} is in {}", it.plugin, it.package);
        for feature in it.features {
            let declared = (package.as_ref()).and_then(|it| it.item(&["features", feature]));
            assert!(declared.is_some(), "{}: {feature}", it.plugin);
        }
        assert_eq!(
            it.path
                .split("::")
                .next()
                .map(|name| name.replace('_', "-")),
            Some(it.package.to_owned())
        );
        // On alone, with the terminal view when it is a part of it.
        let mut on = vec![it.plugin.to_owned()];
        if it.krate == "rig-tui" && it.plugin != TUI {
            on.insert(0, TUI.to_owned());
        }
        let plugins = Plugins {
            on,
            ..Plugins::default()
        };
        let main = main_rs(&home, &plugins, &source);
        let origin = quoted_debug(&crate_dir(&checkout(), it.package).unwrap_or_default());
        let entry = format!("{}{:?}, {origin})", added(it.plugin), it.krate);
        assert!(main.contains(&entry), "{entry}: {main}");
        let (manifest, _) = manifest(&home, &plugins, &source).unwrap_or_default();
        let line = line(&manifest, it.package);
        for feature in it.features {
            assert!(line.contains(&format!("\"{feature}\"")), "{line}");
        }
    }
}

/// How the generated program names the package directory `directory`.
fn quoted_debug(directory: &Path) -> String {
    format!("{:?}", format!("path {}", directory.display()))
}

/// Plugins of one package are one dependency with the features of those on.
/// The rig crates an optional dependency of theirs brings are patched only
/// when a feature turns it on.
#[test]
fn a_merged_package_is_built_with_the_features_of_the_plugins_on() {
    let source = RigSource::Local(checkout());
    let home = Home::at("/home/rig");
    let of = |names: &[&str]| {
        let names: Vec<String> = names.iter().map(|name| format!("{name:?}")).collect();
        let text = format!("[plugins]\nenable = [{}]\n", names.join(", "));
        manifest(&home, &home_with(&text).unwrap_or_default(), &source).unwrap_or_default()
    };
    let (both, used) = of(&["rig_mcp_client::McpPlugin", "rig_inspect::InspectPlugin"]);
    let wanted = both
        .split("\n[patch.crates-io]\n")
        .next()
        .unwrap_or_default();
    assert_eq!(wanted.matches("\nrig-plugins = ").count(), 1, "{both}");
    assert!(
        line(&both, "rig-plugins").ends_with("features = [\"inspect\", \"mcp-client\"] }"),
        "{both}"
    );
    assert!(used.contains("rig-rmcp") && used.contains("rig-plugins"));
    assert!(both.contains("\n[profile.dev.package.rig-rmcp]\n"));
    let (inspect, used) = of(&["rig_inspect::InspectPlugin"]);
    assert!(!used.contains("rig-rmcp"), "{used:?}");
    assert!(!inspect.contains("rig-rmcp"), "{inspect}");
    let (watch, used) = of(&["rig_watch::WatchPlugin"]);
    assert!(!used.contains("rig-plugins"), "{used:?}");
    assert!(
        line(&watch, "rig-basics")
            .ends_with("features = [\"basics\", \"traffic\", \"tui\", \"watch\"] }"),
        "{watch}"
    );
    // Folding alone, with the terminal view off, builds rig-tui without its
    // window or rig-basics' part in the view.
    let fold = home_with(&format!(
        "[plugins]\nenable = [\"rig_fold::FoldPlugin\"]\ndisable = [\"{TUI}\"]\n"
    ))
    .unwrap_or_default();
    let (folds, _) = manifest(&home, &fold, &source).unwrap_or_default();
    assert!(line(&folds, "rig-tui").ends_with("default-features = false }"));
    assert!(!line(&folds, "rig-basics").contains("tui\""), "{folds}");
}

/// A crate's dependencies follow its features: `dep:`, the `name/feature`
/// forms and a feature that turns on another.
#[test]
fn an_optional_dependency_counts_when_a_feature_turns_it_on() {
    let root = TempDir::new("rig-features", "deps");
    manifest_at(
        &root,
        "[package]\nname = \"x\"\n[features]\ndefault = [\"a\"]\na = [\"dep:one\", \"b\"]\n\
         b = [\"two/fast\", \"three?/fast\"]\n[dependencies]\nplain = \"1\"\n\
         one = { version = \"1\", optional = true, default-features = false }\n\
         two = { version = \"1\", optional = true }\n\
         three = { version = \"1\", optional = true }\n",
    );
    let of = |features: &[&str]| {
        let features = features.iter().map(|&it| it.to_owned()).collect();
        let mut found: Vec<String> = dependencies(&root, &features)
            .unwrap_or_default()
            .into_iter()
            .map(|it| {
                let features: Vec<String> = it.features.into_iter().collect();
                format!("{}: {}", it.name, features.join(" "))
            })
            .collect();
        found.sort();
        found
    };
    assert_eq!(of(&[]), ["plain: default"]);
    assert_eq!(
        of(&["default"]),
        ["one: ", "plain: default", "two: default fast"]
    );
    assert_eq!(
        of(&["b", "three"]),
        ["plain: default", "three: default fast", "two: default fast"]
    );
}

/// A user's crate named as one of rig's that is on cannot be told from it.
#[test]
fn an_extra_crate_named_as_a_built_one_is_refused() {
    let text = "[plugins]\nenable = [\"rig_inspect::InspectPlugin\"]\n[[plugins.extra]]\n\
                crate = \"rig-plugins\"\npath = \"/mine\"\nplugin = \"rig_plugins::Mine\"\n";
    let plugins = home_with(text).unwrap_or_default();
    let refused = manifest(&Home::at("/home/rig"), &plugins, &RigSource::Registry)
        .err()
        .map(|why| why.to_string())
        .unwrap_or_default();
    assert!(refused.contains("needs another name"), "{refused}");
}

/// Only a build with the window view on, and the terminal view it shows,
/// asks rig-tui for its `window` feature, so no other build compiles the
/// window and renderer crates.
#[cfg(target_os = "linux")]
#[test]
fn only_the_window_view_builds_rig_tuis_window_feature() {
    const WINDOW: &str = "rig_tui::WindowPlugin";
    let source = RigSource::Local(checkout());
    let home = Home::at("/home/rig");
    let feature = "\"window\"";
    let manifest_of = |text: &str| {
        let plugins = home_with(text);
        assert!(plugins.is_ok(), "{plugins:?}");
        let plugins = plugins.unwrap_or_default();
        let (manifest, _) = manifest(&home, &plugins, &source).unwrap_or_default();
        (manifest, main_rs(&home, &plugins, &source))
    };
    let (plain, main) = manifest_of("[tui]\n");
    assert!(
        plain.contains("\nrig-tui = ") && !plain.contains(feature),
        "{plain}"
    );
    assert!(!main.contains(WINDOW), "{main}");
    let (windowed, main) = manifest_of(&format!("[plugins]\nenable = [\"{WINDOW}\"]\n"));
    let tui = windowed.lines().find(|line| line.starts_with("rig-tui = "));
    assert!(tui.is_some_and(|line| line.contains(feature)), "{windowed}");
    assert!(main.contains(&added(WINDOW)), "{main}");
    // Without the terminal view there is no view to put in a window.
    let (headless, main) = manifest_of(&format!(
        "[plugins]\nenable = [\"{WINDOW}\"]\ndisable = [\"{TUI}\"]\n"
    ));
    assert!(
        !headless.contains("rig-tui") && !headless.contains(feature),
        "{headless}"
    );
    assert!(!main.contains("rig_tui::"), "{main}");
}
