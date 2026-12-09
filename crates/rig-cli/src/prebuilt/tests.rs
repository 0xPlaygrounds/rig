#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]

use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::PathBuf;

use rig_harness_protocol::Home;
use rig_harness_protocol::config::{BUILT_IN, Extra, Plugins, Source};

use super::*;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rig-prebuilt-{name}-{}", std::process::id()));
    fs::remove_dir_all(&dir).ok();
    fs::create_dir_all(&dir).ok();
    dir
}

fn write_exe(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).ok();
    }
    fs::write(path, body).ok();
    fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).ok();
}

#[test]
fn applies_only_when_registry_built_in_prebuilt_agent_exists() {
    let dir = scratch("applies");
    let root = dir.join("prefix");
    let launcher = root.join("bin").join("rig");
    let agent = root
        .join("libexec")
        .join("rig")
        .join(format!("agent-{VERSION}{}", std::env::consts::EXE_SUFFIX));
    write_exe(&launcher, "#!/bin/sh\nexit 0\n");

    let defaults = project::defaults();
    let registry = RigSource::Registry;

    assert_eq!(applies(&launcher, &defaults, &registry), None);

    write_exe(&agent, "#!/bin/sh\nexit 0\n");
    let expected = fs::canonicalize(&agent).ok();
    assert_eq!(applies(&launcher, &defaults, &registry), expected);

    // A symlinked launcher in another `bin/` still finds the real prefix's agent.
    let linked = dir.join("other/bin/rig");
    if let Some(parent) = linked.parent() {
        fs::create_dir_all(parent).ok();
    }
    assert!(symlink(&launcher, &linked).is_ok());
    assert_eq!(applies(&linked, &defaults, &registry), expected);

    // Local checkout never uses the prebuilt agent.
    let checkout = RigSource::Local(dir.join("checkout"));
    assert_eq!(applies(&launcher, &defaults, &checkout), None);

    // Launcher outside `bin/` does not apply.
    let loose = dir.join("loose/rig");
    write_exe(&loose, "#!/bin/sh\nexit 0\n");
    assert_eq!(applies(&loose, &defaults, &registry), None);

    // `rig-inspect` excludes the prebuilt agent.
    let mut with_inspect = defaults.clone();
    with_inspect
        .on
        .push("rig_inspect::InspectPlugin".to_owned());
    assert_eq!(applies(&launcher, &with_inspect, &registry), None);

    // An off extra plugin does not block the prebuilt agent; enabling it does.
    let mut with_extra = defaults;
    with_extra.extra.push(Extra {
        plugin: "custom::Plugin".to_owned(),
        krate: "custom".to_owned(),
        source: Source::Version("0.1.0".to_owned()),
    });
    assert_eq!(applies(&launcher, &with_extra, &registry), expected);
    with_extra.on.push("custom::Plugin".to_owned());
    assert_eq!(applies(&launcher, &with_extra, &registry), None);

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn write_script_holds_agent_and_bumps_stamp_when_contents_change() {
    let dir = scratch("write-script");
    let home = Home::at(dir.join("home"));
    let agent = dir
        .join("prefix/libexec/rig")
        .join(format!("agent-{VERSION}{}", std::env::consts::EXE_SUFFIX));
    write_exe(&agent, "#!/bin/sh\nexit 0\n");

    let mut plugins = Plugins {
        on: vec![
            "rig_basics::BasicCommandsPlugin".to_owned(),
            "rig_tui::TuiPlugin".to_owned(),
        ],
        ..Plugins::default()
    };

    let script_path = script(&home);
    let first = write_script(&home, &agent, &plugins, &script_path);
    assert!(first.is_ok(), "{first:?}");
    let stamp_first = build::stamp(&script_path).ok();
    let text_first = fs::read_to_string(&script_path).unwrap_or_default();
    let held_agent = home
        .bin()
        .join(format!("agent-{VERSION}{}", std::env::consts::EXE_SUFFIX));
    assert!(held_agent.is_file());
    assert!(text_first.starts_with("#!/bin/sh\n"));
    assert!(
        text_first.contains("RIG_PLUGINS='rig_basics::BasicCommandsPlugin,rig_tui::TuiPlugin'")
    );
    assert!(text_first.contains(&held_agent.to_string_lossy().into_owned()));

    // Writing again with identical plugins keeps the exact stamp.
    let second = write_script(&home, &agent, &plugins, &script_path);
    assert!(second.is_ok(), "{second:?}");
    let stamp_second = build::stamp(&script_path).ok();
    assert_eq!(stamp_first, stamp_second);

    // Swapping to an equal-length plugin string still produces a distinct stamp.
    plugins.on = vec![
        "rig_basics::BasicCommandsPlugin".to_owned(),
        "rig_acp::AcpPlugin".to_owned(),
    ];
    let third = write_script(&home, &agent, &plugins, &script_path);
    assert!(third.is_ok(), "{third:?}");
    let stamp_third = build::stamp(&script_path).ok();
    assert_ne!(stamp_first, stamp_third);

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn rollback_keeps_working_after_old_install_is_removed() {
    let dir = scratch("rollback");
    let home = Home::at(dir.join("home"));
    let root = dir.join("prefix");
    let launcher = root.join("bin/rig");
    write_exe(&launcher, "#!/bin/sh\nexit 0\n");

    let old_install = dir.join("old-prefix/libexec/rig/agent-0.0.1-old");
    write_exe(
        &old_install,
        "#!/bin/sh\n\
         if [ -n \"${RIG_DESCRIBE:-}\" ]; then\n\
           printf 'rig-describe 1\\n' > \"$RIG_DESCRIBE\"\n\
           exit 0\n\
         fi\n\
         touch \"$RIG_RUN/ready\"\n\
         echo \"good:$RIG_PLUGINS\" > \"$RIG_HOME/ran.log\"\n\
         exit 0\n",
    );
    let held_old = home.bin().join("agent-0.0.1-old");
    fs::create_dir_all(home.bin()).ok();
    assert!(build::hold(&old_install, &held_old).is_ok());
    let good_script = format!(
        "#!/bin/sh\nexport RIG_PLUGINS='rig_basics::BasicCommandsPlugin'\nexec '{}' \"$@\"\n",
        held_old.display()
    );
    write_exe(&home.good(), &good_script);

    // New install ships an agent that describes itself, then crashes before ready.
    let new_agent = root
        .join("libexec/rig")
        .join(format!("agent-{VERSION}{}", std::env::consts::EXE_SUFFIX));
    write_exe(
        &new_agent,
        "#!/bin/sh\n\
         if [ -n \"${RIG_DESCRIBE:-}\" ]; then\n\
           printf 'rig-describe 1\\n' > \"$RIG_DESCRIBE\"\n\
           exit 0\n\
         fi\n\
         exit 1\n",
    );

    let launch = crate::test_launch(&home, &launcher);
    assert!(launch.is_ok(), "{launch:?}");
    let Ok(launch) = launch else { return };
    let plugins = project::defaults();
    let artifact = write_script(&home, &new_agent, &plugins, &script(&home));
    assert!(artifact.is_ok(), "{artifact:?}");
    let Ok(artifact) = artifact else { return };
    let staged = build::stage(&launch, &artifact, &home.staged(), build::Staging::Always);
    assert!(staged.is_ok(), "{staged:?}");

    // Remove the old install tree to simulate an upgrade that replaced it.
    fs::remove_dir_all(dir.join("old-prefix")).ok();

    // Pruning after removing the old install keeps both `good` and `staged` agents.
    prune_agents(&home);
    assert!(held_old.is_file());
    assert!(
        home.bin()
            .join(format!("agent-{VERSION}{}", std::env::consts::EXE_SUFFIX))
            .is_file()
    );

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn prune_agents_keeps_referenced_binaries_and_removes_orphans() {
    let dir = scratch("prune");
    let home = Home::at(dir.join("home"));
    fs::create_dir_all(home.bin()).ok();

    for name in [
        "agent-good",
        "agent-staged",
        "agent-session",
        "agent-safe",
        "agent-held",
        "agent-orphan",
    ] {
        write_exe(&home.bin().join(name), "#!/bin/sh\nexit 0\n");
    }

    let make_wrapper = |script_path: &Path, target: &str| {
        write_exe(
            script_path,
            &format!(
                "#!/bin/sh\nexport RIG_PLUGINS=''\nexec '{}' \"$@\"\n",
                home.bin().join(target).display()
            ),
        );
    };
    make_wrapper(&home.good(), "agent-good");
    make_wrapper(&home.staged(), "agent-staged");
    make_wrapper(&home.bin().join("staged-1-2"), "agent-session");
    make_wrapper(&build::safe(&home), "agent-safe");
    let held_dir = locks::builds(&home.run(4242));
    make_wrapper(&held_dir.join("current"), "agent-held");

    prune_agents(&home);

    for kept in [
        "agent-good",
        "agent-staged",
        "agent-session",
        "agent-safe",
        "agent-held",
    ] {
        assert!(home.bin().join(kept).is_file(), "{kept} should stay");
    }
    assert!(
        !home.bin().join("agent-orphan").exists(),
        "orphan agent should be pruned"
    );

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn missing_cargo_on_prebuilt_install_names_plugins_rust_and_fixes() {
    let dir = scratch("missing-cargo");
    let home = Home::at(dir.join("home"));
    let root = dir.join("prefix");
    let launcher = root.join("bin/rig");
    let agent = root
        .join("libexec/rig")
        .join(format!("agent-{VERSION}{}", std::env::consts::EXE_SUFFIX));
    write_exe(&launcher, "#!/bin/sh\nexit 0\n");
    write_exe(&agent, "#!/bin/sh\nexit 0\n");

    let mut plugins = Plugins::default();
    if let Some(first) = BUILT_IN.first() {
        plugins.on.push(first.plugin.to_owned());
    }
    plugins.on.push("rig_inspect::InspectPlugin".to_owned());
    plugins.on.push("third_party::CustomPlugin".to_owned());
    plugins.extra.push(Extra {
        plugin: "third_party::CustomPlugin".to_owned(),
        krate: "third-party".to_owned(),
        source: Source::Version("0.1.0".to_owned()),
    });

    let err = std::io::Error::new(std::io::ErrorKind::NotFound, "cargo not found");
    let msg = explain_missing_cargo(&launcher, &plugins, &RigSource::Registry, &err);
    assert!(msg.is_some(), "expected explanation");
    let Some(msg) = msg else { return };
    assert!(msg.contains("rig_inspect::InspectPlugin"), "{msg}");
    assert!(msg.contains("third_party::CustomPlugin"), "{msg}");
    assert!(msg.contains(env!("CARGO_PKG_RUST_VERSION")), "{msg}");
    assert!(msg.contains("https://rustup.rs"), "{msg}");
    assert!(
        msg.contains("rig plugin disable rig_inspect::InspectPlugin"),
        "{msg}"
    );
    assert!(
        msg.contains("rig plugin remove third_party::CustomPlugin"),
        "{msg}"
    );

    // Without the prebuilt agent installed beside the launcher, no prebuilt explanation applies.
    fs::remove_file(&agent).ok();
    assert_eq!(
        explain_missing_cargo(&launcher, &plugins, &RigSource::Registry, &err),
        None
    );

    fs::remove_dir_all(&dir).ok();
    let _ = home;
}

#[test]
fn prune_agents_handles_ancestor_agent_dir_quotes_and_long_scripts() {
    let base = scratch("ancestor-and-long");
    let nested = base.join("agent-ancestor").join("it's my home");
    let home = Home::at(nested);
    fs::create_dir_all(home.bin()).ok();

    write_exe(&home.bin().join("agent-good"), "#!/bin/sh\nexit 0\n");
    write_exe(&home.bin().join("agent-orphan"), "#!/bin/sh\nexit 0\n");

    let long_plugins = std::iter::repeat_n("rig_basics::BasicCommandsPlugin", 350)
        .collect::<Vec<_>>()
        .join(",");
    assert!(long_plugins.len() > 8192);

    let wrapper = format!(
        "#!/bin/sh\nexport RIG_PLUGINS={}\nexec {} \"$@\"\n",
        shell_word(&long_plugins),
        shell_word(&home.bin().join("agent-good").to_string_lossy()),
    );
    assert!(wrapper.len() > 8192);
    write_exe(&home.good(), &wrapper);

    prune_agents(&home);

    assert!(
        home.bin().join("agent-good").is_file(),
        "active agent in long script with agent-* ancestor should stay"
    );
    assert!(
        !home.bin().join("agent-orphan").exists(),
        "unreferenced agent should be removed"
    );

    fs::remove_dir_all(&base).ok();
}

#[test]
fn build_check_on_fresh_home_with_prebuilt_leaves_no_orphan_agent() {
    let dir = scratch("check-prunes");
    let home = Home::at(dir.join("home"));
    let root = dir.join("prefix");
    let launcher = root.join("bin/rig");
    let agent_name = format!("agent-{VERSION}{}", std::env::consts::EXE_SUFFIX);
    let agent = root.join("libexec/rig").join(&agent_name);
    write_exe(&launcher, "#!/bin/sh\nexit 0\n");
    write_exe(
        &agent,
        "#!/bin/sh\n\
         if [ -n \"${RIG_DESCRIBE:-}\" ]; then\n\
           printf 'rig-describe 1\\n' > \"$RIG_DESCRIBE\"\n\
           exit 0\n\
         fi\n\
         exit 0\n",
    );

    let launch = crate::test_launch(&home, &launcher);
    assert!(launch.is_ok(), "{launch:?}");
    let Ok(launch) = launch else { return };

    let checked = build::check_for(&launch, Some(&RigSource::Registry), "");
    assert!(checked.is_ok(), "{checked:?}");
    assert!(
        !home.bin().join(&agent_name).exists(),
        "rig plugin check --build should not leave an unreferenced held agent binary"
    );

    fs::remove_dir_all(&dir).ok();
}
