use super::*;
use crate::test_support::need_ok;

const MANIFEST: &str = "[package]\nname = \"rig-workflow-example\"\nedition = \"2024\"\n";

fn scratch() -> io::Result<Scratch> {
    Scratch::new(&std::env::temp_dir())
}

#[test]
fn scratch_probe_uses_submitted_sources_not_later_edits() {
    let draft = need_ok!(scratch());
    let copy = need_ok!(scratch());
    let input = Sources {
        manifest: MANIFEST.into(),
        library: "// approved".into(),
        main: "fn main() {}".into(),
    };
    need_ok!(input.write(&draft.0));
    let bytes = input.encode(&["[]"]);
    need_ok!(fs::write(draft.0.join("src/lib.rs"), "// replaced"));
    let (approved, [fixtures]) = need_ok!(Sources::decode(bytes.as_slice()));
    let manifest = need_ok!(manifest(&approved.manifest, "example"));
    need_ok!(prepare_probe(
        &approved,
        &copy.0,
        manifest,
        &RigSource::Registry,
        &draft.0,
    ));
    assert_eq!(
        need_ok!(fs::read_to_string(copy.0.join("src/lib.rs"))),
        "// approved"
    );
    assert_eq!(fixtures, "[]");
    assert!(approved.verify(&draft.0).is_err());
}

#[test]
fn registry_probe_seeds_the_host_lock_in_the_copy_without_patches() {
    let root = need_ok!(scratch());
    let source = Sources {
        manifest: MANIFEST.into(),
        library: String::new(),
        main: "fn main() {}".into(),
    };
    let (host, copy) = (root.0.join("host"), root.0.join("copy"));
    need_ok!(fs::create_dir_all(&host));
    need_ok!(fs::write(host.join("Cargo.lock"), "version = 4\n"));
    need_ok!(fs::create_dir_all(&copy));
    need_ok!(prepare_probe(
        &source,
        &copy,
        MANIFEST.into(),
        &RigSource::Registry,
        &host,
    ));
    let manifest = need_ok!(fs::read_to_string(copy.join("Cargo.toml")));
    assert!(manifest.contains("[profile.dev]"));
    assert!(!manifest.contains("[patch.crates-io]"));
    assert_eq!(
        need_ok!(fs::read_to_string(copy.join("Cargo.lock"))),
        "version = 4\n"
    );
    assert!(host.join("Cargo.lock").exists());
}

#[test]
fn project_config_in_an_ancestor_is_refused() {
    let outer = need_ok!(scratch());
    let inner = outer.0.join("inner");
    need_ok!(fs::create_dir_all(&inner));
    need_ok!(fs::create_dir_all(outer.0.join(".cargo")));
    need_ok!(fs::write(outer.0.join(".cargo/config.toml"), ""));
    assert!(
        no_project_config(&inner, None)
            .err()
            .is_some_and(|error| error.to_string().contains("would inherit Cargo config"))
    );
}

#[test]
fn launcher_commands_reject_invalid_inputs_before_cargo() {
    let scratch = need_ok!(scratch());
    let home = Home::at(&scratch.0);
    let mut launch = need_ok!(crate::test_launch(&home, Path::new("/opt/rig/bin/rig")));
    let no_session =
        crate::plugin::run(&launch, &["stage-workflow", "example", "1-2", "1-3"]).err();
    let bad_revision = crate::plugin::run(&launch, &["probe-workflow", "example", "../bad"]).err();
    launch.carry.session = Some(SessionId::generate());
    let bad_name = crate::plugin::run(&launch, &["stage-workflow", "../bad", "1-2", "1-3"]).err();
    assert!(no_session.is_some_and(|e| e.to_string().contains("requires a calling session")));
    assert!(bad_revision.is_some());
    assert!(bad_name.is_some_and(|e| e.to_string().contains("workflow name")));
    assert!(!home.settings().exists());
}

#[test]
fn probe_command_uses_offline_cargo_in_the_copy_with_a_shared_target() {
    let scratch = need_ok!(scratch());
    let home = Home::at(&scratch.0);
    let launch = need_ok!(crate::test_launch(&home, Path::new("/opt/rig/bin/rig")));
    let target = home.target();
    let command = probe_command(&launch, &scratch.0, &target);
    assert_eq!(command.get_program(), "cargo");
    assert_eq!(command.get_current_dir(), Some(scratch.0.as_path()));
    assert!(command.get_args().eq([
        OsStr::new("run"),
        OsStr::new("--offline"),
        OsStr::new("--quiet"),
        OsStr::new("--target-dir"),
        target.as_os_str(),
    ]));
}

#[test]
fn a_trial_without_the_startup_gate_is_refused() {
    let mut plugins = project::defaults();
    assert!(require_writer(&plugins).is_err());
    plugins
        .on
        .push("rig_basics::workflow_writer::WorkflowWriterPlugin".into());
    assert!(require_writer(&plugins).is_ok());
}

#[test]
fn ending_the_run_removes_an_interrupted_probe_even_when_the_log_is_kept() {
    let root = need_ok!(scratch());
    let home = Home::at(&root.0);
    let run = need_ok!(crate::locks::hold_run(&home));
    let log = run.dir().log();
    need_ok!(fs::write(&log, "kept"));
    let probe = need_ok!(Scratch::for_probe(&home, Some(run.dir())));
    need_ok!(fs::write(probe.0.join("fixtures.json"), "[]"));
    drop(run);
    assert!(log.is_file());
    assert!(!probe.0.exists());
}
