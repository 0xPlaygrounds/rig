use super::*;

const MANIFEST: &str = "[package]\nname = \"rig-workflow-example\"\nedition = \"2024\"\n";

fn scratch() -> io::Result<Scratch> {
    Scratch::new(&std::env::temp_dir())
}

#[test]
fn scratch_probe_uses_submitted_sources_not_later_edits() {
    let result = (|| -> Result<_, Box<dyn Error>> {
        let draft = scratch()?;
        let copy = scratch()?;
        let input = Sources {
            manifest: MANIFEST.into(),
            library: "// approved".into(),
            main: "fn main() {}".into(),
        };
        input.write(&draft.0)?;
        let bytes = input.encode(&["[]"]);
        fs::write(draft.0.join("src/lib.rs"), "// replaced")?;
        let (approved, [fixtures]) = Sources::decode(bytes.as_slice())?;
        let manifest = manifest(&approved.manifest, "example")?;
        prepare_probe(&approved, &copy.0, manifest, &RigSource::Registry, &draft.0)?;
        let rejected = approved.verify(&draft.0).is_err();
        Ok((
            fs::read_to_string(copy.0.join("src/lib.rs"))?,
            fixtures,
            rejected,
        ))
    })();
    assert!(
        matches!(result, Ok((ref lib, ref fixtures, true)) if lib == "// approved" && fixtures == "[]")
    );
}

#[test]
fn registry_probe_seeds_the_host_lock_in_the_copy_without_patches() {
    let result = (|| -> Result<_, Box<dyn Error>> {
        let root = scratch()?;
        let source = Sources {
            manifest: MANIFEST.into(),
            library: String::new(),
            main: "fn main() {}".into(),
        };
        let host = root.0.join("host");
        let copy = root.0.join("copy");
        fs::create_dir_all(&host)?;
        fs::write(host.join("Cargo.lock"), "version = 4\n")?;
        fs::create_dir_all(&copy)?;
        prepare_probe(&source, &copy, MANIFEST.into(), &RigSource::Registry, &host)?;
        Ok((
            fs::read_to_string(copy.join("Cargo.toml"))?,
            fs::read_to_string(copy.join("Cargo.lock"))?,
            host.join("Cargo.lock").exists(),
        ))
    })();
    assert!(result.is_ok(), "{result:?}");
    let Ok((manifest, lock, kept_lock)) = result else {
        return;
    };
    assert!(manifest.contains("[profile.dev]"));
    assert!(!manifest.contains("[patch.crates-io]"));
    assert_eq!(lock, "version = 4\n");
    assert!(kept_lock);
}

#[test]
fn project_config_in_an_ancestor_is_refused() {
    let result = (|| -> Result<_, Box<dyn Error>> {
        let outer = scratch()?;
        let inner = outer.0.join("inner");
        fs::create_dir_all(&inner)?;
        fs::create_dir_all(outer.0.join(".cargo"))?;
        fs::write(outer.0.join(".cargo/config.toml"), "")?;
        Ok(no_project_config(&inner, None).err())
    })();
    assert!(
        matches!(result, Ok(Some(error)) if error.to_string().contains("would inherit Cargo config"))
    );
}

#[test]
fn launcher_commands_reject_invalid_inputs_before_cargo() {
    let result = (|| -> Result<_, Box<dyn Error>> {
        let scratch = scratch()?;
        let home = Home::at(&scratch.0);
        let mut launch = crate::test_launch(&home, Path::new("/opt/rig/bin/rig"))?;
        let no_session =
            crate::plugin::run(&launch, &["stage-workflow", "example", "1-2", "1-3"]).err();
        let bad_revision =
            crate::plugin::run(&launch, &["probe-workflow", "example", "../bad"]).err();
        launch.carry.session = Some(SessionId::generate());
        let bad_name =
            crate::plugin::run(&launch, &["stage-workflow", "../bad", "1-2", "1-3"]).err();
        let settings_written = home.settings().exists();
        Ok((no_session, bad_revision, bad_name, settings_written))
    })();
    assert!(result.is_ok(), "{result:?}");
    let Ok((no_session, bad_revision, bad_name, settings_written)) = result else {
        return;
    };
    assert!(
        no_session.is_some_and(|error| error.to_string().contains("requires a calling session"))
    );
    assert!(bad_revision.is_some());
    assert!(bad_name.is_some_and(|error| error.to_string().contains("workflow name")));
    assert!(!settings_written);
}

#[test]
fn probe_command_uses_offline_cargo_in_the_copy_with_a_shared_target() {
    let result = (|| -> Result<_, Box<dyn Error>> {
        let scratch = scratch()?;
        let home = Home::at(&scratch.0);
        let launch = crate::test_launch(&home, Path::new("/opt/rig/bin/rig"))?;
        let target = home.target();
        let command = probe_command(&launch, &scratch.0, &target);
        Ok((command, scratch, target))
    })();
    assert!(result.is_ok(), "{result:?}");
    let Ok((command, scratch, target)) = result else {
        return;
    };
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
    let result = (|| -> Result<_, Box<dyn Error>> {
        let root = scratch()?;
        let home = Home::at(&root.0);
        let run = crate::locks::hold_run(&home)?;
        let log = run.dir().log();
        fs::write(&log, "kept")?;
        let probe = Scratch::for_probe(&home, Some(run.dir()))?;
        fs::write(probe.0.join("fixtures.json"), "[]")?;
        drop(run);
        Ok((log.is_file(), probe.0.exists()))
    })();
    assert!(matches!(result, Ok((true, false))), "{result:?}");
}
