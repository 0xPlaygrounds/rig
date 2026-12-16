use super::*;

#[test]
fn concurrent_initialization_preserves_existing_files_and_recovers_partial_setup() {
    let root = rig_harness_test_support::scratch_dir("cargo-init");
    assert!(fs::create_dir_all(root.join("src")).is_ok());
    let lib = root.join("src/lib.rs");
    assert!(fs::write(&lib, "// mine").is_ok());
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| assert!(initialize(&root).is_ok()));
        }
    });
    assert!(root.join("rig_host/src/lib.rs").is_file());
    assert!(root.join("src/bin").is_dir());
    assert!(fs::read_to_string(lib).is_ok_and(|s| s == "// mine"));
    let manifest = root.join("Cargo.toml");
    assert!(fs::write(&manifest, "# custom").is_ok());
    assert!(initialize(&root).is_ok());
    assert!(fs::read_to_string(manifest).is_ok_and(|s| s == "# custom"));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn a_running_copy_is_kept_and_an_abandoned_one_is_reaped() {
    let root = rig_harness_test_support::scratch_dir("rust-codemode-runs");
    let project = Project::new(root.clone());
    let built = root.join("built");
    assert!(fs::create_dir_all(&root).is_ok() && fs::write(&built, "program").is_ok());
    let running = project.launch(&built);
    assert!(running.is_ok(), "{:?}", running.as_ref().err());
    let Ok(running) = running else { return };
    // The copy of a run whose process died: its lock is held by no one.
    let abandoned = root.join("runs/0-0");
    assert!(fs::create_dir_all(&abandoned).is_ok());
    assert!(File::create(abandoned.join("lock")).is_ok());
    // A run that died before it made its lock, with a copy cut short.
    let interrupted = root.join("runs/0-1");
    assert!(fs::create_dir_all(&interrupted).is_ok());
    assert!(fs::write(interrupted.join("program"), "prog").is_ok());
    assert!(fs::write(&built, "replacement").is_ok());
    let next = project.launch(&built);
    assert!(next.is_ok(), "{:?}", next.as_ref().err());
    let Ok(next) = next else { return };
    assert!(!abandoned.exists() && !interrupted.exists());
    assert!(fs::read_to_string(running.program()).is_ok_and(|text| text == "program"));
    let copy = next.program();
    assert!(fs::read_to_string(&copy).is_ok_and(|text| text == "replacement"));
    drop(next);
    assert!(!copy.exists());
    drop(running);
    let _ = fs::remove_dir_all(root);
}
