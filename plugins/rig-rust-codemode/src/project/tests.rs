use serde_json::json;

use super::*;

#[test]
fn a_slot_writes_the_source_verbatim() {
    let root = rig_harness_test_support::scratch_dir("rust-codemode-source");
    let project = Project::new(root.clone());
    let slot = project.try_slot();
    assert!(matches!(slot, Ok(Some(_))));
    let Ok(Some(slot)) = slot else { return };
    for code in [
        r#"println!("hi");"#,
        "macro_rules! entry { () => { fn main() {} } }\nentry!();\n",
        "#![deny(warnings)]\nfn main() {}",
    ] {
        assert!(slot.write(code, &BTreeMap::new(), &root).is_ok());
        let source = fs::read_to_string(slot.dir.join("src/main.rs"));
        assert_eq!(source.as_deref().ok(), Some(code));
    }
    drop(slot);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn a_slot_reuses_a_lockfile_only_for_its_manifest() {
    let root = rig_harness_test_support::scratch_dir("rust-codemode-lockfile");
    let project = Project::new(root.clone());
    let slot = project.try_slot();
    assert!(matches!(slot, Ok(Some(_))));
    let Ok(Some(slot)) = slot else { return };
    let old = [("itoa".to_owned(), json!("=1.0.1"))].into();
    let new = [("itoa".to_owned(), json!("1"))].into();
    let lock = slot.dir.join("Cargo.lock");
    let caller_lock = root.join("Cargo.lock");
    assert!(fs::write(&caller_lock, "caller").is_ok());
    assert!(slot.write("fn main() {}", &old, &root).is_ok());
    assert!(fs::write(&lock, "prior resolution").is_ok());
    assert!(slot.write("fn main() { let _ = 1; }", &old, &root).is_ok());
    assert!(fs::read_to_string(&lock).is_ok_and(|s| s == "prior resolution"));
    let invalid = [(GUEST.to_owned(), json!("1"))].into();
    assert!(slot.write("", &invalid, &root).is_err());
    assert!(lock.exists());
    // A failed invalidation must not publish the new manifest ahead of its lockfile.
    assert!(fs::remove_file(&lock).is_ok() && fs::create_dir(&lock).is_ok());
    assert!(slot.write("fn main() {}", &new, &root).is_err());
    assert!(fs::remove_dir(&lock).is_ok() && fs::write(&lock, "prior resolution").is_ok());
    assert!(slot.write("fn main() {}", &new, &root).is_ok());
    assert!(!lock.exists());
    assert!(fs::read_to_string(caller_lock).is_ok_and(|s| s == "caller"));
    drop(slot);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn the_manifest_names_its_dependencies_and_refuses_what_cargo_cannot_read() {
    let dependencies: BTreeMap<String, Value> = [
        ("regex".to_owned(), json!("1")),
        (
            "tokio".to_owned(),
            json!({"version": "1", "features": ["full"]}),
        ),
    ]
    .into();
    let written = manifest(
        "program-0",
        "../../rig_host-x",
        &dependencies,
        Path::new("."),
    );
    let parsed = written
        .as_deref()
        .ok()
        .and_then(|text| text.parse::<Table>().ok());
    let table = parsed
        .as_ref()
        .and_then(|parsed| parsed.get("dependencies"))
        .and_then(Toml::as_table);
    assert!(table.is_some(), "{written:?}");
    let Some(table) = table else { return };
    assert_eq!(table.get("regex").and_then(Toml::as_str), Some("1"));
    let features = table
        .get("tokio")
        .and_then(|tokio| tokio.get("features"))
        .and_then(Toml::as_array);
    assert_eq!(features.map(Vec::len), Some(1));
    assert!(table.contains_key(GUEST));

    let shadowing: BTreeMap<String, Value> = [(GUEST.to_owned(), json!("1"))].into();
    assert!(manifest("program-0", "../../rig_host-x", &shadowing, Path::new(".")).is_err());
    let null: BTreeMap<String, Value> = [("regex".to_owned(), Value::Null)].into();
    assert!(manifest("program-0", "../../rig_host-x", &null, Path::new(".")).is_err());
}

#[test]
fn a_slot_is_held_by_one_run_at_a_time() {
    let root = rig_harness_test_support::scratch_dir("rust-codemode-slots");
    let project = Project::new(root.clone());
    let held: Vec<Slot> = std::iter::from_fn(|| project.try_slot().ok().flatten())
        .take(SLOTS + 1)
        .collect();
    assert_eq!(held.len(), SLOTS);
    let mut dirs: Vec<&Path> = held.iter().map(|slot| slot.dir.as_path()).collect();
    dirs.sort();
    dirs.dedup();
    assert_eq!(dirs.len(), SLOTS);
    drop(held);
    assert!(project.try_slot().is_ok_and(|slot| slot.is_some()));
    // One version of `rig_host`, published whole, and nothing half staged.
    let entries: Vec<String> = fs::read_dir(&root)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name != "slots")
        .collect();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert!(
        entries.iter().all(|name| name.starts_with("rig_host-")),
        "{entries:?}"
    );
    assert!(
        entries
            .first()
            .is_some_and(|name| root.join(name).join("src/lib.rs").is_file())
    );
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
