use crate::workspace::Root;
use rig_core::tool::{FileChange, FileState, FilesChanged, Tool, ToolContext, ToolErrorKind};

use super::{Delete, DeleteArgs};

/// A confined delete refuses a path outside its base and leaves the file;
/// inside it, it removes the file and publishes it deleted, with its lines.
/// A directory is refused.
#[test]
fn a_delete_stays_in_its_base_and_publishes_the_deleted_file() {
    let dir = std::env::temp_dir().join(format!("rig-tools-delete-{}", std::process::id()));
    let dir = {
        std::fs::create_dir_all(dir.join("base").join("sub")).ok();
        std::fs::canonicalize(&dir).unwrap_or(dir)
    };
    let base = dir.join("base");
    std::fs::write(dir.join("outside.txt"), "keep\n").ok();
    std::fs::write(base.join("a.txt"), "one\ntwo\n").ok();
    let delete = Delete {
        root: Root {
            base: Some(base.clone()),
            confine: true,
            ..Root::default()
        },
    };
    let run = |path: &str| {
        let mut context = ToolContext::new();
        let output = futures::executor::block_on(delete.call(&mut context, DeleteArgs::new(path)));
        let changed: Option<FilesChanged> = context.result().ok().flatten();
        (output, changed)
    };

    let (refused, changed) = run("../outside.txt");
    assert_eq!(
        refused.err().map(|error| error.kind()),
        Some(ToolErrorKind::PermissionDenied)
    );
    assert_eq!(changed, None);
    assert!(dir.join("outside.txt").exists());

    let (deleted, changed) = run("a.txt");
    assert_eq!(deleted.ok().as_deref(), Some("Deleted a.txt."));
    let path = base.join("a.txt").to_string_lossy().into_owned();
    let changes = changed.map(|changed| changed.0).unwrap_or_default();
    assert_eq!(
        changes.iter().map(FileChange::unified).collect::<Vec<_>>(),
        [format!(
            "--- {path}\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-one\n-two\n"
        )]
    );
    let without_hunks = |change: FileChange| FileChange {
        hunks: Vec::new(),
        ..change
    };
    assert_eq!(
        changes.into_iter().map(without_hunks).collect::<Vec<_>>(),
        [FileChange::deleted(&path, 2)
            .with_before_text("one\ntwo\n")
            .with_before(FileState::of(b"one\ntwo\n"))]
    );
    assert!(!base.join("a.txt").exists());
    assert!(run("sub").0.is_err());
    assert!(base.join("sub").is_dir());
    std::fs::remove_dir_all(dir).ok();
}

/// The name that is given is what goes, wherever it leads.
#[cfg(unix)]
#[test]
fn deleting_a_link_leaves_the_file_it_leads_to() {
    use std::os::unix::fs::symlink;

    let dir = std::env::temp_dir().join(format!("rig-tools-delete-link-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(dir.join("base/real")).expect("directories");
    let dir = std::fs::canonicalize(&dir).expect("a real path");
    let base = dir.join("base");
    std::fs::write(base.join("AGENTS.md"), "keep\n").expect("write");
    std::fs::write(base.join("real/a.txt"), "one\n").expect("write");
    std::fs::write(dir.join("outside.txt"), "keep\n").expect("write");
    symlink("AGENTS.md", base.join("CLAUDE.md")).expect("link");
    symlink("real", base.join("dir")).expect("link");
    symlink(dir.join("outside.txt"), base.join("out")).expect("link");
    let delete = Delete {
        root: Root {
            base: Some(base.clone()),
            confine: true,
            ..Root::default()
        },
    };
    let run = |path: &str| {
        let mut context = ToolContext::new();
        futures::executor::block_on(delete.call(&mut context, DeleteArgs::new(path)))
    };

    let said = run("CLAUDE.md").expect("deleted");
    assert!(said.contains("AGENTS.md"), "{said}");
    assert!(base.join("CLAUDE.md").symlink_metadata().is_err());
    assert_eq!(
        std::fs::read_to_string(base.join("AGENTS.md"))
            .ok()
            .as_deref(),
        Some("keep\n")
    );

    // A file behind a linked directory is that file.
    assert_eq!(run("dir/a.txt").ok().as_deref(), Some("Deleted dir/a.txt."));
    assert!(!base.join("real/a.txt").exists());
    assert!(base.join("dir").symlink_metadata().is_ok());

    // A link out of the base is refused, as before.
    assert!(run("out").is_err());
    assert!(base.join("out").symlink_metadata().is_ok() && dir.join("outside.txt").exists());
    std::fs::remove_dir_all(dir).ok();
}
