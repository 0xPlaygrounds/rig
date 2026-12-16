//! Persistent home workspace and private per-invocation executable copies.

mod build;

use crate::PrivateDir;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

const MANIFEST: &str = r#"[workspace]
resolver = "3"

[package]
name = "rig-utilities"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
rig_host = { path = "rig_host" }
"#;

const GUEST_MANIFEST: &str = concat!(
    "[package]\nname = \"rig_host\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n",
    "[lib]\npath = \"src/lib.rs\"\n\n[dependencies]\n",
    "serde = \"1\"\nserde_json = \"1\"\n"
);
const GUEST_SOURCE: &str = include_str!("../guest/lib.rs");

/// Publish each file whole without replacing existing work. The manifest
/// commits initialization last so an interrupted start can be retried.
pub(crate) fn initialize(root: &Path) -> io::Result<()> {
    if root.join("Cargo.toml").try_exists()? {
        return Ok(());
    }
    fs::create_dir_all(root.join("src/bin"))?;
    fs::create_dir_all(root.join("rig_host/src"))?;
    let temp = PrivateDir::new(root)?;
    for (path, contents) in [
        ("rig_host/src/lib.rs", GUEST_SOURCE),
        ("rig_host/Cargo.toml", GUEST_MANIFEST),
        (
            "src/lib.rs",
            "//! Shared code for the binaries in src/bin.\n",
        ),
        (
            "README.md",
            "# Persistent Rust utilities\n\nUse `cargo metadata --no-deps --format-version 1` to find targets. Keep reusable programs in `src/bin/`, shared code in `src/lib.rs`, and document them here. `rig_host/` is Rig's bundled support library.\n",
        ),
        ("Cargo.toml", MANIFEST),
    ] {
        let staged = temp.0.join("file");
        fs::write(&staged, contents)?;
        let dest = root.join(path);
        if let Err(error) = fs::hard_link(&staged, &dest)
            && (error.kind() != io::ErrorKind::AlreadyExists || !dest.is_file())
        {
            return Err(error);
        }
        fs::remove_file(staged)?;
    }
    Ok(())
}

/// Cargo releases its target lock before Rig can copy the chosen executable.
/// Serialize home commands through that copy, not through the guest lifetime.
pub(crate) async fn acquire(root: &Path, deadline: Option<std::time::Instant>) -> io::Result<File> {
    initialize(root)?;
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join(".rig-cargo.lock"))?;
    loop {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Cargo timed out waiting for the workspace",
            ));
        }
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(fs::TryLockError::WouldBlock) => {
                futures_timer::Delay::new(std::time::Duration::from_millis(30)).await
            }
            Err(fs::TryLockError::Error(error)) => return Err(error),
        }
    }
}

/// The cache for private run copies.
pub(crate) struct Project {
    root: PathBuf,
}

/// A built program's own copy for one run, removed when this drops. Its
/// lock, held while it lives, tells other processes the copy is in use.
pub(crate) struct Launched {
    dir: PrivateDir,
    _lock: File,
}

impl Project {
    pub(crate) fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// A copy of the program `built`, for one run: a copy, not a link, so
    /// no later build writing over `built` changes it. Copies whose run is
    /// gone, as when its process was killed, are removed first.
    fn launch(&self, built: &Path) -> io::Result<Launched> {
        let runs = self.root.join("runs");
        fs::create_dir_all(&runs)?;
        let launched = {
            // Making a copy's directory and reaping take turns, so no
            // reaper sees a directory before its run holds its lock.
            let turn = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .open(runs.join(".lock"))?;
            turn.lock()?;
            reap(&runs);
            let dir = PrivateDir::new(&runs)?;
            let lock = File::create(dir.0.join("lock"))?;
            lock.lock()?;
            Launched { dir, _lock: lock }
        };
        // A copy cut short is removed with its directory.
        fs::copy(built, launched.program())?;
        Ok(launched)
    }
}
impl Launched {
    /// The program to run.
    pub(crate) fn program(&self) -> PathBuf {
        self.dir.0.join("program")
    }
}

/// Removes the copies in `runs` whose lock no run holds, also one whose
/// run died before it made its lock. Called in the turn [`Project::launch`]
/// takes.
fn reap(runs: &Path) {
    let Ok(entries) = fs::read_dir(runs) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let dir = entry.path();
        let free = match File::open(dir.join("lock")) {
            Ok(lock) => lock.try_lock().is_ok(),
            Err(error) => error.kind() == io::ErrorKind::NotFound,
        };
        if free {
            let _ = fs::remove_dir_all(&dir);
        }
    }
}

#[cfg(test)]
mod tests;
