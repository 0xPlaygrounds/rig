//! Where programs build: one cargo cache directory holding a target
//! directory every build shares, so a dependency builds once; the
//! `rig_host` crate programs call tools with, one directory per version of
//! it; a few slots, each a package that one build holds at a time, across
//! processes; and each running program's own copy, so its slot is free
//! while it runs.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use proc_macro2::{TokenStream, TokenTree};
use serde_json::Value;
use toml::{Table, Value as Toml};

/// The crate every program depends on to call Rig tools.
pub(crate) const GUEST: &str = "rig_host";
/// Its manifest and source.
const GUEST_MANIFEST: &str = concat!(
    "[package]\nname = \"rig_host\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n",
    "[lib]\npath = \"src/lib.rs\"\n\n[dependencies]\n",
    "serde = \"1\"\nserde_json = \"1\"\n"
);
const GUEST_SOURCE: &str = include_str!("../guest/lib.rs");
/// How many programs build and run at once.
const SLOTS: usize = 4;

static SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// A cache directory programs build in.
#[derive(Clone)]
pub(crate) struct Project {
    root: PathBuf,
}

/// A built program's own copy for one run, removed when this drops. Its
/// lock, held while it lives, tells other processes the copy is in use.
pub(crate) struct Launched {
    dir: PathBuf,
    _lock: File,
}

/// A slot's package, held until this drops.
pub(crate) struct Slot {
    dir: PathBuf,
    name: String,
    /// The `rig_host` directory, as the slot's manifest names it.
    guest: String,
    _lock: File,
}

impl Project {
    pub(crate) fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// The target directory every build shares.
    pub(crate) fn target(&self) -> PathBuf {
        self.root.join("target")
    }

    /// A free slot, with this version of `rig_host` published; `None`
    /// while every slot is held.
    pub(crate) fn try_slot(&self) -> io::Result<Option<Slot>> {
        for index in 0..SLOTS {
            let dir = self.root.join("slots").join(index.to_string());
            fs::create_dir_all(dir.join("src"))?;
            let lock = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .open(dir.join("lock"))?;
            match lock.try_lock() {
                Ok(()) => {
                    return Ok(Some(Slot {
                        dir,
                        name: format!("program-{index}"),
                        guest: format!("../../{}", self.guest()?),
                        _lock: lock,
                    }));
                }
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(error)) => return Err(error),
            }
        }
        Ok(None)
    }

    /// A copy of the program `built`, for one run: a copy, not a link, so
    /// no later build writing over `built` changes it. Copies whose run is
    /// gone, as when its process was killed, are removed first.
    pub(crate) fn launch(&self, built: &Path) -> io::Result<Launched> {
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
            let dir = loop {
                let dir = runs.join(format!(
                    "{}-{}",
                    std::process::id(),
                    SEQUENCE.fetch_add(1, Ordering::Relaxed)
                ));
                match fs::create_dir(&dir) {
                    Ok(()) => break dir,
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error),
                }
            };
            match File::create(dir.join("lock")).and_then(|lock| lock.lock().map(|()| lock)) {
                Ok(lock) => Launched { dir, _lock: lock },
                Err(error) => {
                    let _ = fs::remove_dir_all(&dir);
                    return Err(error);
                }
            }
        };
        // A copy cut short is removed with its directory.
        fs::copy(built, launched.program())?;
        Ok(launched)
    }

    /// Publishes this version of `rig_host` whole, under a name its
    /// contents choose, so no build reads it half written and processes
    /// of other versions keep theirs; returns that name.
    fn guest(&self) -> io::Result<String> {
        let name = format!("{GUEST}-{:016x}", fnv1a(&[GUEST_MANIFEST, GUEST_SOURCE]));
        let published = self.root.join(&name);
        if published.is_dir() {
            return Ok(name);
        }
        let staging = self.root.join(format!(
            ".{name}-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(staging.join("src"))?;
        let staged = fs::write(staging.join("Cargo.toml"), GUEST_MANIFEST)
            .and_then(|()| fs::write(staging.join("src/lib.rs"), GUEST_SOURCE))
            .and_then(|()| fs::rename(&staging, &published));
        if staged.is_err() {
            let _ = fs::remove_dir_all(&staging);
        }
        // Another process may have published it first.
        match staged {
            Err(_) if published.is_dir() => Ok(name),
            Err(error) => Err(error),
            Ok(()) => Ok(name),
        }
    }
}

impl Launched {
    /// The program to run.
    pub(crate) fn program(&self) -> PathBuf {
        self.dir.join("program")
    }
}

impl Drop for Launched {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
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

impl Slot {
    /// Where cargo builds.
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    /// The name of its package and of the program it builds.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Writes the package for `code` with `dependencies`: `Err` says why
    /// they cannot be a manifest's, else an I/O failure.
    pub(crate) fn write(
        &self,
        code: &str,
        dependencies: &BTreeMap<String, Value>,
    ) -> Result<(), WriteError> {
        let manifest =
            manifest(&self.name, &self.guest, dependencies).map_err(WriteError::Invalid)?;
        write_if_changed(&self.dir.join("Cargo.toml"), &manifest)?;
        write_if_changed(&self.dir.join("src/main.rs"), &main_rs(code))?;
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum WriteError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// The manifest of the package `name` with `dependencies` and the
/// `rig_host` at `guest`.
fn manifest(
    name: &str,
    guest: &str,
    dependencies: &BTreeMap<String, Value>,
) -> Result<String, String> {
    let mut table = Table::new();
    for (krate, spec) in dependencies {
        // Cargo takes `-` and `_` in a crate's name as one.
        if krate.replace('-', "_") == GUEST {
            return Err(format!(
                "`{GUEST}` is the crate programs call Rig tools with; it is always there"
            ));
        }
        let spec = Toml::try_from(spec)
            .map_err(|error| format!("dependency `{krate}` is not a Cargo.toml value: {error}"))?;
        table.insert(krate.clone(), spec);
    }
    let mut path = Table::new();
    path.insert("path".to_owned(), Toml::from(guest));
    table.insert(GUEST.to_owned(), Toml::Table(path));
    let mut package = Table::new();
    package.insert("name".to_owned(), Toml::from(name));
    package.insert("version".to_owned(), Toml::from("0.0.0"));
    package.insert("edition".to_owned(), Toml::from("2024"));
    package.insert("publish".to_owned(), Toml::from(false));
    let mut manifest = Table::new();
    manifest.insert("package".to_owned(), Toml::Table(package));
    manifest.insert("dependencies".to_owned(), Toml::Table(table));
    // Its own workspace, whatever directory the cache is under.
    manifest.insert("workspace".to_owned(), Toml::Table(Table::new()));
    toml::to_string(&manifest).map_err(|error| error.to_string())
}

/// `code` as `src/main.rs`: as it is when it declares `fn main` at its top
/// level, else as the body of one, in which `?` works. A `main` a macro
/// makes is not seen: such a program is taken as a body.
fn main_rs(code: &str) -> String {
    if has_main(code) {
        code.to_owned()
    } else {
        // The wrapper's own `;` and `Ok(())` warn nothing, also under a
        // user's `-D warnings`.
        format!(
            "#[allow(redundant_semicolons, unreachable_code)]\n\
             fn main() -> ::std::result::Result<(), ::std::boxed::Box<dyn ::std::error::Error>> \
             {{\n{code}\n;\nOk(())\n}}\n"
        )
    }
}

/// Whether `code` declares `fn main` at its top level.
fn has_main(code: &str) -> bool {
    let Ok(tokens) = code.parse::<TokenStream>() else {
        return false;
    };
    let mut fn_before = false;
    for token in tokens {
        match token {
            TokenTree::Ident(ident) if fn_before && (ident == "main" || ident == "r#main") => {
                return true;
            }
            TokenTree::Ident(ident) => fn_before = ident == "fn",
            _ => fn_before = false,
        }
    }
    false
}

/// The 64-bit FNV-1a hash of `parts`, the same in every build of rig.
fn fnv1a(parts: &[&str]) -> u64 {
    parts
        .iter()
        .flat_map(|part| part.bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// Writes `contents` to `path` unless it holds them already, so cargo sees
/// an unchanged file as unchanged.
fn write_if_changed(path: &Path, contents: &str) -> io::Result<()> {
    if fs::read(path).is_ok_and(|held| held == contents.as_bytes()) {
        return Ok(());
    }
    fs::write(path, contents)
}

#[cfg(test)]
mod tests;
