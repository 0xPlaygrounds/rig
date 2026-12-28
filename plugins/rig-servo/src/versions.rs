//! The interfaces that worked. The user's files are never shown as they
//! are: a copy is rehearsed, and one that passes becomes a version. Version
//! 0 is the interface this crate ships, which is always there to go back to.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// The interface this crate ships.
const SHIPPED: [(&str, &str); 4] = [
    ("app.js", include_str!("../ui/app.js")),
    ("index.html", include_str!("../ui/index.html")),
    ("markdown.js", include_str!("../ui/markdown.js")),
    ("style.css", include_str!("../ui/style.css")),
];

/// How many versions are kept beside the shipped one.
const KEPT: usize = 5;
/// The most an interface may hold.
const LARGEST: u64 = 8 * 1024 * 1024;

/// An interface's files by their names in its directory.
type Files = BTreeMap<PathBuf, Vec<u8>>;

pub(crate) struct Versions {
    /// The directory the user edits.
    pub(crate) ui: PathBuf,
    /// The directory of the versions, each named by its number.
    kept: PathBuf,
    /// Those that worked, oldest first; the shipped one is the first.
    good: Vec<u64>,
    /// The next version's number.
    next: u64,
}

impl Versions {
    /// The versions in `home`, for the interface in `ui`.
    pub(crate) fn open(home: &Path, ui: PathBuf) -> io::Result<Self> {
        let shipped: Files = SHIPPED
            .iter()
            .map(|(name, text)| (PathBuf::from(name), text.as_bytes().to_vec()))
            .collect();
        if !ui.exists() {
            write(&ui, &shipped)?;
        }
        let kept = home.join("versions");
        let first = kept.join("0");
        if read(&first).ok().as_ref() != Some(&shipped) {
            remove(&first)?;
            write(&first, &shipped)?;
        }
        let mut good: Vec<u64> = fs::read_dir(&kept)?
            .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
            .collect();
        good.sort_unstable();
        let next = good.last().map_or(1, |last| last + 1);
        Ok(Self {
            ui,
            kept,
            good,
            next,
        })
    }

    /// The version to show: the last that worked.
    pub(crate) fn current(&self) -> u64 {
        self.good.last().copied().unwrap_or(0)
    }

    pub(crate) fn dir(&self, version: u64) -> PathBuf {
        self.kept.join(version.to_string())
    }

    /// Where the next copy to rehearse goes, and its number.
    pub(crate) fn candidate(&mut self) -> Candidate {
        let version = self.next;
        self.next += 1;
        Candidate {
            version,
            ui: self.ui.clone(),
            current: self.dir(self.current()),
            dir: self.kept.join(format!("{version}.new")),
        }
    }

    /// Takes the rehearsed copy as the last version that worked, and forgets
    /// the oldest.
    pub(crate) fn promote(&mut self, candidate: &Candidate) -> io::Result<()> {
        fs::rename(&candidate.dir, self.dir(candidate.version))?;
        self.good.push(candidate.version);
        while self.good.len() > KEPT + 1 {
            let oldest = self.good.remove(1);
            remove(&self.dir(oldest))?;
        }
        Ok(())
    }

    /// Forgets `version`, which did not work after all. The shipped one
    /// stays.
    pub(crate) fn reject(&mut self, version: u64) {
        if version != 0 {
            self.good.retain(|good| *good != version);
            remove(&self.dir(version)).ok();
        }
    }
}

/// A copy of the user's files on its way to become a version.
#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub(crate) version: u64,
    pub(crate) dir: PathBuf,
    ui: PathBuf,
    current: PathBuf,
}

impl Candidate {
    /// Copies the user's files; `false` when they are the version shown.
    pub(crate) fn copy(&self) -> io::Result<bool> {
        let files = read(&self.ui)?;
        if read(&self.current).is_ok_and(|current| current == files) {
            return Ok(false);
        }
        remove(&self.dir)?;
        write(&self.dir, &files)?;
        Ok(true)
    }

    pub(crate) fn discard(&self) {
        remove(&self.dir).ok();
    }
}

/// The files under `dir`. Links are left out, so nothing outside it is
/// copied, and so are hidden files, such as an editor's.
fn read(dir: &Path) -> io::Result<Files> {
    let mut files = Files::new();
    let mut left = LARGEST;
    let mut dirs = vec![PathBuf::new()];
    while let Some(within) = dirs.pop() {
        for entry in fs::read_dir(dir.join(&within))? {
            let entry = entry?;
            let kind = entry.file_type()?;
            let name = entry.file_name();
            if name.to_string_lossy().starts_with('.') {
                continue;
            }
            let path = within.join(&name);
            if kind.is_dir() {
                dirs.push(path);
            } else if kind.is_file() {
                left = left.checked_sub(entry.metadata()?.len()).ok_or_else(|| {
                    io::Error::other(format!("{} holds more than 8 MB", dir.display()))
                })?;
                files.insert(path, fs::read(entry.path())?);
            }
        }
    }
    Ok(files)
}

fn write(dir: &Path, files: &Files) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    for (name, bytes) in files {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, bytes)?;
    }
    Ok(())
}

fn remove(dir: &Path) -> io::Result<()> {
    match fs::remove_dir_all(dir) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
