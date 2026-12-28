//! The `writing-rig-plugins` skill, which rig writes to `RIG_HOME/skills`
//! once, when it sets up a new home: with the agent project that its first
//! build writes. After that the file is the user's, and rig never writes
//! it again, so an edited or deleted skill stays as the user left it.

use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rig_harness_protocol::Home;
use rig_harness_protocol::fs;

use super::super::project::safe_project;

/// The skill's text.
const SKILL: &str = include_str!("skill/SKILL.md");

/// Writes the skill when `home` has neither agent project yet, before the
/// first project directory is created. A skill that could not be written
/// is the warning returned, naming the file and why: the skill is a help,
/// so it never fails the build it comes with.
pub fn write_if_new(home: &Home) -> Option<String> {
    if home.project().exists() || safe_project(home).exists() {
        return None;
    }
    write(home)
}

/// Writes the skill to a sibling temporary file and links it into place
/// atomically without overwriting an existing file, or returns the warning
/// saying why it could not.
fn write(home: &Home) -> Option<String> {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let file = file(home);
    let Some(parent) = file.parent() else {
        return Some(format!(
            "warning: could not write the skill: {} has no parent directory",
            file.display()
        ));
    };
    let written = fs::create_dir_all(parent).and_then(|()| {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        let (staged, mut new) = loop {
            let call = CALLS.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".SKILL.md.{}.{call}", std::process::id()));
            match fs::open(&options, &candidate) {
                Ok(opened) => break (candidate, opened),
                Err(exists) if exists.kind() == ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        };
        let published = new
            .write_all(SKILL.as_bytes())
            .map_err(fs::named("write", &staged))
            .and_then(|()| new.sync_all().map_err(fs::named("sync", &staged)))
            .and_then(|()| {
                drop(new);
                match fs::hard_link(&staged, &file) {
                    Err(there) if there.kind() == ErrorKind::AlreadyExists => Ok(()),
                    other => other,
                }
            });
        let cleaned = fs::remove_file(&staged);
        published.and(cleaned)
    });
    Some(format!(
        "warning: could not write the skill: {}",
        written.err()?
    ))
}

/// Where the skill is written.
fn file(home: &Home) -> PathBuf {
    home.root().join("skills/writing-rig-plugins/SKILL.md")
}

#[cfg(test)]
mod tests;
