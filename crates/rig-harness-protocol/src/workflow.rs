//! A saved workflow is a versioned native plugin. The launcher tries a revision
//! against a copy of the settings and commits the selection only after the
//! restored agent votes.
//!
//! ```
//! use rig_harness_protocol::{Home, SessionId, workflow};
//! let dir = workflow::directory(&Home::at("demo"), "compare", &SessionId::generate())?;
//! assert!(dir.starts_with(Home::at("demo").plugins()));
//! # Ok::<(), std::io::Error>(())
//! ```

use std::io::{self, Read};
use std::path::{Path, PathBuf};

use toml_edit::{ArrayOfTables, Item, Table, value};

use crate::config::{self, Plugins, SettingsFile, Source};
use crate::{Home, RunDir, SessionId, fs};

/// A fresh token for the current agent child. Only its reload can use its request.
pub const RELOAD_ENV: &str = "RIG_WORKFLOW_RELOAD";
/// The attempt selected by the launcher for this child, if any.
pub const TRIAL_ENV: &str = "RIG_WORKFLOW_TRIAL";

/// The request slot belongs to one process start, not to the session.
pub fn reload_request(run: &RunDir, child: &SessionId) -> PathBuf {
    run.path().join(format!("workflow-reload-{child}"))
}

/// A private build and its handshake files. No regular build selection reads it.
pub fn attempt_dir(run: &RunDir, attempt: &SessionId) -> PathBuf {
    run.path().join(format!("workflow-attempt-{attempt}"))
}

/// The exact UTF-8 sources sent to the launcher. Cargo metadata adjustments
/// are made only in the scratch copy.
#[derive(Clone)]
pub struct Sources {
    /// `Cargo.toml` before scratch-only Cargo adjustments.
    pub manifest: String,
    /// The plugin's `src/lib.rs`.
    pub library: String,
    /// The probe's `src/main.rs`.
    pub main: String,
}

impl Sources {
    /// Files in the same order used for transport and review.
    pub fn files(&self) -> [(&'static str, &str); 3] {
        [
            ("Cargo.toml", &self.manifest),
            ("src/lib.rs", &self.library),
            ("src/main.rs", &self.main),
        ]
    }

    /// Checks that the durable revision still contains the approved bytes.
    pub fn verify(&self, dir: &Path) -> io::Result<()> {
        if !fs::symlink_metadata(dir.join("src"))?.is_dir() {
            return Err(invalid("Missing workflow source directory"));
        }
        for (folder, allowed) in [
            (dir.to_owned(), ["Cargo.toml", "src"]),
            (dir.join("src"), ["lib.rs", "main.rs"]),
        ] {
            for entry in fs::read_dir(folder)? {
                let entry = entry?;
                if !allowed
                    .iter()
                    .any(|name| entry.file_name() == std::ffi::OsStr::new(name))
                {
                    return Err(invalid(format!(
                        "Unexpected workflow source: {}",
                        entry.path().display()
                    )));
                }
            }
        }
        for (name, expected) in self.files() {
            let path = dir.join(name);
            if !fs::symlink_metadata(&path)?.is_file() || fs::read(&path)? != expected.as_bytes() {
                return Err(invalid(format!(
                    "Approved workflow source changed: {}",
                    path.display()
                )));
            }
        }
        Ok(())
    }

    /// Writes the checked sources into a private, empty source directory.
    pub fn write(&self, dir: &Path) -> io::Result<()> {
        fs::create_dir_all(dir.join("src"))?;
        for (name, text) in self.files() {
            fs::write(dir.join(name), text)?;
        }
        Ok(())
    }

    /// Frames the three sources followed by probe fixtures or trial metadata.
    pub fn encode(&self, tail: &[&str]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for text in [&*self.manifest, &self.library, &self.main]
            .into_iter()
            .chain(tail.iter().copied())
        {
            bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
            bytes.extend_from_slice(text.as_bytes());
        }
        bytes
    }

    /// Reads all sources and exactly `N` additional text fields.
    pub fn decode<const N: usize>(mut input: impl Read) -> io::Result<(Self, [String; N])> {
        fn field(input: &mut impl Read) -> io::Result<String> {
            let mut size = [0; 8];
            input.read_exact(&mut size)?;
            let size = u64::from_le_bytes(size);
            if size > 16 * 1024 * 1024 {
                return Err(invalid("Workflow input field exceeds 16 MiB"));
            }
            let mut text = String::new();
            if input.take(size).read_to_string(&mut text)? as u64 != size {
                return Err(invalid("Incomplete workflow input field"));
            }
            Ok(text)
        }
        let sources = Self {
            manifest: field(&mut input)?,
            library: field(&mut input)?,
            main: field(&mut input)?,
        };
        let mut tail = std::array::from_fn(|_| String::new());
        for text in &mut tail {
            *text = field(&mut input)?;
        }
        if input.read(&mut [0])? != 0 {
            return Err(invalid("Trailing workflow input"));
        }
        Ok((sources, tail))
    }
}

/// The files within an attempt directory. The request is published separately.
pub mod trial {
    /// Built from the attempt's approved input, then claimed by the launcher.
    pub const BINARY: &str = if cfg!(windows) { "agent.exe" } else { "agent" };
    /// Framed sources, session, name, revision and settings stamp.
    pub const INPUT: &str = "input";
    /// The agent id whose decision authorized the attempt.
    pub const OWNER: &str = "owner";
    /// The trial writes `accept` after restoring and checking the agent.
    pub const VOTE: &str = "vote";
    /// The launcher writes an empty acknowledgement or a rejection reason.
    pub const RESULT: &str = "result";
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// The plugin directory for one revision. Refuses non-identifiers and links
/// below the home. The revision is an opaque path component, not a grant.
pub fn directory(home: &Home, name: &str, revision: &SessionId) -> io::Result<PathBuf> {
    if name.len() > 48
        || !name.starts_with(|c: char| c.is_ascii_lowercase())
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    {
        return Err(invalid(format!(
            "Invalid workflow name {name:?}: use up to 48 lowercase ASCII letters, digits and underscores, starting with a letter"
        )));
    }
    let mut dir = home.root().to_owned();
    for part in ["plugins", "workflows", name, revision.as_str()] {
        dir.push(part);
        if let Some(meta) = fs::optional(fs::symlink_metadata(&dir))?
            && !meta.is_dir()
        {
            return Err(invalid(format!(
                "{} is not a workflow directory",
                dir.display()
            )));
        }
    }
    Ok(dir)
}

/// The type path registered by the generated crate for `name`.
pub fn plugin(name: &str) -> String {
    format!("rig_workflow_{name}::WorkflowPlugin")
}

/// The launcher's trial selection. Does not write the settings file.
pub fn candidate(home: &Home, name: &str, revision: &SessionId) -> io::Result<Plugins> {
    let mut file = SettingsFile::read(&home.settings())
        .map_err(|_| invalid("Cannot read workflow settings"))?;
    select(&mut file, home, name, revision)
}

/// Selects a revision in memory, preserving unrelated settings. Refuses to
/// replace an unrelated crate, override a disabled plugin or rewrite inline
/// tables. Commit the edit only if this returns successfully.
pub fn select(
    file: &mut SettingsFile,
    home: &Home,
    name: &str,
    revision: &SessionId,
) -> io::Result<Plugins> {
    let dir = directory(home, name, revision)?;
    let path = format!("plugins/workflows/{name}/{revision}");
    let krate = format!("rig-workflow-{name}");
    let plugin = plugin(name);
    let before = config::plugins(file).map_err(|_| invalid("Invalid plugin settings"))?;
    for extra in &before.extra {
        if extra.krate.replace('-', "_") != krate.replace('-', "_") && extra.plugin != plugin {
            continue;
        }
        let owned = matches!(&extra.source, Source::Path(old) if old.parent() == dir.parent()
            && old.file_name().and_then(|p| p.to_str()).is_some_and(|id| id.parse::<SessionId>().is_ok()));
        if !owned || extra.plugin != plugin || extra.krate != krate {
            return Err(invalid(format!(
                "Cannot replace existing plugin {}",
                extra.plugin
            )));
        }
    }
    if file
        .document
        .get("plugins")
        .is_some_and(Item::is_inline_table)
    {
        return Err(invalid(
            "Write [plugins] as a table before adding a workflow",
        ));
    }
    let plugins = config::table(&mut file.document, "plugins")
        .ok_or_else(|| invalid("Expected a [plugins] table"))?;
    let entries = plugins
        .entry("extra")
        .or_insert_with(|| Item::ArrayOfTables(ArrayOfTables::new()))
        .as_array_of_tables_mut()
        .ok_or_else(|| invalid("Expected [[plugins.extra]] tables"))?;
    if let Some(entry) = entries
        .iter_mut()
        .find(|t| t.get("plugin").and_then(Item::as_str) == Some(&plugin))
    {
        config::set_text(entry, "path", &path);
    } else {
        let mut entry = Table::new();
        entry.insert("crate", value(krate));
        entry.insert("plugin", value(plugin.as_str()));
        entry.insert("path", value(path));
        entries.push(entry);
    }
    let written = SettingsFile::parse(file.path.clone(), &file.document.to_string())
        .map_err(|_| invalid("Invalid workflow settings"))?;
    let after = config::plugins(&written).map_err(|_| invalid("Invalid workflow selection"))?;
    if !after
        .extras_on()
        .any(|extra| extra.plugin == plugin && extra.source == Source::Path(dir.clone()))
    {
        return Err(invalid(format!(
            "{plugin} is not enabled by this configuration"
        )));
    }
    Ok(after)
}

#[cfg(test)]
mod tests;
