//! Name validation, `RIG_HOME` resolution, and socket directory layout.
//!
//! Held terminal sockets live at `$RIG_HOME/link/services/term-<name>.sock`
//! (mode `0600`) inside `link/` and `link/services/` directories created with
//! mode `0700`. Internal locks and control sockets live in `$RIG_HOME/link/hold/`
//! so `link/services/` contains only service sockets.

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::HoldError;

/// Environment variable selecting the root directory (defaults to `~/.rig`).
pub const RIG_HOME_ENV: &str = "RIG_HOME";

/// Maximum length of a held session name (`[a-z0-9-]{1,59}`).
pub const MAX_NAME_LEN: usize = 59;

/// Prefix of every held terminal socket filename.
pub const SOCKET_PREFIX: &str = "term-";

/// Suffix of every held terminal socket filename.
pub const SOCKET_SUFFIX: &str = ".sock";

/// Validate a held session name against `[a-z0-9-]{1,59}`.
///
/// # Errors
///
/// Returns [`HoldError::InvalidName`] when `name` is empty, longer than
/// [`MAX_NAME_LEN`], or contains characters outside `[a-z0-9-]`.
pub fn validate_name(name: &str) -> Result<(), HoldError> {
    if name.is_empty()
        || name.len() > MAX_NAME_LEN
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err(HoldError::InvalidName(name.to_owned()));
    }
    Ok(())
}

/// Extract a validated session name from a socket filename `term-<name>.sock`.
pub fn parse_socket_name(file_name: &str) -> Option<&str> {
    let inner = file_name
        .strip_prefix(SOCKET_PREFIX)?
        .strip_suffix(SOCKET_SUFFIX)?;
    validate_name(inner).ok()?;
    Some(inner)
}

/// Resolve `RIG_HOME` from the environment, falling back to `$HOME/.rig`.
///
/// Relative paths are resolved against the current working directory so
/// paths remain stable if the holder changes directory.
///
/// # Errors
///
/// Returns [`HoldError::NoRigHome`] when neither `RIG_HOME` nor `HOME` is set,
/// or [`HoldError::Io`] if the current working directory cannot be read.
pub fn resolve_rig_home() -> Result<PathBuf, HoldError> {
    let raw = match env::var_os(RIG_HOME_ENV) {
        Some(val) if !val.is_empty() => PathBuf::from(val),
        _ => {
            let home = env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .ok_or(HoldError::NoRigHome)?;
            PathBuf::from(home).join(".rig")
        }
    };
    if raw.is_absolute() {
        Ok(raw)
    } else {
        Ok(env::current_dir()?.join(raw))
    }
}

/// Filesystem layout for held terminals under a single `RIG_HOME`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldLayout {
    rig_home: PathBuf,
}

impl HoldLayout {
    /// Construct a layout rooted at `rig_home`.
    pub fn new(rig_home: impl Into<PathBuf>) -> Self {
        Self {
            rig_home: rig_home.into(),
        }
    }

    /// Construct a layout from the process environment (`RIG_HOME` or `~/.rig`).
    ///
    /// # Errors
    ///
    /// Returns an error if neither `RIG_HOME` nor `HOME` is set.
    pub fn from_env() -> Result<Self, HoldError> {
        Ok(Self::new(resolve_rig_home()?))
    }

    /// The `RIG_HOME` root directory.
    pub fn rig_home(&self) -> &Path {
        &self.rig_home
    }

    /// `$RIG_HOME/link` (created with mode `0700`).
    pub fn link_dir(&self) -> PathBuf {
        self.rig_home.join("link")
    }

    /// `$RIG_HOME/link/services` (created with mode `0700`).
    pub fn services_dir(&self) -> PathBuf {
        self.link_dir().join("services")
    }

    /// `$RIG_HOME/link/hold` for holder locks and control sockets (mode `0700`).
    pub fn hold_dir(&self) -> PathBuf {
        self.link_dir().join("hold")
    }

    /// `$RIG_HOME/link/services/term-<name>.sock`.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`] if `name` is invalid.
    pub fn socket_path(&self, name: &str) -> Result<PathBuf, HoldError> {
        validate_name(name)?;
        Ok(self
            .services_dir()
            .join(format!("{SOCKET_PREFIX}{name}{SOCKET_SUFFIX}")))
    }

    /// `$RIG_HOME/link/hold/<name>.lock`.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`] if `name` is invalid.
    pub fn lock_path(&self, name: &str) -> Result<PathBuf, HoldError> {
        validate_name(name)?;
        Ok(self.hold_dir().join(format!("{name}.lock")))
    }

    /// Local-only control socket `$RIG_HOME/link/hold/<name>.sock`.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`] if `name` is invalid.
    pub fn control_path(&self, name: &str) -> Result<PathBuf, HoldError> {
        validate_name(name)?;
        Ok(self.hold_dir().join(format!("{name}.sock")))
    }

    /// Create `link/`, `link/services/`, and `link/hold/` with mode `0700`.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::Io`] if any directory cannot be created or chmodded.
    pub fn ensure_dirs(&self) -> Result<(), HoldError> {
        fs::create_dir_all(&self.rig_home)?;
        ensure_private_dir(&self.link_dir())?;
        ensure_private_dir(&self.services_dir())?;
        ensure_private_dir(&self.hold_dir())?;
        Ok(())
    }
}

/// Create `dir` if missing and enforce mode `0700` on Unix.
fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt as _, PermissionsExt as _};
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)?;
    }
    Ok(())
}

/// Enforce mode `0600` on a file or socket on Unix.
pub(crate) fn set_private_file_mode(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
