//! Name validation, `RIG_HOME` resolution, and socket directory layout.
//!
//! Terminal sockets, control sockets and name locks share `$RIG_HOME/hold/`
//! (mode `0700`). Distinct suffixes keep the three namespaces disjoint.

use std::env;
use std::fs;
#[cfg(unix)]
use std::io;
use std::path::{Path, PathBuf};

use crate::hold::HoldError;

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
    directory: &'static str,
}

impl HoldLayout {
    /// Construct a layout rooted at `rig_home`.
    pub fn new(rig_home: impl Into<PathBuf>) -> Self {
        Self {
            rig_home: rig_home.into(),
            directory: "hold",
        }
    }

    /// Keep the launcher's held terminal separate from user-named workspaces.
    pub fn launcher(mut self) -> Self {
        self.directory = "held";
        self
    }

    pub(crate) fn is_launcher(&self) -> bool {
        self.directory == "held"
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

    /// The private directory for sockets and locks (`hold` or `held`, mode `0700`).
    pub fn hold_dir(&self) -> PathBuf {
        self.rig_home.join(self.directory)
    }

    /// `term-<name>.sock` in the private directory.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`] if `name` is invalid.
    pub fn socket_path(&self, name: &str) -> Result<PathBuf, HoldError> {
        validate_name(name)?;
        Ok(self
            .hold_dir()
            .join(format!("{SOCKET_PREFIX}{name}{SOCKET_SUFFIX}")))
    }

    /// `<name>.lock` in the private directory.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`] if `name` is invalid.
    pub fn lock_path(&self, name: &str) -> Result<PathBuf, HoldError> {
        validate_name(name)?;
        Ok(self.hold_dir().join(format!("{name}.lock")))
    }

    /// Control socket `<name>.ctl` in the private directory.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`] if `name` is invalid.
    pub fn control_path(&self, name: &str) -> Result<PathBuf, HoldError> {
        validate_name(name)?;
        Ok(self.hold_dir().join(format!("{name}.ctl")))
    }

    /// Create `$RIG_HOME` if needed and enforce mode `0700` on the socket directory.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::Io`] if a directory cannot be created or secured.
    pub fn ensure_dirs(&self) -> Result<(), HoldError> {
        fs::create_dir_all(&self.rig_home)?;
        let dir = self.hold_dir();
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt as _, PermissionsExt as _};
            fs::DirBuilder::new()
                .mode(0o700)
                .recursive(true)
                .create(&dir)?;
            check_directory(&dir)?;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        }
        #[cfg(not(unix))]
        fs::create_dir_all(dir)?;
        Ok(())
    }
}

#[cfg(unix)]
fn check_directory(dir: &Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt as _;
    let meta = fs::symlink_metadata(dir)?;
    if !meta.is_dir() || meta.uid() != rustix::process::geteuid().as_raw() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "{} must be a directory owned by the current user",
                dir.display()
            ),
        ));
    }
    Ok(())
}

/// Check both path components before contacting a holder in another process.
#[cfg(unix)]
pub(crate) fn check_socket(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _};
    let dir = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    check_directory(dir)?;
    let socket = fs::symlink_metadata(path)?;
    if !socket.file_type().is_socket() || socket.uid() != rustix::process::geteuid().as_raw() {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
