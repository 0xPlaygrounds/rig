#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]
#![allow(
    dead_code,
    reason = "shared helpers used selectively across test suites"
)]

use std::error::Error;
use std::ops::Deref;
use std::path::{Path, PathBuf};

use rig_harness_protocol::{Home, SessionId, fs};

#[allow(unused_macros)]
macro_rules! need {
    ($expr:expr $(,)?) => {
        $crate::test_support::need!($expr, "expected Some for `{}`", stringify!($expr))
    };
    ($expr:expr, $($arg:tt)+) => {{
        let value = $expr;
        assert!(value.is_some(), $($arg)+);
        let Some(value) = value else { return };
        value
    }};
}

#[allow(unused_macros)]
macro_rules! need_ok {
    ($expr:expr $(,)?) => {
        $crate::test_support::need_ok!(
            $expr,
            format_args!("expected Ok for `{}`", stringify!($expr))
        )
    };
    ($expr:expr, $msg:expr) => {{
        let result = $expr;
        assert!(result.is_ok(), "{}: {:?}", $msg, result.as_ref().err());
        let Ok(value) = result else { return };
        value
    }};
}

#[allow(unused_macros)]
macro_rules! need_err {
    ($expr:expr $(,)?) => {
        $crate::test_support::need_err!(
            $expr,
            format_args!("expected Err for `{}`", stringify!($expr))
        )
    };
    ($expr:expr, $msg:expr) => {{
        let result = $expr;
        assert!(result.is_err(), "{}", $msg);
        let Err(error) = result else { return };
        error
    }};
}

#[allow(unused_imports)]
pub(crate) use {need, need_err, need_ok};

/// A temporary directory removed automatically on drop.
pub(crate) struct TempDir(PathBuf);

impl TempDir {
    pub(crate) fn new(prefix: &str, name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("{prefix}-{name}-{}", std::process::id()));
        fs::remove_dir_all(&root).ok();
        Self(root)
    }

    pub(crate) fn created(prefix: &str, name: &str) -> Self {
        let dir = Self::new(prefix, name);
        fs::create_dir_all(&dir.0).ok();
        dir
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).ok();
    }
}

/// A temporary [`Home`] removed automatically on drop.
pub(crate) struct TempHome {
    _dir: TempDir,
    home: Home,
}

impl TempHome {
    pub(crate) fn new(prefix: &str, name: &str) -> Self {
        let dir = TempDir::new(prefix, name);
        let home = Home::at(dir.path());
        Self { _dir: dir, home }
    }

    pub(crate) fn created(prefix: &str, name: &str) -> Self {
        let dir = TempDir::created(prefix, name);
        let home = Home::at(dir.path());
        Self { _dir: dir, home }
    }

    pub(crate) fn with_settings(prefix: &str, name: &str, settings: &str) -> Self {
        let home = Self::created(prefix, name);
        fs::write(home.settings(), settings).ok();
        home
    }

    pub(crate) fn saved_session(&self) -> Result<SessionId, Box<dyn Error>> {
        let (id, session) = self.home.new_session()?;
        session.mark_saved()?;
        Ok(id)
    }
}

impl Deref for TempHome {
    type Target = Home;
    fn deref(&self) -> &Home {
        &self.home
    }
}

pub(crate) fn manifest_at(dir: &Path, manifest: &str) {
    fs::create_dir_all(dir).ok();
    fs::write(dir.join("Cargo.toml"), manifest).ok();
}

#[cfg(unix)]
pub(crate) fn write_script(path: &Path, body: &str) -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, format!("#!/bin/sh\n{body}\n"))?;
    fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))?;
    Ok(())
}

#[cfg(unix)]
pub(crate) fn assert_probe_passes(test_name: &str, envs: &[(&str, &std::ffi::OsStr)]) {
    let output = std::env::current_exe().and_then(|test| {
        let mut command = std::process::Command::new(test);
        command.args(["--exact", test_name, "--test-threads", "1"]);
        for (key, value) in envs {
            command.env(key, value);
        }
        command.output()
    });
    let output = output.map(|output| {
        let said = String::from_utf8_lossy(&output.stdout).into_owned();
        (output.status.success() && said.contains("1 passed"), said)
    });
    assert!(matches!(output, Ok((true, _))), "{test_name}: {output:?}");
}
