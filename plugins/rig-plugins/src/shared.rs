//! Small helpers shared by feature-gated native plugins.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// Locks `mutex`, recovering the inner value if a thread panicked while holding it.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Reads a non-empty path from environment variable `var`.
#[cfg(any(
    feature = "bridge",
    all(feature = "hidden-desktop-wayland", target_os = "linux"),
))]
pub(crate) fn env_path(var: &str) -> Option<std::path::PathBuf> {
    std::env::var_os(var)
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from)
}

/// Resolves an environment directory `var`, falling back to `$HOME/<fallback_rel>`.
#[cfg(any(
    feature = "bridge",
    all(feature = "hidden-desktop-wayland", target_os = "linux"),
))]
pub(crate) fn env_dir_or_home(var: &str, fallback_rel: &str) -> Option<std::path::PathBuf> {
    env_path(var).or_else(|| Some(env_path("HOME")?.join(fallback_rel)))
}

/// Converts a spawned process's piped stdin and stdout into Tokio async handles.
#[cfg(any(feature = "acp", feature = "bridge", feature = "mcp-client"))]
pub(crate) fn tokio_stdio(
    process: &mut rig_harness::rig_tools::process::Process,
) -> std::io::Result<(tokio::process::ChildStdin, tokio::process::ChildStdout)> {
    let (Some(stdin), Some(stdout)) = (process.take_stdin(), process.take_stdout()) else {
        return Err(std::io::Error::other("missing stdio pipes"));
    };
    Ok((
        tokio::process::ChildStdin::from_std(stdin)?,
        tokio::process::ChildStdout::from_std(stdout)?,
    ))
}
