//! Who uses the profile of the window. Chromium marks it with a link named after this machine
//! and its own process. When that process is gone and the machine has another name by now, it
//! asks the person instead of opening. The profile lies in the home of this machine alone, so
//! Rig looks at the process and nothing else.

use std::path::Path;

/// Chromium's mark in its folder. It points to `machine-process`.
const LOCK: &str = "SingletonLock";

/// Takes the mark away if no window of Rig has it. A window that runs keeps its own, and
/// Chromium brings that one to the front.
///
/// # Errors
///
/// When the mark is there and cannot be taken away.
pub fn free(profile: &Path) -> std::io::Result<()> {
    let lock = profile.join(LOCK);
    let Ok(holder) = std::fs::read_link(&lock) else {
        return Ok(());
    };
    let holder = holder.to_string_lossy();
    let process = holder.rsplit('-').next().and_then(|it| it.parse().ok());
    if process.is_some_and(is_window) {
        return Ok(());
    }
    match std::fs::remove_file(&lock) {
        Err(why) if why.kind() != std::io::ErrorKind::NotFound => Err(why),
        _ => Ok(()),
    }
}

/// Takes the mark away if it is that of this process.
pub fn leave(profile: &Path) {
    let lock = profile.join(LOCK);
    let own = format!("-{}", std::process::id());
    if std::fs::read_link(&lock).is_ok_and(|it| it.to_string_lossy().ends_with(&own)) {
        let _ = std::fs::remove_file(lock);
    }
}

/// Whether this process runs the program of the window. One that was replaced on the disk since
/// has an addition to its name.
fn is_window(process: u32) -> bool {
    std::fs::read_link(format!("/proc/{process}/exe")).is_ok_and(|program| {
        let name = program.file_name().unwrap_or_default();
        name.to_string_lossy().starts_with("rig-window")
    })
}
