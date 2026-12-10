use std::collections::VecDeque;
use std::fs::{self, DirBuilder, File};
use std::io::{self, Read};
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

use rig_tools::process::Process;

use crate::{Control, RunError, guard::CheckedSource};

const TARGET: &str = "wasm32-unknown-unknown";
const MAX_ARTIFACT: u64 = 4 * 1024 * 1024;
const MAX_DIAGNOSTIC: u64 = 16 * 1024;
const TICK: Duration = Duration::from_millis(5);
const TRUSTED_BWRAP_PATHS: [&str; 3] = ["/usr/bin/bwrap", "/bin/bwrap", "/usr/local/bin/bwrap"];
static COMPILE_SLOTS: [Mutex<()>; 2] = [Mutex::new(()), Mutex::new(())];
static SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn compile(
    source: CheckedSource<'_>,
    runs: &Path,
    control: &Control,
) -> Result<Vec<u8>, RunError> {
    let deadline = Instant::now() + Duration::from_secs(15);
    let _slot = 'acquire: loop {
        check(control, deadline)?;
        for slot in &COMPILE_SLOTS {
            match slot.try_lock() {
                Ok(guard) => break 'acquire guard,
                Err(TryLockError::Poisoned(error)) => break 'acquire error.into_inner(),
                Err(TryLockError::WouldBlock) => {}
            }
        }
        thread::sleep(TICK);
    };
    let scratch = TempDirGuard::new(runs)?;
    let sysroot = sysroot(&scratch.0, control, deadline)?;
    if !sysroot
        .join("lib/rustlib")
        .join(TARGET)
        .join("lib")
        .is_dir()
    {
        return Err(RunError::MissingTarget);
    }
    let (text, has_main) = source.into_parts();
    let entry = if has_main {
        r#"if ::std::process::Termination::report(main()) != ::std::process::ExitCode::SUCCESS {
            ::core::panic!("main returned an error");
        }"#
    } else {
        ""
    };
    fs::write(
        scratch.0.join("snippet.rs"),
        format!(
            "pub(super) fn run() {{ use super::prelude::{{call_tool, json_str}}; let _ = {{\n{text}\n{entry}\n}}; }}\n"
        ),
    )?;
    fs::write(
        scratch.0.join("wrapper.rs"),
        concat!(
            "#![recursion_limit = \"64\"]\n#![forbid(long_running_const_eval)]\n",
            include_str!("prelude.rs"),
            "\n#[forbid(unsafe_code)]\n#[path = \"snippet.rs\"] mod guest;\n",
            "#[unsafe(no_mangle)] pub extern \"C\" fn rig_main() {\n",
            "    prelude::install_panic_hook();\n    guest::run();\n}\n"
        ),
    )?;
    let path = scratch.0.join("diagnostic");
    let diagnostic = File::create(&path)?;
    let success =
        run_with_bwrap_candidates(&TRUSTED_BWRAP_PATHS, resolve_trusted_bwrap, |bwrap| {
            let mut command = compiler_command(bwrap, &sysroot, &scratch.0);
            if let Ok(stdout) = diagnostic.try_clone()
                && let Ok(stderr) = diagnostic.try_clone()
            {
                command.stdout(stdout).stderr(stderr);
            } else {
                return Err(RunError::Io(io::Error::other(
                    "failed to clone diagnostic handle",
                )));
            }
            run(command, control, deadline)
        })?;
    if !success {
        let diagnostic = read_diagnostic(&path, &scratch.0)?;
        if diagnostic.starts_with("bwrap:") {
            return Err(RunError::MissingSandbox);
        }
        return Err(RunError::Compiler(diagnostic));
    }
    let bytes = read_limited(&scratch.0.join("snippet.wasm"), MAX_ARTIFACT)?;
    if bytes.len() as u64 > MAX_ARTIFACT {
        return Err(RunError::ArtifactSize);
    }
    Ok(bytes)
}

fn run_with_bwrap_candidates(
    candidates: &[&str],
    resolve_trusted: impl Fn(&Path) -> Option<PathBuf>,
    mut launch: impl FnMut(&Path) -> Result<bool, RunError>,
) -> Result<bool, RunError> {
    let mut last_error: Option<RunError> = None;
    for candidate in candidates.iter().map(Path::new) {
        let Some(resolved) = resolve_trusted(candidate) else {
            continue;
        };
        match launch(&resolved) {
            Ok(success) => return Ok(success),
            Err(RunError::Io(io)) if io.kind() == io::ErrorKind::NotFound => {}
            Err(RunError::Io(io)) if io.kind() == io::ErrorKind::PermissionDenied => {
                last_error = Some(RunError::Io(io));
            }
            Err(other) => return Err(other),
        }
    }
    Err(last_error.unwrap_or(RunError::MissingSandbox))
}

fn resolve_trusted_bwrap(path: &Path) -> Option<PathBuf> {
    resolve_trusted_executable_under(path, Path::new("/"), 0)
}

/// Resolves `path` component by component, validating ownership (`expected_uid`)
/// and non-group/world-writable permissions on every directory, symlink, and
/// final executable traversed under `root`. Returns the validated resolved path
/// to launch directly.
fn resolve_trusted_executable_under(
    path: &Path,
    root: &Path,
    expected_uid: u32,
) -> Option<PathBuf> {
    const MAX_SYMLINKS: usize = 16;

    if !path.is_absolute() || !root.is_absolute() {
        return None;
    }
    let root_meta = fs::symlink_metadata(root).ok()?;
    if !root_meta.is_dir() || root_meta.uid() != expected_uid || (root_meta.mode() & 0o022) != 0 {
        return None;
    }

    let mut current = PathBuf::from("/");
    let mut pending: VecDeque<std::ffi::OsString> = VecDeque::new();
    let mut hops = 0usize;
    push_components(&mut pending, path, true)?;

    while let Some(part) = pending.pop_front() {
        if part == "/" {
            current = PathBuf::from("/");
            continue;
        }
        if part == "." {
            continue;
        }
        if part == ".." {
            if current == root {
                return None;
            }
            current.pop();
            continue;
        }
        let next = current.join(&part);
        if next.starts_with(root) {
            let meta = fs::symlink_metadata(&next).ok()?;
            if meta.uid() != expected_uid {
                return None;
            }
            if meta.file_type().is_symlink() {
                hops += 1;
                if hops > MAX_SYMLINKS {
                    return None;
                }
                let target = fs::read_link(&next).ok()?;
                push_components(&mut pending, &target, false)?;
                continue;
            }
            if (meta.mode() & 0o022) != 0 {
                return None;
            }
            // As in the kernel's lookup, only a directory has components after it.
            if !pending.is_empty() && !meta.is_dir() {
                return None;
            }
        }
        current = next;
    }

    if !current.starts_with(root) {
        return None;
    }
    let final_meta = fs::symlink_metadata(&current).ok()?;
    if final_meta.is_file()
        && final_meta.uid() == expected_uid
        && (final_meta.mode() & 0o022) == 0
        && (final_meta.mode() & 0o111) != 0
    {
        Some(current)
    } else {
        None
    }
}

fn push_components(
    queue: &mut VecDeque<std::ffi::OsString>,
    path: &Path,
    append: bool,
) -> Option<()> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::RootDir => parts.push(std::ffi::OsString::from("/")),
            Component::CurDir => parts.push(std::ffi::OsString::from(".")),
            Component::ParentDir => parts.push(std::ffi::OsString::from("..")),
            Component::Normal(part) => parts.push(part.to_os_string()),
            Component::Prefix(_) => return None,
        }
    }
    // A trailing slash names a directory: keep it as `.` after the last
    // component, so that component must be one, as in the kernel's lookup.
    if std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str()).ends_with(b"/")
        && parts.last().is_some_and(|part| part != "/")
    {
        parts.push(std::ffi::OsString::from("."));
    }
    if append {
        queue.extend(parts);
    } else {
        for part in parts.into_iter().rev() {
            queue.push_front(part);
        }
    }
    Some(())
}

fn compiler_command(bwrap: &Path, sysroot: &Path, scratch: &Path) -> Command {
    let mut command = Command::new(bwrap);
    command
        .env_clear()
        .current_dir(scratch)
        .args([
            "--clearenv",
            "--unshare-all",
            "--unshare-user",
            "--die-with-parent",
            "--disable-userns",
            "--cap-drop",
            "ALL",
            "--ro-bind-try",
            "/usr/lib",
            "/usr/lib",
            "--ro-bind-try",
            "/usr/lib64",
            "/usr/lib64",
            "--ro-bind-try",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--dev-bind",
            "/dev/null",
            "/dev/null",
            "--ro-bind",
        ])
        .arg(sysroot)
        .args(["/toolchain", "--bind"])
        .arg(scratch)
        .args([
            "/work",
            "--chdir",
            "/work",
            "--setenv",
            "TMPDIR",
            "/work",
            "--setenv",
            "LD_LIBRARY_PATH",
            "/toolchain/lib",
            "--",
            "/toolchain/bin/rustc",
            "--sysroot",
            "/toolchain",
            "--edition=2024",
            "--crate-type=cdylib",
            "--target",
            TARGET,
            "-Copt-level=1",
            "-Cpanic=abort",
            "-Clto=off",
            "-Ccodegen-units=1",
            "-Cstrip=symbols",
            "--color=never",
            "-Awarnings",
            "-Dlong_running_const_eval",
            "--remap-path-prefix=/work=.",
            "-o",
            "snippet.wasm",
            "wrapper.rs",
        ]);
    command
}

fn sysroot(scratch: &Path, control: &Control, deadline: Instant) -> Result<PathBuf, RunError> {
    let search = std::env::var_os("PATH").ok_or(RunError::MissingCompiler)?;
    let rustc = std::env::split_paths(&search)
        .filter(|path| path.is_absolute())
        .map(|path| path.join("rustc"))
        .find(|path| path.is_file())
        .ok_or(RunError::MissingCompiler)?;
    let mut probe = Command::new(rustc);
    // The probe receives no source. It can select a rustup toolchain, but
    // compilation uses the actual compiler inside the isolated namespace.
    probe
        .env_clear()
        .current_dir(scratch)
        .args(["--print", "sysroot"]);
    for name in ["HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "CARGO_HOME"] {
        if let Some(value) = std::env::var_os(name) {
            probe.env(name, value);
        }
    }
    // Do not let rustup install a toolchain on demand.
    probe.env("RUSTUP_AUTO_INSTALL", "0");
    let stdout = scratch.join("sysroot");
    probe.stdout(File::create(&stdout)?).stderr(Stdio::null());
    if !run(probe, control, deadline)? {
        return Err(RunError::MissingCompiler);
    }
    let output = String::from_utf8(read_limited(&stdout, MAX_DIAGNOSTIC)?)
        .map_err(|_| RunError::MissingCompiler)?;
    let path = Path::new(output.trim_end_matches('\n'));
    if output.len() as u64 > MAX_DIAGNOSTIC
        || !path.is_absolute()
        || !path.join("bin/rustc").is_file()
    {
        return Err(RunError::MissingCompiler);
    }
    Ok(path.to_owned())
}

fn check(control: &Control, deadline: Instant) -> Result<(), RunError> {
    control.check()?;
    if Instant::now() >= deadline {
        return Err(RunError::CompileTimeout);
    }
    Ok(())
}

fn run(mut command: Command, control: &Control, deadline: Instant) -> Result<bool, RunError> {
    command.stdin(Stdio::null());
    // SAFETY: before exec the closure only calls async-signal-safe syscalls.
    unsafe {
        command.pre_exec(compiler_limits);
    }
    check(control, deadline)?;
    let mut child = Process::start_with_stdio(command)?;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status.success());
        }
        check(control, deadline)?;
        thread::sleep(TICK);
    }
}

fn read_limited(path: &Path, max: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(max + 1).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn read_diagnostic(path: &Path, scratch: &Path) -> io::Result<String> {
    let mut bytes = read_limited(path, MAX_DIAGNOSTIC)?;
    let truncated = bytes.len() as u64 > MAX_DIAGNOSTIC;
    bytes.truncate(MAX_DIAGNOSTIC as usize);
    let mut text = String::from_utf8_lossy(&bytes).replace(scratch.to_string_lossy().as_ref(), ".");
    if truncated {
        text.push_str("\n[compiler diagnostic truncated]");
    }
    Ok(text)
}

fn compiler_limits() -> io::Result<()> {
    for (resource, cap) in [
        (libc::RLIMIT_AS, 3 * 1024 * 1024 * 1024),
        (libc::RLIMIT_FSIZE, 8 * 1024 * 1024),
        (libc::RLIMIT_CPU, 16),
        (libc::RLIMIT_CORE, 0),
    ] {
        let mut current = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: the pointer is valid for writes and the resource is a libc constant.
        if unsafe { libc::getrlimit(resource, &mut current) } == -1 {
            return Err(io::Error::last_os_error());
        }
        let limit = clamp_rlimit(current, cap);
        // SAFETY: the pointer is valid and only this child is affected.
        if unsafe { libc::setrlimit(resource, &limit) } == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

fn clamp_rlimit(current: libc::rlimit, cap: libc::rlim_t) -> libc::rlimit {
    let rlim_max = current.rlim_max.min(cap);
    libc::rlimit {
        rlim_cur: current.rlim_cur.min(rlim_max),
        rlim_max,
    }
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(runs: &Path) -> io::Result<Self> {
        DirBuilder::new().recursive(true).mode(0o700).create(runs)?;
        reap_stale(fs::read_dir(runs)?);
        loop {
            let path = runs.join(format!(
                "{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Relaxed)
            ));
            match DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }
}

fn reap_stale(entries: impl Iterator<Item = io::Result<fs::DirEntry>>) {
    for entry in entries {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let name = entry.file_name();
        let Some((pid, seq)) = name.to_str().and_then(|name| name.split_once('-')) else {
            continue;
        };
        let Ok(pid) = pid.parse::<i32>() else {
            continue;
        };
        if pid <= 0 || seq.parse::<u64>().is_err() {
            continue;
        }
        // SAFETY: signal 0 checks whether the positive PID exists without signalling it.
        if unsafe { libc::kill(pid, 0) } == -1
            && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
        {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests;
