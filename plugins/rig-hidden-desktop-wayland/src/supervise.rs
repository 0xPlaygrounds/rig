//! Isolated desktop session supervision: an allowlisted environment, disposable Firefox
//! profiles, and crash-proof teardown.
//!
//! Each session lives in a freshly created directory named by a random nonce and holds an
//! exclusive `flock` on its `session.lock` for its whole life, so a later sweep removes only
//! sessions whose owner is gone, with no process ids involved. Children start through
//! `rig_tools::process::Process` outside the calling tool's scope, so stopping one call never
//! kills the session, in transient systemd user scopes when available, and a detached pipe-EOF
//! watchdog stops the compositor's process group and scopes if rig dies without closing.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{PipeWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use rig_harness::rig_core::tool::CancelToken;
use rig_harness::rig_tools::process::{Process, Scope, Spawn};

use crate::error::DesktopError;
use crate::sway_ipc;
use crate::wl::{Engine, EngineHandle, PrivateSocket};

const STARTUP_TIMEOUT: Duration = Duration::from_secs(10);
const HELPER_TIMEOUT: Duration = Duration::from_secs(30);
const ENGINE_TIMEOUT: Duration = Duration::from_secs(15);
const LAUNCH_WAIT: Duration = Duration::from_secs(8);
const UNIT_PREFIX: &str = "rig-hd-";

fn failed(why: impl Into<String>) -> DesktopError {
    DesktopError::Failed(why.into())
}

fn cancelled(cancel: &CancelToken) -> Result<(), DesktopError> {
    if cancel.is_cancelled() {
        return Err(DesktopError::Cancelled);
    }
    Ok(())
}

/// Runs `work` in a process scope of its own, so processes it starts are not stopped with the
/// calling tool's scope; the session stops them itself.
fn detached<T>(work: impl FnOnce() -> T) -> T {
    Scope::default().enter(work)
}

/// Builds a strictly allowlisted environment for sway or a child GUI app.
/// Never inherits host Wayland, X11, D-Bus, or desktop session variables.
pub fn build_allowlist_env(
    state_dir: &Path,
    runtime_dir: &Path,
    swaysock: &Path,
    wayland_display: Option<&str>,
    dbus_addr: Option<&str>,
) -> BTreeMap<String, String> {
    let path = std::env::var("PATH").unwrap_or_else(|_| "/usr/local/bin:/usr/bin:/bin".to_owned());
    let home = state_dir.join("home");
    let lossy = |p: &Path| p.to_string_lossy().into_owned();
    let mut env: BTreeMap<String, String> = [
        ("PATH", path),
        ("LANG", "C.UTF-8".to_owned()),
        ("HOME", lossy(&home)),
        ("XDG_RUNTIME_DIR", lossy(runtime_dir)),
        ("XDG_CONFIG_HOME", lossy(&home.join(".config"))),
        ("XDG_CACHE_HOME", lossy(&home.join(".cache"))),
        ("XDG_DATA_HOME", lossy(&home.join(".local/share"))),
        ("SWAYSOCK", lossy(swaysock)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    if let Some(wd) = wayland_display {
        env.insert("WAYLAND_DISPLAY".to_owned(), wd.to_owned());
        for (k, v) in [
            ("GDK_BACKEND", "wayland"),
            ("QT_QPA_PLATFORM", "wayland"),
            ("SDL_VIDEODRIVER", "wayland"),
            ("MOZ_ENABLE_WAYLAND", "1"),
            ("ELECTRON_OZONE_PLATFORM_HINT", "wayland"),
        ] {
            env.insert(k.to_owned(), v.to_owned());
        }
    }
    if let Some(bus) = dbus_addr {
        env.insert("DBUS_SESSION_BUS_ADDRESS".to_owned(), bus.to_owned());
    }
    env
}

/// Returns `true` when `program` refers to Firefox so generic `launch` cannot touch a live profile.
pub fn is_firefox_program(program: &str) -> bool {
    let base = Path::new(program)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(program);
    matches!(
        base,
        "firefox" | "firefox-esr" | "firefox-bin" | "firefox-developer-edition"
    )
}

/// Returns the systemd unit glob covering every scope of one desktop session.
/// Uses a trailing hyphen so `rig-hd-P-1-*` never matches `rig-hd-P-10-*`.
pub fn scope_glob(unit_prefix: &str) -> String {
    format!("{unit_prefix}-*")
}

/// Disk-backed cache root for hidden-desktop sessions (never `/tmp`).
fn cache_root() -> Result<PathBuf, DesktopError> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Ok(PathBuf::from(xdg).join("rig-hidden-desktop"));
    }
    let home =
        std::env::var("HOME").map_err(|_| failed("neither XDG_CACHE_HOME nor HOME is set"))?;
    Ok(PathBuf::from(home).join(".cache/rig-hidden-desktop"))
}

fn create_private_dir(dir: &Path) -> Result<(), DesktopError> {
    fs::create_dir_all(dir)
        .and_then(|()| fs::set_permissions(dir, fs::Permissions::from_mode(0o700)))
        .map_err(|e| failed(format!("cannot create private `{}`: {e}", dir.display())))
}

/// Creates `dir` with mode `0700`, failing when anything already exists there.
fn create_fresh_dir(dir: &Path) -> Result<(), DesktopError> {
    fs::DirBuilder::new()
        .mode(0o700)
        .create(dir)
        .map_err(|e| failed(format!("cannot create fresh `{}`: {e}", dir.display())))
}

/// Opens `path` without following a symlink or blocking on a FIFO, only when it is a regular
/// file.
fn open_regular(path: &Path) -> Option<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW)
        .open(path)
        .ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

/// Whether `name` is a session directory name made by this plugin (`<pid>-<uuid-hex>`), so
/// `sweep_stale` derives the exact unit prefix from the directory whose lock it holds rather
/// than trusting a potentially widened `unit.name` file.
fn is_session_dir_id(name: &str) -> bool {
    name.split_once('-').is_some_and(|(pid, nonce)| {
        !pid.is_empty()
            && pid.bytes().all(|b| b.is_ascii_digit())
            && nonce.len() >= 16
            && nonce.bytes().all(|b| b.is_ascii_hexdigit())
    })
}

/// Makes real directories under `root` owner-writable (`0700`) before removing `root`, so a
/// partial `cp -a` with preserved `0555` subdirs can never strand state on disk.
pub(crate) fn remove_tree_forcing_writable(root: &Path) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(meta) = fs::symlink_metadata(&dir) else {
            continue;
        };
        if !meta.file_type().is_dir() {
            continue;
        }
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_dir()) {
                    stack.push(path);
                }
            }
        }
    }
    let _ = fs::remove_dir_all(root);
}

fn run_helper(program: &str, args: &[&str]) -> bool {
    let mut cmd = Command::new(program);
    cmd.args(args);
    detached(|| Process::start(cmd, Spawn::default()))
        .and_then(|p| p.output(Some(HELPER_TIMEOUT)))
        .is_ok_and(|out| out.status.success())
}

fn stop_scopes(unit_prefix: &str) {
    let _ = run_helper("systemctl", &["--user", "stop", &scope_glob(unit_prefix)]);
}

fn systemd_user_available() -> bool {
    run_helper(
        "systemd-run",
        &["--user", "--scope", "--quiet", "--", "true"],
    )
}

/// Removes every session directory under `root` whose `session.lock` no process holds, after
/// stopping its scopes, holding that lock until the directory is gone. The kernel releases a
/// lock when its owner dies, so a live session is never touched. A directory without a regular
/// `session.lock` is left alone: it is not provably dead. Callers hold `root`'s sweep lock so
/// no session is half-created meanwhile.
pub fn sweep_stale(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for dir in entries.flatten().map(|e| e.path()) {
        if !fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir()) {
            continue;
        }
        let Some(lock) =
            open_regular(&dir.join("session.lock")).filter(|lock| lock.try_lock().is_ok())
        else {
            continue;
        };
        if let Some(dir_id) = dir
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|id| is_session_dir_id(id))
        {
            let expected_unit = format!("{UNIT_PREFIX}{dir_id}");
            let mut unit = String::new();
            if let Some(file) = open_regular(&dir.join("unit.name"))
                && file.take(256).read_to_string(&mut unit).is_ok()
                && unit.trim() == expected_unit
            {
                stop_scopes(&expected_unit);
            }
        }
        remove_tree_forcing_writable(&dir);
        drop(lock);
    }
}

/// The detached shell that stops the compositor's process group and the session's scopes and
/// deletes its state when its pipe closes without the `ok` line a clean close writes.
struct Watchdog {
    pipe: PipeWriter,
    proc: Process,
}

impl Watchdog {
    fn spawn(unit_prefix: &str, state_dir: &Path) -> Result<Self, DesktopError> {
        let (reader, pipe) =
            std::io::pipe().map_err(|e| failed(format!("watchdog pipe failed: {e}")))?;
        // `-` forgets the group once rig has reaped its leader, whose id may then be reused.
        let script = r#"p=; while read -r l; do case "$l" in ok) exit 0;; -) p=;; *) p=$l;; esac; done; [ -n "$p" ] && kill -TERM "-$p" 2>/dev/null; systemctl --user stop "$1" >/dev/null 2>&1; rm -rf -- "$2""#;
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script, "hd-watchdog"])
            .arg(scope_glob(unit_prefix))
            .arg(state_dir)
            .stdin(Stdio::from(reader))
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        // Start inside a detached scope before `release` so a cancelled calling tool cannot
        // stop the watchdog before `release` takes it off rig's ledger.
        let mut proc = detached(|| Process::start_with_stdio(cmd))
            .map_err(|e| failed(format!("failed to spawn teardown watchdog: {e}")))?;
        proc.release();
        Ok(Self { pipe, proc })
    }

    fn disarm(mut self) {
        let _ = writeln!(self.pipe, "ok");
        drop(self.pipe);
        let _ = self.proc.wait_for(Duration::from_secs(1));
    }
}

/// The resources a session holds until [`cleanup`](SessionResources::cleanup) or drop.
struct Live {
    lock: File,
    children: Vec<Process>,
    watchdog: Watchdog,
    watched: Option<u32>,
}

/// A session's state directory, scopes, and processes, released exactly once.
struct SessionResources {
    state_dir: PathBuf,
    swaysock: PathBuf,
    unit_prefix: String,
    use_systemd: bool,
    live: Mutex<Option<Live>>,
}

impl SessionResources {
    /// Sweeps stale sessions and creates, locks, and watches a fresh state directory, all
    /// under the cache root's sweep lock.
    fn create() -> Result<Self, DesktopError> {
        let use_systemd = systemd_user_available();
        let root = cache_root()?;
        create_private_dir(&root)?;
        let sweep = File::create(root.join("sweep.lock"))
            .and_then(|f| f.lock().map(|()| f))
            .map_err(|e| failed(format!("cannot take the sweep lock: {e}")))?;
        sweep_stale(&root);

        // A 64-bit random nonce (16 hex chars, keeping `rt/wayland-0` well under Linux's
        // 108-byte Unix socket `sun_path` limit) so a reused PID never collides with a live
        // session's directory or scopes, plus exclusive create so no directory is ever shared.
        let nonce = uuid::Uuid::new_v4().as_u128() as u64;
        let id = format!("{}-{nonce:016x}", std::process::id());
        let state_dir = root.join(&id);
        let unit_prefix = format!("{UNIT_PREFIX}{id}");
        create_fresh_dir(&state_dir)?;
        let created = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(state_dir.join("session.lock"))
            .and_then(|f| f.try_lock().map(|()| f).map_err(std::io::Error::from))
            .map_err(|e| failed(format!("cannot lock the session: {e}")))
            .and_then(|lock| {
                fs::write(state_dir.join("unit.name"), &unit_prefix)
                    .map_err(|e| failed(format!("cannot write unit.name: {e}")))?;
                Ok((lock, Watchdog::spawn(&unit_prefix, &state_dir)?))
            });
        let (lock, watchdog) = match created {
            Ok(created) => created,
            Err(e) => {
                let _ = fs::remove_dir_all(&state_dir);
                return Err(e);
            }
        };
        drop(sweep);
        Ok(Self {
            swaysock: state_dir.join("rt/sway.sock"),
            state_dir,
            unit_prefix,
            use_systemd,
            live: Mutex::new(Some(Live {
                lock,
                children: Vec::new(),
                watchdog,
                watched: None,
            })),
        })
    }

    fn live(&self) -> MutexGuard<'_, Option<Live>> {
        self.live.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `work` while the session is open, keeping [`cleanup`](Self::cleanup) from removing
    /// the state directory meanwhile. Refuses once the session is closed.
    fn while_open<T>(
        &self,
        work: impl FnOnce() -> Result<T, DesktopError>,
    ) -> Result<T, DesktopError> {
        let live = self.live();
        if live.is_none() {
            return Err(failed("hidden desktop is closed"));
        }
        let out = work();
        drop(live);
        out
    }

    /// Spawns `program` logging to `log`, in scope `<unit_prefix>-<unit>` when systemd is
    /// available, and returns its process id. The process outlives the calling tool's scope
    /// until [`cleanup`](Self::cleanup). Refuses once the session is closed or `cancel` fired.
    fn spawn(
        &self,
        unit: &str,
        env: &BTreeMap<String, String>,
        program: &str,
        args: &[String],
        log: &Path,
        cancel: &CancelToken,
    ) -> Result<u32, DesktopError> {
        let mut live = self.live();
        let live = live
            .as_mut()
            .ok_or_else(|| failed("hidden desktop is closed"))?;
        cancelled(cancel)?;
        let out = File::create(log)
            .map_err(|e| failed(format!("cannot create `{}`: {e}", log.display())))?;
        let err = out
            .try_clone()
            .map_err(|e| failed(format!("cannot clone log fd: {e}")))?;
        let unit = format!("{}-{unit}", self.unit_prefix);
        let proc =
            detached(|| spawn_isolated(self.use_systemd, &unit, env, program, args, out, err))?;
        let pid = proc.id();
        live.children.push(proc);
        Ok(pid)
    }

    /// Tells the watchdog which process group to stop if rig dies.
    fn watch(&self, pgid: u32) {
        if let Some(live) = self.live().as_mut() {
            let _ = writeln!(live.watchdog.pipe, "{pgid}");
            live.watched = Some(pgid);
        }
    }

    /// Takes the exit status of child `pid` once it has exited, and makes the watchdog forget
    /// its group, whose id may be reused once reaped.
    fn exited(&self, pid: u32) -> Option<ExitStatus> {
        let mut live = self.live();
        let live = live.as_mut()?;
        let pos = live.children.iter().position(|c| c.id() == pid)?;
        let status = live.children.get_mut(pos)?.try_wait().ok()??;
        live.children.remove(pos);
        if live.watched == Some(pid) {
            let _ = writeln!(live.watchdog.pipe, "-");
            live.watched = None;
        }
        Some(status)
    }

    fn is_closed(&self) -> bool {
        self.live().is_none()
    }

    /// Stops the compositor, scopes, and children first, so blocked Wayland waits end, then
    /// deletes the state directory and disarms the watchdog. A concurrent caller waits for the
    /// first; each learns whether the state directory is gone.
    fn cleanup(&self) -> Result<(), DesktopError> {
        let mut live = self.live();
        if let Some(Live {
            lock,
            children,
            mut watchdog,
            watched,
        }) = live.take()
        {
            if self.swaysock.exists() {
                let _ = sway_ipc::run_command(&self.swaysock, "exit");
            }
            if self.use_systemd {
                stop_scopes(&self.unit_prefix);
            }
            // Tell the watchdog to forget the compositor PGID *before* reaping children so
            // a crash during child teardown or directory removal can never signal a reused PGID.
            if watched.is_some() {
                let _ = writeln!(watchdog.pipe, "-");
                let _ = watchdog.pipe.flush();
            }
            for mut child in children {
                if !matches!(child.try_wait(), Ok(Some(_))) {
                    let _ = child.stop(Duration::from_millis(200));
                }
            }
            remove_tree_forcing_writable(&self.state_dir);
            watchdog.disarm();
            drop(lock);
        }
        drop(live);
        if self.state_dir.exists() {
            return Err(failed(format!(
                "hidden desktop state `{}` could not be removed",
                self.state_dir.display()
            )));
        }
        Ok(())
    }
}

impl Drop for SessionResources {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

/// Live isolated Wayland desktop session. Closing or dropping it tears everything down.
pub struct DesktopSession {
    // Declared first so it drops first: stopping the compositor unblocks the engine.
    res: SessionResources,
    /// Private `XDG_RUNTIME_DIR` holding Wayland and sway IPC sockets.
    pub runtime_dir: PathBuf,
    /// Compositor's Wayland socket name inside `runtime_dir`.
    pub wayland_display: String,
    dbus_addr: String,
    /// Verified output width in pixels.
    pub width: u32,
    /// Verified output height in pixels.
    pub height: u32,
    engine: EngineHandle,
    app_counter: AtomicU64,
}

impl DesktopSession {
    /// Starts a fresh isolated headless sway desktop and connects the persistent Wayland engine.
    /// Gives up with [`DesktopError::Cancelled`], cleaning up, once `cancel` fires.
    pub fn start(size: [u32; 2], cancel: &CancelToken) -> Result<Self, DesktopError> {
        cancelled(cancel)?;
        let res = SessionResources::create()?;
        let state_dir = &res.state_dir;
        let runtime_dir = state_dir.join("rt");
        create_fresh_dir(&runtime_dir)?;
        create_fresh_dir(&state_dir.join("home"))?;
        let env_file = runtime_dir.join("session.env");
        let env_tmp = runtime_dir.join("session.env.tmp");
        let cfg_file = state_dir.join("sway.cfg");
        let sway_log = state_dir.join("sway.log");

        let [width, height] = size;
        let cfg = format!(
            "output HEADLESS-1 mode {width}x{height} scale 1\n\
             xwayland disable\n\
             default_border none\n\
             focus_follows_mouse no\n\
             mouse_warping none\n\
             workspace_layout tabbed\n\
             exec sh -c 'printf \"WAYLAND_DISPLAY=%s\\nDBUS_SESSION_BUS_ADDRESS=%s\\n\" \"$WAYLAND_DISPLAY\" \"$DBUS_SESSION_BUS_ADDRESS\" > \"$HD_ENV_TMP\" && mv \"$HD_ENV_TMP\" \"$HD_ENV_FILE\"'\n"
        );
        fs::write(&cfg_file, cfg).map_err(|e| failed(format!("cannot write sway config: {e}")))?;

        let mut env = build_allowlist_env(state_dir, &runtime_dir, &res.swaysock, None, None);
        for (k, v) in [
            ("WLR_BACKENDS", "headless"),
            ("WLR_LIBINPUT_NO_DEVICES", "1"),
            ("WLR_RENDERER", "pixman"),
        ] {
            env.insert(k.to_owned(), v.to_owned());
        }
        env.insert(
            "HD_ENV_TMP".to_owned(),
            env_tmp.to_string_lossy().into_owned(),
        );
        env.insert(
            "HD_ENV_FILE".to_owned(),
            env_file.to_string_lossy().into_owned(),
        );

        let args = ["--", "sway", "-c"]
            .map(str::to_owned)
            .into_iter()
            .chain([cfg_file.to_string_lossy().into_owned()])
            .collect::<Vec<_>>();
        let sway = res.spawn(
            "compositor",
            &env,
            "dbus-run-session",
            &args,
            &sway_log,
            cancel,
        )?;
        res.watch(sway);
        let (wayland_display, dbus_addr) =
            wait_for_readiness(&res, sway, &runtime_dir, &env_file, &sway_log, cancel)?;

        let engine =
            EngineHandle::connect(PrivateSocket(runtime_dir.join(&wayland_display)), size)?;
        cancelled(cancel)?;
        if [engine.width, engine.height] != size {
            return Err(failed(format!(
                "compositor output size {}x{} did not match requested {width}x{height}",
                engine.width, engine.height
            )));
        }
        Ok(Self {
            res,
            runtime_dir,
            wayland_display,
            dbus_addr,
            width,
            height,
            engine,
            app_counter: AtomicU64::new(1),
        })
    }

    /// Private disk-backed state directory.
    pub fn state_dir(&self) -> &Path {
        &self.res.state_dir
    }

    /// Explicit path to sway's IPC Unix socket.
    pub fn swaysock(&self) -> &Path {
        &self.res.swaysock
    }

    /// Runs `work` on the Wayland engine, giving up at `deadline` or when `cancel` fires. Work
    /// not yet started when `cancel` fires never runs.
    pub fn engine_until<T: Send + 'static>(
        &self,
        deadline: Instant,
        cancel: &CancelToken,
        work: impl FnOnce(&mut Engine, &CancelToken) -> Result<T, DesktopError> + Send + 'static,
    ) -> Result<T, DesktopError> {
        self.engine.run(deadline, cancel, work)
    }

    /// Runs `work` on the Wayland engine within the default command timeout, as
    /// [`engine_until`](Self::engine_until).
    pub fn engine<T: Send + 'static>(
        &self,
        cancel: &CancelToken,
        work: impl FnOnce(&mut Engine, &CancelToken) -> Result<T, DesktopError> + Send + 'static,
    ) -> Result<T, DesktopError> {
        self.engine_until(Instant::now() + ENGINE_TIMEOUT, cancel, work)
    }

    /// Default deadline for a command of `extra` additional work from now.
    pub fn deadline(extra: Duration) -> Instant {
        Instant::now() + ENGINE_TIMEOUT + extra
    }

    /// Launches a program by exact argv array inside the isolated desktop.
    pub fn launch_argv(
        &self,
        argv: &[String],
        cancel: &CancelToken,
    ) -> Result<String, DesktopError> {
        let Some((program, args)) = argv.split_first() else {
            return Err(DesktopError::InvalidArgs("empty argv".to_owned()));
        };
        if is_firefox_program(program) {
            return Err(DesktopError::InvalidArgs(
                "use `desktop` action `browser` for Firefox so it always runs on an isolated disposable profile"
                    .to_owned(),
            ));
        }
        self.spawn_app(program, args, cancel)
    }

    /// Launches Firefox on a fresh disposable profile or a disposable copy of `copy_profile`.
    pub fn launch_browser(
        &self,
        url: &str,
        copy_profile: Option<&Path>,
        cancel: &CancelToken,
    ) -> Result<String, DesktopError> {
        let idx = self.app_counter.fetch_add(1, Ordering::Relaxed);
        let profile_dir = self.state_dir().join(format!("ff-profile-{idx}"));
        self.res.while_open(|| {
            cancelled(cancel)?;
            match copy_profile {
                Some(src) => prepare_copied_firefox_profile(src, &profile_dir),
                None => create_fresh_dir(&profile_dir)
                    .and_then(|()| write_disposable_firefox_prefs(&profile_dir)),
            }
        })?;
        let args = [
            "--no-remote".to_owned(),
            "--profile".to_owned(),
            profile_dir.to_string_lossy().into_owned(),
            "--width".to_owned(),
            self.width.to_string(),
            "--height".to_owned(),
            self.height.to_string(),
            url.to_owned(),
        ];
        self.spawn_app("firefox", &args, cancel)
    }

    fn spawn_app(
        &self,
        program: &str,
        args: &[String],
        cancel: &CancelToken,
    ) -> Result<String, DesktopError> {
        let window_ids = || -> Vec<i64> {
            sway_ipc::get_windows(self.swaysock())
                .unwrap_or_default()
                .into_iter()
                .map(|w| w.id)
                .collect()
        };
        let before = window_ids();
        let n = self.app_counter.fetch_add(1, Ordering::Relaxed);
        let log_path = self.state_dir().join(format!("app-{n}.log"));
        let env = build_allowlist_env(
            self.state_dir(),
            &self.runtime_dir,
            self.swaysock(),
            Some(&self.wayland_display),
            Some(&self.dbus_addr),
        );
        let pid = self
            .res
            .spawn(&format!("app-{n}"), &env, program, args, &log_path, cancel)?;

        let deadline = Instant::now() + LAUNCH_WAIT;
        while Instant::now() < deadline {
            cancelled(cancel)?;
            if self.res.is_closed() {
                return Err(failed("hidden desktop was closed during launch"));
            }
            if let Some(status) = self.res.exited(pid) {
                if !status.success() {
                    let tail = read_log_tail(&log_path, 800);
                    return Err(failed(format!(
                        "`{program}` exited early ({status}). Log:\n{tail}"
                    )));
                }
                break;
            }
            if window_ids().iter().any(|id| !before.contains(id)) {
                std::thread::sleep(Duration::from_millis(250));
                return Ok(format!("launched `{program}` (window appeared)"));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        Ok(format!(
            "launched `{program}` (no new window detected within 8s; check screenshot or log `{}`)",
            log_path.display()
        ))
    }

    /// Idempotent teardown that returns only once cleanup finished, failing when the state
    /// directory remains.
    pub fn close(&self) -> Result<(), DesktopError> {
        let res = self.res.cleanup();
        self.engine.shutdown();
        res
    }
}

fn remove_any(path: &Path) -> Result<(), DesktopError> {
    let removed = match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    };
    removed.map_err(|e| {
        failed(format!(
            "cannot remove `{}` from copied profile: {e}",
            path.display()
        ))
    })
}

/// Prepares a disposable reflink copy of a Firefox profile directory, resolving any symlink
/// on the source root, then making the copy owner-writable, removing every symlink inside it,
/// and refusing it when it holds a FIFO, socket, or device, before writing prefs. Fails
/// closed on any error listing or inspecting the copy, removing it.
pub fn prepare_copied_firefox_profile(src: &Path, dst: &Path) -> Result<(), DesktopError> {
    let real_src = fs::canonicalize(src).map_err(|e| {
        DesktopError::InvalidArgs(format!(
            "cannot resolve `copy_profile` `{}`: {e}",
            src.display()
        ))
    })?;
    if !real_src.is_dir() {
        return Err(DesktopError::InvalidArgs(format!(
            "`copy_profile` `{}` is not an existing directory",
            src.display()
        )));
    }
    let mut cmd = Command::new("cp");
    cmd.args(["-a", "--reflink=auto"]).arg(&real_src).arg(dst);
    let copied = Process::start(cmd, Spawn::default())
        .and_then(|p| p.output(Some(Duration::from_secs(60))))
        .map_err(|e| failed(format!("failed to copy Firefox profile: {e}")))
        .and_then(|out| {
            if out.status.success() {
                Ok(())
            } else {
                Err(failed(format!(
                    "`cp -a --reflink=auto` failed with {}",
                    out.status
                )))
            }
        });
    if let Err(err) = copied {
        remove_tree_forcing_writable(dst);
        return Err(err);
    }
    let is_real_dir = fs::symlink_metadata(dst).is_ok_and(|m| m.is_dir());
    if !is_real_dir {
        let _ = fs::remove_file(dst);
        return Err(failed(
            "copied Firefox profile destination is not a real directory",
        ));
    }
    let prepared = sanitize_copied_profile(dst).and_then(|()| {
        for entry in fs::read_dir(dst).map_err(|e| copy_io("list", dst, e))? {
            let entry = entry.map_err(|e| copy_io("list", dst, e))?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if matches!(name.as_ref(), "lock" | ".parentlock" | "cache2")
                || name.starts_with("sessionstore")
            {
                remove_any(&entry.path())?;
            }
        }
        write_disposable_firefox_prefs(dst)
    });
    if prepared.is_err() {
        remove_tree_forcing_writable(dst);
    }
    prepared
}

fn copy_io(what: &str, path: &Path, e: std::io::Error) -> DesktopError {
    failed(format!(
        "cannot {what} `{}` in copied profile: {e}",
        path.display()
    ))
}

/// Makes every directory under `root` owner-only `rwx` and every file owner-writable, removes
/// every symlink, and refuses special files after walking the whole tree, so the copy can be
/// deleted however it ends.
fn sanitize_copied_profile(root: &Path) -> Result<(), DesktopError> {
    let mut special = None;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))
            .map_err(|e| copy_io("chmod", &dir, e))?;
        for entry in fs::read_dir(&dir).map_err(|e| copy_io("list", &dir, e))? {
            let path = entry.map_err(|e| copy_io("list", &dir, e))?.path();
            let meta = fs::symlink_metadata(&path).map_err(|e| copy_io("inspect", &path, e))?;
            let kind = meta.file_type();
            if kind.is_symlink() {
                fs::remove_file(&path).map_err(|e| copy_io("remove symlink", &path, e))?;
            } else if kind.is_dir() {
                stack.push(path);
            } else if kind.is_file() {
                let mode = meta.permissions().mode() | 0o600;
                fs::set_permissions(&path, fs::Permissions::from_mode(mode))
                    .map_err(|e| copy_io("chmod", &path, e))?;
            } else {
                special.get_or_insert(path);
            }
        }
    }
    match special {
        Some(path) => Err(DesktopError::InvalidArgs(format!(
            "`copy_profile` holds `{}`, a FIFO, socket, or device; refusing to use it",
            path.display()
        ))),
        None => Ok(()),
    }
}

fn write_disposable_firefox_prefs(profile_dir: &Path) -> Result<(), DesktopError> {
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(profile_dir.join("user.js"))
        .map_err(|e| failed(format!("cannot write disposable Firefox user.js: {e}")))?;
    writeln!(
        file,
        "\n// Added by rig-hidden-desktop-wayland (disposable profile)\n\
         user_pref(\"identity.fxaccounts.enabled\", false);\n\
         user_pref(\"services.sync.enabled\", false);\n\
         user_pref(\"browser.shell.checkDefaultBrowser\", false);\n\
         user_pref(\"browser.sessionstore.resume_from_crash\", false);\n"
    )
    .map_err(|e| failed(format!("cannot write user.js prefs: {e}")))
}

fn spawn_isolated(
    use_systemd: bool,
    unit: &str,
    env: &BTreeMap<String, String>,
    program: &str,
    args: &[String],
    stdout: File,
    stderr: File,
) -> Result<Process, DesktopError> {
    let mut cmd = if use_systemd {
        let mut c = Command::new("systemd-run");
        c.args([
            "--user",
            "--scope",
            "--quiet",
            &format!("--unit={unit}"),
            "--",
        ])
        .args(["env", "-i"])
        .args(env.iter().map(|(k, v)| format!("{k}={v}")))
        .arg(program);
        c
    } else {
        let mut c = Command::new(program);
        c.env_clear().envs(env);
        c
    };
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr);
    Process::start_with_stdio(cmd).map_err(|e| failed(format!("failed to spawn `{program}`: {e}")))
}

fn wait_for_readiness(
    res: &SessionResources,
    sway: u32,
    runtime_dir: &Path,
    env_file: &Path,
    sway_log: &Path,
    cancel: &CancelToken,
) -> Result<(String, String), DesktopError> {
    let deadline = Instant::now() + STARTUP_TIMEOUT;
    while Instant::now() < deadline {
        cancelled(cancel)?;
        if let Some(status) = res.exited(sway) {
            let tail = read_log_tail(sway_log, 1200);
            return Err(failed(format!(
                "headless sway exited early ({status}). Log:\n{tail}"
            )));
        }
        if let Ok(text) = fs::read_to_string(env_file) {
            let value = |key: &str| {
                text.lines()
                    .find_map(|line| line.strip_prefix(key))
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(str::to_owned)
            };
            if let (Some(wd), Some(dbus)) = (
                value("WAYLAND_DISPLAY="),
                value("DBUS_SESSION_BUS_ADDRESS="),
            ) && runtime_dir.join(&wd).exists()
                && sway_ipc::ping_version(&res.swaysock).is_ok()
            {
                return Ok((wd, dbus));
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let tail = read_log_tail(sway_log, 1200);
    Err(failed(format!(
        "timed out waiting for headless sway to start. Log:\n{tail}"
    )))
}

/// The last `max_bytes` of the log at `path`, reading no more than that.
pub(crate) fn read_log_tail(path: &Path, max_bytes: u64) -> String {
    let mut tail = Vec::new();
    let read = File::open(path).and_then(|mut file| {
        let len = file.metadata()?.len();
        file.seek(SeekFrom::Start(len.saturating_sub(max_bytes)))?;
        file.take(max_bytes).read_to_end(&mut tail)
    });
    if read.is_err() {
        return "(no log)".to_owned();
    }
    String::from_utf8_lossy(&tail).into_owned()
}
