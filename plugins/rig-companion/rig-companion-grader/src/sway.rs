//! Private isolated headless Sway session supervisor for automated Wayland grading.
//!
//! Never inherits the user's live WAYLAND_DISPLAY, DISPLAY, HYPRLAND_INSTANCE_SIGNATURE,
//! SWAYSOCK, or DBUS_SESSION_BUS_ADDRESS.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const OUTPUT_W: u32 = 1512;
pub const OUTPUT_H: u32 = 982;

pub struct HeadlessSway {
    pub root: PathBuf,
    pub runtime_dir: PathBuf,
    pub wayland_display: String,
    pub wayland_socket: PathBuf,
    pub sway_sock: PathBuf,
    child: Child,
    pgid: i32,
}

impl HeadlessSway {
    /// Starts one, again if it crashed before it was up: that says nothing of what is tested.
    pub fn start(tag: &str) -> Result<Self, String> {
        let mut tried = Self::start_once(tag);
        for _ in 0..2 {
            if !tried.as_ref().is_err_and(|why| why.contains("exited early")) {
                break;
            }
            tried = Self::start_once(tag);
        }
        tried
    }

    fn start_once(tag: &str) -> Result<Self, String> {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        // Disk-backed private dir under ~/.cache/rig-companion-grader (avoid RAM-backed /tmp).
        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".cache/rig-companion-grader");
        fs::create_dir_all(&base).map_err(|e| format!("create cache base: {e}"))?;
        let root = base.join(format!("{tag}-{pid}-{nanos}"));
        let home = root.join("home");
        let runtime_dir = root.join("rt");
        let cfg_dir = home.join(".config");
        fs::create_dir_all(&cfg_dir).map_err(|e| format!("mkdir home: {e}"))?;
        fs::create_dir_all(&runtime_dir).map_err(|e| format!("mkdir rt: {e}"))?;
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("chmod root: {e}"))?;
        fs::set_permissions(&runtime_dir, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("chmod rt: {e}"))?;

        let sway_sock = runtime_dir.join("sway.sock");
        let ready_file = runtime_dir.join("ready.env");
        let cfg_path = root.join("sway.cfg");
        let cfg = format!(
            "output HEADLESS-1 resolution {OUTPUT_W}x{OUTPUT_H} scale 1\n\
             xwayland disable\n\
             default_border none\n\
             focus_follows_mouse no\n\
             mouse_warping none\n\
             exec sh -c 'printf \"%s\\n\" \"$WAYLAND_DISPLAY\" > \"{}.tmp\" && mv \"{}.tmp\" \"{}\"'\n",
            ready_file.display(),
            ready_file.display(),
            ready_file.display()
        );
        fs::write(&cfg_path, cfg).map_err(|e| format!("write sway.cfg: {e}"))?;

        let mut cmd = Command::new("sway");
        cmd.arg("-c").arg(&cfg_path);
        cmd.env_clear();
        cmd.env("HOME", &home);
        cmd.env("XDG_RUNTIME_DIR", &runtime_dir);
        cmd.env("XDG_CONFIG_HOME", &cfg_dir);
        cmd.env("XDG_CACHE_HOME", home.join(".cache"));
        cmd.env("XDG_DATA_HOME", home.join(".local/share"));
        cmd.env("SWAYSOCK", &sway_sock);
        cmd.env("WLR_BACKENDS", "headless");
        cmd.env("WLR_HEADLESS_OUTPUTS", "1");
        cmd.env("WLR_LIBINPUT_NO_DEVICES", "1");
        cmd.env("WLR_RENDERER", "pixman");
        cmd.env("PATH", "/usr/local/bin:/usr/bin:/bin");
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::null());
        let log = fs::File::create(root.join("sway.log")).map_err(|e| format!("sway.log: {e}"))?;
        cmd.stderr(Stdio::from(log));
        // SAFETY: setsid() is async-signal-safe in pre_exec.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = cmd.spawn().map_err(|e| format!("spawn sway: {e}"))?;
        let pgid = child.id() as i32;

        let deadline = Instant::now() + Duration::from_secs(8);
        let wayland_display = loop {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!("headless sway exited early: {status}"));
            }
            if let Ok(text) = fs::read_to_string(&ready_file) {
                let d = text.trim().to_owned();
                if !d.is_empty() && runtime_dir.join(&d).exists() {
                    break d;
                }
            }
            if Instant::now() >= deadline {
                let _ = unsafe { libc::kill(-pgid, libc::SIGKILL) };
                let _ = child.wait();
                return Err("timed out waiting for headless sway readiness".into());
            }
            std::thread::sleep(Duration::from_millis(25));
        };

        let wayland_socket = runtime_dir.join(&wayland_display);
        // Verify socket is genuinely connectable in our private runtime dir.
        let _ = UnixStream::connect(&wayland_socket)
            .map_err(|e| format!("connect private wayland socket: {e}"))?;

        Ok(Self {
            root,
            runtime_dir,
            wayland_display,
            wayland_socket,
            sway_sock,
            child,
            pgid,
        })
    }

    /// Build a strictly isolated child environment pointing ONLY at this headless Sway.
    pub fn apply_env(&self, cmd: &mut Command) {
        cmd.env_clear();
        cmd.env("HOME", self.root.join("home"));
        cmd.env("XDG_RUNTIME_DIR", &self.runtime_dir);
        cmd.env("WAYLAND_DISPLAY", &self.wayland_display);
        cmd.env("PATH", "/usr/local/bin:/usr/bin:/bin");
        cmd.env("WLR_RENDERER", "pixman");
        // Allow software Vulkan/llvmpipe or EGL inside headless Sway for Bevy candidates.
        cmd.env("WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER", "1");
    }

    pub fn runtime_socket(&self, name: &str) -> PathBuf {
        self.runtime_dir.join(name)
    }

    pub fn dir(&self) -> &Path {
        &self.root
    }
}

impl Drop for HeadlessSway {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::kill(-self.pgid, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_millis(400);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        unsafe {
            let _ = libc::kill(-self.pgid, libc::SIGKILL);
        }
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.root);
    }
}
