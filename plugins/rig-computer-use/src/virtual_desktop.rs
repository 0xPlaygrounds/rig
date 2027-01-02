//! One virtual desktop: sway without a screen, and the thread that owns it.
//!
//! The compositor and all that runs on it live in a PID namespace. The kernel ends every process
//! in it with its first one, and that one ends with the thread that started it, so nothing is
//! left however Rig ends.

use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread;
use std::time::Duration;

use rig_harness::rig_tools::process::{Group, Process, Spawn};

use crate::desk::{Desk, Place};
use crate::screen::{START, Screen, first, folder, follow, make, text};
use crate::system::{Eye, Host};

/// The desktop's width and height.
pub const SIZE: [u32; 2] = [1280, 800];
/// The shortest time between two pictures.
const FRAME: Duration = Duration::from_millis(33);
/// What of the environment the programs on the desktop see. The rest may hold keys.
const ENV: [&str; 9] = [
    "PATH",
    "LANG",
    "LC_ALL",
    "USER",
    "LOGNAME",
    "SHELL",
    "TZ",
    "XDG_DATA_DIRS",
    "XDG_CONFIG_DIRS",
];

/// What draws a desktop and what is on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    /// The graphics card.
    Gpu,
    /// The processor, which every machine can.
    Cpu,
}

pub struct Desktop {
    desk: Desk,
    group: Group,
    /// What draws it.
    pub drawn: Drawn,
}

impl Desktop {
    /// Starts one, drawn by the graphics card, or by the processor where that does not work. `wake`
    /// is called for each new picture.
    pub fn start(wake: impl Fn() + Send + 'static) -> Result<Self, String> {
        Self::start_on(&[Drawn::Gpu, Drawn::Cpu], wake)
    }

    /// Starts one drawn by the first of `choices` that shows a picture.
    pub fn start_on(
        choices: &'static [Drawn],
        wake: impl Fn() + Send + 'static,
    ) -> Result<Self, String> {
        let dir = folder("virtual-desktop");
        let screen = Arc::new(Screen::default());
        let (ready, started) = channel();
        let (theirs, shared) = (dir.clone(), Arc::downgrade(&screen));
        // The desktop ends with the thread that starts it, so this one stays until then.
        thread::Builder::new()
            .name("virtual-desktop".to_owned())
            .spawn(move || {
                let mut why = String::new();
                for drawn in choices {
                    match begin(&theirs, *drawn) {
                        Ok((process, host, eye, first)) => {
                            if let Some(screen) = shared.upgrade() {
                                screen.show(first, SIZE);
                            }
                            ready.send(Ok((process.group(), host, *drawn))).ok();
                            follow(&shared, eye, FRAME, wake);
                            drop(process);
                            break;
                        }
                        Err(failed) => why = failed,
                    }
                }
                fs::remove_dir_all(&theirs).ok();
                ready.send(Err(why)).ok();
            })
            .map_err(text)?;
        let (group, host, drawn) = started
            .recv_timeout(START * 3)
            .map_err(|_| "the desktop did not start in time".to_owned())??;
        let desk = Desk::new(host, dir, screen, None);
        let desk = desk.inspect_err(|_| group.kill())?;
        Ok(Self { desk, group, drawn })
    }

    fn sway(&self, args: &[&str]) -> Result<String, String> {
        let mut command = Command::new("swaymsg");
        command
            .arg("-s")
            .arg(self.desk.dir.join("sway.sock"))
            .args(args);
        let output = Process::start(command, Spawn::default())
            .and_then(|swaymsg| swaymsg.output(Some(Duration::from_secs(5))))
            .map_err(|why| format!("swaymsg: {why}"))?;
        let said = String::from_utf8_lossy(&output.stdout).into_owned();
        if output.status.success() {
            Ok(said)
        } else {
            let why = String::from_utf8_lossy(&output.stderr);
            Err(format!("sway refused: {} {}", said.trim(), why.trim()))
        }
    }
}

impl Place for Desktop {
    fn tool_name(&self) -> &'static str {
        crate::VIRTUAL_DESKTOP_TOOL
    }

    fn desk(&self) -> &Desk {
        &self.desk
    }

    fn start(
        &self,
        argv: &[String],
        log: PathBuf,
    ) -> Result<Box<dyn FnMut() -> Result<Option<Result<(), String>>, String>>, String> {
        let (script, ended) = (log.with_extension("sh"), log.with_extension("ended"));
        let words: Vec<String> = argv.iter().map(|word| quote(word)).collect();
        let line = format!(
            "{} >'{}' 2>&1\necho $? >'{2}.new' && mv '{2}.new' '{2}'\n",
            words.join(" "),
            log.display(),
            ended.display()
        );
        fs::write(&script, line).map_err(text)?;
        // sway starts it, so it is in the desktop's process space.
        self.sway(&["exec", "sh", &script.to_string_lossy()])?;
        Ok(Box::new(move || {
            let status = fs::read_to_string(&ended).ok();
            Ok(status.map(|status| match status.trim() {
                "0" => Ok(()),
                status => Err(format!("status {status}")),
            }))
        }))
    }
}

impl Drop for Desktop {
    fn drop(&mut self) {
        // Its thread sees the connection close, reaps it and removes the folder.
        self.group.kill();
    }
}

/// `word` as a shell reads it back.
pub fn quote(word: &str) -> String {
    format!("'{}'", word.replace('\'', r"'\''"))
}

/// The command that runs the compositor.
fn compositor(dir: &Path, drawn: Drawn) -> Result<Command, String> {
    let [width, height] = SIZE;
    let config = dir.join("sway.cfg");
    let ready = dir.join("ready");
    fs::write(
        &config,
        format!(
            "output HEADLESS-1 mode {width}x{height}\n\
             output HEADLESS-1 bg #20304a solid_color\n\
             workspace_layout tabbed\n\
             focus_follows_mouse no\n\
             xwayland disable\n\
             exec sh -c 'echo \"$WAYLAND_DISPLAY\" >{0}.new && mv {0}.new {0}'\n",
            ready.display()
        ),
    )
    .map_err(text)?;
    let home = dir.join("home");
    fs::create_dir(&home).map_err(text)?;
    let log = File::create(dir.join("sway.log")).map_err(text)?;
    let mut command = Command::new("setpriv");
    command
        .args(["--pdeathsig", "KILL"])
        .args([
            "unshare",
            "--user",
            "--map-current-user",
            "--pid",
            "--mount-proc",
        ])
        .args(["--fork", "--kill-child"])
        .args(["dbus-run-session", "--", "sway", "--unsupported-gpu", "-c"])
        .arg(&config)
        .env_clear()
        .envs(
            ENV.iter()
                .filter_map(|key| Some((*key, std::env::var_os(key)?))),
        )
        // Of their own, so programs neither use nor disturb the person's running ones.
        .env("HOME", &home)
        .env("XDG_RUNTIME_DIR", dir)
        .env("SWAYSOCK", dir.join("sway.sock"))
        .env("WLR_BACKENDS", "headless")
        .env("WLR_LIBINPUT_NO_DEVICES", "1")
        .env("XDG_SESSION_TYPE", "wayland")
        .env("XDG_CURRENT_DESKTOP", "sway")
        .env("MOZ_ENABLE_WAYLAND", "1")
        .env("GDK_BACKEND", "wayland")
        .env("QT_QPA_PLATFORM", "wayland")
        .env("ELECTRON_OZONE_PLATFORM_HINT", "wayland")
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(text)?)
        .stderr(log);
    match drawn {
        // Refused by itself where only software would stand in for a graphics card.
        Drawn::Gpu => command.env("WLR_RENDERER", "gles2"),
        // Programs cannot show what a graphics card drew on a desktop the processor draws.
        Drawn::Cpu => command
            .env("WLR_RENDERER", "pixman")
            .env("VK_LOADER_DRIVERS_SELECT", "*lvp*"),
    };
    Ok(command)
}

/// Starts the compositor in `dir`, emptied first, and waits for its first picture: only then is it
/// known to work.
fn begin(dir: &Path, drawn: Drawn) -> Result<(Process, Host, Eye, Vec<u8>), String> {
    make(dir)?;
    let started = Process::start_with_stdio(compositor(dir, drawn)?);
    let mut process = started.map_err(|why| match why.kind() {
        ErrorKind::NotFound => "`setpriv` is not installed (util-linux)".to_owned(),
        _ => why.to_string(),
    })?;
    // One that hangs is ended, which ends every wait for it here. Returning drops `_begun`.
    let (_begun, begins) = channel::<()>();
    let group = process.group();
    let watchdog = move || {
        if begins.recv_timeout(START) == Err(RecvTimeoutError::Timeout) {
            group.kill();
        }
    };
    thread::Builder::new().spawn(watchdog).map_err(text)?;
    let failed = |why: String| {
        let log = fs::read_to_string(dir.join("sway.log")).unwrap_or_default();
        let last: Vec<&str> = log.lines().rev().take(5).collect();
        let last: Vec<&str> = last.into_iter().rev().collect();
        format!(
            "the desktop did not start ({why}); it needs sway, dbus-run-session and unprivileged \
             user namespaces:\n{}",
            last.join("\n")
        )
    };
    let display = loop {
        if let Ok(display) = fs::read_to_string(dir.join("ready")) {
            break display.trim().to_owned();
        }
        if let Some(status) = process.try_wait().map_err(text)? {
            return Err(failed(status.to_string()));
        }
        thread::sleep(Duration::from_millis(5));
    };
    let socket = dir.join(display);
    let host = Host::at(&socket);
    let mut eye = host.eye(dir, 0).map_err(failed)?;
    let (first, size) = first(&mut eye).map_err(failed)?;
    if size != SIZE {
        return Err(failed(format!("its picture is {size:?}")));
    }
    Ok((process, host, eye, first))
}
