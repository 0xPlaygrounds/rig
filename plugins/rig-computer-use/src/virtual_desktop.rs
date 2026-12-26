//! One virtual desktop: sway without a screen, and the thread that owns it.
//!
//! The compositor and all that runs on it live in a PID namespace. The kernel ends every process
//! in it with its first one, and that one ends with the thread that started it, so nothing is
//! left however Rig ends.

use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rig_harness::rig_tools::process::{Group, Process, Spawn};
use serde_json::Value;

use crate::act::{Place, Window};
use crate::input::Input;
use crate::screen::{START, Screen, first, folder, make, text};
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
    dir: PathBuf,
    group: Group,
    screen: Arc<Screen>,
    /// The mouse and the keyboard, plugged in as long as the desktop runs.
    input: Mutex<Input>,
    /// The compositor's socket.
    #[cfg(test)]
    pub socket: PathBuf,
    programs: AtomicU32,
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
        let (theirs, shared) = (dir.clone(), screen.clone());
        // The desktop ends with the thread that starts it, so this one stays until then.
        thread::Builder::new()
            .name("virtual-desktop".to_owned())
            .spawn(move || {
                let mut why = String::new();
                for drawn in choices {
                    match begin(&theirs, *drawn) {
                        Ok((process, socket, eye, first)) => {
                            shared.show(first, SIZE);
                            ready.send(Ok((process.group(), socket, *drawn))).ok();
                            why = shared.follow(eye, FRAME, || {
                                wake();
                                true
                            });
                            break;
                        }
                        Err(failed) => why = failed,
                    }
                }
                fs::remove_dir_all(&theirs).ok();
                ready.send(Err(why.clone())).ok();
                shared.end(why);
            })
            .map_err(text)?;
        let (group, socket, drawn) = started
            .recv_timeout(START * 3)
            .map_err(|_| "the desktop did not start in time".to_owned())??;
        let hands = Host::at(&socket).hands(&dir);
        let hands = hands.inspect_err(|_| group.kill())?;
        Ok(Self {
            dir,
            group,
            screen,
            input: Mutex::new(Input::new(hands, SIZE, None)),
            #[cfg(test)]
            socket,
            programs: AtomicU32::new(0),
            drawn,
        })
    }

    pub fn sway(&self, args: &[&str]) -> Result<String, String> {
        let mut command = Command::new("swaymsg");
        command.arg("-s").arg(self.dir.join("sway.sock")).args(args);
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

    #[cfg(test)]
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

impl Place for Desktop {
    fn screen(&self) -> &Screen {
        &self.screen
    }

    fn input(&self) -> &Mutex<Input> {
        &self.input
    }

    /// Starts `argv` on the desktop, and returns once there is a new window. Without one, says so once
    /// the program ended or `limit` passed.
    fn open(&self, argv: &[String], limit: Duration) -> Result<Option<String>, String> {
        let number = self.programs.fetch_add(1, Ordering::Relaxed);
        let script = self.dir.join(format!("program-{number}"));
        let log = self.dir.join(format!("program-{number}.log"));
        let words: Vec<String> = argv.iter().map(|word| quote(word)).collect();
        let ended = self.dir.join(format!("program-{number}.ended"));
        let line = format!(
            "{} >'{}' 2>&1\necho $? >'{2}.new' && mv '{2}.new' '{2}'\n",
            words.join(" "),
            log.display(),
            ended.display()
        );
        fs::write(&script, line).map_err(text)?;
        let before = self.windows()?.len();
        // sway starts it, so it is in the desktop's process space.
        self.sway(&["exec", "sh", &script.to_string_lossy()])?;
        let since = Instant::now();
        let has_window = || Ok::<_, String>(self.windows()?.len() > before);
        let mut status = None;
        while since.elapsed() < limit && status.is_none() {
            // Read before the windows are counted, so one it opened before it ended counts.
            status = fs::read_to_string(&ended).ok();
            if has_window()? {
                return Ok(None);
            }
            thread::sleep(Duration::from_millis(50));
        }
        let mut said = String::new();
        if let Ok(log) = File::open(&log) {
            log.take(4_000).read_to_string(&mut said).ok();
        }
        let said = match said.trim() {
            "" => String::new(),
            said => format!(". It said: {said}"),
        };
        Ok(Some(match status.as_deref().map(str::trim) {
            // As a browser does that gives the address to one already open.
            Some("0") => {
                format!("it ended well without a window of its own, so look at the open ones{said}")
            }
            Some(status) => format!("it failed with status {status}{said}"),
            None => format!(
                "it runs, but opened no window in {} s{said}",
                limit.as_secs()
            ),
        }))
    }

    /// The open windows, in the order they are in sway's tree.
    fn windows(&self) -> Result<Vec<Window>, String> {
        let tree = self.sway(&["-t", "get_tree", "-r"])?;
        let tree: Value = serde_json::from_str(&tree).map_err(text)?;
        let mut found = Vec::new();
        list(&tree, &mut found);
        Ok(found)
    }

    /// Brings a window to the front.
    fn focus(&self, id: u64) -> Result<(), String> {
        self.sway(&[&format!("[con_id={id}]"), "focus"]).map(drop)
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

pub fn list(node: &Value, found: &mut Vec<Window>) {
    let text = |key: &str| {
        node.get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    if node.get("pid").is_some()
        && let Some(id) = node.get("id").and_then(Value::as_u64)
    {
        found.push(Window {
            id,
            app: text("app_id"),
            title: text("name"),
            focused: node.get("focused").and_then(Value::as_bool) == Some(true),
        });
    }
    for key in ["nodes", "floating_nodes"] {
        let children = node.get(key).and_then(Value::as_array);
        children
            .into_iter()
            .flatten()
            .for_each(|child| list(child, found));
    }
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
fn begin(dir: &Path, drawn: Drawn) -> Result<(Process, PathBuf, Eye, Vec<u8>), String> {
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
    let mut eye = Host::at(&socket).eye(dir).map_err(failed)?;
    let (first, size) = first(&mut eye).map_err(failed)?;
    if size != SIZE {
        return Err(failed(format!("its picture is {size:?}")));
    }
    Ok((process, socket, eye, first))
}
