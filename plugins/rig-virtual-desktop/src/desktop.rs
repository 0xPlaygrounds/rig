//! One virtual desktop: sway without a screen, and the thread that owns it.
//!
//! The compositor and all that runs on it live in a PID namespace. The kernel ends every process
//! in it with its first one, and that one ends with the thread that started it, so nothing is
//! left however Rig ends.

use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::os::fd::AsFd;
use std::os::unix::fs::{DirBuilderExt, FileExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use rig_harness::rig_tools::process::{Group, Process, Spawn};
use serde_json::Value;
use wayland_client::globals::{GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::{
    wl_buffer::WlBuffer, wl_output::WlOutput, wl_registry::WlRegistry, wl_shm, wl_shm::WlShm,
    wl_shm_pool::WlShmPool,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1::{Event as FrameEvent, Flags, ZwlrScreencopyFrameV1},
    zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
};

use crate::input::Input;

/// The desktop's width and height.
pub const SIZE: [u32; 2] = [1280, 800];
const START: Duration = Duration::from_secs(10);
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

pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn text(why: impl std::fmt::Display) -> String {
    why.to_string()
}

/// The screen at one moment.
#[derive(Clone, Default)]
pub struct Picture {
    /// Blue, green, red and opaque alpha, a byte each.
    pub pixels: Arc<Vec<u8>>,
    /// Which one it is: 0 before the first.
    pub count: u64,
    at: Option<Instant>,
}

/// What draws a desktop and what is on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    /// The graphics card.
    Gpu,
    /// The processor, which every machine can.
    Cpu,
}

/// What the thread that follows the screen shares.
#[derive(Default)]
struct Screen {
    picture: Mutex<(Picture, Option<String>)>,
    changed: Condvar,
}

impl Screen {
    fn show(&self, pixels: Vec<u8>) {
        let mut state = lock(&self.picture);
        state.0 = Picture {
            pixels: Arc::new(pixels),
            count: state.0.count + 1,
            at: Some(Instant::now()),
        };
        drop(state);
        self.changed.notify_all();
    }
}

pub struct Desktop {
    dir: PathBuf,
    group: Group,
    screen: Arc<Screen>,
    /// The mouse and the keyboard, plugged in as long as the desktop runs.
    pub input: Mutex<Input>,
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
        static NUMBER: AtomicU32 = AtomicU32::new(0);
        let runtime = std::env::var_os("XDG_RUNTIME_DIR");
        let runtime = runtime.map_or_else(std::env::temp_dir, PathBuf::from);
        clear_left(&runtime);
        let number = NUMBER.fetch_add(1, Ordering::Relaxed);
        let dir = runtime.join(format!("{PREFIX}{}-{number}", std::process::id()));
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
                            shared.show(first);
                            ready.send(Ok((process.group(), socket, *drawn))).ok();
                            why = watch(eye, &shared, &wake);
                            break;
                        }
                        Err(failed) => why = failed,
                    }
                }
                fs::remove_dir_all(&theirs).ok();
                ready.send(Err(why.clone())).ok();
                lock(&shared.picture).1 = Some(why);
                shared.changed.notify_all();
            })
            .map_err(text)?;
        let (group, socket, drawn) = started
            .recv_timeout(START * 3)
            .map_err(|_| "the desktop did not start in time".to_owned())??;
        let input = Input::connect(&socket, &dir).inspect_err(|_| group.kill())?;
        Ok(Self {
            dir,
            group,
            screen,
            input: Mutex::new(input),
            programs: AtomicU32::new(0),
            drawn,
        })
    }

    /// The newest picture, or why there are no more.
    pub fn picture(&self) -> Result<Picture, String> {
        let state = lock(&self.screen.picture);
        match &state.1 {
            None => Ok(state.0.clone()),
            Some(why) => Err(format!("the desktop is gone: {why}")),
        }
    }

    /// The picture once the screen answered what was just done, begun after picture `since`: it changed,
    /// then held still for a moment, counted from now, since letting go of a key may change it too. What never holds still, such as a video, is not waited for long.
    pub fn settled(&self, since: u64) -> Result<Picture, String> {
        const ANSWER: Duration = Duration::from_millis(800);
        const STILL: Duration = Duration::from_millis(200);
        const MOST: Duration = Duration::from_millis(2_500);
        let begun = Instant::now();
        let mut state = lock(&self.screen.picture);
        loop {
            if let Some(why) = &state.1 {
                return Err(format!("the desktop is gone: {why}"));
            }
            let until = match state.0.at {
                Some(at) if state.0.count > since => (at.max(begun) + STILL).min(begun + MOST),
                // The first picture is worth the wait: without it there is nothing to show.
                _ if state.0.count == 0 => begun + START,
                _ => begun + ANSWER,
            };
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(state.0.clone());
            }
            let waited = self.screen.changed.wait_timeout(state, left);
            state = waited.unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// Starts `argv` on the desktop, and returns once there is a new window. Without one, says so once
    /// the program ended or `limit` passed.
    pub fn open(&self, argv: &[String], limit: Duration) -> Result<Option<String>, String> {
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
    pub fn windows(&self) -> Result<Vec<Window>, String> {
        let tree = self.sway(&["-t", "get_tree", "-r"])?;
        let tree: Value = serde_json::from_str(&tree).map_err(text)?;
        let mut found = Vec::new();
        list(&tree, &mut found);
        Ok(found)
    }

    /// Brings a window to the front.
    pub fn focus(&self, id: u64) -> Result<(), String> {
        self.sway(&[&format!("[con_id={id}]"), "focus"]).map(drop)
    }

    fn sway(&self, args: &[&str]) -> Result<String, String> {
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

impl Drop for Desktop {
    fn drop(&mut self) {
        // Its thread sees the connection close, reaps it and removes the folder.
        self.group.kill();
    }
}

/// How the folders of desktops begin; the process that made one comes next.
const PREFIX: &str = "rig-virtual-desktop-";

/// Removes the folders of processes that ended without doing so.
fn clear_left(runtime: &Path) {
    for entry in runtime.read_dir().into_iter().flatten().flatten() {
        let name = entry.file_name();
        let owner = name.to_str().and_then(|name| name.strip_prefix(PREFIX));
        let owner = owner.and_then(|rest| rest.split('-').next());
        if owner.is_some_and(|pid| !Path::new("/proc").join(pid).exists()) {
            fs::remove_dir_all(entry.path()).ok();
        }
    }
}

/// `word` as a shell reads it back.
pub fn quote(word: &str) -> String {
    format!("'{}'", word.replace('\'', r"'\''"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    pub id: u64,
    pub app: String,
    pub title: String,
    pub focused: bool,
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
    fs::remove_dir_all(dir).ok();
    fs::DirBuilder::new()
        .mode(0o700)
        .create(dir)
        .map_err(text)?;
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
    let mut eye = Eye::connect(&socket, dir).map_err(failed)?;
    let first = eye.next().map_err(failed)?;
    Ok((process, socket, eye, first))
}

/// Follows the screen until the desktop ends; why it did.
fn watch(mut eye: Eye, screen: &Screen, wake: &impl Fn()) -> String {
    loop {
        wake();
        thread::sleep(FRAME);
        match eye.next() {
            Ok(pixels) => screen.show(pixels),
            Err(why) => return why,
        }
    }
}

/// Connects to the compositor at `socket` and no other.
pub fn connect<S>(socket: &Path) -> Result<(GlobalList, EventQueue<S>), String>
where
    S: Dispatch<WlRegistry, GlobalListContents> + 'static,
{
    let stream = UnixStream::connect(socket).map_err(text)?;
    let connection = Connection::from_socket(stream).map_err(text)?;
    registry_queue_init(&connection).map_err(text)
}

/// Follows the screen: the compositor answers each request once something on it changed.
struct Eye {
    queue: EventQueue<Seen>,
    seen: Seen,
    copier: ZwlrScreencopyManagerV1,
    output: WlOutput,
    shm: WlShm,
    memory: File,
    buffer: Option<WlBuffer>,
}

/// What the compositor said about the frame asked for.
#[derive(Default)]
struct Seen {
    layout: Option<(WEnum<wl_shm::Format>, u32, u32, u32)>,
    listed: bool,
    upside_down: bool,
    copied: Option<bool>,
}

impl Eye {
    fn connect(socket: &Path, dir: &Path) -> Result<Self, String> {
        let (globals, queue) = connect::<Seen>(socket)?;
        let handle = queue.handle();
        let path = dir.join("picture");
        let memory = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path);
        Ok(Self {
            copier: globals.bind(&handle, 3..=3, ()).map_err(text)?,
            output: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            shm: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            memory: memory.map_err(text)?,
            buffer: None,
            seen: Seen::default(),
            queue,
        })
    }

    /// The screen, once it changed since the last call; the first time, at once.
    fn next(&mut self) -> Result<Vec<u8>, String> {
        use wl_shm::Format as F;
        let handle = self.queue.handle();
        self.seen = Seen::default();
        let frame = self.copier.capture_output(1, &self.output, &handle, ());
        while !self.seen.listed {
            self.queue.blocking_dispatch(&mut self.seen).map_err(text)?;
        }
        let Some((WEnum::Value(format), width, height, stride)) = self.seen.layout else {
            return Err("the compositor offers no picture".to_owned());
        };
        if [width, height] != SIZE
            || stride != width * 4
            || !matches!(
                format,
                F::Argb8888 | F::Xrgb8888 | F::Abgr8888 | F::Xbgr8888
            )
        {
            return Err(format!(
                "an unexpected picture: {width}x{height} {format:?}"
            ));
        }
        let bytes = stride * height;
        if let Some(buffer) = &self.buffer {
            frame.copy_with_damage(buffer);
        } else {
            self.memory.set_len(bytes.into()).map_err(text)?;
            let signed = |value: u32| i32::try_from(value).map_err(text);
            let pool = self
                .shm
                .create_pool(self.memory.as_fd(), signed(bytes)?, &handle, ());
            let (w, h) = (signed(width)?, signed(height)?);
            let buffer = pool.create_buffer(0, w, h, signed(stride)?, format, &handle, ());
            pool.destroy();
            frame.copy(&buffer);
            self.buffer = Some(buffer);
        }
        while self.seen.copied.is_none() {
            self.queue.blocking_dispatch(&mut self.seen).map_err(text)?;
        }
        frame.destroy();
        if self.seen.copied != Some(true) {
            return Err("the compositor could not copy the screen".to_owned());
        }
        let mut pixels = vec![0; bytes as usize];
        self.memory.read_exact_at(&mut pixels, 0).map_err(text)?;
        // Graphics cards give red first.
        let swapped = matches!(format, F::Abgr8888 | F::Xbgr8888);
        for [first, _, third, alpha] in pixels.as_chunks_mut::<4>().0 {
            if swapped {
                std::mem::swap(first, third);
            }
            // It means nothing in some of the formats.
            *alpha = 255;
        }
        if self.seen.upside_down {
            let rows = pixels.chunks(stride as usize).rev();
            pixels = rows.flatten().copied().collect();
        }
        Ok(pixels)
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for Seen {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrScreencopyFrameV1, ()> for Seen {
    fn event(
        seen: &mut Self,
        _: &ZwlrScreencopyFrameV1,
        event: FrameEvent,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            FrameEvent::Buffer {
                format,
                width,
                height,
                stride,
            } => {
                seen.layout = Some((format, width, height, stride));
            }
            FrameEvent::BufferDone => seen.listed = true,
            FrameEvent::Flags {
                flags: WEnum::Value(flags),
            } => seen.upside_down = flags.contains(Flags::YInvert),
            FrameEvent::Ready { .. } => seen.copied = Some(true),
            FrameEvent::Failed => seen.copied = Some(false),
            _ => {}
        }
    }
}

delegate_noop!(Seen: ignore WlOutput);
delegate_noop!(Seen: ignore WlShm);
delegate_noop!(Seen: ignore WlShmPool);
delegate_noop!(Seen: ignore WlBuffer);
delegate_noop!(Seen: ignore ZwlrScreencopyManagerV1);
