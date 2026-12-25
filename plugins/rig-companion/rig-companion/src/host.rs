//! The two children and the lines to them.
//!
//! The seat's line carries the rule everything else leans on: [`SeatLine::disarm`] may be called
//! from any thread, takes effect in the order it is written, and spends every [`Ticket`] issued
//! before it. An act decided on the main thread runs on a worker, so a stop pressed in between
//! would otherwise lose the race; with a spent ticket the arm is never written.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use bevy_ecs::prelude::*;
use rig_companion_proto::hud::{
    CaptureExclusion, Frame, HudToPlugin, Mode, PluginToHud,
};
use rig_companion_proto::seat::{Action, DisarmReason, Scope, SeatEvent, SeatRequest};
use rig_companion_proto::{MAX_LINE_BYTES, MAX_SEAT_LINE_BYTES, PROTOCOL_VERSION, read_bounded_line};
use rig_harness::prelude::{CancelToken, EmergencyStop, StopStamp, Wake};

const HANDSHAKE: Duration = Duration::from_secs(5);
/// How long a frame may take to go out before its reader counts as hung.
const SEND: Duration = Duration::from_millis(100);
const HIDE_LEASE_MS: u32 = 1_000;
/// What a child sees of the environment: enough for a display, never a credential.
const CHILD_ENV: [&str; 29] = [
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "XDG_RUNTIME_DIR", "XDG_SESSION_TYPE",
    "XDG_CURRENT_DESKTOP", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_DIRS",
    "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE", "SWAYSOCK", "DBUS_SESSION_BUS_ADDRESS",
    "AT_SPI_BUS_ADDRESS", "XCURSOR_THEME", "XCURSOR_SIZE", "LD_LIBRARY_PATH", "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES", "WGPU_BACKEND", "RUST_BACKTRACE", "RUST_LOG",
    // By these the seat finds the terminal around a multiplexer.
    "TMUX", "STY", "ZELLIJ", "ABDUCO_SESSION", "WEZTERM_UNIX_SOCKET",
];

/// Locks, whatever a panicking holder left: every value here is valid after any write.
pub(crate) fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `CLOCK_MONOTONIC` milliseconds, as the seat and the overlay count them.
pub(crate) fn now_ms() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid timespec; CLOCK_MONOTONIC always exists.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1000 + ts.tv_nsec as u64 / 1_000_000
}

/// 128 random bits, as hex.
pub(crate) fn nonce() -> String {
    let mut bytes = [0u8; 16];
    // SAFETY: `bytes` is a live buffer of its length; 16 bytes are never cut short.
    let got = unsafe { libc::getrandom(bytes.as_mut_ptr().cast(), bytes.len(), 0) };
    assert_eq!(got, 16, "the kernel has no randomness");
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// What a child told the plugin.
#[derive(Debug)]
pub(crate) enum HostEvent {
    HudReady,
    Hud(HudToPlugin),
    HudGone(String),
    Seat(SeatEvent),
    SeatGone(String),
}

/// Permission to arm once, spent by any disarm since it was issued, and by any emergency stop
/// since what it is for was asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ticket {
    disarms: u64,
    stamp: StopStamp,
}

/// Why a request to the seat brought no answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NoAnswer {
    Gone,
    /// A disarm came between the decision and the act.
    Revoked,
    Cancelled,
    TimedOut,
}

#[derive(Default)]
struct SeatOut {
    out: Option<Box<dyn Write + Send>>,
    epoch: u64,
    disarms: u64,
    req: u64,
    armed: bool,
    /// Stops from the person that the app has not taken in yet.
    unheard: u32,
}

impl SeatOut {
    fn write(&mut self, request: &SeatRequest) -> bool {
        let Some(out) = &mut self.out else {
            return false;
        };
        let sent = serde_json::to_vec(request).is_ok_and(|mut line| {
            line.push(b'\n');
            out.write_all(&line).and_then(|()| out.flush()).is_ok()
        });
        if !sent {
            self.out = None;
        }
        sent
    }
}

/// The line to the seat.
#[derive(Default)]
pub(crate) struct SeatLine {
    inner: Mutex<SeatOut>,
    /// The app's emergency stops.
    emergency: EmergencyStop,
    waiting: Mutex<HashMap<u64, Sender<SeatEvent>>>,
}

impl SeatLine {
    pub(crate) fn is_up(&self) -> bool {
        lock(&self.inner).out.is_some()
    }

    /// A permission to arm that any later disarm spends. There is none while a stop waits to be
    /// taken in: the caller is deciding by a world in which the person has not stopped it yet.
    pub(crate) fn ticket(&self) -> Option<Ticket> {
        self.ticket_for(self.emergency.current())
    }

    /// Like [`ticket`](Self::ticket), for what was asked when the emergency stops stood at
    /// `stamp`.
    pub(crate) fn ticket_for(&self, stamp: StopStamp) -> Option<Ticket> {
        let seat = lock(&self.inner);
        (seat.unheard == 0).then_some(Ticket { disarms: seat.disarms, stamp })
    }

    /// The person stopped, or lost the means to: a [`disarm`](Self::disarm) that also withholds
    /// tickets until the app calls [`heard_stop`](Self::heard_stop).
    pub(crate) fn stop(&self, why: DisarmReason) {
        lock(&self.inner).unheard += 1;
        self.emergency.bump();
        self.disarm(why);
    }

    /// The app took one stop in.
    pub(crate) fn heard_stop(&self) {
        let mut seat = lock(&self.inner);
        seat.unheard = seat.unheard.saturating_sub(1);
    }

    /// Whether an act holds the seat's authority.
    pub(crate) fn is_armed(&self) -> bool {
        lock(&self.inner).armed
    }

    /// Takes the seat's authority away, now, from any thread.
    pub(crate) fn disarm(&self, why: DisarmReason) {
        let mut seat = lock(&self.inner);
        seat.disarms += 1;
        seat.epoch += 1;
        seat.armed = false;
        let epoch = seat.epoch;
        seat.write(&SeatRequest::Disarm { epoch, why });
    }

    fn post(&self, seat: &mut SeatOut, request: impl FnOnce(u64) -> SeatRequest) -> Option<(u64, Receiver<SeatEvent>)> {
        seat.req += 1;
        let req = seat.req;
        let (tx, rx) = channel();
        lock(&self.waiting).insert(req, tx);
        if seat.write(&request(req)) {
            return Some((req, rx));
        }
        lock(&self.waiting).remove(&req);
        None
    }

    /// Waits for the answer to `req`, cancelling it when `cancel` fires.
    fn answer(&self, req: u64, rx: &Receiver<SeatEvent>, limit: Duration, cancel: &CancelToken) -> Result<SeatEvent, NoAnswer> {
        let deadline = Instant::now() + limit;
        let why = loop {
            match rx.recv_timeout(Duration::from_millis(15)) {
                Ok(event) => return Ok(event),
                Err(RecvTimeoutError::Disconnected) => return Err(NoAnswer::Gone),
                Err(RecvTimeoutError::Timeout) if cancel.is_cancelled() => break NoAnswer::Cancelled,
                Err(RecvTimeoutError::Timeout) if Instant::now() >= deadline => break NoAnswer::TimedOut,
                Err(RecvTimeoutError::Timeout) => {}
            }
        };
        lock(&self.waiting).remove(&req);
        lock(&self.inner).write(&SeatRequest::Cancel { req });
        Err(why)
    }

    /// Observes.
    pub(crate) fn observe(&self, scope: Scope, apps: Vec<String>, layers: Vec<String>, cancel: &CancelToken) -> Result<SeatEvent, NoAnswer> {
        let posted = self.post(&mut lock(&self.inner), |req| SeatRequest::Observe {
            req,
            scope,
            excluded_apps: apps,
            excluded_layers: layers,
        });
        let (req, rx) = posted.ok_or(NoAnswer::Gone)?;
        self.answer(req, &rx, Duration::from_secs(10), cancel)
    }

    /// Arms for exactly this act, runs it, and takes the authority back. The seat is armed
    /// only while an act runs, so a person using their own machine in between takes nothing
    /// over and finds nothing armed.
    pub(crate) fn act(&self, ticket: Ticket, mode: Mode, obs: String, action: Action, cancel: &CancelToken) -> Result<SeatEvent, NoAnswer> {
        let chars = match &action {
            Action::Type { text } | Action::ElementType { text, .. } => text.chars().count() as u64,
            _ => 0,
        };
        let limit = Duration::from_secs(8) + Duration::from_millis(20 * chars);
        self.leased(ticket, mode, limit, cancel, |req, epoch| SeatRequest::Act { req, epoch, obs, action })
    }

    /// Focuses the window of this address or class, under a lease of its own.
    pub(crate) fn focus(&self, ticket: Ticket, mode: Mode, window: String, excluded_apps: Vec<String>, cancel: &CancelToken) -> Result<SeatEvent, NoAnswer> {
        self.leased(ticket, mode, Duration::from_secs(4), cancel, |req, epoch| SeatRequest::Focus {
            req,
            epoch,
            window,
            excluded_apps,
        })
    }

    fn leased(&self, ticket: Ticket, mode: Mode, limit: Duration, cancel: &CancelToken, request: impl FnOnce(u64, u64) -> SeatRequest) -> Result<SeatEvent, NoAnswer> {
        let (epoch, posted) = {
            let mut seat = lock(&self.inner);
            // Read under the lock, so a stop is either before this or finds the seat armed.
            let stopped = seat.disarms != ticket.disarms || self.emergency.current() != ticket.stamp;
            if stopped || cancel.is_cancelled() {
                return Err(NoAnswer::Revoked);
            }
            seat.epoch += 1;
            let epoch = seat.epoch;
            seat.armed = true;
            seat.write(&SeatRequest::Arm { epoch, mode });
            let posted = self.post(&mut seat, |req| request(req, epoch));
            (epoch, posted)
        };
        let answer = posted
            .ok_or(NoAnswer::Gone)
            .and_then(|(req, rx)| self.answer(req, &rx, limit, cancel));
        let mut seat = lock(&self.inner);
        if seat.epoch == epoch {
            seat.armed = false;
            seat.write(&SeatRequest::Disarm { epoch, why: DisarmReason::ModeLowered });
        }
        answer
    }

    /// Hands an answer to whoever waits for it; anything else comes back.
    fn route(&self, event: SeatEvent) -> Option<SeatEvent> {
        let (SeatEvent::Observed { req, .. }
        | SeatEvent::Acted { req, .. }
        | SeatEvent::Focused { req, .. }
        | SeatEvent::Refused { req, .. }) = &event
        else {
            return Some(event);
        };
        let waiter = lock(&self.waiting).remove(req);
        if let Some(waiter) = waiter {
            let _ = waiter.send(event);
        }
        None
    }

    fn close(&self) {
        lock(&self.inner).out = None;
        lock(&self.waiting).clear();
    }
}

struct HudOut {
    stream: UnixStream,
    seq: u64,
    exclusion: CaptureExclusion,
    /// Whether a question is on the overlay.
    asking: bool,
}

/// The line to the overlay.
#[derive(Default)]
pub(crate) struct HudLine {
    out: Mutex<Option<HudOut>>,
    acks: Mutex<HashMap<u64, Sender<()>>>,
    /// Held across a capture, so two never hide and show over each other.
    capture: Mutex<u64>,
}

impl HudLine {
    pub(crate) fn is_up(&self) -> bool {
        lock(&self.out).is_some()
    }

    /// Sends a message; an overlay too stuck to take it is let go.
    pub(crate) fn send(&self, msg: PluginToHud) -> bool {
        Self::write(&mut lock(&self.out), msg)
    }

    /// Sends what an agent wants shown or moved, unless a question is on the overlay: nothing an
    /// agent does may move its buttons under the pointer or talk over it.
    pub(crate) fn draw(&self, msg: PluginToHud) -> Result<(), String> {
        let mut line = lock(&self.out);
        if line.as_ref().is_some_and(|hud| hud.asking) {
            return Err("an approval is waiting for the user; nothing is drawn beside it".to_owned());
        }
        if Self::write(&mut line, msg) {
            return Ok(());
        }
        Err("the companion overlay is not running".to_owned())
    }

    fn write(line: &mut Option<HudOut>, msg: PluginToHud) -> bool {
        let Some(hud) = line.as_mut() else {
            return false;
        };
        match msg {
            PluginToHud::ShowConfirm { .. } => hud.asking = true,
            PluginToHud::CancelConfirm { .. } => hud.asking = false,
            _ => {}
        }
        hud.seq += 1;
        let frame = Frame { seq: hud.seq, msg };
        let sent = serde_json::to_vec(&frame).is_ok_and(|mut bytes| {
            bytes.push(b'\n');
            bytes.len() <= MAX_LINE_BYTES && hud.stream.write_all(&bytes).is_ok()
        });
        if !sent && let Some(hud) = line.take() {
            let _ = hud.stream.shutdown(std::net::Shutdown::Both);
        }
        sent
    }

    /// Runs `capture` with the overlay out of the picture.
    ///
    /// # Errors
    ///
    /// When the overlay is up and did not confirm that it is hidden: nothing is captured then.
    pub(crate) fn hidden<T>(&self, capture: impl FnOnce() -> T) -> Result<T, String> {
        let mut token = lock(&self.capture);
        let excluded = lock(&self.out)
            .as_ref()
            .is_none_or(|hud| hud.exclusion == CaptureExclusion::CompositorRule);
        if excluded {
            return Ok(capture());
        }
        *token += 1;
        let (tx, rx) = channel();
        lock(&self.acks).insert(*token, tx);
        let hide = |token: u64, hidden: bool| PluginToHud::SetCaptureHidden { token, hidden, lease_ms: HIDE_LEASE_MS };
        let asked = Instant::now();
        let hid = self.send(hide(*token, true)) && rx.recv_timeout(Duration::from_millis(400)).is_ok();
        lock(&self.acks).remove(&*token);
        let captured = hid.then(capture);
        // The lease ran out before the capture did: the overlay may be in it.
        let leased = asked.elapsed() < Duration::from_millis(HIDE_LEASE_MS.into());
        *token += 1;
        self.send(hide(*token, false));
        match captured {
            Some(captured) if leased => Ok(captured),
            Some(_) => Err("the capture outlasted the overlay's hiding; try again".to_owned()),
            // It may have left meanwhile, and then hides nothing.
            None => Err("the companion overlay did not hide, so nothing was captured".to_owned()),
        }
    }

    fn close(&self) {
        if let Some(hud) = lock(&self.out).take() {
            let _ = hud.stream.shutdown(std::net::Shutdown::Both);
        }
        lock(&self.acks).clear();
    }
}

/// A child's command line, over the environment it is given.
#[derive(Clone, Debug, Default)]
pub struct Program {
    pub path: PathBuf,
    pub args: Vec<OsString>,
}

/// What to start, in place of what the settings and the environment say. Tests insert one.
#[derive(Resource, Clone, Debug, Default)]
pub struct Launch {
    pub hud: Option<Program>,
    pub seat: Option<Program>,
    /// Added to the children's environment.
    pub env: Vec<(OsString, OsString)>,
}

struct Shared {
    seat: SeatLine,
    hud: HudLine,
    events: Mutex<VecDeque<HostEvent>>,
    children: Mutex<Vec<(&'static str, Child)>>,
    /// Each child's last line on stderr.
    last_words: Mutex<HashMap<&'static str, String>>,
    launch: Launch,
    session: String,
    wake: Wake,
    closing: AtomicBool,
}

/// The children, and everything said to and by them. Dropping it ends them.
#[derive(Resource, Clone)]
pub struct Host(Arc<Shared>);

impl Host {
    /// A host with nothing started, whose stops count in `emergency`.
    pub fn new(launch: Launch, session: String, wake: Wake, emergency: EmergencyStop) -> Self {
        Self(Arc::new(Shared {
            seat: SeatLine { emergency, ..SeatLine::default() },
            hud: HudLine::default(),
            events: Mutex::default(),
            children: Mutex::default(),
            last_words: Mutex::default(),
            launch,
            session,
            wake,
            closing: AtomicBool::new(false),
        }))
    }

    pub(crate) fn seat(&self) -> &SeatLine {
        &self.0.seat
    }

    pub(crate) fn hud(&self) -> &HudLine {
        &self.0.hud
    }

    pub(crate) fn take_events(&self) -> VecDeque<HostEvent> {
        std::mem::take(&mut *lock(&self.0.events))
    }

    /// The process ids of the children still owned.
    pub fn children(&self) -> Vec<u32> {
        lock(&self.0.children).iter().map(|(_, child)| child.id()).collect()
    }

    /// `why`, with what the child said last.
    fn because(&self, name: &str, why: String) -> String {
        match lock(&self.0.last_words).get(name) {
            Some(said) => format!("{why}: {said}"),
            None => why,
        }
    }

    fn tell(&self, event: HostEvent) {
        lock(&self.0.events).push_back(event);
        self.0.wake.wake();
    }

    /// Starts what the launch names, off the main thread.
    pub fn start(&self) {
        self.thread("companion-seat", |host| {
            if let Err(why) = host.start_seat() {
                host.tell(HostEvent::SeatGone(why));
            }
        });
        self.thread("companion-hud", |host| {
            if let Err(why) = host.start_hud() {
                host.hud_ended(why);
            }
        });
    }

    /// The overlay is gone, and its Stop with it: whatever acts ends now, not in the next frame.
    pub(crate) fn hud_ended(&self, why: String) {
        self.0.hud.close();
        if !self.0.closing.load(Ordering::Acquire) {
            self.0.seat.stop(DisarmReason::ModeLowered);
            self.tell(HostEvent::HudGone(self.because("rig-companion-hud", why)));
        }
    }

    fn thread(&self, name: &str, work: impl FnOnce(&Self) + Send + 'static) {
        let host = self.clone();
        let _ = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || work(&host));
    }

    fn spawn(&self, name: &'static str, program: &Program, extra: &[OsString], stdin: Stdio, stdout: Stdio) -> Result<Child, String> {
        let mut command = Command::new(&program.path);
        command.args(&program.args).args(extra).env_clear();
        command.envs(CHILD_ENV.iter().filter_map(|key| Some((*key, std::env::var_os(key)?))));
        command.envs(self.0.launch.env.iter().map(|(key, value)| (key, value)));
        #[expect(clippy::disallowed_methods, reason = "the seat and HUD outlive tool calls; Host::close reaps them")]
        let mut child = command
            .stdin(stdin)
            .stdout(stdout)
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("{name} did not start ({}): {e}", program.path.display()))?;
        // Kept from the terminal view; its last line explains an early end.
        if let Some(stderr) = child.stderr.take() {
            self.thread("companion-stderr", move |host| {
                for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
                    let line: String = String::from_utf8_lossy(&line).chars().take(300).collect();
                    lock(&host.0.last_words).insert(name, line);
                }
            });
        }
        Ok(child)
    }

    /// Takes ownership of a child, unless the host is closing: then it ends here.
    fn own(&self, name: &'static str, mut child: Child) -> Result<(), String> {
        let mut children = lock(&self.0.children);
        if self.0.closing.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("closing".to_owned());
        }
        children.push((name, child));
        Ok(())
    }

    fn start_seat(&self) -> Result<(), String> {
        let program = self.0.launch.seat.as_ref().ok_or("no rig-companion-seat was found")?;
        let mut child = self.spawn("rig-companion-seat", program, &[], Stdio::piped(), Stdio::piped())?;
        let (stdin, stdout) = (child.stdin.take(), child.stdout.take());
        self.own("seat", child)?;
        if let (Some(stdin), Some(stdout)) = (stdin, stdout) {
            self.serve_seat(stdout, stdin);
        }
        Ok(())
    }

    /// Reads a seat until it ends.
    pub(crate) fn serve_seat(&self, events: impl Read, requests: impl Write + Send + 'static) {
        lock(&self.0.seat.inner).out = Some(Box::new(requests));
        let mut reader = BufReader::new(events);
        let why = loop {
            match read_bounded_line(&mut reader, MAX_SEAT_LINE_BYTES) {
                Ok(Some(line)) => match serde_json::from_str(&line) {
                    Ok(event) => {
                        if let Some(event) = self.0.seat.route(event) {
                            if matches!(event, SeatEvent::Takeover { .. }) {
                                self.0.seat.stop(DisarmReason::Takeover);
                            }
                            self.tell(HostEvent::Seat(event));
                        }
                    }
                    Err(e) => break format!("the seat spoke another protocol: {e}"),
                },
                Ok(None) => break "the seat ended".to_owned(),
                Err(e) => break format!("the seat's line failed: {e}"),
            }
        };
        self.0.seat.close();
        if !self.0.closing.load(Ordering::Acquire) {
            // Its last words may still be on their way.
            std::thread::sleep(Duration::from_millis(20));
            self.tell(HostEvent::SeatGone(self.because("rig-companion-seat", why)));
        }
    }

    fn start_hud(&self) -> Result<(), String> {
        let program = self.0.launch.hud.as_ref().ok_or("no rig-companion-hud was found")?;
        let runtime = self
            .0
            .launch
            .env
            .iter()
            .find(|(key, _)| key == "XDG_RUNTIME_DIR")
            .map(|(_, value)| value.clone())
            .or_else(|| std::env::var_os("XDG_RUNTIME_DIR"))
            .ok_or("XDG_RUNTIME_DIR is not set")?;
        let tag: String = nonce().chars().take(16).collect();
        let dir = PathBuf::from(runtime).join(format!("rig-companion-{}-{tag}", std::process::id()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let accepted = self.accept_hud(program, &dir.join("hud.sock"));
        // Connected or not, nobody else gets to.
        let _ = std::fs::remove_dir_all(&dir);
        self.serve_hud(accepted?)
    }

    fn accept_hud(&self, program: &Program, socket: &std::path::Path) -> Result<UnixStream, String> {
        let failed = |e: io::Error| format!("{}: {e}", socket.display());
        let listener = UnixListener::bind(socket).map_err(failed)?;
        listener.set_nonblocking(true).map_err(failed)?;
        let extra = [OsString::from("--socket"), socket.as_os_str().to_owned()];
        let child = self.spawn("rig-companion-hud", program, &extra, Stdio::null(), Stdio::null())?;
        let pid = child.id();
        self.own("hud", child)?;
        let deadline = Instant::now() + HANDSHAKE;
        loop {
            match listener.accept() {
                Ok((stream, _)) if peer(&stream) == Some(pid) => {
                    stream.set_nonblocking(false).map_err(failed)?;
                    return Ok(stream);
                }
                Ok(_) => return Err("another process answered in the overlay's place".to_owned()),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(failed(e)),
            }
            if self.0.closing.load(Ordering::Acquire) {
                return Err("closing".to_owned());
            }
            if let Some((_, child)) = lock(&self.0.children).iter_mut().find(|(_, c)| c.id() == pid)
                && let Ok(Some(status)) = child.try_wait()
            {
                return Err(format!("the overlay ended before it connected ({status})"));
            }
            if Instant::now() >= deadline {
                return Err("the overlay did not connect within 5 s".to_owned());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Greets an overlay and reads it until it ends.
    pub(crate) fn serve_hud(&self, stream: UnixStream) -> Result<(), String> {
        let failed = |e: io::Error| format!("the overlay's line failed: {e}");
        stream.set_read_timeout(Some(HANDSHAKE)).map_err(failed)?;
        stream.set_write_timeout(Some(SEND)).map_err(failed)?;
        let mut reader = BufReader::new(stream.try_clone().map_err(failed)?);
        let mut last = 0;
        let mut next = |reader: &mut BufReader<UnixStream>| -> Result<Option<HudToPlugin>, String> {
            let Some(line) = read_bounded_line(reader, MAX_LINE_BYTES).map_err(failed)? else {
                return Ok(None);
            };
            let frame: Frame<HudToPlugin> =
                serde_json::from_str(&line).map_err(|e| format!("the overlay spoke another protocol: {e}"))?;
            if frame.seq <= last {
                return Err("the overlay repeated a sequence number".to_owned());
            }
            last = frame.seq;
            Ok(Some(frame.msg))
        };
        let hello = Frame {
            seq: 1,
            msg: PluginToHud::Hello {
                protocol_version: PROTOCOL_VERSION,
                session_id: self.0.session.clone(),
                pid: std::process::id(),
            },
        };
        let mut bytes = serde_json::to_vec(&hello).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        (&stream).write_all(&bytes).map_err(failed)?;
        let capabilities = match next(&mut reader)? {
            Some(HudToPlugin::Ready { protocol_version: PROTOCOL_VERSION, capabilities, .. }) => capabilities,
            other => return Err(format!("the overlay did not greet back: {other:?}")),
        };
        stream.set_read_timeout(None).map_err(failed)?;
        *lock(&self.0.hud.out) = Some(HudOut {
            stream,
            seq: 1,
            exclusion: capabilities.capture_exclusion,
            asking: false,
        });
        if self.0.closing.load(Ordering::Acquire) {
            return Err("closing".to_owned());
        }
        self.tell(HostEvent::HudReady);
        while let Some(msg) = next(&mut reader)? {
            match msg {
                // The seat hears a stop from this thread, before the app's next frame.
                HudToPlugin::UserStop { .. } | HudToPlugin::UserTogglePause { .. } => {
                    self.0.seat.stop(DisarmReason::UserStop);
                    self.tell(HostEvent::Hud(msg));
                }
                HudToPlugin::CaptureHiddenAck { token, hidden: true, .. } => {
                    if let Some(waiter) = lock(&self.0.hud.acks).remove(&token) {
                        let _ = waiter.send(());
                    }
                }
                HudToPlugin::ConfirmShown { .. } | HudToPlugin::ConfirmDecision { .. } | HudToPlugin::ProtocolError { .. } => {
                    self.tell(HostEvent::Hud(msg));
                }
                _ => {}
            }
        }
        Err("the overlay ended".to_owned())
    }

    /// Ends both children and returns once they are gone: asked first, then made to.
    pub fn close(&self) {
        if self.0.closing.swap(true, Ordering::AcqRel) {
            return;
        }
        self.0.seat.disarm(DisarmReason::Shutdown);
        lock(&self.0.seat.inner).write(&SeatRequest::Shutdown);
        self.0.hud.send(PluginToHud::Shutdown);
        self.0.seat.close();
        self.0.hud.close();
        let mut children = std::mem::take(&mut *lock(&self.0.children));
        for (signal, patience) in [(None, 400), (Some(libc::SIGTERM), 200), (Some(libc::SIGKILL), 1_000)] {
            if let Some(signal) = signal {
                for (_, child) in &children {
                    // SAFETY: an unreaped child of ours still owns its pid.
                    unsafe { libc::kill(child.id() as libc::pid_t, signal) };
                }
            }
            let deadline = Instant::now() + Duration::from_millis(patience);
            loop {
                children.retain_mut(|(_, child)| matches!(child.try_wait(), Ok(None)));
                if children.is_empty() {
                    return;
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

/// The app's end of the host. Threads hold clones of [`Host`], so the app owns this one guard,
/// whose drop ends the children even when no exit system ran.
#[derive(Resource)]
pub(crate) struct CloseOnDrop(pub(crate) Host);

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// The process at the other end of `stream`, as the kernel recorded it when it connected.
fn peer(stream: &UnixStream) -> Option<u32> {
    let mut cred = libc::ucred { pid: 0, uid: 0, gid: 0 };
    let mut len = size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: `cred` and `len` describe one valid ucred.
    let ok = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut cred).cast(),
            &mut len,
        )
    };
    (ok == 0).then(|| u32::try_from(cred.pid).ok()).flatten()
}
