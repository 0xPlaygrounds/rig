//! The seat's one thread: a loop over stdin, signals, the compositor and evdev.
//!
//! [`Ctl`] owns every source of revocation and is the [`Control`] an act waits on, so an act in
//! progress hears a stop as soon as the loop would. Revocation is a level, not an edge: an act
//! asks "am I still the armed epoch?", which no lost or reordered message can answer wrongly.

use std::collections::{HashMap, VecDeque};
use std::io::ErrorKind;
use std::os::fd::RawFd;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use base64::Engine as _;
use rig_companion_proto::hud::{Mode, Rect};
use rig_companion_proto::safety::{
    PolicyConfig, TargetFacts, Verdict, check_mode_action, check_privacy_visible,
    validate_observation_freshness,
};
use rig_companion_proto::seat::{
    Action, ClientSnap, LayerSnap, ObservationStamp, PhysicalKind, RefusalCode, Scope, SeatEvent, SeatRequest,
    ShortcutId, Takeover, TakeoverSource,
};
use rig_companion_proto::{HOLD_DEFAULT_MS, MAX_SEAT_LINE_BYTES, OBSERVATION_MAX_AGE_MS};

use crate::a11y::{Accessibility, Atspi, Errand, FocusField, Target, Verb, Window, Worker};
use crate::act::{ActError, Actuator, Control, Interrupt};
use crate::evdev::{DoubleEscape, Monitor};
use crate::keymap::{Chord, KeymapState, MOD_SHIFT, resolve_keys, typed_char};
use crate::meta::{Fixture, Hyprland, Metadata, Snapshot, Sway, Unidentified, logical};
use crate::now_ms;
use crate::shared::{self, Own, is_return, is_terminal};
use crate::wl::{CAPTURE, Engine, Press, Raster, WlInput};

/// Observations whose pixels are kept for the check under the pointer.
const KEPT_OBSERVATIONS: usize = 3;
/// Requests that may wait their turn.
const MAX_QUEUE: usize = 32;
/// Half the side of the square compared around a target, in logical pixels.
const PATCH: f32 = 32.0;
/// How far a channel may drift before a pixel counts as changed.
const PATCH_CHANNEL: u8 = 24;
/// Changed pixels tolerated, per cent.
const PATCH_PERCENT: usize = 10;
/// How long exit waits for the compositor to take the last releases.
const LAST_WORDS: Duration = Duration::from_millis(100);
/// How long the loop may take to end by itself once its parent is gone.
const GRACE: Duration = Duration::from_millis(300);
/// How long a window may take to get the focus it was given.
const FOCUS: Duration = Duration::from_millis(700);
/// How often a wait for the accessibility thread looks for its answer.
const GLANCE: Duration = Duration::from_millis(2);

/// Where to connect, and whether a person's desktop is meant.
#[derive(Clone, Debug)]
pub struct Config {
    /// Accept outputs that are not `HEADLESS-*`.
    pub live: bool,
    pub socket: PathBuf,
    pub runtime: PathBuf,
    /// A [`Snapshot`] JSON file in place of the compositor's metadata. Headless only.
    pub fixture: Option<PathBuf>,
}

impl Config {
    /// Reads the command line, over `WAYLAND_DISPLAY` and `XDG_RUNTIME_DIR`.
    pub fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .ok_or("XDG_RUNTIME_DIR is not set")?;
        let (mut live, mut socket, mut fixture) = (false, None, None);
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .map(PathBuf::from)
                    .ok_or_else(|| format!("{arg} needs a path"))
            };
            match arg.as_str() {
                "--live" => live = true,
                "--wayland-socket" => socket = Some(value()?),
                "--metadata-fixture" => fixture = Some(value()?),
                other => return Err(format!("unknown argument `{other}`")),
            }
        }
        // `join` keeps an absolute WAYLAND_DISPLAY as it is.
        let socket = socket
            .or_else(|| std::env::var_os("WAYLAND_DISPLAY").map(|name| runtime.join(name)))
            .ok_or("no Wayland display: set WAYLAND_DISPLAY or pass --wayland-socket")?;
        Ok(Self {
            live,
            socket,
            runtime,
            fixture,
        })
    }
}

/// Replacements for what a headless test cannot have. The shipped binary leaves them shut.
#[derive(Default)]
pub struct Doors {
    pub monitor: Option<Monitor>,
    pub a11y: Option<Box<dyn Accessibility>>,
    #[cfg(feature = "test-replay")]
    pub panic_after_ms: Option<u64>,
}

/// stdout, never blocking: a parent that stops reading must not keep a key down.
struct Out {
    pending: VecDeque<u8>,
    broken: bool,
}

impl Out {
    fn send(&mut self, event: &SeatEvent) {
        match serde_json::to_vec(event) {
            Ok(line) => self.pending.extend(line.into_iter().chain(*b"\n")),
            Err(e) => eprintln!("rig-companion-seat: {e}"),
        }
        self.push();
    }

    fn push(&mut self) {
        while !self.pending.is_empty() {
            let (chunk, _) = self.pending.as_slices();
            // SAFETY: the pointer and length are those of a live slice.
            let n = unsafe { libc::write(1, chunk.as_ptr().cast(), chunk.len()) };
            match usize::try_from(n) {
                Ok(n) => drop(self.pending.drain(..n)),
                Err(_) => {
                    let error = std::io::Error::last_os_error();
                    match error.kind() {
                        ErrorKind::Interrupted => {}
                        ErrorKind::WouldBlock => {
                            // Two full frames behind: nobody is listening.
                            self.broken |= self.pending.len() > 2 * MAX_SEAT_LINE_BYTES;
                            return;
                        }
                        _ => {
                            self.broken = true;
                            return;
                        }
                    }
                }
            }
        }
    }
}

/// What is being carried out.
#[derive(Clone, Copy)]
struct Job {
    req: u64,
    /// For an act: the epoch it names and the fence it came in under.
    lease: Option<(u64, u64)>,
}

/// Everything that can revoke an act, and the leases it revokes.
struct Ctl {
    line: Vec<u8>,
    out: Out,
    signals: RawFd,
    wl: Engine,
    monitor: Monitor,
    escape: DoubleEscape,
    headless: bool,
    shortcut: bool,
    takeover: Takeover,
    armed: Option<(u64, Mode)>,
    /// Epochs up to here are spent: an `Arm` that raced a `Disarm` stays dead.
    floor: u64,
    /// Counts every grant and every revocation. A request carries the count it came in under,
    /// so whatever happened to its authority while it waited is seen, even if the same epoch
    /// was granted again for another mode.
    fence: u64,
    taken: bool,
    queue: VecDeque<(u64, SeatRequest)>,
    job: Option<Job>,
    cancelled: bool,
    quit: Option<u8>,
    reported_ms: u64,
    #[cfg(feature = "test-replay")]
    panic_at_ms: Option<u64>,
}

impl Ctl {
    fn poll(&mut self, timeout: Option<Duration>) {
        let entry = |fd, events| libc::pollfd {
            fd,
            events,
            revents: 0,
        };
        let mut fds = vec![
            entry(0, libc::POLLIN),
            entry(self.signals, libc::POLLIN),
            entry(self.wl.fd(), libc::POLLIN),
        ];
        if !self.out.pending.is_empty() {
            fds.push(entry(1, libc::POLLOUT));
        }
        fds.extend(self.monitor.fds().map(|fd| entry(fd, libc::POLLIN)));
        // A press read while a capture waited is already here; do not sleep on it.
        let timeout = if self.wl.has_presses() {
            Some(Duration::ZERO)
        } else {
            timeout
        };
        #[cfg(feature = "test-replay")]
        let timeout = match self.panic_at_ms {
            Some(_) => timeout.map(|t| t.min(Duration::from_millis(5))),
            None => timeout,
        };
        let ms = timeout.map_or(-1, |t| i32::try_from(t.as_millis()).unwrap_or(i32::MAX));
        // SAFETY: `fds` is a live array of `len` pollfds.
        unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms) };
        let ready = |i: usize| fds.get(i).is_some_and(|fd| fd.revents != 0);
        // The person first, then the parent.
        self.hear_person();
        if ready(1) {
            self.quit.get_or_insert(0);
        }
        if ready(0) {
            self.read_requests();
        }
        self.out.push();
        if self.out.broken {
            self.quit.get_or_insert(0);
        }
        #[cfg(feature = "test-replay")]
        if self.panic_at_ms.is_some_and(|at| self.job.is_some_and(|job| job.lease.is_some()) && now_ms() >= at) {
            panic!("planted");
        }
    }

    fn hear_person(&mut self) {
        let heard = self.monitor.drain();
        for p in &heard.physical {
            let press = p.kind == PhysicalKind::LeftButtonPress;
            // Only forward button presses and real takeover-threshold events (never sub-deadband
            // motion jitter) so the plugin can safely treat PhysicalInput during an active Drive
            // turn as an intentional takeover between actions.
            if press || p.takeover.is_some() {
                self.reported_ms = p.at_ms;
                self.out.send(&SeatEvent::PhysicalInput {
                    at_ms: p.at_ms,
                    kind: p.kind,
                });
            }
            if let Some(source) = p.takeover {
                self.take_over(p.at_ms, source);
            }
            if p.escape_double {
                self.stop(p.at_ms, TakeoverSource::EscapeDouble);
            }
        }
        if heard.lost {
            self.take_over(now_ms(), TakeoverSource::EvdevError);
            self.assess();
        }
        match self.wl.pump() {
            Ok(presses) => {
                for press in presses {
                    let (event, stops) = shortcut(press, &mut self.escape);
                    self.out.send(&event);
                    if stops {
                        self.stop(press.at_ms, TakeoverSource::EscapeDouble);
                    }
                }
            }
            Err(why) => {
                eprintln!("rig-companion-seat: {why}");
                self.quit.get_or_insert(1);
            }
        }
    }

    /// A person touched the machine: only Drive competes with them for it.
    fn take_over(&mut self, at_ms: u64, source: TakeoverSource) {
        if matches!(self.armed, Some((_, Mode::Drive))) {
            self.stop(at_ms, source);
        }
    }

    fn stop(&mut self, at_ms: u64, source: TakeoverSource) {
        if let Some((epoch, _)) = self.armed.take() {
            self.floor = self.floor.max(epoch);
            self.fence += 1;
            self.taken = true;
        }
        self.out.send(&SeatEvent::Takeover { at_ms, source });
    }

    fn read_requests(&mut self) {
        let mut buf = [0u8; 16 * 1024];
        loop {
            // SAFETY: `buf` is a live buffer of its length.
            let n = unsafe { libc::read(0, buf.as_mut_ptr().cast(), buf.len()) };
            match usize::try_from(n) {
                // The parent is gone, by whatever means.
                Ok(0) => {
                    self.quit.get_or_insert(0);
                    return;
                }
                Ok(n) => self.line.extend_from_slice(buf.get(..n).unwrap_or_default()),
                Err(_) => match std::io::Error::last_os_error().kind() {
                    ErrorKind::Interrupted => continue,
                    ErrorKind::WouldBlock => return,
                    _ => {
                        self.quit.get_or_insert(1);
                        return;
                    }
                },
            }
            while let Some(end) = self.line.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.line.drain(..=end).collect();
                if line.trim_ascii().is_empty() {
                    continue;
                }
                match serde_json::from_slice(&line) {
                    Ok(request) => self.request(request),
                    Err(e) => {
                        // An unreadable line may have been a stop.
                        eprintln!("rig-companion-seat: unreadable request ({e}); disarmed");
                        self.disarm(0);
                    }
                }
            }
            if self.line.len() > MAX_SEAT_LINE_BYTES {
                eprintln!("rig-companion-seat: request too long");
                self.quit.get_or_insert(1);
                return;
            }
        }
    }

    fn disarm(&mut self, epoch: u64) {
        let armed = self.armed.take().map_or(0, |(epoch, _)| epoch);
        self.floor = self.floor.max(epoch).max(armed);
        self.fence += 1;
        self.taken = false;
    }

    fn request(&mut self, request: SeatRequest) {
        match request {
            SeatRequest::Arm { epoch, mode } => {
                let current = self.armed.map_or(0, |(epoch, _)| epoch);
                if epoch <= self.floor || epoch < current {
                    return;
                }
                if mode == Mode::Drive {
                    self.monitor.rescan();
                    self.monitor.settle();
                    self.assess();
                }
                self.armed = Some((epoch, mode));
                self.fence += 1;
                self.taken = false;
            }
            SeatRequest::Disarm { epoch, .. } => self.disarm(epoch),
            SeatRequest::Cancel { req } => {
                if self.job.is_some_and(|job| job.req == req) {
                    self.cancelled = true;
                    return;
                }
                let before = self.queue.len();
                self.queue.retain(|(_, queued)| {
                    !matches!(queued, SeatRequest::Act { req: r, .. } | SeatRequest::Observe { req: r, .. } | SeatRequest::Focus { req: r, .. } if *r == req)
                });
                if self.queue.len() < before {
                    self.refuse(req, RefusalCode::Disarmed, "cancelled".to_owned());
                }
            }
            SeatRequest::Shutdown => {
                self.quit.get_or_insert(0);
            }
            SeatRequest::Observe { req, .. } | SeatRequest::Act { req, .. } | SeatRequest::Focus { req, .. }
                if self.queue.len() >= MAX_QUEUE =>
            {
                self.refuse(req, RefusalCode::Policy, "too many requests wait".to_owned());
            }
            // Refused as it comes in: nothing granted later is meant for it.
            SeatRequest::Act { req, epoch, .. } | SeatRequest::Focus { req, epoch, .. } => match self.holds(epoch, self.fence) {
                Ok(()) => self.queue.push_back((self.fence, request)),
                Err(why) => {
                    let (code, why) = explain(why);
                    self.refuse(req, code, why.to_owned());
                }
            },
            request => self.queue.push_back((self.fence, request)),
        }
    }

    fn refuse(&mut self, req: u64, code: RefusalCode, why: String) {
        self.out.send(&SeatEvent::Refused { req, code, why });
    }

    /// How a person can take over, said again whenever it changes.
    fn assess(&mut self) {
        let takeover = if self.monitor.is_complete() {
            Takeover::Evdev
        } else if self.shortcut {
            Takeover::ShortcutOnly
        } else {
            Takeover::None
        };
        if takeover != self.takeover {
            self.takeover = takeover;
            self.ready();
        }
    }

    fn ready(&mut self) {
        self.out.send(&SeatEvent::Ready {
            takeover: self.takeover,
            headless_only: self.headless,
        });
    }

    /// Whether what came in under `fence` for `epoch` may still act.
    fn holds(&self, epoch: u64, fence: u64) -> Result<(), Interrupt> {
        match self.armed {
            Some((armed, _)) if armed == epoch && fence == self.fence => Ok(()),
            Some(_) => Err(Interrupt::Epoch),
            None if self.taken => Err(Interrupt::TakenOver),
            None => Err(Interrupt::Disarmed),
        }
    }

    /// Whether the job at hand must end now.
    fn revoked(&self) -> Result<(), Interrupt> {
        if self.quit.is_some() {
            return Err(Interrupt::Quit);
        }
        if self.cancelled {
            return Err(Interrupt::Cancelled);
        }
        match self.job.and_then(|job| job.lease) {
            Some((epoch, fence)) => self.holds(epoch, fence),
            None => Ok(()),
        }
    }

    /// Lets time pass until `until_ms`, still hearing everyone.
    fn listen(&mut self, until_ms: u64) -> Result<(), Interrupt> {
        loop {
            let left = until_ms.saturating_sub(now_ms());
            self.poll(Some(Duration::from_millis(left)));
            self.revoked()?;
            if now_ms() >= until_ms {
                return Ok(());
            }
        }
    }

    /// Captures `area` of `output`, still hearing everyone. A failure reads as `code`.
    fn capture(&mut self, output: &str, area: [i32; 4], code: RefusalCode) -> Result<Raster, Fail> {
        let failed = |why| Fail::Refused(code, why);
        let deadline = Instant::now() + CAPTURE;
        let mut copying = self.wl.capture(output, area).map_err(failed)?;
        loop {
            if let Some(raster) = self.wl.copied(&mut copying).map_err(failed)? {
                return Ok(raster);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(failed("the compositor did not deliver a capture in time".to_owned()));
            }
            // Rounded up, or the last millisecond would spin.
            self.poll(Some(left + Duration::from_millis(1)));
            self.revoked()?;
        }
    }

    /// Waits for an errand at most `limit`, still hearing everyone.
    fn attend<T>(&mut self, errand: &Errand<T>, limit: Duration) -> Result<T, Fail> {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(answer) = errand.take().map_err(|why| Fail::Refused(RefusalCode::Policy, why))? {
                return Ok(answer);
            }
            if Instant::now() >= deadline {
                return refused(RefusalCode::Policy, "the accessibility tree did not answer in time");
            }
            self.poll(Some(GLANCE));
            self.revoked()?;
        }
    }
}

/// Input under the job's lease, on the desktop its act was judged on.
struct Aimed<'a> {
    ctl: &'a mut Ctl,
    meta: &'a mut dyn Metadata,
    seen: &'a Observation,
    /// Whether keys go out, to whatever has the focus.
    keys: bool,
}

impl Control for Aimed<'_> {
    fn now_ms(&self) -> u64 {
        now_ms()
    }

    fn wait(&mut self, until_ms: u64) -> Result<(), Interrupt> {
        self.ctl.listen(until_ms)
    }

    fn aim(&mut self) -> Result<(), ActError> {
        let now = look(self.meta)?;
        Ok(self.seen.unchanged(&now, self.keys)?)
    }
}

struct Observation {
    stamp: ObservationStamp,
    raster: Option<Raster>,
    targets: Vec<Target>,
    /// Other programs' layers then.
    layers: Vec<LayerSnap>,
    excluded_apps: Vec<String>,
    excluded_layers: Vec<String>,
}

impl Observation {
    /// Refuses when `now` is not the desktop observed. `keys` go wherever the focus is.
    fn unchanged(&self, now: &Snapshot, keys: bool) -> Result<(), Fail> {
        private(now, None, &self.excluded_apps, &self.excluded_layers)?;
        let stamp = &self.stamp;
        validate_observation_freshness(stamp, stamp.captured_at_ms, now.topology(), now.generation)
            .or_else(|code| {
                let why = match code {
                    RefusalCode::StaleGeneration => "the desktop changed since the observation",
                    _ => "windows, monitors or focus differ from the observation",
                };
                refused(code, format!("{why}; observe again"))
            })?;
        // A layer may take the keyboard, as a password prompt does, and no window list shows it.
        // The pointer is safe from one by the pixels under it.
        if keys && !now.foreign_layers().into_iter().eq(&self.layers) {
            return refused(
                RefusalCode::StaleTopology,
                "something opened or closed above the windows since the observation; observe again",
            );
        }
        Ok(())
    }
}

enum Fail {
    Refused(RefusalCode, String),
    /// Input may be stuck: the process must end.
    HeldUnknown(String),
}

impl From<(RefusalCode, String)> for Fail {
    fn from((code, why): (RefusalCode, String)) -> Self {
        Self::Refused(code, why)
    }
}

fn explain(why: Interrupt) -> (RefusalCode, &'static str) {
    match why {
        Interrupt::Disarmed => (RefusalCode::Disarmed, "the seat is disarmed"),
        Interrupt::Cancelled => (RefusalCode::Disarmed, "cancelled"),
        Interrupt::Epoch => (RefusalCode::Epoch, "another epoch is armed"),
        Interrupt::TakenOver => (RefusalCode::TakenOver, "a person took over"),
        Interrupt::Quit => (RefusalCode::Disarmed, "the seat is shutting down"),
    }
}

impl From<Interrupt> for Fail {
    fn from(why: Interrupt) -> Self {
        let (code, why) = explain(why);
        Self::Refused(code, why.to_owned())
    }
}

impl From<ActError> for Fail {
    fn from(error: ActError) -> Self {
        match error {
            ActError::Interrupted(why) => why.into(),
            ActError::Refused(code, why) => Self::Refused(code, why),
            ActError::HeldUnknown(why) => Self::HeldUnknown(why),
        }
    }
}

impl From<Fail> for ActError {
    fn from(fail: Fail) -> Self {
        match fail {
            Fail::Refused(code, why) => Self::Refused(code, why),
            Fail::HeldUnknown(why) => Self::HeldUnknown(why),
        }
    }
}

fn refused<T>(code: RefusalCode, why: impl Into<String>) -> Result<T, Fail> {
    Err(Fail::Refused(code, why.into()))
}

fn look(meta: &mut dyn Metadata) -> Result<Snapshot, Fail> {
    meta.snapshot().or_else(|e| {
        refused(
            RefusalCode::UnidentifiedWindow,
            format!("the windows on screen cannot be identified: {e}"),
        )
    })
}

/// Refuses a snapshot with an excluded or unidentified window or layer on the monitor `on`, or
/// on any.
fn private(snapshot: &Snapshot, on: Option<&str>, apps: &[String], layers: &[String]) -> Result<(), Fail> {
    for monitor in &snapshot.monitors {
        if on.is_some_and(|name| name != monitor.name) {
            continue;
        }
        // The frozen check goes by workspace; pinned, a window counts wherever its own is.
        let clients: Vec<ClientSnap> = snapshot
            .on(monitor)
            .map(|client| ClientSnap { pinned: true, ..client.clone() })
            .collect();
        check_privacy_visible(monitor, &clients, &snapshot.layers, apps, layers).or_else(|code| {
            let why = match code {
                RefusalCode::ExcludedApp => "an excluded application is on screen",
                _ => "a window on screen cannot be identified",
            };
            refused(code, why)
        })?;
    }
    Ok(())
}

/// Ends the process [`GRACE`] after its parent is gone or a signal came, if the loop is stuck
/// on a compositor that does not answer. Nothing is held then: whoever holds waits in
/// [`Ctl::listen`], which hears the same.
fn watch_over(signals: RawFd) {
    let watch = move || {
        let entry = |fd, events| libc::pollfd { fd, events, revents: 0 };
        // No events asked of stdin: only its hanging up wakes this.
        let mut fds = [entry(0, 0), entry(signals, libc::POLLIN)];
        // SAFETY: `fds` is a live array of its length.
        while unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, -1) } <= 0 {}
        std::thread::sleep(GRACE);
        // SAFETY: ends the process at once, whatever its other threads do.
        unsafe { libc::_exit(0) };
    };
    let _ = std::thread::Builder::new().name("watchdog".to_owned()).spawn(watch);
}

/// What the parent is told of a shortcut, and whether it stops everything. Only the stop
/// shortcut counts towards the double press: tapping another twice is not a stop.
fn shortcut(press: Press, escape: &mut DoubleEscape) -> (SeatEvent, bool) {
    let Press { id, pressed, at_ms } = press;
    let stops = id == ShortcutId::Stop && pressed && escape.press(at_ms);
    (SeatEvent::Shortcut { id, pressed, at_ms }, stops)
}

/// The one mapped window of the address, or else the class, `window`.
fn pick_window<'a>(now: &'a Snapshot, window: &str, excluded_apps: &[String]) -> Result<&'a ClientSnap, Fail> {
    let window = window.trim();
    let class = |c: &ClientSnap| c.class.as_deref().unwrap_or_default().trim().to_owned();
    let mapped = || now.clients.iter().filter(|c| c.mapped);
    let found = match mapped().find(|c| c.address == window) {
        Some(client) => client,
        None => {
            let mut named = mapped().filter(|c| !window.is_empty() && class(c).eq_ignore_ascii_case(window));
            match (named.next(), named.next()) {
                (Some(client), None) => client,
                (Some(_), Some(_)) => {
                    return refused(RefusalCode::Policy, "several windows have that class; name one by its address");
                }
                (None, _) => return refused(RefusalCode::Policy, "no such window"),
            }
        }
    };
    if class(found).is_empty() || found.pid.is_none() {
        return refused(RefusalCode::UnidentifiedWindow, "that window cannot be identified");
    }
    if excluded_apps.iter().any(|app| class(found).eq_ignore_ascii_case(app.trim())) {
        return refused(RefusalCode::ExcludedApp, "that application is excluded");
    }
    Ok(found)
}

struct Seat {
    ctl: Ctl,
    meta: Box<dyn Metadata>,
    a11y: Worker,
    actuator: Option<(String, Actuator<WlInput>)>,
    observations: VecDeque<Observation>,
    /// What was typed into each terminal since its last Return, by client address.
    typed: HashMap<String, String>,
    /// Where the last act left the pointer; unknown after one that did not finish.
    pointer: Option<[f32; 2]>,
    own: Own,
    frames: u64,
}

/// Runs a seat until its parent is gone or it is told to stop; the exit code.
pub fn run(config: Config, doors: Doors) -> u8 {
    let mut seat = match Seat::open(config, doors) {
        Ok(seat) => seat,
        Err((code, why)) => {
            eprintln!("rig-companion-seat: {why}");
            return code;
        }
    };
    // Unwinding drops the actuator inside `serve`'s frame or here; either way it releases.
    let served = catch_unwind(AssertUnwindSafe(|| seat.serve()));
    let mut code = served.unwrap_or_else(|_| {
        eprintln!("rig-companion-seat: panicked; releasing everything");
        1
    });
    if let Some((_, mut actuator)) = seat.actuator.take()
        && actuator.release_all().is_err()
    {
        seat.ctl.out.send(&SeatEvent::HeldUnknown);
        code = 1;
    }
    if seat.ctl.wl.sync(LAST_WORDS).is_err() {
        code = 1;
    }
    let until = now_ms() + LAST_WORDS.as_millis() as u64;
    while !seat.ctl.out.pending.is_empty() && !seat.ctl.out.broken && now_ms() < until {
        std::thread::sleep(Duration::from_millis(2));
        seat.ctl.out.push();
    }
    code
}

/// Blocks the ending signals and returns a descriptor that reads them.
fn signals() -> RawFd {
    // SAFETY: the set is initialized by sigemptyset before use; the calls take valid pointers.
    unsafe {
        let mut set = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            libc::sigaddset(&mut set, signal);
        }
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        libc::signalfd(-1, &set, libc::SFD_CLOEXEC | libc::SFD_NONBLOCK)
    }
}

/// Whether some Hyprland bind runs the registered stop shortcut.
fn stop_is_bound(hyprland: &Hyprland) -> bool {
    let binds = hyprland.query("binds").unwrap_or_default();
    binds.as_array().into_iter().flatten().any(|bind| {
        let text = |key: &str| {
            bind.get(key)
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_ascii_lowercase()
        };
        // Lua configs hide the argument behind a number, so the key stands in for it.
        text("dispatcher").contains("global")
            && (text("arg").contains("rig-companion:stop") || text("key") == "escape")
    })
}

impl Seat {
    fn open(config: Config, doors: Doors) -> Result<Self, (u8, String)> {
        let signals = signals();
        watch_over(signals);
        for fd in [0, 1] {
            // SAFETY: plain fcntl on our own standard descriptors.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFL);
                libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }
        let mut wl = Engine::connect(&config.socket).map_err(|why| (3, why))?;
        let headless = wl.headless_only();
        if !headless && !config.live {
            return Err((
                3,
                "this display has a real output; pass --live to be given a person's desktop"
                    .to_owned(),
            ));
        }
        if let Some(missing) = wl.missing() {
            return Err((4, format!("the compositor lacks {missing}")));
        }
        let mut shortcut = headless;
        let meta: Box<dyn Metadata> = if let Some(fixture) = config.fixture {
            if !headless {
                return Err((2, "--metadata-fixture needs headless outputs".to_owned()));
            }
            Box::new(Fixture(fixture))
        } else if headless {
            let socket = std::env::var_os("SWAYSOCK")
                .map_or_else(|| config.runtime.join("sway.sock"), PathBuf::from);
            match Sway::connect(&socket) {
                Ok(sway) => Box::new(sway),
                Err(_) => Box::new(Unidentified),
            }
        } else {
            let instance = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").unwrap_or_default();
            match Hyprland::connect(&config.runtime, &instance) {
                Ok(hyprland) => {
                    shortcut = wl.register_shortcuts() && stop_is_bound(&hyprland);
                    if !shortcut {
                        eprintln!(
                            "rig-companion-seat: nothing presses the stop shortcut; add a \
                             non-consuming bind of Escape to the global shortcut \
                             `rig-companion:stop` for Drive without evdev"
                        );
                    }
                    Box::new(hyprland)
                }
                Err(_) => Box::new(Unidentified),
            }
        };
        // Real devices say nothing about a headless seat.
        let monitor = match doors.monitor {
            Some(monitor) => monitor,
            None if headless => Monitor::default(),
            None => Monitor::scan(),
        };
        let mut ctl = Ctl {
            line: Vec::new(),
            out: Out {
                pending: VecDeque::new(),
                broken: false,
            },
            signals,
            wl,
            monitor,
            escape: DoubleEscape::default(),
            headless,
            shortcut,
            takeover: Takeover::None,
            armed: None,
            floor: 0,
            fence: 0,
            taken: false,
            queue: VecDeque::new(),
            job: None,
            cancelled: false,
            quit: None,
            reported_ms: 0,
            #[cfg(feature = "test-replay")]
            panic_at_ms: doors.panic_after_ms.map(|ms| now_ms() + ms),
        };
        ctl.assess();
        if ctl.takeover == Takeover::None {
            ctl.ready();
        }
        Ok(Self {
            ctl,
            meta,
            a11y: Worker::new(doors.a11y.unwrap_or_else(|| Box::<Atspi>::default())),
            actuator: None,
            observations: VecDeque::new(),
            typed: HashMap::new(),
            pointer: None,
            own: Own::default(),
            frames: 0,
        })
    }

    fn serve(&mut self) -> u8 {
        loop {
            // A disarmed seat owns no virtual device at all.
            if !matches!(self.ctl.armed, Some((_, Mode::Drive))) {
                self.actuator = None;
            }
            if let Some(code) = self.ctl.quit {
                return code;
            }
            let Some((fence, request)) = self.ctl.queue.pop_front() else {
                self.ctl.poll(None);
                continue;
            };
            match request {
                SeatRequest::Observe {
                    req,
                    scope,
                    excluded_apps,
                    excluded_layers,
                } => {
                    self.ctl.job = Some(Job { req, lease: None });
                    self.ctl.cancelled = false;
                    let seen = self.observe(req, &scope, excluded_apps, excluded_layers);
                    self.ctl.job = None;
                    self.ctl.cancelled = false;
                    match seen {
                        Ok(event) => self.ctl.out.send(&event),
                        Err(Fail::Refused(code, why)) => self.ctl.refuse(req, code, why),
                        Err(Fail::HeldUnknown(_)) => return 1,
                    }
                }
                SeatRequest::Act {
                    req,
                    epoch,
                    obs,
                    action,
                } => {
                    self.ctl.job = Some(Job { req, lease: Some((epoch, fence)) });
                    self.ctl.cancelled = false;
                    let done = self.act(&obs, &action);
                    self.ctl.job = None;
                    self.ctl.cancelled = false;
                    let clear = self.actuator.as_ref().is_none_or(|(_, a)| a.is_clear());
                    // Said only once the compositor took every release.
                    let taken = self.ctl.wl.sync(Duration::from_millis(500));
                    match (done, taken) {
                        (Ok(()), Ok(())) if clear => {
                            self.ctl.out.send(&SeatEvent::Acted {
                                req,
                                held_clear: true,
                            });
                        }
                        (Err(Fail::Refused(code, why)), Ok(())) if clear => {
                            self.ctl.refuse(req, code, why);
                        }
                        (done, taken) => {
                            let why = match done {
                                Err(Fail::HeldUnknown(why)) => why,
                                _ => taken.err().unwrap_or_default(),
                            };
                            eprintln!("rig-companion-seat: what is held is unknown: {why}");
                            self.ctl.out.send(&SeatEvent::HeldUnknown);
                            return 1;
                        }
                    }
                }
                SeatRequest::Focus { req, epoch, window, excluded_apps } => {
                    self.ctl.job = Some(Job { req, lease: Some((epoch, fence)) });
                    self.ctl.cancelled = false;
                    let focused = self.focus(req, &window, &excluded_apps);
                    self.ctl.job = None;
                    self.ctl.cancelled = false;
                    match focused {
                        Ok(event) => self.ctl.out.send(&event),
                        Err(Fail::Refused(code, why)) => self.ctl.refuse(req, code, why),
                        Err(Fail::HeldUnknown(_)) => return 1,
                    }
                }
                _ => {}
            }
        }
    }

    /// Focuses `window` and answers once the compositor says it has the focus.
    fn focus(&mut self, req: u64, window: &str, excluded_apps: &[String]) -> Result<SeatEvent, Fail> {
        self.ctl.revoked()?;
        let mode = self.ctl.armed.map_or(Mode::Guide, |(_, mode)| mode);
        if mode == Mode::Guide {
            return refused(RefusalCode::Mode, "not allowed in guide mode");
        }
        let now = look(&mut *self.meta)?;
        let client = pick_window(&now, window, excluded_apps)?.clone();
        self.meta.focus(&client.address).or_else(|e| {
            refused(RefusalCode::Policy, format!("the compositor did not focus the window: {e}"))
        })?;
        let until = Instant::now() + FOCUS;
        loop {
            let now = look(&mut *self.meta)?;
            if now.focus.as_deref() == Some(client.address.as_str()) {
                let own = now.own(&self.own.pids(), self.ctl.headless).contains(&client.address);
                return Ok(SeatEvent::Focused {
                    req,
                    title: self.meta.title(&client.address).unwrap_or_default(),
                    class: client.class.unwrap_or_default(),
                    address: client.address,
                    own,
                });
            }
            if Instant::now() >= until {
                return refused(RefusalCode::FocusUnknown, "the window did not take the focus");
            }
            self.ctl.listen(now_ms() + 20)?;
        }
    }

    fn observe(
        &mut self,
        req: u64,
        scope: &Scope,
        excluded_apps: Vec<String>,
        excluded_layers: Vec<String>,
    ) -> Result<SeatEvent, Fail> {
        let policy = |why: String| Fail::Refused(RefusalCode::Policy, why);
        let before = look(&mut *self.meta)?;
        let no_monitor = || policy("no such monitor".to_owned());
        let whole = |rect: Rect| [rect.x, rect.y, rect.w, rect.h].map(|v| v.floor() as i32);
        let mut window_only = None;
        let (monitor, wanted) = match scope {
            Scope::Monitor { monitor, region } => {
                let monitor = before.monitor(monitor.as_deref()).ok_or_else(no_monitor)?;
                let [x, y, w, h] = whole(logical(monitor));
                let wanted = region.map_or([x, y, w, h], |region| {
                    let [rx, ry, rw, rh] = region.map(|v| i32::try_from(v).unwrap_or(i32::MAX));
                    [x.saturating_add(rx), y.saturating_add(ry), rw, rh]
                });
                (monitor, wanted)
            }
            Scope::Window { window } => {
                let client = match window {
                    Some(address) => before.visible().find(|c| c.address == *address),
                    None => before.focused(),
                }
                .ok_or_else(|| policy("no such window on screen".to_owned()))?;
                let monitor = before
                    .monitors
                    .iter()
                    .find(|m| Snapshot::shows(m, client))
                    .ok_or_else(no_monitor)?;
                window_only = Some(client.address.as_str());
                let [w, h] = client.size.map(|v| i32::try_from(v).unwrap_or(i32::MAX));
                (monitor, [client.at[0], client.at[1], w, h])
            }
            Scope::Elements => {
                let monitor = before.monitor(None).ok_or_else(no_monitor)?;
                (monitor, whole(logical(monitor)))
            }
        };
        // Clipped to the monitor.
        let [mx, my, mw, mh] = whole(logical(monitor));
        let [x, y, w, h] = wanted;
        let (left, top) = (x.max(mx), y.max(my));
        let right = x.saturating_add(w).min(mx + mw);
        let bottom = y.saturating_add(h).min(my + mh);
        if right <= left || bottom <= top {
            return Err(policy("the region is off the monitor".to_owned()));
        }
        let (name, scale) = (monitor.name.clone(), monitor.scale_milli);
        let (transform, elements_only) = (monitor.transform, matches!(scope, Scope::Elements));
        // Elements come from every monitor, pixels from one.
        let on = (!elements_only).then_some(name.as_str());
        private(&before, on, &excluded_apps, &excluded_layers)?;

        // Only what this observation shows, and was just checked, is asked for its elements.
        let own = before.own(&self.own.pids(), self.ctl.headless);
        let asked: Vec<&ClientSnap> = match (elements_only, window_only) {
            (true, _) => before.visible().collect(),
            (_, Some(address)) => before.clients.iter().filter(|c| c.address == address).collect(),
            _ => before.on(monitor).collect(),
        };
        let asked_addrs: Vec<String> = asked.iter().map(|c| c.address.clone()).collect();
        // The tree is a process's, not a window's: a process with an excluded window anywhere
        // is not asked, and for a picture, neither is one whose other windows are not in it.
        let windows: Vec<Window> = asked
            .into_iter()
            .filter(|client| !own.contains(&client.address))
            .filter_map(|client| {
                let mut of_process = before.clients.iter().filter(|c| c.mapped && c.pid == client.pid);
                let alone = of_process.clone().count() == 1;
                let excluded = of_process.any(|c| {
                    let class = c.class.as_deref().unwrap_or_default().trim();
                    excluded_apps.iter().any(|app| class.eq_ignore_ascii_case(app.trim()))
                });
                (!excluded && (alone || elements_only)).then(|| Window { client: client.clone(), alone })
            })
            .collect();
        let captured_at_ms = now_ms();
        let raster = if elements_only {
            None
        } else {
            let area = [left - mx, top - my, right - left, bottom - top];
            let raster = self.ctl.capture(&name, area, RefusalCode::Policy)?;
            Some(raster.shrink(scale / 1000))
        };
        // Names under the pointer only when the applications give them quickly.
        let limit = Duration::from_millis(if elements_only { 2_000 } else { 350 });
        let errand = self.a11y.send(move |a11y, leash| a11y.elements(&windows, limit, leash));
        let listed = self.ctl.attend(&errand, limit + Duration::from_millis(500));
        self.ctl.revoked()?;
        let targets = match listed.and_then(|listed| listed.map_err(policy)) {
            Err(_) if !elements_only => Vec::new(),
            listed => listed?,
        };

        let after = look(&mut *self.meta)?;
        private(&after, on, &excluded_apps, &excluded_layers)?;
        if after.generation != before.generation
            || after.topology() != before.topology()
            || after.foreign_layers() != before.foreign_layers()
        {
            return refused(
                RefusalCode::StaleTopology,
                "the desktop changed while it was observed; observe again",
            );
        }
        let png_b64 = match &raster {
            Some(raster) => base64::engine::general_purpose::STANDARD
                .encode(raster.png().map_err(policy)?),
            None => String::new(),
        };
        if png_b64.len() > MAX_SEAT_LINE_BYTES / 2 {
            return Err(policy("the capture is too large; observe a region".to_owned()));
        }
        self.frames += 1;
        let source = Rect {
            x: left as f32,
            y: top as f32,
            w: (right - left) as f32,
            h: (bottom - top) as f32,
        };
        // Never disclose an excluded or out-of-scope window's class/address in focus metadata.
        let focus = after.focused_id().filter(|focused| {
            let excluded = excluded_apps
                .iter()
                .any(|app| focused.class.trim().eq_ignore_ascii_case(app.trim()));
            let in_scope = on.is_none() || asked_addrs.iter().any(|addr| addr == &focused.address);
            !excluded && in_scope
        });
        let stamp = ObservationStamp {
            obs: format!("o{}-{}", std::process::id(), self.frames),
            frame_seq: self.frames,
            generation: after.generation,
            captured_at_ms,
            monitor: name,
            source,
            raster: raster.as_ref().map_or([0, 0], |r| [r.width, r.height]),
            scale: scale as f32 / 1000.0,
            transform,
            topology: after.topology(),
            focus,
        };
        let elements = targets.iter().map(|t| t.element.clone()).collect();
        self.observations.push_back(Observation {
            stamp: stamp.clone(),
            raster,
            targets,
            layers: after.foreign_layers().into_iter().cloned().collect(),
            excluded_apps,
            excluded_layers,
        });
        while self.observations.len() > KEPT_OBSERVATIONS {
            self.observations.pop_front();
        }
        Ok(SeatEvent::Observed {
            req,
            stamp,
            png_b64,
            elements,
        })
    }

    fn act(&mut self, obs: &str, action: &Action) -> Result<(), Fail> {
        self.ctl.revoked()?;
        let mode = self.ctl.armed.map_or(Mode::Guide, |(_, mode)| mode);
        check_mode_action(mode, action).or_else(|code| {
            let why = match code {
                RefusalCode::HoldTooLong => "holds are capped at 1000 ms".to_owned(),
                _ => format!("not allowed in {mode:?} mode").to_lowercase(),
            };
            refused(code, why)
        })?;
        if mode == Mode::Drive {
            match self.ctl.takeover {
                Takeover::None => {
                    return refused(
                        RefusalCode::Mode,
                        "Drive needs a way for the person to take over: readable evdev or a bound stop shortcut",
                    );
                }
                Takeover::ShortcutOnly
                    if matches!(action, Action::Hold { hold_ms, .. } if *hold_ms > HOLD_DEFAULT_MS) =>
                {
                    return refused(
                        RefusalCode::HoldTooLong,
                        "holds are capped at 250 ms while physical input cannot be heard",
                    );
                }
                _ => {}
            }
        }
        let chord = match action {
            Action::Key { keys } => Some(keys),
            Action::Hold { keys, button, .. } if button.is_none() || !keys.is_empty() => Some(keys),
            _ => None,
        }
        .map(|keys| resolve_keys(keys))
        .transpose()
        .or_else(|why| refused(RefusalCode::Policy, why))?;

        // A held button has no place in the request. It belongs where the last act left the
        // pointer, and the pointer is put back there; a person may have moved it since.
        let pointer = match action {
            Action::Hold { button: Some(_), .. } => {
                let at = self.pointer.or_else(|| self.meta.pointer());
                if at.is_none() {
                    return refused(RefusalCode::Policy, "where the pointer is, is unknown; move it first");
                }
                at
            }
            _ => None,
        };

        let now = look(&mut *self.meta)?;
        let Some(seen) = self.observations.iter().position(|o| o.stamp.obs == obs) else {
            return refused(
                RefusalCode::StaleAge,
                format!("observation `{obs}` is not among the latest; observe again"),
            );
        };
        self.check_fresh(seen, &now)?;
        let typing = self.judge(seen, &now, action, chord.as_ref(), pointer)?;

        // Judging took time, for the focus is looked for in the application's own tree. What
        // follows asks about the desktop once more, right before it does anything.
        self.ctl.listen(now_ms())?;
        let (done, typed) = match action {
            Action::ElementPress { element } => (self.element(seen, *element, Verb::Press), usize::MAX),
            Action::ElementFocus { element } => (self.element(seen, *element, Verb::Focus), usize::MAX),
            Action::ElementType { element, text } => {
                let done = self.element(seen, *element, Verb::Type(text.clone()));
                let typed = if done.is_ok() { usize::MAX } else { 0 };
                (done, typed)
            }
            _ => {
                self.check_patch(seen, action, pointer)?;
                let before = self.actuator.as_ref().map_or(0, |(_, a)| a.presses());
                let done = self.drive(seen, &now, action, chord.as_ref(), pointer);
                let after = self.actuator.as_ref().map_or(before, |(_, a)| a.presses());
                // Cut short, what was typed so far is still on the line.
                (done, after.saturating_sub(before))
            }
        };
        if let Some((client, text)) = typing {
            let line = self.typed.entry(client).or_default();
            match action {
                Action::Type { .. } => {
                    let chars = KeymapState::validate_text(&text).unwrap_or_default();
                    line.extend(chars.iter().take(typed));
                }
                _ if typed > 0 => line.push_str(&text),
                _ => {}
            }
            if let Some(end) = line.rfind(['\n', '\r']) {
                line.drain(..=end);
            }
        }
        done
    }

    fn check_fresh(&self, seen: usize, now: &Snapshot) -> Result<(), Fail> {
        let Some(seen) = self.observations.get(seen) else {
            return refused(RefusalCode::StaleAge, "no such observation");
        };
        if now_ms().saturating_sub(seen.stamp.captured_at_ms) > OBSERVATION_MAX_AGE_MS {
            return refused(RefusalCode::StaleAge, "the observation is over 30 s old; observe again");
        }
        seen.unchanged(now, false)
    }

    /// Applies the frozen policy to live facts. Returns what the act types into a terminal.
    fn judge(
        &mut self,
        seen: usize,
        now: &Snapshot,
        action: &Action,
        chord: Option<&Chord>,
        pointer: Option<[f32; 2]>,
    ) -> Result<Option<(String, String)>, Fail> {
        let element = match action {
            Action::ElementPress { element }
            | Action::ElementFocus { element }
            | Action::ElementType { element, .. } => {
                let target = self.target(seen, *element)?;
                Some((target.client.clone(), target.element.clone()))
            }
            _ => None,
        };
        let points: Vec<[f32; 2]> = match *action {
            Action::Move { x, y } | Action::Click { x, y, .. } | Action::Scroll { x, y, .. } => {
                vec![[x, y]]
            }
            Action::Drag { from, to, .. } => vec![from, to],
            _ => pointer.into_iter().collect(),
        };
        // Where keys go, whatever a button is held on beside them.
        let keys = chord.is_some() || matches!(action, Action::Type { .. });
        let focused = now.focused().filter(|_| keys);
        let mut clients: Vec<&ClientSnap> = points.iter().flat_map(|&at| now.at(at)).collect();
        if let Some((client, _)) = &element {
            clients.extend(now.clients.iter().filter(|c| c.address == *client));
        }
        clients.extend(focused);
        let own = now.own(&self.own.pids(), self.ctl.headless);
        let terminal = |c: &ClientSnap| is_terminal(c.class.as_deref().unwrap_or_default());
        let mut facts = TargetFacts {
            is_own_terminal: clients.iter().any(|c| own.contains(&c.address)),
            focus_known: if keys { focused.is_some() } else { element.is_none() || !clients.is_empty() },
            is_terminal: clients.iter().any(|c| terminal(c)),
            ..TargetFacts::default()
        };
        if let Some((_, element)) = &element {
            facts.is_password_field = element.sensitive;
            facts.is_terminal |= element.role == "terminal";
            facts.target_label = Some(element.name.clone());
        }
        if let Some(client) = focused.cloned() {
            let plain = terminal(&client) || self.ctl.headless;
            let errand = self.a11y.send(move |a11y, leash| a11y.focus(&client, leash));
            let field = self.ctl.attend(&errand, Duration::from_millis(1_500));
            self.ctl.revoked()?;
            match field.unwrap_or(FocusField::Unseen) {
                FocusField::Password => facts.is_password_field = true,
                FocusField::Plain => {}
                // A terminal is known by its class. Anything else that hides its focus may be
                // showing a password prompt, which nobody can on a headless output.
                FocusField::Unseen => facts.focus_known = plain,
            }
        }
        // Keys that type are judged as the text they type.
        let text = match (action, chord) {
            (Action::Type { text } | Action::ElementType { text, .. }, _) => Some(text.clone()),
            (_, Some(chord)) if is_return(&chord.names) => Some("\n".to_owned()),
            (_, Some(chord)) if chord.mods & !MOD_SHIFT == 0 => Some(
                chord
                    .codes
                    .iter()
                    .filter_map(|&code| typed_char(code, chord.mods & MOD_SHIFT != 0))
                    .collect(),
            ),
            _ => None,
        };
        let client = focused.or(clients.first().copied()).map(|c| c.address.clone()).unwrap_or_default();
        if facts.is_terminal {
            facts.terminal_line_prefix = self.typed.get(&client).cloned().unwrap_or_default();
        }
        let judged = match (action, chord) {
            (Action::Key { .. }, Some(chord)) => Action::Key {
                keys: chord.names.clone(),
            },
            (Action::Hold { button, hold_ms, .. }, Some(chord)) => Action::Hold {
                keys: chord.names.clone(),
                button: *button,
                hold_ms: *hold_ms,
            },
            _ => action.clone(),
        };
        let config = PolicyConfig::default();
        // The plugin asks the person what must be asked; only a denial counts here.
        let mut verdict = shared::judge(&judged, &facts, &[], &config);
        if let Some(text) = &text {
            let typed = Action::Type { text: text.clone() };
            verdict = verdict.max(shared::judge(&typed, &facts, &[], &config));
        }
        if verdict == Verdict::Deny {
            let (code, why) = if facts.is_own_terminal {
                (RefusalCode::OwnTerminal, "that is the agent's own terminal")
            } else if !facts.focus_known {
                (RefusalCode::FocusUnknown, "what has the keyboard focus is unknown")
            } else if facts.is_password_field {
                (RefusalCode::PasswordField, "the focus is on a password field")
            } else {
                (RefusalCode::Policy, "the policy forbids that command")
            };
            return refused(code, why);
        }
        Ok(text.filter(|_| facts.is_terminal).map(|text| (client, text)))
    }

    fn target(&self, seen: usize, id: u32) -> Result<&Target, Fail> {
        self.observations
            .get(seen)
            .and_then(|o| o.targets.iter().find(|t| t.element.id == id))
            .ok_or_else(|| {
                Fail::Refused(
                    RefusalCode::StaleGeneration,
                    format!("the observation has no element #{id}"),
                )
            })
    }

    fn element(&mut self, seen: usize, id: u32, verb: Verb) -> Result<(), Fail> {
        let target = self.target(seen, id)?.clone();
        let now = look(&mut *self.meta)?;
        if let Some(seen) = self.observations.get(seen) {
            seen.unchanged(&now, false)?;
        }
        let errand = self.a11y.send(move |a11y, leash| a11y.act(&target, &verb, leash));
        let stopped = match self.ctl.attend(&errand, Duration::from_secs(4)) {
            Ok(done) => return Ok(done?),
            Err(stopped) => stopped,
        };
        // What was already asked of the application may still happen: say so if it did.
        errand.call_off();
        let until = now_ms() + 1_000;
        while self.ctl.quit.is_none() && now_ms() < until {
            match errand.take() {
                Ok(None) => self.ctl.poll(Some(GLANCE)),
                Ok(Some(Ok(()))) => return Ok(()),
                _ => break,
            }
        }
        Err(stopped)
    }

    /// Compares the pixels around where the pointer will press with those observed.
    fn check_patch(&mut self, seen: usize, action: &Action, pointer: Option<[f32; 2]>) -> Result<(), Fail> {
        let points: &[[f32; 2]] = match (action, pointer) {
            (Action::Click { x, y, .. } | Action::Scroll { x, y, .. }, _) => &[[*x, *y]],
            (Action::Move { x, y }, _) => &[[*x, *y]],
            (Action::Drag { from, to, .. }, _) => &[*from, *to],
            (Action::Hold { button: Some(_), .. }, Some(at)) => &[at],
            _ => return Ok(()),
        };
        let presses = !matches!(action, Action::Move { .. });
        let Some(observation) = self.observations.get(seen) else {
            return refused(RefusalCode::StaleAge, "no such observation");
        };
        let source = observation.stamp.source;
        if let Some([x, y]) = points
            .iter()
            .find(|[x, y]| !(x.is_finite() && y.is_finite() && source.contains(*x, *y)))
        {
            return refused(
                RefusalCode::Policy,
                format!("[{x}, {y}] is outside what was observed"),
            );
        }
        let Some(raster) = observation.raster.as_ref() else {
            return refused(
                RefusalCode::StalePixels,
                "that observation has no pixels; observe the monitor or window first",
            );
        };
        if !presses {
            return Ok(());
        }
        let monitor = &observation.stamp.monitor;
        let factor = observation.stamp.scale.floor() as u32;
        let origin = self
            .meta
            .snapshot()
            .ok()
            .and_then(|now| now.monitor(Some(monitor)).map(logical));
        let Some(origin) = origin else {
            return refused(RefusalCode::StaleTopology, "the monitor is gone");
        };
        for &[x, y] in points {
            let left = (x - PATCH).max(source.x).floor();
            let top = (y - PATCH).max(source.y).floor();
            let right = (x + PATCH).min(source.x + source.w).floor();
            let bottom = (y + PATCH).min(source.y + source.h).floor();
            let area = [left - origin.x, top - origin.y, right - left, bottom - top];
            let live = self
                .ctl
                .capture(monitor, area.map(|v| v as i32), RefusalCode::StalePixels)?
                .shrink(factor);
            // Each live pixel's centre, looked up where the observation had it.
            let mut changed = 0;
            for py in 0..live.height {
                for px in 0..live.width {
                    let at = |p: u32, size: u32, start: f32, span: f32| {
                        start + (p as f32 + 0.5) * span / size as f32
                    };
                    let gx = at(px, live.width, left, right - left) - source.x;
                    let gy = at(py, live.height, top, bottom - top) - source.y;
                    let old = raster.pixel(
                        (gx * raster.width as f32 / source.w) as u32,
                        (gy * raster.height as f32 / source.h) as u32,
                    );
                    let same = old.zip(live.pixel(px, py)).is_some_and(|(old, new)| {
                        old.iter().zip(new).all(|(a, b)| a.abs_diff(b) <= PATCH_CHANNEL)
                    });
                    changed += usize::from(!same);
                }
            }
            let total = (live.width * live.height).max(1) as usize;
            if changed * 100 > total * PATCH_PERCENT {
                return refused(
                    RefusalCode::StalePixels,
                    format!("what is at [{x}, {y}] changed since the observation; observe again"),
                );
            }
        }
        Ok(())
    }

    fn drive(
        &mut self,
        seen: usize,
        now: &Snapshot,
        action: &Action,
        chord: Option<&Chord>,
        pointer: Option<[f32; 2]>,
    ) -> Result<(), Fail> {
        let output = self
            .observations
            .get(seen)
            .map(|o| o.stamp.monitor.clone())
            .unwrap_or_default();
        let (headless, live) = (self.ctl.headless, self.ctl.wl.headless_only());
        if headless && !live {
            return refused(RefusalCode::Policy, "a real output joined a headless seat");
        }
        if self.actuator.as_ref().is_none_or(|(on, _)| *on != output) {
            self.actuator = None;
            let Some(area) = now.monitor(Some(&output)).map(logical) else {
                return refused(RefusalCode::StaleTopology, "the monitor is gone");
            };
            let input = self
                .ctl
                .wl
                .devices(&output, area)
                .map_err(|why| Fail::Refused(RefusalCode::Policy, why))?;
            self.actuator = Some((output, Actuator::new(input)));
        }
        let Some((_, actuator)) = &mut self.actuator else {
            return refused(RefusalCode::Policy, "no virtual input");
        };
        let Some(seen) = self.observations.get(seen) else {
            return refused(RefusalCode::StaleAge, "no such observation");
        };
        let keys = chord.is_some() || matches!(action, Action::Type { .. });
        let (ctl, meta) = (&mut self.ctl, &mut *self.meta);
        let ctl = &mut Aimed { ctl, meta, seen, keys };
        // Where the act leaves the pointer, if it moves it and finishes.
        let left_at = match *action {
            Action::Move { x, y } | Action::Click { x, y, .. } | Action::Scroll { x, y, .. } => Some([x, y]),
            Action::Drag { to, .. } => Some(to),
            _ => pointer,
        };
        if left_at.is_some() {
            self.pointer = None;
        }
        match action {
            Action::Move { x, y } => actuator.motion(ctl, [*x, *y]),
            Action::Click {
                x,
                y,
                button,
                clicks,
            } => actuator.click(ctl, [*x, *y], *button, (*clicks).clamp(1, 3)),
            Action::Drag { from, to, button } => actuator.drag(ctl, *from, *to, *button),
            Action::Scroll {
                x,
                y,
                direction,
                amount,
            } => actuator.scroll(ctl, [*x, *y], *direction, (*amount).clamp(1, 50)),
            Action::Type { text } => actuator.type_text(ctl, text),
            Action::Key { .. } => match chord {
                Some(chord) => actuator.tap(ctl, chord),
                None => Ok(()),
            },
            Action::Hold {
                button, hold_ms, ..
            } => actuator.hold(ctl, chord, button.zip(pointer), *hold_ms),
            Action::ElementPress { .. }
            | Action::ElementFocus { .. }
            | Action::ElementType { .. } => Ok(()),
        }?;
        self.pointer = left_at.or(self.pointer);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
