//! The real seat binaries against a private headless Sway, judged by the grader's own Wayland
//! witness: what counts is what an independent client received.

#[allow(dead_code)]
#[path = "../../rig-companion-grader/src/sway.rs"]
mod sway;
#[allow(dead_code, clippy::all)]
#[path = "../../rig-companion-grader/src/wl_harness.rs"]
mod wl_harness;

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use rig_companion_proto::hud::{Mode, Rect};
use rig_companion_proto::seat::{
    Action, ClientSnap, DisarmReason, Element, LayerSnap, MonitorSnap, MouseButton,
    ObservationStamp, PhysicalKind, RefusalCode, Scope, ScrollDir, SeatEvent, SeatRequest,
    Takeover, TakeoverSource,
};
use rig_companion_seat::meta::Snapshot;
use sway::{HeadlessSway, OUTPUT_H, OUTPUT_W};
use wl_harness::{SurfaceKind, WaylandHarness};

const SEAT: &str = env!("CARGO_BIN_EXE_rig-companion-seat");
const TESTKIT: &str = env!("CARGO_BIN_EXE_rig-companion-seat-testkit");
const USB: &str = "/sys/devices/pci0000:00/0000:00:14.0/usb1/1-2/input/input5/event5";
const FORWARD: &str = "import subprocess,sys
p=subprocess.Popen(sys.argv[1:],stdin=subprocess.PIPE)
print(p.pid,file=sys.stderr,flush=True)
for l in sys.stdin.buffer:
    p.stdin.write(l); p.stdin.flush()";

struct Seat {
    child: Child,
    stdin: Option<ChildStdin>,
    events: Receiver<(Instant, SeatEvent)>,
    req: u64,
}

impl Seat {
    fn start(sway: &HeadlessSway, program: &[&str], args: &[&str]) -> (Self, Takeover) {
        let mut command = Command::new(program[0]);
        command.args(&program[1..]).args(args);
        sway.apply_env(&mut command);
        command.env("SWAYSOCK", &sway.sway_sock);
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let (tx, events) = channel();
        let out = BufReader::new(child.stdout.take().unwrap());
        std::thread::spawn(move || {
            for line in out.lines().map_while(Result::ok) {
                let event = serde_json::from_str(&line).expect("protocol JSON");
                if tx.send((Instant::now(), event)).is_err() {
                    break;
                }
            }
        });
        let stdin = child.stdin.take();
        let mut seat = Self { child, stdin, events, req: 0 };
        let ready = seat.next(|e| matches!(e, SeatEvent::Ready { .. }).then_some(e.clone())).1;
        let SeatEvent::Ready { takeover, headless_only: true } = ready else {
            panic!("{ready:?}")
        };
        (seat, takeover)
    }

    fn send(&mut self, request: &SeatRequest) {
        let line = serde_json::to_string(request).unwrap();
        writeln!(self.stdin.as_mut().unwrap(), "{line}").unwrap();
    }

    fn next<T>(&mut self, pick: impl Fn(&SeatEvent) -> Option<T>) -> (Instant, T) {
        let deadline = Instant::now() + Duration::from_secs(8);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let (at, event) = self.events.recv_timeout(left).expect("an event from the seat");
            if let Some(found) = pick(&event) {
                return (at, found);
            }
        }
    }

    fn arm(&mut self, epoch: u64, mode: Mode) {
        self.send(&SeatRequest::Arm { epoch, mode });
    }

    fn observe(&mut self, scope: Scope, excluded: &[&str]) -> Result<(ObservationStamp, String, Vec<Element>), RefusalCode> {
        self.req += 1;
        let id = self.req;
        self.send(&SeatRequest::Observe {
            req: id,
            scope,
            excluded_apps: excluded.iter().map(|s| (*s).to_owned()).collect(),
            excluded_layers: vec!["swaync*".to_owned()],
        });
        self.next(|e| match e {
            SeatEvent::Observed { req, stamp, png_b64, elements } if *req == id => {
                Some(Ok((stamp.clone(), png_b64.clone(), elements.clone())))
            }
            SeatEvent::Refused { req, code, why } if *req == id => {
                println!("observe refused: {why}");
                Some(Err(*code))
            }
            _ => None,
        })
        .1
    }

    fn screen(&mut self) -> String {
        self.observe(monitor(), &[]).unwrap().0.obs
    }

    fn post(&mut self, epoch: u64, obs: &str, action: Action) -> u64 {
        self.req += 1;
        self.send(&SeatRequest::Act { req: self.req, epoch, obs: obs.to_owned(), action, approved: false });
        self.req
    }

    fn answer(&mut self, id: u64) -> Result<(), RefusalCode> {
        self.next(|e| match e {
            SeatEvent::Acted { req, held_clear: true } if *req == id => Some(Ok(())),
            SeatEvent::Refused { req, code, .. } if *req == id => Some(Err(*code)),
            _ => None,
        })
        .1
    }

    fn act(&mut self, epoch: u64, obs: &str, action: Action) -> Result<(), RefusalCode> {
        let id = self.post(epoch, obs, action);
        self.answer(id)
    }

    fn exit_code(&mut self, within: Duration) -> Option<i32> {
        let deadline = Instant::now() + within;
        while Instant::now() < deadline {
            if let Ok(Some(status)) = self.child.try_wait() {
                return status.code();
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        None
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        self.stdin = None;
        if self.exit_code(Duration::from_secs(1)).is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn monitor() -> Scope {
    Scope::Monitor { monitor: None, region: None }
}

fn click(x: f32, y: f32) -> Action {
    Action::Click { x, y, button: MouseButton::Left, clicks: 1 }
}

fn shift(hold_ms: u32) -> Action {
    Action::Hold { keys: vec!["KEY_LEFTSHIFT".into()], button: None, hold_ms }
}

fn desk(tag: &str) -> (HeadlessSway, WaylandHarness) {
    let sway = HeadlessSway::start(tag).unwrap();
    let mut witness = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H).unwrap();
    witness.click_at(300, 300).unwrap();
    witness.take_clicks();
    witness.reset_keyboard_log();
    (sway, witness)
}

/// A FIFO of raw evdev records.
fn fifo(sway: &HeadlessSway) -> (PathBuf, File) {
    let path = sway.root.join("evdev");
    assert!(Command::new("mkfifo").arg(&path).status().unwrap().success());
    let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
    (path, file)
}

fn record(file: &mut File, events: &[(u16, u16, i32)]) {
    for &(kind, code, value) in events {
        let at = rig_companion_seat::now_ms();
        let mut bytes = Vec::new();
        bytes.extend((at as i64 / 1000).to_ne_bytes());
        bytes.extend((at as i64 % 1000 * 1000).to_ne_bytes());
        bytes.extend(kind.to_ne_bytes());
        bytes.extend(code.to_ne_bytes());
        bytes.extend(value.to_ne_bytes());
        file.write_all(&bytes).unwrap();
    }
}

fn until_held(witness: &mut WaylandHarness) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while witness.keyboard_log().mods_depressed == 0 {
        assert!(Instant::now() < deadline, "the witness never saw Shift go down");
        witness.pump(Duration::from_millis(2)).unwrap();
    }
}

/// How long after `since` the witness saw Shift come up.
fn until_released(witness: &mut WaylandHarness, since: Instant) -> Duration {
    while witness.keyboard_log().mods_depressed != 0 {
        assert!(since.elapsed() < Duration::from_secs(3), "Shift is stuck");
        witness.pump(Duration::from_millis(1)).unwrap();
    }
    let took = since.elapsed();
    witness.pump(Duration::from_millis(20)).unwrap();
    let log = witness.keyboard_log();
    assert_eq!(log.keys_pressed.iter().filter(|k| **k == 42).count(), 1);
    assert_eq!(log.keys_released.iter().filter(|k| **k == 42).count(), 1);
    took
}

fn verbs() -> Vec<(&'static str, Action)> {
    let (at, left) = ([400.0, 300.0], MouseButton::Left);
    vec![
        ("element_press", Action::ElementPress { element: 1 }),
        ("element_focus", Action::ElementFocus { element: 1 }),
        ("element_type", Action::ElementType { element: 1, text: "hi".into() }),
        ("move", Action::Move { x: at[0], y: at[1] }),
        ("click", click(at[0], at[1])),
        ("drag", Action::Drag { from: at, to: [500.0, 320.0], button: left }),
        ("scroll", Action::Scroll { x: at[0], y: at[1], direction: ScrollDir::Down, amount: 2 }),
        ("type", Action::Type { text: "aé".into() }),
        ("key", Action::Key { keys: vec!["a".into()] }),
        ("hold", shift(100)),
    ]
}

/// The scripted accessibility tree, attached to the witness window.
fn elements(sway: &HeadlessSway) -> PathBuf {
    let element = |id, role: &str, name: &str, sensitive| Element {
        id,
        role: role.into(),
        name: name.into(),
        app: Some("rig-companion-witness".into()),
        bounds: Some(Rect { x: 10.0, y: 10.0, w: 80.0, h: 20.0 }),
        sensitive,
    };
    let path = sway.root.join("elements.json");
    let all = [element(1, "entry", "Search", false), element(2, "password text", "Password", true)];
    std::fs::write(&path, serde_json::to_vec(&all).unwrap()).unwrap();
    path
}

#[test]
fn g8_every_verb_in_every_mode() {
    let (sway, mut witness) = desk("seat-g8");
    let tree = elements(&sway);
    let (mut seat, _) = Seat::start(&sway, &[TESTKIT], &["--elements", tree.to_str().unwrap()]);
    let obs = seat.screen();
    assert_eq!(seat.act(1, &obs, click(400.0, 300.0)), Err(RefusalCode::Disarmed));
    let mut epoch = 0;
    for mode in [Mode::Guide, Mode::Background, Mode::Drive] {
        for (name, action) in verbs() {
            witness.reset_keyboard_log();
            witness.take_clicks();
            epoch += 1;
            seat.arm(epoch, mode);
            let obs = seat.screen();
            let got = seat.act(epoch, &obs, action.clone());
            witness.pump(Duration::from_millis(40)).unwrap();
            let allowed = match mode {
                Mode::Guide => false,
                Mode::Background => action.is_element_only(),
                Mode::Drive => true,
            };
            assert_eq!(got, if allowed { Ok(()) } else { Err(RefusalCode::Mode) }, "{mode:?} {name}");
            let touched = !witness.take_clicks().is_empty()
                || !witness.keyboard_log().keys_pressed.is_empty();
            let touches = matches!(name, "click" | "drag" | "type" | "key" | "hold");
            assert_eq!(touched, mode == Mode::Drive && touches, "{mode:?} {name}");
        }
    }
    let log = std::fs::read_to_string(tree.with_extension("log")).unwrap();
    assert_eq!(log.lines().count(), 6, "three verbs in two modes: {log}");
    epoch += 1;
    seat.arm(epoch, Mode::Background);
    let obs = seat.observe(Scope::Elements, &[]).unwrap().0.obs;
    let secret = Action::ElementType { element: 2, text: "x".into() };
    assert_eq!(seat.act(epoch, &obs, secret), Err(RefusalCode::PasswordField));
}

/// A private session bus with an accessibility bus on it.
struct Bus(Vec<Child>, String);

impl Bus {
    fn start(sway: &HeadlessSway) -> Self {
        let address = format!("unix:path={}", sway.runtime_dir.join("bus").display());
        let mut command = Command::new("dbus-daemon");
        command.args(["--session", "--nofork", "--address", &address]);
        sway.apply_env(&mut command);
        command.env("DBUS_SESSION_BUS_ADDRESS", &address);
        let child = command.stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        while !sway.runtime_dir.join("bus").exists() {
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut bus = Self(vec![child], address);
        // Started here rather than by the bus, which SELinux forbids to run them.
        let session = bus.1.clone();
        bus.run(sway, "/usr/libexec/at-spi-bus-launcher", "DBUS_SESSION_BUS_ADDRESS", &session);
        let deadline = Instant::now() + Duration::from_secs(5);
        let accessible = loop {
            let mut ask = Command::new("gdbus");
            ask.args(["call", "--address", &session, "--dest", "org.a11y.Bus"]);
            ask.args(["--object-path", "/org/a11y/bus", "--method", "org.a11y.Bus.GetAddress"]);
            let said = String::from_utf8(ask.output().unwrap().stdout).unwrap();
            if let Some(address) = said.split('\'').nth(1).filter(|a| !a.is_empty()) {
                break address.to_owned();
            }
            assert!(Instant::now() < deadline, "no accessibility bus");
            std::thread::sleep(Duration::from_millis(50));
        };
        bus.run(sway, "/usr/libexec/at-spi2-registryd", "DBUS_SESSION_BUS_ADDRESS", &accessible);
        bus
    }

    fn run(&mut self, sway: &HeadlessSway, program: &str, key: &str, address: &str) {
        let mut command = Command::new(program);
        sway.apply_env(&mut command);
        command.env(key, address).env("AT_SPI_BUS_ADDRESS", address);
        if program.ends_with("launcher") {
            command.arg("--launch-immediately").env_remove("AT_SPI_BUS_ADDRESS");
        }
        self.0.push(command.stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap());
    }

    fn dialog(&self, sway: &HeadlessSway, args: &[&str]) -> Child {
        let mut command = Command::new("zenity");
        sway.apply_env(&mut command);
        command
            .args(args)
            .env("DBUS_SESSION_BUS_ADDRESS", &self.1)
            .env("GDK_BACKEND", "wayland")
            .env("GSK_RENDERER", "cairo")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    }
}

impl Drop for Bus {
    fn drop(&mut self) {
        // SIGTERM first: the launcher ends the bus it started.
        for child in self.0.iter_mut().rev() {
            // SAFETY: an unreaped child of ours.
            unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
            std::thread::sleep(Duration::from_millis(30));
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Waits until the tree offers an element `wanted` accepts.
fn find(seat: &mut Seat, wanted: impl Fn(&Element) -> bool) -> (String, Element) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok((stamp, png, elements)) = seat.observe(Scope::Elements, &[]) {
            assert!(png.is_empty());
            if let Some(found) = elements.iter().find(|e| wanted(e)) {
                return (stamp.obs, found.clone());
            }
            assert!(Instant::now() < deadline, "not found among {elements:?}");
        }
        assert!(Instant::now() < deadline, "no elements");
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Background mode against a real GTK application on a real, private accessibility bus.
#[test]
fn background_fills_in_and_submits_a_real_dialog_without_pointer_or_keys() {
    let tools = ["/usr/bin/zenity", "/usr/bin/dbus-daemon", "/usr/libexec/at-spi-bus-launcher"];
    if !tools.iter().all(|tool| Path::new(tool).exists()) {
        println!("skipped: needs {tools:?}");
        return;
    }
    let (sway, mut witness) = desk("seat-atspi");
    let bus = Bus::start(&sway);
    let address = format!("DBUS_SESSION_BUS_ADDRESS={}", bus.1);
    let (mut seat, _) = Seat::start(&sway, &["env", &address, SEAT], &[]);
    seat.arm(1, Mode::Background);

    let dialog = bus.dialog(&sway, &["--entry", "--text=Name"]);
    let (obs, entry) = find(&mut seat, |e| e.name == "Name" && !e.role.contains("button"));
    println!("AT-SPI entry: {entry:?}");
    let text = "héllo, 世界".to_owned();
    assert_eq!(seat.act(1, &obs, Action::ElementType { element: entry.id, text }), Ok(()));
    witness.take_clicks();
    witness.reset_keyboard_log();
    let (obs, ok) = find(&mut seat, |e| e.name == "OK" && e.role.contains("button"));
    assert_eq!(seat.act(1, &obs, click(400.0, 300.0)), Err(RefusalCode::Mode));
    assert_eq!(seat.act(1, &obs, Action::ElementPress { element: ok.id }), Ok(()));
    let output = dialog.wait_with_output().unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "héllo, 世界");
    witness.pump(Duration::from_millis(50)).unwrap();
    assert!(witness.take_clicks().is_empty() && witness.keyboard_log().keys_pressed.is_empty());

    let mut dialog = bus.dialog(&sway, &["--password"]);
    let (obs, secret) = find(&mut seat, |e| !e.role.contains("button"));
    println!("AT-SPI password: {secret:?}");
    assert!(secret.sensitive);
    let typed = Action::ElementType { element: secret.id, text: "x".into() };
    assert_eq!(seat.act(1, &obs, typed), Err(RefusalCode::PasswordField));
    let _ = dialog.kill();
    let _ = dialog.wait();

    // A password entry with an innocent name: only its silence gives it away.
    let dialog = bus.dialog(&sway, &["--forms", "--add-password=Code"]);
    let (obs, code) = find(&mut seat, |e| !e.role.contains("button") && !e.role.contains("label"));
    println!("AT-SPI password in disguise: {code:?}");
    let typed = Action::ElementType { element: code.id, text: "hunter2".into() };
    assert_eq!(seat.act(1, &obs, typed), Err(RefusalCode::PasswordField));
    let (obs, ok) = find(&mut seat, |e| e.name == "OK" && e.role.contains("button"));
    assert_eq!(seat.act(1, &obs, Action::ElementPress { element: ok.id }), Ok(()));
    let output = dialog.wait_with_output().unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "", "the probe was withdrawn");
}

#[test]
fn an_observation_is_the_screen_and_a_click_lands_where_it_pointed() {
    let (sway, mut witness) = desk("seat-observe");
    let (mut seat, takeover) = Seat::start(&sway, &[SEAT], &[]);
    assert_eq!(takeover, Takeover::ShortcutOnly, "no readable evdev is said, not hidden");
    let (stamp, png, _) = seat.observe(monitor(), &[]).unwrap();
    assert_eq!(stamp.raster, [OUTPUT_W, OUTPUT_H]);
    assert_eq!(stamp.focus.as_ref().unwrap().class, "rig-companion-witness");
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD.decode(png).unwrap();
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes)).read_info().unwrap();
    let mut rgb = vec![0; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut rgb).unwrap();
    assert_eq!(rgb[..3], [0x20, 0x60, 0x80], "the witness is solid teal");

    seat.arm(1, Mode::Drive);
    witness.take_clicks();
    assert_eq!(seat.act(1, &stamp.obs, click(777.0, 333.0)), Ok(()));
    witness.pump(Duration::from_millis(40)).unwrap();
    let clicks = witness.take_clicks();
    assert_eq!(clicks.len(), 2, "{clicks:?}");
    assert!(clicks.iter().all(|c| c.surface_kind == SurfaceKind::Witness
        && (c.x - 777.0).abs() < 1.0
        && (c.y - 333.0).abs() < 1.0));
    assert_eq!(seat.act(1, &stamp.obs, click(9999.0, 1.0)), Err(RefusalCode::Policy));
    assert_eq!(seat.act(1, &stamp.obs, shift(1001)), Err(RefusalCode::HoldTooLong));
    assert_eq!(seat.act(1, &stamp.obs, shift(251)), Err(RefusalCode::HoldTooLong), "shortcut-only cap");
    assert_eq!(seat.act(1, "forged", click(1.0, 1.0)), Err(RefusalCode::StaleAge));
}

#[test]
fn g5_sigkilled_parent_releases_shift_and_leaves_no_orphan() {
    let (sway, mut witness) = desk("seat-g5");
    let (path, _keep) = fifo(&sway);
    let program = ["python3", "-c", FORWARD, TESTKIT];
    let (mut seat, takeover) = Seat::start(&sway, &program, &["--replay", path.to_str().unwrap(), USB]);
    assert_eq!(takeover, Takeover::Evdev);
    let mut pid = String::new();
    BufReader::new(seat.child.stderr.take().unwrap()).read_line(&mut pid).unwrap();
    seat.arm(1, Mode::Drive);
    let obs = seat.screen();
    seat.post(1, &obs, shift(1000));
    until_held(&mut witness);
    let killed = Instant::now();
    seat.child.kill().unwrap();
    let took = until_released(&mut witness, killed);
    println!("G5 parent SIGKILL -> KEY_LEFTSHIFT up at the witness: {took:?}");
    assert!(took < Duration::from_millis(100), "{took:?}");
    let proc = PathBuf::from("/proc").join(pid.trim());
    while proc.exists() && killed.elapsed() < Duration::from_millis(500) {
        std::thread::sleep(Duration::from_millis(2));
    }
    // A zombie waiting for init to reap it is not running.
    let state = std::fs::read_to_string(proc.join("stat")).unwrap_or_default();
    assert!(state.is_empty() || state.contains(") Z"), "orphan seat: {state}");
    println!("G5 seat gone {:?} after its parent", killed.elapsed());
}

#[test]
fn every_way_out_of_a_hold_releases_it() {
    let (sway, mut witness) = desk("seat-exits");
    let (path, mut evdev) = fifo(&sway);
    let replay = ["--replay", path.to_str().unwrap(), USB];
    let mut worst = Duration::ZERO;
    for how in [
        "expiry", "disarm", "cancel", "epoch", "guide", "garbage", "shutdown", "eof", "sigterm", "panic", "motion", "key",
        "button", "escape",
    ] {
        let mut args = replay.to_vec();
        if how == "panic" {
            args.extend(["--panic-after-ms", "700"]);
        }
        let (mut seat, _) = Seat::start(&sway, &[TESTKIT], &args);
        seat.arm(1, Mode::Drive);
        let obs = seat.screen();
        // The previous round's last taps may still be on their way.
        witness.pump(Duration::from_millis(30)).unwrap();
        witness.reset_keyboard_log();
        let hold = if how == "expiry" { 150 } else { 1000 };
        let id = seat.post(1, &obs, shift(hold));
        until_held(&mut witness);
        let since = Instant::now();
        let mut expected = Err(RefusalCode::Disarmed);
        let mut code = 0;
        match how {
            "expiry" => expected = Ok(()),
            "disarm" => seat.send(&SeatRequest::Disarm { epoch: 1, why: DisarmReason::UserStop }),
            "cancel" => seat.send(&SeatRequest::Cancel { req: id }),
            "epoch" => {
                seat.arm(2, Mode::Drive);
                expected = Err(RefusalCode::Epoch);
            }
            "guide" => {
                seat.arm(2, Mode::Guide);
                expected = Err(RefusalCode::Epoch);
            }
            "garbage" => seat.stdin.as_mut().unwrap().write_all(b"{\"t\":\"disarn\"}\n").unwrap(),
            "shutdown" => seat.send(&SeatRequest::Shutdown),
            "eof" => seat.stdin = None,
            // SAFETY: a signal to our own child.
            "sigterm" => drop(unsafe { libc::kill(seat.child.id() as i32, libc::SIGTERM) }),
            "panic" => code = 1,
            "motion" => record(&mut evdev, &[(2, 0, 10), (2, 1, 20)]),
            "key" => record(&mut evdev, &[(1, 30, 1)]),
            "button" => record(&mut evdev, &[(1, 0x110, 1)]),
            _ => record(&mut evdev, &[(1, 1, 1), (1, 1, 0), (1, 1, 1)]),
        }
        let took = until_released(&mut witness, since);
        let limit = match how {
            "expiry" => 200,
            "panic" => 800,
            _ => 100,
        };
        assert!(took < Duration::from_millis(limit), "{how}: {took:?}");
        println!("{how}: released in {took:?}");
        if limit == 100 {
            worst = worst.max(took);
        }
        match how {
            "shutdown" | "eof" | "sigterm" | "panic" => {
                assert_eq!(seat.exit_code(Duration::from_millis(500)), Some(code), "{how}");
            }
            "motion" | "key" | "button" | "escape" => {
                let source = seat.next(|e| match e {
                    SeatEvent::Takeover { source, .. } => Some(*source),
                    _ => None,
                });
                let first = match how {
                    "motion" => TakeoverSource::EvdevMotion,
                    "button" => TakeoverSource::EvdevButton,
                    _ => TakeoverSource::EvdevKey,
                };
                assert_eq!(source.1, first);
                assert_eq!(seat.answer(id), Err(RefusalCode::TakenOver));
                if how == "escape" {
                    // Already reported before the refusal, so ask again from the FIFO.
                    record(&mut evdev, &[(1, 1, 1), (1, 1, 0), (1, 1, 1)]);
                    seat.next(|e| {
                        matches!(e, SeatEvent::Takeover { source: TakeoverSource::EscapeDouble, .. })
                            .then_some(())
                    });
                }
                // Nothing resumes by itself, nor with the same epoch.
                assert_eq!(seat.act(1, &obs, shift(50)), Err(RefusalCode::TakenOver));
                seat.arm(1, Mode::Drive);
                assert_eq!(seat.act(1, &obs, shift(50)), Err(RefusalCode::TakenOver));
                seat.arm(2, Mode::Drive);
                assert_eq!(seat.act(2, &obs, shift(50)), Ok(()));
            }
            _ => assert_eq!(seat.answer(id), expected, "{how}"),
        }
    }
    println!("slowest revocation at the witness: {worst:?}");
}

#[test]
fn physical_presses_are_reported_and_forged_devices_are_not_physical() {
    let (sway, _witness) = desk("seat-evdev");
    let (path, mut evdev) = fifo(&sway);
    let path = path.to_str().unwrap().to_owned();
    let (mut seat, takeover) = Seat::start(&sway, &[TESTKIT], &["--replay", &path, USB]);
    assert_eq!(takeover, Takeover::Evdev);
    let before = rig_companion_seat::now_ms();
    record(&mut evdev, &[(1, 0x110, 1)]);
    // Disarmed: evidence for a confirmation, not a takeover.
    let at_ms = seat.next(|e| match e {
        SeatEvent::PhysicalInput { at_ms, kind: PhysicalKind::LeftButtonPress } => Some(Ok(*at_ms)),
        SeatEvent::Takeover { .. } => Some(Err(())),
        _ => None,
    });
    assert!(at_ms.1.unwrap() >= before);
    drop(seat);
    let forged = "/sys/devices/virtual/input/input9/event9";
    let (_seat, takeover) = Seat::start(&sway, &[TESTKIT], &["--replay", &path, forged]);
    assert_eq!(takeover, Takeover::ShortcutOnly);
}

#[test]
fn g6_what_changed_since_the_observation_is_never_acted_on() {
    let (sway, mut witness) = desk("seat-stale");
    let (mut seat, _) = Seat::start(&sway, &[SEAT], &[]);
    seat.arm(1, Mode::Drive);

    // Topology: another window tiles beside the witness.
    let obs = seat.screen();
    let other = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H).unwrap();
    witness.take_clicks();
    let got = seat.act(1, &obs, click(300.0, 300.0));
    assert!(matches!(got, Err(RefusalCode::StaleTopology | RefusalCode::StaleGeneration)), "{got:?}");

    // A -> B -> A: it is gone again and everything looks as before, but it happened.
    let looks = seat.observe(monitor(), &[]).unwrap().0;
    drop(other);
    witness.pump(Duration::from_millis(150)).unwrap();
    let single = seat.observe(monitor(), &[]).unwrap().0;
    assert_ne!(looks.topology, single.topology);
    let again = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H).unwrap();
    drop(again);
    witness.pump(Duration::from_millis(150)).unwrap();
    let back = seat.observe(monitor(), &[]).unwrap().0;
    assert_eq!(back.topology, single.topology);
    assert!(back.generation > single.generation);
    assert_eq!(seat.act(1, &single.obs, click(300.0, 300.0)), Err(RefusalCode::StaleGeneration));
    // Unless the person approved it, for that takes them away and back.
    seat.req += 1;
    let (req, obs, action) = (seat.req, single.obs.clone(), click(300.0, 300.0));
    seat.send(&SeatRequest::Act { req, epoch: 1, obs, action, approved: true });
    assert_eq!(seat.answer(req), Ok(()));

    // Pixels: an overlay, which no window list shows, covers the target.
    let obs = seat.screen();
    witness.map_layer_fixture(250, 250, 120, 120, false).unwrap();
    witness.take_clicks();
    assert_eq!(seat.act(1, &obs, click(300.0, 300.0)), Err(RefusalCode::StalePixels));
    assert!(witness.take_clicks().is_empty());
    // Elsewhere on the same observation nothing changed.
    assert_eq!(seat.act(1, &obs, click(900.0, 700.0)), Ok(()));
}

fn window(address: &str, class: Option<&str>, pid: Option<u32>, x: i32) -> ClientSnap {
    ClientSnap {
        address: address.into(),
        pid,
        class: class.map(str::to_owned),
        mapped: true,
        hidden: false,
        workspace: 1,
        pinned: false,
        floating: false,
        fullscreen: false,
        at: [x, 0],
        size: [500, 900],
    }
}

/// One monitor with Firefox focused on it.
fn one_window() -> Snapshot {
    Snapshot {
        monitors: vec![MonitorSnap {
            name: "HEADLESS-1".into(),
            x: 0,
            y: 0,
            width: OUTPUT_W,
            height: OUTPUT_H,
            scale_milli: 1000,
            transform: 0,
            active_workspace: 1,
            special_workspace: 0,
        }],
        clients: vec![window("0x1", Some("firefox"), Some(1), 0)],
        layers: Vec::new(),
        focus: Some("0x1".into()),
        focused_monitor: None,
        generation: 1,
    }
}

/// What the seat is told of the desktop, for layouts Sway cannot make.
struct Metadata(PathBuf);

impl Metadata {
    fn at(sway: &HeadlessSway) -> Self {
        Self(sway.root.join("meta.json"))
    }

    fn json(snapshot: &Snapshot) -> String {
        serde_json::json!({
            "monitors": snapshot.monitors, "clients": snapshot.clients, "layers": snapshot.layers,
            "focus": snapshot.focus, "generation": snapshot.generation,
        })
        .to_string()
    }

    fn write(&self, snapshot: &Snapshot) {
        let staged = self.0.with_extension("tmp");
        std::fs::write(&staged, Self::json(snapshot)).unwrap();
        std::fs::rename(staged, &self.0).unwrap();
    }

    /// A seat that is told this, and scripted elements.
    fn seat(&self, sway: &HeadlessSway, elements: &[Element]) -> (Seat, PathBuf) {
        let tree = sway.root.join("scripted.json");
        std::fs::write(&tree, serde_json::to_vec(elements).unwrap()).unwrap();
        let args = ["--metadata-fixture", self.0.to_str().unwrap(), "--elements", tree.to_str().unwrap()];
        (Seat::start(sway, &[TESTKIT], &args).0, tree)
    }
}

#[test]
fn g6_privacy_and_policy_judge_every_visible_window() {
    let (sway, _witness) = desk("seat-privacy");
    let (mut seat, _) = Seat::start(&sway, &[SEAT], &[]);
    assert_eq!(seat.observe(monitor(), &["Rig-Companion-Witness"]), Err(RefusalCode::ExcludedApp));
    drop(seat);

    let base = one_window();
    let meta = Metadata::at(&sway);
    let path = meta.0.clone();
    let write = |snapshot: &Snapshot| meta.write(snapshot);
    write(&base);
    let tree = sway.root.join("none.json");
    std::fs::write(&tree, "[]").unwrap();
    let args = ["--metadata-fixture", path.to_str().unwrap(), "--elements", tree.to_str().unwrap()];
    let (mut seat, _) = Seat::start(&sway, &[TESTKIT], &args);
    let excluded = ["keepassxc"];
    assert!(seat.observe(monitor(), &excluded).is_ok());

    let with = |client: ClientSnap| Snapshot {
        clients: base.clients.iter().cloned().chain([client]).collect(),
        ..base.clone()
    };
    // Unfocused but on screen.
    write(&with(window("0x2", Some("KeePassXC"), Some(9), 600)));
    assert_eq!(seat.observe(monitor(), &excluded), Err(RefusalCode::ExcludedApp));
    assert_eq!(seat.observe(Scope::Elements, &excluded), Err(RefusalCode::ExcludedApp));
    for nameless in [window("0x2", None, Some(9), 600), window("0x2", Some("x"), None, 600)] {
        write(&with(nameless));
        assert_eq!(seat.observe(monitor(), &excluded), Err(RefusalCode::UnidentifiedWindow));
    }
    write(&Snapshot {
        layers: vec![LayerSnap { namespace: "swaync-popup".into(), monitor: "HEADLESS-1".into(), level: 3 }],
        ..base.clone()
    });
    assert_eq!(seat.observe(monitor(), &excluded), Err(RefusalCode::ExcludedApp));
    std::fs::write(&path, "{").unwrap();
    assert_eq!(seat.observe(monitor(), &excluded), Err(RefusalCode::UnidentifiedWindow));

    // An excluded window that appears after the approval, before the act.
    write(&base);
    seat.arm(1, Mode::Drive);
    let obs = seat.observe(monitor(), &excluded).unwrap().0.obs;
    write(&with(window("0x2", Some("keepassxc"), Some(9), 600)));
    assert_eq!(seat.act(1, &obs, click(100.0, 100.0)), Err(RefusalCode::ExcludedApp));

    // Nobody has the focus.
    write(&Snapshot { focus: None, ..base.clone() });
    let obs = seat.screen();
    let typed = |text: &str| Action::Type { text: text.into() };
    assert_eq!(seat.act(1, &obs, typed("a")), Err(RefusalCode::FocusUnknown));
    // A password field has it.
    write(&base);
    let obs = seat.screen();
    let focus = tree.with_extension("focus");
    std::fs::write(&focus, "password").unwrap();
    assert_eq!(seat.act(1, &obs, typed("a")), Err(RefusalCode::PasswordField));
    assert_eq!(seat.act(1, &obs, shift(10)), Err(RefusalCode::PasswordField));
    std::fs::write(&focus, "plain").unwrap();
    assert_eq!(seat.act(1, &obs, typed("a")), Ok(()));

    // The terminal that runs this very test.
    let mut own = base.clone();
    own.clients[0].class = Some("foot".into());
    own.clients[0].pid = Some(std::process::id());
    write(&own);
    let obs = seat.screen();
    assert_eq!(seat.act(1, &obs, typed("a")), Err(RefusalCode::OwnTerminal));
    assert_eq!(seat.act(1, &obs, click(100.0, 100.0)), Err(RefusalCode::OwnTerminal));

    // Another terminal: a command is judged whole however it is split, keys included.
    own.clients[0].pid = Some(1);
    write(&own);
    let obs = seat.screen();
    assert_eq!(seat.act(1, &obs, typed("r")), Ok(()));
    assert_eq!(seat.act(1, &obs, Action::Key { keys: vec!["m".into()] }), Ok(()));
    assert_eq!(seat.act(1, &obs, typed(" -r")), Ok(()));
    assert_eq!(seat.act(1, &obs, Action::Key { keys: vec!["f".into()] }), Err(RefusalCode::Policy));
    assert_eq!(seat.act(1, &obs, typed("\n")), Ok(()));
    assert_eq!(seat.act(1, &obs, typed("f")), Ok(()), "a new line starts afresh");
}

#[test]
fn a_disarm_that_overtakes_its_arm_wins() {
    let (sway, _witness) = desk("seat-race");
    let (mut seat, _) = Seat::start(&sway, &[SEAT], &[]);
    let obs = seat.screen();
    seat.send(&SeatRequest::Disarm { epoch: 5, why: DisarmReason::UserStop });
    seat.arm(5, Mode::Drive);
    assert_eq!(seat.act(5, &obs, click(9.0, 9.0)), Err(RefusalCode::Disarmed));
    seat.arm(6, Mode::Drive);
    assert_eq!(seat.act(5, &obs, click(9.0, 9.0)), Err(RefusalCode::Epoch));
    // Queued behind another act, then stopped: never started.
    let first = seat.post(6, &obs, shift(250));
    let second = seat.post(6, &obs, click(9.0, 9.0));
    seat.send(&SeatRequest::Disarm { epoch: 6, why: DisarmReason::ConfirmOpen });
    assert_eq!(seat.answer(first), Err(RefusalCode::Disarmed));
    assert_eq!(seat.answer(second), Err(RefusalCode::Disarmed));
}

#[test]
fn the_shipped_binary_has_no_test_doors() {
    let strings = std::fs::read(SEAT).unwrap();
    let has = |needle: &[u8]| strings.windows(needle.len()).any(|w| w == needle);
    assert!(!has(b"--replay") && !has(b"--elements"));
    let refused = Command::new(SEAT).arg("--replay").env("XDG_RUNTIME_DIR", Path::new("/nowhere")).output();
    assert_eq!(refused.unwrap().status.code(), Some(2));
}

/// An excluded application on another monitor is not in the picture. Its elements must not come
/// along with it, under any scope.
#[test]
fn elements_come_only_from_what_an_observation_shows_and_checked() {
    let (sway, _witness) = desk("seat-monitors");
    let mut two = one_window();
    let second = MonitorSnap { name: "HEADLESS-2".into(), x: OUTPUT_W as i32, active_workspace: 2, ..two.monitors[0].clone() };
    two.monitors.push(second);
    let on_second = |client: ClientSnap| ClientSnap { workspace: 2, ..client };
    let right = OUTPUT_W as i32 + 10;
    two.clients.push(on_second(window("0x2", Some("org.keepassxc.KeePassXC"), Some(9), right)));
    two.clients.push(on_second(window("0x3", Some("thunderbird"), Some(10), right + 600)));
    let named = |id, name: &str, app: &str| Element {
        id,
        role: "table cell".into(),
        name: name.into(),
        app: Some(app.into()),
        bounds: None,
        sensitive: false,
    };
    let tree = [
        named(1, "Search", "firefox"),
        named(2, "Bank: hunter2", "org.keepassxc.KeePassXC"),
        named(3, "Inbox", "thunderbird"),
    ];
    let meta = Metadata::at(&sway);
    meta.write(&two);
    let (mut seat, _) = meta.seat(&sway, &tree);
    let excluded = ["org.keepassxc.KeePassXC"];
    let names = |seat: &mut Seat, scope: Scope, excluded: &[&str]| {
        let (_, _, elements) = seat.observe(scope, excluded)?;
        Ok::<_, RefusalCode>(elements.into_iter().map(|e| e.name).collect::<Vec<_>>())
    };
    let first = || Scope::Monitor { monitor: Some("HEADLESS-1".into()), region: None };
    let part = Scope::Monitor { monitor: Some("HEADLESS-1".into()), region: Some([0, 0, 100, 100]) };
    let firefox = Scope::Window { window: Some("0x1".into()) };
    for scope in [first(), part, monitor(), firefox.clone()] {
        assert_eq!(names(&mut seat, scope.clone(), &excluded), Ok(vec!["Search".into()]), "{scope:?}");
    }
    // HO-2 regression: when an excluded app on monitor 2 holds focus while observing monitor 1,
    // neither its elements nor its class/address in ObservationStamp.focus may leak.
    let mut focused_excluded = two.clone();
    focused_excluded.focus = Some("0x2".into());
    meta.write(&focused_excluded);
    let (stamp, _, elements) = seat.observe(first(), &excluded).unwrap();
    assert_eq!(stamp.focus, None, "excluded off-monitor focus must be redacted");
    assert_eq!(
        elements.into_iter().map(|e| e.name).collect::<Vec<_>>(),
        vec!["Search".to_owned()]
    );
    meta.write(&two);
    // A window's own scope names nothing of its neighbours.
    let mut side_by_side = two.clone();
    side_by_side.clients[2] = window("0x3", Some("thunderbird"), Some(10), 600);
    meta.write(&side_by_side);
    assert_eq!(names(&mut seat, firefox, &excluded), Ok(vec!["Search".into()]));
    assert_eq!(names(&mut seat, first(), &excluded), Ok(vec!["Search".into(), "Inbox".into()]));
    // Asked for the elements of everything, it is refused, not trimmed.
    assert_eq!(names(&mut seat, Scope::Elements, &excluded), Err(RefusalCode::ExcludedApp));
    assert_eq!(names(&mut seat, Scope::Elements, &[]).unwrap().len(), 3, "the control: nothing is excluded");

    // Reaching onto the captured monitor, it is in the picture.
    let mut reaching = two.clone();
    reaching.clients[1].at = [OUTPUT_W as i32 - 5, 100];
    reaching.clients[1].floating = true;
    meta.write(&reaching);
    assert_eq!(names(&mut seat, first(), &excluded), Err(RefusalCode::ExcludedApp));

    // One process with an excluded window, off screen even, and an innocent one: its tree
    // holds both, so it is not asked at all.
    let mut shared = one_window();
    shared.clients.push(ClientSnap { workspace: 5, ..window("0x2", Some("org.keepassxc.KeePassXC"), Some(1), 0) });
    meta.write(&shared);
    for scope in [first(), Scope::Elements] {
        assert_eq!(names(&mut seat, scope, &excluded), Ok(vec![]));
    }
    // Nor, for a picture, one with another window that is not in it.
    shared.clients[1].class = Some("firefox".into());
    meta.write(&shared);
    assert_eq!(names(&mut seat, first(), &excluded), Ok(vec![]));
    assert_eq!(names(&mut seat, Scope::Elements, &excluded), Ok(vec!["Search".into()]));
}

fn hold_left(hold_ms: u32) -> Action {
    Action::Hold { keys: vec![], button: Some(MouseButton::Left), hold_ms }
}

#[test]
fn a_held_button_goes_down_where_the_last_act_left_the_pointer_if_that_looks_the_same() {
    let (sway, mut witness) = desk("seat-hold");
    let (mut seat, _) = Seat::start(&sway, &[SEAT], &[]);
    seat.arm(1, Mode::Drive);
    let obs = seat.screen();
    assert_eq!(seat.act(1, &obs, hold_left(50)), Err(RefusalCode::Policy), "nowhere yet");
    assert!(witness.take_clicks().is_empty());
    assert_eq!(seat.act(1, &obs, Action::Move { x: 300.0, y: 300.0 }), Ok(()));
    // A person's mouse moved since; the hold belongs where the agent pointed.
    witness.move_pointer(900, 700).unwrap();
    assert_eq!(seat.act(1, &obs, hold_left(50)), Ok(()));
    witness.pump(Duration::from_millis(40)).unwrap();
    let clicks = witness.take_clicks();
    assert_eq!(clicks.len(), 2, "{clicks:?}");
    assert!(clicks.iter().all(|c| (c.x - 300.0).abs() < 1.0 && (c.y - 300.0).abs() < 1.0), "{clicks:?}");

    // Something opens under the pointer after the observation.
    let obs = seat.screen();
    witness.map_layer_fixture(250, 250, 120, 120, false).unwrap();
    witness.take_clicks();
    let drag = |from, to| Action::Drag { from, to, button: MouseButton::Left };
    assert_eq!(seat.act(1, &obs, hold_left(50)), Err(RefusalCode::StalePixels));
    assert_eq!(seat.act(1, &obs, drag([300.0, 300.0], [900.0, 700.0])), Err(RefusalCode::StalePixels));
    assert_eq!(seat.act(1, &obs, drag([900.0, 700.0], [300.0, 300.0])), Err(RefusalCode::StalePixels));
    witness.pump(Duration::from_millis(40)).unwrap();
    assert!(witness.take_clicks().is_empty());
    assert_eq!(seat.act(1, &obs, drag([900.0, 700.0], [950.0, 720.0])), Ok(()));
    witness.take_clicks();
    assert_eq!(seat.act(1, &obs, hold_left(50)), Ok(()), "where the drag ended");
}

#[test]
fn a_control_character_ends_the_terminals_line() {
    let (sway, _witness) = desk("seat-line");
    let mut terminal = one_window();
    terminal.clients[0].class = Some("foot".into());
    let meta = Metadata::at(&sway);
    meta.write(&terminal);
    let (mut seat, _) = meta.seat(&sway, &[]);
    seat.arm(1, Mode::Drive);
    let typed = |text: &str| Action::Type { text: text.into() };
    let key = |keys: &[&str]| Action::Key { keys: keys.iter().map(|k| (*k).to_owned()).collect() };
    let obs = seat.screen();
    for end in [&["ctrl", "j"][..], &["ctrl", "m"], &["ctrl", "shift", "j"], &["Control_L+M"], &["Return"]] {
        // The control: unended, the two halves are one forbidden command.
        assert_eq!(seat.act(1, &obs, typed("rm -r")), Ok(()));
        assert_eq!(seat.act(1, &obs, typed("f x")), Err(RefusalCode::Policy));
        assert_eq!(seat.act(1, &obs, key(end)), Ok(()));
        assert_eq!(seat.act(1, &obs, typed("f x\n")), Ok(()), "{end:?} ended the line");
    }
    assert_eq!(seat.act(1, &obs, typed("rm -r")), Ok(()));
    let held = Action::Hold { keys: vec!["ctrl".into(), "j".into()], button: None, hold_ms: 20 };
    assert_eq!(seat.act(1, &obs, held), Ok(()));
    assert_eq!(seat.act(1, &obs, typed("f x\n")), Ok(()));

    // Cut short, what was typed is still on the line, and no more than that.
    let id = seat.post(1, &obs, typed(&format!("rm -r{}", " ".repeat(300))));
    std::thread::sleep(Duration::from_millis(400));
    seat.send(&SeatRequest::Cancel { req: id });
    assert_eq!(seat.answer(id), Err(RefusalCode::Disarmed));
    assert_eq!(seat.act(1, &obs, typed("; sud")), Ok(()));
    assert_eq!(seat.act(1, &obs, typed("o x")), Err(RefusalCode::Policy));
}

fn popup(meta: &mut Snapshot) {
    meta.clients.push(window("0x9", Some("pinentry-qt"), Some(77), 600));
    meta.focus = Some("0x9".into());
}

/// Looking for the focus takes the application's time, and a prompt may open in it.
#[test]
fn what_opens_during_the_focus_walk_gets_no_key() {
    let (sway, mut witness) = desk("seat-walk");
    let meta = Metadata::at(&sway);
    let base = one_window();
    let mut prompted = base.clone();
    popup(&mut prompted);
    let mut covered = base.clone();
    covered.layers.push(LayerSnap { namespace: "gcr-prompter".into(), monitor: "HEADLESS-1".into(), level: 3 });
    meta.write(&base);
    let (mut seat, tree) = meta.seat(&sway, &[]);
    seat.arm(1, Mode::Drive);
    let acts = || {
        [
            Action::Type { text: "hunter2".into() },
            Action::Key { keys: vec!["a".into()] },
            Action::Hold { keys: vec!["a".into()], button: None, hold_ms: 20 },
        ]
    };
    for then in [&prompted, &covered] {
        for action in acts() {
            meta.write(&base);
            let obs = seat.screen();
            let after = sway.root.join("after.json");
            std::fs::write(&after, Metadata::json(then)).unwrap();
            let swap = format!("mv '{}' '{}'", after.display(), meta.0.display());
            std::fs::write(tree.with_extension("at"), swap).unwrap();
            witness.reset_keyboard_log();
            assert_eq!(seat.act(1, &obs, action.clone()), Err(RefusalCode::StaleTopology), "{action:?}");
            witness.pump(Duration::from_millis(40)).unwrap();
            assert_eq!(witness.keyboard_log().keys_pressed, Vec::<u32>::new(), "{action:?}");
        }
    }
    // The control: nothing opens, and the same acts go through.
    std::fs::remove_file(tree.with_extension("at")).unwrap();
    meta.write(&base);
    let obs = seat.screen();
    for action in acts() {
        assert_eq!(seat.act(1, &obs, action), Ok(()));
    }
    // The pixels under the pointer answer for a layer elsewhere.
    meta.write(&covered);
    assert_eq!(seat.act(1, &obs, click(900.0, 700.0)), Ok(()));
}

/// A real window opens while a long text is typed, and Sway gives it the focus.
#[test]
fn a_window_that_takes_the_focus_mid_text_gets_at_most_32_characters() {
    let (sway, mut witness) = desk("seat-popup");
    let (mut seat, _) = Seat::start(&sway, &[SEAT], &[]);
    seat.arm(1, Mode::Drive);
    let obs = seat.screen();
    witness.reset_keyboard_log();
    let id = seat.post(1, &obs, Action::Type { text: "a".repeat(600) });
    while witness.keyboard_log().keys_pressed.len() < 40 {
        witness.pump(Duration::from_millis(2)).unwrap();
    }
    let mut prompt = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H).unwrap();
    let got = seat.answer(id);
    assert!(matches!(got, Err(RefusalCode::StaleTopology | RefusalCode::StaleGeneration)), "{got:?}");
    prompt.pump(Duration::from_millis(60)).unwrap();
    witness.pump(Duration::from_millis(60)).unwrap();
    let (before, after) = (witness.keyboard_log().keys_pressed.len(), prompt.keyboard_log().keys_pressed.len());
    println!("typed {before} into the window that was there, {after} into the one that popped up");
    assert!(after <= 32 && before + after < 600, "{before} + {after}");
}

#[test]
fn a_request_is_refused_as_it_comes_in_and_a_new_grant_of_the_same_epoch_revokes() {
    let (sway, mut witness) = desk("seat-fence");
    let (mut seat, _) = Seat::start(&sway, &[SEAT], &[]);
    seat.arm(1, Mode::Drive);
    let obs = seat.screen();
    // Behind a running act, one for an epoch nobody granted does not wait its turn; nor does a
    // later grant make it good.
    let first = seat.post(1, &obs, shift(250));
    let stray = seat.post(2, &obs, click(9.0, 9.0));
    let order = |e: &SeatEvent| match e {
        SeatEvent::Refused { req, code, .. } => Some((*req, Some(*code))),
        SeatEvent::Acted { req, .. } => Some((*req, None)),
        _ => None,
    };
    assert_eq!(seat.next(order).1, (stray, Some(RefusalCode::Epoch)));
    assert_eq!(seat.next(order).1, (first, None));

    // The same epoch granted again, for less: what held and what waited both end.
    witness.pump(Duration::from_millis(40)).unwrap();
    witness.reset_keyboard_log();
    let held = seat.post(1, &obs, shift(250));
    let waiting = seat.post(1, &obs, click(9.0, 9.0));
    until_held(&mut witness);
    let since = Instant::now();
    seat.arm(1, Mode::Background);
    assert!(until_released(&mut witness, since) < Duration::from_millis(100));
    assert_eq!(seat.answer(held), Err(RefusalCode::Epoch));
    assert_eq!(seat.answer(waiting), Err(RefusalCode::Epoch));
    witness.pump(Duration::from_millis(40)).unwrap();
    assert!(witness.take_clicks().is_empty());
    let next = seat.act(1, &obs, click(9.0, 9.0));
    assert_eq!(next, Err(RefusalCode::Mode), "what comes in after it is judged by it");
}

/// The process that listens on `socket`.
fn listener(socket: &Path) -> i32 {
    use std::os::fd::AsRawFd;
    let stream = std::os::unix::net::UnixStream::connect(socket).unwrap();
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
    assert!(ok == 0 && cred.pid > 1);
    cred.pid
}

/// Whatever an observation waits for, a hung application, a compositor that delivers no frame or
/// one that answers nothing at all, the seat hears its parent.
#[test]
fn an_observation_that_hangs_ends_with_a_cancel_and_with_the_parent() {
    for (stuck, tag) in [("application", "seat-app"), ("capture", "seat-cap"), ("metadata", "seat-meta")] {
        let (sway, _witness) = desk(tag);
        // This test's own private Sway, never the desktop's.
        let compositor = listener(&sway.wayland_socket);
        let meta = Metadata::at(&sway);
        meta.write(&one_window());
        let tree = sway.root.join("scripted.json");
        std::fs::write(&tree, "[]").unwrap();
        let mut program = vec!["python3", "-c", FORWARD, TESTKIT, "--elements", tree.to_str().unwrap()];
        if stuck != "metadata" {
            program.extend(["--metadata-fixture", meta.0.to_str().unwrap()]);
        }
        let (mut seat, _) = Seat::start(&sway, &program, &[]);
        let mut pid = String::new();
        BufReader::new(seat.child.stderr.take().unwrap()).read_line(&mut pid).unwrap();
        let hang = || match stuck {
            "application" => std::fs::write(tree.with_extension("slow"), "4000").unwrap(),
            // SAFETY: a signal to the compositor this test started.
            _ => assert_eq!(unsafe { libc::kill(compositor, libc::SIGSTOP) }, 0),
        };
        let observe = |seat: &mut Seat| {
            seat.req += 1;
            seat.send(&SeatRequest::Observe {
                req: seat.req,
                scope: if stuck == "application" { Scope::Elements } else { monitor() },
                excluded_apps: vec![],
                excluded_layers: vec![],
            });
            std::thread::sleep(Duration::from_millis(100));
            seat.req
        };
        hang();
        if stuck != "metadata" {
            let id = observe(&mut seat);
            let since = Instant::now();
            seat.send(&SeatRequest::Cancel { req: id });
            assert_eq!(seat.answer(id), Err(RefusalCode::Disarmed), "{stuck}");
            println!("{stuck}: cancelled in {:?}", since.elapsed());
            assert!(since.elapsed() < Duration::from_millis(100), "{stuck}: {:?}", since.elapsed());
        }
        observe(&mut seat);
        let killed = Instant::now();
        seat.child.kill().unwrap();
        let stat = PathBuf::from("/proc").join(pid.trim()).join("stat");
        let running = || std::fs::read_to_string(&stat).is_ok_and(|stat| !stat.contains(") Z"));
        while running() && killed.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(1));
        }
        println!("{stuck}: seat gone {:?} after its parent", killed.elapsed());
        assert!(killed.elapsed() < Duration::from_millis(500), "{stuck}: {:?}", killed.elapsed());
        // SAFETY: as above.
        unsafe { libc::kill(compositor, libc::SIGCONT) };
    }
}

/// A stop while an application is slow to do as it was asked: it is not asked any more.
#[test]
fn an_element_act_that_is_stopped_does_not_happen_later() {
    let (sway, _witness) = desk("seat-late");
    let tree = elements(&sway);
    let (mut seat, _) = Seat::start(&sway, &[TESTKIT], &["--elements", tree.to_str().unwrap()]);
    seat.arm(1, Mode::Background);
    let obs = seat.observe(Scope::Elements, &[]).unwrap().0.obs;
    std::fs::write(tree.with_extension("slow"), "400").unwrap();
    let id = seat.post(1, &obs, Action::ElementPress { element: 1 });
    std::thread::sleep(Duration::from_millis(100));
    seat.send(&SeatRequest::Disarm { epoch: 1, why: DisarmReason::UserStop });
    assert_eq!(seat.answer(id), Err(RefusalCode::Disarmed));
    std::thread::sleep(Duration::from_millis(500));
    assert!(!tree.with_extension("log").exists(), "it was pressed after the stop");
}
