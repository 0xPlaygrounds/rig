//! A real desktop, where the programs for one are installed. `RIG_DESKTOP=required`
//! fails without them, as CI's window job does, and `RIG_DESKTOP_SEEN` is a folder for pictures of
//! each step on what stands in for the person's computer.

mod screens;
mod touch;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use rig_harness::prelude::Wake;
use rig_harness::rig_tools::process::{Process, Spawn};
use rig_harness_test_support::scratch_dir;
use serde_json::{Value, json};

use super::agent::{Agent, camera, fox, glows, in_rig, run, sees_as_in, touches};
use super::fox::{Person, calls_33, costs, example};
use super::until;
use crate::act::unchanged;
use crate::call::Hold;
use crate::desk::{Place, open};
use crate::fox::Mood;
use crate::input::chord;
use crate::screen::{Picture, Wait, lock};
use crate::tool::act;
use crate::virtual_desktop::{Desktop, Drawn, SIZE, quote};

pub fn installed() -> bool {
    let has = |program: &str| {
        let mut which = Command::new("sh");
        which.args(["-c", &format!("command -v {program}")]);
        let found = Process::start(which, Spawn::default()).and_then(|which| which.output(None));
        found.is_ok_and(|found| found.status.success())
    };
    let gtk = "import gi; gi.require_version('Gtk', '3.0'); from gi.repository import Gtk";
    let mut python = Command::new("python3");
    python.args(["-c", gtk]);
    let ran = Process::start(python, Spawn::default()).and_then(|ran| ran.output(None));
    let gtk = ran.is_ok_and(|ran| ran.status.success());
    let all = [
        "sway",
        "foot",
        "grim",
        "wtype",
        "dbus-run-session",
        "unshare",
        "setpriv",
    ]
    .into_iter()
    .all(has)
        && gtk;
    let required = std::env::var_os("RIG_DESKTOP").is_some();
    assert!(
        all || !required,
        "a program for a virtual desktop is missing"
    );
    all
}

fn does(hold: &Hold<Desktop>, args: Value) -> Result<String, String> {
    let args = serde_json::from_value(args).map_err(|why| why.to_string())?;
    let output = act(hold, &args, None::<Wake>)?;
    // Its `Debug` leaves the text out.
    Ok(output.render())
}

/// The answer to what must work.
fn done(hold: &Hold<Desktop>, args: Value) -> String {
    let answer = does(hold, args);
    assert!(answer.is_ok(), "{answer:?}");
    answer.unwrap_or_default()
}

/// How many processes were started for the desktop in `dir`.
fn inside(dir: &Path) -> usize {
    // With what follows it: another's name may begin with this one's.
    let dir = format!("{}/", dir.display());
    let running = fs::read_dir("/proc").into_iter().flatten().flatten();
    let environment = running.filter_map(|process| fs::read(process.path().join("environ")).ok());
    environment
        .filter(|env| String::from_utf8_lossy(env).contains(&dir))
        .count()
}

#[test]
fn a_desktop_is_worked_on_and_leaves_nothing_behind() {
    if !installed() {
        println!("skipped: needs sway, foot, python3, dbus-run-session, unshare and setpriv");
        return;
    }
    let hold = Hold::default();
    let none = does(&hold, json!({"action": "look"}))
        .err()
        .unwrap_or_default();
    assert!(none.contains("no virtual desktop is running"), "{none}");
    let absent = done(&hold, json!({"action": "close"}));
    assert!(
        absent.contains("virtual_desktop: no virtual desktop"),
        "{absent}"
    );

    // Without a program it opens empty, and its first picture already has the background.
    let empty = done(&hold, json!({"action": "open"}));
    assert!(empty.contains("virtual_desktop: 1280x800"), "{empty:.300}");
    assert!(empty.contains("Windows: none"), "{empty:.300}");
    let first = hold
        .place()
        .and_then(|desktop| desktop.desk().screen.picture().ok());
    assert!(
        is_blue(&first.unwrap_or_default()),
        "no background yet, or in the wrong colours"
    );
    println!("drawn by {:?}", hold.place().map(|desktop| desktop.drawn));

    let opened = done(&hold, json!({"action": "open", "argv": ["foot"]}));
    assert!(
        opened.contains("foot") && opened.contains("in front"),
        "{opened:.300}"
    );
    let dir = hold
        .place()
        .map(|desktop| desktop.desk().dir.clone())
        .unwrap_or_default();
    assert!(inside(&dir) >= 3, "sway, its bus and the terminal");
    // Asked for again without one, it stays as it is.
    let again = done(&hold, json!({"action": "open", "argv": []}));
    let same = hold
        .place()
        .is_some_and(|desktop| desktop.desk().dir == dir);
    assert!(same && again.contains("foot"), "{again:.300}");

    // Text reaches the program whole, the first letters and those no keyboard has included.
    let scratch = scratch_dir("virtual-desktop");
    let file = |name: &str| scratch.join(name).to_string_lossy().into_owned();
    let written = "héllo, 平均 — 🦊 \"it's\" ~100%";
    let line = format!("printf %s {} >{}", quote(written), quote(&file("typed")));
    done(&hold, json!({"action": "type", "text": line}));
    done(&hold, json!({"action": "key", "keys": "Return"}));
    let typed = until("the typed text", || {
        fs::read_to_string(file("typed"))
            .ok()
            .filter(|text| !text.is_empty())
    });
    assert_eq!(typed, written);

    // What a program is told of the mouse and the keys: it asks the terminal for every press and
    // release, and notes what came and how long that took.
    let script = r#"import os, sys, termios, time, tty
file, on, off, last = sys.argv[1:]
before = termios.tcgetattr(0)
tty.setraw(0); os.write(1, on.encode().decode("unicode_escape").encode())
heard = os.read(0, 64); begun = time.time()
while last.encode() not in heard: heard += os.read(0, 64)
took = int((time.time() - begun) * 1000)
os.write(1, off.encode().decode("unicode_escape").encode()); time.sleep(.2)
termios.tcsetattr(0, termios.TCSAFLUSH, before)
open(file + ".part", "w").write(f"{took} {heard!r}"); os.rename(file + ".part", file)
"#;
    assert!(fs::write(scratch.join("hear.py"), script).is_ok());
    let hears = |[on, off, last]: [&str; 3], args: Value| {
        fs::remove_file(file("heard")).ok();
        let words = [&*file("hear.py"), &*file("heard"), on, off, last].map(quote);
        let run = format!("python3 {}\n", words.join(" "));
        done(
            &hold,
            json!({"action": "type", "text": run, "wait_ms": 500}),
        );
        done(&hold, args);
        let heard = until("what was heard", || fs::read_to_string(file("heard")).ok());
        let (took, what) = heard.split_once(' ').unwrap_or_default();
        (took.parse::<u64>().unwrap_or_default(), what.to_owned())
    };
    let mouse = [r"\x1b[?1000h\x1b[?1006h", r"\x1b[?1000l\x1b[?1006l", "m"];
    // The left button, 16 more with Ctrl, then where.
    let click = json!({"action": "click", "at": [640, 400]});
    let (_, what) = hears(mouse, click.clone());
    assert!(what.contains("[<0;"), "{what}");
    let (_, what) = hears(
        mouse,
        json!({"action": "click", "at": [640, 400], "hold": "ctrl"}),
    );
    assert!(what.contains("[<16;"), "{what}");
    let (_, what) = hears(mouse, click);
    assert!(what.contains("[<0;"), "Ctrl is still down: {what}");
    // Also when what was done with it failed.
    let desktop = hold.place();
    let failed = desktop.zip(chord("ctrl").ok()).map(|(desktop, ctrl)| {
        lock(&desktop.desk().input).holding(&ctrl, |_| Err::<(), _>("planned".to_owned()))
    });
    assert_eq!(failed, Some(Err("planned".to_owned())));
    let (_, what) = hears(mouse, json!({"action": "click", "at": [640, 400]}));
    assert!(
        what.contains("[<0;"),
        "Ctrl is still down after a failure: {what}"
    );
    let long = does(
        &hold,
        json!({"action": "key", "keys": "w", "hold_ms": 6000}),
    );
    assert!(long.is_err_and(|why| why.contains("`hold_ms` is 6000, not 1 to 5000")));
    // A key is down long enough for a game to see it, and as long as asked.
    let keys = [r"\x1b[>11u", r"\x1b[<u", "119;1:3u"];
    for (args, least, most) in [
        (json!({"action": "key", "keys": "w"}), 40, 250),
        (
            json!({"action": "key", "keys": "w", "hold_ms": 600}),
            590,
            900,
        ),
    ] {
        let (took, what) = hears(keys, args);
        assert!((least..most).contains(&took), "down for {took} ms: {what}");
    }

    // Steps run in one call, and stop before one whose place changed.
    let line = |text: String| json!({"action": "type", "text": text});
    let enter = json!({"action": "key", "keys": "Return"});
    let both = json!({"action": "steps", "steps": [line(format!("echo a >{}", quote(&file("a")))), enter]});
    assert!(done(&hold, both).contains("did all 2 steps"));
    let a = until("the first step's file", || {
        fs::read_to_string(file("a"))
            .ok()
            .filter(|text| !text.is_empty())
    });
    assert_eq!(a, "a\n");
    let everything = [0, 0, SIZE[0], SIZE[1]];
    let text = format!("echo b >{}\n", quote(&file("b")));
    let guarded = json!({"action": "type", "text": text, "unchanged": everything});
    let fill = line("clear; seq 100\n".to_owned());
    let stopped = done(&hold, json!({"action": "steps", "steps": [fill, guarded]}));
    assert!(
        stopped.contains("stopped before step 2") && stopped.contains("different"),
        "{stopped:.300}"
    );
    assert!(!scratch.join("b").exists());
    let none = does(&hold, json!({"action": "steps", "steps": []}))
        .err()
        .unwrap_or_default();
    assert!(none.contains("1 to 10"), "{none}");

    let zoomed = done(
        &hold,
        json!({"action": "look", "region": [0, 30, 160, 100]}),
    );
    assert!(zoomed.contains("8 times as large"), "{zoomed:.300}");
    let outside = does(&hold, json!({"action": "click", "at": [1280, 0]}))
        .err()
        .unwrap_or_default();
    assert!(outside.contains("outside"), "{outside}");

    // A program that shows nothing says why.
    let failed = done(
        &hold,
        json!({"action": "open", "argv": ["no-such-program"]}),
    );
    assert!(
        failed.contains("failed with status 127") && failed.contains("not found"),
        "{failed:.300}"
    );

    let closed = done(&hold, json!({"action": "close"}));
    assert!(closed.contains("virtual_desktop: closed"), "{closed}");
    until("every process to end", || (inside(&dir) == 0).then_some(()));
    until("the folder to go", || (!dir.exists()).then_some(()));
    fs::remove_dir_all(&scratch).ok();
}

/// Whether it shows the background, in its colour.
fn is_blue(picture: &Picture) -> bool {
    let pixels = picture.pixels.as_chunks::<4>().0.iter();
    pixels
        .filter(|pixel| **pixel == [0x4a, 0x30, 0x20, 255])
        .count()
        > 1_000_000
}

#[test]
fn the_processor_draws_where_no_graphics_card_does() {
    if !installed() {
        println!("skipped: needs a virtual desktop's programs");
        return;
    }
    let desktop = Desktop::start_on(&[Drawn::Cpu], || {});
    let shown = desktop.and_then(|desktop| {
        Ok((
            desktop.drawn,
            desktop
                .desk()
                .screen
                .settled(0, Instant::now(), Wait::SHORT)?,
        ))
    });
    assert!(shown.is_ok_and(|(drawn, picture)| drawn == Drawn::Cpu && is_blue(&picture)));
}

/// A window's place on the desktop, below its tab, and its size.
fn frame(desktop: &Desktop, named: &str) -> [u32; 4] {
    fn find(node: &Value, named: &str) -> Option<[u64; 4]> {
        let is = |name: &Value| name.as_str().is_some_and(|name| name.contains(named));
        if node.get("pid").is_some() && node.get("name").is_some_and(is) {
            let side = |of: &str, side: &str| node.get(of)?.get(side)?.as_u64();
            let at = |way: &str| Some(side("rect", way)? + side("window_rect", way)?);
            let [wide, high] = ["width", "height"].map(|way| side("window_rect", way));
            return Some([at("x")?, at("y")?, wide?, high?]);
        }
        let children = node.get("nodes").and_then(Value::as_array);
        children
            .into_iter()
            .flatten()
            .find_map(|child| find(child, named))
    }
    until(named, || {
        let socket = desktop.desk().dir.join("sway.sock");
        let of = ["-s", &socket.to_string_lossy(), "-t", "get_tree", "-r"];
        let tree = run(&desktop.desk().host, "swaymsg", &of);
        let tree = serde_json::from_str(&tree).ok()?;
        find(&tree, named).map(|at| at.map(|side| side as u32))
    })
}

/// One of the programs in `programs.py`, on the desktop.
pub struct Program<'a> {
    desktop: &'a Desktop,
    pub title: String,
    file: PathBuf,
}

impl<'a> Program<'a> {
    pub fn new(desktop: &'a Desktop, kind: &str, file: &Path) -> Self {
        assert!(fs::write(file, "").is_ok());
        Self::at(desktop, kind, file)
    }

    /// One that may run already.
    fn at(desktop: &'a Desktop, kind: &str, file: &Path) -> Self {
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        Self {
            desktop,
            title: format!("{kind} {name}"),
            file: file.to_owned(),
        }
    }

    pub fn argv(&self) -> [String; 4] {
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/src/tests/programs.py");
        let kind = self.title.split(' ').next().unwrap_or_default();
        let file = self.file.to_string_lossy().into_owned();
        [
            "python3".to_owned(),
            script.to_owned(),
            kind.to_owned(),
            file,
        ]
    }

    /// Where a part of it is on the desktop, and its size.
    pub fn part(&self, name: &str) -> [u32; 4] {
        let [left, top, wide, high] = frame(self.desktop, &self.title);
        let [x, y, width, height] = until(name, || {
            let places = format!("{}.places", self.file.display());
            let places: Value = serde_json::from_str(&fs::read_to_string(places).ok()?).ok()?;
            let of = |name| serde_json::from_value::<[u32; 4]>(places.get(name)?.clone()).ok();
            // Its parts are elsewhere for a moment, while it is not yet as large as it was made.
            of(name).filter(|_| of("window") == Some([0, 0, wide, high]))
        });
        [left + x, top + y, width, height]
    }

    pub fn middle(&self, name: &str) -> [u32; 2] {
        let [x, y, width, height] = self.part(name);
        [x + width / 2, y + height / 2]
    }

    /// Waits until its file holds `expected`.
    pub fn holds(&self, expected: &str) {
        let begun = Instant::now();
        let read = || fs::read_to_string(&self.file).unwrap_or_default();
        while read() != expected && begun.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(read(), expected);
    }
}

/// A virtual desktop stands in for the person's computer, and its own mouse and keyboard for theirs.
#[test]
fn a_linux_computer_is_used_until_someone_touches_it() {
    if !installed() {
        println!("skipped: needs a virtual desktop's programs, GTK 3 for Python, grim and wtype");
        return;
    }
    let started = Desktop::start(|| {});
    assert!(started.is_ok(), "{:?}", started.err());
    let Ok(desktop) = started else {
        return;
    };
    let host = desktop.desk().host.clone();
    let scratch = scratch_dir("computer");
    let agent = Agent::new(&host);

    // It sees what another program's screenshot does.
    let looked = agent.done(json!({"action": "look"}));
    assert!(
        looked.contains("computer: 1280x800") && looked.contains("Windows: none"),
        "{looked:.300}"
    );
    let fox_at = until("the fox", || {
        let seen = camera(&host);
        glows(&seen, Mood::Thinking).then(|| fox(&seen)).flatten()
    });
    agent.keep("01-the-fox.png");
    let theirs = scratch.join("theirs.png");
    run(&host, "grim", &[&theirs.to_string_lossy()]);
    sees_as_in(&agent, &theirs);
    let second = Agent::new(&host).does(json!({"action": "look"})).err();
    let second = second.unwrap_or_default();
    assert!(
        second.contains("another Rig is using the computer"),
        "{second}"
    );

    terminal(&agent, &scratch);
    let note = Program::new(&desktop, "editor", &scratch.join("note.txt"));
    editor(&agent, &note);
    let sums = Program::new(&desktop, "calculator", &scratch.join("sums"));
    agent.done(json!({"action": "open", "argv": sums.argv()}));
    for name in ["1", "7", "×", "2", "3", "="] {
        agent.click(sums.middle(name));
    }
    agent.keep("05-calculated.png");
    sums.holds("391");

    // Between windows, by their numbers.
    let (id, front) = agent.window(&note.title).unwrap_or_default();
    assert!(id > 0 && !front);
    agent.done(json!({"action": "focus", "window": id}));
    assert_eq!(agent.window(&note.title), Some((id, true)));
    agent.keep("08-back-to-the-editor.png");
    let gone = agent.does(json!({"action": "focus", "window": 999_999_999_u64}));
    assert!(gone.is_err_and(|why| why.contains("no window #999999999")));
    let failed = agent.done(json!({"action": "open", "argv": ["false"]}));
    assert!(failed.contains("failed with"), "{failed:.300}");

    // Doing nothing for a while, it is not taken for someone.
    std::thread::sleep(Duration::from_secs(1));
    assert!(!agent.told.load(Ordering::Relaxed), "nobody touched it");
    let elsewhere = || {
        run(&host, "wtype", &["-k", "Right"]);
    };
    // For as long as a hand is on it: a compositor does not say whose input it was, so one touch in
    // the middle of the agent's own does not count.
    let hand = || {
        for x in 0..40 {
            assert_eq!(lock(&desktop.desk().input).move_to([300 + x, 300]), Ok(()));
            std::thread::sleep(Duration::from_millis(30));
        }
    };
    touches(agent, [&elsewhere, &hand], "ctrl+a", &note.file);
    // The keyboard is heard too.
    let agent = Agent::new(&host);
    agent.done(json!({"action": "look"}));
    let shift = chord("shift").unwrap_or_default();
    assert_eq!(lock(&desktop.desk().input).press(&shift, 50), Ok(()));
    until("the key to be noticed", || {
        agent.told.load(Ordering::Relaxed).then_some(())
    });
    drop(agent);

    let second = Program::new(&desktop, "editor", &scratch.join("second.txt"));
    let argv = second.argv();
    let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
    in_rig(&host, &argv, [&second.title, "ctrl+s"], &second.file, &hand);

    // Clicks go through the fox, to the calculator's + below it.
    let agent = Agent::new(&host);
    let (id, _) = agent.window(&sums.title).unwrap_or_default();
    agent.done(json!({"action": "focus", "window": id}));
    let [x, y, width, height] = sums.part("+");
    let [across, down] = fox_at;
    assert!(
        (x..x + width).contains(&across) && (y..y + height).contains(&down),
        "the + is at {:?} and the fox at {fox_at:?}",
        sums.part("+")
    );
    agent.click(sums.middle("C"));
    agent.keep("10-over-the-plus.png");
    agent.click(sums.middle("5"));
    agent.click(fox_at);
    agent.click(sums.middle("6"));
    agent.click(sums.middle("="));
    agent.keep("11-clicked-through-the-fox.png");
    sums.holds("11");
    fs::remove_dir_all(&scratch).ok();
}

/// In Rig's own window, which is then behind the editor.
#[test]
fn agent_33_is_written_to_through_the_fox() {
    fox_of("window", &|example| vec![example, "--window".to_owned()]);
}

/// In a terminal, where Rig has no window but hers.
#[test]
fn agent_33_is_written_to_from_a_terminals_fox() {
    fox_of("terminal", &|example| {
        vec!["foot".to_owned(), "-e".to_owned(), example]
    });
}

/// A compositor that takes a program in and says nothing, and a computer without a graphics card.
#[test]
fn rig_goes_on_where_the_fox_has_no_place() {
    if !installed() {
        println!("skipped: needs a virtual desktop's programs");
        return;
    }
    let started = Desktop::start(|| {});
    assert!(started.is_ok(), "{:?}", started.err());
    let Ok(desktop) = started else {
        return;
    };
    let scratch = scratch_dir("placeless");
    let socket = scratch.join("socket");
    let silent = std::os::unix::net::UnixListener::bind(&socket);
    assert!(silent.is_ok(), "{:?}", silent.err());
    for (kind, without) in [
        ("silent", format!("WAYLAND_DISPLAY={}", socket.display())),
        ("cardless", "VK_DRIVER_FILES=/nonexistent".to_owned()),
    ] {
        let stalls = scratch.join(kind);
        let argv = [
            "foot".to_owned(),
            "-e".to_owned(),
            "env".to_owned(),
            without,
            format!("RIG_HOME={}", scratch.join("home").display()),
            format!("RIG_FOX_STALLS={}", stalls.display()),
            example().to_string_lossy().into_owned(),
        ];
        assert_eq!(open(&desktop, &argv), Ok(None));
        // Written after ten seconds of frames.
        std::thread::sleep(Duration::from_secs(8));
        let told = until(kind, || fs::read_to_string(&stalls).ok());
        println!("{kind}: {told}");
        // The silent one as late as is waited for it, the other at once.
        let first = told.split([',', ' ']).nth(2).unwrap_or_default();
        assert_eq!(first, if kind == "silent" { "2s" } else { first }, "{told}");
        assert!(super::agent::fox(&camera(&desktop.desk().host)).is_none());
    }
    fs::remove_dir_all(&scratch).ok();
}

/// However Rig ends with her there, the terminal is as before, and she is gone.
#[test]
fn the_terminal_is_given_back_with_the_fox_there() {
    if !installed() {
        println!("skipped: needs a virtual desktop's programs");
        return;
    }
    let started = Desktop::start(|| {});
    assert!(started.is_ok(), "{:?}", started.err());
    let Ok(desktop) = started else {
        return;
    };
    let host = &desktop.desk().host;
    let scratch = scratch_dir("given-back");
    for kind in ["ended", "failed"] {
        let (written, fails) = (scratch.join(kind), scratch.join(format!("{kind}-now")));
        let rig = format!(
            "RIG_HOME={0} RIG_FOX_FAILS={1} RIG_FOX_TOLD={2} {3}",
            quote(&scratch.join("home").to_string_lossy()),
            quote(&fails.to_string_lossy()),
            quote(&scratch.join("told").to_string_lossy()),
            quote(&example().to_string_lossy()),
        );
        let argv = [
            "foot",
            "-e",
            "script",
            "-qfec",
            &rig,
            &written.to_string_lossy(),
        ];
        assert_eq!(open(&desktop, &argv.map(str::to_owned)), Ok(None));
        for _ in 0..100 {
            if super::agent::fox(&camera(host)).is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        until("the fox", || super::agent::fox(&camera(host)));
        let wrote = || {
            let wrote = fs::read(&written).unwrap_or_default();
            String::from_utf8_lossy(&wrote).into_owned()
        };
        assert!(wrote().contains("\u{1b}[?1049h") && !wrote().contains("\u{1b}[?1049l"));
        if kind == "failed" {
            assert!(fs::write(&fails, "").is_ok());
        } else {
            // Ctrl+D on an empty input, in the terminal, which has the keys.
            let keys = chord("ctrl+d").unwrap_or_default();
            assert_eq!(lock(&desktop.desk().input).press(&keys, 50), Ok(()));
        }
        until("the terminal to be given back", || {
            wrote().contains("\u{1b}[?1049l").then_some(())
        });
        until("her to go", || {
            super::agent::fox(&camera(host)).is_none().then_some(())
        });
    }
    fs::remove_dir_all(&scratch).ok();
}

/// Rig's window and a terminal, with her and without.
#[test]
fn what_the_fox_costs() {
    if !installed() {
        println!("skipped: needs a virtual desktop's programs");
        return;
    }
    let example = example().to_string_lossy().into_owned();
    let window = || vec![example.clone(), "--window".to_owned()];
    let terminal = || vec!["foot".to_owned(), "-e".to_owned(), example.clone()];
    for (kind, rig, fox) in [
        ("a window alone", window(), false),
        ("a window and the fox", window(), true),
        ("a terminal alone", terminal(), false),
        ("a terminal and the fox", terminal(), true),
    ] {
        let started = Desktop::start(|| {});
        assert!(started.is_ok(), "{:?}", started.err());
        let Ok(desktop) = started else {
            return;
        };
        let scratch = scratch_dir("costs");
        let stalls = scratch.join("stalls");
        let start = |keep: &[String]| {
            let mut argv = vec!["env".to_owned()];
            argv.push(format!("RIG_HOME={}", scratch.join("home").display()));
            argv.extend(keep.iter().cloned());
            argv.extend((!fox).then(|| "RIG_NO_FOX=1".to_owned()));
            argv.extend(rig.clone());
            assert_eq!(open(&desktop, &argv), Ok(None));
        };
        // The example itself, not its terminal.
        let pid = || {
            let running = fs::read_dir("/proc").into_iter().flatten().flatten();
            let mut running = running.filter(|process| {
                let is = |file: &str, what: &Path| {
                    let what = what.to_string_lossy().into_owned();
                    let told = fs::read(process.path().join(file)).unwrap_or_default();
                    String::from_utf8_lossy(&told).contains(&what)
                };
                let program = fs::read_link(process.path().join("exe"));
                program.is_ok_and(|program| program.ends_with("examples/fox"))
                    && is("environ", &stalls)
            });
            running.next()?.file_name().to_str()?.parse().ok()
        };
        costs(&desktop.desk().host, kind, &start, &stalls, &pid);
        fs::remove_dir_all(&scratch).ok();
    }
}

/// As on the computer above, but for agent 33, with Rig as `start` starts the example.
fn fox_of(kind: &str, start: &dyn Fn(String) -> Vec<String>) {
    if !installed() {
        println!("skipped: needs a virtual desktop's programs, GTK 3 for Python, grim and wtype");
        return;
    }
    let started = Desktop::start(|| {});
    assert!(started.is_ok(), "{:?}", started.err());
    let Ok(desktop) = started else {
        return;
    };
    let host = desktop.desk().host.clone();
    let scratch = scratch_dir(&format!("fox-{kind}"));
    let note = Program::new(&desktop, "editor", &scratch.join("note.txt"));
    assert_eq!(open(&desktop, &note.argv()), Ok(None));
    note.part("text");
    let person = Person {
        input: &desktop.desk().input,
        title: &note.title,
        file: &note.file,
        save: "ctrl+s",
        key: None,
    };
    let hand = || {
        for x in 0..40 {
            assert_eq!(lock(person.input).move_to([300 + x, 300]), Ok(()));
            std::thread::sleep(Duration::from_millis(30));
        }
    };
    // Rig's window opens over the editor, which the person goes back to.
    let told = scratch.join("told");
    let home = format!("RIG_HOME={}", scratch.join("home").display());
    let keeps = format!("RIG_FOX_TOLD={}", told.display());
    let example = example().to_string_lossy().into_owned();
    let mut rig = vec!["env".to_owned(), home, keeps];
    rig.extend(start(example));
    assert_eq!(open(&desktop, &rig), Ok(None));
    let windows = desktop.desk().windows().unwrap_or_default();
    let editor = windows.iter().find(|window| window.title == note.title);
    let focused = desktop.desk().focus(editor.map_or(0, |window| window.id));
    assert_eq!(focused, Ok(()));
    calls_33(&host, &person, (kind, &told), &hand);
    fs::remove_dir_all(&scratch).ok();
}

/// Text longer than is typed at once reaches a shell whole.
fn terminal(agent: &Agent, scratch: &Path) {
    let opened = agent.done(json!({"action": "open", "argv": ["foot"]}));
    assert!(
        opened.contains("foot") && opened.contains("in front"),
        "{opened:.300}"
    );
    let file = scratch.join("typed").to_string_lossy().into_owned();
    let written = "One hundred characters, more or less, so that it takes a rest or two — ça va, 平均, 🦊 and done.";
    let line = format!("printf %s {} >{}\n", quote(written), quote(&file));
    agent.type_text(&line);
    let typed = until("the typed text", || {
        fs::read_to_string(&file)
            .ok()
            .filter(|text| !text.is_empty())
    });
    assert_eq!(typed, written);
    agent.done(json!({"action": "key", "keys": "shift", "hold_ms": 900}));
}

/// Typing, shortcuts, clicks, a drag and scrolling, by what the editor saves.
fn editor(agent: &Agent, note: &Program) {
    let opened = agent.done(json!({"action": "open", "argv": note.argv()}));
    assert!(opened.contains(&note.title), "{opened:.500}");
    let saves = |expected: &str| {
        agent.keys("ctrl+s");
        note.holds(expected);
    };
    let written = "Zephyr typed this through a keyboard of its own: ça va, 平均, 🦊 ~100% {it's} \"fine\".\n\tAnd a second line, with a tab before it.";
    agent.type_text(written);
    agent.keep("02-typed.png");
    saves(written);

    let [x, y, width, height] = note.part("text");
    // Twice on its first word, then typed over.
    let word = [x + 20, y + 10];
    agent.done(json!({"action": "click", "at": word, "clicks": 2}));
    agent.type_text("Fox");
    saves(&written.replacen("Zephyr", "Fox", 1));
    // Dragged over from before the first letter to below the last line, then typed over.
    let below = [x + width / 2, y + height / 2];
    agent.done(json!({"action": "drag", "at": [x + 1, y + 10], "to": below}));
    agent.keep("03-dragged-over.png");
    agent.type_text("dragged over");
    saves("dragged over");
    // From the start to a click with Shift: all of it.
    agent.keys("ctrl+Home");
    agent.done(json!({"action": "click", "at": below, "hold": "shift"}));
    agent.type_text("replaced");
    saves("replaced");
    agent.keys("ctrl+a");
    agent.done(json!({"action": "key", "keys": "delete", "hold_ms": 700}));
    saves("");
    let steps = json!([
        {"action": "type", "text": "one"},
        {"action": "key", "keys": "Return"},
        {"action": "type", "text": "TWO"},
    ]);
    let did = agent.done(json!({"action": "steps", "steps": steps}));
    assert!(did.contains("did all 3 steps"), "{did:.300}");
    saves("one\nTWO");

    // Many lines, scrolled up from the last.
    let lines: Vec<String> = (1..=120).map(|line| format!("line {line}\n")).collect();
    agent.keys("ctrl+a");
    agent.type_text(&lines.concat());
    let look = || {
        let computer = agent.hold.place();
        let seen = computer.and_then(|computer| {
            computer
                .desk()
                .screen
                .settled(0, Instant::now(), Wait::SHORT)
                .ok()
        });
        seen.unwrap_or_default().shown()
    };
    let (then, size) = look();
    let text = [x, y + height / 4, 90, height / 2];
    let far = [[0, 0]; 2];
    agent.done(json!({"action": "scroll", "at": below, "amount": -10}));
    let (now, _) = look();
    assert_eq!(
        unchanged([&then, &now], size, text, far),
        Ok(false),
        "scrolled up"
    );
    agent.keep("04-scrolled-up.png");
    agent.done(json!({"action": "scroll", "at": below, "amount": 50}));
    until("the lines back down", || {
        let (now, _) = look();
        (unchanged([&then, &now], size, text, far) == Ok(true)).then_some(())
    });
    saves(&lines.concat());
    let zoomed = agent.done(json!({"action": "look", "region": [x, y, 160, 100]}));
    assert!(zoomed.contains("8 times as large"), "{zoomed:.300}");
}
