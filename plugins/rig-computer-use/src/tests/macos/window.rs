//! Rig's own window, as `examples/fox.rs --window` opens it, used as any other program's.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use objc2_core_foundation::CGRect;
use rig_harness::rig_tools::process::Process;
use serde_json::Value;

use super::super::agent::{camera, fox, keep, run};
use super::super::fox::{Told, example};
use super::super::until;
use super::panel::{PAUSE, Work, end, in_front, kind, see};
use super::{window, within};
use crate::act::unchanged;
use crate::screen::{lock, rows};
use crate::system::Host;

struct Rig {
    child: Process,
    told: PathBuf,
}

impl Rig {
    /// Opens it over what is in front, with the fox or without.
    fn open(work: &Work, with_fox: bool) -> Option<Self> {
        let told = work.scratch.join("told");
        fs::remove_file(&told).ok();
        let mut command = Command::new(example());
        command
            .arg("--window")
            .env("RIG_HOME", work.scratch.join("home"))
            .env("RIG_FOX_TOLD", &told)
            .env("RIG_FOX_HOLDS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        if !with_fox {
            command.env("RIG_NO_FOX", "1");
        }
        let child = Process::start_with_stdio(command);
        assert!(child.is_ok(), "{:?}", child.err());
        let rig = Self {
            child: child.ok()?,
            told,
        };
        // Dark from its first moment, as Rig is.
        let [x, y] = within(rig.frame(), 200.0, 200.0);
        let seen = camera(&Host);
        keep("39-window-opens.png", &seen);
        let at = rows(&seen.pixels, seen.size[0], [x, y, 1, 1])
            .flatten()
            .next();
        let dark = at.is_some_and(|[blue, green, red, _]| blue.max(green).max(red) < &90);
        assert!(dark, "{at:?}");
        // It is 80 until its first frame.
        for _ in 0..200 {
            if rig.told("columns").as_u64().is_some_and(|wide| wide > 80) && in_front() == "fox" {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(in_front(), "fox", "it comes to the front");
        // Until it no longer grows as it opens.
        thread::sleep(PAUSE * 2);
        Some(rig)
    }

    fn told(&self, what: &str) -> Value {
        let read = Told(&self.told).read();
        read.get(what).cloned().unwrap_or_default()
    }

    /// Rig's input holds `expected`.
    fn holds(&self, expected: &str) {
        for _ in 0..50 {
            if self.told("input") == expected {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(self.told("input"), expected);
    }

    fn frame(&self) -> CGRect {
        window("\"rig\"").frame
    }

    /// It ends as by `/quit`, and what was in front is again.
    fn ends(mut self, how: &str) {
        let ended = end(&mut self.child);
        assert!(ended.success(), "{how}: {ended}");
        assert_eq!(self.told("ends"), "Quit", "{how}");
        for _ in 0..50 {
            if in_front() == "TextEdit" {
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(in_front(), "TextEdit", "in front after {how}");
    }
}

/// What a program is asked by the Dock.
fn dock_quits(id: u32) {
    let script = format!(
        "ObjC.import('AppKit'); \
         $.NSRunningApplication.runningApplicationWithProcessIdentifier({id}).terminate"
    );
    run(
        &Host,
        "/usr/bin/osascript",
        &["-l", "JavaScript", "-e", &script],
    );
}

#[test]
fn rigs_window_is_used_as_any_other() {
    let Some(work) = Work::begin("window") else {
        return;
    };
    let Some(rig) = Rig::open(&work, false) else {
        return;
    };
    assert!(kind(rig.child.id()).contains("Foreground"), "in the Dock");
    let frame = rig.frame();
    println!(
        "the window is at {frame:?}, {} columns",
        rig.told("columns")
    );
    keep("40-window.png", &camera(&Host));

    // Letters, a character of Option's, a composed one, and what types nothing.
    work.types("hello ");
    work.presses("alt+2");
    work.presses("alt+e");
    work.presses("e");
    work.presses("cmd+b");
    rig.holds("hello ™é");
    work.presses("alt+backspace");
    rig.holds("hello ™");
    run(
        &Host,
        "/bin/sh",
        &["-c", "printf 'from elsewhere' | pbcopy"],
    );
    work.presses("cmd+v");
    rig.holds("hello ™from elsewhere");
    work.presses("cmd+c");
    rig.holds("hello ™from elsewhere");

    // A drag selects and copies.
    let (wide, high) = (frame.size.width, frame.size.height);
    let row = |text: &str| {
        let steps = 40;
        (1..steps).find_map(|step| {
            let y = 40.0 + (high - 40.0) * f64::from(step) / f64::from(steps);
            let from = within(frame, 12.0, y);
            let to = within(frame, wide - 40.0, y);
            assert_eq!(lock(&work.input).drag(from, to), Ok(()));
            thread::sleep(Duration::from_millis(100));
            let copied = run(&Host, "/usr/bin/pbpaste", &[]);
            copied.contains(text).then_some((y, copied))
        })
    };
    let copied = row("hello");
    println!("copied {copied:?}");
    assert!(copied.is_some(), "a drag copies the row it is on");
    keep("41-window-selected.png", &camera(&Host));

    // Smaller by its corner, and as usable.
    let columns = rig.told("columns").as_u64();
    let corner = within(frame, wide - 2.0, high - 2.0);
    let to = [corner[0] - 200, corner[1] - 100];
    assert_eq!(lock(&work.input).drag(corner, to), Ok(()));
    until("a narrower window", || {
        (rig.told("columns").as_u64() < columns).then_some(())
    });
    work.types("!");
    rig.holds("hello ™from elsewhere!");
    keep("42-window-smaller.png", &camera(&Host));

    // The wheel scrolls what was sent, and a click takes a selection away.
    // Each line is unlike the others, for a scroll to change more than a few pixels.
    let lines = "for line in $(seq 80); do openssl rand -hex 25; done | pbcopy";
    run(&Host, "/bin/sh", &["-c", lines]);
    work.presses("cmd+v");
    work.presses("Return");
    rig.holds("");
    let frame = rig.frame();
    let [x, y] = within(frame, 12.0, 100.0);
    let [wide, high] = [frame.size.width as u32 - 60, frame.size.height as u32 - 300];
    let middle = [x + wide / 2, y + high / 2];
    let shows = || camera(&Host).shown();
    let same = |then: &[u8], (now, size): (Vec<u8>, [u32; 2])| {
        unchanged([then, &now], size, [x, y, wide, high], [[0, 0]; 2]) == Ok(true)
    };
    thread::sleep(PAUSE * 3);
    keep("43-window-sent.png", &camera(&Host));
    let (sent, _) = shows();
    let becomes = |what: &str, as_sent: bool| {
        until(what, || (same(&sent, shows()) == as_sent).then_some(()));
    };
    assert_eq!(lock(&work.input).scroll(middle, -8), Ok(()));
    becomes("the lines scrolled up", false);
    keep("44-window-scrolled.png", &camera(&Host));
    assert_eq!(lock(&work.input).scroll(middle, 30), Ok(()));
    becomes("the lines back down", true);
    assert_eq!(lock(&work.input).drag([x, middle[1]], middle), Ok(()));
    becomes("a selection", false);
    work.click(middle);
    becomes("no selection", true);

    // Another program and back.
    run(&Host, "/usr/bin/open", &["-a", "TextEdit"]);
    until("the editor in front", || {
        (in_front() == "TextEdit").then_some(())
    });
    work.types("theirs");
    work.saves("theirs");
    rig.holds("");
    dock_quits(rig.child.id());
    rig.ends("the Dock");
    work.ends();
}

/// Whether a file under `dir` that is named like this has `text`.
fn kept(dir: &Path, named: &str, text: &str) -> bool {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|entry| {
            let path = entry.path();
            if path.is_dir() {
                return kept(&path, named, text);
            }
            path.to_string_lossy().ends_with(named)
                && fs::read_to_string(&path).is_ok_and(|kept| kept.contains(text))
        })
}

/// In the middle of a turn: its session on disk holds how that ended, which is written last of all, and
/// the draft.
#[test]
fn rigs_window_saves_its_session_as_it_ends() {
    let Some(work) = Work::begin("saves") else {
        return;
    };
    let sessions = work.scratch.join("home/sessions");
    for how in ["Cmd+Q", "the Dock", "the red button"] {
        fs::remove_dir_all(&sessions).ok();
        let Some(rig) = Rig::open(&work, false) else {
            return;
        };
        work.types("a task");
        work.presses("Return");
        until("the task on disk", || {
            kept(&sessions, ".jsonl", "a task").then_some(())
        });
        work.types("a draft");
        rig.holds("a draft");
        assert!(!kept(&sessions, ".jsonl", "the run ended"));
        quits(&work, &rig, how);
        rig.ends(how);
        let saved = [
            kept(&sessions, ".jsonl", "the run ended"),
            kept(&sessions, "", "a draft"),
        ];
        println!("saved by {how}: the turn's end and the draft: {saved:?}");
        assert_eq!(saved, [true; 2], "{how}");
    }
    work.ends();
}

fn quits(work: &Work, rig: &Rig, how: &str) {
    match how {
        "Cmd+Q" => work.presses("cmd+q"),
        "the Dock" => dock_quits(rig.child.id()),
        _ => work.click(within(rig.frame(), 14.0, 14.0)),
    }
}

/// Each many times, for what happens only at times.
#[test]
fn rigs_window_ends_as_rig_does() {
    const TIMES: usize = 13;
    let Some(work) = Work::begin("quits") else {
        return;
    };
    for time in 0..TIMES {
        for how in ["Cmd+Q", "the red button", "the Dock"] {
            let Some(rig) = Rig::open(&work, false) else {
                return;
            };
            if time == 0 {
                work.types("a draft");
            }
            quits(&work, &rig, how);
            rig.ends(how);
        }
    }
    println!("ended {} times", TIMES * 3);
    work.ends();
}

/// She is called over Rig's window and over another program, and goes with Rig.
#[test]
fn the_fox_beside_rigs_window() {
    let Some(work) = Work::begin("both") else {
        return;
    };
    let Some(rig) = Rig::open(&work, true) else {
        return;
    };
    let at = see("the fox beside Rig's window");
    let calls = |what: &str| {
        work.presses("ctrl+alt+cmd+space");
        thread::sleep(PAUSE * 4);
        work.types(what);
        thread::sleep(PAUSE);
        keep(&format!("43-fox-over-{what}.png"), &camera(&Host));
        work.presses("escape");
        thread::sleep(PAUSE * 2);
    };
    work.types("mine");
    calls("rig");
    work.types(" too");
    rig.holds("mine too");
    run(&Host, "/usr/bin/open", &["-a", "TextEdit"]);
    until("the editor in front", || {
        (in_front() == "TextEdit").then_some(())
    });
    calls("editor");
    work.types("theirs");
    work.saves("theirs");
    rig.holds("mine too");

    // Without Rig's window, and closed while she is written to.
    minimizes(&rig, true);
    assert!(fox(&camera(&Host)).is_some(), "she stays");
    calls("nothing");
    minimizes(&rig, false);
    work.hover(at);
    work.click(at);
    thread::sleep(PAUSE * 4);
    work.types("unfinished");
    let red = within(rig.frame(), 14.0, 14.0);
    work.hover(red);
    work.click(red);
    rig.ends("the red button, with her line open");
    until("her to go", || fox(&camera(&Host)).is_none().then_some(()));
    work.ends();
}

/// Minimizes its window, or brings it back and to the front.
fn minimizes(rig: &Rig, away: bool) {
    let script = format!(
        "tell application \"System Events\" to tell (first process whose unix id is {})\n\
         set value of attribute \"AXMinimized\" of window \"rig\" to {away}\n\
         set frontmost to true\nend tell",
        rig.child.id()
    );
    run(&Host, "/usr/bin/osascript", &["-e", &script]);
    until("Rig in front", || (in_front() == "fox").then_some(()));
    thread::sleep(Duration::from_secs(1));
}
