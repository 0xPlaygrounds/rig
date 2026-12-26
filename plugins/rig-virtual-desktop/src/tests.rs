//! A real desktop, where the programs for one are installed. `RIG_VIRTUAL_DESKTOP=required`
//! fails without them, as CI's window job does.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use rig_harness::prelude::Wake;
use rig_harness::rig_tools::process::{Process, Spawn};
use rig_harness_test_support::scratch_dir;
use serde_json::{Value, json};

use crate::desktop::{Desktop, Drawn, Picture, SIZE, list, lock, quote};
use crate::input::chord;
use crate::tool::{Slot, act, enlarge, unchanged};

fn installed() -> bool {
    let has = |program: &str| {
        let mut which = Command::new("sh");
        which.args(["-c", &format!("command -v {program}")]);
        let found = Process::start(which, Spawn::default()).and_then(|which| which.output(None));
        found.is_ok_and(|found| found.status.success())
    };
    let all = [
        "sway",
        "foot",
        "python3",
        "dbus-run-session",
        "unshare",
        "setpriv",
    ]
    .into_iter()
    .all(has);
    let required = std::env::var_os("RIG_VIRTUAL_DESKTOP").is_some();
    assert!(
        all || !required,
        "a program for a virtual desktop is missing"
    );
    all
}

fn does(slot: &Slot, args: Value) -> Result<String, String> {
    let args = serde_json::from_value(args).map_err(|why| why.to_string())?;
    let output = act(slot, &args, None::<Wake>)?;
    // Its `Debug` leaves the text out.
    Ok(output.render())
}

/// The answer to what must work.
fn done(slot: &Slot, args: Value) -> String {
    let answer = does(slot, args);
    assert!(answer.is_ok(), "{answer:?}");
    answer.unwrap_or_default()
}

fn until<T>(what: &str, mut found: impl FnMut() -> Option<T>) -> T {
    let begun = Instant::now();
    loop {
        if let Some(found) = found() {
            return found;
        }
        assert!(
            begun.elapsed() < Duration::from_secs(10),
            "waited in vain for {what}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// How many processes were started for the desktop in `dir`.
fn inside(dir: &Path) -> usize {
    let dir = dir.to_string_lossy();
    let running = fs::read_dir("/proc").into_iter().flatten().flatten();
    let environment = running.filter_map(|process| fs::read(process.path().join("environ")).ok());
    environment
        .filter(|env| String::from_utf8_lossy(env).contains(&*dir))
        .count()
}

#[test]
fn a_desktop_is_worked_on_and_leaves_nothing_behind() {
    if !installed() {
        println!("skipped: needs sway, foot, python3, dbus-run-session, unshare and setpriv");
        return;
    }
    let slot = Slot::default();
    let none = does(&slot, json!({"action": "look"}))
        .err()
        .unwrap_or_default();
    assert!(none.contains("no desktop is running"), "{none}");
    assert!(done(&slot, json!({"action": "close"})).contains("No desktop"));

    // Without a program it opens empty, and its first picture already has the background.
    let empty = done(&slot, json!({"action": "open"}));
    assert!(empty.contains("Windows: none"), "{empty:.300}");
    let first = slot.running().and_then(|desktop| desktop.picture().ok());
    assert!(
        is_blue(&first.unwrap_or_default()),
        "no background yet, or in the wrong colours"
    );
    println!("drawn by {:?}", slot.running().map(|desktop| desktop.drawn));

    let opened = done(&slot, json!({"action": "open", "argv": ["foot"]}));
    assert!(
        opened.contains("foot") && opened.contains("in front"),
        "{opened:.300}"
    );
    let dir = slot
        .running()
        .map(|desktop| desktop.dir().to_owned())
        .unwrap_or_default();
    assert!(inside(&dir) >= 3, "sway, its bus and the terminal");
    // Asked for again without one, it stays as it is.
    let again = done(&slot, json!({"action": "open", "argv": []}));
    let same = slot.running().is_some_and(|desktop| desktop.dir() == dir);
    assert!(same && again.contains("foot"), "{again:.300}");

    // Text reaches the program whole, the first letters and those no keyboard has included.
    let scratch = scratch_dir("virtual-desktop");
    let file = |name: &str| scratch.join(name).to_string_lossy().into_owned();
    let written = "héllo, 平均 — 🦊 \"it's\" ~100%";
    let line = format!("printf %s {} >{}", quote(written), quote(&file("typed")));
    done(&slot, json!({"action": "type", "text": line}));
    done(&slot, json!({"action": "key", "keys": "Return"}));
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
            &slot,
            json!({"action": "type", "text": run, "wait_ms": 500}),
        );
        done(&slot, args);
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
    let desktop = slot.running();
    let failed = desktop.zip(chord("ctrl").ok()).map(|(desktop, ctrl)| {
        lock(&desktop.input).holding(&ctrl, |_| Err::<(), _>("planned".to_owned()))
    });
    assert_eq!(failed, Some(Err("planned".to_owned())));
    let (_, what) = hears(mouse, json!({"action": "click", "at": [640, 400]}));
    assert!(
        what.contains("[<0;"),
        "Ctrl is still down after a failure: {what}"
    );
    let long = does(
        &slot,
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
    assert!(done(&slot, both).contains("did all 2 steps"));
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
    let stopped = done(&slot, json!({"action": "steps", "steps": [fill, guarded]}));
    assert!(
        stopped.contains("stopped before step 2") && stopped.contains("different"),
        "{stopped:.300}"
    );
    assert!(!scratch.join("b").exists());
    let none = does(&slot, json!({"action": "steps", "steps": []}))
        .err()
        .unwrap_or_default();
    assert!(none.contains("1 to 5"), "{none}");

    let zoomed = done(
        &slot,
        json!({"action": "look", "region": [0, 30, 160, 100]}),
    );
    assert!(zoomed.contains("8 times as large"), "{zoomed:.300}");
    let outside = does(&slot, json!({"action": "click", "at": [1280, 0]}))
        .err()
        .unwrap_or_default();
    assert!(outside.contains("outside"), "{outside}");

    // A program that shows nothing says why.
    let failed = done(
        &slot,
        json!({"action": "open", "argv": ["no-such-program"]}),
    );
    assert!(
        failed.contains("failed with status 127") && failed.contains("not found"),
        "{failed:.300}"
    );

    assert!(done(&slot, json!({"action": "close"})).contains("closed"));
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
    let shown = desktop.and_then(|desktop| Ok((desktop.drawn, desktop.settled(0)?)));
    assert!(shown.is_ok_and(|(drawn, picture)| drawn == Drawn::Cpu && is_blue(&picture)));
}

#[test]
fn windows_are_found_wherever_they_are_in_the_tree() {
    let tree = json!({"type": "root", "id": 1, "nodes": [{"type": "workspace", "id": 2, "nodes": [
        {"type": "con", "id": 5, "pid": 9, "app_id": "foot", "name": "sh", "focused": false},
        {"type": "con", "id": 6, "nodes": [
            {"type": "con", "id": 7, "pid": 8, "app_id": null, "name": "Old", "focused": true}]},
    ], "floating_nodes": [{"type": "floating_con", "id": 8, "pid": 7, "app_id": "soffice", "name": "Save"}]}]});
    let mut found = Vec::new();
    list(&tree, &mut found);
    let seen: Vec<_> = found
        .iter()
        .map(|w| (w.id, w.app.as_str(), w.focused))
        .collect();
    assert_eq!(
        seen,
        [(5, "foot", false), (7, "", true), (8, "soffice", false)]
    );
}

#[test]
fn a_region_is_enlarged_to_squares_and_compared_but_for_the_mouse() {
    let black = vec![0; (SIZE[0] * SIZE[1] * 4) as usize];
    let paint = |spots: &[[u32; 2]]| {
        let mut pixels = black.clone();
        for [x, y] in spots {
            let at = ((y * SIZE[0] + x) * 4) as usize;
            pixels
                .iter_mut()
                .skip(at)
                .take(4)
                .for_each(|byte| *byte = 255);
        }
        pixels
    };
    let one = paint(&[[101, 50]]);
    let (large, size, times) = enlarge(&one, [100, 50, 2, 1]).unwrap_or_default();
    assert_eq!((size, times), ([1280, 640], 640));
    let row: Vec<bool> = large
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| pixel[0] == 255)
        .take(1280)
        .collect();
    assert!(
        row.iter()
            .enumerate()
            .all(|(x, white)| *white == (x >= 640))
    );
    assert!(enlarge(&one, [1279, 0, 2, 1]).is_err() && enlarge(&one, [0, 0, 0, 5]).is_err());

    let away = [[900, 700]; 2];
    let area = [90, 40, 20, 20];
    let several: Vec<[u32; 2]> = (90..110).map(|x| [x, 50]).collect();
    assert_eq!(
        unchanged(&black, &one, area, away),
        Ok(true),
        "a speck, such as a caret"
    );
    assert_eq!(unchanged(&black, &paint(&several), area, away), Ok(false));
    assert_eq!(
        unchanged(&black, &paint(&several), area, [[95, 45], [900, 700]]),
        Ok(true),
        "the mouse"
    );
    assert_eq!(
        unchanged(&black, &paint(&several), [300, 300, 9, 9], away),
        Ok(true),
        "elsewhere"
    );
}
