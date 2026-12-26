//! A real desktop, where the programs for one are installed. `RIG_DESKTOP=required`
//! fails without them, as CI's window job does.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rig_harness::prelude::Wake;
use rig_harness::rig_tools::process::{Process, Spawn};
use rig_harness_test_support::scratch_dir;
use serde_json::{Value, json};

use crate::act::{ActArgs, Place, unchanged};
use crate::computer::{self, Hold};
use crate::fox::{Mood, picture};
use crate::input::chord;
use crate::screen::{Picture, lock, shown_size};
use crate::tool::{Slot, act};
use crate::virtual_desktop::{Desktop, Drawn, SIZE, list, quote};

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
    let required = std::env::var_os("RIG_DESKTOP").is_some();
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
    let first = slot
        .running()
        .and_then(|desktop| desktop.screen().picture().ok());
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
        lock(desktop.input()).holding(&ctrl, |_| Err::<(), _>("planned".to_owned()))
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
    let shown = desktop.and_then(|desktop| Ok((desktop.drawn, desktop.screen().settled(0)?)));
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
    let shot = Picture::new(one.clone(), SIZE);
    let (large, size, times) = shot.closer([100, 50, 2, 1]).unwrap_or_default();
    assert_eq!((size, times), ([1280, 640], 640.0));
    let white = |pixel: &[u8; 4]| pixel[0] == 255;
    let row: Vec<bool> = large
        .as_chunks::<4>()
        .0
        .iter()
        .map(white)
        .take(1280)
        .collect();
    assert!(
        row.iter()
            .enumerate()
            .all(|(x, white)| *white == (x >= 640))
    );
    assert!(shot.closer([1279, 0, 2, 1]).is_err() && shot.closer([0, 0, 0, 5]).is_err());

    let away = [[900, 700]; 2];
    let area = [90, 40, 20, 20];
    let several: Vec<[u32; 2]> = (90..110).map(|x| [x, 50]).collect();
    let several = paint(&several);
    let same = |now: &[u8], area, mice| unchanged([&black, now], SIZE, area, mice);
    assert_eq!(same(&one, area, away), Ok(true), "a speck, such as a caret");
    assert_eq!(same(&several, area, away), Ok(false));
    assert_eq!(
        same(&several, area, [[95, 45], [900, 700]]),
        Ok(true),
        "the mouse"
    );
    assert_eq!(
        same(&several, [300, 300, 9, 9], away),
        Ok(true),
        "elsewhere"
    );
}

#[test]
fn a_large_screen_is_shown_smaller_and_looked_at_closely_as_it_is() {
    assert_eq!(shown_size([1280, 800]), [1280, 800]);
    assert_eq!(shown_size([3024, 1964]), [1512, 982], "a whole factor");
    assert_eq!(shown_size([1920, 1080]), [1600, 900]);
    assert_eq!(shown_size([3840, 2160]), [1600, 900]);
    // Every other column white: grey when shown, sharp from close by.
    let pixels: Vec<u8> = (0..3024 * 4)
        .flat_map(|x| [if x % 2 == 0 { 255 } else { 0 }; 4])
        .collect();
    let screen = Picture::new(pixels, [3024, 4]);
    let (shown, size) = screen.shown();
    assert_eq!(size, [1512, 2]);
    assert!(shown.as_chunks::<4>().0.iter().all(|pixel| pixel[0] == 127));
    let (close, size, times) = screen.closer([0, 0, 1512, 2]).unwrap_or_default();
    assert_eq!((size, times), ([1512, 2], 1.0), "all of it is no closer");
    assert!(close.as_chunks::<4>().0.iter().all(|pixel| pixel[0] == 127));
    let (close, size, times) = screen.closer([0, 0, 40, 2]).unwrap_or_default();
    assert_eq!((size, times), ([1280, 64], 32.0));
    let row: Vec<u8> = close
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| pixel[0])
        .take(48)
        .collect();
    let bars: Vec<u8> = [[255; 16], [0; 16], [255; 16]].concat();
    assert_eq!(row, bars);
}

/// A virtual desktop stands in for the person's computer, and its own mouse for the person's hand.
#[test]
fn the_persons_computer_is_used_until_they_touch_it() {
    if !installed() {
        println!("skipped: needs a virtual desktop's programs");
        return;
    }
    let started = Desktop::start(|| {});
    assert!(started.is_ok(), "{:?}", started.err());
    let Ok(desktop) = started else {
        return;
    };
    let told = Arc::new(AtomicBool::new(false));
    let does = |hold: &Hold, args: Value| {
        let args: ActArgs = serde_json::from_value(args).map_err(|why| why.to_string())?;
        let told = told.clone();
        let taken = move || told.store(true, Ordering::Relaxed);
        let done = computer::act(hold, &args, Some(&desktop.socket), taken);
        done.map(|output| output.render())
    };
    let done = |hold: &Hold, args: Value| {
        let answer = does(hold, args);
        assert!(answer.is_ok(), "{answer:?}");
        answer.unwrap_or_default()
    };
    let fox = |mood: Mood| {
        let shown = desktop.screen().picture().unwrap_or_default();
        let corner = [SIZE[0] - 36 - 28, SIZE[1] - 36 - 28, 56, 56];
        let rows = crate::screen::rows(&shown.pixels, SIZE[0], corner);
        // By the glow just above its head: its strongest colour.
        let glow = rows
            .skip(18)
            .take(2)
            .flat_map(|row| row.iter().skip(26).take(4));
        let sum = glow.fold([0_u32; 3], |[b, g, r], pixel| {
            [
                b + u32::from(pixel[0]),
                g + u32::from(pixel[1]),
                r + u32::from(pixel[2]),
            ]
        });
        let [blue, _, red] = sum;
        match mood {
            Mood::Stopped | Mood::Acting => red > blue * 3 / 2,
            Mood::Looking | Mood::Thinking => blue > red * 3 / 2,
        }
    };
    let here = || {
        desktop.screen().picture().is_ok_and(|shown| {
            // Its fur is on the screen.
            shown
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| **pixel == [58, 112, 226, 255])
                .count()
                > 100
        })
    };

    let hold = Hold::default();
    let looked = done(&hold, json!({"action": "look"}));
    assert!(
        looked.contains("1280x800") && looked.contains("Windows: none"),
        "{looked:.300}"
    );
    until("the fox", || (here() && fox(Mood::Thinking)).then_some(()));
    let second = does(&Hold::default(), json!({"action": "look"}))
        .err()
        .unwrap_or_default();
    assert!(
        second.contains("another Rig is using the computer"),
        "{second}"
    );

    // It is worked on as an own one is, also with text longer than is typed at once.
    let opened = done(&hold, json!({"action": "open", "argv": ["foot"]}));
    assert!(
        opened.contains("foot") && opened.contains("in front"),
        "{opened:.300}"
    );
    let scratch = scratch_dir("computer");
    let file = scratch.join("typed").to_string_lossy().into_owned();
    let written = "One hundred characters, more or less, so that it takes a rest or two — ça va, 平均, 🦊 and done.";
    let line = format!("printf %s {} >{}\n", quote(written), quote(&file));
    done(&hold, json!({"action": "type", "text": line}));
    let typed = until("the typed text", || {
        fs::read_to_string(&file)
            .ok()
            .filter(|text| !text.is_empty())
    });
    assert_eq!(typed, written);
    done(
        &hold,
        json!({"action": "key", "keys": "shift", "hold_ms": 900}),
    );
    let missing = done(&hold, json!({"action": "open", "argv": ["false"]}));
    assert!(missing.contains("failed with"), "{missing:.300}");

    // The person moves the mouse while the agent thinks.
    assert!(
        !told.load(Ordering::Relaxed),
        "the agent's own input was taken for theirs"
    );
    std::thread::sleep(Duration::from_millis(600));
    assert!(!told.load(Ordering::Relaxed), "nobody touched anything");
    let nudge = |x: u32| assert_eq!(lock(desktop.input()).move_to([x, 300]), Ok(()));
    nudge(300);
    until("the touch to be noticed", || {
        told.load(Ordering::Relaxed).then_some(())
    });
    let after = does(&hold, json!({"action": "key", "keys": "x"}))
        .err()
        .unwrap_or_default();
    assert!(after.contains("the user touched the mouse"), "{after}");
    done(&hold, json!({"action": "close"}));
    until("the fox to turn red", || fox(Mood::Stopped).then_some(()));
    until("the fox to go", || (!here()).then_some(()));

    // Asked again, an agent may have it again; and they stop it in the middle of a long act.
    let hold = Hold::default();
    let long = json!({"action": "type", "text": "x".repeat(3_000)});
    let begun = Instant::now();
    let stopped = std::thread::scope(|scope| {
        let typing = scope.spawn(|| does(&hold, long));
        std::thread::sleep(Duration::from_millis(1_500));
        for x in 0..40 {
            nudge(300 + x);
            std::thread::sleep(Duration::from_millis(30));
        }
        typing.join().ok()
    });
    let why = stopped.and_then(Result::err).unwrap_or_default();
    assert!(why.contains("the user touched the mouse"), "{why}");
    assert!(
        begun.elapsed() < Duration::from_secs(4),
        "it went on for {:?}",
        begun.elapsed()
    );
    done(&hold, json!({"action": "close"}));
    fs::remove_dir_all(&scratch).ok();
}

#[test]
fn the_fox_is_one_size_and_solid_only_where_it_is() {
    for mood in [Mood::Looking, Mood::Acting, Mood::Thinking, Mood::Stopped] {
        let pixels = picture(mood);
        assert_eq!(pixels.len(), 112 * 112 * 4);
        let pixels = pixels.as_chunks::<4>().0;
        assert_eq!(pixels.first(), Some(&[0; 4]), "nothing in the corner");
        let solid = pixels.iter().filter(|pixel| pixel[3] == 255).count();
        assert_eq!(solid % 16, 0, "whole dots");
        assert!((2_000..3_500).contains(&solid), "{solid}");
        // Wayland wants no colour stronger than its alpha.
        assert!(
            pixels
                .iter()
                .all(|[blue, green, red, alpha]| blue.max(green).max(red) <= alpha)
        );
    }
}
