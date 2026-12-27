//! A real Mac, used through the tool itself and checked by what its programs then hold. It takes
//! over the screen, so it runs only where `RIG_DESKTOP=required`, as in CI's Mac jobs.
//! `RIG_DESKTOP_SEEN` is a folder for pictures of each step.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use objc2_core_foundation::{CGPoint, CGRect};
use objc2_core_graphics::{
    CGEvent, CGEventTapLocation, CGEventType, CGMainDisplayID, CGMouseButton,
};
use rig_harness::rig_tools::process::Process;
use rig_harness_test_support::scratch_dir;
use serde_json::json;

use super::agent::{Agent, camera, fox, glows, in_rig, keep, run, sees_as_in, touches};
use super::fox::{Person, calls_33, costs, example};
use super::until;
use crate::act::unchanged;
use crate::desk::Place;
use crate::fox::{MARGIN, Mood, SCALE, SIDE};
use crate::input::Input;
use crate::screen::{Wait, lock, shown_size};
use crate::system::windows::{Info, all};
use crate::system::{Element, Hands, Host};

mod gone;
mod panel;
mod window;

const NOTE: &str = "note.txt";
/// Held by the test that uses the screen.
static SCREEN: Mutex<()> = Mutex::new(());

/// Someone else's hand on the mouse.
fn nudge() {
    let at = CGPoint::new(300.0, 300.0);
    let event = CGEvent::new_mouse_event(None, CGEventType::MouseMoved, at, CGMouseButton::Left);
    CGEvent::post(CGEventTapLocation::HIDEventTap, event.as_deref());
}

fn window(title: &str) -> Info {
    until(title, || {
        let windows = all().into_iter();
        let mut named = windows.filter(|window| format!("{window:?}").contains(title));
        named.next()
    })
}

/// A place in a window, as in the picture: these screens are not dense.
fn within(frame: CGRect, x: f64, y: f64) -> [u32; 2] {
    [
        (frame.origin.x + x).round() as u32,
        (frame.origin.y + y).round() as u32,
    ]
}

fn text_area(element: &Element, depth: u32) -> Option<CGRect> {
    if element.text("AXRole").as_deref() == Some("AXTextArea") {
        return element.frame();
    }
    let within = (depth > 0).then(|| element.elements("AXChildren"));
    let mut within = within.into_iter().flatten();
    within.find_map(|child| text_area(&child, depth - 1))
}

/// The middle of the button that is said to be `name`.
fn button(element: &Element, name: &str, depth: u32) -> Option<[u32; 2]> {
    let names = ["AXDescription", "AXTitle", "AXIdentifier"];
    let is = |attribute| element.text(attribute).as_deref() == Some(name);
    if element.text("AXRole").as_deref() == Some("AXButton") && names.into_iter().any(is) {
        let frame = element.frame()?;
        return Some(within(
            frame,
            frame.size.width / 2.0,
            frame.size.height / 2.0,
        ));
    }
    let within = (depth > 0).then(|| element.elements("AXChildren"));
    let mut within = within.into_iter().flatten();
    within.find_map(|child| button(&child, name, depth - 1))
}

#[test]
fn a_mac_is_used_until_someone_touches_it() {
    if std::env::var_os("RIG_DESKTOP").is_none() {
        println!("skipped: it takes over the screen; RIG_DESKTOP=required runs it");
        return;
    }
    let _alone = lock(&SCREEN);
    let scratch = scratch_dir("mac");
    let note = scratch.join(NOTE);
    assert!(fs::write(&note, "").is_ok());
    let agent = Agent::new(&Host);

    // It sees what the system's own screenshot does.
    let looked = agent.done(json!({"action": "look"}));
    println!("main screen {}: {looked:.400}", CGMainDisplayID());
    let fox_at = until("the fox", || {
        let seen = camera(&Host);
        glows(&seen, Mood::Thinking).then(|| fox(&seen)).flatten()
    });
    agent.keep("01-the-fox.png");
    let theirs = scratch.join("theirs.png");
    run(
        &Host,
        "/usr/sbin/screencapture",
        &["-x", &theirs.to_string_lossy()],
    );
    sees_as_in(&agent, &theirs);

    let second = Agent::new(&Host).does(json!({"action": "look"})).err();
    let second = second.unwrap_or_default();
    assert!(
        second.contains("another Rig is using the computer"),
        "{second}"
    );

    editor(&agent, &note);
    calculator(&agent);

    // Between windows, by their numbers.
    let id = window(NOTE).id;
    agent.done(json!({"action": "focus", "window": id}));
    assert_eq!(agent.window(NOTE), Some((id, true)));
    agent.keep("08-back-to-the-editor.png");
    let gone = agent.does(json!({"action": "focus", "window": 999_999_999_u64}));
    assert!(gone.is_err_and(|why| why.contains("no window #999999999")));
    let failed = agent.done(json!({"action": "open", "argv": ["open", "-a", "No Such App"]}));
    assert!(
        failed.contains("failed with") && failed.contains("No Such App"),
        "{failed:.300}"
    );

    // Doing nothing for a while, it is not taken for someone.
    thread::sleep(Duration::from_secs(1));
    assert!(!agent.told.load(Ordering::Relaxed), "nobody touched it");
    // Another program's, through the system's own scripting.
    let elsewhere = || {
        let script = "tell application \"System Events\" to key code 124";
        run(&Host, "/usr/bin/osascript", &["-e", script]);
    };
    touches(agent, [&elsewhere, &nudge], "cmd+a", &note);
    run(
        &Host,
        "/usr/bin/killall",
        &["-KILL", "TextEdit", "Calculator"],
    );
    let second = scratch.join("second.txt");
    assert!(fs::write(&second, "").is_ok());
    let editor = ["open", "-a", "TextEdit", &second.to_string_lossy()];
    in_rig(&Host, &editor, ["TextEdit", "cmd+s"], &second, &nudge);
    under_the_fox(fox_at);
    run(
        &Host,
        "/usr/bin/killall",
        &["-KILL", "TextEdit", "Calculator"],
    );
    let third = scratch.join("third.txt");
    assert!(fs::write(&third, "").is_ok());
    let file = third.to_string_lossy();
    run(&Host, "/usr/bin/open", &["-a", "TextEdit", &file]);
    window("third.txt");
    thread::sleep(Duration::from_secs(2));
    let size = shown_size(camera(&Host).size);
    let person = Person {
        input: &Mutex::new(Input::new(Hands::theirs(), size, None)),
        title: "third.txt",
        file: &third,
        save: "cmd+s",
        key: Some("ctrl+alt+cmd+space"),
    };
    let told = scratch.join("told");
    let rig = in_a_terminal(&scratch, &[format!("RIG_FOX_TOLD={}", told.display())], "");
    calls_33(&Host, &person, ("mac", &told), &nudge);
    // Its terminal goes, and she with it.
    let pid = run(&Host, "/usr/bin/pgrep", &["-x", "fox"]);
    let round = std::env::var("ROUND").unwrap_or_default();
    println!(
        "told before: {}",
        fs::read_to_string(&told)
            .unwrap_or_default()
            .replace(&"x".repeat(100), "")
    );
    assert!(rig.is_some_and(|mut rig| rig.kill().is_ok()));
    let took = gone::goes(pid.trim(), &format!("test-{round}"));
    println!(
        "GONE after the test {round}: {} ms; {}",
        took.as_millis(),
        fs::read_to_string(&told)
            .unwrap_or_default()
            .rsplit("\"ends\"")
            .next()
            .unwrap_or_default()
    );
    until("her to go", || fox(&camera(&Host)).is_none().then_some(()));
    run(&Host, "/usr/bin/killall", &["-KILL", "TextEdit"]);
    fs::remove_dir_all(&scratch).ok();
}

/// Rig in a terminal and in its own window, with her and without.
#[test]
fn what_the_fox_costs() {
    if std::env::var_os("RIG_DESKTOP").is_none() {
        println!("skipped: it takes over the screen; RIG_DESKTOP=required runs it");
        return;
    }
    let _screen = lock(&SCREEN);
    for (kind, window, fox) in [
        ("a terminal alone", false, false),
        ("a terminal and the fox", false, true),
        ("a window alone", true, false),
        ("a window and the fox", true, true),
    ] {
        let scratch = scratch_dir("costs");
        let rig = Mutex::new(None);
        let start = |keeps: &[String]| {
            let mut keeps = keeps.to_vec();
            keeps.extend((!fox).then(|| "RIG_NO_FOX=1".to_owned()));
            let shows = if window { "--window" } else { "" };
            *lock(&rig) = in_a_terminal(&scratch, &keeps, shows);
        };
        let pid = || {
            let example = example();
            let found = run(&Host, "/usr/bin/pgrep", &["-x", "fox"]);
            println!("{} runs as {found}", example.display());
            found.lines().next()?.trim().parse().ok()
        };
        costs(&Host, kind, &start, &scratch.join("stalls"), &pid);
        if let Some(rig) = lock(&rig).as_mut() {
            assert!(rig.kill().is_ok());
        }
        thread::sleep(Duration::from_secs(2));
        fs::remove_dir_all(&scratch).ok();
    }
}

/// Over SSH, with someone at the screen of the same Mac: it is not theirs who logged in.
#[test]
fn there_is_no_fox_over_ssh() {
    if std::env::var_os("RIG_SSH").is_none() {
        println!("skipped: RIG_SSH is the command that logs in to this Mac");
        return;
    }
    let _screen = lock(&SCREEN);
    let scratch = scratch_dir("ssh");
    let told = scratch.join("told");
    let line = line(
        &scratch,
        &[format!("RIG_FOX_TOLD='{}'", told.display())],
        "",
    );
    let rig = starts("/bin/sh", &["-c", "exec $RIG_SSH -tt \"$0\"", &line]);
    until("Rig over SSH", || told.exists().then_some(()));
    // At the screen she is there well before that.
    thread::sleep(Duration::from_secs(5));
    let seen = camera(&Host);
    keep("50-over-ssh.png", &seen);
    assert_eq!(fox(&seen), None);
    assert!(rig.is_some_and(|mut rig| rig.kill().is_ok()));
    fs::remove_dir_all(&scratch).ok();
}

/// What a shell is told to start the example in a terminal.
fn line(scratch: &Path, keeps: &[String], args: &str) -> String {
    format!(
        "stty rows 40 cols 120; RIG_HOME='{}' {} exec '{}' {args}",
        scratch.join("home").display(),
        keeps.join(" "),
        example().display()
    )
}

/// The example with `args`, started in a terminal as Rig is on a Mac.
fn in_a_terminal(scratch: &Path, keeps: &[String], args: &str) -> Option<Process> {
    let line = line(scratch, keeps, args);
    starts(
        "/usr/bin/script",
        &["-q", "/dev/null", "/bin/sh", "-c", &line],
    )
}

fn starts(program: &str, args: &[&str]) -> Option<Process> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let started = Process::start_with_stdio(command);
    assert!(started.is_ok(), "{:?}", started.err());
    started.ok()
}

/// Typing, shortcuts, clicks, a drag and scrolling, by what TextEdit saves.
fn editor(agent: &Agent, note: &Path) {
    let file = note.to_string_lossy();
    let opened = agent.done(json!({"action": "open", "argv": ["open", "-a", "TextEdit", file]}));
    assert!(
        opened.contains("TextEdit") && opened.contains(NOTE),
        "{opened:.500}"
    );
    until("the editor in front", || {
        let looked = agent.done(json!({"action": "look"}));
        looked
            .lines()
            .any(|line| line.contains("TextEdit") && line.ends_with("in front"))
            .then_some(())
    });
    let saves = |expected: &str| {
        agent.keys("cmd+s");
        let begun = Instant::now();
        let read = || fs::read_to_string(note).unwrap_or_default();
        while read() != expected && begun.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(read(), expected);
    };
    // Longer than is typed at once, with what no key has.
    let written = "Zephyr typed this through the Mac's own keyboard: ça va, 平均, 🦊 ~100% {it's} \"fine\".\n\tAnd a second line, with a tab before it.";
    agent.type_text(written);
    agent.keep("02-typed.png");
    saves(written);

    let area = until("the text", || {
        let app = Element::application(window(NOTE).pid);
        app.elements("AXWindows")
            .iter()
            .find_map(|window| text_area(window, 8))
    });
    // Twice on its first word, then typed over.
    let word = within(area, 20.0, 8.0);
    agent.done(json!({"action": "click", "at": word, "clicks": 2}));
    agent.type_text("Fox");
    saves(&written.replacen("Zephyr", "Fox", 1));
    // From the start to a click with Shift: all of the text.
    agent.keys("cmd+up");
    let end = within(area, area.size.width / 2.0, 120.0);
    agent.done(json!({"action": "click", "at": end, "hold": "shift"}));
    agent.type_text("replaced");
    saves("replaced");
    agent.keys("cmd+z");
    agent.keys("cmd+a");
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

    // A window follows its title bar.
    let before = window(NOTE).frame;
    let from = within(before, before.size.width * 0.75, 12.0);
    let to = [from[0] + 60, from[1] + 90];
    agent.done(json!({"action": "drag", "at": from, "to": to}));
    let after = window(NOTE).frame;
    let moved = [
        after.origin.x - before.origin.x,
        after.origin.y - before.origin.y,
    ];
    assert!(
        (moved[0] - 60.0).abs() < 4.0 && (moved[1] - 90.0).abs() < 4.0,
        "{moved:?}"
    );
    agent.keep("03-dragged.png");

    // Many lines, scrolled up from the last.
    let lines: Vec<String> = (1..=120).map(|line| format!("line {line}\n")).collect();
    agent.keys("cmd+a");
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
    let middle = within(after, after.size.width / 2.0, after.size.height / 2.0);
    let (then, size) = look();
    // The numbers after `line`.
    let [left, top] = within(after, 41.0, after.size.height / 2.0 - 100.0);
    let text = [left, top, 22, 200];
    let far = [[0, 0]; 2];
    agent.done(json!({"action": "scroll", "at": middle, "amount": -10}));
    let (now, _) = look();
    assert_eq!(
        unchanged([&then, &now], size, text, far),
        Ok(false),
        "scrolled up"
    );
    agent.keep("04-scrolled-up.png");
    agent.done(json!({"action": "scroll", "at": middle, "amount": 50}));
    until("the lines back down", || {
        let (now, _) = look();
        (unchanged([&then, &now], size, text, far) == Ok(true)).then_some(())
    });
    saves(&lines.concat());
    let zoomed = agent.done(json!({"action": "look", "region": [text[0], text[1], 160, 100]}));
    assert!(zoomed.contains("8 times as large"), "{zoomed:.300}");
}

/// The middle of a button of the calculator.
fn calculators(name: &str) -> [u32; 2] {
    until(name, || {
        let app = Element::application(window("Calculator").pid);
        let windows = app.elements("AXWindows");
        windows.iter().find_map(|window| button(window, name, 12))
    })
}

/// What it shows, by copying it.
fn calculated(agent: &Agent) -> String {
    run(&Host, "/usr/bin/pbcopy", &[]);
    agent.keys("cmd+c");
    run(&Host, "/usr/bin/pbpaste", &[]).trim().to_owned()
}

/// Where its title bar has nothing on it.
fn handle() -> [u32; 2] {
    let frame = window("Calculator").frame;
    within(frame, frame.size.width * 0.4, 12.0)
}

/// Clicks that go where they are aimed.
fn calculator(agent: &Agent) {
    agent.done(json!({"action": "open", "argv": ["open", "-a", "Calculator"]}));
    calculators("7");
    // Clear of the Dock.
    agent.done(json!({"action": "drag", "at": handle(), "to": [420, 130]}));
    for name in ["1", "7", "Multiply", "2", "3", "Equals"] {
        agent.click(calculators(name));
    }
    agent.keep("05-calculated.png");
    assert_eq!(calculated(agent), "391");
}

/// Clicks go through the fox, to the calculator's + below it.
fn under_the_fox(fox: [u32; 2]) {
    let agent = Agent::new(&Host);
    agent.done(json!({"action": "open", "argv": ["open", "-a", "Calculator"]}));
    let near = (SIDE / SCALE / 4) as u32;
    let mut plus = calculators("Add");
    // A window sticks at the edges of the screen and the Dock, and goes on when dragged again.
    for _ in 0..8 {
        let from = handle();
        let to = [0, 1].map(|side: usize| {
            let at = |place: [u32; 2]| place.get(side).copied().unwrap_or_default();
            (at(from) + at(fox)).saturating_sub(at(plus))
        });
        agent.done(json!({"action": "drag", "at": from, "to": to}));
        plus = calculators("Add");
        println!("the + is at {plus:?}, the fox at {fox:?}");
        if plus[0].abs_diff(fox[0]) < near && plus[1].abs_diff(fox[1]) < near {
            break;
        }
    }
    assert!(
        plus[0].abs_diff(fox[0]) < near && plus[1].abs_diff(fox[1]) < near,
        "the + is at {plus:?} and the fox at {fox:?}, {MARGIN} from the corner"
    );
    agent.keys("escape");
    agent.keep("10-under-the-fox.png");
    agent.type_text("5");
    agent.click(plus);
    agent.type_text("6");
    agent.keys("Return");
    agent.keep("11-clicked-through-the-fox.png");
    assert_eq!(calculated(&agent), "11");
}
