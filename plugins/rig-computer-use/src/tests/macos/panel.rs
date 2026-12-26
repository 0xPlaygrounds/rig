//! The fox's window without Rig, as `examples/panel.rs` shows it, used as a person does while they
//! work in an editor.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use objc2_core_foundation::{CFArray, CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_graphics::{CGWindowListCopyWindowInfo, CGWindowListOption};
use rig_harness::rig_tools::process::Process;
use rig_harness_test_support::scratch_dir;

use super::super::agent::{camera, fox, keep, run};
use super::super::until;
use super::{SCREEN, window};
use crate::input::{Button, Input, chord};
use crate::screen::{lock, shown_size};
use crate::system::windows::in_front as window_in_front;
use crate::system::{Hands, Host};

struct Panel {
    child: Process,
    tell: ChildStdin,
    said: Arc<Mutex<Vec<String>>>,
    /// How much of what it said was read.
    read: usize,
}

impl Panel {
    fn start(args: &[&str]) -> Option<Self> {
        let test = std::env::current_exe().unwrap_or_default();
        let built = test.parent().and_then(Path::parent).unwrap_or(&test);
        let mut command = Command::new(built.join("examples/panel"));
        command
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = Process::start_with_stdio(command).ok()?;
        let id = child.id();
        thread::spawn(move || time_in_the_dock(id));
        let (tell, out) = child.take_stdin().zip(child.take_stdout())?;
        let said = Arc::<Mutex<Vec<String>>>::default();
        let keeps = said.clone();
        thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                println!("    | {line}");
                lock(&keeps).push(line);
            }
        });
        // Bevy and its renderer take a while.
        let begun = Instant::now();
        while !has(&lock(&said), "at At") && begun.elapsed() < Duration::from_secs(60) {
            thread::sleep(PAUSE);
        }
        println!("she is there after {:?}", begun.elapsed());
        Some(Self {
            child,
            tell,
            said,
            read: 0,
        })
    }

    /// Has it do `what`, in a frame of its own.
    fn does(&mut self, what: &str) {
        assert!(writeln!(self.tell, "{what}").is_ok());
        self.says(&format!("did {what}"));
    }

    /// Waits for a line that has `what`, and gives what was said up to there since the last time.
    fn says(&mut self, what: &str) -> Vec<String> {
        until(what, || {
            let said = lock(&self.said);
            let new = said.get(self.read..)?;
            let to = new.iter().position(|line| line.contains(what))?;
            let new = new.get(..=to)?.to_vec();
            self.read += to + 1;
            Some(new)
        })
    }

    /// What it said since the last time.
    fn rest(&mut self) -> Vec<String> {
        let said = lock(&self.said);
        let new = said.get(self.read..).unwrap_or_default().to_vec();
        self.read = said.len();
        new
    }

    /// Has it end by itself.
    fn ends(mut self) {
        self.does("quit");
        let ended = until("its end", || self.child.try_wait().ok().flatten());
        assert!(ended.success(), "{ended}");
    }

    /// Has it end by Ctrl+C.
    fn ends_by_ctrl_c(mut self) {
        let id = self.child.id().to_string();
        run(&Host, "/bin/kill", &["-INT", &id]);
        let ended = until("its end", || self.child.try_wait().ok().flatten());
        assert_eq!(ended.code(), Some(130), "{ended}");
    }

    fn cpu(&self) -> String {
        let id = self.child.id().to_string();
        let time = run(&Host, "/bin/ps", &["-o", "cputime=", "-p", &id]);
        time.trim().to_owned()
    }
}

impl Drop for Panel {
    fn drop(&mut self) {
        self.child.kill().ok();
    }
}

/// What kind of program the system takes it for.
fn kind(id: u32) -> String {
    let script = format!("lsappinfo info -only ApplicationType $(lsappinfo find pid={id})");
    run(&Host, "/bin/sh", &["-c", &script]).trim().to_owned()
}

/// How long a program is one of the Dock's as it starts, as the system tells.
fn time_in_the_dock(id: u32) {
    let begun = Instant::now();
    let mut kinds: Vec<(String, Duration)> = Vec::new();
    while begun.elapsed() < Duration::from_secs(12) {
        let kind = kind(id);
        if kinds.last().is_none_or(|(last, _)| *last != kind) {
            kinds.push((kind, begun.elapsed()));
        }
    }
    println!("what the system calls the program, and since when: {kinds:?}");
}

/// For how long the program shows no window in the second from now, and in how many looks.
fn time_off_the_screen(id: u32) -> (Duration, u32) {
    let shows = || {
        let list = CGWindowListCopyWindowInfo(CGWindowListOption::OptionOnScreenOnly, 0)?;
        // SAFETY: it is documented to hold dictionaries with strings for keys.
        let list =
            unsafe { CFRetained::cast_unchecked::<CFArray<CFDictionary<CFString, CFType>>>(list) };
        let owner = CFString::from_static_str("kCGWindowOwnerPID");
        Some(list.iter().any(|window| {
            let owner = window
                .get(&owner)
                .and_then(|pid| pid.downcast::<CFNumber>().ok());
            owner.and_then(|pid| pid.as_i64()) == Some(i64::from(id))
        }))
    };
    let begun = Instant::now();
    let (mut gone, mut looks, mut last) = (Duration::ZERO, 0, begun);
    while begun.elapsed() < Duration::from_secs(1) {
        let there = shows();
        let now = Instant::now();
        if there == Some(false) {
            gone += now - last;
        }
        (looks, last) = (looks + 1, now);
    }
    (gone, looks)
}

/// The reports the system wrote of programs that crashed.
fn crashes() -> Vec<String> {
    // It writes them a moment after.
    thread::sleep(Duration::from_secs(3));
    let home = std::env::var_os("HOME").unwrap_or_default();
    let reports = fs::read_dir(Path::new(&home).join("Library/Logs/DiagnosticReports"));
    let reports = reports.into_iter().flatten().flatten();
    let names = reports.map(|report| report.file_name().to_string_lossy().into_owned());
    let mut names: Vec<String> = names.filter(|name| name.contains("panel")).collect();
    names.sort();
    names
}

/// The program whose menus the system shows.
fn menus() -> String {
    let script = "ObjC.import('AppKit'); \
                  $.NSWorkspace.sharedWorkspace.menuBarOwningApplication.localizedName.js";
    let said = run(
        &Host,
        "/usr/bin/osascript",
        &["-l", "JavaScript", "-e", script],
    );
    said.trim().to_owned()
}

/// The program that the system says is in front.
fn in_front() -> String {
    let script = "lsappinfo info -only name $(lsappinfo front)";
    let said = run(&Host, "/bin/sh", &["-c", script]);
    said.trim()
        .rsplit('=')
        .next()
        .unwrap_or_default()
        .replace('"', "")
}

fn has(lines: &[String], what: &str) -> bool {
    lines.iter().any(|line| line.contains(what))
}

/// What was typed there, a letter a key.
fn typed(lines: &[String]) -> String {
    let keys = lines
        .iter()
        .filter_map(|line| line.strip_prefix("fox key Character(\""));
    keys.filter_map(|key| key.strip_suffix("\")")).collect()
}

const PAUSE: Duration = Duration::from_millis(300);

#[test]
fn the_foxs_window_never_makes_rig_the_active_program() {
    if std::env::var_os("RIG_DESKTOP").is_none() {
        println!("skipped: it takes over the screen; RIG_DESKTOP=required runs it");
        return;
    }
    let _alone = lock(&SCREEN);
    run(&Host, "/bin/sh", &["-c", "killall -KILL TextEdit || true"]);
    let scratch = scratch_dir("panel");
    let note = scratch.join("panel.txt");
    assert!(fs::write(&note, "").is_ok());
    run(
        &Host,
        "/usr/bin/open",
        &["-a", "TextEdit", &note.to_string_lossy()],
    );
    let editor = window("panel.txt");
    until("the editor in front", || {
        (in_front() == "TextEdit").then_some(())
    });
    let size = shown_size(camera(&Host).size);
    let input = Mutex::new(Input::new(Hands::theirs(), size, None));
    let click = |at| assert_eq!(lock(&input).click(at, Button::Left, 1), Ok(()));
    let hover = |at| {
        assert_eq!(lock(&input).move_to(at), Ok(()));
        thread::sleep(PAUSE);
    };
    let types = |text: &str| assert_eq!(lock(&input).type_text(text, 20), Ok(()));
    let presses = |keys: &str| {
        let keys = chord(keys).unwrap_or_default();
        assert_eq!(lock(&input).press(&keys, 50), Ok(()));
    };
    let saves = |expected: &str| {
        presses("cmd+s");
        let read = || fs::read_to_string(&note).unwrap_or_default();
        let begun = Instant::now();
        while read() != expected && begun.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(read(), expected);
    };
    let still = |when: &str| {
        let now = [in_front(), menus()];
        assert_eq!(
            now,
            ["TextEdit", "TextEdit"],
            "in front, and with the menus, {when}"
        );
    };

    let crashed_before = crashes();

    // She is there at rest, from the start.
    let panel = Panel::start(&[]);
    assert!(panel.is_some());
    let Some(mut panel) = panel else {
        return;
    };
    let panel_id = panel.child.id();
    let see = |what: &str| until(what, || fox(&camera(&Host)));
    let at = see("the fox");
    keep("30-panel-at-rest.png", &camera(&Host));
    still("as she appears");
    let kind = kind(panel.child.id());
    assert!(kind.contains("UIElement"), "not in the Dock: {kind}");
    types("one");
    saves("one");

    // Nothing is done while the mouse is still.
    panel.does("frames");
    let before = panel.cpu();
    thread::sleep(Duration::from_secs(5));
    panel.does("frames");
    println!(
        "five still seconds: from {before} to {} of processor time",
        panel.cpu()
    );
    for x in 0..200 {
        assert_eq!(lock(&input).move_to([200 + x, 300]), Ok(()));
        thread::sleep(Duration::from_millis(10));
    }
    panel.does("frames");
    println!("two seconds of the mouse elsewhere: to {}", panel.cpu());

    // Clicked and dragged, there and back.
    panel.rest();
    hover(at);
    click(at);
    panel.says("clicked");
    still("after a click");
    types("two");
    saves("onetwo");
    // Where `fox` looks for her.
    let to = [at[0] - 150, at[1] - 150];
    assert_eq!(lock(&input).drag(at, to), Ok(()));
    panel.says("dragged");
    still("after a drag");
    let there = see("her where she was dragged");
    keep("31-panel-dragged.png", &camera(&Host));
    println!("dragged from {at:?} to {to:?}, and she is at {there:?}");
    assert!(there[0].abs_diff(to[0]) < 4 && there[1].abs_diff(to[1]) < 4);

    // A whole line, over the editor.
    let writes = |panel: &mut Panel, text: &str| {
        panel.does("line");
        panel.says("fox focused true");
        thread::sleep(PAUSE);
        types(text);
        thread::sleep(PAUSE);
        let said = panel.rest();
        assert_eq!(typed(&said), text, "{said:?}");
        still("while the line is open");
    };
    writes(&mut panel, "secret");
    // A dead key, as input methods compose: Option+E, then E.
    presses("alt+e");
    types("e");
    let said = panel.says("fox commit");
    assert!(has(&said, "fox commit é"), "{said:?}");
    keep("32-panel-line.png", &camera(&Host));
    let gone = thread::scope(|scope| {
        let gone = scope.spawn(|| time_off_the_screen(panel_id));
        thread::sleep(Duration::from_millis(100));
        panel.does("close");
        panel.says("fox focused false");
        // At once: the keys are back where they were.
        types("three");
        gone.join().ok()
    });
    println!("as the line closes, she is off the screen for {gone:?}");
    saves("onetwothree");
    still("once the line is closed");
    assert_eq!(typed(&panel.rest()), "");
    assert!(fox(&camera(&Host)).is_some(), "she stays");

    // By her key, whose modifiers stay down for a while.
    let key = chord("ctrl+alt+cmd").unwrap_or_default();
    let held = lock(&input).holding(&key, |input| {
        input.press(&chord("space")?, 700)?;
        Ok(())
    });
    assert_eq!(held, Ok(()));
    panel.says("Called");
    let held = lock(&input).holding(&key, |input| {
        input.press(&chord("space")?, 50)?;
        assert!(writeln!(panel.tell, "line").is_ok());
        thread::sleep(Duration::from_millis(600));
        Ok(())
    });
    assert_eq!(held, Ok(()));
    thread::sleep(PAUSE);
    let said = panel.rest();
    println!("{said:?}");
    for key in ["Control", "Alt", "Super"] {
        assert!(has(&said, &format!("fox key {key}")), "{key}: {said:?}");
        assert!(has(&said, &format!("fox up {key}")), "{key}: {said:?}");
    }
    assert!(!has(&said, "key Space"), "{said:?}");
    types("later");
    thread::sleep(PAUSE);
    assert_eq!(typed(&panel.rest()), "later");
    panel.does("close");
    panel.says("fox focused false");
    types("four");
    saves("onetwothreefour");

    // A click beside her, within her window, reaches the editor.
    println!("the editor is at {:?}", editor.frame);
    let end = [
        (editor.frame.origin.x + editor.frame.size.width - 60.0) as u32,
        (editor.frame.origin.y + editor.frame.size.height - 45.0) as u32,
    ];
    let beside = [there[0], end[1]];
    assert!(
        there[0] - end[0] < 460 && there[0] - end[0] > 40,
        "{there:?} {end:?}"
    );
    hover(there);
    assert_eq!(lock(&input).drag(there, beside), Ok(()));
    panel.says("dragged");
    see("her beside the editor");
    presses("cmd+up");
    hover(end);
    click(end);
    thread::sleep(PAUSE);
    keep("33-panel-over-the-editor.png", &camera(&Host));
    assert!(!has(&panel.rest(), "clicked"));
    types("!");
    saves("onetwothreefour!");

    // Beside a program that fills the screen.
    presses("ctrl+cmd+f");
    thread::sleep(Duration::from_secs(3));
    keep("34-panel-full-screen.png", &camera(&Host));
    see("her over a program that fills the screen");
    writes(&mut panel, "full");
    panel.does("close");
    panel.says("fox focused false");
    types("5");
    saves("onetwothreefour!5");
    still("in full screen");
    presses("ctrl+cmd+f");
    thread::sleep(Duration::from_secs(2));

    // Closed with the line open, and made and used again, twice.
    let mut text = fs::read_to_string(&note).unwrap_or_default();
    for _ in 0..2 {
        panel.does("line");
        panel.says("fox focused true");
        panel.does("away");
        until("her to go", || fox(&camera(&Host)).is_none().then_some(()));
        types("6");
        text.push('6');
        saves(&text);
        thread::sleep(PAUSE);
        still("once she is closed");
        panel.does("close");
        panel.does("back");
        hover(see("her again"));
        click(see("her again"));
        panel.says("clicked");
        still("after a click on her again");
        writes(&mut panel, "again");
        panel.does("close");
        panel.says("fox focused false");
    }
    panel.ends();
    let panel = Panel::start(&[]);
    assert!(panel.is_some());
    let Some(mut panel) = panel else {
        return;
    };
    see("her for the last time");
    panel.does("line");
    panel.says("fox focused true");
    panel.ends_by_ctrl_c();
    assert_eq!(crashes(), crashed_before, "no crash report was written");

    beside_rigs_own(&see, &hover, &click, &types);
    assert_eq!(crashes(), crashed_before, "no crash report was written");
    run(&Host, "/usr/bin/killall", &["-KILL", "TextEdit"]);
    fs::remove_dir_all(&scratch).ok();
}

/// With a window as Rig's own beside her: it gets the keys back while Rig is the active program, is
/// never raised, and she stays without it.
fn beside_rigs_own(
    see: &dyn Fn(&str) -> [u32; 2],
    hover: &dyn Fn([u32; 2]),
    click: &dyn Fn([u32; 2]),
    types: &dyn Fn(&str),
) {
    let panel = Panel::start(&["own"]);
    assert!(panel.is_some());
    let Some(mut panel) = panel else {
        return;
    };
    // Bevy asks for it to be the active program, which macOS may refuse.
    thread::sleep(Duration::from_secs(1));
    if in_front() != "panel" {
        println!("in front is {}", in_front());
        click([40, 150]);
    }
    panel.says("own focused true");
    let at = see("the fox beside Rig's own window");
    keep("35-panel-beside-own.png", &camera(&Host));
    hover(at);
    click(at);
    panel.says("clicked");
    panel.does("line");
    panel.says("fox focused true");
    thread::sleep(PAUSE);
    types("hers");
    panel.does("close");
    panel.says("own focused true");
    types("x");
    let said = panel.says("own key Character(\"x\")");
    println!("{said:?}");

    // Another program in front again, over Rig's own window.
    run(&Host, "/usr/bin/open", &["-a", "TextEdit"]);
    until("the editor in front", || {
        (in_front() == "TextEdit").then_some(())
    });
    let before = window_in_front();
    click(at);
    panel.says("clicked");
    panel.does("line");
    panel.says("fox focused true");
    panel.does("close");
    panel.says("fox focused false");
    assert_eq!(in_front(), "TextEdit");
    assert_eq!(window_in_front(), before);
    panel.does("minimize");
    thread::sleep(Duration::from_secs(1));
    see("her with Rig's own window minimized");
    panel.does("own gone");
    thread::sleep(PAUSE);
    see("her without Rig's own window");
    click(at);
    panel.says("clicked");
    keep("36-panel-alone.png", &camera(&Host));
    panel.ends();
}
