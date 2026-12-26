//! The fox's window without Rig, as `examples/panel.rs` shows it, used as a person does while they
//! work in an editor.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use objc2_core_foundation::{
    CFArray, CFDictionary, CFNumber, CFRetained, CFString, CFType, CGRect,
};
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

    fn shown(args: &[&str]) -> Option<Self> {
        let panel = Self::start(args);
        assert!(panel.is_some(), "it did not start");
        panel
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
        let ended = end(&mut self.child);
        assert!(ended.success(), "{ended}");
    }

    /// Has it end by Ctrl+C.
    fn ends_by_ctrl_c(mut self) {
        let id = self.child.id().to_string();
        run(&Host, "/bin/kill", &["-INT", &id]);
        let ended = end(&mut self.child);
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

/// Waits for its end, and else says where each of its threads is.
pub fn end(child: &mut Process) -> ExitStatus {
    let ended = child.wait_for(Duration::from_secs(8));
    if ended.is_ok_and(|ended| ended.is_none()) {
        let id = child.id().to_string();
        println!("{}", run(&Host, "/usr/bin/sample", &[&id, "1", "-mayDie"]));
    }
    until("its end", || child.try_wait().ok().flatten())
}

/// What kind of program the system takes it for.
pub fn kind(id: u32) -> String {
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
pub fn in_front() -> String {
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

pub const PAUSE: Duration = Duration::from_millis(300);

/// A person at work in an editor, for as long as nobody else uses the screen.
pub struct Work {
    pub input: Mutex<Input>,
    pub scratch: PathBuf,
    note: PathBuf,
    crashed: Vec<String>,
    _alone: MutexGuard<'static, ()>,
}

impl Work {
    /// None where the screen is not to be taken over.
    pub fn begin(name: &str) -> Option<Self> {
        if std::env::var_os("RIG_DESKTOP").is_none() {
            println!("skipped: it takes over the screen; RIG_DESKTOP=required runs it");
            return None;
        }
        let alone = lock(&SCREEN);
        run(&Host, "/bin/sh", &["-c", "killall -KILL TextEdit || true"]);
        let scratch = scratch_dir(name);
        let title = format!("{name}.txt");
        let note = scratch.join(&title);
        assert!(fs::write(&note, "").is_ok());
        let file = note.to_string_lossy();
        run(&Host, "/usr/bin/open", &["-a", "TextEdit", &file]);
        window(&title);
        until("the editor in front", || {
            (in_front() == "TextEdit").then_some(())
        });
        let size = shown_size(camera(&Host).size);
        Some(Self {
            input: Mutex::new(Input::new(Hands::theirs(), size, None)),
            scratch,
            note,
            crashed: crashes(),
            _alone: alone,
        })
    }

    /// Where the editor is, once it no longer grows as it opens.
    fn editor(&self) -> CGRect {
        let title = self.note.file_name().unwrap_or_default().to_string_lossy();
        let mut before = CGRect::ZERO;
        until("the editor to be still", || {
            let now = window(&title).frame;
            let still = now == before && now.size.width > 300.0;
            before = now;
            thread::sleep(PAUSE);
            still.then_some(now)
        })
    }

    pub fn click(&self, at: [u32; 2]) {
        assert_eq!(lock(&self.input).click(at, Button::Left, 1), Ok(()));
    }

    pub fn hover(&self, at: [u32; 2]) {
        assert_eq!(lock(&self.input).move_to(at), Ok(()));
        thread::sleep(PAUSE);
    }

    pub fn types(&self, text: &str) {
        assert_eq!(lock(&self.input).type_text(text, 20), Ok(()));
    }

    pub fn presses(&self, keys: &str) {
        let keys = chord(keys).unwrap_or_default();
        assert_eq!(lock(&self.input).press(&keys, 50), Ok(()));
    }

    /// The editor holds `expected`.
    pub fn saves(&self, expected: &str) {
        self.presses("cmd+s");
        let read = || fs::read_to_string(&self.note).unwrap_or_default();
        let begun = Instant::now();
        while read() != expected && begun.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(read(), expected);
    }

    /// The editor is the active program still.
    fn still(&self, when: &str) {
        let now = [in_front(), menus()];
        let editor = ["TextEdit", "TextEdit"];
        assert_eq!(now, editor, "in front, and with the menus, {when}");
    }

    pub fn ends(self) {
        assert_eq!(crashes(), self.crashed, "no crash report was written");
        run(&Host, "/usr/bin/killall", &["-KILL", "TextEdit"]);
        fs::remove_dir_all(&self.scratch).ok();
    }
}

/// Where she is.
pub fn see(what: &str) -> [u32; 2] {
    until(what, || fox(&camera(&Host)))
}

/// Opens her line and types `text`, which she gets and nobody else.
fn writes(work: &Work, panel: &mut Panel, text: &str) {
    panel.does("line");
    panel.says("fox focused true");
    thread::sleep(PAUSE);
    work.types(text);
    thread::sleep(PAUSE);
    let said = panel.rest();
    assert_eq!(typed(&said), text, "{said:?}");
    work.still("while the line is open");
}

#[test]
fn the_foxs_window_closes_and_ends_cleanly() {
    let Some(work) = Work::begin("closes") else {
        return;
    };
    let Some(mut panel) = Panel::shown(&[]) else {
        return;
    };
    see("her");
    // Closed with the line open, and made and used again, twice.
    let mut text = String::new();
    for _ in 0..2 {
        panel.does("line");
        panel.says("fox focused true");
        panel.does("away");
        until("her to go", || fox(&camera(&Host)).is_none().then_some(()));
        work.types("6");
        text.push('6');
        work.saves(&text);
        thread::sleep(PAUSE);
        work.still("once she is closed");
        panel.does("close");
        panel.does("back");
        work.hover(see("her again"));
        work.click(see("her again"));
        panel.says("clicked");
        work.still("after a click on her again");
        writes(&work, &mut panel, "again");
        panel.does("close");
        panel.says("fox focused false");
    }
    panel.ends();
    let Some(mut panel) = Panel::shown(&[]) else {
        return;
    };
    see("her for the last time");
    panel.does("line");
    panel.says("fox focused true");
    panel.ends_by_ctrl_c();
    work.ends();
}

#[test]
fn the_foxs_window_never_makes_rig_the_active_program() {
    let Some(work) = Work::begin("panel") else {
        return;
    };
    // She is there at rest, from the start.
    let Some(mut panel) = Panel::shown(&[]) else {
        return;
    };
    let panel_id = panel.child.id();
    let at = see("the fox");
    keep("30-panel-at-rest.png", &camera(&Host));
    work.still("as she appears");
    let kind = kind(panel.child.id());
    assert!(kind.contains("UIElement"), "not in the Dock: {kind}");
    work.types("one");
    work.saves("one");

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
        assert_eq!(lock(&work.input).move_to([200 + x, 300]), Ok(()));
        thread::sleep(Duration::from_millis(10));
    }
    panel.does("frames");
    println!("two seconds of the mouse elsewhere: to {}", panel.cpu());

    // Clicked and dragged, there and back.
    panel.rest();
    work.hover(at);
    work.click(at);
    panel.says("clicked");
    work.still("after a click");
    work.types("two");
    work.saves("onetwo");
    // Where `fox` looks for her.
    let to = [at[0] - 150, at[1] - 150];
    assert_eq!(lock(&work.input).drag(at, to), Ok(()));
    panel.says("dragged");
    work.still("after a drag");
    let there = see("her where she was dragged");
    keep("31-panel-dragged.png", &camera(&Host));
    println!("dragged from {at:?} to {to:?}, and she is at {there:?}");
    assert!(there[0].abs_diff(to[0]) < 4 && there[1].abs_diff(to[1]) < 4);

    // A whole line, over the editor.
    writes(&work, &mut panel, "secret");
    let gone = thread::scope(|scope| {
        let gone = scope.spawn(|| time_off_the_screen(panel_id));
        thread::sleep(Duration::from_millis(100));
        panel.does("close");
        panel.says("fox focused false");
        // At once: the keys are back where they were.
        work.types("three");
        gone.join().ok()
    });
    println!("as the line closes, she is off the screen for {gone:?}");
    work.saves("onetwothree");
    work.still("once the line is closed");
    assert_eq!(typed(&panel.rest()), "");
    assert!(fox(&camera(&Host)).is_some(), "she stays");

    panel.ends();
    work.ends();
}

#[test]
fn what_is_composed_reaches_the_foxs_window() {
    let Some(work) = Work::begin("composed") else {
        return;
    };
    let Some(mut panel) = Panel::shown(&[]) else {
        return;
    };
    writes(&work, &mut panel, "secret");
    // A dead key, as input methods compose: Option+E, then E. Only its keyboard says what a key types.
    work.presses("alt+e");
    work.presses("e");
    let said = panel.says("fox commit");
    assert!(has(&said, "fox commit é"), "{said:?}");
    keep("32-panel-line.png", &camera(&Host));
    panel.ends();
    work.ends();
}

#[test]
fn the_foxs_key_leaves_nothing_in_her_line() {
    let Some(work) = Work::begin("key") else {
        return;
    };
    let Some(mut panel) = Panel::shown(&[]) else {
        return;
    };
    see("the fox");
    // By her key, whose modifiers stay down for a while.
    let key = chord("ctrl+alt+cmd").unwrap_or_default();
    let held = lock(&work.input).holding(&key, |input| {
        input.press(&chord("space")?, 700)?;
        Ok(())
    });
    assert_eq!(held, Ok(()));
    panel.says("Called");
    let held = lock(&work.input).holding(&key, |input| {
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
    work.types("later");
    thread::sleep(PAUSE);
    assert_eq!(typed(&panel.rest()), "later");
    panel.does("close");
    panel.says("fox focused false");
    work.types("four");
    work.saves("four");
    panel.ends();
    work.ends();
}

#[test]
fn a_click_beside_the_fox_reaches_what_is_under_her() {
    let Some(work) = Work::begin("under") else {
        return;
    };
    let Some(mut panel) = Panel::shown(&[]) else {
        return;
    };
    let there = see("the fox");
    work.types("text");
    work.saves("text");
    // A click beside her, within her window, reaches the editor.
    let editor = work.editor();
    println!("the editor is at {editor:?}");
    let end = [
        (editor.origin.x + editor.size.width - 60.0) as u32,
        (editor.origin.y + editor.size.height - 45.0) as u32,
    ];
    let beside = [there[0], end[1]];
    assert!(
        there[0] - end[0] < 460 && there[0] - end[0] > 40,
        "{there:?} {end:?}"
    );
    work.hover(there);
    assert_eq!(lock(&work.input).drag(there, beside), Ok(()));
    panel.says("dragged");
    see("her beside the editor");
    work.presses("cmd+up");
    work.hover(end);
    work.click(end);
    thread::sleep(PAUSE);
    keep("33-panel-over-the-editor.png", &camera(&Host));
    assert!(!has(&panel.rest(), "clicked"));
    work.types("!");
    work.saves("text!");
    panel.ends();
    work.ends();
}

#[test]
fn the_fox_is_over_a_program_that_fills_the_screen() {
    let Some(work) = Work::begin("full") else {
        return;
    };
    let Some(mut panel) = Panel::shown(&[]) else {
        return;
    };
    see("the fox");
    // Beside a program that fills the screen.
    work.presses("ctrl+cmd+f");
    thread::sleep(Duration::from_secs(3));
    keep("34-panel-full-screen.png", &camera(&Host));
    see("her over a program that fills the screen");
    writes(&work, &mut panel, "full");
    panel.does("close");
    panel.says("fox focused false");
    work.types("5");
    work.saves("5");
    work.still("in full screen");
    work.presses("ctrl+cmd+f");
    thread::sleep(Duration::from_secs(2));
    panel.ends();
    work.ends();
}

#[test]
fn the_foxs_window_beside_rigs_own() {
    let Some(work) = Work::begin("beside") else {
        return;
    };
    let Some(mut panel) = Panel::shown(&["own"]) else {
        return;
    };
    // Bevy asks for it to be the active program, which macOS may refuse.
    thread::sleep(Duration::from_secs(1));
    if in_front() != "panel" {
        println!("in front is {}", in_front());
        work.click([40, 150]);
    }
    panel.says("own focused true");
    let at = see("the fox beside Rig's own window");
    keep("35-panel-beside-own.png", &camera(&Host));
    work.hover(at);
    work.click(at);
    panel.says("clicked");
    panel.does("line");
    panel.says("fox focused true");
    thread::sleep(PAUSE);
    work.types("hers");
    panel.does("close");
    panel.says("own focused true");
    work.types("x");
    let said = panel.says("own key Character(\"x\")");
    println!("{said:?}");

    // Another program in front again, over Rig's own window.
    run(&Host, "/usr/bin/open", &["-a", "TextEdit"]);
    until("the editor in front", || {
        (in_front() == "TextEdit").then_some(())
    });
    let before = window_in_front();
    work.click(at);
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
    work.click(at);
    panel.says("clicked");
    keep("36-panel-alone.png", &camera(&Host));
    panel.ends();
    work.ends();
}
