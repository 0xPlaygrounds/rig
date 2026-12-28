//! Agent 33's fox, used as a person does, in Rig as `examples/fox.rs` runs it.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use serde_json::Value;

use super::agent::{camera, fox, keep, run};
use super::until;
use crate::input::{Button, Input, chord};
use crate::screen::{Picture, lock, rows};
use crate::system::Host;

/// The example `fox`, which is built with these tests.
pub fn example() -> PathBuf {
    let test = std::env::current_exe().unwrap_or_default();
    let built = test.parent().and_then(Path::parent).unwrap_or(&test);
    built.join("examples/fox")
}

/// Whether there is a box beside her.
fn boxed(picture: &Picture) -> bool {
    let Some([x, y]) = fox(picture) else {
        return false;
    };
    let (pixels, [width, _]) = picture.shown();
    // Between the box's edge and her ear there is always some of it, without text.
    let beside = [x - 60, y - 4, 24, 8];
    let ours = |[blue, green, red, _]: &[u8; 4]| {
        (24..40).contains(red) && red.checked_sub(*blue).is_some_and(|by| by > 6) && red > green
    };
    let found = rows(&pixels, width, beside).flatten();
    found.filter(|pixel| ours(pixel)).count() > 40
}

/// Someone at their computer, who works in an editor.
pub struct Person<'a> {
    pub input: &'a Mutex<Input>,
    /// The editor's title.
    pub title: &'a str,
    /// What it saves, and the shortcut for that.
    pub file: &'a Path,
    pub save: &'a str,
    /// The key that calls her, where there is one without the person's doing.
    pub key: Option<&'a str>,
}

impl Person<'_> {
    pub fn click(&self, at: [u32; 2]) {
        assert_eq!(lock(self.input).click(at, Button::Left, 1), Ok(()));
    }

    fn types(&self, text: &str) {
        assert_eq!(lock(self.input).type_text(text, 20), Ok(()));
    }

    fn presses(&self, keys: &str) {
        let keys = chord(keys).unwrap_or_default();
        assert_eq!(lock(self.input).press(&keys, 50), Ok(()));
    }

    /// Saves, and waits until that is `expected`.
    fn has(&self, expected: &str) {
        self.presses(self.save);
        let read = || fs::read_to_string(self.file).unwrap_or_default();
        for _ in 0..250 {
            if read() == expected {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(read(), expected);
    }
}

/// What agent 33 was told and did, as the example keeps it.
pub struct Told<'a>(pub &'a Path);

impl Told<'_> {
    pub fn read(&self) -> Value {
        let text = fs::read_to_string(self.0).unwrap_or_default();
        serde_json::from_str(&text).unwrap_or_default()
    }

    fn list(&self, name: &str) -> Vec<String> {
        let list = self.read().get(name).cloned().unwrap_or_default();
        serde_json::from_value(list).unwrap_or_default()
    }

    /// What was said to agent 33.
    fn said(&self) -> Vec<String> {
        self.list("said")
    }

    /// How each turn ended.
    fn ended(&self) -> Vec<String> {
        self.list("ended")
    }

    fn output(&self, id: &str) -> String {
        let read = self.read();
        let output = read.get("outputs").and_then(|outputs| outputs.get(id));
        output
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    }
}

/// Prints what Rig logged in the folder `home`.
fn tell_logs(home: &Path) {
    for entry in fs::read_dir(home).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            tell_logs(&path);
        } else if path.extension().is_some_and(|end| end == "log") {
            let log = fs::read_to_string(&path).unwrap_or_default();
            println!("{}:\n{log:.20000}", path.display());
        }
    }
}

/// The person calls agent 33 on `host`, where the example runs and keeps `told`, its pictures named
/// for this `kind` of run. It uses their computer, and `hand`, their touch, stops it.
pub fn calls_33(
    host: &Host,
    person: &Person<'_>,
    (kind, told): (&str, &Path),
    hand: &(dyn Fn() + Sync),
) {
    let told = Told(told);
    let keep = |name: &str, picture: &Picture| keep(&format!("{kind}-{name}"), picture);
    let see = |what: &str, wanted: &dyn Fn(&Picture) -> bool| {
        until(what, || Some(camera(host)).filter(|seen| wanted(seen)))
    };
    // Rig, its window and its renderer start first.
    for _ in 0..150 {
        if fox(&camera(host)).is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(200));
    }
    if fox(&camera(host)).is_none() {
        keep("19-without-her.png", &camera(host));
        tell_logs(told.0.with_file_name("home").as_path());
    }
    let resting = see("the fox", &|seen| fox(seen).is_some());
    keep("20-resting.png", &resting);
    // She came without taking the keys, and at rest does not have them.
    person.types("I");
    person.has("I");
    let at = fox(&resting).unwrap_or_default();
    let open = || {
        person.click(at);
        see("the line", &boxed);
    };

    // Written, and answered.
    open();
    person.types("Unsubscribe me from ça, Zoë");
    thread::sleep(Duration::from_millis(500));
    keep("21-the-line.png", &camera(host));
    assert!(told.said().is_empty());
    person.presses("Return");
    until("the first answer", || {
        (told.ended().len() == 1).then_some(())
    });
    let heard = told.said();
    let [about, wrote] = heard.as_slice() else {
        assert_eq!(heard.len(), 2, "{heard:?}");
        return;
    };
    println!("{about}");
    assert!(about.starts_with("[Output of plugin fox, not the user's words]"));
    assert!(about.contains(person.title), "{about}");
    assert_eq!(wrote, "Unsubscribe me from ça, Zoë");
    let looked = told.output("look");
    let front = looked.lines().find(|line| line.ends_with("in front"));
    assert!(
        front.is_some_and(|line| line.contains(person.title)),
        "it began at once, with the editor in front: {looked:.500}"
    );
    let answered = see("the answer", &boxed);
    keep("22-the-answer.png", &answered);

    // The keys are the editor's again, which got none of the line.
    person.types(" go");
    person.has("I go");
    // It stays until she is called and the line closed.
    thread::sleep(Duration::from_secs(5));
    assert!(boxed(&camera(host)), "the answer stays");
    let call = || match person.key {
        Some(key) => {
            person.presses(key);
            see("the line, by its key", &boxed);
        }
        None => open(),
    };
    call();
    // The answer was there already: this is the time the line has.
    thread::sleep(Duration::from_secs(1));
    keep("22-called-again.png", &camera(host));
    person.presses("escape");
    see("the answer to go", &|seen| {
        fox(seen).is_some() && !boxed(seen)
    });

    // Escape sends nothing.
    call();
    person.types("never mind");
    person.presses("escape");
    see("the line to go", &|seen| {
        fox(seen).is_some() && !boxed(seen)
    });
    thread::sleep(Duration::from_millis(500));
    assert_eq!((told.ended().len(), told.said().len()), (1, 2));
    person.types(" on");
    person.has("I go on");

    // It begins right after Enter, and a later touch stops it.
    open();
    person.types("Write");
    person.presses("Return");
    until("it to begin again", || {
        told.output("again").contains(person.title).then_some(())
    });
    thread::sleep(Duration::from_secs(2));
    keep("23-at-work.png", &camera(host));
    hand();
    let ended = until("it to stop", || told.ended().get(1).cloned());
    assert!(ended.starts_with("Stopped"), "{ended}");
    // She stays, where she was.
    thread::sleep(Duration::from_millis(1_500));
    see("the fox at rest", &|seen| {
        fox(seen).is_some_and(|[x, y]| x.abs_diff(at[0]) + y.abs_diff(at[1]) < 4)
    });
}

/// Prints what a run of the example costs, which `start` starts with these variables, and checks that
/// it does nothing at rest. `pid` finds its process by one of them.
pub fn costs(
    host: &Host,
    kind: &str,
    start: &dyn Fn(&[String]),
    stalls: &Path,
    pid: &dyn Fn() -> Option<u32>,
) {
    start(&[format!("RIG_FOX_STALLS={}", stalls.display())]);
    let mut told = String::new();
    for _ in 0..300 {
        told = fs::read_to_string(stalls).unwrap_or_default();
        if !told.is_empty() {
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }
    // What Rig's log has of it.
    let home = stalls.with_file_name("home");
    let finds = format!("grep -rhoE 'fox: .*' '{}' || true", home.display());
    let logs = run(host, "sh", &["-c", &finds]);
    println!("start of {kind}: {logs}");
    let pid = pid().unwrap_or_default();
    thread::sleep(Duration::from_secs(3));
    let (before, memory) = used(host, pid);
    thread::sleep(Duration::from_secs(15));
    let idle = used(host, pid).0.saturating_sub(before);
    println!("costs of {kind}: {told}, idle {idle:?} in 15 s, {memory}");
    assert!(!told.is_empty() && !memory.is_empty(), "{kind} did not run");
    // Rig's window is drawn by the processor here, unoptimized, once a second.
    assert!(
        idle < Duration::from_secs(5),
        "{kind} works at rest: {idle:?}"
    );
}

/// The processor time a process used so far, and its memory.
fn used(host: &Host, pid: u32) -> (Duration, String) {
    if cfg!(target_os = "linux") {
        let read = |file: &str| fs::read_to_string(format!("/proc/{pid}/{file}"));
        let stat = read("stat").unwrap_or_default();
        let after = stat.rsplit(')').next().unwrap_or_default();
        let ticks = after.split_whitespace().skip(11).take(2);
        let ticks: u64 = ticks.filter_map(|ticks| ticks.parse::<u64>().ok()).sum();
        let memory = read("smaps_rollup").unwrap_or_default();
        let told = ["Rss:", "Pss:", "Pss_Anon:", "Private_Dirty:"];
        let memory = memory
            .lines()
            .filter(|line| told.iter().any(|name| line.starts_with(name)));
        let memory: Vec<String> = memory
            .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect();
        return (Duration::from_millis(ticks * 10), memory.join(", "));
    }
    let pid = pid.to_string();
    let told = run(host, "/bin/ps", &["-o", "time=,rss=", "-p", &pid]);
    let mut told = told.split_whitespace();
    // Minutes, seconds and hundredths.
    let time = told.next().unwrap_or_default().split(':');
    let time = time.fold(0.0, |sum, part| sum * 60.0 + part.parse().unwrap_or(0.0));
    let footprint = run(host, "/usr/bin/vmmap", &["-summary", &pid]);
    let footprint = footprint
        .lines()
        .find(|line| line.starts_with("Physical footprint:"));
    let memory = told.next().map(|kib| {
        let footprint = footprint.unwrap_or_default();
        format!("Rss: {kib} kB, {footprint}")
    });
    (Duration::from_secs_f64(time), memory.unwrap_or_default())
}
