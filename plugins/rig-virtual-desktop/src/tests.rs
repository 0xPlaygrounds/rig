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

use crate::desktop::{list, quote};
use crate::tool::{Slot, act};

fn installed() -> bool {
    let has = |program: &str| {
        let mut which = Command::new("sh");
        which.args(["-c", &format!("command -v {program}")]);
        let found = Process::start(which, Spawn::default()).and_then(|which| which.output(None));
        found.is_ok_and(|found| found.status.success())
    };
    let all = ["sway", "foot", "dbus-run-session", "unshare", "setpriv"]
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
        println!("skipped: needs sway, foot, dbus-run-session, unshare and setpriv");
        return;
    }
    let slot = Slot::default();
    let none = does(&slot, json!({"action": "look"}))
        .err()
        .unwrap_or_default();
    assert!(none.contains("no desktop is running"), "{none}");
    assert!(done(&slot, json!({"action": "close"})).contains("No desktop"));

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

    // The terminal reports clicks to a program that asks: the left button, then where.
    let watch = format!(
        "stty raw -echo; printf '\\033[?1000h\\033[?1006h'; head -c 12 >{}\n",
        quote(&file("clicked"))
    );
    done(
        &slot,
        json!({"action": "type", "text": watch, "wait_ms": 300}),
    );
    done(&slot, json!({"action": "click", "at": [640, 400]}));
    let clicked = until("the click", || {
        fs::read_to_string(file("clicked"))
            .ok()
            .filter(|text| !text.is_empty())
    });
    assert!(clicked.starts_with("\u{1b}[<0;"), "{clicked:?}");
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
        failed.contains("no new window") && failed.contains("not found"),
        "{failed:.300}"
    );

    assert!(done(&slot, json!({"action": "close"})).contains("closed"));
    until("every process to end", || (inside(&dir) == 0).then_some(()));
    until("the folder to go", || (!dir.exists()).then_some(()));
    fs::remove_dir_all(&scratch).ok();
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
