//! KWin's global shortcuts, over D-Bus. The action has a name, and the person binds the key in System
//! Settings.

use std::time::Instant;

use rig_basics::orchestrator::TalkKey;
use zbus::blocking::{Connection, Proxy};

const SERVICE: &str = "org.kde.kglobalaccel";
/// The component and the action, each by its name and as the person reads it.
const TALK: [&str; 4] = ["rig", "talk", "Rig", "Hold to talk to your agent"];
/// The action is there now, with the key it was given before.
const PRESENT: u32 = 2;

/// Qt's numbers for F1 to F35.
const F1: i32 = 0x0100_0030;
const F35: i32 = F1 + 34;

/// What the person calls a key with this number of Qt's. InputPlumber has the Start button of a handheld
/// type F19, which no keyboard there has.
fn name(key: i32) -> Option<String> {
    let number = (F1..=F35).contains(&key).then(|| key - F1 + 1)?;
    let pad = || {
        let bus = Connection::system().ok()?;
        let all = Proxy::new(&bus, "org.freedesktop.DBus", "/", "org.freedesktop.DBus").ok()?;
        all.call::<_, _, bool>("NameHasOwner", &"org.shadowblip.InputPlumber")
            .ok()
    };
    match number == 19 && pad() == Some(true) {
        true => Some("Start".to_owned()),
        false => Some(format!("F{number}")),
    }
}

/// Tells `say` of the key to talk, until `say` returns false or the connection ends, and `called` what it
/// is called, if it has one.
pub fn follow(called: impl Fn(String), say: impl Fn(TalkKey) -> bool) -> zbus::Result<()> {
    let bus = Connection::session()?;
    let component = format!("{SERVICE}.Component");
    let keys = Proxy::new(&bus, SERVICE, "/component/rig", component)?;
    let signals = keys.receive_all_signals()?;
    let shortcuts = Proxy::new(&bus, SERVICE, "/kglobalaccel", "org.kde.KGlobalAccel")?;
    shortcuts.call_method("doRegister", &(&TALK[..],))?;
    let none: &[(Vec<i32>,)] = &[];
    shortcuts.call_method("setShortcutKeys", &(&TALK[..], none, PRESENT))?;
    let keys: Vec<(Vec<i32>,)> = shortcuts
        .call("shortcutKeys", &(&TALK[..],))
        .unwrap_or_default();
    let first = keys.iter().flat_map(|(keys,)| keys).find(|key| **key != 0);
    if let Some(name) = first.and_then(|key| name(*key)) {
        called(name);
    }
    for signal in signals {
        let now = Instant::now();
        let header = signal.header();
        let key = match header.member().map(|member| member.as_str()) {
            Some("globalShortcutPressed") => TalkKey::Down(now),
            Some("globalShortcutReleased") => TalkKey::Up(now),
            _ => continue,
        };
        let body = signal.body();
        let (_, action, _): (&str, &str, i64) = body.deserialize()?;
        if action == TALK[1] && !say(key) {
            break;
        }
    }
    Ok(())
}
