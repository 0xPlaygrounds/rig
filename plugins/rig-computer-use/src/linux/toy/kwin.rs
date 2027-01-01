//! KWin's global shortcuts, over D-Bus. The action has a name, and the person binds the key in System
//! Settings.

use std::time::Instant;

use rig_basics::orchestrator::TalkKey;
use zbus::blocking::{Connection, Proxy};

const SERVICE: &str = "org.kde.kglobalaccel";
/// The component and the action, each by its name and as the person reads it.
const TALK: [&str; 4] = ["rig", "talk", "Rig", "Talk to agent 33"];
/// The action is there now, with the key it was given before.
const PRESENT: u32 = 2;

/// Tells `say` of the key to talk, until `say` returns false or the connection ends.
pub fn follow(say: impl Fn(TalkKey) -> bool) -> zbus::Result<()> {
    let bus = Connection::session()?;
    let component = format!("{SERVICE}.Component");
    let keys = Proxy::new(&bus, SERVICE, "/component/rig", component)?;
    let signals = keys.receive_all_signals()?;
    let shortcuts = Proxy::new(&bus, SERVICE, "/kglobalaccel", "org.kde.KGlobalAccel")?;
    shortcuts.call_method("doRegister", &(&TALK[..],))?;
    let none: &[(Vec<i32>,)] = &[];
    shortcuts.call_method("setShortcutKeys", &(&TALK[..], none, PRESENT))?;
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
