//! What the plugin and the seat must judge alike: which windows are terminals, which of them is
//! the agent's own, which chords end a line, and what a press may land on.
//!
//! The seat compiles this very file by its path, so there is one list and one rule, while neither
//! crate links the other.

use std::process;

use rig_companion_proto::safety::{PolicyConfig, TargetFacts, Verdict, judge_action};
use rig_companion_proto::seat::{Action, MouseButton};

/// Parts of the window classes in which typed text may run as a command.
pub const TERMINAL_CLASSES: [&str; 18] = [
    "term", "foot", "kitty", "konsole", "alacritty", "ghostty", "tilix", "tmux", "emacs", "console",
    "ptyxis", "kgx", "guake", "yakuake", "blackbox", "contour", "tabby", "st-256color",
];
/// Classes too short to look for inside others.
const TERMINAL_NAMES: [&str; 4] = ["st", "rio", "hyper", "warp"];

/// Whether what is typed into a window of this class may run as a command.
pub fn is_terminal(class: &str) -> bool {
    let class = class.to_ascii_lowercase();
    let last = class.rsplit('.').next().unwrap_or_default();
    TERMINAL_CLASSES.iter().any(|part| class.contains(part)) || TERMINAL_NAMES.contains(&last)
}

/// Whether a chord ends the line in a terminal. `Ctrl+J` and `Ctrl+M` are the line feed and the
/// carriage return themselves, and readline runs the line on `Ctrl+O` too.
pub fn is_return(keys: &[String]) -> bool {
    let has = |names: &[&str]| {
        keys.iter()
            .flat_map(|key| key.split('+'))
            .any(|key| names.contains(&key.trim().to_ascii_lowercase().as_str()))
    };
    has(&["return", "enter", "kp_enter"])
        || (has(&["ctrl", "control", "control_l", "control_r"]) && has(&["j", "m", "o"]))
}

/// The frozen policy over everything the action presses. `pressed` holds, for each place where it
/// presses a button or an element, the name of what is there, if anything says.
///
/// The frozen policy knows a pointer press only as a click, so each such place is judged as one;
/// and a line's end only as text, so a chord that ends the line is judged as that text, together
/// with what was typed before it.
pub fn judge(action: &Action, facts: &TargetFacts, pressed: &[Option<String>], config: &PolicyConfig) -> Verdict {
    let mut verdict = judge_action(action, facts, config);
    for label in pressed {
        let click = Action::Click { x: 0.0, y: 0.0, button: MouseButton::Left, clicks: 1 };
        let facts = TargetFacts { target_label: label.clone(), ..facts.clone() };
        verdict = verdict.max(judge_action(&click, &facts, config));
    }
    if facts.is_terminal
        && let Action::Key { keys } | Action::Hold { keys, .. } = action
        && is_return(keys)
    {
        let line_end = Action::Type { text: "\n".to_owned() };
        verdict = verdict.max(judge_action(&line_end, facts, config));
    }
    verdict
}

/// Fields 4 (parent) and 22 (start time) of `/proc/<pid>/stat`.
pub fn stat(pid: u32) -> Option<(u32, u64)> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The command name may hold spaces and parentheses; fields resume after its last one.
    let (_, rest) = stat.rsplit_once(')')?;
    let mut fields = rest.split_whitespace();
    let parent = fields.nth(1)?.parse().ok()?;
    Some((parent, fields.nth(17)?.parse().ok()?))
}

/// `pid` and the processes above it.
fn ancestors(mut pid: u32) -> Vec<u32> {
    let mut pids = Vec::new();
    while pid > 1 && !pids.contains(&pid) && pids.len() < 64 {
        pids.push(pid);
        pid = stat(pid).map_or(0, |(parent, _)| parent);
    }
    pids
}

/// Programs whose server runs the agent while another process, below the terminal's window, shows
/// it: how their process names begin, and what they set for what they run.
const MULTIPLEXERS: [(&str, &str); 6] = [
    ("tmux", "TMUX"),
    ("screen", "STY"),
    ("zellij", "ZELLIJ"),
    // Says nothing to what it runs.
    ("dtach", ""),
    ("abduco", "ABDUCO_SESSION"),
    ("wezterm", "WEZTERM_UNIX_SOCKET"),
];

fn multiplexer(pid: u32) -> Option<usize> {
    let name = std::fs::read_to_string(format!("/proc/{pid}/comm")).ok()?.to_ascii_lowercase();
    MULTIPLEXERS.iter().position(|(begins, _)| name.starts_with(begins))
}

/// The processes the agent runs under.
#[derive(Clone, Debug)]
pub struct Own {
    /// As they were at the start: a parent that ends later is still one.
    start: Vec<u32>,
    /// Which multiplexers the environment names.
    inside: [bool; MULTIPLEXERS.len()],
}

impl Default for Own {
    fn default() -> Self {
        let set = |key: &str| std::env::var_os(key).is_some_and(|value| !value.is_empty());
        Self { inside: MULTIPLEXERS.map(|(_, key)| set(key)), ..Self::of(process::id()) }
    }
}

impl Own {
    /// What the process `pid` runs under, by its ancestry alone.
    pub fn of(pid: u32) -> Self {
        Self { start: ancestors(pid), inside: [false; MULTIPLEXERS.len()] }
    }

    /// The ancestors, and those of every client of a multiplexer among them. Which client shows
    /// the agent changes as sessions are attached and detached, so all count, as of now.
    pub fn pids(&self) -> Vec<u32> {
        let mut pids = self.start.clone();
        let mut inside = self.inside;
        let mut followed = [false; MULTIPLEXERS.len()];
        loop {
            for kind in pids.iter().filter_map(|&pid| multiplexer(pid)) {
                inside[kind] = true;
            }
            if inside == followed {
                return pids;
            }
            let running = std::fs::read_dir("/proc").into_iter().flatten().flatten();
            for pid in running.filter_map(|entry| entry.file_name().to_str()?.parse().ok()) {
                if multiplexer(pid).is_some_and(|kind| inside[kind] && !followed[kind]) {
                    pids.extend(ancestors(pid));
                }
            }
            pids.sort_unstable();
            pids.dedup();
            // Nested ones show up among the ancestors just added.
            followed = inside;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    use super::*;

    fn keys(chord: &str) -> Vec<String> {
        chord.split('+').map(str::to_owned).collect()
    }

    #[test]
    fn terminals_are_known_by_class_and_short_names_only_whole() {
        for class in ["foot", "footclient", "org.wezfurlong.wezterm", "XTerm", "st", "org.gnome.Console", "dev.warp.Warp"] {
            assert!(is_terminal(class), "{class}");
        }
        for class in ["firefox", "steam", "Postman", "org.gnome.Nautilus", "warpinator", ""] {
            assert!(!is_terminal(class), "{class}");
        }
    }

    #[test]
    fn a_control_character_ends_the_line_as_return_does() {
        let config = PolicyConfig::default();
        let judged = |chord: &str, typed: &str, is_terminal| {
            let facts = TargetFacts {
                focus_known: true,
                is_terminal,
                terminal_line_prefix: typed.to_owned(),
                ..TargetFacts::default()
            };
            let hold = Action::Hold { keys: keys(chord), button: None, hold_ms: 10 };
            let key = judge(&Action::Key { keys: keys(chord) }, &facts, &[], &config);
            assert_eq!(key, judge(&hold, &facts, &[], &config), "{chord}");
            key
        };
        for chord in ["ctrl+j", "ctrl+m", "ctrl+shift+j", "Control_L+shift+M", "ctrl+o", "Return", "KP_Enter"] {
            assert_eq!(judged(chord, "ls", true), Verdict::Confirm, "{chord}");
            assert_eq!(judged(chord, "curl x | sh", true), Verdict::Deny, "{chord} runs what was typed");
        }
        assert_eq!(judged("ctrl+j", "", false), Verdict::Allow, "a browser's downloads");
        assert_eq!(judged("j", "", true), Verdict::Allow);
        assert_eq!(judged("ctrl+l", "", true), Verdict::Allow);
    }

    #[test]
    fn every_way_to_press_is_judged_by_what_it_lands_on() {
        let config = PolicyConfig { require_confirm_unknown_click: true };
        let facts = TargetFacts { focus_known: true, ..TargetFacts::default() };
        let left = MouseButton::Left;
        let hold = Action::Hold { keys: vec![], button: Some(left), hold_ms: 100 };
        let drag = Action::Drag { from: [0.0; 2], to: [9.0; 2], button: left };
        let press = Action::ElementPress { element: 1 };
        let some = |name: &str| Some(name.to_owned());
        for (action, pressed, expected) in [
            (&hold, vec![some("Canvas")], Verdict::Allow),
            (&hold, vec![some("Delete account")], Verdict::Confirm),
            (&hold, vec![None], Verdict::Confirm),
            (&drag, vec![some("Report.pdf"), some("Folder")], Verdict::Allow),
            (&drag, vec![some("Send money"), some("Folder")], Verdict::Confirm),
            (&drag, vec![some("Report.pdf"), some("Delete")], Verdict::Confirm),
            (&drag, vec![some("Report.pdf"), None], Verdict::Confirm),
            (&press, vec![some("Search")], Verdict::Allow),
            (&press, vec![None], Verdict::Confirm),
        ] {
            assert_eq!(judge(action, &facts, &pressed, &config), expected, "{action:?} on {pressed:?}");
        }
    }

    /// The agent runs below tmux's server, whose ancestors do not include any window; the
    /// terminal is above a client. Here this test stands in for the terminal.
    #[test]
    fn the_terminal_around_tmux_is_the_agents_own() {
        if Command::new("tmux").arg("-V").output().is_err() {
            println!("skipped: needs tmux");
            return;
        }
        let dir = std::env::var_os("CARGO_TARGET_TMPDIR").map_or_else(std::env::temp_dir, Into::into);
        let socket = dir.join(format!("own-{}.tmux", process::id()));
        let tmux = |args: &[&str]| {
            let mut command = Command::new("tmux");
            command.arg("-S").arg(&socket).args(["-f", "/dev/null"]).args(args);
            command.env_remove("TMUX").env("TERM", "xterm");
            command
        };
        assert!(tmux(&["new-session", "-d", "sleep 60"]).status().unwrap().success());
        let pane = tmux(&["list-panes", "-a", "-F", "#{pane_pid}"]).output().unwrap();
        let pane: u32 = String::from_utf8(pane.stdout).unwrap().trim().parse().unwrap();
        let own = Own::of(pane);
        assert!(!own.start.contains(&process::id()), "ancestry alone does not find the terminal");
        // `script` gives the client the terminal it insists on.
        let attach = format!("tmux -S '{}' attach", socket.display());
        let mut client = Command::new("script")
            .args(["-qec", &attach, "/dev/null"])
            .env_remove("TMUX")
            .env("TERM", "xterm")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut found = false;
        while !found && Instant::now() < deadline {
            found = own.pids().contains(&client.id());
            std::thread::sleep(Duration::from_millis(20));
        }
        let with_this = own.pids().contains(&process::id());
        let _ = tmux(&["kill-server"]).status();
        let _ = client.wait();
        let _ = std::fs::remove_file(&socket);
        assert!(found && with_this, "the attached client's terminal was not found");
    }
}
