//! A computer with two screens: a fine one, and a coarser one above it, whose places are negative.

use std::fs;
use std::path::PathBuf;

use rig_harness_test_support::scratch_dir;
use serde_json::{Value, json};

use super::super::agent::{Agent, run};
use super::super::until;
use super::{Program, installed};
use crate::desk::{Place, open};
use crate::screen::Picture;
use crate::virtual_desktop::Desktop;

/// The screens by name, and the size each one's picture has for an agent.
const LOW: (&str, [u32; 2]) = ("HEADLESS-1", [1512, 982]);
const HIGH: (&str, [u32; 2]) = ("HEADLESS-2", [1600, 900]);
const RED: [u8; 4] = [0, 0, 255, 255];
const GREEN: [u8; 4] = [0, 128, 0, 255];

/// The desktop, and a pad on each screen: the red one below and the green one above, in front.
pub struct Two {
    pub desktop: Desktop,
    pub scratch: PathBuf,
}

impl Two {
    pub fn start(name: &str) -> Option<Self> {
        Self::laid_out(name, "default")
    }

    /// With sway's layout of this name for what is opened beside each.
    fn laid_out(name: &str, layout: &str) -> Option<Self> {
        if !installed() {
            println!("skipped: needs a virtual desktop's programs");
            return None;
        }
        let started = Desktop::start(|| {});
        assert!(started.is_ok(), "{:?}", started.err());
        let two = Self {
            desktop: started.ok()?,
            scratch: scratch_dir(name),
        };
        // It takes another layout only from what it reads.
        let config = two.desktop.desk().dir.join("sway.cfg");
        let read = fs::read_to_string(&config).unwrap_or_default();
        let read = read.replace(
            "workspace_layout tabbed",
            &format!("workspace_layout {layout}"),
        );
        // And without borders a window is all of its screen.
        assert!(fs::write(&config, read + "default_border none\n").is_ok());
        two.sway("reload");
        two.sway("create_output");
        two.sway("output HEADLESS-1 mode --custom 3024x1964 scale 2 position 0 0");
        two.sway("output HEADLESS-2 mode --custom 1920x1080 scale 1 position -96 -1080");
        two.sway("focus_follows_mouse yes");
        for (kind, (screen, _)) in [("red", LOW), ("green", HIGH)] {
            two.sway(&format!("focus output {screen}"));
            let mut argv = two.pad(kind).argv().to_vec();
            // With tabs the pads fill their screens, or they would sit below those.
            if layout == "tabbed" {
                argv.splice(0..0, ["env", "PAD_FILLS=1"].map(str::to_owned));
            }
            assert_eq!(open(&two.desktop, &argv), Ok(None));
            let [width, height] = if kind == "red" { LOW.1 } else { [1920, 1080] };
            until("the pad to fill its screen", || {
                (two.size(kind)? == [width, height]).then_some(())
            });
        }
        Some(two)
    }

    fn sway(&self, command: &str) {
        let socket = self.desktop.desk().dir.join("sway.sock");
        let mut of = vec!["-s", socket.to_str().unwrap_or_default(), "--"];
        of.extend(command.split(' '));
        run(&self.desktop.desk().host, "swaymsg", &of);
    }

    fn file(&self, kind: &str) -> PathBuf {
        self.scratch.join(kind)
    }

    fn pad(&self, kind: &str) -> Program<'_> {
        let file = self.file(kind);
        let pad = Program::at(&self.desktop, kind, &file);
        if !file.exists() {
            assert!(fs::write(&file, "").is_ok());
        }
        pad
    }

    pub fn agent(&self) -> Agent {
        Agent::new(&self.desktop.desk().host)
    }

    /// How large a pad is, once it fills a screen.
    fn size(&self, kind: &str) -> Option<[u32; 2]> {
        let places = format!("{}.places", self.file(kind).display());
        let places: Value = serde_json::from_str(&fs::read_to_string(places).ok()?).ok()?;
        let size = places.get("window")?.as_array()?.iter().skip(2);
        let size: Vec<_> = size
            .filter_map(Value::as_u64)
            .map(|side| side as u32)
            .collect();
        size.try_into().ok()
    }

    /// What a pad wrote down since it was last asked, once there are so many lines.
    fn notes(&self, kind: &str, lines: usize) -> Vec<String> {
        let file = self.file(kind);
        let notes = until(&format!("{lines} notes of the {kind} pad"), || {
            let notes = fs::read_to_string(&file).ok()?;
            let notes: Vec<_> = notes.lines().map(str::to_owned).collect();
            (notes.len() >= lines).then_some(notes)
        });
        assert!(fs::write(&file, "").is_ok());
        notes
    }
}

impl Drop for Two {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.scratch).ok();
    }
}

/// What an answer says of the screen, and of the windows.
fn of(answer: &str) -> &str {
    answer.lines().next().unwrap_or_default()
}

fn shown(agent: &Agent) -> Picture {
    let computer = agent.hold.place();
    let seen = computer.and_then(|computer| computer.desk().screen.picture().ok());
    seen.unwrap_or_default()
}

/// The colour of what the agent sees at a place.
fn colour_at(agent: &Agent, [x, y]: [u32; 2]) -> [u8; 4] {
    let (pixels, [width, _]) = shown(agent).shown();
    let pixel = pixels.as_chunks::<4>().0.get((y * width + x) as usize);
    pixel.copied().unwrap_or_default()
}

/// The colour away from the middle, where the mouse can be.
fn colour(agent: &Agent) -> [u8; 4] {
    let [width, height] = shown(agent).shown().1;
    colour_at(agent, [width / 4, height / 2])
}

fn says(answer: &str, (screen, [width, height]): (&str, [u32; 2])) {
    let of = of(answer);
    assert!(
        of.contains(&format!("{width}x{height} of {screen}")),
        "{screen}: {answer:.400}"
    );
}

/// The number of the window of a pad.
fn window(agent: &Agent, kind: &str) -> u64 {
    agent.window(kind).unwrap_or_default().0
}

#[test]
fn the_picture_is_of_the_screen_that_is_worked_on() {
    let Some(two) = Two::start("screens-seen") else {
        return;
    };
    let agent = two.agent();
    // It begins where the window in front is, and tells of the other.
    let looked = agent.done(json!({"action": "look"}));
    says(&looked, HIGH);
    assert!(of(&looked).contains(LOW.0), "{looked:.400}");
    assert_eq!(colour(&agent), GREEN);
    for (kind, (screen, _)) in [("red", LOW), ("green", HIGH)] {
        let line = looked.lines().find(|line| line.contains(kind));
        assert!(line.is_some_and(|line| line.contains(screen)), "{looked}");
    }

    let red = window(&agent, "red");
    let focused = agent.done(json!({"action": "focus", "window": red}));
    says(&focused, LOW);
    assert_eq!(colour(&agent), RED);
    // The mouse came along, so the keys stay where they were sent.
    agent.type_text("here");
    assert_eq!(two.notes("red", 4).concat(), "key hkey ekey rkey e");

    // Whoever brings a window to the front, the next look shows it.
    two.sway("focus output HEADLESS-2");
    says(&agent.done(json!({"action": "look"})), HIGH);
    agent.done(json!({"action": "focus", "window": red}));

    // The other one by its name, for a look, and it stays until something comes to the front.
    let looked = agent.done(json!({"action": "look", "screen": HIGH.0}));
    says(&looked, HIGH);
    assert_eq!(colour(&agent), GREEN);
    says(&agent.done(json!({"action": "look"})), HIGH);
    let none = agent.does(json!({"action": "look", "screen": "DP-9"}));
    let none = none.err().unwrap_or_default();
    assert!(none.contains(LOW.0) && none.contains(HIGH.0), "{none}");

    // A window that opens in front brings the picture to its screen.
    two.sway("focus output HEADLESS-1");
    let opened = agent.done(json!({"action": "open", "argv": ["foot"]}));
    says(&opened, LOW);
}

#[test]
fn every_place_of_either_screen_is_reached() {
    let Some(two) = Two::start("screens-reached") else {
        return;
    };
    let agent = two.agent();
    for (kind, screen, real) in [
        ("green", HIGH, [1920, 1080]),
        ("red", LOW, [1512, 982]),
        ("green", HIGH, [1920, 1080]),
    ] {
        let id = window(&agent, kind);
        says(
            &agent.done(json!({"action": "focus", "window": id})),
            screen,
        );
        let [width, height] = screen.1;
        let there = |[x, y]: [u32; 2], what: &str, note: &str| {
            let near = |said: &str, at: u32, shown: u32, real: u32| {
                let said: f64 = said.parse().unwrap_or(f64::MAX);
                (said - f64::from(at * real) / f64::from(shown)).abs() <= 2.0
            };
            let parts: Vec<_> = note.split(' ').collect();
            let right = matches!(parts.as_slice(), [did, left, top] if *did == what
                && near(left, x, width, real[0]) && near(top, y, height, real[1]));
            assert!(right, "{what} at {x}, {y} of {kind} came as {note}");
        };
        let (right, low) = (width - 1, height - 1);
        for at in [
            [0, 0],
            [right, 0],
            [0, low],
            [right, low],
            [width / 2, height / 2],
        ] {
            agent.click(at);
            let notes = two.notes(kind, 2);
            there(at, "down", notes.first().map_or("", String::as_str));
        }
        let (from, to) = ([100, 200], [700, 500]);
        agent.done(json!({"action": "drag", "at": from, "to": to}));
        let notes = two.notes(kind, 2);
        there(from, "down", notes.first().map_or("", String::as_str));
        there(to, "up", notes.last().map_or("", String::as_str));
        agent.done(json!({"action": "scroll", "at": from, "amount": 2}));
        let notes = two.notes(kind, 2);
        there(from, "scroll", notes.first().map_or("", String::as_str));
        agent.type_text("ab");
        assert_eq!(two.notes(kind, 2), ["key a", "key b"]);
    }
}

/// A film or a game on the other screen, as most have one there.
#[test]
fn what_fills_the_other_screen_is_seen_and_clicked_though_another_window_opens_behind_it() {
    let Some(two) = Two::start("screens-full") else {
        return;
    };
    let agent = two.agent();
    says(&agent.done(json!({"action": "look"})), HIGH);
    two.sway("[title=red] fullscreen enable");
    two.sway("focus output HEADLESS-1");
    let opened = agent.done(json!({"action": "open", "argv": ["foot"]}));
    // sway 1.11 does not tell where such a window is, and then the answer says so.
    if of(&opened).contains("it is not known which one") {
        says(&opened, HIGH);
        says(&agent.done(json!({"action": "look", "screen": LOW.0})), LOW);
    } else {
        says(&opened, LOW);
    }
    assert_eq!(colour(&agent), RED);
    agent.click([50, 60]);
    let notes = two.notes("red", 2);
    assert_eq!(notes.first().map(String::as_str), Some("down 50 60"));
}

/// sway 1.9 does not tell it of what fills the screen once a tab opens behind that, and gives that no
/// mouse any more, whoever clicks. So here it is only looked at.
#[test]
fn a_window_in_front_can_be_on_a_screen_that_nobody_tells() {
    let Some(two) = Two::laid_out("screens-untold", "tabbed") else {
        return;
    };
    let agent = two.agent();
    agent.done(json!({"action": "look"}));
    says(
        &agent.done(json!({"action": "look", "screen": HIGH.0})),
        HIGH,
    );
    two.sway("focus output HEADLESS-1");
    let opened = agent.done(json!({"action": "open", "argv": ["foot"]}));
    says(&opened, HIGH);
    assert!(
        of(&opened).contains("it is not known which one"),
        "{opened:.500}"
    );
    // A place is still one of the picture, and nothing happens elsewhere.
    agent.click([50, 60]);
    let notes = two.notes("green", 2);
    assert!(
        notes
            .first()
            .is_some_and(|note| note.starts_with("down 60 "))
    );
    assert_eq!(fs::read_to_string(two.file("red")).unwrap_or_default(), "");
    let looked = agent.done(json!({"action": "look", "screen": LOW.0}));
    says(&looked, LOW);
    assert_eq!(colour(&agent), RED);
}

#[test]
fn a_place_is_not_guessed_on_another_screen() {
    let Some(two) = Two::start("screens-steps") else {
        return;
    };
    let agent = two.agent();
    let red = window(&agent, "red");
    let did = agent.done(json!({"action": "steps", "steps": [
        {"action": "click", "at": [50, 60]},
        {"action": "focus", "window": red},
        {"action": "type", "text": "a"},
        {"action": "click", "at": [50, 60]},
    ]}));
    says(&did, LOW);
    assert!(did.contains("stopped before step 4"), "{did:.400}");
    assert_eq!(two.notes("green", 2).len(), 2);
    assert_eq!(two.notes("red", 1), ["key a"]);
    // By the picture that came back, it is known.
    agent.click([50, 60]);
    assert_eq!(
        two.notes("red", 2).first().map(String::as_str),
        Some("down 50 60")
    );
}

#[test]
fn a_screen_can_go_and_come_and_turn() {
    let Some(two) = Two::start("screens-change") else {
        return;
    };
    let agent = two.agent();
    says(&agent.done(json!({"action": "look"})), HIGH);

    // A place in a picture from before a change is no place any more.
    two.sway("output HEADLESS-2 transform 90");
    until("the pad to be tall", || {
        let [width, height] = two.size("green")?;
        (height > width).then_some(())
    });
    let stale = agent.does(json!({"action": "click", "at": [10, 10]}));
    let stale = stale.err().unwrap_or_default();
    assert!(stale.contains("look"), "{stale}");
    // However it hangs, the mark in the pad's first corner is there, and a place is where it is seen.
    for (turn, lies) in [
        ("90", true),
        ("180", false),
        ("270", true),
        ("normal", false),
    ] {
        two.sway(&format!("output HEADLESS-2 transform {turn}"));
        let (own, size) = if lies {
            ([1080, 1920], [900, 1600])
        } else {
            ([1920, 1080], [1600, 900])
        };
        until("the pad to fill the turned screen", || {
            (two.size("green")? == own).then_some(())
        });
        says(&agent.done(json!({"action": "look"})), (HIGH.0, size));
        let (right, low) = (size[0] - 60, size[1] - 60);
        let corners = [[60, 60], [right, 60], [60, low]].map(|at| colour_at(&agent, at));
        assert_eq!(corners, [[255; 4], GREEN, GREEN], "{turn}");
        agent.click([right, 120]);
        let notes = two.notes("green", 2);
        let came = format!("down {} 144", right * 6 / 5);
        assert_eq!(notes.first(), Some(&came), "{turn}");
    }

    // Another scale of the same screen.
    two.sway("output HEADLESS-2 transform normal scale 2");
    until("the pad to be small", || {
        (two.size("green")? == [960, 540]).then_some(())
    });
    says(&agent.done(json!({"action": "look"})), HIGH);
    agent.click([800, 450]);
    assert_eq!(
        two.notes("green", 2).first().map(String::as_str),
        Some("down 480 270")
    );

    // Unplugged, the one that is left is used, and it says so.
    two.sway("output HEADLESS-2 unplug");
    let left = agent.done(json!({"action": "look"}));
    assert!(of(&left).contains("HEADLESS-2 is gone"), "{left:.400}");
    assert!(of(&left).contains("1512x982"), "{left:.400}");
    // With one screen there is nothing to tell apart.
    let alone = agent.done(json!({"action": "look"}));
    assert!(
        of(&alone).starts_with("computer: 1512x982. Windows:"),
        "{alone:.400}"
    );
}
