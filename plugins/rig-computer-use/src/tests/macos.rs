//! A real Mac, used through the tool itself and checked by what its programs then hold. It takes
//! over the screen, so it runs only where `RIG_DESKTOP=required`, as in CI's Mac jobs.
//! `RIG_DESKTOP_SEEN` is a folder for pictures of each step.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use objc2_core_foundation::{CGPoint, CGRect};
use objc2_core_graphics::{
    CGEvent, CGEventTapLocation, CGEventType, CGMainDisplayID, CGMouseButton,
};
use rig_core::Model;
use rig_harness::prelude::*;
use rig_harness::rig_tools::process::{Process, Spawn};
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, ToolOutputs, app_on, calls, collect, connect, first_agent,
    log_ended, log_tool_outputs, reply, run_until, scratch_dir,
};
use serde_json::{Value, json};

use super::until;
use crate::act::{ActArgs, Place, png, unchanged};
use crate::computer::{self, Hold};
use crate::fox::{MARGIN, Mood, SCALE, SIDE};
use crate::screen::{Picture, first, rows, shown_size};
use crate::system::windows::{Info, all};
use crate::system::{Element, Eye, Host};
use crate::{COMPUTER_TOOL, ComputerPlugin};

const NOTE: &str = "note.txt";

/// An agent's use of the Mac.
struct Agent {
    hold: Hold,
    told: Arc<AtomicBool>,
}

impl Agent {
    fn new() -> Self {
        Self {
            hold: Hold::default(),
            told: Arc::default(),
        }
    }

    fn does(&self, args: Value) -> Result<String, String> {
        println!("{args:.200}");
        let args: ActArgs = serde_json::from_value(args).map_err(|why| why.to_string())?;
        let told = self.told.clone();
        let taken = move || told.store(true, Ordering::Relaxed);
        let done = computer::act(&self.hold, &args, &Host, taken);
        done.map(|output| output.render())
    }

    /// The answer to what must work.
    fn done(&self, args: Value) -> String {
        let answer = self.does(args);
        assert!(answer.is_ok(), "{answer:?}");
        assert!(!self.told.load(Ordering::Relaxed), "nobody touched it");
        answer.unwrap_or_default()
    }

    fn keys(&self, keys: &str) {
        self.done(json!({"action": "key", "keys": keys}));
    }

    fn click(&self, at: [u32; 2]) {
        self.done(json!({"action": "click", "at": at}));
    }

    fn type_text(&self, text: &str) {
        self.done(json!({"action": "type", "text": text}));
    }

    /// Keeps what it sees now.
    fn keep(&self, name: &str) {
        let shown = self.hold.computer();
        let shown = shown.and_then(|computer| computer.screen().settled(0).ok());
        assert!(shown.is_some(), "no picture for {name}");
        keep(name, &shown.unwrap_or_default());
    }
}

/// The screen as it is, looked at without the agent.
fn camera() -> Picture {
    let seen = Eye::open().and_then(|mut eye| first(&mut eye));
    assert!(seen.is_ok(), "{:?}", seen.err());
    let (pixels, size) = seen.unwrap_or_default();
    Picture::new(pixels, size)
}

fn keep(name: &str, picture: &Picture) {
    let Some(folder) = std::env::var_os("RIG_DESKTOP_SEEN").map(PathBuf::from) else {
        return;
    };
    let (pixels, size) = picture.shown();
    let kept = png(&pixels, size)
        .and_then(|file| fs::write(folder.join(name), file).map_err(|why| why.to_string()));
    assert_eq!(kept, Ok(()), "{name}");
}

/// Where in the picture the fox is, by its fur.
fn fox(picture: &Picture) -> Option<[u32; 2]> {
    let near = |a: u8, b: u8| a.abs_diff(b) < 6;
    let fur =
        |[blue, green, red, _]: &[u8; 4]| near(*blue, 58) && near(*green, 112) && near(*red, 226);
    let [width, height] = picture.size;
    // The lower right quarter; icons may have its colour elsewhere.
    let corner = [width * 3 / 4, height / 2, width / 4, height / 2];
    let mut found = Vec::new();
    for (row, y) in rows(&picture.pixels, width, corner).zip(corner[1]..) {
        let row = row.iter().zip(corner[0]..);
        found.extend(row.filter(|(pixel, _)| fur(pixel)).map(|(_, x)| [x, y]));
    }
    let scale = picture.size[0] / shown_size(picture.size)[0];
    let middle = |side: usize| {
        let sides = found.iter().map(|at| if side == 0 { at[0] } else { at[1] });
        let (least, most) = (sides.clone().min()?, sides.max()?);
        Some((least + most) / 2 / scale)
    };
    let middle = [middle(0)?, middle(1)?];
    (found.len() > 100).then_some(middle)
}

/// Whether its glow, just above its head, is this mood's.
fn glows(picture: &Picture, mood: Mood) -> bool {
    let Some([x, y]) = fox(picture) else {
        return false;
    };
    let (pixels, [width, _]) = picture.shown();
    let above = [x - 2, y - 16, 4, 2];
    let sum = rows(&pixels, width, above)
        .flatten()
        .fold([0_u32; 2], |[blue, red], pixel| {
            [blue + u32::from(pixel[0]), red + u32::from(pixel[2])]
        });
    let [blue, red] = sum;
    match mood {
        Mood::Stopped | Mood::Acting => red > blue * 3 / 2,
        Mood::Looking | Mood::Thinking => blue > red * 5 / 4,
    }
}

/// Runs a command to its end, and gives what it wrote.
fn run(program: &str, args: &[&str]) -> String {
    let mut command = Command::new(program);
    command.args(args);
    let ran = Process::start(command, Spawn::default())
        .and_then(|process| process.output(Some(Duration::from_secs(60))));
    assert!(ran.is_ok(), "{program}: {ran:?}");
    let ran = ran.map(|output| (output.status.success(), output.stdout));
    let (well, said) = ran.unwrap_or_default();
    assert!(well, "{program} {args:?} failed");
    String::from_utf8_lossy(&said).into_owned()
}

/// Someone else's hand on the mouse.
fn nudge(x: u32) {
    let at = CGPoint::new(f64::from(x), 300.0);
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
    let scratch = scratch_dir("mac");
    let note = scratch.join(NOTE);
    assert!(fs::write(&note, "").is_ok());
    let agent = Agent::new();

    // It sees what the system's own screenshot does.
    let looked = agent.done(json!({"action": "look"}));
    println!("main screen {}: {looked:.400}", CGMainDisplayID());
    let fox_at = until("the fox", || {
        let seen = camera();
        glows(&seen, Mood::Thinking).then(|| fox(&seen)).flatten()
    });
    agent.keep("01-the-fox.png");
    let theirs = scratch.join("theirs.png");
    run(
        "/usr/sbin/screencapture",
        &["-x", &theirs.to_string_lossy()],
    );
    same_as_screencapture(&agent, &theirs);

    let second = Agent::new().does(json!({"action": "look"})).err();
    let second = second.unwrap_or_default();
    assert!(
        second.contains("another Rig is using the computer"),
        "{second}"
    );

    editor(&agent, &note);
    calculator(&agent);

    // Between windows, by their numbers.
    let id = window(NOTE).id;
    let focused = agent.done(json!({"action": "focus", "window": id}));
    let front = focused.lines().find(|line| line.ends_with("in front"));
    assert!(
        front.is_some_and(|line| line.contains(&format!("#{id} "))),
        "{focused:.500}"
    );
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
    touches(agent, &note);
    run("/usr/bin/killall", &["-KILL", "TextEdit", "Calculator"]);
    the_plugin(&scratch.join("second.txt"));
    under_the_fox(fox_at);
    run("/usr/bin/killall", &["-KILL", "TextEdit", "Calculator"]);
    fs::remove_dir_all(&scratch).ok();
}

/// The colours the agent sees are those of the system's own screenshot, nearly everywhere: a clock
/// or the fox's glow may have moved on.
fn same_as_screencapture(agent: &Agent, file: &std::path::Path) {
    let read = || {
        let file = std::io::BufReader::new(fs::File::open(file).ok()?);
        let mut decoder = png::Decoder::new(file);
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info().ok()?;
        let mut pixels = vec![0; reader.output_buffer_size()?];
        let info = reader.next_frame(&mut pixels).ok()?;
        Some((pixels, info))
    };
    let theirs = read();
    assert!(theirs.is_some(), "no screenshot of the system's");
    let Some((theirs, info)) = theirs else {
        return;
    };
    let computer = agent.hold.computer();
    let ours = computer.and_then(|computer| computer.screen().picture().ok());
    let ours = ours.unwrap_or_default();
    assert_eq!([info.width, info.height], ours.size);
    let theirs = theirs.chunks(info.color_type.samples());
    let ours = ours.pixels.as_chunks::<4>().0.iter();
    let (mut all, mut differ) = (0, 0);
    for ([blue, green, red, _], theirs) in ours.zip(theirs) {
        all += 1;
        let far = |(a, b): (&u8, &u8)| a.abs_diff(*b) > 24;
        differ += u32::from([red, green, blue].into_iter().zip(theirs).any(far));
    }
    println!("{differ} of {all} pixels differ from screencapture's");
    assert!(
        all > 100_000 && differ * 50 < all,
        "{differ} of {all} differ"
    );
}

/// Typing, shortcuts, clicks, a drag and scrolling, by what TextEdit saves.
fn editor(agent: &Agent, note: &std::path::Path) {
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
        let computer = agent.hold.computer();
        let seen = computer.and_then(|computer| computer.screen().settled(0).ok());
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
    let (now, _) = look();
    assert_eq!(
        unchanged([&then, &now], size, text, far),
        Ok(true),
        "back down"
    );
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
    run("/usr/bin/pbcopy", &[]);
    agent.keys("cmd+c");
    run("/usr/bin/pbpaste", &[]).trim().to_owned()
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
    let agent = Agent::new();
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

/// Someone else's input ends it: while it thinks, and in the middle of an act.
fn touches(agent: Agent, note: &std::path::Path) {
    let told = |agent: &Agent| {
        until("the touch to be noticed", || {
            agent.told.load(Ordering::Relaxed).then_some(())
        });
    };
    // Another program's, through the system's own scripting.
    let script = "tell application \"System Events\" to key code 124";
    run("/usr/bin/osascript", &["-e", script]);
    told(&agent);
    let after = agent.does(json!({"action": "key", "keys": "x"})).err();
    let after = after.unwrap_or_default();
    assert!(after.contains("the user touched the mouse"), "{after}");
    let closed = agent.does(json!({"action": "close"}));
    assert!(closed.is_ok(), "{closed:?}");
    let red = until("the fox to turn red", || {
        let seen = camera();
        glows(&seen, Mood::Stopped).then_some(seen)
    });
    keep("09-stopped.png", &red);
    until("the fox to go", || fox(&camera()).is_none().then_some(()));

    // Asked again, it may have it again.
    let agent = Agent::new();
    agent.keys("cmd+a");
    let begun = Instant::now();
    let stopped = thread::scope(|scope| {
        let long = json!({"action": "type", "text": "x".repeat(3_000)});
        let typing = scope.spawn(|| agent.does(long));
        thread::sleep(Duration::from_millis(1_500));
        nudge(300);
        let touched = Instant::now();
        let why = typing.join().ok().and_then(Result::err);
        println!("stopped {:?} after the touch", touched.elapsed());
        assert!(touched.elapsed() < Duration::from_secs(1));
        why.unwrap_or_default()
    });
    assert!(stopped.contains("the user touched the mouse"), "{stopped}");
    assert!(begun.elapsed() < Duration::from_secs(12));
    told(&agent);
    drop(agent);
    // Nothing goes on typing.
    let size = || {
        fs::metadata(note)
            .map(|file| file.len())
            .unwrap_or_default()
    };
    let before = size();
    thread::sleep(Duration::from_millis(500));
    assert_eq!(size(), before);
    until("the fox to go", || fox(&camera()).is_none().then_some(()));

    // While someone is busy, it does not begin.
    let agent = Agent::new();
    let busy = AtomicBool::new(true);
    let refused = thread::scope(|scope| {
        scope.spawn(|| {
            for x in (0..400).cycle() {
                if !busy.load(Ordering::Relaxed) {
                    return;
                }
                nudge(300 + x);
                thread::sleep(Duration::from_millis(30));
            }
        });
        thread::sleep(Duration::from_millis(200));
        let refused = agent.does(json!({"action": "look"})).err();
        busy.store(false, Ordering::Relaxed);
        refused.unwrap_or_default()
    });
    assert!(refused.contains("the user is using the mouse"), "{refused}");
}

/// The plugin in Rig, with a scripted agent: it has the Mac for one turn, and a touch ends that.
fn the_plugin(note: &std::path::Path) {
    assert!(fs::write(note, "").is_ok());
    let file = note.to_string_lossy();
    let computer = |id: &str, args: Value| calls(id, COMPUTER_TOOL, args);
    let model = Model::from_stream_turns([
        computer(
            "open",
            json!({"action": "open", "argv": ["open", "-a", "TextEdit", file]}),
        ),
        computer(
            "type",
            json!({"action": "type", "text": "By an agent in Rig."}),
        ),
        computer("save", json!({"action": "key", "keys": "cmd+s"})),
        reply("It is typed."),
        computer("again", json!({"action": "look"})),
        computer("long", json!({"action": "type", "text": "x".repeat(4_000)})),
        reply("Never said."),
    ]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin, ComputerPlugin))
        .init_resource::<Ended>()
        .init_resource::<ToolOutputs>()
        .add_observer(log_ended)
        .add_observer(log_tool_outputs);
    collect::<Notice>(&mut app);
    app.finish();
    app.cleanup();
    app.update();
    let agent = first_agent(app.world_mut());
    let (Some(agent), Some(model)) = (agent, connect(&model)) else {
        assert!(agent.is_some(), "no agent");
        return;
    };
    app.world_mut().entity_mut(agent).insert(model);
    let turn = |app: &mut App, text: &str| {
        let ended = app.world().resource::<Ended>().0.len();
        let message = Deliver::new(agent, text, DeliveryMode::Steer);
        app.world_mut().trigger(message);
        run_until(app, &wakes, |world| {
            world.resource::<Ended>().0.len() > ended
        });
    };
    let output = |app: &App, id: &str| {
        let outputs = app.world().resource::<ToolOutputs>();
        outputs.0.get(id).cloned().unwrap_or_default()
    };
    turn(&mut app, "Type something on my Mac.");
    assert!(
        output(&app, "open").contains("TextEdit"),
        "{}",
        output(&app, "open")
    );
    let saved = until("what the agent typed", || {
        fs::read_to_string(note)
            .ok()
            .filter(|text| text.contains("By an agent in Rig."))
    });
    println!("saved {saved:?}");
    // Its turn is over, and so is its hold.
    app.update();
    until("the fox to go", || fox(&camera()).is_none().then_some(()));

    thread::scope(|scope| {
        scope.spawn(|| {
            until("the fox", || fox(&camera()));
            thread::sleep(Duration::from_secs(2));
            nudge(320);
        });
        turn(&mut app, "And a long one.");
    });
    assert!(output(&app, "again").contains("TextEdit"));
    let said = |app: &App| {
        let notices = app.world().resource::<Collected<Notice>>();
        format!("{:?}", notices.0)
    };
    run_until(&mut app, &wakes, |world| {
        let notices = world.resource::<Collected<Notice>>();
        format!("{:?}", notices.0).contains("your computer is yours again")
    });
    println!("{}", said(&app));
    until("the fox to go", || fox(&camera()).is_none().then_some(()));
}
