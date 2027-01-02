//! Her window on a desktop of its own, in Rig and in an app without winit. What is drawn and what a
//! click does stands in for `toy::body` and `face`: see `child`.

mod child;

use std::fs;
use std::path::{Path, PathBuf};
use std::thread::sleep;
use std::time::Duration;

use rig_harness::prelude::Wake;
use rig_harness_test_support::scratch_dir;
use serde_json::Value;
use wayland_client::protocol::{wl_pointer::ButtonState, wl_seat::WlSeat};
use wayland_client::{EventQueue, delegate_noop};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1,
    zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
};

use crate::desk::{Place, open};
use crate::input::{Button, Input, chord};
use crate::linux::connect;
use crate::screen::{Picture, lock};
use crate::system::Host;
use crate::tests::agent::{keep, run};
use crate::tests::linux::{Program, installed};
use crate::tests::until;
use crate::virtual_desktop::{Desktop, SIZE, quote};

/// Her middle where a person put her on the first screen, 1280 by 800.
const CORNER: [u32; 2] = [1232, 752];

/// The app under test, in a process of its own.
struct Child<'a> {
    desktop: &'a Desktop,
    dir: PathBuf,
}

impl<'a> Child<'a> {
    fn start(desktop: &'a Desktop, kind: &str) -> Self {
        let dir = scratch_dir(&format!("toy-{kind}"));
        let child = Self { desktop, dir };
        let test = std::env::current_exe().unwrap_or_default();
        let said = child.dir.join("said");
        // She begins in the corner, but for where it is tried whether she comes back.
        let places = match kind {
            "ink-home" => desktop.desk().dir.join("places"),
            _ => child.dir.join("places"),
        };
        if kind != "ink-home" {
            let [x, y] = [f64::from(CORNER[0]) / 1280.0, f64::from(CORNER[1]) / 800.0];
            let put = serde_json::json!({"at":{"HEADLESS-1":[x, y]}});
            assert!(fs::write(&places, put.to_string()).is_ok());
        }
        let line = format!(
            "exec env RIG_TOY_PLACES={3} RIG_TOY={kind} RIG_TOY_DIR={0} RIG_HOME={0}/home RUST_BACKTRACE=1 {1} >{2} 2>&1",
            quote(&child.dir.to_string_lossy()),
            quote(&test.to_string_lossy()),
            quote(&said.to_string_lossy()),
            quote(&places.to_string_lossy()),
        );
        let script = child.dir.join("start.sh");
        assert!(fs::write(&script, line).is_ok());
        child.sway(&["exec", "sh", &script.to_string_lossy()]);
        child
    }

    fn sway(&self, args: &[&str]) -> String {
        let socket = self.desktop.desk().dir.join("sway.sock");
        let socket = socket.to_string_lossy();
        run(
            &self.desktop.desk().host,
            "swaymsg",
            &[&["-s", &socket], args].concat(),
        )
    }

    fn log(&self) -> String {
        fs::read_to_string(self.dir.join("log")).unwrap_or_default()
    }

    /// Does `work` and waits until the log has each of `wanted` after that, in this order. Returns
    /// what came.
    fn after(&self, work: impl FnOnce(), wanted: &[&str]) -> String {
        let before = self.log().len();
        work();
        for _ in 0..1_500 {
            let log = self.log();
            let since = log.get(before..).unwrap_or_default();
            let mut rest = since;
            let found = wanted.iter().all(|wanted| match rest.split_once(wanted) {
                Some((_, after)) => {
                    rest = after;
                    true
                }
                None => false,
            });
            if found {
                return since.to_owned();
            }
            sleep(Duration::from_millis(20));
        }
        self.stuck();
        let log = self.log();
        let since = log.get(before..).unwrap_or_default();
        assert_eq!(format!("{wanted:?}"), since, "waited in vain");
        String::new()
    }

    /// Prints what it said and did, and whether it still runs.
    fn stuck(&self) {
        let said = fs::read_to_string(self.dir.join("said")).unwrap_or_default();
        println!("it said:\n{said}\nand logged:\n{}", self.log());
        let dir = format!("RIG_TOY_DIR={}\0", self.dir.display());
        let mut running = fs::read_dir("/proc").into_iter().flatten().flatten();
        let runs = running.any(|process| {
            let env = fs::read(process.path().join("environ")).unwrap_or_default();
            String::from_utf8_lossy(&env).contains(&dir)
        });
        println!("it {}", if runs { "still runs" } else { "ended" });
    }

    /// Has it do `what`.
    fn order(&self, what: &str) {
        let new = self.dir.join("order.new");
        assert!(fs::write(&new, what).is_ok() && fs::rename(new, self.dir.join("order")).is_ok());
    }

    /// How many frames it does in three seconds while it is `busy`, which asks for ten a second, or
    /// has a `stream` of what is new.
    fn frames(&self, how: &str) -> usize {
        let file = self.dir.join("frames");
        let count = || {
            for _ in 0..500 {
                let read = fs::read_to_string(&file).unwrap_or_default();
                if let Ok(count) = read.parse::<usize>() {
                    return count;
                }
                sleep(Duration::from_millis(20));
            }
            // Fifo, which is there to compare with, does none out of sight: `vkQueuePresentKHR` then
            // waits in `wl_display_dispatch_queue`, without a limit, to be asked for the next picture.
            if !self.dir.ends_with("toy-fifo") {
                self.stuck();
            }
            0
        };
        // Not one of the time before.
        fs::remove_file(&file).ok();
        self.order(how);
        sleep(Duration::from_millis(500));
        let before = count();
        sleep(Duration::from_secs(3));
        let frames = count() - before;
        self.order("idle");
        frames
    }

    /// The screen `output`, by a program of sway's.
    fn shot(&self, output: &str) -> Picture {
        let file = self.dir.join("shot.ppm");
        let path = file.to_string_lossy();
        let host = &self.desktop.desk().host;
        run(host, "grim", &["-t", "ppm", "-o", output, &path]);
        let bytes = fs::read(&file).unwrap_or_default();
        let mut parts = bytes.splitn(4, |byte| *byte == b'\n');
        let size = parts.nth(1).map(String::from_utf8_lossy);
        let size: Vec<u32> = size
            .iter()
            .flat_map(|size| size.split(' '))
            .filter_map(|side| side.parse().ok())
            .collect();
        let pixels = parts.nth(1).unwrap_or_default();
        let pixels = pixels.as_chunks::<3>().0.iter();
        let pixels = pixels.flat_map(|[red, green, blue]| [*blue, *green, *red, 255]);
        let size = <[u32; 2]>::try_from(size).unwrap_or_default();
        Picture::new(pixels.collect(), size)
    }

    /// Waits until she is at `at` on `output`, and keeps the picture as `name`.
    fn is_at(&self, output: &str, at: [u32; 2], name: &str) {
        let mut last = None;
        for _ in 0..50 {
            let seen = self.shot(output);
            let found = square(&seen);
            let is = found.is_some_and(|[x, y, ..]| x.abs_diff(at[0]) + y.abs_diff(at[1]) <= 3);
            if is {
                return keep(name, &seen);
            }
            last = Some((found, seen));
            sleep(Duration::from_millis(100));
        }
        let (found, seen) = last.unwrap_or_default();
        keep(name, &seen);
        assert_eq!(
            found.map(|[x, y, ..]| [x, y]),
            Some(at),
            "{name}: {}",
            self.log()
        );
    }

    /// The titles of the desktop's windows.
    fn windows(&self) -> Vec<String> {
        fn find(node: &Value, titles: &mut Vec<String>) {
            if node.get("pid").is_some() {
                titles.extend(node.get("name").and_then(Value::as_str).map(str::to_owned));
            }
            for kind in ["nodes", "floating_nodes"] {
                let inside = node.get(kind).and_then(Value::as_array);
                inside
                    .into_iter()
                    .flatten()
                    .for_each(|node| find(node, titles));
            }
        }
        let tree = serde_json::from_str(&self.sway(&["-t", "get_tree", "-r"]));
        let mut titles = Vec::new();
        find(&tree.unwrap_or_default(), &mut titles);
        titles.sort();
        titles
    }

    fn click(&self, at: [u32; 2]) {
        assert_eq!(
            lock(&self.desktop.desk().input).click(at, Button::Left, 1),
            Ok(())
        );
    }

    fn types(&self, text: &str) {
        assert_eq!(lock(&self.desktop.desk().input).type_text(text, 20), Ok(()));
    }

    fn presses(&self, keys: &str) {
        let keys = chord(keys).unwrap_or_default();
        assert_eq!(lock(&self.desktop.desk().input).press(&keys, 50), Ok(()));
    }
}

/// The stand-in for her: its middle and its size.
fn square(picture: &Picture) -> Option<[u32; 4]> {
    let is = |[blue, green, red, _]: &[u8; 4]| *blue < 8 && green.abs_diff(128) < 8 && *red > 247;
    let width = picture.size[0] as usize;
    let pixels = picture.pixels.as_chunks::<4>().0.iter().enumerate();
    let found = pixels.filter(|(_, pixel)| is(pixel));
    let found = found.map(|(at, _)| [(at % width) as u32, (at / width) as u32]);
    let found: Vec<[u32; 2]> = found.collect();
    let side = |at: fn(&[u32; 2]) -> u32| {
        let (least, most) = (found.iter().map(at).min()?, found.iter().map(at).max()?);
        Some([least.midpoint(most + 1), most + 1 - least])
    };
    let ([x, wide], [y, high]) = (side(|at| at[0])?, side(|at| at[1])?);
    Some([x, y, wide, high])
}

/// A mouse that is told how far to go, across all screens, as a real one is.
struct Real {
    queue: EventQueue<Deaf>,
    mouse: ZwlrVirtualPointerV1,
}

struct Deaf;

ignore_registry!(Deaf);
delegate_noop!(Deaf: ignore WlSeat);
delegate_noop!(Deaf: ignore ZwlrVirtualPointerManagerV1);
delegate_noop!(Deaf: ignore ZwlrVirtualPointerV1);

impl Real {
    fn plug(host: &Host) -> Result<Self, String> {
        let (globals, queue) = connect::<Deaf>(host.0.as_deref())?;
        let handle = queue.handle();
        let text = |why: wayland_client::globals::BindError| crate::screen::text(why);
        let seat: WlSeat = globals.bind(&handle, 1..=1, ()).map_err(text)?;
        let mice: ZwlrVirtualPointerManagerV1 = globals.bind(&handle, 1..=1, ()).map_err(text)?;
        let mouse = mice.create_virtual_pointer(Some(&seat), &handle, ());
        Ok(Self { queue, mouse })
    }

    fn sync(&mut self) {
        self.mouse.frame();
        assert!(self.queue.roundtrip(&mut Deaf).is_ok());
        sleep(Duration::from_millis(15));
    }

    fn goes(&mut self, by: [i32; 2]) {
        const STEPS: i32 = 20;
        for _ in 0..STEPS {
            let [x, y] = by.map(|by| f64::from(by) / f64::from(STEPS));
            self.mouse.motion(0, x, y);
            self.sync();
        }
    }

    fn button(&mut self, state: ButtonState) {
        self.mouse.button(0, 272, state);
        self.sync();
        sleep(Duration::from_millis(100));
    }
}

fn desktop() -> Option<Desktop> {
    if !installed() {
        println!("skipped: needs a virtual desktop's programs");
        return None;
    }
    let started = Desktop::start(|| {});
    assert!(started.is_ok(), "{:?}", started.err());
    started.ok()
}

#[test]
fn her_window_in_rig_is_above_all_others_and_no_window_of_the_desktop() {
    let Some(desktop) = desktop() else {
        return;
    };
    let scratch = scratch_dir("toy");
    let note = Program::new(&desktop, "editor", &scratch.join("toy-note.txt"));
    assert_eq!(open(&desktop, &note.argv()), Ok(None));
    note.part("text");
    let rig = Child::start(&desktop, "window");
    // Winit's own, which her window is on as any other.
    rig.after(
        || {},
        &["on HEADLESS-1 [1280, 800] at [0, 0] by 1\n", "placed"],
    );
    rig.is_at("HEADLESS-1", CORNER, "30-in-the-corner.png");
    assert_eq!(rig.windows(), [&note.title, "rig"]);
    // Winit makes a window for the next one asked for, and still none for her.
    rig.order("window");
    until("another window", || {
        (rig.windows().len() == 3).then_some(())
    });
    assert_eq!(rig.windows(), [&note.title, "rig", "second"]);

    // Rig's own window is out of sight from here on.
    let hides = [
        "[title=\"^(rig|second)$\"]",
        "move",
        "container",
        "to",
        "workspace",
        "2",
    ];
    rig.sway(&hides);
    until("Rig's window to go", || {
        let front = desktop.desk().windows().unwrap_or_default();
        front
            .iter()
            .any(|window| window.title == note.title && window.focused)
            .then_some(())
    });
    let frames = rig.frames("busy");
    println!("{frames} frames in 3 s with Rig's window on another workspace");
    assert!(frames >= 20);

    beside_her(&desktop, &scratch, &rig);
    types(&desktop, &note, &rig);
    unplugged(&desktop, &note, &rig);
    let at = drags(&desktop, &rig);
    assert_eq!(at, [640, 400]);
    to_another_screen(&desktop, &rig);

    rests(&rig);
    // Her window does not keep Rig running.
    rig.after(
        || {
            rig.sway(&["[title=\"^rig$\"]", "kill"]);
        },
        &["ended"],
    );
    until("her to go", || {
        square(&rig.shot("HEADLESS-2")).is_none().then_some(())
    });
    fs::remove_dir_all(&scratch).ok();
}

/// Clicks beside her reach the window there, and those on her do not.
fn beside_her(desktop: &Desktop, scratch: &Path, rig: &Child) {
    let sums = Program::new(desktop, "calculator", &scratch.join("toy-sums"));
    assert_eq!(open(desktop, &sums.argv()), Ok(None));
    let [x, y, _, height] = sums.part("+");
    let clicks = || rig.log().matches("down ").count();
    let before = clicks();
    rig.click([x + 40, y + height - 36]);
    sleep(Duration::from_millis(200));
    assert_eq!(clicks(), before, "it is not she who is clicked");
    sums.holds("+");
    // This is just above her, where her window is and she is not.
    rig.click([CORNER[0], CORNER[1] - 50]);
    sums.holds("++");
    let came = rig.after(|| rig.click(CORNER), &["down", "up", "focused true"]);
    let [wide, high] = crate::toy::WINDOW.map(|side| side / 2.0);
    assert!(came.contains(&format!("down Left {wide},{high}")), "{came}");
    sums.holds("++");
    rig.is_at("HEADLESS-1", CORNER, "31-the-line.png");
    // Where the line is now, it is not the window's below any more.
    rig.after(|| rig.click([x + 40, y + height - 36]), &["down", "up"]);
    sums.holds("++");
    rig.after(|| rig.presses("escape"), &["never mind", "focused false"]);
    rig.click([x + 40, y + height - 36]);
    sums.holds("+++");
    let ids = desktop.desk().windows().unwrap_or_default();
    let ids = ids.iter().find(|window| window.title == sums.title);
    rig.sway(&["[title=\"^calculator\"]", "kill"]);
    until("the calculator to go", || {
        let now = desktop.desk().windows().unwrap_or_default();
        (!now
            .iter()
            .any(|window| Some(window.id) == ids.map(|window| window.id)))
        .then_some(())
    });
}

/// What is typed is hers while the line is open, and else the window's that had the keys.
fn types(desktop: &Desktop, note: &Program, rig: &Child) {
    rig.after(|| rig.click(CORNER), &["focused true"]);
    let came = rig.after(
        || {
            rig.types("Ça, Zoë");
            rig.presses("shift+a");
            rig.presses("Return");
        },
        &["wrote", "focused false"],
    );
    assert!(came.contains("wrote Ça, ZoëA\n"), "{came}");
    assert!(
        came.contains("key Pressed Enter Enter Some(\"\\r\")"),
        "{came}"
    );
    assert!(came.contains("key Released Enter Enter"), "{came}");
    rig.types("mine");
    let saves = || {
        rig.presses("ctrl+s");
        note.holds("mine");
    };
    saves();

    // Her key is held as the line opens, and is let go of late. As on a person's desktop it is the
    // compositor's own, which hands it to no program.
    rig.sway(&["bindsym Mod4+space nop"]);
    rig.presses("super+space");
    saves();
    let held = chord("super+space").unwrap_or_default();
    let came = rig.after(
        || {
            let done = lock(&desktop.desk().input).holding(&held, |_| {
                rig.after(|| rig.order("call"), &["focused true", "key Pressed Super"]);
                sleep(Duration::from_millis(900));
                Ok(())
            });
            assert_eq!(done, Ok(()));
        },
        &["key Released Super"],
    );
    assert!(!came.contains("Space"), "{came}");
    let came = rig.after(
        || {
            rig.types("ab c");
            rig.presses("Return");
        },
        &["wrote", "focused false"],
    );
    assert!(came.contains("wrote ab c\n"), "{came}");
    // Nothing of it, nor of the held key, went to the window below.
    saves();
    // A held key types again and again, and goes up with the focus.
    rig.after(|| rig.click(CORNER), &["focused true"]);
    let a = chord("a").unwrap_or_default();
    let came = rig.after(
        || assert_eq!(lock(&desktop.desk().input).press(&a, 1_000), Ok(())),
        &[
            "Pressed KeyA Character(\"a\") Some(\"a\") again",
            "Released KeyA",
        ],
    );
    let times = came.matches("again").count();
    assert!((3..30).contains(&times), "{came}");
    rig.after(|| rig.presses("escape"), &["focused false"]);
    let editor = rig.log();
    assert!(!editor.contains("rig's editor"), "{editor}");
}

/// The last keyboard goes while the line is open: she lets go of the keys, and has those of the next.
fn unplugged(desktop: &Desktop, note: &Program, rig: &Child) {
    let other = Desktop::start(|| {});
    assert!(other.is_ok(), "{:?}", other.as_ref().err());
    let Ok(other) = other else {
        return;
    };
    let input = &desktop.desk().input;
    rig.after(|| rig.click(CORNER), &["focused true"]);
    // The desktop's own mouse and keyboard go with the other one.
    std::mem::swap(&mut *lock(input), &mut *lock(&other.desk().input));
    rig.after(|| drop(other), &["focused false", "never mind"]);
    let hands = desktop.desk().host.hands(&rig.dir);
    assert!(hands.is_ok(), "{:?}", hands.as_ref().err());
    let Ok(hands) = hands else {
        return;
    };
    *lock(input) = Input::new(hands, SIZE, None);
    sleep(Duration::from_millis(500));
    rig.types("!");
    rig.presses("ctrl+s");
    note.holds("mine!");
    rig.after(|| rig.click(CORNER), &["focused true"]);
    let wrote = || {
        rig.types("again");
        rig.presses("Return");
    };
    rig.after(wrote, &["wrote again\n", "focused false"]);
}

#[test]
fn a_compositor_that_says_nothing_holds_up_nothing() {
    let dir = scratch_dir("toy-silent");
    let socket = dir.join("silent");
    let silent = std::os::unix::net::UnixListener::bind(&socket);
    assert!(silent.is_ok(), "{:?}", silent.err());
    let begun = std::time::Instant::now();
    let reaching = super::reach(Some(socket), Wake::default());
    assert!(begun.elapsed() < Duration::from_millis(500));
    let answer = reaching.map(|reaching| lock(&reaching.0).try_recv().is_err());
    assert_eq!(answer, Ok(true), "it is still waited for");
}

/// Drags her into each corner and out of it again; where she is in the end.
fn drags(desktop: &Desktop, rig: &Child) -> [u32; 2] {
    let mut at = CORNER;
    let places = [[50, 50], [1230, 50], [50, 750], [1230, 750], [640, 400]];
    for (number, to) in places.into_iter().enumerate() {
        // Not by her middle.
        let [from, end] = [at, to].map(|[x, y]| [x + 10, y - 15]);
        let came = rig.after(
            || assert_eq!(lock(&desktop.desk().input).drag(from, end), Ok(())),
            &["down", "up"],
        );
        assert!(!came.contains("focused"), "a drag is no click: {came}");
        rig.is_at("HEADLESS-1", to, &format!("32-dragged-{number}.png"));
        at = to;
    }
    at
}

/// Takes her to a second screen of another scale, where she is whole.
fn to_another_screen(desktop: &Desktop, rig: &Child) {
    // Without a place of its own, the first would move to the right of the second.
    rig.sway(&["output", "HEADLESS-1", "position", "0", "0"]);
    rig.sway(&["create_output"]);
    let second = [
        "output",
        "HEADLESS-2",
        "mode",
        "1000x700",
        "position",
        "1280",
        "0",
        "scale",
        "1.25",
        "bg",
        "#204030",
        "solid_color",
    ];
    rig.sway(&second);
    sleep(Duration::from_millis(500));
    let real = Real::plug(&desktop.desk().host);
    assert!(real.is_ok(), "{:?}", real.as_ref().err());
    let Ok(mut real) = real else {
        return;
    };
    // Where the last drag left it, on her but not at her middle.
    rig.after(|| real.button(ButtonState::Pressed), &["down"]);
    // Far past the edge and back: she is where the mouse is.
    real.goes([0, -900]);
    real.goes([0, 300]);
    rig.is_at("HEADLESS-1", [640, 315], "33-after-the-edge.png");
    // The second one is 800 by 560 of the shared pixels, and has more of its own.
    real.goes([1_040, -35]);
    let came = rig.after(|| real.button(ButtonState::Released), &["up", "placed"]);
    // All of the way: 1690 and 265 of the shared pixels, by its scale.
    assert!(
        came.contains("entered Some(Vec2(2112.5, 331.25))"),
        "{came}"
    );
    assert!(came.contains("scale 1.25"), "{came}");
    assert!(came.contains("on HEADLESS-2 [1000, 700]"), "{came}");
    rig.is_at("HEADLESS-2", [500, 350], "34-on-another-screen.png");
    let found = square(&rig.shot("HEADLESS-2")).unwrap_or_default();
    assert_eq!(
        [found[2], found[3]],
        [120, 120],
        "as many pixels as the screen has"
    );
    assert_eq!(square(&rig.shot("HEADLESS-1")), None);
}

/// With nothing to do, neither the thread that listens nor the app costs anything to speak of.
fn rests(rig: &Child) {
    sleep(Duration::from_secs(2));
    let ask = || {
        let came = rig.after(|| rig.order("cost"), &["cost", "\n"]);
        let cost = came.split_once("cost ").map(|(_, cost)| cost.to_owned());
        let cost = cost.unwrap_or_default();
        println!("{}", cost.trim());
        let ticks = cost.split(' ').filter_map(|word| word.parse().ok());
        <[u64; 3]>::try_from(ticks.take(3).collect::<Vec<_>>()).unwrap_or_default()
    };
    let [_, before, frames] = ask();
    sleep(Duration::from_secs(5));
    let [_, after, then] = ask();
    println!("{} frames in 5 s at rest", then - frames);
    assert!(after - before <= 1, "the thread that listens is busy");
}

/// Also without her: what an agent does must not wait for someone to look.
#[test]
fn rig_goes_on_while_its_window_is_out_of_sight() {
    let Some(desktop) = desktop() else {
        return;
    };
    for kind in ["fifo", "alone"] {
        let rig = Child::start(&desktop, kind);
        rig.after(|| {}, &["ready"]);
        until("Rig's window", || (rig.windows() == ["rig"]).then_some(()));
        sleep(Duration::from_secs(1));
        let seen = [rig.frames("busy"), rig.frames("stream")];
        rig.sway(&["workspace", "2"]);
        let hidden = rig.frames("busy");
        println!(
            "{kind}: {seen:?} frames in 3 s in sight, busy and with a stream, {hidden} out of it"
        );
        rig.sway(&["workspace", "1"]);
        rig.after(|| rig.order("exit"), &["ended"]);
        until("it to go", || rig.windows().is_empty().then_some(()));
        if kind == "alone" {
            assert!(hidden >= 20);
            assert!(seen[1] <= 190, "no more often than the screen shows it");
        }
    }
}

/// Ink and five of her kits as they are drawn on a desktop, in each mood, in a call and out of reach,
/// kept one fox a row.
#[test]
fn every_fox_shows_every_mood_on_a_desktop() {
    let Some(desktop) = desktop() else {
        return;
    };
    let rig = Child::start(&desktop, "ink");
    rig.after(|| {}, &["ready"]);
    const LOOKS: usize = 8;
    const TILE: [u32; 2] = [180, 150];
    let mut sheets = Vec::new();
    for ground in ["#0b0b0f", "#d8d2c4"] {
        rig.sway(&["output", "*", "bg", ground, "solid_color"]);
        let (mut sheet, mut seen) = (Vec::new(), Vec::new());
        for fox in 0..6 {
            rig.after(|| rig.order(&format!("fox {fox}")), &["fox", "\n"]);
            // Until she became that one, and said her name.
            sleep(Duration::from_millis(1_500));
            let mut tiles = Vec::new();
            for look in 0..LOOKS {
                rig.after(|| rig.order(&format!("look {look}")), &["look", "\n"]);
                sleep(Duration::from_millis(700));
                let shot = rig.shot("HEADLESS-1");
                let [wide, high] = shot.size;
                let area = [wide - TILE[0], high - TILE[1], TILE[0], TILE[1]];
                let tile: Vec<u8> = crate::screen::rows(&shot.pixels, wide, area)
                    .flatten()
                    .flatten()
                    .copied()
                    .collect();
                assert!(!seen.contains(&tile), "fox {fox} looks the same in {look}");
                seen.push(tile.clone());
                tiles.push(tile);
            }
            for row in 0..TILE[1] as usize {
                let wide = TILE[0] as usize * 4;
                for tile in &tiles {
                    sheet.extend_from_slice(tile.get(row * wide..(row + 1) * wide).unwrap_or(&[]));
                }
            }
        }
        sheets.push(Picture::new(sheet, [TILE[0] * LOOKS as u32, TILE[1] * 6]));
    }
    let names = ["50-foxes-dark.png", "51-foxes-light.png"];
    for (name, sheet) in names.iter().zip(&sheets) {
        keep(name, sheet);
    }
    println!("{}", rig.log());
}

/// What she costs a minute awake and asleep, alone in an app. In CI she does not get to sleep.
#[test]
#[ignore = "takes seven minutes"]
fn she_costs_next_to_nothing_asleep() {
    let Some(desktop) = desktop() else {
        return;
    };
    let rig = Child::start(&desktop, "ink");
    rig.after(|| {}, &["ready"]);
    let ask = || {
        let came = rig.after(|| rig.order("cost"), &["cost", "\n"]);
        let cost = came.split_once("cost ").map(|(_, cost)| cost.to_owned());
        let cost = cost.unwrap_or_default();
        let all = cost.split(' ').filter_map(|word| word.parse().ok());
        <[u64; 3]>::try_from(all.take(3).collect::<Vec<_>>()).unwrap_or_default()
    };
    let minute = |what: &str| {
        let [before, _, frames] = ask();
        sleep(Duration::from_secs(60));
        let [after, _, then] = ask();
        let (ticks, frames) = (after - before, then - frames);
        println!(
            "{what}: {ticks} hundredths of a second of processor and {frames} frames a minute"
        );
        (ticks, frames)
    };
    sleep(Duration::from_secs(5));
    minute("awake");
    // Ink sleeps after some four and a half minutes in which nothing happened.
    sleep(Duration::from_secs(230));
    let (ticks, frames) = minute("asleep");
    // Each time it is asked takes a few frames too.
    assert!(ticks < 45 && frames < 25, "{ticks} {frames}");
    keep("52-asleep.png", &rig.shot("HEADLESS-1"));
}

#[test]
fn she_comes_back_where_the_person_put_her() {
    let Some(desktop) = desktop() else {
        return;
    };
    let (usual, put) = ([1232, 670], [400, 300]);
    let drag = |from, to| {
        assert_eq!(lock(&desktop.desk().input).drag(from, to), Ok(()));
        // She wobbles, and is still again.
        sleep(Duration::from_secs(2));
    };
    let shape = |rig: &Child| {
        let shot = rig.shot("HEADLESS-1");
        let [wide, _] = shot.size;
        let pixels = shot.pixels.as_chunks::<4>().0.iter().enumerate();
        let lines = pixels.filter(|(_, pixel)| pixel[..3] == [255; 3]);
        let all = lines.map(|(at, _)| [at as u32 % wide, at as u32 / wide]);
        all.reduce(|[x, y], [other_x, other_y]| [x.min(other_x), y.min(other_y)])
    };
    let rig = Child::start(&desktop, "ink-home");
    rig.after(|| {}, &["ready"]);
    sleep(Duration::from_secs(3));
    let first = shape(&rig);
    drag(usual, put);
    let then = shape(&rig);
    assert!(
        first.is_some() && then.is_some() && first != then,
        "{first:?} {then:?}"
    );
    rig.after(|| rig.order("exit"), &["ended"]);

    let rig = Child::start(&desktop, "ink-home");
    rig.after(|| {}, &["ready"]);
    sleep(Duration::from_secs(3));
    let near = |one: Option<[u32; 2]>, other: Option<[u32; 2]>| {
        one.zip(other)
            .is_some_and(|([x, y], [to_x, to_y])| x.abs_diff(to_x) <= 3 && y.abs_diff(to_y) <= 3)
    };
    let again = shape(&rig);
    assert!(near(again, then), "{again:?} {then:?}");
    rig.after(|| rig.order("exit"), &["ended"]);
}

#[test]
fn her_window_needs_no_winit() {
    let Some(desktop) = desktop() else {
        return;
    };
    // A bar at the bottom, which she keeps clear of.
    let rig = Child::start(&desktop, "plain");
    rig.after(|| {}, &["ready"]);
    println!("without a renderer: {}", rig.log().trim());
    rig.after(|| rig.order("exit"), &["ended"]);
    rig.sway(&["exec swaynag -e bottom -m bar"]);
    sleep(Duration::from_secs(1));
    let rig = Child::start(&desktop, "terminal");
    rig.after(
        || {},
        &["on HEADLESS-1 [1280, 800] at [0, 0] by 1\n", "placed"],
    );
    println!("with one: {}", rig.log().trim());
    let found = until("her", || square(&rig.shot("HEADLESS-1")));
    keep("40-above-a-bar.png", &rig.shot("HEADLESS-1"));
    let [x, y, ..] = found;
    assert_eq!(x, CORNER[0]);
    assert!((680..CORNER[1] - 10).contains(&y), "the bar is below {y}");
    assert_eq!(rig.windows(), [""; 0]);

    let came = rig.after(|| rig.click([x, y]), &["focused true"]);
    let [wide, high] = crate::toy::WINDOW.map(|side| side / 2.0);
    assert!(came.contains(&format!("down Left {wide},{high}")), "{came}");
    rig.after(
        || {
            rig.types("hi");
            rig.presses("Return");
        },
        &["wrote hi\n", "focused false"],
    );
    // Not with its screen off: a virtual desktop ends once it cannot be seen.
    rests(&rig);
    rig.after(|| rig.order("exit"), &["ended"]);
}
