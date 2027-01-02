//! An agent on a computer, as the tests of each system use one, and what they have in common.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use rig_core::Model;
use rig_harness::prelude::*;
use rig_harness::rig_tools::process::{Process, Spawn};
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, ToolOutputs, app_on, calls, collect, connect, first_agent,
    log_ended, log_tool_outputs, reply, run_until,
};
use serde_json::{Value, json};

use super::until;
use crate::COMPUTER_TOOL;
use crate::act::ActArgs;
use crate::call::Hold;
use crate::computer::{self, Computer};
use crate::desk::Place;
use crate::figure::CELL;
use crate::fox::{Mood, SCALE, SIDE};
use crate::person::QUIET;
use crate::screen::{Picture, Wait, first, folder, make, png, rows, shown_size};
use crate::system::Host;

#[test]
fn the_shared_action_schema_distinguishes_both_uses_of_close() {
    let schema = rig_core::tool::args_schema::<ActArgs>();
    let action = schema.pointer("/properties/action").map(Value::to_string);
    let action = action.unwrap_or_default();
    assert!(action.contains("`computer`: release control"), "{action}");
    assert!(action.contains("`virtual_desktop`: end"), "{action}");
}

/// An agent's use of a computer.
pub struct Agent {
    host: Host,
    pub hold: Hold<Computer>,
    /// Whether it was told that the person took it back.
    pub told: Arc<AtomicBool>,
}

impl Agent {
    pub fn new(host: &Host) -> Self {
        Self {
            host: host.clone(),
            hold: Hold::default(),
            told: Arc::default(),
        }
    }

    pub fn does(&self, args: Value) -> Result<String, String> {
        println!("{args:.200}");
        let args: ActArgs = serde_json::from_value(args).map_err(|why| why.to_string())?;
        let told = self.told.clone();
        let taken = move || told.store(true, Ordering::Relaxed);
        let done = computer::act(&self.hold, &args, &self.host, None, taken);
        done.map(|output| output.render())
    }

    /// The answer to what must work.
    pub fn done(&self, args: Value) -> String {
        let answer = self.does(args);
        assert!(answer.is_ok(), "{answer:?}");
        assert!(!self.told.load(Ordering::Relaxed), "nobody touched it");
        answer.unwrap_or_default()
    }

    pub fn keys(&self, keys: &str) {
        self.done(json!({"action": "key", "keys": keys}));
    }

    pub fn click(&self, at: [u32; 2]) {
        self.done(json!({"action": "click", "at": at}));
    }

    pub fn type_text(&self, text: &str) {
        self.done(json!({"action": "type", "text": text}));
    }

    /// Keeps what it sees now.
    pub fn keep(&self, name: &str) {
        let shown = self.hold.place();
        let shown = shown.and_then(|computer| {
            computer
                .desk()
                .screen
                .settled(0, Instant::now(), Wait::SHORT)
                .ok()
        });
        assert!(shown.is_some(), "no picture for {name}");
        keep(name, &shown.unwrap_or_default());
    }

    /// The window whose line in an answer has `named`: its number, and whether it is in front.
    pub fn window(&self, named: &str) -> Option<(u64, bool)> {
        let looked = self.done(json!({"action": "look"}));
        let line = looked.lines().find(|line| line.contains(named))?;
        let id = line.strip_prefix('#')?.split(' ').next()?;
        Some((id.parse().ok()?, line.ends_with("in front")))
    }
}

/// The screen as it is, looked at without the agent.
pub fn camera(host: &Host) -> Picture {
    let dir = folder("camera");
    let seen = make(&dir).and_then(|()| first(&mut host.eye(&dir, 0)?));
    fs::remove_dir_all(&dir).ok();
    assert!(seen.is_ok(), "{:?}", seen.err());
    let (pixels, size) = seen.unwrap_or_default();
    Picture::new(pixels, size)
}

pub fn keep(name: &str, picture: &Picture) {
    let Some(folder) = std::env::var_os("RIG_DESKTOP_SEEN").map(PathBuf::from) else {
        return;
    };
    let (pixels, size) = picture.shown();
    let kept = png(&pixels, size)
        .and_then(|file| fs::write(folder.join(name), file).map_err(|why| why.to_string()));
    assert_eq!(kept, Ok(()), "{name}");
}

/// Where in the picture the fox is, by her lines: white, and pure black beside them. What a program
/// writes in white is on another ground.
pub fn fox(picture: &Picture) -> Option<[u32; 2]> {
    let [width, height] = picture.size;
    let scale = width / shown_size(picture.size)[0];
    let pixels = picture.pixels.as_chunks::<4>().0;
    let is = |x: u32, y: u32, colour: u8| {
        let pixel = (x < width).then(|| pixels.get((y * width + x) as usize));
        pixel.flatten().is_some_and(|[blue, green, red, _]| {
            [blue, green, red]
                .iter()
                .all(|part| part.abs_diff(colour) < 3)
        })
    };
    let step = CELL as u32 * scale;
    let hers = |[x, y]: &[u32; 2]| {
        let beside = [
            (x.saturating_sub(step), *y),
            (x + step, *y),
            (*x, y.saturating_sub(step)),
            (*x, y + step),
        ];
        is(*x, *y, 255) && beside.iter().filter(|(x, y)| is(*x, *y, 0)).count() >= 2
    };
    // The lower right quarter; icons may have such lines elsewhere.
    let corner = (height / 2..height).flat_map(|y| (width * 3 / 4..width).map(move |x| [x, y]));
    let found: Vec<[u32; 2]> = corner.filter(hers).collect();
    let middle = |side: usize| {
        let sides = found.iter().filter_map(|at| at.get(side));
        let (least, most) = (sides.clone().min()?, sides.max()?);
        Some((least + most) / 2 / scale)
    };
    let middle = [middle(0)?, middle(1)?];
    (found.len() > 100).then_some(middle)
}

/// How many dots of the light of each mood are around her, in the order of [`Mood::ALL`].
pub fn lights(picture: &Picture) -> [usize; 6] {
    let (pixels, [width, height]) = picture.shown();
    let Some([x, y]) = fox(picture) else {
        return [0; 6];
    };
    // All of her light is in the square that she has on the screen.
    let half = (SIDE / SCALE / 2) as u32;
    let [left, top] = [x.saturating_sub(half), y.saturating_sub(half)];
    let around = [
        left,
        top,
        (2 * half).min(width - left),
        (2 * half).min(height - top),
    ];
    let near = |a: u8, b: u8| a.abs_diff(b) < 6;
    Mood::ALL.map(|mood| {
        let Some([red, green, blue]) = mood.light() else {
            return 0;
        };
        let of = |[b, g, r, _]: &&[u8; 4]| near(*b, blue) && near(*g, green) && near(*r, red);
        let lit = rows(&pixels, width, around).flatten().filter(of).count();
        // Each of her own pixels is so many of the screen's.
        lit / CELL.pow(2)
    })
}

/// Whether her light is this mood's, and plain to see, and no other's.
pub fn glows(picture: &Picture, mood: Mood) -> bool {
    if mood.light().is_none() {
        return false;
    }
    let lit = Mood::ALL.into_iter().zip(lights(picture));
    let (own, others): (Vec<_>, Vec<_>) = lit.partition(|(one, _)| *one == mood);
    own.iter().all(|(_, dots)| *dots > 80) && others.iter().all(|(_, dots)| *dots < 8)
}

/// Runs a command to its end on `host`, and gives what it wrote.
pub fn run(host: &Host, program: &str, args: &[&str]) -> String {
    let mut command = Command::new(program);
    command.args(args);
    host.show_on(&mut command);
    let ran = Process::start(command, Spawn::default())
        .and_then(|process| process.output(Some(Duration::from_secs(60))));
    assert!(ran.is_ok(), "{program}: {ran:?}");
    let ran = ran.map(|output| (output.status.success(), output.stdout));
    let (well, said) = ran.unwrap_or_default();
    assert!(well, "{program} {args:?} failed");
    String::from_utf8_lossy(&said).into_owned()
}

/// The colours the agent sees are those of a screenshot of the system's own in `file`, nearly everywhere: a clock
/// or the fox's glow may have moved on.
pub fn sees_as_in(agent: &Agent, file: &Path) {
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
    let computer = agent.hold.place();
    let ours = computer.and_then(|computer| computer.desk().screen.picture().ok());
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
    println!("{differ} of {all} pixels differ from the system's");
    assert!(
        all > 100_000 && differ * 50 < all,
        "{differ} of {all} differ"
    );
}

/// Someone else's input ends it: while it thinks, and in the middle of an act.
///
/// `elsewhere` is input through another program, `hand` someone's on the mouse, `all` the shortcut that
/// selects all and `file` what the window in front saves.
pub fn touches(agent: Agent, [elsewhere, hand]: [&(dyn Fn() + Sync); 2], all: &str, file: &Path) {
    let host = agent.host.clone();
    let told = |agent: &Agent| {
        until("the touch to be noticed", || {
            agent.told.load(Ordering::Relaxed).then_some(())
        });
    };
    elsewhere();
    told(&agent);
    let after = agent.does(json!({"action": "key", "keys": "x"})).err();
    let after = after.unwrap_or_default();
    assert!(after.contains("the user touched the mouse"), "{after}");
    let closed = agent.does(json!({"action": "close"}));
    assert!(
        closed.as_ref().is_ok_and(|text| {
            text.contains("computer: released control")
                && text.contains("Virtual desktops are unaffected")
        }),
        "{closed:?}"
    );
    let red = until("the fox to turn red", || {
        let seen = camera(&host);
        glows(&seen, Mood::Stopped).then_some(seen)
    });
    keep("09-stopped.png", &red);
    // Long enough for someone who is only just looking up, and then she goes.
    thread::sleep(Duration::from_millis(1_800));
    assert!(glows(&camera(&host), Mood::Stopped), "she is red no more");
    until("the fox to go", || {
        fox(&camera(&host)).is_none().then_some(())
    });

    // Asked again, it may have it again.
    let agent = Agent::new(&host);
    agent.keys(all);
    let begun = Instant::now();
    let stopped = thread::scope(|scope| {
        let long = json!({"action": "type", "text": "x".repeat(3_000)});
        let typing = scope.spawn(|| agent.does(long));
        thread::sleep(Duration::from_millis(1_500));
        let touched = Instant::now();
        scope.spawn(hand);
        let why = typing.join().ok().and_then(Result::err);
        println!("stopped {:?} after the touch", touched.elapsed());
        assert!(touched.elapsed() < Duration::from_secs(2));
        why.unwrap_or_default()
    });
    assert!(stopped.contains("the user touched the mouse"), "{stopped}");
    assert!(begun.elapsed() < Duration::from_secs(12));
    told(&agent);
    drop(agent);
    // Nothing goes on typing.
    let size = || {
        fs::metadata(file)
            .map(|file| file.len())
            .unwrap_or_default()
    };
    let before = size();
    thread::sleep(Duration::from_millis(500));
    assert_eq!(size(), before);
    until("the fox to go", || {
        fox(&camera(&host)).is_none().then_some(())
    });

    // While someone is busy, it does not begin.
    let refused = until("a hand that never rests", || {
        let agent = Agent::new(&host);
        let busy = AtomicBool::new(true);
        thread::scope(|scope| {
            let rests = scope.spawn(|| {
                let mut longest = Duration::ZERO;
                while busy.load(Ordering::Relaxed) {
                    hand();
                    let rests = Instant::now();
                    thread::sleep(Duration::from_millis(30));
                    longest = longest.max(rests.elapsed());
                }
                longest
            });
            thread::sleep(Duration::from_millis(200));
            let refused = agent.does(json!({"action": "look"})).err();
            busy.store(false, Ordering::Relaxed);
            // On a slow machine it may rest, and an agent that begins then is right to.
            let rested = rests.join().ok()? >= QUIET / 2;
            let refused = refused.unwrap_or_default();
            (!rested || refused.contains("the user is using")).then_some(refused)
        })
    });
    assert!(refused.contains("the user is using the mouse"), "{refused}");
}

/// The plugin in Rig, with a scripted agent: it has the computer for one turn, and a touch by `hand`
/// ends that. `editor` opens `file` in a window with `named` in its title, and `save` saves it.
pub fn in_rig(
    host: &Host,
    editor: &[&str],
    [named, save]: [&str; 2],
    file: &Path,
    hand: &(dyn Fn() + Sync),
) {
    let computer = |id: &str, args: Value| calls(id, COMPUTER_TOOL, args);
    let model = Model::from_stream_turns([
        computer("open", json!({"action": "open", "argv": editor})),
        computer(
            "type",
            json!({"action": "type", "text": "By an agent in Rig."}),
        ),
        computer("save", json!({"action": "key", "keys": save})),
        reply("It is typed."),
        computer("again", json!({"action": "look"})),
        computer("long", json!({"action": "type", "text": "x".repeat(4_000)})),
        reply("Never said."),
    ]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin));
    computer::add(&mut app, host.clone());
    app.init_resource::<Ended>()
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
    turn(&mut app, "Type something on my computer.");
    assert!(
        output(&app, "open").contains(named),
        "{}",
        output(&app, "open")
    );
    let saved = until("what the agent typed", || {
        fs::read_to_string(file)
            .ok()
            .filter(|text| text.contains("By an agent in Rig."))
    });
    println!("saved {saved:?}");
    // Its turn is over, and so is its hold.
    app.update();
    until("the fox to go", || {
        fox(&camera(host)).is_none().then_some(())
    });

    thread::scope(|scope| {
        scope.spawn(|| {
            until("the fox", || fox(&camera(host)));
            thread::sleep(Duration::from_secs(2));
            hand();
        });
        turn(&mut app, "And a long one.");
    });
    assert!(output(&app, "again").contains(named));
    let said = |app: &App| {
        let notices = app.world().resource::<Collected<Notice>>();
        format!("{:?}", notices.0)
    };
    run_until(&mut app, &wakes, |world| {
        let notices = world.resource::<Collected<Notice>>();
        format!("{:?}", notices.0).contains("your computer is yours again")
    });
    println!("{}", said(&app));
    until("the fox to go", || {
        fox(&camera(host)).is_none().then_some(())
    });
}
