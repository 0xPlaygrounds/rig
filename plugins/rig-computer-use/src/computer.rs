//! `computer`: the person's own computer, as they sit before it.
//!
//! One agent has it at a time, from its first call to the end of its turn, and only until the
//! person touches the mouse or keyboard.

use std::fs::{self, File, TryLockError};
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use bevy_tasks::IoTaskPool;
use rig_harness::prelude::*;
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::rig_tools::process::Process;

use crate::act::{Act, ActArgs, Place, Pointed, Seen, Window, answer};
use crate::fox::Mood;
use crate::input::Input;
use crate::person::Person;
use crate::screen::{Screen, first, folder, lock, make, shown_size, text};
use crate::system::{self, Ear, Host, OPENS_LATE, Sign, TOLD_APART, Windows};

/// The tool's name.
pub const COMPUTER_TOOL: &str = "computer";

const ABOUT: &str = "The user's own computer: their screen, mouse, keyboard, windows, programs and sign-ins, as \
    they sit before it. Use it when they want something done there or shown to them; for what does not need \
    theirs, use a virtual desktop, a terminal or files, and leave them their screen. You act in their name: \
    unless they already told you to, ask in the conversation before anything that reaches others or cannot be \
    undone, such as sending, posting, deleting, buying, merging or signing in. Every action answers with a \
    picture of the screen once it settled, and the windows on all workspaces; `focus` goes to one. Look before \
    you type: keys go to the window in front, and the focus may follow the mouse. A click, drag, move or scroll is \
    based on the last picture, so only one of them fits in a reply; keys and text may go together, and `steps` \
    runs a few acts whose places you can already tell. When they touch the mouse or keyboard your turn ends. You \
    have it until your turn ends; `close` gives it back sooner. One agent has it at a time. The small fox in the \
    corner is yours, not something on their screen.";

/// How often a picture is taken at most: this screen is large, and often moves somewhere.
const FRAME: Duration = Duration::from_millis(80);

/// The person's computer in an agent's hands. Dropped, it is theirs again.
pub struct Computer {
    dir: PathBuf,
    host: Host,
    screen: Arc<Screen>,
    input: Mutex<Input>,
    windows: Mutex<Windows>,
    pub person: Arc<Person>,
    fox: Mutex<Option<Sign>>,
    /// Whether anyone still looks at the screen.
    in_use: Arc<AtomicBool>,
    _ear: Ear,
    /// Held against every other Rig.
    _only: File,
}

impl Computer {
    /// Takes the computer `host`. `taken` is called when the person takes it back.
    pub fn take(host: Host, taken: impl Fn() + Send + Sync + 'static) -> Result<Self, String> {
        host.allowed()?;
        let dir = folder("computer");
        let only = File::create(host.shared(&dir).join("rig-computer.lock")).map_err(text)?;
        only.try_lock().map_err(|why| match why {
            TryLockError::WouldBlock => "an agent in another Rig is using the computer".to_owned(),
            TryLockError::Error(why) => why.to_string(),
        })?;
        make(&dir)?;
        let made = Self::start(host, taken, dir.clone(), only);
        made.inspect_err(|_| {
            fs::remove_dir_all(&dir).ok();
        })
    }

    fn start(
        host: Host,
        taken: impl Fn() + Send + Sync + 'static,
        dir: PathBuf,
        only: File,
    ) -> Result<Self, String> {
        let person = Arc::new(Person::new(TOLD_APART, taken));
        let ear = host.ear(person.clone())?;
        person.greet(Duration::from_secs(5))?;
        // Without one, all else still works.
        let fox = host.sign(&dir).ok();
        let mut eye = host.eye(&dir)?;
        let (shown, size) = first(&mut eye)?;
        let screen = Arc::new(Screen::default());
        screen.show(shown, size);
        let in_use = Arc::new(AtomicBool::new(true));
        let (shared, looked_at) = (screen.clone(), in_use.clone());
        thread::Builder::new()
            .name("computer-screen".to_owned())
            .spawn(move || {
                let why = shared.follow(eye, FRAME, || looked_at.load(Ordering::Relaxed));
                shared.end(why);
            })
            .map_err(text)?;
        let input = Input::new(host.hands(&dir)?, shown_size(size), Some(person.clone()));
        Ok(Self {
            windows: Mutex::new(host.windows()?),
            host,
            dir,
            screen,
            input: Mutex::new(input),
            person,
            fox: Mutex::new(fox),
            in_use,
            _ear: ear,
            _only: only,
        })
    }

    fn show(&self, mood: Mood) {
        if let Some(fox) = &mut *lock(&self.fox) {
            fox.show(mood);
        }
    }
}

impl Drop for Computer {
    fn drop(&mut self) {
        self.in_use.store(false, Ordering::Relaxed);
        self.person.let_go();
        fs::remove_dir_all(&self.dir).ok();
    }
}

impl Place for Computer {
    fn screen(&self) -> &Screen {
        &self.screen
    }

    fn input(&self) -> &Mutex<Input> {
        &self.input
    }

    fn windows(&self) -> Result<Vec<Window>, String> {
        lock(&self.windows).list()
    }

    fn focus(&self, id: u64) -> Result<(), String> {
        lock(&self.windows).focus(id)
    }

    fn open(&self, argv: &[String], limit: Duration) -> Result<Option<String>, String> {
        let [program, args @ ..] = argv else {
            return Err("this action needs `argv`".to_owned());
        };
        let path = self.dir.join("program.log");
        let log = File::create(&path).map_err(text)?;
        let before: Vec<u64> = self.windows()?.iter().map(|window| window.id).collect();
        let mut command = Command::new(program);
        command
            .args(args)
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(text)?)
            .stderr(log);
        self.host.show_on(&mut command);
        let mut process =
            Process::start_with_stdio(command).map_err(|why| format!("`{program}`: {why}"))?;
        // It is the person's from here on, and outlives the agent.
        process.release();
        let since = Instant::now();
        let mut ended = None;
        let mut opened = false;
        let mut until = since + limit;
        while Instant::now() < until && !opened {
            self.person.check()?;
            // Read before the windows, so one it opened before it ended counts.
            let status = process.try_wait().map_err(text)?;
            let is_new = |window: &Window| !before.contains(&window.id);
            opened = self.windows()?.iter().any(is_new);
            if let Some(status) = status.filter(|_| ended.is_none()) {
                ended = Some(status);
                let late = if status.success() {
                    OPENS_LATE
                } else {
                    Duration::ZERO
                };
                until = until.min(Instant::now() + late);
            }
            thread::sleep(Duration::from_millis(50));
        }
        if ended.is_none() {
            reap(process);
        }
        if opened {
            return Ok(None);
        }
        let mut said = String::new();
        if let Ok(log) = File::open(&path) {
            log.take(4_000).read_to_string(&mut said).ok();
        }
        let said = match said.trim() {
            "" => String::new(),
            said => format!(". It said: {said}"),
        };
        Ok(Some(match ended {
            Some(status) if status.success() => {
                format!("it ended well without a window of its own, so look at the open ones{said}")
            }
            Some(status) => format!("it failed with {status}{said}"),
            None => format!(
                "it runs, but opened no window in {} s{said}",
                limit.as_secs()
            ),
        }))
    }
}

/// Waits for a process that was let go of to end, in the background, so that nothing is left of it.
pub fn reap(mut process: Process) {
    thread::spawn(move || {
        while matches!(process.try_wait(), Ok(None)) {
            thread::sleep(Duration::from_secs(1));
        }
    });
}

/// Where the computer is once an agent has it.
#[derive(Clone, Default)]
pub struct Hold(Arc<Inner>);

#[derive(Default)]
struct Inner {
    /// Held for a whole call, so an agent's calls take turns.
    turn: Mutex<()>,
    computer: Mutex<Option<Arc<Computer>>>,
    seen: Mutex<Option<Seen>>,
}

impl Hold {
    pub fn computer(&self) -> Option<Arc<Computer>> {
        lock(&self.0.computer).clone()
    }

    /// Gives it back, whatever is still being done with it.
    fn give_back(&self) {
        let Some(computer) = lock(&self.0.computer).take() else {
            return;
        };
        computer.person.let_go();
        if computer.person.has_taken() {
            // Long enough to see that it stopped.
            thread::spawn(move || {
                computer.show(Mood::Stopped);
                thread::sleep(Duration::from_millis(1_200));
            });
        }
    }
}

/// The computer, and the agent that has it.
#[derive(Resource)]
struct Control {
    host: Host,
    held: Option<Held>,
}

struct Held {
    agent: Entity,
    hold: Hold,
    pointed: Pointed,
}

/// Lets agents have the computer `host`.
pub fn add(app: &mut App, host: Host) {
    let options = ToolOptions {
        footprint: Some(Touches::Writes(Scope::Anything)),
    };
    let about = format!("{ABOUT}{}", system::ABOUT);
    app.insert_resource(Control { host, held: None })
        .add_open_tool(COMPUTER_TOOL, &about, options, on_call)
        .add_systems(Update, give_back);
}

fn on_call(
    called: On<ToolCalled<ActArgs>>,
    places: Query<&InReply>,
    names: Query<&Name>,
    mut control: ResMut<Control>,
    wake: Res<Wake>,
    mut decisions: Query<&mut Decision>,
    mut commands: Commands,
) {
    let args = called.args.clone();
    let place = places.get(called.call).ok().map(InReply::at);
    let other = control
        .held
        .as_ref()
        .filter(|held| held.agent != called.agent);
    let taken = other.map(|held| {
        let name = names.get(held.agent).map_or("another agent", Name::as_str);
        format!(
            "{name} is using the computer until its turn ends; do something else, or tell the user"
        )
    });
    let refused = taken.or_else(|| {
        let held = control.held.get_or_insert_with(|| Held {
            agent: called.agent,
            hold: Hold::default(),
            pointed: Pointed::default(),
        });
        held.pointed.refuses(&args, place).map(str::to_owned)
    });
    let host = control.host.clone();
    let hold = control.held.as_ref().map(|held| held.hold.clone());
    let (None, Some(hold)) = (&refused, hold) else {
        if let Ok(mut decision) = decisions.get_mut(called.call) {
            let why = refused.unwrap_or_default();
            decision.decide(Decider::plugin("rig-computer-use"), Outcome::refused(why));
        }
        return;
    };
    let waker = wake.clone();
    let task = async move {
        let taken = move || waker.wake();
        let work = move || act(&hold, &args, &host, taken).map_err(ToolExecutionError::other);
        match blocking(work).await {
            Ok(output) => ToolResult::success(output),
            Err(error) => ToolResult::failed(error),
        }
    };
    let running = Running::answering(IoTaskPool::get(), &wake, task);
    commands.entity(called.call).insert((running, Foreground));
}

/// Carries out one call, taking the computer first if need be.
pub fn act(
    hold: &Hold,
    args: &ActArgs,
    host: &Host,
    taken: impl Fn() + Send + Sync + 'static,
) -> Result<ToolOutput, String> {
    let _turn = lock(&hold.0.turn);
    if args.action == Act::Close {
        hold.give_back();
        return Ok(ToolOutput::text("The user has their computer back."));
    }
    let computer = match hold.computer() {
        Some(computer) => computer,
        None => {
            let computer = Arc::new(Computer::take(host.clone(), taken)?);
            *lock(&hold.0.computer) = Some(computer.clone());
            computer
        }
    };
    computer.person.check()?;
    let looks = args.action == Act::Look;
    computer.show(if looks { Mood::Looking } else { Mood::Acting });
    let done = answer(&*computer, args, &hold.0.seen, "");
    // What went wrong matters less than that they stopped it.
    computer.person.check()?;
    computer.show(Mood::Thinking);
    done
}

/// Gives the computer back when the turn of the agent that has it ends, and ends that turn when
/// the person takes it back.
fn give_back(
    mut control: ResMut<Control>,
    turns: Query<(), With<ActiveTurn>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let Some(held) = &control.held else {
        return;
    };
    let agent = held.agent;
    let taken = held
        .hold
        .computer()
        .is_some_and(|computer| computer.person.has_taken());
    if taken {
        commands.trigger(StopTurn::new(agent));
        let said = "You touched the mouse or keyboard, so the agent stopped and your computer is yours again.";
        notices.write(Notice::warn(agent, said));
    }
    if taken || !turns.contains(agent) {
        held.hold.give_back();
        control.held = None;
    }
}
