//! `computer`: the person's own computer, as they sit before it.
//!
//! One agent has it at a time, from its first call to the end of its turn, and only until the
//! person touches the mouse or keyboard.

use std::fs::{self, File, TryLockError};
use std::path::PathBuf;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use rig_harness::prelude::*;
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::rig_tools::process::Process;

use crate::act::{Act, ActArgs};
use crate::call::{self, Hold};
use crate::desk::{Desk, Place};
use crate::fox::Mood;
use crate::person::Person;
use crate::screen::{Screen, first, folder, follow, lock, make, text};
use crate::system::{self, Ear, Host, Sign, TOLD_APART};

/// The tool's name.
pub const COMPUTER_TOOL: &str = "computer";

const ABOUT: &str = "The user's own computer: their screen, mouse, keyboard, windows, programs and sign-ins, as \
    they sit before it. Use it when they want something done there or shown to them; for what does not need \
    theirs, use a virtual desktop, a terminal or files, and leave them their screen. You act in their name: \
    unless they already told you to, ask in the conversation before anything that reaches others or cannot be \
    undone, such as sending, posting, deleting, buying, merging or signing in. Except for `close`, actions return a \
    picture of the screen once it settled, and the windows on all workspaces; `focus` goes to one. Look before \
    you type: keys go to the window in front, and the focus may follow the mouse. A click, drag, move or scroll is \
    based on the last picture, so only one of them fits in a reply; keys and text may go together, and `steps` \
    runs up to ten acts whose places you can already tell. When they touch the mouse or keyboard your turn ends. You \
    have it until your turn ends. `close` only releases control. It never shuts down a virtual desktop. \
    One agent has it at a time. The small fox in the corner is yours, not something on their screen.";

/// How often a picture is taken at most: this screen is large, and often moves somewhere.
const FRAME: Duration = Duration::from_millis(80);

/// The person's computer in an agent's hands. Dropped, it is theirs again.
pub struct Computer {
    desk: Desk,
    pub person: Arc<Person>,
    fox: Mutex<Option<Sign>>,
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
        let shared = Arc::downgrade(&screen);
        thread::Builder::new()
            .name("computer-screen".to_owned())
            .spawn(move || follow(&shared, eye, FRAME, || {}))
            .map_err(text)?;
        Ok(Self {
            desk: Desk::new(host, dir, screen, Some(person.clone()))?,
            person,
            fox: Mutex::new(fox),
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
        self.person.let_go();
        fs::remove_dir_all(&self.desk.dir).ok();
    }
}

impl Place for Computer {
    fn tool_name(&self) -> &'static str {
        COMPUTER_TOOL
    }

    fn desk(&self) -> &Desk {
        &self.desk
    }

    fn start(
        &self,
        argv: &[String],
        log: PathBuf,
    ) -> Result<Box<dyn FnMut() -> Result<Option<Result<(), String>>, String>>, String> {
        let [program, args @ ..] = argv else {
            return Err("this action needs `argv`".to_owned());
        };
        let log = File::create(log).map_err(text)?;
        let mut command = Command::new(program);
        command
            .args(args)
            .stdin(Stdio::null())
            .stdout(log.try_clone().map_err(text)?)
            .stderr(log);
        self.desk.host.show_on(&mut command);
        let process =
            Process::start_with_stdio(command).map_err(|why| format!("`{program}`: {why}"))?;
        let ended = release(process);
        let person = self.person.clone();
        Ok(Box::new(move || {
            person.check()?;
            let status = ended.try_recv().ok();
            Ok(status.map(|status| {
                if status.success() {
                    Ok(())
                } else {
                    Err(status.to_string())
                }
            }))
        }))
    }
}

/// Lets go of a process, which is the person's from here on and outlives the agent; how it ends.
pub fn release(mut process: Process) -> Receiver<ExitStatus> {
    process.release();
    let (tell, ended) = channel();
    // Waited for, so that nothing is left of it.
    thread::spawn(move || {
        loop {
            match process.wait_for(Duration::MAX) {
                Ok(None) => {}
                Ok(Some(status)) => return tell.send(status).ok(),
                Err(_) => return None,
            }
        }
    });
    ended
}

impl Hold<Computer> {
    /// Gives it back, whatever is still being done with it.
    fn give_back(&self) {
        let Some(computer) = self.replace(None) else {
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
    held: Option<(Entity, Hold<Computer>)>,
}

/// Lets agents have the computer `host`.
pub fn add(app: &mut App, host: Host) {
    let about = format!("{ABOUT}{}", system::ABOUT);
    app.insert_resource(Control { host, held: None })
        .add_open_tool(COMPUTER_TOOL, &about, call::options(), on_call)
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
    let host = control.host.clone();
    let (agent, hold) = control
        .held
        .get_or_insert_with(|| (called.agent, Hold::default()));
    let refused = if *agent == called.agent {
        let at = places.get(called.call).ok().map(InReply::at);
        hold.refuses(&called.args, at)
    } else {
        let name = names.get(*agent).map_or("another agent", Name::as_str);
        Some(format!(
            "{name} is using the computer until its turn ends; do something else, or tell the user"
        ))
    };
    if let Some(why) = refused {
        return call::refuse(&mut decisions, called.call, why);
    }
    let (hold, args, waker) = (hold.clone(), called.args.clone(), wake.clone());
    let work = move || act(&hold, &args, &host, move || waker.wake());
    call::run(&mut commands, called.call, &wake, work);
}

/// Carries out one call, taking the computer first if need be.
pub fn act(
    hold: &Hold<Computer>,
    args: &ActArgs,
    host: &Host,
    taken: impl Fn() + Send + Sync + 'static,
) -> Result<ToolOutput, String> {
    let _turn = hold.turn();
    if args.action == Act::Close {
        hold.give_back();
        return Ok(ToolOutput::text(
            "computer: released control of the user's computer. Virtual desktops are unaffected.",
        ));
    }
    let computer = match hold.place() {
        Some(computer) => computer,
        None => {
            let computer = Arc::new(Computer::take(host.clone(), taken)?);
            hold.replace(Some(computer.clone()));
            computer
        }
    };
    computer.person.check()?;
    let looks = args.action == Act::Look;
    computer.show(if looks { Mood::Looking } else { Mood::Acting });
    let done = hold.answer(&computer, args, "");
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
    let Some((agent, hold)) = &control.held else {
        return;
    };
    let agent = *agent;
    let taken = hold
        .place()
        .is_some_and(|computer| computer.person.has_taken());
    if taken {
        commands.trigger(StopTurn::new(agent));
        let said = "You touched the mouse or keyboard, so the agent stopped and your computer is yours again.";
        notices.write(Notice::warn(agent, said));
    }
    if taken || !turns.contains(agent) {
        hold.give_back();
        control.held = None;
    }
}
