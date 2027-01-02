//! `computer`: the person's own computer, as they sit before it.
//!
//! One agent has it at a time, from its first call to the end of its turn, and only until the
//! person touches the mouse or keyboard.

use std::fs::{self, File, TryLockError};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rig_harness::prelude::*;
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::rig_tools::process::Process;

use crate::act::{Act, ActArgs};
use crate::call::{self, Hold};
use crate::desk::{Desk, FRAME, Place};
use crate::face::{Face, Fox, Worn};
use crate::fox::Mood;
use crate::person::Person;
use crate::screen::{Screen, first, folder, follow, lock, make, text};
use crate::system::{self, Ear, Host, Sign, TOLD_APART};

/// The tool's name.
pub const COMPUTER_TOOL: &str = "computer";
const STOPPED: &str = "the turn was stopped before it had the computer";

const ABOUT: &str = "The user's own computer: their screen, mouse, keyboard, windows, programs and sign-ins, as \
    they sit before it. Use it when they want something done there or shown to them; for what does not need \
    theirs, use a virtual desktop, a terminal or files, and leave them their screen. You act in their name: \
    do what they asked for without asking again. Except for `close`, actions return a \
    picture of the screen once it settled, and the windows on all workspaces; `focus` goes to one. Look before \
    you type: keys go to the window in front, and the focus may follow the mouse. A click, drag, move or scroll is \
    based on the last picture, so only one of them fits in a reply; keys and text may go together, and `steps` \
    runs up to ten acts whose places you can already tell. When they touch the mouse or keyboard your turn ends. You \
    have it until your turn ends. `close` only releases control. It never shuts down a virtual desktop. \
    One agent has it at a time. The small fox in the corner is yours, not something on their screen.";

/// How long she shows that the person has their computer back.
const STAYS: Duration = Duration::from_secs(3);
/// How often an agent took the computer in this process.
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// The fox that shows an agent has the computer.
enum Shows {
    /// Agent 33's, who is there anyway.
    Hers(Worn),
    /// One of its own, where Rig draws no windows. Without one, all else still works.
    Own(Mutex<(Option<Sign>, u32)>),
    /// The companion's, while there is one, or else one of its own.
    Elsewhere(Elsewhere),
}

/// What of this process's own fox is there, and what the companion is told.
struct Elsewhere {
    line: std::os::unix::net::UnixStream,
    own: Arc<Mutex<Spare>>,
    host: Host,
    dir: PathBuf,
}

/// Its own fox, and its mood. `over` once the computer was given back.
struct Spare {
    sign: Option<Sign>,
    /// On which screen.
    on: u32,
    mood: Mood,
    over: bool,
}

impl Elsewhere {
    /// Asks the node of this machine whether a companion shows it. None without a node.
    fn ask(host: &Host, dir: &Path, on: u32) -> Option<Self> {
        use std::io::{BufRead, BufReader, Write};
        let home = rig_harness::harness_protocol::Home::from_env();
        let mut line = std::os::unix::net::UnixStream::connect(home.node_socket()).ok()?;
        line.write_all(b"{\"computer\":true}\n").ok()?;
        let mut told = BufReader::new(line.try_clone().ok()?).lines();
        let own = Arc::new(Mutex::new(Spare {
            sign: None,
            on,
            mood: Mood::Looking,
            over: false,
        }));
        let (theirs, folder) = (host.clone(), dir.to_owned());
        let appears = move |own: &Mutex<Spare>| {
            let mut own = lock(own);
            if own.over || own.sign.is_some() {
                return;
            }
            bevy_log::info!("computer: the fox of this session is there");
            own.sign = theirs.sign(&folder, own.on).ok();
            let mood = own.mood;
            if let Some(sign) = &mut own.sign {
                sign.show(mood);
            }
        };
        let shown = |said: &str| said.contains("true");
        if !told.next()?.ok().is_some_and(|said| shown(&said)) {
            appears(&own);
        }
        let (mine, mut answers) = (own.clone(), line.try_clone().ok()?);
        thread::spawn(move || {
            for said in told.map_while(Result::ok) {
                match shown(&said) {
                    true => {
                        if lock(&mine).sign.take().is_some() {
                            bevy_log::info!("computer: the fox of this session is gone");
                        }
                        answers.write_all(b"\"bare\"\n").ok();
                    }
                    false => appears(&mine),
                }
            }
            // The node is gone, and nobody knows what the companion shows.
            appears(&mine);
        });
        Some(Self {
            line,
            own,
            host: host.clone(),
            dir: dir.to_owned(),
        })
    }

    fn show(&self, mood: Mood, on: u32) {
        use std::io::Write;
        let mut own = lock(&self.own);
        own.mood = mood;
        if std::mem::replace(&mut own.on, on) != on && own.sign.take().is_some() {
            own.sign = self.host.sign(&self.dir, on).ok();
        }
        match &mut own.sign {
            Some(sign) => sign.show(mood),
            None => {
                let mood = format!("\"{mood:?}\"\n").to_lowercase();
                (&self.line).write_all(mood.as_bytes()).ok();
            }
        }
    }
}

impl Drop for Elsewhere {
    fn drop(&mut self) {
        let mut own = lock(&self.own);
        own.over = true;
        if own.sign.take().is_some() {
            bevy_log::info!("computer: the fox of this session is gone");
        }
        self.line.shutdown(std::net::Shutdown::Both).ok();
    }
}

/// The person's computer in an agent's hands. Dropped, it is theirs again.
pub struct Computer {
    desk: Desk,
    pub person: Arc<Person>,
    fox: Shows,
    _ear: Ear,
    /// Held against every other Rig.
    only: Mutex<Option<ComputerLock>>,
}

impl Computer {
    /// Takes the computer `host`, shown by agent 33's `fox` if there is one. Gives up once `stopped`
    /// holds. `taken` is called when the person takes it back.
    pub fn take(
        host: Host,
        fox: Option<Fox>,
        stopped: &dyn Fn() -> bool,
        taken: impl Fn() + Send + Sync + 'static,
    ) -> Result<Self, String> {
        host.allowed()?;
        // First of all: the line the person finishes to the fox is no touch, and holds the lock.
        let hers = fox.map(|fox| fox.take(stopped)).transpose()?;
        let dir = folder("computer");
        let only = lock_out(&host.shared(&dir))?
            .ok_or("an agent or the user in another Rig is using the computer")?;
        make(&dir)?;
        let made = Self::start(host, hers, taken, dir.clone(), only);
        made.inspect_err(|_| {
            fs::remove_dir_all(&dir).ok();
        })
    }

    fn start(
        host: Host,
        hers: Option<Worn>,
        taken: impl Fn() + Send + Sync + 'static,
        dir: PathBuf,
        only: ComputerLock,
    ) -> Result<Self, String> {
        let person = Arc::new(Person::new(TOLD_APART, taken));
        let ear = host.ear(person.clone())?;
        person.greet(Duration::from_secs(5))?;
        TAKEN.fetch_add(1, Ordering::Relaxed);
        // It begins where the person is: at the window in front.
        let (mut windows, mut on) = (host.windows()?, 0);
        if windows.monitors()?.len() > 1 {
            let all = windows.list()?;
            let front = all.iter().find(|window| window.focused);
            on = front
                .and_then(|window| window.on.first().copied())
                .unwrap_or(0);
        }
        if on == 0 {
            on = windows.monitors()?.first().map_or(0, |it| it.id);
        }
        let fox = match hers {
            Some(hers) => Shows::Hers(hers),
            None => match Elsewhere::ask(&host, &dir, on) {
                Some(it) => Shows::Elsewhere(it),
                None => Shows::Own(Mutex::new((host.sign(&dir, on).ok(), on))),
            },
        };
        let mut eye = host.eye(&dir, on)?;
        let (shown, size) = first(&mut eye)?;
        let screen = Arc::new(Screen::default());
        screen.turn_to(on, shown, size);
        let shared = Arc::downgrade(&screen);
        thread::Builder::new()
            .name("computer-screen".to_owned())
            .spawn(move || follow(&shared, eye, FRAME, || {}))
            .map_err(text)?;
        Ok(Self {
            desk: Desk::new(host, dir, screen, Some(person.clone()))?.moves(on),
            person,
            fox,
            _ear: ear,
            only: Mutex::new(Some(only)),
        })
    }

    /// The screen in use.
    fn on(&self) -> u32 {
        self.desk.screen.picture().map_or(0, |picture| picture.on)
    }

    fn show(&self, mood: Mood) {
        match &self.fox {
            Shows::Hers(fox) => fox.show(mood),
            Shows::Elsewhere(it) => it.show(mood, self.on()),
            Shows::Own(fox) => {
                let (fox, on) = &mut *lock(fox);
                if std::mem::replace(on, self.on()) != *on {
                    drop(fox.take());
                    *fox = self.desk.host.sign(&self.desk.dir, *on).ok();
                }
                if let Some(fox) = fox {
                    fox.show(mood);
                }
            }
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

/// Exclusive access until the owner gives back the computer.
pub(crate) struct ComputerLock(File);

impl Drop for ComputerLock {
    fn drop(&mut self) {
        // A concurrent fork can keep a duplicate open until exec.
        self.0.unlock().ok();
    }
}

/// Locks every other Rig out of the computer, by a file in `shared`. None if one has it.
pub(crate) fn lock_out(shared: &Path) -> Result<Option<ComputerLock>, String> {
    let only = File::create(shared.join("rig-computer.lock")).map_err(text)?;
    match only.try_lock() {
        Ok(()) => Ok(Some(ComputerLock(only))),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(why)) => Err(why.to_string()),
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

/// Gives a computer back, whatever is still being done with it.
fn give_up(computer: Option<Arc<Computer>>) {
    let Some(computer) = computer else {
        return;
    };
    computer.person.let_go();
    if computer.person.has_taken() {
        // The person may write to the fox at once, or another agent have it.
        lock(&computer.only).take();
        // Long enough to see that it stopped, unless the next agent's fox comes.
        let now = TAKEN.load(Ordering::Relaxed);
        thread::spawn(move || {
            computer.show(Mood::Stopped);
            let begun = Instant::now();
            while begun.elapsed() < STAYS && TAKEN.load(Ordering::Relaxed) == now {
                thread::sleep(FRAME);
            }
        });
    }
}

/// The computer, and the agent that has it.
#[derive(Resource)]
pub struct Control {
    host: Host,
    held: Option<(Entity, Hold<Computer>)>,
}

impl Control {
    /// The agent that has the computer.
    pub fn holder(&self) -> Option<Entity> {
        self.held.as_ref().map(|(agent, _)| *agent)
    }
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
    face: Option<Res<Face>>,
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
    let fox = face.and_then(|face| face.fox());
    let work = move || act(&hold, &args, &host, fox, move || waker.wake());
    call::run(&mut commands, called.call, &wake, work);
}

/// Carries out one call, taking the computer first if need be.
pub fn act(
    hold: &Hold<Computer>,
    args: &ActArgs,
    host: &Host,
    fox: Option<Fox>,
    taken: impl Fn() + Send + Sync + 'static,
) -> Result<ToolOutput, String> {
    let _turn = hold.turn();
    if args.action == Act::Close {
        give_up(hold.replace(None));
        return Ok(ToolOutput::text(
            "computer: released control of the user's computer. Virtual desktops are unaffected.",
        ));
    }
    let computer = match hold.place() {
        Some(computer) => computer,
        None => {
            let stopped = || hold.has_ended();
            let computer = Arc::new(Computer::take(host.clone(), fox, &stopped, taken)?);
            if !hold.install(computer.clone()) {
                return Err(STOPPED.to_owned());
            }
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
        give_up(hold.end());
        control.held = None;
    }
}

#[cfg(test)]
mod tests;
