//! The shell's process, seen from Rig: starting it, telling it what is new,
//! doing what its page asks, and putting something that works in its place
//! when it does not.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use bevy_ecs::prelude::*;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use rig_harness::harness_protocol::end::FailCode;
use rig_harness::host::pipes::{Stream, Writer};
use rig_harness::prelude::*;
use rig_harness::rig_tools::process::{Group, Process};

use crate::ServoSettings;
use crate::versions::{Candidate, Versions};
use crate::view::{Agents, Told};
use crate::wire::{Action, FromShell, Level, Message, ToShell};

/// What the shell needs of the environment to find the screen, the fonts
/// and the graphics driver. Everything else, keys too, stays here.
const PASSED: [&str; 11] = [
    "DBUS_SESSION_BUS_ADDRESS",
    "DISPLAY",
    "HOME",
    "LANG",
    "PATH",
    "TMPDIR",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "XCURSOR_SIZE",
    "XCURSOR_THEME",
    "XDG_RUNTIME_DIR",
];
/// The starts of the graphics driver's variables.
const PASSED_STARTS: [&str; 6] = ["EGL_", "GALLIUM_", "LC_", "LIBGL_", "LP_", "MESA_"];

/// How long files must be left alone before they are rehearsed.
const SETTLE: Duration = Duration::from_millis(100);
/// How long a rehearsal may take.
const REHEARSAL: Duration = Duration::from_secs(45);
/// More shells ending than this within [`WINDOW`] is given up on.
const ENDS: usize = 4;
const WINDOW: Duration = Duration::from_secs(60);
/// The longest prompt or draft taken from a page.
const TEXT: usize = 1024 * 1024;
/// How many notices wait for a page.
const NOTICES: usize = 20;

/// What the threads tell the app. A shell's news has its number, as an old
/// one may still speak.
enum News {
    Shell(u64, FromShell),
    Ended(u64),
    Rehearsed(Candidate, Verdict),
}

enum Verdict {
    /// The files are those of the version shown.
    Same,
    Passed,
    Failed(String),
}

/// The shell and what it shows.
#[derive(Resource)]
pub(crate) struct Host {
    program: PathBuf,
    versions: Versions,
    shell: Option<Shell>,
    /// How many shells were started.
    started: u64,
    /// Whether the last shell ended before it showed anything.
    unshown: bool,
    /// When shells ended by themselves.
    ends: VecDeque<Instant>,
    /// The version in the window.
    shown: Option<u64>,
    /// The page told what is new.
    page: Option<Page>,
    draft: String,
    notices: VecDeque<Message>,
    /// The watch of the user's files.
    watch: Entity,
    rehearsing: bool,
    /// The files changed since the rehearsal took them.
    changed: bool,
    /// Where the last rehearsal's result is written.
    report: PathBuf,
    news: Receiver<News>,
    sender: Sender<News>,
    wake: Wake,
}

struct Page {
    version: u64,
    told: Told,
    greeted: bool,
    /// It has not taken what it was last sent.
    waiting: bool,
}

struct Shell {
    number: u64,
    writer: Writer,
    group: Group,
    /// Ended as it is dropped. The lock only lets a resource hold it.
    _process: Mutex<Process>,
}

impl Drop for Shell {
    fn drop(&mut self) {
        self.group.kill();
        // Its pipe is gone, so this only ends the writer's thread.
        self.writer.finish();
    }
}

/// Opens the window and keeps it.
pub(crate) fn install(app: &mut App) {
    let settings = app.world().resource::<ServoSettings>().clone();
    let home = RigHome::of(app.world()).root().join("servo");
    let program = settings
        .shell
        .unwrap_or_else(|| home.join("rig-servo-shell"));
    if !program.is_file() {
        app.refuse_run(format!(
            "--servo needs the program {}: build plugins/rig-servo/shell and put it there, or \
             name it with `shell` under [servo] in settings.toml",
            program.display()
        ));
        return;
    }
    let ui = settings.ui.unwrap_or_else(|| home.join("ui"));
    let versions = match Versions::open(&home, ui) {
        Ok(versions) => versions,
        Err(error) => {
            app.refuse_run(format!(
                "--servo cannot keep its interface in {}: {error}",
                home.display()
            ));
            return;
        }
    };
    let watch = app.world_mut().spawn(FileWatch::tree(&versions.ui)).id();
    let (sender, news) = crossbeam_channel::unbounded();
    let wake = app.world_mut().get_resource_or_init::<Wake>().clone();
    let mut host = Host {
        program,
        versions,
        shell: None,
        started: 0,
        unshown: false,
        ends: VecDeque::new(),
        shown: None,
        page: None,
        draft: String::new(),
        notices: VecDeque::new(),
        watch,
        rehearsing: false,
        changed: false,
        report: home.join("last-rehearsal.txt"),
        news,
        sender,
        wake,
    };
    // At once: it can start while Rig reads its session.
    if let Err(error) = host.start() {
        app.refuse_run(format!(
            "--servo cannot start {}: {error}",
            host.program.display()
        ));
        return;
    }
    app.insert_resource(host)
        .add_systems(Update, (rehearse, hear).chain().before(AgentLoop))
        .add_systems(PostUpdate, (note, tell).chain().after(ActivitySystems))
        .add_systems(Last, close.run_if(on_message::<AppExit>));
}

/// The shell's program with only what it needs of the environment.
fn command(program: &Path) -> Command {
    let mut command = Command::new(program);
    command.env_clear();
    for (name, value) in std::env::vars_os() {
        let passed = name.to_str().is_some_and(|name| {
            PASSED.contains(&name) || PASSED_STARTS.iter().any(|start| name.starts_with(start))
        });
        if passed {
            command.env(name, value);
        }
    }
    command
}

impl Host {
    /// Starts a shell on the last version that worked.
    fn start(&mut self) -> std::io::Result<()> {
        self.shell = None;
        self.shown = None;
        self.page = None;
        self.started += 1;
        let number = self.started;
        let mut command = command(&self.program);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut process = Process::start_with_stdio(command)?;
        let pipes = (
            process.take_stdin(),
            process.take_stdout(),
            process.take_stderr(),
        );
        let (Some(stdin), Some(stdout), Some(stderr)) = pipes else {
            return Err(std::io::Error::other("it has no pipes"));
        };
        let (sender, wake) = (self.sender.clone(), self.wake.clone());
        std::thread::Builder::new()
            .name("rig-servo".to_owned())
            .spawn(move || {
                for said in said(stdout) {
                    sender.send(News::Shell(number, said)).ok();
                    wake.wake();
                }
                sender.send(News::Ended(number)).ok();
                wake.wake();
            })?;
        std::thread::Builder::new()
            .name("rig-servo-log".to_owned())
            .spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    eprintln!("{line}");
                }
            })?;
        let writer = Writer::spawn(stdin, std::io::sink(), self.wake.clone(), || false);
        self.shell = Some(Shell {
            number,
            writer,
            group: process.group(),
            _process: Mutex::new(process),
        });
        self.show();
        Ok(())
    }

    fn send(&self, what: &ToShell) {
        if let (Some(shell), Ok(mut line)) = (&self.shell, serde_json::to_vec(what)) {
            line.push(b'\n');
            shell.writer.write(Stream::Out, line);
        }
    }

    /// Has the shell show the last version that worked.
    fn show(&self) {
        let version = self.versions.current();
        self.send(&ToShell::Show {
            version,
            dir: self.versions.dir(version),
        });
    }

    fn listen_to(&mut self, version: u64) {
        self.page = Some(Page {
            version,
            told: Told::default(),
            greeted: false,
            waiting: false,
        });
    }

    fn notice(&mut self, level: Level, text: String) {
        if self.notices.len() == NOTICES {
            self.notices.pop_front();
        }
        self.notices.push_back(Message::Notice { level, text });
    }

    /// `version` does not work: goes back to one that does.
    fn failed(&mut self, version: u64, why: &str, stuck: bool) -> std::io::Result<()> {
        self.versions.reject(version);
        let back = self.versions.current();
        self.notice(
            Level::Error,
            format!("Interface version {version} failed: {why}\nWent back to version {back}."),
        );
        self.write_report(&format!("version {version} failed in the window: {why}\n"));
        if stuck {
            self.start()?;
        } else if self.shown.is_none_or(|shown| shown == version) {
            self.show();
        } else if let Some(shown) = self.shown {
            // The page in the window heard nothing while the other started.
            self.listen_to(shown);
        }
        Ok(())
    }

    fn write_report(&self, text: &str) {
        std::fs::write(&self.report, text).ok();
    }

    /// Tries the user's files, once they are left alone.
    fn rehearse(&mut self) {
        if self.rehearsing {
            self.changed = true;
            return;
        }
        self.rehearsing = true;
        self.changed = false;
        let candidate = self.versions.candidate();
        let program = self.program.clone();
        let (sender, wake) = (self.sender.clone(), self.wake.clone());
        let work = move || {
            std::thread::sleep(SETTLE);
            let verdict = match candidate.copy() {
                Ok(false) => Verdict::Same,
                Ok(true) => rehearsal(&program, &candidate.dir),
                Err(error) => Verdict::Failed(error.to_string()),
            };
            sender.send(News::Rehearsed(candidate, verdict)).ok();
            wake.wake();
        };
        let spawned = std::thread::Builder::new().name("rig-rehearsal".to_owned());
        self.rehearsing = spawned.spawn(work).is_ok();
    }

    fn rehearsed(&mut self, candidate: &Candidate, verdict: Verdict) {
        self.rehearsing = false;
        if self.changed {
            candidate.discard();
            self.rehearse();
            return;
        }
        let why = match verdict {
            Verdict::Same => return,
            Verdict::Passed => match self.versions.promote(candidate) {
                Ok(()) => {
                    self.write_report(&format!("version {} passed\n", candidate.version));
                    self.show();
                    return;
                }
                Err(error) => error.to_string(),
            },
            Verdict::Failed(why) => why,
        };
        candidate.discard();
        self.write_report(&format!("rejected: {why}\n"));
        self.notice(
            Level::Error,
            format!("Your interface did not pass its rehearsal, so this one stays: {why}"),
        );
    }
}

/// The lines a shell says, until it ends.
fn said(stdout: impl Read) -> impl Iterator<Item = FromShell> {
    let lines = BufReader::new(stdout).lines().map_while(Result::ok);
    lines.filter_map(|line| serde_json::from_str(&line).ok())
}

/// Rehearses the interface in `dir` in a shell of its own.
fn rehearsal(program: &Path, dir: &Path) -> Verdict {
    let mut command = command(program);
    command
        .arg("--rehearse")
        .arg(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut process = match Process::start_with_stdio(command) {
        Ok(process) => process,
        Err(error) => return Verdict::Failed(format!("the rehearsal did not start: {error}")),
    };
    let stdout = process.take_stdout();
    let (sender, result) = crossbeam_channel::bounded(1);
    let reader = std::thread::spawn(move || {
        let said = stdout
            .into_iter()
            .flat_map(said)
            .find_map(|said| match said {
                FromShell::Rehearsed { why } => Some(why),
                _ => None,
            });
        if let Some(why) = said {
            sender.send(why).ok();
        }
    });
    let result = result.recv_timeout(REHEARSAL);
    // Dropping it kills it, which ends the reader.
    drop(process);
    reader.join().ok();
    match result {
        Ok(None) => Verdict::Passed,
        Ok(Some(why)) => Verdict::Failed(why),
        Err(RecvTimeoutError::Timeout) => {
            Verdict::Failed("It never finished, so a script may not end".to_owned())
        }
        Err(RecvTimeoutError::Disconnected) => Verdict::Failed("Servo crashed on it".to_owned()),
    }
}

/// Rehearses the user's files at the start and whenever they change.
fn rehearse(mut changes: MessageReader<FileChanges>, mut host: ResMut<Host>) {
    let watch = host.watch;
    let changed = changes
        .read()
        .filter(|change| change.watch == watch)
        .any(|change| {
            matches!(
                change.event,
                WatchEvent::Snapshot(_) | WatchEvent::Changed(_)
            )
        });
    if changed {
        host.rehearse();
    }
}

/// Takes the shell's news.
fn hear(mut host: ResMut<Host>, agents: Agents, mut commands: Commands, mut failed: Local<bool>) {
    let host = &mut *host;
    while let Ok(news) = host.news.try_recv() {
        let done = match news {
            News::Rehearsed(candidate, verdict) => {
                host.rehearsed(&candidate, verdict);
                Ok(())
            }
            News::Shell(number, said) if host.is_current(number) => {
                host.heard(said, &agents, &mut commands)
            }
            News::Ended(number) if host.is_current(number) => host.ended(),
            _ => Ok(()),
        };
        if let Err(error) = done
            && !*failed
        {
            *failed = true;
            eprintln!("rig: the Servo window is gone: {error}. The session is saved.");
            commands.trigger(Exit(ExitReason::Failed(FailCode::FAILURE)));
        }
    }
}

impl Host {
    fn is_current(&self, number: u64) -> bool {
        self.shell.as_ref().is_some_and(|it| it.number == number)
    }

    fn heard(
        &mut self,
        said: FromShell,
        agents: &Agents,
        commands: &mut Commands,
    ) -> std::io::Result<()> {
        match said {
            FromShell::Ready { version } => self.listen_to(version),
            FromShell::Took { version } => {
                if let Some(page) = self.page.as_mut().filter(|page| page.version == version) {
                    page.waiting = false;
                }
            }
            FromShell::Shown { version } => {
                self.shown = Some(version);
                self.unshown = false;
            }
            FromShell::Failed {
                version,
                why,
                stuck,
            } => return self.failed(version, &why, stuck),
            FromShell::Fault { version, why } => {
                self.write_report(&format!("version {version} reported an error: {why}\n"));
                self.notice(
                    Level::Warn,
                    format!("The interface reported an error: {why}"),
                );
            }
            FromShell::Page { version, action } if self.shown == Some(version) => {
                match serde_json::from_value(action) {
                    Ok(action) => self.act(action, agents, commands),
                    Err(error) => {
                        let why =
                            format!("The interface asked for something Rig does not do: {error}");
                        self.notice(Level::Warn, why);
                    }
                }
            }
            FromShell::Closed => commands.trigger(Exit(ExitReason::Quit)),
            FromShell::Page { .. } | FromShell::Rehearsed { .. } => {}
        }
        Ok(())
    }

    /// Does what the page asks, if it may.
    fn act(&mut self, action: Action, agents: &Agents, commands: &mut Commands) {
        let id = match &action {
            Action::Prompt { agent, .. } | Action::Show { agent } | Action::Stop { agent } => agent,
            Action::Draft { text } => {
                if text.len() <= TEXT {
                    self.draft.clone_from(text);
                }
                return;
            }
        };
        let Some(agent) = agents.find(id) else {
            self.notice(Level::Warn, "That agent is gone.".to_owned());
            return;
        };
        match action {
            Action::Prompt { text, .. } if text.len() > TEXT => {
                self.notice(Level::Error, "That message is too long.".to_owned());
            }
            // Never a command: a page may not log in, approve or quit.
            Action::Prompt { text, .. } => {
                commands.trigger(Deliver::new(agent, text, DeliveryMode::Steer).literal());
            }
            Action::Show { .. } => commands.insert_resource(ShownAgent(Some(agent))),
            Action::Stop { .. } => commands.trigger(StopTurn::new(agent)),
            Action::Draft { .. } => {}
        }
    }

    /// The shell ended by itself: starts another, unless that keeps
    /// happening.
    fn ended(&mut self) -> std::io::Result<()> {
        let now = Instant::now();
        self.ends.push_back(now);
        while self.ends.front().is_some_and(|end| now - *end > WINDOW) {
            self.ends.pop_front();
        }
        if self.ends.len() > ENDS {
            return Err(std::io::Error::other(format!(
                "it ended {} times within a minute",
                self.ends.len()
            )));
        }
        // Once may be chance. Twice, the version may be why.
        if self.shown.is_none() && std::mem::replace(&mut self.unshown, true) {
            self.versions.reject(self.versions.current());
        }
        self.notice(
            Level::Warn,
            "The window crashed and was opened again.".to_owned(),
        );
        self.start()
    }
}

/// Keeps what Rig says for the page.
fn note(
    mut notices: MessageReader<Notice>,
    mut recalled: MessageReader<Recalled>,
    mut host: ResMut<Host>,
) {
    for notice in notices.read() {
        let level = match notice.level {
            NoticeLevel::Info => Level::Info,
            NoticeLevel::Warn => Level::Warn,
            NoticeLevel::Error => Level::Error,
        };
        host.notice(level, notice.text.clone());
    }
    for message in recalled.read() {
        host.notice(Level::Warn, format!("Not sent: {}", message.text));
    }
}

/// Tells the page what is new, once it took what it was told before.
fn tell(mut host: ResMut<Host>, agents: Agents, restored: Option<Res<SessionRestored>>) {
    let host = &mut *host;
    let Some(page) = host.page.as_mut().filter(|page| !page.waiting) else {
        return;
    };
    if restored.is_none() {
        return;
    }
    let mut messages = Vec::new();
    if !page.greeted {
        page.greeted = true;
        messages.push(Message::Hello {
            draft: host.draft.clone(),
        });
    }
    agents.news(&mut page.told, &mut messages);
    messages.extend(host.notices.drain(..));
    if messages.is_empty() {
        return;
    }
    if let Ok(messages) = serde_json::to_string(&messages) {
        page.waiting = true;
        let version = page.version;
        host.send(&ToShell::Page { version, messages });
    }
}

/// Closes the window with Rig.
fn close(mut host: ResMut<Host>) {
    host.shell = None;
}

#[cfg(test)]
mod tests;
