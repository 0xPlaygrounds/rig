//! Wakes an idle agent when something it waits on happens.
//!
//! An agent that directs other processes (workers in panes, reviewers, a
//! build) ends its turn and then hears nothing until the user types. With
//! the `watch` tool it says what it waits on, each a fact of a file
//! ([`Kind`]). Every few seconds the plugin looks. A watch whose fact holds
//! fires once: the agent gets a message that names it, which starts a turn
//! if it is idle. An agent in a turn is looked at once the turn is over.
//! While the agent has not said it is done, a message also comes every
//! `every_minutes` with nothing fired, for a worker that hangs. `done` in a
//! call, `/watch off` or the cap on wakes ends it; `/watch` lists what is
//! watched. [`Watching`] is saved with the session.
//!
//! What no file tells, such as a CI run, a deploy or a server, a
//! [`check`](Kind::Check) asks with a command ([`Checking`]).
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_plugins::watch::WatchPlugin;
//!
//! let mut app = App::new();
//! app.add_plugins(WatchPlugin);
//! ```

use std::fmt;
use std::fs;
use std::io::Read;
use std::time::{SystemTime, UNIX_EPOCH};

use rig_harness::clock::ClockPlugin;
use rig_harness::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;

mod check;
#[cfg(test)]
mod tests;

pub use check::{Check, Checking};

/// How often the facts are looked at.
const LOOK: Duration = Duration::from_secs(5);
/// How much of a file `has` and `lacks` read.
const READ_MAX: u64 = 4096;
/// The wakes one arming may make before it ends by itself.
const WAKES_MAX: u32 = 60;
/// The minutes between wakes with nothing fired, when a call names none.
const EVERY_MINUTES: u32 = 10;

/// The tool and the command.
const NAME: &str = "watch";

const HELP: &str = "What the agent waits on: /watch lists it, /watch off ends it";

const DESCRIPTION: &str = "Wait for something without the user: end your turn after arming, and \
    a message wakes you when it happens. Use it whenever you would otherwise end a turn waiting \
    or poll in a loop.\n\
    Facts of files: `exists` (a worker's report), `gone`, `has`/`lacks` (TEXT in its first \
    4 KiB). Each fires once. While one is watched and none fires you are also woken every \
    `every_minutes` (default 10).\n\
    `check`, for anything a command can ask (CI, a deploy, a server, a remote job): the command \
    runs with `shell` about every 45 s, at most 30 s each, and the first line it prints is read. \
    A line in `until` ends the wait. A line in `while` means still waiting. Give `while` whenever \
    there are named states; if you do not know them, run the command once first. Any other line, \
    printed twice in a row, wakes you once and the wait goes on, so an end you did not foresee is \
    not missed. Without `while`, any other line means still waiting. For a changing value, such \
    as a count or a version, print a word first and the value on the next line. The wake holds \
    all the output.\n\
    A check that exits nonzero, times out or prints nothing is broken, not waiting: you are told \
    after 5 minutes. So let errors fail: no `|| true`, no `2>/dev/null`. When failing or printing \
    nothing is a normal answer, print a word for just that case, such as `down` when curl exits 7.\n\
    Example: {\"label\": \"CI run 7\", \"kind\": \"check\", \"check\": \"gh run view 7 --json \
    status,conclusion -q '.status, .conclusion'\", \"until\": [\"completed\"], \"while\": \
    [\"queued\", \"in_progress\", \"waiting\", \"requested\", \"pending\"]}\n\
    Waits have no time limit and outlast a restart. `end` ends those with the labels given; \
    `done: true` ends all, and you MUST call that when the whole task is finished or needs the \
    user. Not for your own tool calls: one that continues in the background reports by itself.";

/// The `watch` tool, `/watch`, and the wakes.
#[derive(Default)]
pub struct WatchPlugin;

impl Plugin for WatchPlugin {
    fn build(&self, app: &mut App) {
        // Arming reads no file, and the looks come later, so the call waits
        // for no other, such as a build left running in the background.
        let options = ToolOptions {
            footprint: Some(Touches::Reads(Scope::Paths(Vec::new()))),
        };
        // The wall clock the looks are timed by, which the agent has already.
        app.ensure_plugin(ClockPlugin);
        app.world_mut()
            .spawn((Name::new("watch timer"), WatchTimer));
        app.register_required_components::<Agent, Watching>()
            .register_required_components::<Agent, Checking>()
            .add_command(NAME, HELP, command)
            .add_open_tool(NAME, DESCRIPTION, options, on_watch)
            .add_observer(look)
            .add_observer(check::start)
            .add_observer(check::ended)
            .add_observer(check::stopped)
            .add_systems(PostUpdate, (arm, check::stop_ended));
    }
}

/// What an agent waits on, saved with it.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Saved, Default, Clone, Debug)]
pub struct Watching {
    /// Whether the agent is woken at all: from its first watch until `done`.
    pub active: bool,
    /// What has not fired yet.
    pub watches: Vec<Watch>,
    /// The minutes between wakes with nothing fired.
    pub every_minutes: u32,
    /// When the agent was last woken or armed, in seconds since the epoch.
    pub last: u64,
    /// The wakes left before the arming ends by itself.
    pub wakes_left: u32,
}

/// What a [`Watch`] waits for.
#[derive(Reflect, Deserialize, JsonSchema, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[reflect(Default, Clone, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// The file or folder is there.
    #[default]
    Exists,
    /// It is not.
    Gone,
    /// The file's first 4 KiB hold the text.
    Has,
    /// They do not; a file that is not there lacks every text.
    Lacks,
    /// The first line a command prints is one of those that end the wait.
    Check,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Exists => "exists",
            Self::Gone => "gone",
            Self::Has => "has",
            Self::Lacks => "lacks",
            Self::Check => "check",
        })
    }
}

/// One fact waited for, and one watch of a `watch` call.
#[derive(Reflect, Deserialize, JsonSchema, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Default, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Watch {
    /// A few words you will recognise it by, such as `task 7c report`.
    pub label: String,
    /// `exists`, `gone`, `has`, `lacks` or `check`.
    pub kind: Kind,
    /// For a file's fact: the file or folder, by its whole path.
    #[serde(default)]
    pub path: String,
    /// For `has` and `lacks`: the text looked for in the file's first 4 KiB.
    #[serde(default)]
    pub text: String,
    /// For `check`: the command, run with `shell`.
    #[serde(default)]
    pub check: String,
    /// For `check`: the first lines that end the wait, each whole.
    #[serde(default)]
    pub until: Vec<String>,
    /// For `check`: the first lines that mean still waiting, each whole.
    #[serde(default, rename = "while")]
    pub pending: Vec<String>,
}

impl fmt::Display for Watch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} {}", self.label, self.kind, self.path)?;
        if self.text.is_empty() {
            Ok(())
        } else {
            write!(f, " {:?}", self.text)
        }
    }
}

impl Watch {
    /// Whether the fact holds now.
    fn holds(&self) -> bool {
        let has = || {
            let mut start = Vec::new();
            let file = fs::File::open(&self.path).ok()?;
            file.take(READ_MAX).read_to_end(&mut start).ok()?;
            Some(String::from_utf8_lossy(&start).contains(&self.text))
        };
        match self.kind {
            Kind::Exists => fs::symlink_metadata(&self.path).is_ok(),
            Kind::Gone => fs::symlink_metadata(&self.path).is_err(),
            Kind::Has => has() == Some(true),
            Kind::Lacks => has() != Some(true),
            Kind::Check => false,
        }
    }

    /// Why the watch cannot be taken, if it cannot.
    fn refused(&self) -> Option<String> {
        let checked = !self.check.is_empty() || !self.until.is_empty() || !self.pending.is_empty();
        if self.kind == Kind::Check {
            if self.check.trim().is_empty() || !self.path.is_empty() || !self.text.is_empty() {
                return Some("`check` needs a command in `check`, and no path or text.".to_owned());
            }
            let silent = self.until.is_empty() && self.pending.is_empty();
            return silent.then(|| "`check` needs lines in `until`, `while` or both.".to_owned());
        }
        if checked {
            return Some(format!("`{}` takes a path, not a command.", self.kind));
        }
        if !self.path.starts_with('/') {
            return Some(format!("`{}`: give the whole path.", self.path));
        }
        let texted = matches!(self.kind, Kind::Has | Kind::Lacks);
        (texted && self.text.is_empty()).then(|| format!("`{}` needs a text.", self.kind))
    }
}

/// The entity whose [`WakeAt`] is the next look.
#[derive(Component)]
struct WatchTimer;

/// Now, in seconds since the epoch.
fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0, |now| now.as_secs())
}

/// The arguments of a `watch` call.
#[derive(Deserialize, JsonSchema, Default)]
#[serde(deny_unknown_fields)]
struct Args {
    /// Watches to add.
    #[serde(default)]
    add: Vec<Watch>,
    /// Minutes between wakes while nothing fires; kept from the last call if not given.
    #[serde(default)]
    every_minutes: Option<u32>,
    /// The labels of the watches to end; the others go on.
    #[serde(default)]
    end: Vec<String>,
    /// End all watching: the task is finished, or waits on the user.
    #[serde(default)]
    done: bool,
}

/// Does what a call asks on the agent's waits, at the time `at`, and
/// says what the tool answers. A call with a watch that cannot be taken
/// (`Err`, with why) changes nothing.
fn apply(
    watching: &mut Watching,
    checking: &mut Checking,
    args: Args,
    at: u64,
) -> Result<String, String> {
    if args.done {
        *watching = Watching::default();
        checking.checks.clear();
        return Ok("Watching ended: you are not woken again.".to_owned());
    }
    if let Some(why) = args.add.iter().find_map(Watch::refused) {
        return Err(why);
    }
    let known = |label: &String| {
        let watched = watching.watches.iter().any(|watch| watch.label == *label);
        watched || checking.checks.iter().any(|check| check.label == *label)
    };
    if let Some(unknown) = args.end.iter().find(|label| !known(label)) {
        return Err(format!("Nothing watched is labelled {unknown:?}."));
    }
    watching
        .watches
        .retain(|watch| !args.end.contains(&watch.label));
    checking
        .checks
        .retain(|check| !args.end.contains(&check.label));
    let (checks, files): (Vec<_>, Vec<_>) = args
        .add
        .into_iter()
        .partition(|watch| watch.kind == Kind::Check);
    let checked = !checks.is_empty() || !checking.checks.is_empty();
    checks.into_iter().for_each(|check| checking.add(check));
    // A check says itself when it hangs, so checks alone bring no wakes
    // every few minutes.
    if files.is_empty() && watching.watches.is_empty() && (checked || !args.end.is_empty()) {
        *watching = Watching::default();
        return Ok(match checking.checks.len() {
            0 => "Nothing is watched any more.".to_owned(),
            checks => format!(
                "Waiting on {checks} check(s); woken when one ends, prints an unlisted line or \
                 is broken. End your turn now."
            ),
        });
    }
    watching.watches.extend(files);
    if let Some(every) = args.every_minutes {
        watching.every_minutes = every.max(1);
    } else if watching.every_minutes == 0 {
        watching.every_minutes = EVERY_MINUTES;
    }
    if !watching.active {
        watching.wakes_left = WAKES_MAX;
    }
    watching.active = true;
    watching.last = at;
    Ok(format!(
        "Watching {} thing(s); woken when one holds, and every {} min otherwise, at most {} \
         more times. End your turn now; call with `done: true` when the task is finished.",
        watching.watches.len() + checking.checks.len(),
        watching.every_minutes,
        watching.wakes_left
    ))
}

/// A `watch` call.
fn on_watch(
    mut called: On<ToolCalled<Args>>,
    mut agents: Query<(&mut Watching, &mut Checking)>,
    mut calls: Query<&mut Decision, ToolCalls>,
) {
    let args = std::mem::take(&mut called.args);
    let result = match agents.get_mut(called.agent) {
        Ok((mut watching, mut checking)) => apply(&mut watching, &mut checking, args, now()),
        Err(_) => Err("Not an agent.".to_owned()),
    };
    let result = match result {
        Ok(said) => ToolResult::success(said.into()),
        Err(why) => ToolResult::failed(ToolExecutionError::other(why)),
    };
    if let Ok(mut call) = calls.get_mut(called.call) {
        call.decide(Decider::plugin(NAME), result);
    }
}

/// `/watch`, `/watch off`.
fn command(
    In(args): In<CommandArgs>,
    mut agents: Query<(&mut Watching, &mut Checking)>,
    mut notices: MessageWriter<Notice>,
) {
    let Ok((mut watching, mut checking)) = agents.get_mut(args.agent) else {
        return;
    };
    let text = match args.args.trim() {
        "off" => {
            *watching = Watching::default();
            checking.checks.clear();
            "Watching ended.".to_owned()
        }
        "" if !watching.active && checking.checks.is_empty() => "Nothing is watched.".to_owned(),
        "" => {
            let mut lines = vec!["/watch off ends it.".to_owned()];
            let at = now();
            let checks = checking.checks.iter();
            lines.extend(checks.map(|check| format!("  {}", check.status(at))));
            if watching.active {
                lines.push(format!(
                    "Woken every {} min with no file's fact fired; {} wakes left.",
                    watching.every_minutes, watching.wakes_left
                ));
            }
            lines.extend(watching.watches.iter().map(|watch| format!("  {watch}")));
            lines.join("\n")
        }
        _ => {
            notices.write(Notice::error(args.agent, HELP));
            return;
        }
    };
    notices.write(Notice::info(args.agent, text));
}

/// The timer runs while any agent watches, and not otherwise.
fn arm(
    agents: Query<(&Watching, &Checking)>,
    timer: Single<(Entity, Has<WakeAt>), With<WatchTimer>>,
    mut commands: Commands,
) {
    let (timer, armed) = *timer;
    let wanted = agents
        .iter()
        .any(|(watching, checking)| watching.active || !checking.checks.is_empty());
    if wanted && !armed {
        commands.entity(timer).insert(WakeAt::after(LOOK));
    } else if !wanted && armed {
        commands.entity(timer).remove::<(WakeAt, Due)>();
    }
}

/// `at`, seconds since the epoch, as the local date and time of day.
fn local(at: u64) -> String {
    let at = i64::try_from(at).ok();
    let at = at.and_then(|at| chrono::DateTime::from_timestamp(at, 0));
    at.map_or_else(String::new, |at| {
        let at = at.with_timezone(&chrono::Local);
        at.format("%Y-%m-%d %H:%M:%S %:z").to_string()
    })
}

/// The message a wake at the time `at` is, or `None` when there is nothing
/// to say yet. The watches that held are taken off.
fn wake(watching: &mut Watching, at: u64) -> Option<String> {
    let waited = at.saturating_sub(watching.last);
    let late = waited >= u64::from(watching.every_minutes) * 60;
    let (fired, kept): (Vec<_>, Vec<_>) = watching.watches.drain(..).partition(Watch::holds);
    watching.watches = kept;
    if !late && fired.is_empty() {
        return None;
    }
    watching.last = at;
    watching.wakes_left = watching.wakes_left.saturating_sub(1);
    let mut lines = vec![format!("[watch] {}", local(at))];
    if fired.is_empty() {
        let minutes = waited / 60;
        lines.push(format!(
            "Nothing fired in {minutes} min; look at what you wait on."
        ));
    } else {
        lines.push("Fired:".to_owned());
        lines.extend(fired.iter().map(|watch| format!("  {watch}")));
    }
    if !watching.watches.is_empty() {
        lines.push("Still watched:".to_owned());
        lines.extend(watching.watches.iter().map(|watch| format!("  {watch}")));
    }
    lines.push(if watching.wakes_left == 0 {
        *watching = Watching::default();
        "That was the last wake: watching has ended. Arm it again if needed.".to_owned()
    } else {
        "Act on it, add watches for what you start, and end your turn; `done: true` when the \
         task is finished or needs the user."
            .to_owned()
    });
    Some(lines.join("\n"))
}

/// The timer went off: every watching agent that is in no turn is looked
/// at, and woken if there is something to say.
fn look(
    due: On<Add<Due>>,
    timers: Query<(), With<WatchTimer>>,
    mut agents: Query<(Entity, &mut Watching, &Checking), Without<ActiveTurn>>,
    mut commands: Commands,
) {
    if !timers.contains(due.entity) {
        return;
    }
    let at = now();
    for (agent, mut watching, checking) in &mut agents {
        // With only checks left, they say themselves when they hang.
        let checks_alone = watching.watches.is_empty() && !checking.checks.is_empty();
        if !watching.active || checks_alone {
            continue;
        }
        // A look that finds nothing changes nothing, so nothing is saved.
        if let Some(text) = wake(watching.bypass_change_detection(), at) {
            watching.set_changed();
            let message = Deliver::new(agent, text, DeliveryMode::Queue);
            commands.trigger(message.with_author(Author::plugin(NAME)));
        }
    }
    commands.entity(due.entity).insert(WakeAt::after(LOOK));
}
