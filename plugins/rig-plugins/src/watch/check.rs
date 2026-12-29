//! The `check` watches: a command run every [`EVERY`] whose first line says
//! whether the wait is over. Each run is a call of the agent's own `shell`
//! tool, so what guards, redacts or places the agent's commands does the
//! same for a check.

use rig_harness::prelude::*;
use rig_harness::rig_core::message::{ToolFunction, ToolName};
use rig_harness::rig_core::tool::{ExitStatus, ToolErrorKind};
use rig_harness::rig_tools::{shorten, split_status};
use serde_json::json;

use super::{NAME, Watch, WatchTimer, local, now};

/// The seconds from the end of one run to the start of the next.
const EVERY: u64 = 45;
/// The seconds a run may take.
const TIMEOUT: u64 = 30;
/// The seconds a check may be broken before its agent is told.
const PATIENCE: u64 = 300;
/// The most characters of a run's output kept and sent.
const SAID_MAX: usize = 4000;

/// The checks an agent waits on, saved with it. A fork starts with none:
/// the agent that armed them is the one woken.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Saved(Reset), Default, Clone, Debug)]
pub struct Checking {
    /// The checks not over yet.
    pub checks: Vec<Check>,
    /// The number the next check gets, so a late answer finds no other.
    pub next: u64,
}

/// One check and how it stands. The times are seconds since the epoch.
#[derive(Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Default, Clone, Debug)]
pub struct Check {
    /// Its number in the agent.
    pub id: u64,
    /// The agent's name for it.
    pub label: String,
    /// The command.
    pub command: String,
    /// The first lines that end the wait.
    pub until: Vec<String>,
    /// The first lines that say it goes on.
    pub pending: Vec<String>,
    /// What the last run that worked printed.
    pub said: String,
    /// When that was; 0 before the first. Saved only when something else
    /// changes, so after a restart it can be too early, never too late.
    pub good: u64,
    /// Since when every run failed; 0 while they work.
    pub bad: u64,
    /// Whether the agent was told of that.
    pub bad_told: bool,
    /// Why the last run failed.
    pub why: String,
    /// The unlisted line the last run printed, if it did.
    pub unlisted: String,
    /// The unlisted lines the agent was told of.
    pub told: Vec<String>,
    /// When it runs next.
    pub due: u64,
}

/// What an agent is told of a check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum News {
    /// It is over.
    Ended,
    /// It printed a line that is in neither list.
    Unlisted,
    /// It has not worked for [`PATIENCE`].
    Broken,
}

impl Checking {
    /// Adds `watch`, due at once.
    pub(super) fn add(&mut self, watch: Watch) {
        self.checks.push(Check {
            id: self.next,
            label: watch.label,
            command: watch.check,
            until: watch.until,
            pending: watch.pending,
            ..Check::default()
        });
        self.next += 1;
    }
}

impl Check {
    /// Takes what a run that ended at `at` printed, or why it failed, and
    /// says what there is to tell the agent.
    fn take(&mut self, run: Result<String, String>, at: u64) -> Option<News> {
        self.due = at + EVERY;
        let said = match run {
            Ok(said) if said.trim().is_empty() => Err("it printed nothing".to_owned()),
            run => run,
        };
        let said = match said {
            Ok(said) => said,
            Err(why) => {
                self.unlisted.clear();
                self.why = why;
                if self.bad == 0 {
                    self.bad = at;
                }
                let late = at.saturating_sub(self.bad) >= PATIENCE && !self.bad_told;
                self.bad_told |= late;
                return late.then_some(News::Broken);
            }
        };
        let line = said.lines().next().unwrap_or_default().trim().to_owned();
        self.said = cut(&said);
        (self.good, self.bad, self.bad_told) = (at, 0, false);
        self.why.clear();
        if self.until.contains(&line) {
            return Some(News::Ended);
        }
        // Without waiting lines every line is one, such as a queue's length.
        if self.pending.is_empty() || self.pending.contains(&line) {
            self.unlisted.clear();
            return None;
        }
        // Twice in a row, so a passing glitch wakes nobody.
        if self.unlisted != line {
            self.unlisted = line;
            return None;
        }
        if self.told.contains(&line) {
            return None;
        }
        self.told.push(line);
        Some(News::Unlisted)
    }

    /// The message that tells `news` at the time `at`.
    fn message(&self, news: News, at: u64) -> String {
        let (label, said) = (&self.label, &self.said);
        let what = match news {
            News::Ended => format!("Ended: {label}\n{said}"),
            News::Unlisted => format!(
                "{label} printed a first line that is in neither `until` nor `while`. If that \
                 is its end, end the wait with `end: [{label:?}]`; it goes on until then.\n{said}"
            ),
            News::Broken => format!(
                "{label}: the check has not worked for {} min, so how the thing itself stands \
                 is not known: {}\nIt is still tried; {}. Mend it, or end the wait with \
                 `end: [{label:?}]`.",
                at.saturating_sub(self.bad) / 60,
                self.why,
                self.last(at)
            ),
        };
        format!("[{NAME}] {}\n{what}", local(at))
    }

    /// What it last printed, and how long before `at`.
    fn last(&self, at: u64) -> String {
        if self.good == 0 {
            return "it has not worked yet".to_owned();
        }
        let line = self.said.lines().next().unwrap_or_default();
        let ago = at.saturating_sub(self.good);
        format!("{ago}s ago it printed {line:?}")
    }

    /// How it stands at `at`, for `/watch`.
    pub(super) fn status(&self, at: u64) -> String {
        let broken = match self.bad {
            0 => String::new(),
            bad => format!(
                "not working for {}s: {}; ",
                at.saturating_sub(bad),
                self.why
            ),
        };
        format!("{}: {broken}{}", self.label, self.last(at))
    }
}

/// `said` cut to [`SAID_MAX`] characters.
fn cut(said: &str) -> String {
    let said = said.trim();
    match said.char_indices().nth(SAID_MAX) {
        Some((end, _)) => format!("{}\n[cut]", said.get(..end).unwrap_or_default()),
        None => said.to_owned(),
    }
}

/// On a `shell` call that is a run of its agent's check `0`.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub(super) struct RunOf(u64);

/// Starts each check that is due and does not run, also while its agent is
/// in a turn.
pub(super) fn start(
    due: On<Add<Due>>,
    timers: Query<(), With<WatchTimer>>,
    agents: Query<(Entity, &Checking)>,
    running: Query<(&RunOf, &ForAgent), Without<Settled>>,
    mut commands: Commands,
) {
    if !timers.contains(due.entity) {
        return;
    }
    let Ok(shell) = ToolName::new("shell") else {
        return;
    };
    let at = now();
    for (agent, checking) in &agents {
        for check in checking.checks.iter().filter(|check| check.due <= at) {
            let run = RunOf(check.id);
            if running.iter().any(|(of, to)| *of == run && to.0 == agent) {
                continue;
            }
            let args = json!({ "command": check.command, "timeout_secs": TIMEOUT });
            let call = ToolCall::from_wire("", ToolFunction::new(shell.clone(), args));
            let name = Name::new(format!("check: {}", shorten(&check.label, 40)));
            commands.spawn((ToolRequest { call }, ForAgent(agent), run, name));
        }
    }
}

/// What a run printed, or why it failed.
fn read(outcome: &Outcome, published: Option<&Published>) -> Result<String, String> {
    let result = outcome.tool_result();
    let text = result.output().as_text().unwrap_or_default();
    let status = published.and_then(|published| published.0.get::<ExitStatus>().ok().flatten());
    let (printed, ended) = split_status(text);
    if !result.is_error() && status.is_some_and(|status| status.success()) {
        return Ok(printed.to_owned());
    }
    // The end of what it printed says why more often than its start.
    let last = printed.lines().rev().find(|line| !line.trim().is_empty());
    let why = [last, ended].into_iter().flatten().collect::<Vec<_>>();
    Err(match why.is_empty() {
        true => "it did not run".to_owned(),
        false => shorten(&why.join(" "), 400),
    })
}

/// A run ended: its check takes what it said, and its agent is told what
/// there is to tell, after its turn if it is in one.
pub(super) fn ended(
    settled: On<Add<Settled>>,
    runs: Query<(&RunOf, &ForAgent, &Outcome, Option<&Published>)>,
    mut agents: Query<&mut Checking>,
    mut commands: Commands,
) {
    let Ok((run, &ForAgent(agent), outcome, published)) = runs.get(settled.entity) else {
        return;
    };
    let Ok(mut checking) = agents.get_mut(agent) else {
        return;
    };
    // A run that changes nothing but its times is not saved.
    let state = checking.bypass_change_detection();
    // A check that ended while it ran is not there any more.
    let Some(place) = state.checks.iter().position(|check| check.id == run.0) else {
        return;
    };
    let Some(check) = state.checks.get_mut(place) else {
        return;
    };
    let at = now();
    let before = (check.said.clone(), check.unlisted.clone(), check.bad);
    let news = check.take(read(outcome, published), at);
    let same = before == (check.said.clone(), check.unlisted.clone(), check.bad);
    let text = news.map(|news| check.message(news, at));
    if news == Some(News::Ended) {
        state.checks.remove(place);
    }
    if news.is_some() || !same {
        checking.set_changed();
    }
    let Some(text) = text else {
        return;
    };
    let message = Deliver::new(agent, text, DeliveryMode::Queue).literal();
    commands.trigger(message.with_author(Author::plugin(NAME)));
}

/// Stops the runs of checks that are no longer waited on.
pub(super) fn stop_ended(
    changed: Query<(Entity, &Checking), Changed<Checking>>,
    mut runs: Query<(&RunOf, &ForAgent, &mut Decision), Without<Settled>>,
) {
    for (agent, checking) in &changed {
        for (run, to, mut decision) in &mut runs {
            if to.0 == agent && !checking.checks.iter().any(|check| check.id == run.0) {
                let stopped =
                    ToolExecutionError::new(ToolErrorKind::Cancelled, "no longer waited on");
                decision.decide(Decider::plugin(NAME), ToolResult::failed(stopped));
            }
        }
    }
}

/// A stop of the agent ends its checks, as it ends the calls it left in the
/// background; the agent reads so with its next model call.
pub(super) fn stopped(
    stop: On<StopReached>,
    mut agents: Query<&mut Checking>,
    mut commands: Commands,
) {
    let agent = stop.event_target();
    let Ok(mut checking) = agents.get_mut(agent) else {
        return;
    };
    if checking.checks.is_empty() {
        return;
    }
    let checks = std::mem::take(&mut checking.checks);
    let labels: Vec<_> = checks.into_iter().map(|check| check.label).collect();
    let text = format!("[{NAME}] The stop ended these waits: {}", labels.join(", "));
    let note = Deliver::new(agent, text, DeliveryMode::Inform).literal();
    commands.trigger(note.with_author(Author::plugin(NAME)));
}

#[cfg(test)]
mod tests;
