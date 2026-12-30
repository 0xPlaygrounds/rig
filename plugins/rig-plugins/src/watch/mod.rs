//! Wakes an idle agent when something it waits on happens.
//!
//! With the `watch` tool an agent gives a command to ask with, and the first
//! lines that end the wait or mean it goes on ([`Wait`]). The command runs
//! again and again as a call of the agent's own `shell` tool, so what
//! guards, redacts or places the agent's commands does the same here. The
//! agent is told when the wait is over, when a line it did not list stays,
//! and when the command keeps failing. What it waits on is saved with the
//! session ([`Waits`]) and shown as [`Waited`] rows.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_plugins::watch::WatchPlugin;
//!
//! let mut app = App::new();
//! app.add_plugins(WatchPlugin);
//! ```

use std::time::{SystemTime, UNIX_EPOCH};

use rig_harness::clock::ClockPlugin;
use rig_harness::prelude::*;
use rig_harness::rig_core::message::{ToolFunction, ToolName};
use rig_harness::rig_core::tool::ExitStatus;
use rig_harness::rig_tools::{shorten, split_status};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

mod waits;

use waits::{Asked, Said};
pub use waits::{Wait, Waits};

/// The seconds one check may take.
const TIMEOUT: u64 = 30;

/// The tool, the command and the name the plugin writes as.
const NAME: &str = "watch";

const HELP: &str = "What the agent waits on: /watch lists it, /watch off ends it";

const DESCRIPTION: &str = "Wait for anything a command can ask: CI, a deploy, a server, a remote \
    job, a file. Use it instead of a loop that polls, and end your turn after adding: a message \
    wakes you. `check` runs with `shell` every 5 to 45 s, less often the longer it takes, at most \
    30 s each, and the first line it prints is read.\n\
    - A line in `until` ends the wait.\n\
    - A line in `while` means still waiting. Give `while` whenever the states have names; if you \
    do not know them, run the command once first.\n\
    - Any other line, twice in a row, wakes you once and the wait goes on. Without `while` it \
    means still waiting, so an end you did not list is missed.\n\
    - A nonzero exit, a timeout or no output is a failing check, not an answer: you are told once \
    it has lasted 5 minutes. So let errors fail: no `|| true`, no `2>/dev/null`. When failing or \
    printing nothing is a normal answer, print a word for just that case.\n\
    For a count or a version print a word first and the value on the next line. A wake holds all \
    the output.\n\
    Examples: {\"label\": \"CI\", \"check\": \"gh pr checks 7 --json bucket -q 'if length == 0 or \
    any(.bucket == \\\"pending\\\") then \\\"pending\\\" else \\\"ended\\\" end, (group_by(.bucket)[] | \
    \\\"\\\\(length) \\\\(.[0].bucket)\\\")'\", \"until\": [\"ended\"], \"while\": [\"pending\"]}; \
    {\"label\": \"report\", \"check\": \"if test -e /work/report.md; then echo there; else echo \
    missing; fi\", \"until\": [\"there\"], \"while\": [\"missing\"]}\n\
    Adding a label again replaces its wait. `end` ends waits by label; end those you no longer \
    need. Not for your own tool calls: one that continues in the background reports by itself.";

/// The `watch` tool, `/watch`, and the wakes.
#[derive(Default)]
pub struct WatchPlugin;

impl Plugin for WatchPlugin {
    fn build(&self, app: &mut App) {
        // Adding a wait runs nothing itself, so the call waits for no other,
        // such as a build left running in the background.
        let options = ToolOptions {
            footprint: Some(Touches::Reads(Scope::Paths(Vec::new()))),
        };
        app.ensure_plugin(ClockPlugin);
        app.register_required_components::<Agent, Waits>()
            .add_command(NAME, HELP, command)
            .add_open_tool(NAME, DESCRIPTION, options, on_watch)
            .add_observer(ask)
            .add_observer(answered)
            .add_observer(stopped)
            .add_systems(PostUpdate, keep_live);
    }
}

/// The running side of a wait: an entity of its agent with the time it is
/// asked next ([`WakeAt`]), its row ([`Waited`]) and the check that runs.
#[derive(Component)]
struct Live(Wait);

/// On a `shell` call that asks for a [`Live`] wait. It goes with the wait.
#[derive(Component)]
#[relationship(relationship_target = Asking)]
struct AskFor(Entity);

/// The check of a [`Live`] wait.
#[derive(Component)]
#[relationship_target(relationship = AskFor, linked_spawn)]
struct Asking(Vec<Entity>);

/// Seconds since the epoch.
fn epoch(at: SystemTime) -> u64 {
    at.duration_since(UNIX_EPOCH).map_or(0, |at| at.as_secs())
}

/// The moment `at` seconds after the epoch.
fn moment(at: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(at)
}

/// How long after an answer a wait that has lasted `waited` seconds is asked
/// again: a tenth of that, so a short one is noticed soon and a long one
/// costs little.
fn pause(waited: u64) -> Duration {
    Duration::from_secs((waited / 10).clamp(5, 45))
}

/// The arguments of a `watch` call.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Args {
    /// The waits to add.
    #[serde(default)]
    add: Vec<Asked>,
    /// The labels of the waits to end.
    #[serde(default)]
    end: Vec<String>,
}

/// A `watch` call.
fn on_watch(
    mut called: On<ToolCalled<Args>>,
    mut agents: Query<&mut Waits>,
    mut calls: Query<&mut Decision, ToolCalls>,
) {
    let (Ok(mut waits), Ok(mut call)) = (agents.get_mut(called.agent), calls.get_mut(called.call))
    else {
        return;
    };
    let add = std::mem::take(&mut called.args.add);
    let result = match waits.with(add, &called.args.end, epoch(SystemTime::now())) {
        Ok(next) => {
            let labels: Vec<_> = next.iter().map(|(wait, _)| wait.label()).collect();
            let said = match labels.is_empty() {
                true => "Nothing is waited on.".to_owned(),
                false => format!("Waiting on: {}. End your turn.", labels.join(", ")),
            };
            *waits = next;
            ToolResult::success(said.into())
        }
        Err(refused) => ToolResult::failed(ToolExecutionError::other(refused.to_string())),
    };
    call.decide(Decider::plugin(NAME), result);
}

/// `/watch`, `/watch off`.
fn command(
    In(args): In<CommandArgs>,
    mut agents: Query<&mut Waits>,
    mut notices: MessageWriter<Notice>,
) {
    let Ok(mut waits) = agents.get_mut(args.agent) else {
        return;
    };
    let notice = match args.args.trim() {
        "off" => {
            *waits = Waits::default();
            Notice::info(args.agent, "Nothing is waited on any more.".to_owned())
        }
        "" => {
            let lines = waits
                .iter()
                .map(|(wait, _)| format!("{}: {}", wait.label(), wait.check()));
            let lines: Vec<_> = lines.collect();
            Notice::info(
                args.agent,
                match lines.is_empty() {
                    true => "Nothing is waited on.".to_owned(),
                    false => lines.join("\n"),
                },
            )
        }
        _ => Notice::error(args.agent, HELP),
    };
    notices.write(notice);
}

/// A stop of the agent ends its waits, as it ends the calls it left in the
/// background. The agent reads so with its next model call.
fn stopped(stop: On<StopReached>, mut agents: Query<&mut Waits>, mut commands: Commands) {
    let agent = stop.event_target();
    let Ok(mut waits) = agents.get_mut(agent) else {
        return;
    };
    let labels: Vec<_> = waits.iter().map(|(wait, _)| wait.label()).collect();
    if labels.is_empty() {
        return;
    }
    let text = format!("The stop ended these waits: {}", labels.join(", "));
    *waits = Waits::default();
    tell(&mut commands, agent, &text, DeliveryMode::Inform);
}

/// Keeps one [`Live`] entity for each of an agent's [`Waits`], also for
/// those a restart restored.
fn keep_live(
    agents: Query<(Entity, &Waits), Changed<Waits>>,
    live: Query<(Entity, &Live, &ForAgent)>,
    mut commands: Commands,
) {
    for (agent, waits) in &agents {
        let own = || live.iter().filter(|(.., of)| of.0 == agent);
        for (entity, Live(wait), _) in own() {
            if !waits.iter().any(|(kept, _)| kept == wait) {
                commands.entity(entity).despawn();
            }
        }
        for (wait, since) in waits.iter() {
            if own().any(|(_, Live(has), _)| has == wait) {
                continue;
            }
            commands.spawn((
                Name::new(format!("wait: {}", wait.label())),
                Live(wait.clone()),
                ForAgent(agent),
                WakeAt(SystemTime::now()),
                Waited {
                    label: wait.label().to_owned(),
                    since: moment(since),
                    heard: Heard::Nothing,
                },
            ));
        }
    }
}

/// A wait is due: its check runs.
fn ask(due: On<Add<Due>>, live: Query<(&Live, &ForAgent)>, mut commands: Commands) {
    let Ok((Live(wait), &ForAgent(agent))) = live.get(due.entity) else {
        return;
    };
    let Ok(shell) = ToolName::new("shell") else {
        return;
    };
    let args = json!({ "command": wait.check(), "timeout_secs": TIMEOUT });
    let call = ToolCall::from_wire("", ToolFunction::new(shell, args));
    commands.spawn((ToolRequest { call }, ForAgent(agent), AskFor(due.entity)));
}

/// What a check printed, or why it is no answer.
fn read(outcome: &Resolution, published: Option<&Published>) -> Result<Said, String> {
    let result = outcome.tool_result();
    let (printed, ended) = split_status(result.output().as_text().unwrap_or_default());
    let status = published.and_then(|published| published.0.get::<ExitStatus>().ok().flatten());
    if !result.is_error() && status.is_some_and(|status| status.success()) {
        return Said::parse(printed).ok_or_else(|| "it printed nothing".to_owned());
    }
    // The last line it printed says why more often than its first.
    let last = printed.lines().rev().find(|line| !line.trim().is_empty());
    let why: Vec<_> = [last, ended].into_iter().flatten().collect();
    Err(shorten(&why.join(" "), 400))
}

/// A check ended: its wait takes the answer and is asked again later.
fn answered(
    settled: On<Add<Settled>>,
    checks: Query<(&AskFor, &Outcome, Option<&Published>)>,
    mut live: Query<(&Live, &ForAgent, &mut Waited)>,
    mut agents: Query<&mut Waits>,
    mut commands: Commands,
) {
    let Ok((&AskFor(entity), outcome, published)) = checks.get(settled.entity) else {
        return;
    };
    let Ok((Live(wait), &ForAgent(agent), mut waited)) = live.get_mut(entity) else {
        return;
    };
    let Ok(mut waits) = agents.get_mut(agent) else {
        return;
    };
    let now = SystemTime::now();
    let answer = read(outcome, published);
    let since = now.duration_since(waited.since).unwrap_or_default();
    commands
        .entity(entity)
        .insert(WakeAt(now + pause(since.as_secs())));
    // Only a change of how it stands is saved, not every answer.
    let mut next = waits.clone();
    let news = next.answer(wait, &answer, epoch(now));
    waited.heard = match &answer {
        Ok(said) => Heard::Said(now, said.row()),
        Err(why) => Heard::Failing(next.failing(wait).map_or(now, moment), why.clone()),
    };
    waits.set_if_neq(next);
    if let Some(news) = news {
        tell(&mut commands, agent, &news, DeliveryMode::Queue);
    }
}

/// Sends `agent` the plugin's `text` with the local time.
fn tell(commands: &mut Commands, agent: Entity, text: &str, mode: DeliveryMode) {
    let at = chrono::Local::now().format("%Y-%m-%d %H:%M:%S %:z");
    let message = Deliver::new(agent, format!("[{NAME}] {at}\n{text}"), mode);
    commands.trigger(message.literal().with_author(Author::plugin(NAME)));
}

#[cfg(test)]
mod tests;
