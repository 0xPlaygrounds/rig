//! Plugin profiler: `/perf` shows which plugin kept a turn waiting, for how
//! long and at what, and how often each plugin's code ran; `/perf reset`
//! starts anew. A plugin that keeps one turn waiting for more than a second
//! is named to the user, once. What waits for the user is the user's time.

use std::collections::{BTreeMap, HashSet};

use bevy_ecs::system::SystemParam;
use rig_harness::prelude::*;

/// How long a plugin may keep one turn waiting before it is named.
const SLOW: Duration = Duration::from_secs(1);
/// Who the time until an answer is charged to.
const USER: &str = "the user";

/// On a hold: what it keeps waiting, since when.
#[derive(Component)]
struct Keeps {
    turn: Entity,
    what: &'static str,
    from: Duration,
}

/// What kept a turn waiting, and for how long.
struct Wait {
    who: String,
    turn: Entity,
    what: &'static str,
    from: Duration,
    until: Duration,
}

/// What was seen since the start, or since `/perf reset`.
#[derive(Resource, Default)]
struct Seen {
    since: Duration,
    /// The waits that ended.
    waits: Vec<Wait>,
    /// How often each plugin's code ran.
    runs: BTreeMap<String, u64>,
    /// Whether this build measures that.
    measured: bool,
}

/// The plugins named as slow, each once in a session.
#[derive(Resource, Default)]
struct Named(HashSet<String>);

/// Shows which plugins the agent waits for.
#[derive(Default)]
pub struct PluginProfilerPlugin;

impl Plugin for PluginProfilerPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Seen>()
            .init_resource::<Named>()
            .add_command("perf", "Show what plugins keep waiting [reset]", perf)
            .add_systems(Update, count_runs)
            .add_observer(began)
            .add_observer(ended);
    }
}

/// The holds that keep a turn waiting now.
#[derive(SystemParam)]
struct Open<'w, 's> {
    holds: Query<
        'w,
        's,
        (
            &'static Keeps,
            (Has<Ask>, Has<Picker>),
            Option<&'static ProvidedBy>,
            Option<&'static Name>,
        ),
        With<HoldOf>,
    >,
    names: Query<'w, 's, &'static Name>,
    time: Res<'w, Time>,
}

impl Open<'_, '_> {
    /// The wait `hold` makes, up to now.
    fn wait(&self, hold: Entity) -> Option<Wait> {
        let (keeps, asks, by, name) = self.holds.get(hold).ok()?;
        let plugin = by.and_then(|&ProvidedBy(by)| self.names.get(by).ok());
        let who = match (asks, plugin) {
            ((false, false), Some(plugin)) => plugin.to_string(),
            // Nothing else says whose a hold is.
            ((false, false), None) => {
                format!("unknown plugin ({})", name.map_or("a hold", Name::as_str))
            }
            _ => USER.to_owned(),
        };
        let &Keeps { turn, what, from } = keeps;
        let until = self.time.elapsed();
        Some(Wait {
            who,
            turn,
            what,
            from,
            until,
        })
    }
}

/// Notes since when a hold keeps a call or the end of a turn waiting. The
/// kernel's own wait before a call is sent again is no plugin's.
fn began(
    held: On<Insert<HoldOf>>,
    holds: Query<&HoldOf, Without<Backoff>>,
    things: Query<(
        Option<&CallOf>,
        Has<TurnOutcome>,
        Has<ToolRequest>,
        Has<Outcome>,
    )>,
    time: Res<Time>,
    mut commands: Commands,
) {
    let Ok(&HoldOf(thing)) = holds.get(held.entity) else {
        return;
    };
    let (turn, what) = match things.get(thing) {
        Ok((_, true, ..)) => (thing, "the end of a turn"),
        Ok((Some(&CallOf(turn)), _, tool, answered)) => {
            let what = match (tool, answered) {
                (true, true) => "a tool result",
                (true, false) => "a tool call",
                (false, true) => "a model reply",
                (false, false) => "a model request",
            };
            (turn, what)
        }
        _ => return,
    };
    let from = time.elapsed();
    commands
        .entity(held.entity)
        .insert(Keeps { turn, what, from });
}

/// Keeps a wait as its hold lets go, however that comes, and names a plugin
/// that is slow.
fn ended(
    released: On<Discard<HoldOf>>,
    open: Open,
    mut seen: ResMut<Seen>,
    mut named: ResMut<Named>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let Some(wait) = open.wait(released.entity) else {
        return;
    };
    commands.entity(released.entity).try_remove::<Keeps>();
    let (who, turn) = (wait.who.clone(), wait.turn);
    seen.waits.push(wait);
    let of_turn = seen.waits.iter().filter(|it| it.who == who);
    let total = waited(of_turn.filter(|it| it.turn == turn), seen.since);
    if who != USER && total > SLOW && named.0.insert(who.clone()) {
        let text = format!("{who} kept a turn waiting for {} ms.", total.as_millis());
        notices.write(Notice::warn(None, text));
    }
}

/// How long `waits` took since `since`, each turn's overlapping ones once:
/// a plugin that holds two calls of a turn at once keeps it waiting once.
fn waited<'a>(waits: impl Iterator<Item = &'a Wait>, since: Duration) -> Duration {
    let mut waits: Vec<_> = waits.collect();
    waits.sort_by_key(|wait| (wait.turn, wait.from));
    let mut total = Duration::ZERO;
    let mut last = None;
    for wait in waits {
        let counted = last.filter(|(turn, _)| *turn == wait.turn);
        let counted = counted.map_or(since, |(_, until)| until);
        total += wait.until.saturating_sub(wait.from.max(counted));
        last = Some((wait.turn, wait.until.max(counted)));
    }
    total
}

/// Counts what ran in the last frame.
fn count_runs(timings: PluginTimings, names: Query<&Name>, mut seen: ResMut<Seen>) {
    for run in timings.last_frame() {
        seen.measured = true;
        if let Some(plugin) = run.plugin.and_then(|plugin| names.get(plugin).ok()) {
            *seen.runs.entry(plugin.to_string()).or_default() += 1;
        }
    }
}

fn perf(
    In(CommandArgs { agent, args, .. }): In<CommandArgs>,
    open: Open,
    holding: Query<Entity, With<Keeps>>,
    mut seen: ResMut<Seen>,
    mut notices: MessageWriter<Notice>,
) {
    notices.write(match args.as_str() {
        "" => {
            let open: Vec<_> = holding.iter().filter_map(|hold| open.wait(hold)).collect();
            Notice::info(agent, report(&seen, &open))
        }
        "reset" => {
            *seen = Seen {
                since: open.time.elapsed(),
                measured: seen.measured,
                ..Seen::default()
            };
            Notice::info(agent, "What plugins keep waiting counts from zero.")
        }
        _ => Notice::error(agent, "/perf takes nothing, or `reset`."),
    });
}

/// A line for everyone who kept a turn waiting or whose code ran.
fn report(seen: &Seen, open: &[Wait]) -> String {
    let mut by = BTreeMap::<&str, Vec<&Wait>>::new();
    for who in seen.runs.keys() {
        by.entry(who).or_default();
    }
    for wait in seen.waits.iter().chain(open) {
        by.entry(&wait.who).or_default().push(wait);
    }
    let mut lines = Vec::new();
    for (who, waits) in by {
        let long = |wait: &Wait| wait.until.saturating_sub(wait.from.max(seen.since));
        let mut line = format!("{who}: ");
        line += &match waits.iter().max_by_key(|wait| long(wait)) {
            Some(longest) => format!(
                "{} ms ({}x), at most {} ms ({})",
                waited(waits.iter().copied(), seen.since).as_millis(),
                waits.len(),
                long(longest).as_millis(),
                longest.what
            ),
            None => "kept nothing waiting".to_owned(),
        };
        if let Some(runs) = seen.runs.get(who) {
            line += &format!("; its code ran {runs} times");
        }
        lines.push(line);
    }
    if lines.is_empty() {
        lines.push("No plugin kept a turn waiting.".to_owned());
    }
    if !seen.measured {
        lines.push("How often plugins' code ran is not measured in this build.".to_owned());
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests;
