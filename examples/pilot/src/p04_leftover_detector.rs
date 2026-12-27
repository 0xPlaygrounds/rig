//! Leftover detector: when a turn would end with an answer, the lines it
//! added to files are checked for debug code. The agent hears once of what
//! there is, so it can remove it before the turn ends. `/leftovers off`
//! switches the check off for the session.

use std::collections::BTreeMap;
use std::path::Path;

use rig_core::tool::{ChangeKind, FilesChanged};
use rig_harness::prelude::*;
use similar::{ChangeTag, TextDiff};

/// Who the plugin writes as.
const NAME: &str = "leftovers";

/// Whether the user switched the check off, saved with the agent.
#[derive(Component, Reflect, Default)]
#[reflect(Component, Saved, Default)]
struct Off(bool);

/// On a turn: the files it changed since it was last checked, by path, each
/// as it was before.
#[derive(Component, Default)]
struct Before(BTreeMap<String, String>);

/// On a turn whose agent was told since the user last wrote.
#[derive(Component)]
struct Told;

/// Tells the agent what debug code its turn leaves.
#[derive(Default)]
pub struct LeftoverDetectorPlugin;

impl Plugin for LeftoverDetectorPlugin {
    fn build(&self, app: &mut App) {
        app.register_required_components::<Agent, Off>()
            .register_required_components::<TurnOf, Before>()
            .add_command(NAME, "Check for debug code: /leftovers on|off", switch)
            .add_systems(AgentPass, check.in_set(ReviewSystems::Act))
            .add_observer(changed)
            .add_observer(user_wrote);
    }
}

/// `/leftovers on|off`.
fn switch(
    In(args): In<CommandArgs>,
    mut agents: Query<&mut Off>,
    mut notices: MessageWriter<Notice>,
) {
    let Ok(mut off) = agents.get_mut(args.agent) else {
        return;
    };
    match args.args.as_str() {
        "on" => off.0 = false,
        "off" => off.0 = true,
        _ => {
            let why = "/leftovers takes `on` or `off`";
            notices.write(Notice::error(args.agent, why));
            return;
        }
    }
    let said = format!("The check for debug code is {}.", args.args);
    notices.write(Notice::info(args.agent, said));
}

/// Keeps how a file was before the turn first changed it.
fn changed(
    published: On<Add<Published>>,
    calls: Query<(&Published, &ForAgent)>,
    agents: Query<&ActiveTurn>,
    mut turns: Query<&mut Before>,
) {
    if let Ok((published, &ForAgent(agent))) = calls.get(published.entity)
        && let Ok(Some(FilesChanged(changes))) = published.0.get()
        && let Ok(active) = agents.get(agent)
        && let Ok(mut before) = turns.get_mut(active.turn())
    {
        for change in changes {
            let text = match change.kind {
                ChangeKind::Created => Some(String::new()),
                ChangeKind::Modified | ChangeKind::Deleted => change.before_text,
            };
            // Without the text of before, nobody knows what the turn added.
            if let Some(text) = text {
                before.0.entry(change.path).or_insert(text);
            }
        }
    }
}

/// What the agent does next is for this message, so it may be told again.
fn user_wrote(
    delivered: On<Add<DeliveredIn>>,
    messages: Query<(&Incoming, &DeliveredIn)>,
    mut commands: Commands,
) {
    if let Ok((message, &DeliveredIn(turn))) = messages.get(delivered.entity)
        && message.author.kind == AuthorKind::User
    {
        commands.entity(turn).remove::<Told>();
    }
}

/// Carries a turn on that would end with leftovers.
fn check(
    mut turns: Query<(Entity, &TurnOf, &TurnOutcome, &mut Before), Without<Told>>,
    agents: Query<(&Off, Option<&WorkDir>)>,
    (root, workspace): (Res<ProjectRoot>, Res<ProjectWorkspace>),
    mut commands: Commands,
) {
    for (turn, &TurnOf(agent), outcome, mut before) in &mut turns {
        let Ok((off, dir)) = agents.get(agent) else {
            continue;
        };
        if off.0 || before.0.is_empty() || !matches!(outcome, TurnOutcome::Answered(_)) {
            continue;
        }
        // Files on another machine are not read here, in the frame.
        let read = |path: &str| match workspace.0.host_for(path.as_ref()) {
            None => workspace.0.read_text(path.as_ref()).ok(),
            Some(_) => None,
        };
        let files = before.0.iter();
        let files = files.filter_map(|(path, before)| Some((path.as_str(), before, read(path)?)));
        let dir = dir.map_or(&root.0, |dir| &dir.0);
        let leftovers = leftovers(&files.collect::<Vec<_>>(), dir);
        if leftovers.is_empty() {
            continue;
        }
        let text = format!(
            "This turn left debug code in:\n{}\nRemove each line, or say why it stays.",
            leftovers.join("\n")
        );
        let message = Deliver::new(agent, text, DeliveryMode::Steer);
        commands.trigger(message.with_author(Author::plugin(NAME)));
        commands.entity(turn).insert(Told);
        before.0.clear();
    }
}

/// The debug code added to `files`, each a path and its text before and
/// after, as `path:line: text` from `dir`. A line only moved is none.
fn leftovers(files: &[(&str, &String, String)], dir: &Path) -> Vec<String> {
    let (mut gone, mut added) = (Vec::new(), Vec::new());
    for (path, before, after) in files {
        let diff = TextDiff::from_lines(before.as_str(), after.as_str());
        for change in diff.iter_all_changes() {
            let line = change.value().trim().to_owned();
            match change.tag() {
                _ if !is_leftover(path, &line) => {}
                ChangeTag::Delete => gone.push(line),
                ChangeTag::Insert => added.push((*path, change.new_index(), line)),
                ChangeTag::Equal => {}
            }
        }
    }
    added.retain(|(_, _, line)| match gone.iter().position(|it| it == line) {
        Some(at) => {
            gone.swap_remove(at);
            false
        }
        None => true,
    });
    let shown = added.into_iter().map(|(path, at, line)| {
        let path = Path::new(path);
        let path = path.strip_prefix(dir).unwrap_or(path).display();
        format!("{path}:{}: {line}", at.unwrap_or_default() + 1)
    });
    shown.collect()
}

fn is_leftover(path: &str, line: &str) -> bool {
    let debugs = match Path::new(path).extension().and_then(|it| it.to_str()) {
        Some("rs") => line.contains("dbg!("),
        Some("js" | "ts") => line.contains("console.log("),
        _ => false,
    };
    let comments = ["//", "/*", "#", "--", "<!--"];
    let mut marks = ["TODO", "FIXME"]
        .iter()
        .filter_map(|it| line.split_once(it));
    debugs || marks.any(|(before, _)| comments.iter().any(|it| before.contains(it)))
}

#[cfg(test)]
mod tests;
