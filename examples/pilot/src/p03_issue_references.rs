//! Issue references: a user's message that names issues as `#142` waits until
//! each is loaded from the [`Tracker`] or has failed, and takes them along,
//! so the agent spends no turn on fetching them. Issues are kept for the
//! session; `/refresh #142` loads one again.

use std::future::Future;
use std::sync::Arc;

use bevy_tasks::{IoTaskPool, TaskPool};
use futures::FutureExt as _;
use futures::future::BoxFuture;
use rig_core::conversation::{FILE_CLOSE, FILE_OPEN, UNATTACHED_CLOSE, UNATTACHED_OPEN};
use rig_harness::prelude::*;
use serde::Deserialize;

/// How long a lookup may take, by the app's clock.
const PATIENCE: Duration = Duration::from_secs(5);

/// An issue as the tracker has it.
#[derive(Reflect, Deserialize, Clone, Debug, Default)]
#[reflect(Default)]
pub struct Issue {
    pub title: String,
    /// Such as `open`.
    pub state: String,
    pub body: String,
}

/// Where issues come from: a number gives the issue, or why it could not be
/// loaded.
#[derive(Resource, Clone)]
pub struct Tracker(Arc<dyn Fn(u64) -> BoxFuture<'static, Result<Issue, String>> + Send + Sync>);

impl Tracker {
    /// The tracker that answers a number as `look_up` does.
    pub fn new<F>(look_up: impl Fn(u64) -> F + Send + Sync + 'static) -> Self
    where
        F: Future<Output = Result<Issue, String>> + Send + 'static,
    {
        Self(Arc::new(move |number| look_up(number).boxed()))
    }
}

/// The issues loaded in this session.
#[derive(Resource, Reflect, Default)]
#[reflect(Resource, Saved, Default)]
struct Issues(Vec<(u64, Issue)>);

/// A lookup that runs.
#[derive(Component)]
struct Lookup(u64);

/// On a message that waits: the issues it names, in the order first named,
/// each with its block once there is one.
#[derive(Component)]
struct Waiting {
    blocks: Vec<(u64, Option<String>)>,
    /// What keeps the message back.
    hold: Entity,
}

/// Loads the issues a user's message names and sends them with it.
pub struct IssueReferencesPlugin {
    pub tracker: Tracker,
}

impl Plugin for IssueReferencesPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.tracker.clone())
            .init_resource::<Issues>()
            .add_command("refresh", "Load an issue again: /refresh #142", refresh)
            .add_systems(AgentPass, take_along.in_set(PrepareSystems::Compose))
            .add_observer(loaded);
    }
}

/// Starts lookups, each in a task of its own.
#[derive(bevy_ecs::system::SystemParam)]
struct Lookups<'w, 's> {
    tracker: Res<'w, Tracker>,
    wake: Res<'w, Wake>,
    commands: Commands<'w, 's>,
}

impl Lookups<'_, '_> {
    fn start(&mut self, number: u64) {
        let pool = IoTaskPool::get_or_init(TaskPool::default);
        let task = Running::spawn(pool, &self.wake, (self.tracker.0)(number));
        let name = Name::new(format!("loading #{number}"));
        let lookup = self.commands.spawn((name, Lookup(number), task)).id();
        let give_up = move |world: &mut World| {
            if let Ok(mut lookup) = world.get_entity_mut(lookup) {
                lookup.insert(Done::<Result<Issue, String>>(Err("timed out".to_owned())));
            }
        };
        self.commands.delayed().duration(PATIENCE).queue(give_up);
    }
}

/// Adds the issues a new message names, or keeps it back until they are there.
fn take_along(
    mut messages: Query<(Entity, &mut Incoming), (Added<Admitted>, Without<Restored>)>,
    running: Query<&Lookup>,
    issues: Res<Issues>,
    mut lookups: Lookups,
) {
    let mut loading: Vec<u64> = running.iter().map(|lookup| lookup.0).collect();
    for (entity, mut message) in &mut messages {
        if message.author.kind != AuthorKind::User || message.command().is_some() {
            continue;
        }
        let mut blocks = Vec::new();
        for number in references(&message.joined_text()) {
            let known = issues.0.iter().find(|(known, _)| *known == number);
            let block = known.map(|(_, issue)| loaded_block(number, issue));
            if block.is_none() && !loading.contains(&number) {
                lookups.start(number);
                loading.push(number);
            }
            blocks.push((number, block));
        }
        if blocks.iter().all(|(_, block)| block.is_some()) {
            attach(&mut message, &mut blocks);
            continue;
        }
        let name = Name::new("loading the issues it names");
        let hold = lookups.commands.spawn((name, HoldOf(entity))).id();
        let waiting = Waiting { blocks, hold };
        lookups.commands.entity(entity).insert(waiting);
    }
}

/// Keeps what a lookup found and gives it to the messages that wait for it.
fn loaded(
    done: On<Insert<Done<Result<Issue, String>>>>,
    lookups: Query<(&Lookup, &Done<Result<Issue, String>>)>,
    mut messages: Query<(Entity, &mut Waiting, &mut Incoming)>,
    mut issues: ResMut<Issues>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let Ok((&Lookup(number), Done(answer))) = lookups.get(done.entity) else {
        return;
    };
    commands.entity(done.entity).despawn();
    let block = match answer {
        Ok(issue) => {
            issues.0.push((number, issue.clone()));
            let said = format!("Loaded #{number}: {}", issue.title);
            notices.write(Notice::info(None, said));
            loaded_block(number, issue)
        }
        Err(why) => {
            let said = format!("could not load #{number}: {why}");
            notices.write(Notice::warn(None, said.clone()));
            format!("{UNATTACHED_OPEN}#{number}\">\n{said}\n{UNATTACHED_CLOSE}")
        }
    };
    for (entity, mut waiting, mut message) in &mut messages {
        for (_, open) in waiting.blocks.iter_mut().filter(|it| it.0 == number) {
            open.get_or_insert_with(|| block.clone());
        }
        if waiting.blocks.iter().all(|(_, block)| block.is_some()) {
            attach(&mut message, &mut waiting.blocks);
            commands.entity(waiting.hold).despawn();
            commands.entity(entity).remove::<Waiting>();
        }
    }
}

/// `/refresh #142`: forgets the issue and loads it anew.
fn refresh(
    In(args): In<CommandArgs>,
    running: Query<(Entity, &Lookup)>,
    mut issues: ResMut<Issues>,
    mut lookups: Lookups,
    mut notices: MessageWriter<Notice>,
) {
    let numbers = references(&args.args);
    if numbers.is_empty() {
        let why = "/refresh needs an issue, such as #142";
        notices.write(Notice::error(args.agent, why));
    }
    for number in numbers {
        issues.0.retain(|(known, _)| *known != number);
        // One on its way may bring what the issue was before.
        for (lookup, _) in running.iter().filter(|(_, it)| it.0 == number) {
            lookups.commands.entity(lookup).despawn();
        }
        lookups.start(number);
    }
}

/// An issue as an attached file, which no view takes for the user's words.
fn loaded_block(number: u64, issue: &Issue) -> String {
    let Issue { title, state, body } = issue;
    format!("{FILE_OPEN}#{number}\">\n#{number} {title} ({state})\n\n{body}\n{FILE_CLOSE}")
}

/// Puts the blocks after what the user typed.
fn attach(message: &mut Incoming, blocks: &mut Vec<(u64, Option<String>)>) {
    for (number, block) in blocks.drain(..) {
        message.parts.push(MessagePart::Attachment(Attachment {
            label: format!("#{number}"),
            content: UserContent::text(block.unwrap_or_default()),
        }));
    }
}

/// The issues `text` names outside code, each once, in order.
fn references(text: &str) -> Vec<u64> {
    let mut found = Vec::new();
    let prose = without_fences(text);
    let mut rest = prose.as_str();
    while let Some((before, after)) = rest.split_once('`') {
        named(before, &mut found);
        // A code span ends at as many backticks as it starts with.
        let code = after.trim_start_matches('`');
        let ticks = "`".repeat(1 + after.len() - code.len());
        rest = code.split_once(&ticks).map_or(code, |(_, after)| after);
    }
    named(rest, &mut found);
    found
}

/// `text` without its fenced blocks.
fn without_fences(text: &str) -> String {
    let mut fence = None;
    let mut prose = String::new();
    for line in text.lines() {
        let start = line.trim_start();
        let marks = ["```", "~~~"].into_iter().find(|it| start.starts_with(it));
        match (fence, marks) {
            (None, None) => {
                prose.push_str(line);
                prose.push('\n');
            }
            (None, Some(_)) => fence = marks,
            (Some(_), _) if fence == marks => fence = None,
            (Some(_), _) => {}
        }
    }
    prose
}

/// Adds the issues that `prose` names, such as `#142` but not `C#4` or `#4a`.
fn named(prose: &str, found: &mut Vec<u64>) {
    let is_word = |letter: char| letter.is_alphanumeric() || "_#&".contains(letter);
    for (at, _) in prose.match_indices('#') {
        let (before, after) = prose.split_at(at);
        let after = after.strip_prefix('#').unwrap_or_default();
        let rest = after.trim_start_matches(|letter: char| letter.is_ascii_digit());
        if !before.ends_with(is_word)
            && !rest.starts_with(is_word)
            && let Some(Ok(number)) = after.strip_suffix(rest).map(str::parse)
            && !found.contains(&number)
        {
            found.push(number);
        }
    }
}

#[cfg(test)]
mod tests;
