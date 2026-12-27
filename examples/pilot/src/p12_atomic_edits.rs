//! All-or-nothing edits: two or more `edit` and `write` calls of one reply
//! are a group. They run one after another on an overlay of the files, which
//! is written out once all succeeded.
//!
//! The kernel starts none of them. A second edit of a file would wait until
//! the first is settled, and the first must not settle before the group is
//! done. So the plugin holds the calls, runs their tools itself, and answers
//! each.

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bevy_tasks::{IoTaskPool, TaskPool};
use rig_harness::prelude::*;
use rig_harness::rig_core::effect::EffectKind;
use rig_harness::rig_core::serve::serve_inline_with;
use rig_harness::rig_core::tool::{ChangeKind, FileChange, PublishedContext, content_hash};
use rig_harness::rig_tools::overlay::Overlay;
use rig_harness::rig_tools::workspace::Workspace;
use rig_harness::rig_tools::{Edit, MAX_FILE_BYTES, Seen, Write};

/// Who the plugin decides as.
const NAME: &str = "atomic-edits";

/// The changing calls of a reply, on an entity of its own.
#[derive(Component)]
struct Group {
    turn: Entity,
    size: usize,
    disk: Arc<Disk>,
}

/// On a call: its group.
#[derive(Component)]
#[relationship(relationship_target = Members)]
struct MemberOf(Entity);

/// On a group: its calls, in the reply's order.
#[derive(Component)]
#[relationship_target(relationship = MemberOf)]
struct Members(Vec<Entity>);

/// On a group whose calls are answered.
#[derive(Component)]
struct Over;

/// On a call held for its group, and on the hold.
#[derive(Component)]
struct Grouped;

/// On a call that another plugin refused: what that did to its group.
#[derive(Component)]
struct Blamed(String);

/// What a group's run left: each call's answer, or why nothing was kept.
struct Ran(Result<Vec<Answered>, String>);

type Answered = (Entity, Outcome, Option<Published>);

/// Makes all file changes of a reply, or none.
#[derive(Default)]
pub struct AtomicEditsPlugin;

impl Plugin for AtomicEditsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            AgentPass,
            (
                gather.in_set(GateSystems::FromRecord),
                (hold, run).chain().in_set(GateSystems::After),
                blame.in_set(ReviewSystems::Edit),
            ),
        )
        .add_observer(ran)
        .add_observer(stopped)
        .add_observer(let_go)
        .add_observer(forget);
    }
}

/// What a call of a group that failed says.
fn nothing_kept(why: &str) -> String {
    format!("Nothing was kept of the edits and writes of this reply. {why}")
}

fn label(ToolRequest { call }: &ToolRequest) -> String {
    let path = call.function.arguments.get("path");
    let path = path.and_then(|it| it.as_str()).unwrap_or_default();
    format!("`{} {path}`", call.function.name.as_str())
}

/// Makes a group of the changing calls of each new reply. No gate sees a
/// call that waits for an earlier one, so their waits are lifted for one
/// pass: a gate that refuses one does so before any runs.
fn gather(
    calls: Query<
        (Entity, &ToolRequest, &Effect, &CallOf, &ForAgent),
        (
            ToolCalls,
            With<InReply>,
            With<CallPlace>,
            Without<MemberOf>,
            Without<Settled>,
            Without<SupersededBy>,
            Without<Interrupted>,
        ),
    >,
    agents: Query<&FilesSeen>,
    workspace: Res<ProjectWorkspace>,
    mut commands: Commands,
) {
    let mut replies = BTreeMap::<_, Vec<_>>::new();
    for (call, request, effect, &CallOf(turn), &ForAgent(agent)) in &calls {
        if [Edit::NAME, Write::NAME].contains(&request.call.function.name.as_str()) {
            let reply = replies.entry((turn, effect.parent, agent)).or_default();
            reply.push((effect.id(), call));
        }
    }
    for ((turn, _, agent), mut calls) in replies {
        let (Ok(FilesSeen(seen)), 2..) = (agents.get(agent), calls.len()) else {
            continue;
        };
        calls.sort_unstable();
        let calls: Vec<_> = calls.into_iter().map(|(_, call)| call).collect();
        let disk = Disk {
            workspace: workspace.0.clone(),
            seen: seen.clone(),
            state: Mutex::new(State::Open),
        };
        let group = Group {
            turn,
            size: calls.len(),
            disk: Arc::new(disk),
        };
        commands.spawn(group).add_related::<MemberOf>(&calls);
        for call in calls {
            commands.entity(call).remove::<Waiting>();
        }
    }
}

/// Keeps the kernel from starting what no gate decided.
fn hold(
    calls: Query<(Entity, &Decision), (With<MemberOf>, Without<Grouped>, Without<Outcome>)>,
    mut commands: Commands,
) {
    for (call, decision) in &calls {
        if !decision.is_decided() {
            commands.entity(call).insert(Grouped);
            let name = Name::new("waits for the reply's other changes");
            commands.spawn((name, Grouped, HoldOf(call)));
        }
    }
}

/// Runs each group that no other plugin holds and whose turn it is, or
/// answers it if one of its calls was refused.
fn run(
    groups: Query<(Entity, &Group, &Members), (Without<Running>, Without<Over>)>,
    mut decisions: Query<&mut Decision, ToolCalls>,
    calls: Query<(
        &ToolRequest,
        &Effect,
        &Footprint,
        &CallPlace,
        Option<&Outcome>,
        Option<&Holds>,
    )>,
    others: Query<
        (&Effect, &Footprint, &CallOf, Has<Waiting>),
        (With<ToolRequest>, Without<MemberOf>, Without<Settled>),
    >,
    tools: PerCallTools,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    for (group, Group { turn, disk, .. }, members) in &groups {
        let mut todo = Vec::new();
        let mut refused = None;
        for call in members.iter() {
            let Ok(item) = calls.get(call) else {
                continue;
            };
            let decision = decisions.get(call).ok();
            let answer = item.4.or_else(|| decision.and_then(Decision::get));
            match answer.map(Outcome::tool_result) {
                None => todo.push((call, item)),
                Some(result) if result.is_success() => {}
                Some(result) => {
                    let why = result.output().render();
                    refused.get_or_insert((call, format!("{}: {why}", label(item.0))));
                }
            }
        }
        if let Some((cause, why)) = refused {
            let why = nothing_kept(&why);
            for (call, _) in todo {
                if let Ok(mut decision) = decisions.get_mut(call) {
                    let refused = Outcome::refused(why.clone());
                    decision.decide(Decider::plugin(NAME), refused);
                }
            }
            disk.close();
            commands.entity(cause).insert(Blamed(why));
            commands.entity(group).insert(Over);
            continue;
        }
        let (Some((_, first)), Some((_, last))) = (todo.first(), todo.last()) else {
            commands.entity(group).insert(Over);
            continue;
        };
        // What stands between the group's calls and waits for one of them
        // comes after the group; the rest before.
        let (first, last) = (first.1.id(), last.1.id());
        let reply = todo.first().and_then(|(_, item)| item.1.parent);
        let comes_first = others.iter().any(|(effect, touches, of, waits)| {
            let before = effect.id() < first || (effect.id() < last && !waits);
            let of_reply = of.0 == *turn && effect.parent == reply;
            let mut touched = todo.iter().map(|(_, item)| &item.2.0);
            of_reply && before && touched.any(|it| it.conflicts_with(&touches.0))
        });
        let held = |holds: Option<&Holds>| holds.is_some_and(|holds| holds.len() > 1);
        if comes_first || todo.iter().any(|(_, item)| held(item.5)) {
            continue;
        }
        let overlay = Arc::new(Overlay::new(disk.workspace.clone()));
        let seen = disk.seen.fork();
        let steps = todo
            .iter()
            .filter_map(|(call, (request, _, _, place, ..))| {
                let place = CallPlace {
                    workspace: overlay.clone(),
                    seen: Some(seen.clone()),
                    ..(*place).clone()
                };
                let handler = tools.build(request.call.function.name.as_str(), place)?;
                Some((*call, (*request).clone(), handler))
            });
        let work = change_all(steps.collect(), overlay, disk.clone());
        let pool = IoTaskPool::get_or_init(TaskPool::default);
        let running = Running::spawn(pool, &wake, work);
        commands.entity(group).insert(running);
    }
}

/// Runs the calls on the overlay, up to the first that fails, then writes
/// what they made to the disk.
async fn change_all(
    calls: Vec<(Entity, ToolRequest, CallHandler)>,
    overlay: Arc<Overlay>,
    disk: Arc<Disk>,
) -> Ran {
    let mut answers = Vec::new();
    for (call, request, CallHandler(handler)) in calls {
        let facts = PublishedContext::new();
        let scope: Arc<dyn Any + Send + Sync> = facts.clone();
        let kind = EffectKind::from(&request.call);
        let outcome = Outcome(serve_inline_with(&handler.0, kind, vec![scope]).await);
        let result = outcome.tool_result();
        if !result.is_success() {
            let why = result.output().render();
            return Ran(Err(format!("{}: {why}", label(&request))));
        }
        let facts = facts.take().map(|it| Published(it.into_result_context()));
        answers.push((call, outcome, facts));
    }
    let written = blocking(move || disk.write(&overlay).map_err(ToolExecutionError::other));
    let written = written.await;
    Ran(match written {
        Ok(()) => Ok(answers),
        Err(why) => Err(why.message().to_owned()),
    })
}

/// Answers the calls of a group that ran.
fn ran(
    done: On<Add<Done<Ran>>>,
    groups: Query<(&Done<Ran>, &Group, &Members)>,
    mut decisions: Query<&mut Decision>,
    mut commands: Commands,
) {
    let Ok((Done(Ran(ran)), group, members)) = groups.get(done.entity) else {
        return;
    };
    commands.entity(done.entity).insert(Over);
    let mut decide = |call: Entity, outcome: Outcome| {
        if let Ok(mut decision) = decisions.get_mut(call) {
            decision.decide(Decider::plugin(NAME), outcome);
        }
    };
    match ran {
        Ok(answers) => {
            for (call, outcome, published) in answers {
                if let Some(published) = published {
                    commands.entity(*call).insert(published.clone());
                }
                decide(*call, outcome.clone());
            }
        }
        Err(why) => {
            group.disk.close();
            for call in members.iter() {
                decide(call, Outcome::refused(nothing_kept(why)));
            }
        }
    }
}

/// A call another plugin refused says what became of the group too.
fn blame(mut calls: Query<(Entity, &Blamed, &mut Outcome), ReadyToSettle>, mut commands: Commands) {
    for (call, Blamed(why), mut outcome) in &mut calls {
        *outcome = Outcome::refused(why.clone());
        commands.entity(call).remove::<Blamed>();
    }
}

/// When a turn ends before every call of a group is settled, as by a stop,
/// takes the group's changes back, and has its calls say so.
fn stopped(
    ended: On<Add<TurnOutcome>>,
    turns: Query<&TurnOutcome>,
    groups: Query<(Entity, &Group, &Members)>,
    settled: Query<(), With<Settled>>,
    mut calls: Query<(&mut Decision, Option<&mut Outcome>)>,
    mut commands: Commands,
) {
    if let Ok(TurnOutcome::Answered(_)) | Err(_) = turns.get(ended.entity) {
        return;
    }
    for (entity, group, members) in &groups {
        // The model may have read the results of calls that are gone.
        let read = members.len() < group.size;
        let done = members.iter().all(|call| settled.contains(call));
        if group.turn != ended.entity || read || done {
            continue;
        }
        let Some(left) = group.disk.take_back() else {
            continue;
        };
        commands.entity(entity).insert(Over).remove::<Running>();
        let why = nothing_kept(&format!("The turn was stopped.{left}"));
        for call in members.iter() {
            commands.entity(call).remove::<Published>();
            let Ok((mut decision, outcome)) = calls.get_mut(call) else {
                continue;
            };
            let refused = Outcome::refused(why.clone());
            match outcome {
                Some(mut outcome) => *outcome = refused,
                None => {
                    decision.decide(Decider::plugin(NAME), refused);
                }
            }
        }
    }
}

/// An answered call is held no longer.
fn let_go(
    answered: On<Add<Outcome>>,
    calls: Query<&Holds>,
    ours: Query<(), With<Grouped>>,
    mut commands: Commands,
) {
    let holds = calls.get(answered.entity).into_iter().flat_map(Holds::iter);
    for hold in holds.filter(|hold| ours.contains(*hold)) {
        commands.entity(hold).try_despawn();
    }
}

/// A group goes with its last call.
fn forget(gone: On<Remove<Members>>, mut commands: Commands) {
    commands.entity(gone.entity).try_despawn();
}

/// The files a group changes. The lock is held while they are written, so a
/// stop comes before that or after it.
struct Disk {
    workspace: Arc<dyn Workspace>,
    /// What the agent knows of its files.
    seen: Seen,
    state: Mutex<State>,
}

enum State {
    Open,
    Written(Vec<FileChange>),
    /// Nothing is written any more.
    Closed,
}

impl Disk {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn close(&self) {
        *self.state() = State::Closed;
    }

    /// Writes what `overlay` holds: all of it, or nothing and why.
    fn write(&self, overlay: &Overlay) -> Result<(), String> {
        let mut state = self.state();
        if !matches!(*state, State::Open) {
            return Err("The turn was stopped.".to_owned());
        }
        let mut done = Vec::new();
        for change in overlay.changes() {
            let path = Path::new(&change.path);
            let before = change.before.as_ref().and_then(|it| it.hash.as_ref());
            let made = overlay.read(path, u64::MAX);
            let put = made.and_then(|it| self.workspace.write_if(path, &it.bytes, before));
            let why = match put {
                Ok(None) => {
                    done.push(change);
                    continue;
                }
                Ok(Some(_)) => "something else changed it meanwhile".to_owned(),
                Err(why) => why.to_string(),
            };
            let left = self.restore(&done);
            return Err(format!("{}: {why}.{left}", change.path));
        }
        for change in &done {
            if let Some(text) = change.after_text() {
                self.seen.saw_whole(Path::new(&change.path), &text);
            }
        }
        *state = State::Written(done);
        Ok(())
    }

    /// Takes back what was written and keeps the rest from being: what to
    /// say of files left alone, or `None` if the group was closed already.
    fn take_back(&self) -> Option<String> {
        match std::mem::replace(&mut *self.state(), State::Closed) {
            State::Closed => None,
            State::Open => Some(String::new()),
            State::Written(changes) => Some(self.restore(&changes)),
        }
    }

    /// Puts the files back as they were, but those changed since: what to
    /// say of these.
    fn restore(&self, changes: &[FileChange]) -> String {
        let left = changes.iter().rev().filter(|change| !self.put_back(change));
        let left: Vec<_> = left.map(|change| change.path.as_str()).collect();
        match left.is_empty() {
            true => String::new(),
            false => format!(
                " Not put back, as something else changed it since: {}.",
                left.join(", ")
            ),
        }
    }

    fn put_back(&self, change: &FileChange) -> bool {
        let path = Path::new(&change.path);
        let after = change.after.as_ref().and_then(|it| it.hash.as_ref());
        if change.kind == ChangeKind::Created {
            let now = self.workspace.read(path, MAX_FILE_BYTES);
            let ours = now.is_ok_and(|now| Some(&content_hash(&now.bytes)) == after);
            self.seen.forget(path);
            return ours && self.workspace.remove(path).is_ok();
        }
        let Some(before) = &change.before_text else {
            return false;
        };
        let put = self.workspace.write_if(path, before.as_bytes(), after);
        let put = matches!(put, Ok(None));
        if put {
            self.seen.saw_whole(path, before);
        }
        put
    }
}

#[cfg(test)]
mod tests;
