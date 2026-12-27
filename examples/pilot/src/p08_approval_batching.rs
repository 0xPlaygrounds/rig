//! Approval batching: the calls of one reply that match a rule of
//! `[approval_batching]` are asked about in one question, a ticked line per
//! call. What stays ticked runs, the rest is refused with the user's note.
//!
//! ```toml
//! [approval_batching]
//! rules = [{ tool = "shell", text = "rm *" }]
//! ```

use std::collections::BTreeMap;

use bevy_ecs::query::QueryFilter;
use rig_harness::prelude::*;

/// Who the plugin decides as.
const NAME: &str = "approval-batching";

/// `[approval_batching]` in `settings.toml`.
#[derive(Resource, serde::Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Approvals {
    rules: Vec<Rule>,
}

/// Which calls need the user's yes: those of `tool` with an argument that
/// reads as `text`, in which a `*` stands for anything.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Rule {
    tool: String,
    text: String,
}

impl Approvals {
    fn cover(&self, ToolRequest { call }: &ToolRequest) -> bool {
        let function = &call.function;
        self.rules.iter().any(|rule| {
            let mut texts = function.arguments.values().filter_map(|it| it.as_str());
            rule.tool == function.name.as_str() && texts.any(|text| fits(&rule.text, text))
        })
    }
}

fn fits(pattern: &str, text: &str) -> bool {
    let Some((start, after)) = pattern.split_once('*') else {
        return pattern == text;
    };
    text.strip_prefix(start).is_some_and(|rest| {
        let mut ends = (0..=rest.len()).filter_map(|at| rest.get(at..));
        ends.any(|end| fits(after, end))
    })
}

/// A call that is not started, nor looked at by this plugin.
#[derive(QueryFilter)]
struct New {
    _calls: ToolCalls,
    _admitted: With<Admitted>,
    _seen: Without<Seen>,
    _started: Without<Started>,
    _answered: Without<Outcome>,
    _superseded: Without<SupersededBy>,
    _interrupted: Without<Interrupted>,
}

/// On a call the plugin holds or held.
#[derive(Component)]
struct Seen;

/// On the plugin's hold on a call: a child of the question that shows the
/// call, once there is one.
#[derive(Component)]
struct Unapproved;

/// On a question.
#[derive(Component)]
struct Batch;

/// Asks once about all calls of a reply that need the user's yes.
#[derive(Default)]
pub struct ApprovalBatchingPlugin;

impl Plugin for ApprovalBatchingPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<Approvals>("approval_batching")
            .add_systems(AgentPass, show_to_gates.in_set(GateSystems::FromRecord))
            .add_systems(
                AgentPass,
                (answered, hold, ask).chain().in_set(GateSystems::After),
            )
            .add_observer(let_go)
            .add_observer(close);
    }
}

/// No gate sees a call that waits for an earlier one of its reply. So that
/// each can refuse it before the user is asked, its wait is lifted for one
/// pass; it does not start in that pass, and the kernel puts the wait back.
fn show_to_gates(
    calls: Query<(Entity, &ToolRequest), (New, With<Waiting>)>,
    approvals: Res<Approvals>,
    mut commands: Commands,
) {
    for (call, request) in &calls {
        if approvals.cover(request) {
            commands.entity(call).remove::<Waiting>();
        }
    }
}

/// Holds each call that needs a yes and that no gate decided.
fn hold(
    mut calls: Query<(Entity, &ToolRequest, &ForAgent, &mut Decision), New>,
    approvals: Res<Approvals>,
    answerers: Answerers,
    mut commands: Commands,
) {
    for (call, request, &ForAgent(agent), mut decision) in &mut calls {
        if decision.is_decided() || !approvals.cover(request) {
            continue;
        }
        if !answerers.can_answer(Some(agent)) {
            let why = "it needs the user's approval, and nobody is there to give it";
            decision.decide(Decider::plugin(NAME), Outcome::refused(why));
            continue;
        }
        commands.entity(call).insert(Seen);
        commands.spawn((Name::new("waits for approval"), Unapproved, HoldOf(call)));
    }
}

/// Unless a question is open, asks about the oldest reply whose calls no
/// other plugin holds: it may still refuse them.
fn ask(
    open: Query<(), (With<Batch>, Without<Outcome>)>,
    holds: Query<(Entity, &HoldOf), (With<Unapproved>, Without<ChildOf>)>,
    calls: Query<(&Effect, &ToolRequest, &ForAgent, &Decision, &Holds)>,
    mut commands: Commands,
) {
    if !open.is_empty() {
        return;
    }
    let mut replies = BTreeMap::<_, Vec<_>>::new();
    for (hold, &HoldOf(call)) in &holds {
        // One refused in this pass has its answer only at Start.
        if let Ok((effect, request, &ForAgent(agent), decision, held_by)) = calls.get(call)
            && !decision.is_decided()
        {
            let reply = replies.entry((effect.parent, agent)).or_default();
            reply.push((effect.id(), request, hold, held_by.len()));
        }
    }
    let ours_alone = |calls: &Vec<(_, _, _, usize)>| calls.iter().all(|it| it.3 == 1);
    let next = replies.into_iter().find(|(_, calls)| ours_alone(calls));
    let Some(((_, agent), mut calls)) = next else {
        return;
    };
    calls.sort_unstable_by_key(|(id, ..)| *id);
    let mut question = Ask::new("Run these calls?")
        .body("Those not ticked are denied. A note goes to the model.")
        .multiple()
        .free_text();
    for (id, ToolRequest { call }, ..) in &calls {
        let function = &call.function;
        let line = format!("{} {}", function.name.as_str(), function.raw_arguments());
        question = question.with(Choice::new(id.to_string(), line).checked());
    }
    let holds: Vec<_> = calls.iter().map(|(_, _, hold, _)| *hold).collect();
    let question = (question, Batch, ForAgent(agent));
    commands.spawn(question).add_children(&holds);
}

/// Lets the ticked calls of a question go and refuses the others.
fn answered(
    questions: Query<(&Outcome, &Children), (With<Batch>, Added<Outcome>)>,
    holds: Query<&HoldOf>,
    mut calls: Query<(&Effect, &mut Decision), ToolCalls>,
    mut commands: Commands,
) {
    for (outcome, shown) in &questions {
        let answer = Answer::of(outcome).unwrap_or_default();
        let note = answer.text.as_ref().map(|note| format!(": {note}"));
        let denied = format!("denied by user{}", note.unwrap_or_default());
        for hold in shown.iter() {
            let call = holds.get(hold).and_then(|held| calls.get_mut(held.0));
            let Ok((effect, mut decision)) = call else {
                continue;
            };
            if answer.is(&effect.id().to_string()) {
                commands.entity(hold).despawn();
            } else {
                decision.decide(Decider::Person, Outcome::refused(denied.clone()));
            }
        }
    }
}

/// A call that has its answer, from the user or another plugin, waits for
/// no approval.
fn let_go(
    answered: On<Add<Outcome>>,
    calls: Query<&Holds>,
    ours: Query<(), With<Unapproved>>,
    mut commands: Commands,
) {
    let holds = calls.get(answered.entity).into_iter().flat_map(Holds::iter);
    for hold in holds.filter(|hold| ours.contains(*hold)) {
        commands.entity(hold).try_despawn();
    }
}

/// Closes a question none of whose calls waits any more, as after a stop.
fn close(
    emptied: On<Remove<Children>>,
    open: Query<(), (With<Batch>, Without<Outcome>)>,
    mut commands: Commands,
) {
    if open.contains(emptied.entity) {
        commands.entity(emptied.entity).try_despawn();
    }
}

#[cfg(test)]
mod tests;
