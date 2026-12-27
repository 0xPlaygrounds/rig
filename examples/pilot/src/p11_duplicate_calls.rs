//! Duplicate calls: a call that only reads, asked for while an identical one
//! runs, waits for that one and gets its result. If there is none to share,
//! it runs after all.

use std::path::Path;

use rig_harness::prelude::*;
use rig_harness::rig_core::tool::FilesRead;
use serde_json::{Map, Value};

/// Who the plugin decides as.
const NAME: &str = "duplicate-calls";

/// On the hold of a call that waits for this identical one.
#[derive(Component)]
#[relationship(relationship_target = Twins)]
struct TwinOf(Entity);

/// On a call: the holds of those that wait for it. They go with it.
#[derive(Component)]
#[relationship_target(relationship = TwinOf, linked_spawn)]
struct Twins(Vec<Entity>);

/// Runs identical reading calls that overlap once.
#[derive(Default)]
pub struct DuplicateCallsPlugin;

impl Plugin for DuplicateCallsPlugin {
    fn build(&self, app: &mut App) {
        // After the gates, so that each call is judged for itself.
        app.add_systems(
            AgentPass,
            (let_run, join).chain().in_set(GateSystems::After),
        )
        .add_observer(share);
    }
}

/// What two identical calls have in common.
fn what<'a>(
    ToolRequest { call }: &'a ToolRequest,
    dir: Option<&'a WorkDir>,
) -> (&'a str, &'a Map<String, Value>, Option<&'a WorkDir>) {
    (call.function.name.as_str(), &call.function.arguments, dir)
}

/// Holds each reading call about to start whose twin runs, or is about to.
fn join(
    running: Query<
        (Entity, &ToolRequest, &Footprint, &ForAgent),
        (ToolCalls, With<Started>, Without<Outcome>),
    >,
    ready: Query<
        (
            Entity,
            &ToolRequest,
            &Footprint,
            &ForAgent,
            &Effect,
            &Decision,
        ),
        (ReadyToStart, ToolCalls),
    >,
    dirs: Query<&WorkDir>,
    mut commands: Commands,
) {
    let mut firsts: Vec<_> = running
        .iter()
        .filter(|(_, _, touches, _)| touches.0.reads_only())
        .map(|(call, request, _, agent)| (call, what(request, dirs.get(agent.0).ok())))
        .collect();
    let mut ready: Vec<_> = ready
        .iter()
        .filter(|(_, _, touches, _, _, decision)| touches.0.reads_only() && !decision.is_decided())
        .collect();
    ready.sort_unstable_by_key(|(.., effect, _)| effect.id());
    for (call, request, _, agent, ..) in ready {
        let what = what(request, dirs.get(agent.0).ok());
        if let Some(&(first, _)) = firsts.iter().find(|(_, it)| *it == what) {
            let name = Name::new("the same call runs already");
            commands.spawn((name, HoldOf(call), TwinOf(first)));
        } else {
            firsts.push((call, what));
        }
    }
}

/// Lets the twins of a call go that did not start after all, as when another
/// plugin holds it.
fn let_run(
    twins: Query<(Entity, &TwinOf)>,
    started: Query<(), With<Started>>,
    mut commands: Commands,
) {
    for (hold, &TwinOf(first)) in &twins {
        if !started.contains(first) {
            commands.entity(hold).despawn();
        }
    }
}

/// Gives the twins of a call its result as it comes, before any review of
/// it, as each has its own. Without one they are let go, and the next Gate
/// starts one of them.
fn share(
    answered: On<Add<Outcome>>,
    calls: Query<(&Outcome, Option<&Published>, &Twins, Has<Running>)>,
    holds: Query<&HoldOf>,
    mut twins: Query<(&ForAgent, &mut Decision)>,
    seen: Query<&FilesSeen>,
    mut commands: Commands,
) {
    let Ok((outcome, published, waiting, runs)) = calls.get(answered.entity) else {
        return;
    };
    // One that still runs was answered by a stop or a plugin.
    let shared = !runs && outcome.tool_result().is_success();
    for hold in waiting.iter() {
        commands.entity(hold).despawn();
        let Ok(&HoldOf(twin)) = holds.get(hold) else {
            continue;
        };
        let Ok((&ForAgent(agent), mut decision)) = twins.get_mut(twin) else {
            continue;
        };
        if !shared || !decision.decide(Decider::plugin(NAME), outcome.clone()) {
            continue;
        }
        let Some(published) = published else {
            continue;
        };
        commands.entity(twin).insert(published.clone());
        // The twin's agent knows the files as if it had read them.
        if let (Ok(Some(FilesRead(files))), Ok(FilesSeen(seen))) =
            (published.0.get(), seen.get(agent))
        {
            for file in files {
                seen.saw(Path::new(&file.path), file.hash);
            }
        }
    }
}

#[cfg(test)]
mod tests;
