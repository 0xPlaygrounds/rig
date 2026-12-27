//! How long a tool call may take. Then nobody knows what became of it: the model is told so,
//! and goes on. The call is not stopped. If it still ends, that is told too, as a message.

use std::time::Duration;

use bevy_ecs::prelude::*;
use bevy_time::DelayedCommandsExt;

use crate::agent::Conversation;
use crate::calls::CallRecord;
use crate::stage::{ForAgent, Settled, Started, moved};
use crate::tasks::{Wake, time_is_up};
use crate::tools::{OriginalCall, ToolDef, ToolRequest};
use crate::turn::{BackgroundResult, Detached, report};
use rig_core::conversation::CallRef;
use rig_core::tool::ToolResult;

/// On a tool: how long each of its calls may take from its start.
#[derive(Component, Clone, Copy, Debug)]
pub struct TimeLimit(pub Duration);

/// How long a stopped call of a tool that
/// [`FinishesAfterStop`](super::tools::FinishesAfterStop) may go on, where its tool has no
/// [`TimeLimit`]. A guess.
pub const FINISH_WITHIN: Duration = Duration::from_secs(60);

/// The limit of the tool `name`.
pub(crate) fn of(world: &mut World, name: &str) -> Option<Duration> {
    let mut tools = world.query::<(&ToolDef, &TimeLimit)>();
    let mut tools = tools.iter(world);
    let named = tools.find(|(def, _)| def.0.name == *name);
    named.map(|(_, limit)| limit.0)
}

/// On a call that has taken longer than its [`TimeLimit`] and may still end.
#[derive(Component, Clone, Copy, Debug)]
#[component(on_insert = moved::<Overdue>)]
pub struct Overdue;

/// On an [`Overdue`] call whose model was promised its result before, and now told that nobody
/// knows.
#[derive(Component)]
pub(crate) struct Reported;

/// Looks at each call of a limited tool again when its time is up.
pub(crate) fn watch(
    started: On<Add<Started>>,
    calls: Query<&ToolRequest>,
    tools: Query<(&ToolDef, &TimeLimit)>,
    mut commands: Commands,
) {
    let call = started.entity;
    let Ok(request) = calls.get(call) else {
        return;
    };
    let name = &request.call.function.name;
    let limit = tools.iter().find(|(def, _)| def.0.name == *name);
    if let Some((_, &TimeLimit(limit))) = limit {
        let look = move |world: &mut World| overdue(world, call, limit);
        commands.delayed().duration(limit).queue(look);
    }
}

fn overdue(world: &mut World, call: Entity, limit: Duration) {
    // It was stopped, and went on.
    time_is_up(world, call, limit);
    let Ok(entity) = world.get_entity(call) else {
        return;
    };
    let Some(agent) = entity.get::<ForAgent>().map(|agent| agent.0) else {
        return;
    };
    if entity.contains::<Settled>() {
        return;
    }
    let left = entity.get::<Detached>().map(|left| left.calls.clone());
    let own = entity.get::<OriginalCall>().map(|own| vec![own.at]);
    let calls = left.or(own).unwrap_or_default();
    if let Some(mut record) = world.get_mut::<CallRecord>(agent) {
        let why = format!("It gave no answer in {} seconds.", limit.as_secs_f32());
        calls.iter().for_each(|at| record.gives_up(*at, &why));
    }
    world.entity_mut(call).insert(Overdue);
    if let Some(wake) = world.get_resource::<Wake>() {
        wake.wake();
    }
}

/// Tells the agent of each call it was promised that nobody knows what became of it.
pub(crate) fn report_overdue(
    calls: Query<
        (Entity, &ToolRequest, &Detached),
        (With<Overdue>, Without<Settled>, Without<Reported>),
    >,
    mut agents: Query<(&mut Conversation, &mut CallRecord)>,
    mut commands: Commands,
) {
    for (entity, request, left) in &calls {
        let agent = left.agent();
        let Ok((mut conversation, mut record)) = agents.get_mut(agent) else {
            continue;
        };
        commands.entity(entity).insert(Reported);
        let calls: Vec<CallRef> = left.calls.clone();
        let Some(says) = calls.iter().find_map(|at| record.says(*at)) else {
            continue;
        };
        record.settle(&mut conversation);
        let name = request.call.function.name.as_str();
        let result = ToolResult::success(says.into());
        let how = "has not answered in time";
        let message = report(name, &left.receipts(), how, Some(&result), None, None);
        commands.spawn((message, ForAgent(agent), BackgroundResult { agent, calls }));
    }
}
