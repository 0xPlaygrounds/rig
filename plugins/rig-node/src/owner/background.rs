//! Last report and its age, including repeats of the same line.
use super::*;
use serde_json::{Value, json};
use std::time::SystemTime;

#[derive(Component)]
struct Printed(SystemTime);

pub(super) fn install(app: &mut App) {
    app.add_systems(PostUpdate, note);
}

fn note(
    calls: Query<Entity, (With<ToolRequest>, Changed<ToolProgress>, Without<Settled>)>,
    mut commands: Commands,
) {
    for call in &calls {
        commands.entity(call).try_insert(Printed(SystemTime::now()));
    }
}

fn age(at: SystemTime) -> u64 {
    at.elapsed().unwrap_or_default().as_secs()
}

fn report(label: &str, since: Option<SystemTime>, heard: &Heard) -> Value {
    let (ago, line, failing) = match heard {
        Heard::Nothing => (None, String::new(), false),
        Heard::Said(at, text) => (Some(age(*at)), work::tail(text, 256), false),
        Heard::Failing(at, text) => (Some(age(*at)), work::tail(text, 256), true),
    };
    json!({"label":work::tail(label, 256), "elapsed":since.map(age), "age":ago, "line":line, "failing":failing})
}

pub(super) fn read(world: &World, agent: Entity) -> Value {
    let mut rows = Vec::new();
    let mut omitted = 0;
    for task in world
        .get::<AgentWork>(agent)
        .into_iter()
        .flat_map(AgentWork::iter)
    {
        let Ok(task) = world.get_entity(task) else {
            continue;
        };
        let row = if let Some(wait) = task.get::<Waited>() {
            report(&wait.label, Some(wait.since), &wait.heard)
        } else if task.contains::<Detached>()
            && !task.contains::<Outcome>()
            && !task.contains::<Settled>()
            && !task.contains::<SupersededBy>()
            && let Some(request) = task.get::<ToolRequest>()
        {
            let function = &request.call.function;
            let label = function
                .arguments
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or(function.name.as_str());
            let heard = task
                .get::<ToolProgress>()
                .zip(task.get::<Printed>())
                .map_or(Heard::Nothing, |(line, at)| {
                    Heard::Said(at.0, work::tail(&line.0, 256))
                });
            report(label, task.get::<Started>().map(|s| s.at), &heard)
        } else {
            continue;
        };
        if rows.len() < 32 {
            rows.push(row)
        } else {
            omitted += 1;
        }
    }
    json!({"rows":rows, "omitted":omitted})
}
