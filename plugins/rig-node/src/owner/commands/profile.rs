//! The agent's title and its model, using the same changes as the terminal.
use super::*;
use rig_harness::rig_core::catalog::ModelStatus;

pub(super) fn rename(world: &mut World, entity: Entity, name: &str, session: bool) -> Reply {
    if session {
        if name.trim().is_empty() {
            return invalid("Give the new session name.");
        }
        return run(world, entity, &format!("/name {name}"));
    }
    match rig_harness::agent_title::rename(world, entity, name) {
        Ok(name) => Reply::Command(json!({"ok":{"name":name}})),
        Err(why) => invalid(&why.to_string()),
    }
}

pub(super) fn options(world: &World, entity: Entity) -> Reply {
    let model = world.get::<ModelChoice>(entity).map(|choice| &choice.0);
    let models: Vec<_> = world
        .get_resource::<Models>()
        .into_iter()
        .flat_map(|all| all.0.statuses())
        .filter(|(_, status)| matches!(status, ModelStatus::Usable | ModelStatus::Checking))
        .map(|(spec, _)| spec.reference())
        .collect();
    let connection = world.get::<Connection>(entity);
    let efforts: Vec<_> = connection
        .into_iter()
        .flat_map(|current| current.spec.reasoning.choices())
        .map(|choice| json!({"name":choice.name,"label":choice.label()}))
        .collect();
    let effort = connection.map(|current| {
        current
            .spec
            .reasoning
            .name_of(world.get::<ReasoningSetting>(entity).and_then(|s| s.0))
    });
    Reply::Command(json!({"ok":{"model":model,"models":models,"effort":effort,"efforts":efforts}}))
}

pub(super) fn change(
    world: &mut World,
    entity: Entity,
    model: Option<&str>,
    effort: Option<&str>,
) -> Reply {
    // Effort names depend on the model actually connected after a change.
    let (name, value) = match (model, effort) {
        (Some(value), None) => ("model", value),
        (None, Some(value)) => ("effort", value),
        _ => return invalid("Change the model or its effort, one at a time."),
    };
    if value.trim().is_empty() {
        return invalid("Choose a value.");
    }
    run(world, entity, &format!("/{name} {value}"))
}
