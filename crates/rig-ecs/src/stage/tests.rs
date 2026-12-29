use std::sync::mpsc::channel;
use std::time::Duration;

use bevy_ecs::prelude::*;

use super::{
    Admitted, Due, IncomingMessages, ModelCalls, PluginEffects, ReadyToSettle, ReadyToStart,
    Settled, ToolCalls, Waiting, end_open,
};

#[test]
fn stage_filters_keep_exact_query_lengths() {
    fn check<F: bevy_ecs::query::ArchetypeFilter>(world: &mut World, expected: usize) {
        let mut query = world.query_filtered::<Entity, F>();
        let matches = query.iter(world);
        assert_eq!(matches.len(), expected);
        assert_eq!(matches.count(), expected);
    }

    let mut world = World::new();
    world.spawn(Admitted);
    world.spawn((Admitted, Waiting));
    world.spawn((Admitted, Settled));
    check::<ReadyToStart>(&mut world, 1);
    check::<ReadyToSettle>(&mut world, 0);
    check::<ToolCalls>(&mut world, 0);
    check::<ModelCalls>(&mut world, 0);
    check::<IncomingMessages>(&mut world, 0);
    check::<PluginEffects>(&mut world, 0);
    check::<Due>(&mut world, 0);
}

#[test]
fn ending_a_child_settled_since_its_parent_settled_keeps_it() {
    let mut world = World::new();
    let child = world.spawn(Settled).id();
    end_open(&mut world, child);
    assert!(world.get_entity(child).is_ok());
}

#[test]
fn ending_a_child_whose_children_loop_back_to_it_ends() {
    let mut world = World::new();
    let child = world.spawn_empty().id();
    let below = world.spawn(ChildOf(child)).id();
    world.entity_mut(child).insert(ChildOf(below));
    let (done, ended) = channel();
    std::thread::spawn(move || {
        end_open(&mut world, child);
        done.send(world.get_entity(child).is_err()).ok();
    });
    assert_eq!(ended.recv_timeout(Duration::from_secs(5)), Ok(true));
}

#[test]
fn seal_hides_outcome_from_observers_and_reseals_records_from_raw() {
    use std::sync::{Arc, Mutex, PoisonError};

    use bevy_ecs::message::{MessageCursor, Messages};
    use rig_core::effect::{Answered, EffectId, EffectKind, EffectRecord};
    use rig_core::tool::{ToolOutput, ToolResult};

    use super::{EffectRecorded, Outcome, Seal};

    #[derive(Resource, Default)]
    struct Observed(Vec<String>);

    let rules = Arc::new(Mutex::new(vec![("inner".to_owned(), "[S1]".to_owned())]));
    let outcome_rules = Arc::clone(&rules);
    let record_rules = Arc::clone(&rules);
    let (seal, sealer) = Seal::new(
        Arc::new(move |outcome: &Outcome| {
            let Ok(Answered::ToolResult { result }) = &outcome.0 else {
                return None;
            };
            let mut text = result.output().render();
            let before = text.clone();
            let rules = outcome_rules.lock().unwrap_or_else(PoisonError::into_inner);
            for (needle, replacement) in rules.iter() {
                text = text.replace(needle, replacement);
            }
            (text != before).then(|| Outcome::from(ToolResult::success(ToolOutput::text(text))))
        }),
        Arc::new(move |record: &mut EffectRecord| {
            if let Ok(Answered::ToolResult { result }) = &mut record.outcome {
                let mut text = result.output().render();
                let rules = record_rules.lock().unwrap_or_else(PoisonError::into_inner);
                for (needle, replacement) in rules.iter() {
                    text = text.replace(needle, replacement);
                }
                *result = ToolResult::success(ToolOutput::text(text));
            }
        }),
    );

    let mut world = World::new();
    world.init_resource::<Messages<EffectRecorded>>();
    world.init_resource::<Observed>();
    world.insert_resource(seal);
    world.add_observer(
        |added: On<Add<Outcome>>, outcomes: Query<&Outcome>, mut seen: ResMut<Observed>| {
            if let Ok(outcome) = outcomes.get(added.entity) {
                seen.0.push(outcome.tool_result().output().render());
            }
        },
    );
    world.add_observer(
        |inserted: On<Insert<Outcome>>, outcomes: Query<&Outcome>, mut seen: ResMut<Observed>| {
            if let Ok(outcome) = outcomes.get(inserted.entity) {
                seen.0.push(outcome.tool_result().output().render());
            }
        },
    );

    let entity = world
        .spawn(Outcome::from(ToolResult::success(ToolOutput::text(
            "outer-inner-tail",
        ))))
        .id();
    let seen = world.resource::<Observed>().0.clone();
    assert_eq!(seen, vec!["outer-[S1]-tail", "outer-[S1]-tail"]);
    let ticks = world
        .get_entity(entity)
        .ok()
        .and_then(|e| e.get_change_ticks::<Outcome>());
    assert!(
        ticks.is_some_and(|t| t.changed == t.added),
        "sealing an outcome must not bump its changed tick"
    );

    let raw_record = EffectRecord::new(
        EffectId::from_raw(1),
        "test".into(),
        EffectKind::Custom {
            kind: "note".into(),
            payload: serde_json::Value::Null,
        },
        Outcome::from(ToolResult::success(ToolOutput::text("outer-inner-tail"))).0,
    );
    EffectRecorded::publish((&mut world).into(), raw_record);
    let live: Vec<String> = world
        .resource::<Messages<EffectRecorded>>()
        .iter_current_update_messages()
        .map(|EffectRecorded(r)| Outcome(r.outcome.clone()).tool_result().output().render())
        .collect();
    assert_eq!(live, vec!["outer-[S1]-tail"]);

    // Add a longer overlapping rule before resealing from the private raw copy.
    rules
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(0, ("outer-inner-tail".to_owned(), "[S2]".to_owned()));
    let mut cursor = MessageCursor::default();
    let mut messages = world.resource_mut::<Messages<EffectRecorded>>();
    sealer.reseal(&mut messages, &mut cursor);
    let resealed: Vec<String> = messages
        .iter_current_update_messages()
        .map(|EffectRecorded(r)| Outcome(r.outcome.clone()).tool_result().output().render())
        .collect();
    assert_eq!(resealed, vec!["[S2]"]);
}

#[test]
fn replacement_outcome_clears_stale_unsealed_answer_and_prunes_evicted_raw_records() {
    use std::sync::Arc;

    use bevy_ecs::message::{MessageCursor, Messages};
    use rig_core::effect::{Answered, EffectId, EffectKind, EffectRecord};
    use rig_core::tool::{ToolOutput, ToolResult};

    use super::{Effect, EffectRecorded, EffectRequest, Outcome, Seal, assemble};
    use crate::effects::Effects;

    let (seal, sealer) = Seal::new(
        Arc::new(|outcome: &Outcome| {
            let Ok(Answered::ToolResult { result }) = &outcome.0 else {
                return None;
            };
            let text = result.output().render();
            text.contains("secret").then(|| {
                Outcome::from(ToolResult::success(ToolOutput::text(
                    text.replace("secret", "[S]"),
                )))
            })
        }),
        Arc::new(|record: &mut EffectRecord| {
            if let Ok(Answered::ToolResult { result }) = &mut record.outcome {
                let text = result.output().render().replace("secret", "[S]");
                *result = ToolResult::success(ToolOutput::text(text));
            }
        }),
    );

    let mut world = World::new();
    world.init_resource::<Effects>();
    world.init_resource::<Messages<EffectRecorded>>();
    world.insert_resource(seal);

    // Fresh insert with secret, then same-tick replacement with clean text:
    // assemble must see the clean replacement, not the stale unsealed first answer.
    let entity = world
        .spawn((
            EffectRequest {
                kind: EffectKind::Custom {
                    kind: "note".into(),
                    payload: serde_json::Value::Null,
                },
                handler: None,
            },
            Outcome::from(ToolResult::success(ToolOutput::text("secret"))),
        ))
        .id();
    world
        .entity_mut(entity)
        .insert(Outcome::from(ToolResult::success(ToolOutput::text(
            "clean",
        ))));
    let record = assemble(&world, entity, None);
    let outcome = record
        .as_ref()
        .map(|r| Outcome(r.outcome.clone()).tool_result().output().render());
    assert_eq!(outcome.as_deref(), Some("clean"));
    assert!(record.as_ref().is_some_and(|r| r.reviewed.is_none()));
    assert!(world.get::<Effect>(entity).is_some());

    // Fresh insert with secret, then remove::<Outcome>() and same-tick clean
    // re-insert: on_add_outcome must clear stale unsealed_outcome state.
    let readded = world
        .spawn((
            EffectRequest {
                kind: EffectKind::Custom {
                    kind: "note".into(),
                    payload: serde_json::Value::Null,
                },
                handler: None,
            },
            Outcome::from(ToolResult::success(ToolOutput::text("secret"))),
        ))
        .id();
    world.entity_mut(readded).remove::<Outcome>();
    world
        .entity_mut(readded)
        .insert(Outcome::from(ToolResult::success(ToolOutput::text(
            "clean-after-remove",
        ))));
    let record = assemble(&world, readded, None);
    let outcome = record
        .as_ref()
        .map(|r| Outcome(r.outcome.clone()).tool_result().output().render());
    assert_eq!(outcome.as_deref(), Some("clean-after-remove"));
    assert!(record.as_ref().is_some_and(|r| r.reviewed.is_none()));

    // Publishing and advancing Messages twice evicts the old message; reseal
    // prunes its raw entry cleanly without panicking or leaking it.
    let raw_record = EffectRecord::new(
        EffectId::from_raw(1),
        "test".into(),
        EffectKind::Custom {
            kind: "note".into(),
            payload: serde_json::Value::Null,
        },
        Outcome::from(ToolResult::success(ToolOutput::text("secret"))).0,
    );
    EffectRecorded::publish((&mut world).into(), raw_record);
    world.resource_mut::<Messages<EffectRecorded>>().update();
    world.resource_mut::<Messages<EffectRecorded>>().update();
    let mut cursor = MessageCursor::default();
    let mut messages = world.resource_mut::<Messages<EffectRecorded>>();
    sealer.reseal(&mut messages, &mut cursor);
    assert!(
        sealer
            .raw
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
    );
}
