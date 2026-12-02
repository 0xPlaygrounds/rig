use rig_core::effect::{Answered, EffectId, EffectKind};
use rig_harness_test_support::MemoryStore;
use rig_harness_test_support::app_on;

use super::*;

/// A record of effect `id`, a plugin's own of the kind `kind`, made by
/// the agent `agent` in its turn `turn`.
fn record(id: u64, agent: &str, kind: &str, turn: u64) -> EffectRecord {
    let kind = EffectKind::Custom {
        kind: kind.into(),
        payload: rig_core::serde_json::json!({ "id": id }),
    };
    let outcome = Ok(Answered::Custom {
        payload: rig_core::serde_json::Value::Null,
    });
    let mut record = EffectRecord::new(EffectId::from_raw(id), "plugin".into(), kind, outcome);
    record.scope = Some(agent.into());
    record.turn = Some(turn);
    record
}

/// The log is a file of the session's store, whatever keeps it.
#[test]
fn the_records_of_one_turn_of_an_agent_read_back_from_the_store() {
    let store = MemoryStore::default();
    let (mut app, _wakes) = app_on(&store);
    app.add_plugins((AgentPlugin, EffectLogPlugin));
    app.finish();
    app.update();
    let log = app.world().resource::<EffectLog>().clone();
    assert_eq!(log.read().map(|records| records.len()).ok(), Some(0));
    for record in [
        record(1, "a", "note", 0),
        record(2, "a", "subagent", 1),
        record(3, "a", "note", 1),
        record(4, "b", "note", 1),
    ] {
        app.world_mut().write_message(EffectRecorded(record));
    }
    app.update();

    let records = log.read().unwrap_or_default();
    let ids = |keep: fn(&EffectRecord) -> bool| {
        let kept = records.iter().filter(|record| keep(record));
        kept.map(|record| record.id.as_u64()).collect::<Vec<_>>()
    };
    fn turn(record: &EffectRecord) -> bool {
        record.scope.as_deref() == Some("a") && record.turn == Some(1)
    }
    assert_eq!(ids(turn), [2, 3]);
    assert_eq!(ids(|r| turn(r) && r.kind.name() == "subagent"), [2]);
    assert_eq!(ids(|record| record.turn == Some(1)), [2, 3, 4]);
    assert_eq!(ids(|_| true), [1, 2, 3, 4]);
    assert!(
        store
            .read_file(SESSION_EFFECT_LOG)
            .is_ok_and(|log| !log.is_empty())
    );
}

/// A session opened again numbers its effects after the highest id its log
/// holds, so no two records of the log share an id.
#[test]
fn a_reopened_session_numbers_its_effects_after_its_log() {
    let store = MemoryStore::default();
    {
        let (mut app, _wakes) = app_on(&store);
        app.add_plugins((AgentPlugin, EffectLogPlugin));
        app.finish();
        app.update();
        for id in [5, 9] {
            app.world_mut()
                .write_message(EffectRecorded(record(id, "a", "note", 0)));
        }
        app.update();
    }
    let (mut app, wakes) = app_on(&store);
    app.add_plugins((AgentPlugin, EffectLogPlugin));
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = rig_harness::rig_ecs::spawn::spawn_root(world, ()).id();
    world.trigger(Deliver::new(agent, "hello", DeliveryMode::Queue));
    let log = app.world().resource::<EffectLog>().clone();
    let more = |_: &World| log.read().is_ok_and(|records| records.len() > 2);
    rig_harness_test_support::run_until(&mut app, &wakes, more);
    let mut ids: Vec<u64> = log
        .read()
        .unwrap_or_default()
        .iter()
        .map(|record| record.id.as_u64())
        .collect();
    assert!(ids.len() > 2, "the new session recorded: {ids:?}");
    assert!(ids.iter().skip(2).all(|id| *id > 9), "{ids:?}");
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), log.read().map(|r| r.len()).unwrap_or_default());
}

/// A tool registered while the app runs is described in the log's header,
/// as the tools registered before it starts are.
#[test]
fn a_tool_registered_while_running_is_described_in_the_header() {
    use rig_core::completion::ToolDefinition;
    use rig_core::message::ToolName;

    let store = MemoryStore::default();
    let (mut app, _wakes) = app_on(&store);
    app.add_plugins((AgentPlugin, EffectLogPlugin));
    app.finish();
    app.update();
    let late = ToolName::new("late").into_iter().map(|name| {
        ToolDef(
            ToolDefinition::new(name, "registered late", rig_core::serde_json::json!({})).into(),
        )
    });
    app.world_mut().spawn_batch(late);
    app.world_mut()
        .write_message(EffectRecorded(record(1, "a", "note", 0)));
    app.update();

    let header = jsonl::read_session(&store).map(|log| log.header);
    let keys: Vec<String> = header
        .iter()
        .flat_map(|header| &header.handlers)
        .map(|handler| handler.key.to_string())
        .collect();
    assert!(keys.contains(&"tool:late".to_owned()), "{keys:?}");
}

/// A resumed session's calls show what they started in the terminal view:
/// the log is read back once, off the main thread, and sent to it.
#[cfg(feature = "tui")]
#[test]
fn a_resumed_session_sends_its_log_to_the_terminal_view() {
    use rig_harness::prelude::Front;
    use rig_harness_test_support::{Collected, collect, run_until};
    use rig_tui::PastEffects;

    let store = MemoryStore::default();
    let (mut before, _wakes) = app_on(&store);
    before.add_plugins((AgentPlugin, SessionLogPlugin, EffectLogPlugin));
    before.finish();
    before.update();
    for record in [record(1, "a", "note", 0), record(2, "a", "subagent", 0)] {
        before.world_mut().write_message(EffectRecorded(record));
    }
    before.update();
    drop(before);

    let (mut app, wakes) = app_on(&store);
    // The view's front, taking this headless run.
    app.add_front(Front::new(rig_tui::FRONT).headless())
        .add_message::<PastEffects>()
        .add_plugins((AgentPlugin, SessionLogPlugin, EffectLogPlugin));
    collect::<PastEffects>(&mut app);
    app.finish();
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Collected<PastEffects>>().0.is_empty()
    });
    let sent = &app.world().resource::<Collected<PastEffects>>().0;
    let counts: Vec<usize> = sent.iter().map(PastEffects::len).collect();
    assert_eq!(counts, [2]);
}
