use super::*;

fn more(first: &str, id: &str, text: &str) -> Op {
    Op::Submit {
        id: id.into(),
        attached: Vec::new(),
        continues: Some(first.into()),
        text: text.into(),
        from: Origin::Person,
        queue: false,
    }
}

fn hold_first(
    calls: Query<Entity, (ReadyToStart, With<TurnCall>)>,
    mut held: Local<bool>,
    mut commands: Commands,
) {
    if !*held && let Some(call) = calls.iter().next() {
        *held = true;
        commands.spawn(HoldOf(call));
        commands.entity(call).insert(Partial {
            text: "half an answer".into(),
            ..Default::default()
        });
    }
}

#[test]
fn a_cut_before_any_tool_restarts_with_two_entries_and_no_partial_answer() {
    let store = MemoryStore::default();
    let model = Model::from_stream_turns([reply("joined")]);
    let mut rig = Running::start(&store, &model, &Runs::default());
    rig.app
        .add_systems(AgentPass, hold_first.in_set(Stage::Gate));
    let first = submit("a", "The quick fox");
    let second = more("a", "b", "jumps high");
    rig.take(first.clone());
    rig.says("half an answer");
    rig.take(second.clone());
    let rows = rig.says("joined");
    let agent = rig.entity();
    let log = need(rig.app.world().get::<Conversation>(agent), "log");
    let entries: Vec<_> = log
        .entries()
        .filter_map(|entry| entry.message.rag_text())
        .collect();
    assert_eq!(entries, ["The quick fox", "jumps high"], "{rows:?}");
    assert_eq!(log.entries().len(), 3);
    assert_eq!(log.turns().count(), 2);
    let sent = told(&model);
    assert!(
        sent.contains("The quick fox")
            && sent.contains("jumps high")
            && !sent.contains("half an answer"),
        "{sent}"
    );
    drop(rig);
    let mut restored = Running::start(&store, &model, &Runs::default());
    restored.take(first);
    restored.take(second);
    assert_eq!(requests(&model), 1);
    assert_eq!(
        restored.ask(more("another", "b", "jumps high")),
        Reply::Rejected(Reject::Conflict)
    );
    let rows = restored.rows();
    for part in ["a", "b"] {
        assert_eq!(
            rows.iter()
                .filter(|r| r.sent.as_deref() == Some(part))
                .count(),
            1
        );
    }
}

#[test]
fn a_tool_that_began_is_not_stopped_or_repeated() {
    let (mut rig, model) = Running::of("hang");
    rig.take(submit("one", "run once"));
    rig.until("started", |rows| statuses(rows) == [CallStatus::Running]);
    let next = more("one", "two", "with this detail");
    rig.take(next.clone());
    rig.take(next);
    let rows = rig.says("finished");
    assert_eq!(statuses(&rows), [CallStatus::Running]);
    assert!(told(&model).contains("This continues my earlier message."));
    rig.runs.1.store(true, Ordering::SeqCst);
    let rows = rig.says("and more");
    assert_eq!(statuses(&rows), [CallStatus::Done]);
    assert_eq!(rig.runs.0.load(Ordering::SeqCst), 1);
    assert_eq!(
        rows.iter()
            .filter(|r| r.sent.as_deref() == Some("two"))
            .count(),
        1
    );
}

#[test]
fn a_proposed_tool_held_before_start_is_not_a_started_tool() {
    let (mut rig, model) = Running::of("work");
    let hold = |calls: Query<Entity, (ReadyToStart, With<ToolRequest>)>, mut commands: Commands| {
        for call in &calls {
            commands.spawn(HoldOf(call));
        }
    };
    rig.app.add_systems(AgentPass, hold.in_set(Stage::Gate));
    rig.take(submit("a", "paint the gate"));
    rig.until("proposal", |rows| statuses(rows) == [CallStatus::Waiting]);
    rig.take(more("a", "b", "bright green"));
    rig.take(more("a", "b", "bright green"));
    let rows = rig.says("finished");
    assert_eq!(rig.runs.0.load(Ordering::SeqCst), 0);
    let last = serde_json::to_string(&model.requests().last()).unwrap_or_default();
    assert!(
        !last.contains("Not run") && last.contains("bright green"),
        "{rows:?}"
    );
    assert_eq!(
        rows.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
        ["paint the gate", "bright green", "finished"]
    );
}

#[test]
fn a_late_or_unknown_continuation_is_steering_and_not_a_second_copy() {
    let model = Model::from_stream_turns([reply("done"), reply("next")]);
    let mut rig = Running::start(&MemoryStore::default(), &model, &Runs::default());
    let first = submit("same", "first");
    assert!(
        !serde_json::to_string(&first)
            .unwrap_or_default()
            .contains("continues")
    );
    rig.take(first);
    rig.says("done");
    let next = more("same", "b", "second");
    rig.take(next.clone());
    let rows = rig.says("next");
    rig.take(next);
    assert_eq!(requests(&model), 2);
    assert!(
        rows.iter()
            .any(|r| r.text == "[This continues my earlier message.]\nsecond")
    );
}

#[test]
fn a_different_peer_cannot_interrupt_even_with_the_same_id() {
    let model = Model::from_stream_turns([reply("never")]);
    let mut rig = Running::start(&MemoryStore::default(), &model, &Runs::default());
    rig.app
        .add_systems(AgentPass, hold_first.in_set(Stage::Gate));
    rig.take(submit("one", "a thought"));
    rig.says("half an answer");
    let next = more("one", "two", "a guess");
    assert!(matches!(rig.ask_as("tablet", next), Reply::Accepted { .. }));
    let rows = rig.rows();
    assert!(rows.iter().any(|r| r.text == "half an answer"));
    assert!(
        rows.iter().any(
            |r| r.text == "[This continues my earlier message.]\na guess"
                && r.kind == RowKind::Waiting
        ),
        "{rows:?}"
    );
    assert_eq!(requests(&model), 0);
}

#[test]
fn the_tool_still_counts_after_its_entity_is_gone() {
    let (mut rig, model) = Running::of("work");
    let hold = |calls: Query<Entity, (ReadyToStart, With<TurnCall>)>,
                runs: Res<Runs>,
                held: Local<bool>,
                commands: Commands| {
        if runs.0.load(Ordering::SeqCst) > 0 {
            hold_first(calls, held, commands);
        }
    };
    rig.app.add_systems(AgentPass, hold.in_set(Stage::Gate));
    rig.take(submit("one", "do work"));
    rig.says("half an answer");
    rig.take(more("one", "two", "a late detail"));
    let rows = rig.rows();
    assert_eq!(statuses(&rows), [CallStatus::Done]);
    assert_eq!(requests(&model), 1);
    assert!(rows.iter().any(|r| r.text == "half an answer"));
    assert!(
        rows.iter()
            .any(|r| r.text == "[This continues my earlier message.]\na late detail")
    );
}
