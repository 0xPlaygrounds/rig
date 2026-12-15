use super::{on, shown};
use crate::agent_picker::{AgentPickerPlugin, Evidence, TeamFact, TeamLabel};
use crate::subagents::{Awaiting, Awaits, Request};
use rig_core::Model;
use rig_core::completion::Message;
use rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_ecs::model::ModelChoice;
use rig_ecs::prelude::{AgentId, App, Author, Conversation, Effect, Entity, ForAgent, RequestId};
use rig_ecs::spawn::spawn_root;
use rig_harness::pick::PickPlugin;
use rig_harness_test_support::{Ended, MemoryStore, deliver, press, reply, run_until, tui_view};
use rig_tui::{ShowAgent, TuiTestScreen};

fn terminal(app: &mut App) {
    app.insert_resource(TuiTestScreen::new(120, 32));
    tui_view(app);
    app.add_plugins((PickPlugin, AgentPickerPlugin));
}

fn start(app: &mut App) {
    app.finish();
    app.cleanup();
    app.update();
}

fn screen(app: &App) -> String {
    app.world().resource::<TuiTestScreen>().rows().join("\n")
}

#[track_caller]
fn enter(app: &mut App, keys: &str, expected: &str) {
    press(app, keys);
    press(app, "enter");
    app.update();
    let view = screen(app);
    assert!(view.contains(expected), "expected {expected}: {view}");
}

fn agent(app: &mut App, id: &str) -> Entity {
    spawn_root(
        app.world_mut(),
        (AgentId(id.into()), ModelChoice("test/model".into())),
    )
    .id()
}

#[test]
fn the_overview_follows_work_without_taking_over_the_conversation() {
    use rig_ecs::prelude::{On, ResMut, Resource, StopTurn};
    #[derive(Resource, Default)]
    struct Stops(usize);
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    app.init_resource::<Stops>()
        .add_observer(|_: On<StopTurn>, mut stops: ResMut<Stops>| stops.0 += 1);
    let lead = agent(&mut app, "lead");
    let reviewer = agent(&mut app, "reviewer");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    app.world_mut()
        .entity_mut(lead)
        .insert(Awaiting(vec![Request {
            id: RequestId("lead:m3/2".into()),
            to: AgentId("reviewer".into()),
        }]));
    enter(&mut app, "/ t e a m", "Team overview");
    let first = screen(&app);
    assert!(
        first.contains("reviewer") && first.contains("pending"),
        "{first}"
    );
    assert!(!first.contains("waits for"));
    app.world_mut()
        .entity_mut(lead)
        .insert(crate::subagents::Lifecycle::Working);
    let wait = app
        .world_mut()
        .spawn((Effect::default(), ForAgent(lead), Awaits(reviewer)))
        .id();
    app.update();
    let waiting = screen(&app);
    assert!(
        waiting.contains("waits for reviewer") && waiting.contains("1 running"),
        "{waiting}"
    );
    press(&mut app, "down enter");
    assert_eq!(shown(&app), Some(lead));
    app.world_mut().despawn(wait);
    app.update();
    assert!(!screen(&app).contains("waits for"));
    press(&mut app, "esc");
    app.update();
    assert!(!screen(&app).contains("Team overview"));
    assert_eq!(shown(&app), Some(lead));
    assert!(app.world().get::<Awaiting>(lead).is_some());
    assert_eq!(app.world().resource::<Stops>().0, 0);
    use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
    let mut repeat = KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE);
    repeat.kind = KeyEventKind::Repeat;
    app.world_mut()
        .resource_mut::<rig_tui::PendingInput>()
        .0
        .push(rig_tui::KeyInput::Event(Event::Key(repeat)));
    app.update();
    assert_eq!(
        app.world().resource::<Stops>().0,
        0,
        "holding Esc must not stop the team"
    );
    press(&mut app, "esc");
    assert_eq!(app.world().resource::<Stops>().0, 1);
}

#[test]
fn the_overview_covers_the_conversation_even_after_resize() {
    use rig_tui::ratatui::layout::Rect;
    use rig_tui::{PanelCanvas, Placement, TuiPanel};
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    enter(&mut app, "/ t e a m", "Team overview");
    for (width, height) in [(132, 38), (72, 18)] {
        app.world_mut()
            .resource_mut::<TuiTestScreen>()
            .resize(width, height);
        app.update();
        let world = app.world_mut();
        let terminal = Rect::new(0, 0, width, height);
        let area = world
            .query::<(&TuiPanel, &PanelCanvas)>()
            .iter(world)
            .find(|(panel, _)| matches!(panel.placement, Placement::Over { .. }))
            .map(|(_, canvas)| canvas.area());
        assert_eq!(
            area,
            Some(terminal),
            "chat must not show through at the edges"
        );
    }
}

#[test]
fn a_dense_overview_reserves_the_live_wait_path_before_unrelated_traffic() {
    use rig_core::message::{ToolCall, ToolFunction, ToolName};
    use rig_ecs::prelude::{Started, ToolRequest};
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let reviewer = agent(&mut app, "review");
    let solver = agent(&mut app, "solver");
    let other = agent(&mut app, "viewer");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    app.world_mut()
        .resource_mut::<TuiTestScreen>()
        .resize(80, 18);
    for i in 0..40 {
        let side = agent(&mut app, &format!("side{i}"));
        app.world_mut()
            .spawn((Effect::default(), ForAgent(side), Awaits(other)));
    }
    let task = ToolName::new("task");
    assert!(task.is_ok());
    let Ok(name) = task else { return };
    let call = ToolCall::from_wire(
        "review",
        ToolFunction::new(name, serde_json::json!({"join":true})),
    );
    // This represents an open program call, not a new model action at the gate.
    app.world_mut().spawn((
        ToolRequest { call },
        Effect::default(),
        ForAgent(lead),
        Awaits(reviewer),
        Started {
            at: std::time::SystemTime::now(),
        },
    ));
    let wait = app
        .world_mut()
        .spawn((Effect::default(), ForAgent(reviewer), Awaits(solver)))
        .id();
    enter(
        &mut app,
        "/ t e a m",
        "lead waits for review · final report",
    );
    let before = screen(&app);
    assert!(
        before.contains("review waits for solver · message") && before.contains("more agents"),
        "{before}"
    );
    app.world_mut().spawn(TeamFact {
        from: reviewer,
        to: other,
        relation: TeamFact::DECLARED_INPUT.into(),
        source: "test".into(),
        evidence: Evidence::Declared,
    });
    app.update();
    assert!(screen(&app).contains("review declared input from viewer"));
    for i in 0..12 {
        let source = app.world_mut().spawn(TeamLabel(format!("archive{i}"))).id();
        app.world_mut().spawn(TeamFact {
            from: source,
            to: lead,
            relation: "references".into(),
            source: "test".into(),
            evidence: Evidence::Declared,
        });
    }
    app.update();
    assert!(screen(&app).contains("review declared input from viewer"));
    app.world_mut().despawn(wait);
    app.update();
    let after = screen(&app);
    assert!(!after.contains("review waits for solver"), "{after}");
    assert!(
        after.contains("Last update") && after.contains("lead waits for review"),
        "{after}"
    );
    press(&mut app, "esc");
    assert_eq!(shown(&app), Some(lead));
}

#[test]
fn compact_team_keeps_the_active_leaf_of_an_overheight_branch() {
    use crate::subagents::Lifecycle;
    use rig_ecs::spawn::{AgentSpec, Origin, spawn};
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    app.world_mut()
        .resource_mut::<TuiTestScreen>()
        .resize(72, 14);
    let mut parent = lead;
    let mut chain = Vec::new();
    for i in 0..20 {
        let spec = AgentSpec {
            id: Some(AgentId(format!("step{i}"))),
            ..Default::default()
        };
        let child = spawn(app.world_mut(), Origin::ChildOf(parent), spec);
        assert!(child.is_ok(), "{child:?}");
        let Ok(id) = child else { return };
        chain.push((parent, id));
        parent = id;
    }
    app.world_mut()
        .entity_mut(parent)
        .insert(Lifecycle::Working);
    enter(&mut app, "/ t e a m", "Team overview");
    let side = agent(&mut app, "side");
    app.world_mut().entity_mut(side).insert(Lifecycle::Working);
    let mut links = chain.iter();
    for count in [0, 16, 4] {
        for &(from, to) in links.by_ref().take(count) {
            app.world_mut()
                .spawn((Effect::default(), ForAgent(from), Awaits(to)));
        }
        app.update();
        let view = screen(&app);
        assert!(
            view.lines()
                .any(|l| l.contains("side") && l.contains("working")),
            "{view}"
        );
        assert!(
            view.lines()
                .any(|l| l.contains("step19") && l.contains("working")),
            "{view}"
        );
    }
}

#[test]
fn compact_team_shows_status_before_a_title_can_clip_it() {
    use crate::subagents::Lifecycle;
    use rig_harness::prelude::AgentTitle;
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let helper = agent(&mut app, "helper");
    app.world_mut()
        .entity_mut(helper)
        .insert((Lifecycle::Working, AgentTitle("long title ".repeat(30))));
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    enter(&mut app, "/ t e a m", "Team overview");
    let view = screen(&app);
    assert!(
        view.lines()
            .any(|l| l.contains("helper") && l.contains("working")),
        "{view}"
    );
}

#[test]
fn the_last_column_uses_the_wire_gutter_and_marks_clipped_titles() {
    use rig_ecs::spawn::{AgentSpec, Origin, spawn};
    use rig_harness::prelude::AgentTitle;
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    let child = spawn(app.world_mut(), Origin::ChildOf(lead), AgentSpec::default());
    assert!(child.is_ok(), "{child:?}");
    let Ok(child) = child else { return };
    app.world_mut()
        .resource_mut::<TuiTestScreen>()
        .resize(72, 18);
    app.world_mut()
        .entity_mut(child)
        .insert(AgentTitle("Establish comparison".into()));
    enter(&mut app, "/ t e a m", "Team overview");
    let view = screen(&app);
    assert!(view.contains("Establish comparison"), "{view}");
    app.world_mut()
        .entity_mut(child)
        .insert(AgentTitle("測定".repeat(24)));
    app.update();
    let view = screen(&app);
    assert!(
        view.lines()
            .any(|line| line.contains('測') && line.trim_end().ends_with('…')),
        "{view}"
    );
}

#[test]
fn compact_team_keeps_the_primary_resumer_distinct_from_unrelated_waits() {
    use crate::subagents::Lifecycle;
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let helper = agent(&mut app, "helper");
    app.world_mut()
        .entity_mut(lead)
        .insert(Lifecycle::WaitingOn(helper));
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    for i in 0..30 {
        let side = agent(&mut app, &format!("side{i}"));
        app.world_mut()
            .spawn((Effect::default(), ForAgent(side), Awaits(helper)));
    }
    enter(&mut app, "/ t e a m", "possible resumer helper");
    assert!(!screen(&app).contains("lead waits for helper"));
}

#[test]
fn signal_view_disambiguates_wait_endpoints_with_matching_prefixes() {
    use crate::subagents::Lifecycle;
    use rig_harness::prelude::AgentTitle;
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let a = agent(&mut app, "reviewer-a");
    let b = agent(&mut app, "reviewer-b");
    for id in [a, b] {
        app.world_mut()
            .entity_mut(id)
            .insert(AgentTitle("Review".into()));
    }
    app.world_mut().entity_mut(b).insert(Lifecycle::Working);
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    app.world_mut()
        .spawn((Effect::default(), ForAgent(lead), Awaits(b)));
    enter(&mut app, "/ t e a m", "Team overview");
    let view = screen(&app);
    assert!(
        view.contains("reviewer-a")
            && view
                .lines()
                .any(|l| l.contains("waits for reviewer-b") && l.contains("working")),
        "{view}"
    );
    assert!(!view.contains("waits for reviewer-a"));
}

#[test]
fn signal_view_preserves_public_claim_and_direction_before_long_titles() {
    use rig_harness::prelude::AgentTitle;
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let reader = agent(&mut app, "reader");
    let source = agent(&mut app, "source");
    app.world_mut()
        .entity_mut(reader)
        .insert(AgentTitle("Long title ".repeat(25)));
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: reader });
    app.world_mut()
        .resource_mut::<TuiTestScreen>()
        .resize(72, 16);
    app.world_mut().spawn(TeamFact {
        from: reader,
        to: source,
        relation: TeamFact::DECLARED_INPUT.into(),
        source: "not part of overview".into(),
        evidence: Evidence::Declared,
    });
    enter(&mut app, "/ t e a m", "Team overview");
    let view = screen(&app);
    assert!(view.contains("reader declared input from source"), "{view}");
    assert!(!view.contains("not part of overview"));
}

#[test]
fn a_busy_target_stays_in_a_crowded_wait_band() {
    use crate::subagents::Lifecycle;
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let mut targets: Vec<_> = (0..12)
        .map(|i| agent(&mut app, &format!("peer{i}")))
        .collect();
    targets.sort();
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    app.world_mut()
        .resource_mut::<TuiTestScreen>()
        .resize(72, 14);
    for &target in &targets {
        app.world_mut()
            .spawn((Effect::default(), ForAgent(lead), Awaits(target)));
    }
    if let Some(&last) = targets.last() {
        app.world_mut().entity_mut(last).insert(Lifecycle::Working);
    }
    enter(&mut app, "/ t e a m", "Team overview");
    let view = screen(&app);
    assert!(
        view.lines()
            .any(|line| line.contains("lead waits for") && line.contains("working")),
        "{view}"
    );
}

#[test]
fn removing_a_wait_does_not_announce_an_unchanged_wait() {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let mut targets = [agent(&mut app, "left"), agent(&mut app, "right")];
    targets.sort();
    let [first, second] = targets;
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    let call = app
        .world_mut()
        .spawn((Effect::default(), ForAgent(lead), Awaits(first)))
        .id();
    app.world_mut()
        .spawn((Effect::default(), ForAgent(lead), Awaits(second)));
    enter(&mut app, "/ t e a m", "waits for");
    app.world_mut().despawn(call);
    app.update();
    let view = screen(&app);
    let removed = app.world().get::<AgentId>(first).map(AgentId::short);
    assert!(
        view.lines().any(|l| l.contains("Last update")
            && l.contains("no longer shown")
            && removed.is_some_and(|id| l.contains(id))),
        "{view}"
    );
}

#[test]
fn signal_view_names_the_new_wait_when_only_the_target_changes() {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let old = agent(&mut app, "first");
    let next = agent(&mut app, "second");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    let call = app
        .world_mut()
        .spawn((Effect::default(), ForAgent(lead), Awaits(old)))
        .id();
    enter(&mut app, "/ t e a m", "waits for first");
    app.world_mut().entity_mut(call).insert(Awaits(next));
    app.update();
    let view = screen(&app);
    assert!(
        view.lines()
            .any(|l| l.contains("Last update") && l.contains("second")),
        "{view}"
    );
    assert!(!view.contains("waits for first"));
}

#[test]
fn an_editable_question_is_not_hidden_by_the_overview() {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    enter(&mut app, "/ t e a m", "Team overview");
    let question = rig_harness::ask::Ask::new("Scope?").initial("first draft");
    app.world_mut().spawn((question, ForAgent(lead)));
    app.update();
    let view = screen(&app);
    assert!(
        view.contains("first draft") && !view.contains("Team overview"),
        "{view}"
    );
}

#[test]
fn the_overview_frames_nested_work_and_folds_idle_branches_without_exposing_reports() {
    use crate::subagents::Lifecycle;
    use rig_ecs::spawn::{AgentSpec, Origin, spawn};
    use rig_harness::prelude::AgentTitle;

    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    enter(&mut app, "/ t e a m", "Team overview");
    let mut parent = lead;
    for title in ["Review", "Verify"] {
        let child = spawn(
            app.world_mut(),
            Origin::ChildOf(parent),
            AgentSpec::default(),
        );
        assert!(child.is_ok(), "{child:?}");
        let Ok(id) = child else { return };
        app.world_mut()
            .entity_mut(id)
            .insert((AgentTitle(title.into()), Lifecycle::Working));
        parent = id;
    }
    app.update();
    let view = screen(&app);
    assert!(
        view.contains("Review") && view.contains("Verify") && view.contains("2 running"),
        "{view}"
    );
    let group = app.world_mut().spawn(TeamLabel("panel".into())).id();
    app.world_mut().spawn(TeamFact {
        from: group,
        to: parent,
        relation: "assigned".into(),
        source: "private location".into(),
        evidence: Evidence::Declared,
    });
    for i in 0..40 {
        agent(&mut app, &format!("idle-{i}"));
    }
    app.world_mut()
        .resource_mut::<TuiTestScreen>()
        .resize(72, 16);
    app.update();
    let dense = screen(&app);
    assert!(
        dense.contains("more agents") && dense.contains("Verify") && dense.contains("assigned"),
        "{dense}"
    );
    assert!(!dense.contains("private location"));
    app.world_mut()
        .entity_mut(parent)
        .insert(Lifecycle::Finished("private report".into()));
    app.update();
    let finished = screen(&app);
    assert!(!finished.contains("private report"));
    assert!(finished.contains("1 running"), "{finished}");
}

#[test]
fn a_wait_appears_and_clears_without_closing_the_request_or_the_view() {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let reviewer = agent(&mut app, "reviewer");
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    app.world_mut()
        .entity_mut(lead)
        .insert(Awaiting(vec![Request {
            id: RequestId("lead:m3/2".into()),
            to: AgentId("reviewer".into()),
        }]));
    enter(&mut app, "/ t e a m space i n s p e c t", "Live");
    enter(&mut app, "r e v i e w e r", "pending lead:m3/2");
    let check = |app: &App, waiting: bool| {
        let view = screen(app);
        assert!(
            view.lines()
                .any(|line| line.contains("← pending lead:m3/2") && line.contains("lead ·")),
            "{view}"
        );
        assert_eq!(view.contains("wait call"), waiting, "{view}");
        if waiting {
            assert!(
                view.lines().any(|line| line.contains("← wait call")
                    && line.contains("lead ·")
                    && line.contains("Awaits")),
                "{view}"
            );
        }
    };
    check(&app, false);
    let wait = app
        .world_mut()
        .spawn((Effect::default(), ForAgent(lead), Awaits(reviewer)))
        .id();
    app.update();
    check(&app, true);
    app.world_mut().despawn(wait);
    app.update();
    check(&app, false);
}

#[test]
fn follow_an_artifact_check_history_and_send_only_to_its_auditor() {
    let model = Model::from_stream_turns([reply("private finding"), reply("rechecked")]);
    let store = MemoryStore::default();
    let (mut app, wakes) = on(&store, &model);
    terminal(&mut app);
    let lead = agent(&mut app, "lead");
    let auditor = agent(&mut app, "auditor");
    app.add_plugins(move |app: &mut App| {
        let draft = app.world_mut().spawn(TeamLabel("blueprint".into())).id();
        app.world_mut().spawn(TeamFact {
            from: draft,
            to: auditor,
            relation: "audited by".into(),
            source: "registry:27".into(),
            evidence: Evidence::Observed,
        });
    });
    start(&mut app);
    app.world_mut().trigger(ShowAgent { entity: lead });
    deliver(
        &mut app,
        &wakes,
        Deliver::new(auditor, "private draft", DeliveryMode::Queue)
            .with_author(Author::agent("lead", Some(RequestId("lead:m7/1".into())))),
    );

    enter(&mut app, "/ t e a m space i n s p e c t", "blueprint");
    enter(&mut app, "b l u e p r i n t", "registry:27");
    let view = screen(&app);
    assert!(
        view.contains("→ plugin Observed · audited by · auditor"),
        "{view}"
    );
    enter(&mut app, "a u d i t e d", "auditor");
    enter(&mut app, "h i s t o r y", "lead:m7/1");
    let check_history = |app: &App| {
        let view = screen(app);
        assert!(
            view.lines().any(|line| line.contains("in auditor")
                && line.contains("from lead")
                && line.contains("lead:m7/1")),
            "{view}"
        );
        assert!(view.contains("reply"), "{view}");
    };
    check_history(&app);
    assert!(!screen(&app).contains("private"));
    assert_eq!(shown(&app), Some(lead));
    enter(&mut app, "b a c k", "Open live");
    enter(&mut app, "o p e n", "private finding");
    assert_eq!(shown(&app), Some(auditor));
    press(&mut app, "r e c h e c k enter");
    run_until(&mut app, &wakes, |world| {
        world.resource::<Ended>().0.len() >= 2
    });
    let conversation = app.world().get::<Conversation>(auditor);
    assert!(conversation.is_some(), "missing auditor");
    let Some(conversation) = conversation else {
        return;
    };
    assert!(
        conversation
            .entries()
            .any(|entry| entry.message == &Message::user("recheck"))
    );
    assert!(
        matches!(conversation.entries().next_back().map(|entry| entry.message), Some(Message::Assistant(reply)) if reply.text() == "rechecked")
    );
    assert!(
        app.world()
            .get::<Conversation>(lead)
            .is_some_and(|c| c.messages().is_empty())
    );
    app.update();
    drop(app);

    let (mut restored, _wakes) = on(&store, &model);
    terminal(&mut restored);
    start(&mut restored);
    enter(&mut restored, "/ t e a m space i n s p e c t", "History");
    assert!(!screen(&restored).contains("blueprint"));
    enter(&mut restored, "h i s t o r y", "lead:m7/1");
    check_history(&restored);
}
