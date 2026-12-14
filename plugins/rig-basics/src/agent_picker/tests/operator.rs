use super::{on, shown};
use crate::agent_picker::{AgentPickerPlugin, Evidence, TeamFact, TeamLabel};
use crate::subagents::{Awaiting, Awaits, Request};
use rig_core::completion::Message;
use rig_core::test_utils::MockCompletionModel;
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
fn a_wait_appears_and_clears_without_closing_the_request_or_the_view() {
    let model = MockCompletionModel::from_stream_turns([reply("unused")]);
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
    enter(&mut app, "/ t e a m", "Live");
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
    let model =
        MockCompletionModel::from_stream_turns([reply("private finding"), reply("rechecked")]);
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

    enter(&mut app, "/ t e a m", "blueprint");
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
    enter(&mut restored, "/ t e a m", "History");
    assert!(!screen(&restored).contains("blueprint"));
    enter(&mut restored, "h i s t o r y", "lead:m7/1");
    check_history(&restored);
}
