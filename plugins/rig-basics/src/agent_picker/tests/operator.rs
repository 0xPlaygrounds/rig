use std::sync::mpsc::Receiver;

use super::{on, shown};
use crate::agent_picker::{AgentPickerPlugin, Evidence, TeamFact, TeamLabel};
use crate::subagents::{Awaiting, Awaits, Lifecycle, ReportBody, Request};
use crate::test_support::{need, need_ok};
use rig_core::Model;
use rig_core::completion::Message;
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_ecs::model::ModelChoice;
use rig_ecs::prelude::{AgentId, App, Author, Conversation, Effect, Entity, ForAgent, RequestId};
use rig_ecs::spawn::{AgentSpec, Origin, spawn, spawn_root};
use rig_harness::pick::PickPlugin;
use rig_harness::prelude::AgentTitle;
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

fn spawn_agent(app: &mut App, id: &str) -> Entity {
    spawn_root(
        app.world_mut(),
        (AgentId(id.into()), ModelChoice("test/model".into())),
    )
    .id()
}

struct TeamRig {
    app: App,
    wakes: Receiver<()>,
}

impl TeamRig {
    fn new<const N: usize>(ids: [&str; N]) -> (Self, [Entity; N]) {
        let model = Model::from_stream_turns([reply("unused")]);
        Self::with_setup(&MemoryStore::default(), &model, ids, |_, _| {})
    }

    fn with_setup<const N: usize>(
        store: &MemoryStore,
        model: &Model<MockScript, MockRuntime>,
        ids: [&str; N],
        setup: impl FnOnce(&mut App, [Entity; N]),
    ) -> (Self, [Entity; N]) {
        let (mut app, wakes) = on(store, model);
        terminal(&mut app);
        let agents = ids.map(|id| spawn_agent(&mut app, id));
        setup(&mut app, agents);
        start(&mut app);
        if let Some(&first) = agents.first() {
            app.world_mut().trigger(ShowAgent { entity: first });
        }
        (Self { app, wakes }, agents)
    }

    fn agent(&mut self, id: &str) -> Entity {
        spawn_agent(&mut self.app, id)
    }

    fn insert(&mut self, entity: Entity, bundle: impl bevy_ecs::prelude::Bundle) {
        self.app.world_mut().entity_mut(entity).insert(bundle);
    }

    fn await_call(&mut self, from: Entity, to: Entity) -> Entity {
        self.app
            .world_mut()
            .spawn((Effect::default(), ForAgent(from), Awaits(to)))
            .id()
    }

    fn fact(&mut self, from: Entity, to: Entity, relation: &str, source: &str, evidence: Evidence) {
        self.app.world_mut().spawn(TeamFact {
            from,
            to,
            relation: relation.into(),
            source: source.into(),
            evidence,
        });
    }

    fn resize(&mut self, width: u16, height: u16) {
        self.app
            .world_mut()
            .resource_mut::<TuiTestScreen>()
            .resize(width, height);
    }

    fn screen(&self) -> String {
        self.app
            .world()
            .resource::<TuiTestScreen>()
            .rows()
            .join("\n")
    }

    #[track_caller]
    fn enter(&mut self, keys: &str, expected: &str) {
        press(&mut self.app, keys);
        press(&mut self.app, "enter");
        self.app.update();
        let view = self.screen();
        assert!(view.contains(expected), "expected {expected}: {view}");
    }

    #[track_caller]
    fn open_team(&mut self) {
        self.enter("/ t e a m", "Team overview");
    }

    fn update(&mut self) {
        self.app.update();
    }
}

#[test]
fn the_overview_follows_work_without_taking_over_the_conversation() {
    use rig_ecs::prelude::{On, ResMut, Resource, StopTurn};
    use rig_tui::crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
    #[derive(Resource, Default)]
    struct Stops(usize);
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut rig, [lead, reviewer]) = TeamRig::with_setup(
        &MemoryStore::default(),
        &model,
        ["lead", "reviewer"],
        |app, _| {
            app.init_resource::<Stops>()
                .add_observer(|_: On<StopTurn>, mut stops: ResMut<Stops>| stops.0 += 1);
        },
    );
    rig.insert(
        lead,
        Awaiting(vec![Request {
            id: RequestId("lead:m3/2".into()),
            to: AgentId("reviewer".into()),
        }]),
    );
    rig.open_team();
    let first = rig.screen();
    assert!(
        first.contains("reviewer") && first.contains("pending"),
        "{first}"
    );
    assert!(!first.contains("waits for"));
    rig.insert(lead, Lifecycle::Working);
    let wait = rig.await_call(lead, reviewer);
    rig.update();
    let waiting = rig.screen();
    assert!(
        waiting.contains("waits for reviewer") && waiting.contains("1 running"),
        "{waiting}"
    );
    press(&mut rig.app, "down enter");
    assert_eq!(shown(&rig.app), Some(lead));
    rig.app.world_mut().despawn(wait);
    rig.update();
    assert!(!rig.screen().contains("waits for"));
    press(&mut rig.app, "esc");
    rig.update();
    assert!(!rig.screen().contains("Team overview"));
    assert_eq!(shown(&rig.app), Some(lead));
    assert!(rig.app.world().get::<Awaiting>(lead).is_some());
    assert_eq!(rig.app.world().resource::<Stops>().0, 0);
    let mut repeat = KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE);
    repeat.kind = KeyEventKind::Repeat;
    rig.app
        .world_mut()
        .resource_mut::<rig_tui::PendingInput>()
        .0
        .push(rig_tui::KeyInput::Event(Event::Key(repeat)));
    rig.update();
    assert_eq!(
        rig.app.world().resource::<Stops>().0,
        0,
        "holding Esc must not stop the team"
    );
    press(&mut rig.app, "esc");
    assert_eq!(rig.app.world().resource::<Stops>().0, 1);
}

#[test]
fn the_overview_covers_the_conversation_even_after_resize() {
    use rig_tui::ratatui::layout::Rect;
    use rig_tui::{PanelCanvas, Placement, TuiPanel};
    let (mut rig, [_lead]) = TeamRig::new(["lead"]);
    rig.open_team();
    for (width, height) in [(132, 38), (72, 18)] {
        rig.resize(width, height);
        rig.update();
        let world = rig.app.world_mut();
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
    let (mut rig, [lead, reviewer, solver, other]) =
        TeamRig::new(["lead", "review", "solver", "viewer"]);
    rig.resize(80, 18);
    for i in 0..40 {
        let side = rig.agent(&format!("side{i}"));
        rig.await_call(side, other);
    }
    let name = need_ok!(ToolName::new("wait"));
    let call = ToolCall::from_wire("review", ToolFunction::new(name, serde_json::json!({})));
    // This represents an open call, not a new model action at the gate.
    rig.app.world_mut().spawn((
        ToolRequest { call },
        Effect::default(),
        ForAgent(lead),
        Awaits(reviewer),
        Started {
            at: std::time::SystemTime::now(),
        },
    ));
    let wait = rig.await_call(reviewer, solver);
    rig.enter("/ t e a m", "lead waits for review · message");
    let before = rig.screen();
    assert!(
        before.contains("review waits for solver · message") && before.contains("more agents"),
        "{before}"
    );
    rig.fact(
        reviewer,
        other,
        TeamFact::DECLARED_INPUT,
        "test",
        Evidence::Declared,
    );
    rig.update();
    assert!(rig.screen().contains("review declared input from viewer"));
    for i in 0..12 {
        let source = rig
            .app
            .world_mut()
            .spawn(TeamLabel(format!("archive{i}")))
            .id();
        rig.fact(source, lead, "references", "test", Evidence::Declared);
    }
    rig.update();
    assert!(rig.screen().contains("review declared input from viewer"));
    rig.app.world_mut().despawn(wait);
    rig.update();
    let after = rig.screen();
    assert!(!after.contains("review waits for solver"), "{after}");
    assert!(
        after.contains("Last update") && after.contains("lead waits for review"),
        "{after}"
    );
    press(&mut rig.app, "esc");
    assert_eq!(shown(&rig.app), Some(lead));
}

#[test]
fn compact_team_keeps_the_active_leaf_of_an_overheight_branch() {
    let (mut rig, [lead]) = TeamRig::new(["lead"]);
    rig.resize(72, 14);
    let mut parent = lead;
    let mut chain = Vec::new();
    for i in 0..20 {
        let spec = AgentSpec {
            id: Some(AgentId(format!("step{i}"))),
            ..Default::default()
        };
        let id = need_ok!(spawn(rig.app.world_mut(), Origin::ChildOf(parent), spec));
        chain.push((parent, id));
        parent = id;
    }
    rig.insert(parent, Lifecycle::Working);
    rig.open_team();
    let side = rig.agent("side");
    rig.insert(side, Lifecycle::Working);
    let mut links = chain.iter();
    for count in [0, 16, 4] {
        for &(from, to) in links.by_ref().take(count) {
            rig.await_call(from, to);
        }
        rig.update();
        let view = rig.screen();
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
    let (mut rig, [_, helper]) = TeamRig::new(["lead", "helper"]);
    rig.insert(
        helper,
        (Lifecycle::Working, AgentTitle("long title ".repeat(30))),
    );
    rig.open_team();
    let view = rig.screen();
    assert!(
        view.lines()
            .any(|l| l.contains("helper") && l.contains("working")),
        "{view}"
    );
}

#[test]
fn the_last_column_uses_the_wire_gutter_and_marks_clipped_titles() {
    let (mut rig, [lead]) = TeamRig::new(["lead"]);
    let child = need_ok!(spawn(
        rig.app.world_mut(),
        Origin::ChildOf(lead),
        AgentSpec::default()
    ));
    rig.resize(72, 18);
    rig.insert(child, AgentTitle("Establish comparison".into()));
    rig.open_team();
    let view = rig.screen();
    assert!(view.contains("Establish comparison"), "{view}");
    rig.insert(child, AgentTitle("測定".repeat(24)));
    rig.update();
    let view = rig.screen();
    assert!(
        view.lines()
            .any(|line| line.contains('測') && line.trim_end().ends_with('…')),
        "{view}"
    );
}

#[test]
fn compact_team_keeps_the_primary_resumer_distinct_from_unrelated_waits() {
    let (mut rig, [lead, helper]) = TeamRig::new(["lead", "helper"]);
    rig.insert(lead, Lifecycle::WaitingOn(helper));
    for i in 0..30 {
        let side = rig.agent(&format!("side{i}"));
        rig.await_call(side, helper);
    }
    rig.enter("/ t e a m", "possible resumer helper");
    assert!(!rig.screen().contains("lead waits for helper"));
}

#[test]
fn signal_view_disambiguates_wait_endpoints_with_matching_prefixes() {
    let (mut rig, [lead, a, b]) = TeamRig::new(["lead", "reviewer-a", "reviewer-b"]);
    for id in [a, b] {
        rig.insert(id, AgentTitle("Review".into()));
    }
    rig.insert(b, Lifecycle::Working);
    rig.await_call(lead, b);
    rig.open_team();
    let view = rig.screen();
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
    let (mut rig, [reader, source]) = TeamRig::new(["reader", "source"]);
    rig.insert(reader, AgentTitle("Long title ".repeat(25)));
    rig.resize(72, 16);
    rig.fact(
        reader,
        source,
        TeamFact::DECLARED_INPUT,
        "not part of overview",
        Evidence::Declared,
    );
    rig.open_team();
    let view = rig.screen();
    assert!(view.contains("reader declared input from source"), "{view}");
    assert!(!view.contains("not part of overview"));
}

#[test]
fn a_busy_target_stays_in_a_crowded_wait_band() {
    let (mut rig, [lead]) = TeamRig::new(["lead"]);
    let mut targets: Vec<_> = (0..12).map(|i| rig.agent(&format!("peer{i}"))).collect();
    targets.sort();
    rig.resize(72, 14);
    for &target in &targets {
        rig.await_call(lead, target);
    }
    if let Some(&last) = targets.last() {
        rig.insert(last, Lifecycle::Working);
    }
    rig.open_team();
    let view = rig.screen();
    assert!(
        view.lines()
            .any(|line| line.contains("lead waits for") && line.contains("working")),
        "{view}"
    );
}

#[test]
fn removing_a_wait_does_not_announce_an_unchanged_wait() {
    let (mut rig, [lead, left, right]) = TeamRig::new(["lead", "left", "right"]);
    let mut targets = [left, right];
    targets.sort();
    let [first, second] = targets;
    let call = rig.await_call(lead, first);
    rig.await_call(lead, second);
    rig.enter("/ t e a m", "waits for");
    rig.app.world_mut().despawn(call);
    rig.update();
    let view = rig.screen();
    let removed = rig.app.world().get::<AgentId>(first).map(AgentId::short);
    assert!(
        view.lines().any(|l| l.contains("Last update")
            && l.contains("no longer shown")
            && removed.is_some_and(|id| l.contains(id))),
        "{view}"
    );
}

#[test]
fn signal_view_names_the_new_wait_when_only_the_target_changes() {
    let (mut rig, [lead, old, next]) = TeamRig::new(["lead", "first", "second"]);
    let call = rig.await_call(lead, old);
    rig.enter("/ t e a m", "waits for first");
    rig.insert(call, Awaits(next));
    rig.update();
    let view = rig.screen();
    assert!(
        view.lines()
            .any(|l| l.contains("Last update") && l.contains("second")),
        "{view}"
    );
    assert!(!view.contains("waits for first"));
}

#[test]
fn an_editable_question_is_not_hidden_by_the_overview() {
    let (mut rig, [lead]) = TeamRig::new(["lead"]);
    rig.open_team();
    let question = rig_harness::ask::Ask::new("Scope?").initial("first draft");
    rig.app.world_mut().spawn((question, ForAgent(lead)));
    rig.update();
    let view = rig.screen();
    assert!(
        view.contains("first draft") && !view.contains("Team overview"),
        "{view}"
    );
}

#[test]
fn the_overview_frames_nested_work_and_folds_idle_branches_without_exposing_reports() {
    let (mut rig, [lead]) = TeamRig::new(["lead"]);
    rig.open_team();
    let mut parent = lead;
    for title in ["Review", "Verify"] {
        let id = need_ok!(spawn(
            rig.app.world_mut(),
            Origin::ChildOf(parent),
            AgentSpec::default()
        ));
        rig.insert(id, (AgentTitle(title.into()), Lifecycle::Working));
        parent = id;
    }
    rig.update();
    let view = rig.screen();
    assert!(
        view.contains("Review") && view.contains("Verify") && view.contains("2 running"),
        "{view}"
    );
    let group = rig.app.world_mut().spawn(TeamLabel("panel".into())).id();
    rig.fact(
        group,
        parent,
        "assigned",
        "private location",
        Evidence::Declared,
    );
    for i in 0..40 {
        rig.agent(&format!("idle-{i}"));
    }
    rig.resize(72, 16);
    rig.update();
    let dense = rig.screen();
    assert!(
        dense.contains("more agents") && dense.contains("Verify") && dense.contains("assigned"),
        "{dense}"
    );
    assert!(!dense.contains("private location"));
    rig.insert(
        parent,
        Lifecycle::Finished(ReportBody::Reply("private report".into())),
    );
    rig.update();
    let finished = rig.screen();
    assert!(!finished.contains("private report"));
    assert!(finished.contains("1 running"), "{finished}");
}

#[test]
fn a_wait_appears_and_clears_without_closing_the_request_or_the_view() {
    let (mut rig, [lead, reviewer]) = TeamRig::new(["lead", "reviewer"]);
    rig.insert(
        lead,
        Awaiting(vec![Request {
            id: RequestId("lead:m3/2".into()),
            to: AgentId("reviewer".into()),
        }]),
    );
    rig.enter("/ t e a m space i n s p e c t", "Live");
    rig.enter("r e v i e w e r", "pending lead:m3/2");
    let check = |rig: &TeamRig, waiting: bool| {
        let view = rig.screen();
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
    check(&rig, false);
    let wait = rig.await_call(lead, reviewer);
    rig.update();
    check(&rig, true);
    rig.app.world_mut().despawn(wait);
    rig.update();
    check(&rig, false);
}

#[test]
fn follow_an_artifact_check_history_and_send_only_to_its_auditor() {
    let model = Model::from_stream_turns([reply("private finding"), reply("rechecked")]);
    let store = MemoryStore::default();
    let (mut rig, [lead, auditor]) =
        TeamRig::with_setup(&store, &model, ["lead", "auditor"], |app, [_, auditor]| {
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
        });
    deliver(
        &mut rig.app,
        &rig.wakes,
        Deliver::new(auditor, "private draft", DeliveryMode::Queue)
            .with_author(Author::agent("lead", Some(RequestId("lead:m7/1".into())))),
    );

    rig.enter("/ t e a m space i n s p e c t", "blueprint");
    rig.enter("b l u e p r i n t", "registry:27");
    let view = rig.screen();
    assert!(
        view.contains("→ plugin Observed · audited by · auditor"),
        "{view}"
    );
    rig.enter("a u d i t e d", "auditor");
    rig.enter("h i s t o r y", "lead:m7/1");
    let check_history = |rig: &TeamRig| {
        let view = rig.screen();
        assert!(
            view.lines().any(|line| line.contains("in auditor")
                && line.contains("from lead")
                && line.contains("lead:m7/1")),
            "{view}"
        );
        assert!(view.contains("reply"), "{view}");
    };
    check_history(&rig);
    assert!(!rig.screen().contains("private"));
    assert_eq!(shown(&rig.app), Some(lead));
    rig.enter("b a c k", "Open live");
    rig.enter("o p e n", "private finding");
    assert_eq!(shown(&rig.app), Some(auditor));
    press(&mut rig.app, "r e c h e c k enter");
    run_until(&mut rig.app, &rig.wakes, |world| {
        world.resource::<Ended>().0.len() >= 2
    });
    let conversation = need!(
        rig.app.world().get::<Conversation>(auditor),
        "missing auditor"
    );
    assert!(
        conversation
            .entries()
            .any(|entry| entry.message == &Message::user("recheck"))
    );
    assert!(
        matches!(conversation.entries().next_back().map(|entry| entry.message), Some(Message::Assistant(reply)) if reply.text() == "rechecked")
    );
    assert!(
        rig.app
            .world()
            .get::<Conversation>(lead)
            .is_some_and(|c| c.messages().is_empty())
    );
    rig.update();
    drop(rig);

    let (mut restored, _) = TeamRig::with_setup(&store, &model, [], |_, _| {});
    restored.enter("/ t e a m space i n s p e c t", "History");
    assert!(!restored.screen().contains("blueprint"));
    restored.enter("h i s t o r y", "lead:m7/1");
    check_history(&restored);
}
