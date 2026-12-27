mod operator;

use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_ecs::AgentPlugin;
use rig_ecs::commands::RunCommand;
use rig_ecs::fork::{Ancestor, ForkedFrom};
use rig_ecs::prelude::{AgentId, MessageId, TurnOf};
use rig_ecs::session_log::SessionLogPlugin;
use rig_ecs::spawn::spawn_root;
use rig_harness::pick::{PickPlugin, Picker};
use rig_harness::prelude::{ActivityStatus, ShownAgent};
use rig_harness::settings::Settings;
use rig_harness_test_support::{
    Ended, MemoryStore, app_on, log_ended, press, reply, scripted_models, tui_view,
};
use rig_tui::{ShowAgent, TuiTestScreen};

use super::*;
use crate::subagents::ReportBody;
use crate::test_support::{need, need_ok, run_cmd};

fn picker_app(with_pick: bool) -> App {
    let mut app = App::new();
    app.add_plugins((AgentPlugin, AgentPickerPlugin));
    if with_pick {
        app.add_plugins(PickPlugin);
    }
    app
}

fn picker_labels(world: &mut World) -> Vec<String> {
    world
        .query::<&Picker>()
        .iter(world)
        .flat_map(|picker| &picker.items)
        .map(|item| item.label.clone())
        .collect()
}

#[test]
fn agents_shows_the_columns_other_plugins_add_to_an_agents_line() {
    let mut app = picker_app(false);
    let world = app.world_mut();
    let agent = spawn_root(world, Name::new("main")).id();
    let short = world
        .get::<AgentId>(agent)
        .map(|id| id.short().to_owned())
        .unwrap_or_default();
    world.spawn((AgentColumn::new("spent", "$0.10"), ColumnOf(agent)));
    world.spawn((AgentColumn::new("queued", "2 queued"), ColumnOf(agent)));
    run_cmd(world, agent, "agents");
    assert_eq!(
        picker_labels(world),
        [format!(
            "main {short} · no model · idle · current · 2 queued · $0.10"
        )]
    );
}

#[test]
fn open_picker_tracks_a_workers_tools_directory_and_report() {
    let mut app = picker_app(false);
    let world = app.world_mut();
    let agent = spawn_root(world, WorkDir("worker-a".into())).id();
    let tool = rig_harness::prelude::ToolActivity {
        name: "shell".into(),
        waiting: false,
        held_by: Vec::new(),
        progress: None,
    };
    world.entity_mut(agent).insert(Activity {
        status: ActivityStatus::RunningTools,
        tools: vec![tool],
    });
    run_cmd(world, agent, "agents");
    let shows = |app: &mut App, state: &str| {
        picker_labels(app.world_mut())
            .iter()
            .any(|label| label.contains(state) && label.contains("worker-a"))
    };
    assert!(shows(&mut app, "shell"));
    app.world_mut().entity_mut(agent).insert((
        Activity::default(),
        Lifecycle::Finished(ReportBody::Reply("done".into())),
    ));
    app.update();
    assert!(shows(&mut app, "finished"));
    assert!(!shows(&mut app, "shell"));
}

/// The lines of an open `/agents` follow the agents: which is current,
/// which a fork came from, and whether one works.
#[test]
fn agents_marks_the_current_agent_and_forks_and_follows_their_state() {
    let mut app = picker_app(false);
    app.insert_resource(BranchGrouping(true));
    let first = AgentId("00000000-0000-4000-8000-000000000000".to_owned());
    let source = spawn_root(app.world_mut(), (Name::new("agent"), first)).id();
    let id = |app: &App, agent: Entity| {
        let id = app.world().get::<AgentId>(agent);
        id.map(|id| (id.0.clone(), id.short().to_owned()))
            .unwrap_or_default()
    };
    let (source_id, source_short) = id(&app, source);
    let (agent, since) = (source_id, MessageId::default());
    let from = ForkedFrom(vec![Ancestor { agent, since }]);
    let fork = spawn_root(app.world_mut(), from).id();
    let (_, fork_short) = id(&app, fork);
    app.update();
    app.world_mut()
        .trigger(RunCommand::new(source, "agents".to_owned()));
    let labels = |app: &mut App| {
        app.update();
        let mut labels = picker_labels(app.world_mut());
        labels.sort();
        labels
    };
    let line =
        |short: &str, more: &str, state: &str| format!("agent {short} · no model · {state}{more}");
    let lines = |more: [&str; 2], state: &str| {
        let fork_of = format!("{} · fork of {source_short}", more[1]);
        let mut lines = vec![
            line(&source_short, more[0], "idle"),
            line(&fork_short, &fork_of, state),
        ];
        lines.sort();
        lines
    };
    assert_eq!(
        labels(&mut app),
        [line(&source_short, " · current · 1 branch (/tree)", "idle")]
    );

    let turn = app.world_mut().spawn(TurnOf(fork)).id();
    assert_eq!(labels(&mut app), lines([" · current", ""], "working"));
    app.world_mut().despawn(turn);
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(fork);
    let hint = format!(" · current · fork of {source_short} · 1 branch (/tree)");
    assert_eq!(labels(&mut app), [line(&fork_short, &hint, "idle")]);
}

#[test]
fn a_grouped_idle_fork_does_not_leave_its_idle_child_under_another_root() {
    use rig_ecs::spawn::{AgentSpec, Origin, spawn};

    let mut app = picker_app(false);
    app.insert_resource(BranchGrouping(true));
    let world = app.world_mut();
    let source = spawn_root(world, AgentId("source".into())).id();
    let fork = spawn_root(
        world,
        ForkedFrom(vec![Ancestor {
            agent: "source".into(),
            since: MessageId::default(),
        }]),
    )
    .id();
    let child = spawn(
        world,
        Origin::ChildOf(fork),
        AgentSpec {
            name: "idle helper".into(),
            ..Default::default()
        },
    );
    assert!(child.is_ok(), "{child:?}");
    app.update();
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(source);
    app.world_mut().trigger(RunCommand::new(source, "agents"));
    app.update();
    let labels = picker_labels(app.world_mut());
    assert!(
        !labels.iter().any(|label| label.contains("idle helper")),
        "{labels:?}"
    );
    assert!(
        labels
            .iter()
            .any(|label| label.contains("1 branch (/tree)")),
        "{labels:?}"
    );
}

/// When a line above the selected one leaves an open `/agents`, such as a
/// helper's that retired, Enter shows the agent that is selected on screen.
#[test]
fn enter_in_agents_shows_the_agent_selected_after_a_line_above_left() {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    app.insert_resource(TuiTestScreen::new(100, 30));
    tui_view(&mut app);
    app.add_plugins((PickPlugin, AgentPickerPlugin));
    let ids = [1, 2, 3, 4].map(|n| AgentId(format!("0000000{n}-0000-4000-8000-000000000000")));
    let agents = ids.map(|id| spawn_root(app.world_mut(), (Name::new("agent"), id)).id());
    app.finish();
    app.cleanup();
    app.update();
    let [first, gone, selected, _] = agents;
    app.world_mut().trigger(ShowAgent { entity: first });
    app.world_mut()
        .trigger(RunCommand::new(first, "agents".to_owned()));
    app.update();
    press(&mut app, "down down");
    app.world_mut().despawn(gone);
    app.update();
    press(&mut app, "enter");
    assert_eq!(shown(&app), Some(selected));
}

fn choose(world: &mut World, label: &str) {
    use rig_harness::pick::{Chosen, Pick};
    let mut pickers = world.query::<(Entity, &Picker)>();
    let choice = pickers.iter(world).find_map(|(entity, picker)| {
        let index = picker
            .items
            .iter()
            .position(|item| item.label.contains(label))?;
        Some((entity, index))
    });
    let (entity, index) = need!(choice, "missing picker row {label}");
    world.trigger(Pick::person(entity, Some(Chosen::item(index))));
    world.flush();
}

#[test]
fn team_follows_public_edges_and_distinguishes_open_requests_from_waits() {
    use crate::subagents::{Awaiting, Awaits, Request};
    use rig_core::completion::Message;
    use rig_ecs::prelude::{Author, Conversation, Effect, Entry, ForAgent, RequestId};
    let mut app = picker_app(true);
    let world = app.world_mut();
    let root = spawn_root(world, AgentId("root".into())).id();
    let id = AgentId("peer".into());
    let peer = spawn_root(world, (Name::new("private-title"), id.clone())).id();
    let group = world.spawn(TeamLabel("jury".into())).id();
    world.spawn(TeamFact {
        from: group,
        relation: "assigned".into(),
        to: peer,
        source: "panel:6".into(),
        evidence: Evidence::Declared,
    });
    let request = RequestId("root:m2/1".into());
    world.entity_mut(root).insert(Awaiting(vec![Request {
        id: request.clone(),
        to: id,
    }]));
    world.spawn((Effect::default(), ForAgent(root), Awaits(peer)));
    if let Some(mut conversation) = world.get_mut::<Conversation>(peer) {
        conversation.push(
            Entry::new(Message::user("private-text")).by(Author::agent("root", Some(request))),
        );
    }
    run_cmd(world, root, "team");
    choose(world, "Links");
    let links = format!("{:?}", world.query::<&Picker>().iter(world).next());
    assert!(
        links.contains("→ plugin Declared · assigned → peer")
            && links.contains("→ pending root:m2/1 → peer"),
        "{links}"
    );
    choose(world, "Back");
    choose(world, "jury");
    choose(world, "plugin Declared · assigned");
    let mut pickers = world.query::<&Picker>();
    let text = |world: &mut World| format!("{:?}", world.query::<&Picker>().iter(world).next());
    let edges = text(world);
    assert!(
        edges.contains("wait call") && edges.contains("pending root:m2/1"),
        "{edges}"
    );
    assert!(!edges.contains("private"));
    choose(world, "History");
    let history = text(world);
    assert!(
        history.contains("root:m2/1") && !history.contains("private"),
        "{history}"
    );
    choose(world, "Back");
    assert!(pickers.iter(world).any(|p| {
        p.items
            .get(p.selected)
            .is_some_and(|i| i.label.contains("History"))
    }));
    choose(world, "Open live");
    assert_eq!(shown(&app), Some(peer));
}

#[test]
fn team_does_not_open_a_replacement_with_the_same_id() {
    let mut app = picker_app(true);
    let world = app.world_mut();
    let root = spawn_root(world, AgentId("root".into())).id();
    world.insert_resource(ShownAgent(Some(root)));
    let id = AgentId("same".into());
    let old = spawn_root(world, id.clone()).id();
    run_cmd(world, root, "team");
    choose(world, "same");
    world.despawn(old);
    spawn_root(world, id);
    choose(world, "Open live");
    assert_eq!(shown(&app), Some(root));
}

/// The agent the user looks at.
fn shown(app: &App) -> Option<Entity> {
    app.world().resource::<ShownAgent>().0
}

/// An app on `store` with the agent picker, keeping how turns end.
fn on(store: &MemoryStore, model: &Model<MockScript, MockRuntime>) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    app.insert_resource(Settings::default())
        .insert_resource(scripted_models([("test/model", model)]))
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    (app, wakes)
}

#[test]
fn an_ambiguous_agent_prefix_keeps_focus_but_an_exact_id_wins() {
    let mut app = picker_app(false);
    let world = app.world_mut();
    let root = spawn_root(world, AgentId("root".into())).id();
    let [_, exact] = ["worker-ab", "worker-a"].map(|id| spawn_root(world, AgentId(id.into())).id());
    world.insert_resource(ShownAgent(Some(root)));
    run_cmd(world, root, "agents worker-");
    assert_eq!(world.resource::<ShownAgent>().0, Some(root));
    run_cmd(world, root, "agents worker-a");
    assert_eq!(world.resource::<ShownAgent>().0, Some(exact));
}

#[test]
fn withdrawing_a_link_invalidates_even_a_delayed_pick_on_a_live_endpoint() {
    let mut app = picker_app(true);
    let world = app.world_mut();
    let root = spawn_root(world, AgentId("root".into())).id();
    let worker = spawn_root(world, AgentId("worker".into())).id();
    let artifact = world.spawn(TeamLabel("review".into())).id();
    let fact = world
        .spawn(TeamFact {
            from: artifact,
            to: worker,
            relation: "assigned".into(),
            source: "fixture".into(),
            evidence: Evidence::Declared,
        })
        .id();
    run_cmd(world, root, "team");
    choose(world, "review");
    world.despawn(fact);
    choose(world, "assigned");
    assert!(!picker_labels(world).iter().any(|l| l.contains("Open live")));
}

#[test]
fn inactive_history_does_not_stand_between_orchestrators() {
    use rig_ecs::spawn::{AgentSpec, Origin, spawn};
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = on(&MemoryStore::default(), &model);
    app.insert_resource(TuiTestScreen::new(100, 20));
    tui_view(&mut app);
    app.add_plugins((PickPlugin, AgentPickerPlugin));
    let world = app.world_mut();
    let first = spawn_root(world, (Name::new("first"), AgentId("aaa".into()))).id();
    let second = spawn_root(world, (Name::new("second"), AgentId("bbb".into()))).id();
    let mut worker = None;
    for n in 0..50 {
        let child = need_ok!(spawn(
            world,
            Origin::ChildOf(first),
            AgentSpec {
                name: format!("helper {n}"),
                ..Default::default()
            }
        ));
        worker = Some(child);
        if n % 2 == 0 {
            world
                .entity_mut(child)
                .insert(Lifecycle::Finished(ReportBody::Reply("done".into())));
        }
    }
    app.finish();
    app.cleanup();
    app.update();
    app.world_mut().trigger(ShowAgent { entity: first });
    app.world_mut().trigger(RunCommand::new(first, "agents"));
    app.update();
    assert_eq!(picker_labels(app.world_mut()).len(), 2);
    press(&mut app, "down enter");
    assert_eq!(shown(&app), Some(second));
    app.world_mut()
        .trigger(RunCommand::new(second, "agents --all"));
    app.update();
    assert_eq!(picker_labels(app.world_mut()).len(), 52);
    press(&mut app, "esc");

    // The highlighted worker finishes while the picker is open. Enter
    // must still open that worker, not the next orchestrator.
    let worker = need!(worker);
    let turn = app.world_mut().spawn(TurnOf(worker)).id();
    app.world_mut().trigger(RunCommand::new(second, "agents"));
    app.update();
    press(&mut app, "up");
    app.world_mut().despawn(turn);
    app.update();
    press(&mut app, "enter");
    assert_eq!(shown(&app), Some(worker));
}

#[test]
fn agents_keeps_the_path_to_live_and_shown_workers() {
    use rig_ecs::spawn::{AgentSpec, Origin, spawn};
    let mut app = picker_app(false);
    let world = app.world_mut();
    let root = spawn_root(world, Name::new("root")).id();
    let child = need_ok!(spawn(world, Origin::ChildOf(root), AgentSpec::default()));
    let leaf = need_ok!(spawn(world, Origin::ChildOf(child), AgentSpec::default()));
    world.entity_mut(leaf).insert(Lifecycle::WaitingOn(root));
    run_cmd(world, root, "agents");
    assert_eq!(picker_labels(world).len(), 3);
    world
        .entity_mut(leaf)
        .insert(Lifecycle::Finished(ReportBody::Reply("done".into())));
    app.update();
    assert_eq!(picker_labels(app.world_mut()).len(), 1);
    let turn = app.world_mut().spawn(TurnOf(leaf)).id();
    app.update();
    assert_eq!(picker_labels(app.world_mut()).len(), 3);
    app.world_mut().despawn(turn);
    app.update();
    let world = app.world_mut();
    let id = need!(world.get::<AgentId>(leaf)).0.clone();
    run_cmd(world, root, &format!("agents {id}"));
    assert_eq!(world.resource::<ShownAgent>().0, Some(leaf));
    run_cmd(world, leaf, "agents");
    let picker = need!(
        world
            .query::<&Picker>()
            .iter(world)
            .find(|p| p.agent == Some(leaf))
    );
    assert_eq!(picker.items.len(), 3);
    assert_eq!(picker.selected, 2);
}
