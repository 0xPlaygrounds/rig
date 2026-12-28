use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::completion::UnsupportedOption;
use rig_core::effect::HandlerDescriptor;
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_ecs::effects::Handler;
use rig_ecs::inbox::Recalled;
use rig_harness_test_support::{
    Collected, MemoryStore, app_on, collect, connect, first_agent, reply, run_until,
};

use super::*;
use crate::test_support::need;

/// A model whose route has no fast mode.
struct Slow(ErasedHandler);

impl Serve for Slow {
    fn descriptor(&self) -> HandlerDescriptor {
        self.0.descriptor()
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        self.0.serve(kind, dispatch).await
    }

    fn check(&self, kind: &EffectKind) -> Vec<UnsupportedOption> {
        let EffectKind::Completion { request, .. } = kind else {
            return Vec::new();
        };
        let tier = request.options.service_tier;
        let refused = UnsupportedOption::new("service_tier", "test", "slow", "it has none");
        tier.map(|_| refused).into_iter().collect()
    }
}

fn slow(model: &Model<MockScript, MockRuntime>) -> Option<Connection> {
    let mut connection = connect(model)?;
    connection.handler = Handler(ErasedHandler::new(Slow(connection.handler.0)));
    Some(connection)
}

fn session(store: &MemoryStore) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    app.add_plugins((AgentPlugin, SessionLogPlugin, CommandPlugin, FastPlugin));
    collect::<Notice>(&mut app);
    collect::<Recalled>(&mut app);
    app.finish();
    app.update();
    (app, wakes)
}

fn command(app: &mut App, agent: Entity, line: &str) -> String {
    let run = RunCommand::new(agent, line.to_owned());
    app.world_mut().trigger(run);
    app.update();
    let said = &app.world().resource::<Collected<Notice>>().0;
    said.last()
        .map(|said| said.text.clone())
        .unwrap_or_default()
}

/// Why the command `line`, which cannot be done, was handed back.
fn refused(app: &mut App, agent: Entity, line: &str) -> String {
    command(app, agent, line);
    let recalled = &app.world().resource::<Collected<Recalled>>().0;
    let last = recalled.last().and_then(|recalled| recalled.why.clone());
    last.unwrap_or_default()
}

fn turn(
    app: &mut App,
    wakes: &Receiver<()>,
    agent: Entity,
    model: &Model<MockScript, MockRuntime>,
    requests: usize,
) {
    let hello = Deliver::new(agent, "hello", DeliveryMode::Steer);
    app.world_mut().trigger(hello);
    run_until(app, wakes, |world| {
        model.request_count() == requests && world.get::<ActiveTurn>(agent).is_none()
    });
}

fn is_fast(app: &App, agent: Entity) -> bool {
    app.world().get::<Fast>(agent).is_some()
}

#[test]
fn the_calls_of_a_fast_agent_alone_ask_for_it_until_its_model_has_none() {
    let model = Model::from_stream_turns((0..4).map(|_| reply("hi")));
    let (mut app, wakes) = session(&MemoryStore::default());
    let connection = need!(connect(&model));
    let agent = spawn_root(app.world_mut(), connection.clone()).id();
    let other = spawn_root(app.world_mut(), connection).id();
    app.update();

    turn(&mut app, &wakes, agent, &model, 1);
    assert_eq!(command(&mut app, agent, "fast"), "Fast mode: on.");
    let why = refused(&mut app, agent, "fast maybe");
    assert!(why.contains("not `maybe`"), "{why}");
    turn(&mut app, &wakes, agent, &model, 2);
    turn(&mut app, &wakes, other, &model, 3);

    let slow = need!(slow(&model));
    app.world_mut().entity_mut(agent).insert(slow);
    app.update();
    assert!(!is_fast(&app, agent));
    let why = refused(&mut app, agent, "fast on");
    assert!(why.contains("it has none"), "{why}");
    assert!(!is_fast(&app, agent));
    turn(&mut app, &wakes, agent, &model, 4);

    let requests = model.requests();
    let tiers: Vec<_> = requests.iter().map(|it| it.options.service_tier).collect();
    assert_eq!(tiers, [None, Some(ServiceTier::Priority), None, None]);
}

#[test]
fn a_session_keeps_it_until_it_is_turned_off() {
    let model = Model::from_stream_turns([reply("hi")]);
    let store = MemoryStore::default();
    let (mut app, wakes) = session(&store);
    let agent = need!(first_agent(app.world_mut()));
    let connection = need!(connect(&model));
    app.world_mut().entity_mut(agent).insert(connection);
    command(&mut app, agent, "fast on");
    turn(&mut app, &wakes, agent, &model, 1);
    drop(app);

    let (mut app, _wakes) = session(&store);
    let agent = need!(first_agent(app.world_mut()));
    assert!(is_fast(&app, agent));
    assert_eq!(command(&mut app, agent, "fast off"), "Fast mode: off.");
    drop(app);

    let (mut app, _wakes) = session(&store);
    let agent = need!(first_agent(app.world_mut()));
    assert!(!is_fast(&app, agent));
}
