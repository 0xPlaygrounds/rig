use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bevy_app::TaskPoolPlugin;
use bevy_app::prelude::*;
use futures::{StreamExt as _, stream};
use rig_core::Model;
use rig_core::completion::CompletionRequest;
use rig_core::effect::{EffectKind, HandlerDescriptor};
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_core::streaming::{Item, Part, Relayed, StreamEvent};
use rig_ecs::AgentPlugin;
use rig_ecs::agent::{Conversation, Partial, TurnOutcome};
use rig_ecs::effects::Handler;
use rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_ecs::session_log::SessionLogPlugin;
use rig_ecs::stage::{Decision, Holds, Outcome, Started};
use rig_harness_test_support::{
    Ended, MemoryStore, app_on, commit_message, connect, first_agent, log_ended, reply, run_until,
};

use super::*;
use rig_ecs::stage::{HoldOf, follow_successor};

/// The owner's marker on its effect.
#[derive(Component)]
struct Mine;

fn open(kind: &str) -> EffectRequest {
    let kind = EffectKind::Custom {
        kind: kind.into(),
        payload: serde_json::Value::Null,
    };
    EffectRequest {
        kind,
        handler: None,
    }
}

#[test]
fn a_resent_effect_keeps_its_owner_and_its_hold() {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin))
        .add_observer(follow_successor::<Mine>);
    let world = app.world_mut();
    let held = world.spawn(open("deploy")).id();
    let owned = world
        .spawn((open("check"), Mine, HoldOf(held), Name::new("check")))
        .id();
    app.update();
    assert!(app.world().get::<Started>(owned).is_some());

    app.world_mut().commands().queue(resend(owned));
    app.update();
    let world = app.world_mut();
    let successor = world
        .query_filtered::<Entity, (With<Mine>, Without<Settled>)>()
        .single(world)
        .ok();
    assert!(successor.is_some_and(|successor| successor != owned));
    assert!(world.get::<Settled>(owned).is_some(), "superseded");
    assert!(world.get::<Holds>(held).is_some());
    assert!(world.get::<Started>(held).is_none());
    let Some(successor) = successor else {
        return;
    };
    assert_eq!(
        world.get::<Name>(successor).map(Name::as_str),
        Some("check")
    );
    assert_eq!(
        world.get::<HoldOf>(successor).map(|hold| hold.0),
        Some(held)
    );

    if let Some(mut decision) = world.get_mut::<Decision>(successor) {
        decision.decide(
            rig_core::effect::Decider::plugin("test"),
            rig_ecs::stage::Resolution::custom("checked"),
        );
    }
    // Settled, the successor is despawned with the next frame's loop, which
    // releases its hold.
    app.update();
    app.update();
    assert!(app.world().get::<Started>(held).is_some());
}

/// A model whose first reply stops coming after its first word; the next
/// ones go to `inner`.
struct StallsOnce {
    inner: ErasedHandler,
    served: Arc<AtomicUsize>,
}

impl Serve for StallsOnce {
    fn descriptor(&self) -> HandlerDescriptor {
        self.inner.descriptor()
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        if self.served.fetch_add(1, Ordering::SeqCst) > 0 {
            return self.inner.serve(kind, dispatch).await;
        }
        let word = StreamEvent::Text {
            part: Part::new(0),
            text: "half".to_owned(),
        };
        let word = stream::iter([Ok(Relayed::Item(Item::Event(word)))]);
        Reply::Stream(Box::pin(word.chain(stream::pending())))
    }
}

/// A turn's call sent again while it streams: what had come is dropped, and
/// the successor's reply ends the same turn.
#[test]
fn a_stalled_stream_sent_again_ends_its_turn_with_the_successors_reply() {
    let model = Model::from_stream_turns([reply("whole")]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    app.finish();
    app.update();
    let pair = first_agent(app.world_mut()).zip(connect(&model));
    assert!(pair.is_some(), "an agent and the scripted model");
    let Some((agent, mut connection)) = pair else {
        return;
    };
    connection.handler = Handler(ErasedHandler::new(StallsOnce {
        inner: connection.handler.0.clone(),
        served: Arc::default(),
    }));
    let world = app.world_mut();
    world.entity_mut(agent).insert(connection);
    world.trigger(Deliver::new(agent, "Say it.", DeliveryMode::Steer));
    let streaming = |world: &World| {
        let mut calls = world.try_query_filtered::<(Entity, &Partial), With<TurnCall>>()?;
        let mut calls = calls.iter(world);
        calls.find_map(|(call, partial)| (partial.text == "half").then_some(call))
    };
    run_until(&mut app, &wakes, |world| streaming(world).is_some());

    let stalled = streaming(app.world()).unwrap_or(Entity::PLACEHOLDER);
    app.world_mut().commands().queue(resend(stalled));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    let world = app.world();
    let answers: Vec<_> = (world.resource::<Ended>().0.iter())
        .map(|ended| match ended {
            TurnOutcome::Answered(message) => message.final_answer(),
            _ => None,
        })
        .collect();
    assert_eq!(answers, [Some("whole".to_owned())], "one turn, answered");
    assert_eq!(model.request_count(), 1);
    let said = world.get::<Conversation>(agent);
    let said = said.map(|said| said.messages().len());
    assert_eq!(said, Some(2), "the message and the whole reply");
}

/// Whose model call is sent again.
#[derive(Clone, Copy, Debug)]
enum Whose {
    /// A turn's own.
    Turn,
    /// One the kernel builds from its agent outside any turn.
    Side,
    /// One a plugin brought whole, such as a summary.
    Plugin,
}

const EVERY: [Whose; 3] = [Whose::Turn, Whose::Side, Whose::Plugin];

/// What the calls marked [`Mine`] were answered, as they settled.
#[derive(Resource, Default)]
struct Answers(Vec<String>);

/// Sends a call again that stalled on the model `named` its request names,
/// while its agent is on another one, `own`: with [`resend_on`] when it is
/// given where `to`, else with [`resend`]. Returns the answers its owner got,
/// how many calls the handler of `named` served and how many `own` got.
fn sent_again(whose: Whose, to: Option<Connection>) -> Option<(Vec<String>, usize, usize)> {
    let named = Model::from_stream_turns([reply("named")]);
    let own = Model::from_stream_turns([reply("own")]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Answers>()
        .add_observer(follow_successor::<Mine>)
        .add_observer(
            |settled: On<Add<Settled>>,
             calls: Query<&Outcome, With<Mine>>,
             mut answers: ResMut<Answers>| {
                let reply = calls
                    .get(settled.entity)
                    .ok()
                    .and_then(|it| it.completion());
                let text = reply.and_then(|reply| reply.message()?.final_answer());
                answers.0.extend(text);
            },
        );
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = first_agent(world)?;
    let own_connection = connect(&own)?;
    let served = Arc::<AtomicUsize>::default();
    let mut connection = connect(&named)?;
    connection.handler = Handler(ErasedHandler::new(StallsOnce {
        inner: connection.handler.0.clone(),
        served: served.clone(),
    }));
    match whose {
        Whose::Turn => {
            world.entity_mut(agent).insert(connection);
            world.trigger(Deliver::new(agent, "Say it.", DeliveryMode::Steer));
        }
        Whose::Side => {
            let said = rig_core::completion::Message::user("Say it.");
            commit_message(world, agent, said).ok()?;
            world.spawn((Mine, SideCall(agent), connection));
        }
        Whose::Plugin => {
            let request = ModelRequest::new(CompletionRequest::new("Sum it up."));
            world.spawn((Mine, request.on(connection), ForAgent(agent)));
        }
    }
    run_until(&mut app, &wakes, |_| served.load(Ordering::SeqCst) == 1);

    let world = app.world_mut();
    let mut running =
        world.query_filtered::<Entity, (With<ModelRequest>, With<Started>, Without<Settled>)>();
    let stalled = running.single(world).ok()?;
    world.entity_mut(stalled).insert(Mine);
    // The agent's model by now, which none of the calls was sent to.
    world.entity_mut(agent).insert(own_connection);
    match to {
        Some(to) => world.commands().queue(resend_on(stalled, to)),
        None => world.commands().queue(resend(stalled)),
    }
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Answers>().0.is_empty()
    });
    let answers = app.world().resource::<Answers>().0.clone();
    Some((answers, served.load(Ordering::SeqCst), own.request_count()))
}

#[test]
fn a_call_sent_again_stays_on_the_model_its_request_named() {
    for whose in EVERY {
        let again = sent_again(whose, None);
        assert_eq!(again, Some((vec!["named".to_owned()], 2, 0)), "{whose:?}");
    }
}

#[test]
fn a_call_sent_again_on_another_model_goes_there() {
    for whose in EVERY {
        let told = Model::from_stream_turns([reply("told")]);
        let to = connect(&told);
        assert!(to.is_some(), "the scripted model connects");
        let again = sent_again(whose, to);
        assert_eq!(again, Some((vec!["told".to_owned()], 1, 0)), "{whose:?}");
        assert_eq!(told.request_count(), 1, "{whose:?}");
    }
}
