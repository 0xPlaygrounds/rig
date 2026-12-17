use std::sync::mpsc::Receiver;

use bevy_time::{TimeUpdateStrategy, Virtual};
use rig_basics::compaction::CompactionPlugin;
use rig_core::Model;
use rig_core::ProviderResponseError;
use rig_core::catalog::{Catalog, ModelSpec, Transport};
use rig_core::operation::Completion;
use rig_core::providers::registry::{ConnectError, ProviderId};
use rig_core::serve::ErasedHandler;
use rig_core::serve::adapters::ModelAdapter;
use rig_core::test_utils::{MockError, MockRuntime, MockScript, MockStreamEvent};
use rig_harness_test_support::MemoryStore;
use rig_harness_test_support::{Ended, app_on, deliver, log_ended, reply};

use super::*;

/// How far the clocks move each frame: the retries' waits pass quickly,
/// and a turn's frames stay far within the cooldown.
const FRAME: Duration = Duration::from_secs(4);

/// Every notice.
#[derive(Resource, Default)]
struct Notices(Vec<String>);

/// The vendor's models answer as `model` scripts.
fn scripted(models: &mut Models, vendor: &str, model: &Model<MockScript, MockRuntime>) {
    let model = model.clone();
    let provider = move |spec: &ModelSpec,
                         _: &Catalog,
                         _: &Transport|
          -> Result<ErasedHandler, ConnectError> {
        let handler = ModelAdapter::<Completion>::new(spec.reference(), model.clone());
        Ok(ErasedHandler::new(handler))
    };
    if let Some(vendor) = ProviderId::catalog(vendor) {
        models.0.provide(vendor, provider);
    }
}

/// An overloaded provider's reply.
fn overloaded() -> Vec<MockStreamEvent> {
    let status = http::StatusCode::from_u16(529).unwrap_or(http::StatusCode::SERVICE_UNAVAILABLE);
    let refusal = ProviderResponseError::new(status, "Overloaded");
    vec![MockStreamEvent::Error(MockError::ProviderResponse(refusal))]
}

/// Sends `text` and runs frames until one more turn ended; its answer.
fn ask(app: &mut App, wakes: &Receiver<()>, agent: Entity, text: &str) -> Option<String> {
    deliver(app, wakes, Deliver::new(agent, text, DeliveryMode::Queue));
    match app.world().resource::<Ended>().0.last() {
        Some(TurnOutcome::Answered(message)) => message.final_answer(),
        _ => None,
    }
}

#[test]
fn an_overloaded_model_falls_back_and_comes_back_after_the_cooldown() {
    let a = Model::from_stream_turns((0..10).map(|_| overloaded()));
    let b = Model::from_stream_turns((0..3).map(|_| reply("ok")));
    let mut models = Models::default();
    scripted(&mut models, "anthropic", &a);
    scripted(&mut models, "openai", &b);

    let store = MemoryStore::default();
    let (mut app, wakes) = app_on(&store);
    app.set_error_handler(bevy_ecs::error::warn)
        .insert_resource(models)
        .insert_resource(Settings::from_toml(
            "[model-fallback]\n\
             chain = [\"anthropic/claude-opus-4-5\", \"openai/gpt-5\"]\n\
             cooldown = \"5m\"",
        ))
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CompactionPlugin,
            ModelFallbackPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(FRAME))
        .init_resource::<Ended>()
        .init_resource::<Notices>()
        .add_observer(log_ended)
        .add_systems(
            Last,
            |mut notices: MessageReader<Notice>, mut seen: ResMut<Notices>| {
                seen.0
                    .extend(notices.read().map(|notice| notice.text.clone()));
            },
        );
    let cooldown = app.world().resource::<FallbackChain>().cooldown;
    assert_eq!(cooldown, Duration::from_secs(300), "read from the settings");
    app.finish();
    // Bevy's clock moves a whole frame at a time, or the retries' waits
    // take hundreds of frames.
    app.world_mut()
        .resource_mut::<Time<Virtual>>()
        .set_max_delta(FRAME);
    app.update();
    let world = app.world_mut();
    let agent = world.query_filtered::<Entity, With<Agent>>().single(world);
    assert!(agent.is_ok(), "the app has an agent");
    let Ok(agent) = agent else {
        return;
    };
    let choice = ModelChoice("anthropic/claude-opus-4-5".to_owned());
    world.entity_mut(agent).insert(choice);

    // A fails each of its retries; the turn goes on on B.
    assert_eq!(ask(&mut app, &wakes, agent, "hello").as_deref(), Some("ok"));
    assert_eq!(a.request_count(), 5, "A is retried as usual first");
    assert_eq!(b.request_count(), 1);
    let notices = &app.world().resource::<Notices>().0;
    assert!(
        notices
            .iter()
            .any(|text| text == "claude-opus-4-5 overloaded; continuing on gpt-5"),
        "{notices:?}"
    );

    // Within the cooldown, the next turn goes straight to B.
    assert_eq!(ask(&mut app, &wakes, agent, "again").as_deref(), Some("ok"));
    assert_eq!(a.request_count(), 5, "A is skipped while it cools down");
    assert_eq!(b.request_count(), 2);

    // Past the cooldown, the next turn tries A first.
    app.insert_resource(TimeUpdateStrategy::ManualDuration(cooldown));
    app.update();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(FRAME));
    assert_eq!(ask(&mut app, &wakes, agent, "later").as_deref(), Some("ok"));
    assert_eq!(a.request_count(), 10, "A is back once it cooled down");
    assert_eq!(b.request_count(), 3);
}

/// A provider 404 (`FailureClass::ModelUnavailable`) falls back immediately
/// without wasting retries and rebuilds a fresh request on the fallback model.
#[test]
fn a_404_model_unavailable_falls_back_immediately_and_rebuilds() {
    let not_found = vec![MockStreamEvent::Error(MockError::ProviderResponse(
        ProviderResponseError::new(
            http::StatusCode::NOT_FOUND,
            r#"{"error":{"code":404,"status":"NOT_FOUND","message":"models/gemini-4-neon is not found for API version v1beta"}}"#,
        ),
    ))];
    let a = Model::from_stream_turns([not_found]);
    let b = Model::from_stream_turns([reply("from-hydrogen")]);
    let mut models = Models::default();
    scripted(&mut models, "gcp.gemini", &a);
    scripted(&mut models, "openai", &b);

    let store = MemoryStore::default();
    let (mut app, wakes) = app_on(&store);
    app.set_error_handler(bevy_ecs::error::warn)
        .insert_resource(models)
        .insert_resource(Settings::from_toml(
            "[model-fallback]\n\
             chain = [\"gcp.gemini/gemini-4-neon\", \"openai/gpt-5\"]\n\
             cooldown = \"5m\"",
        ))
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CompactionPlugin,
            ModelFallbackPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(FRAME))
        .init_resource::<Ended>()
        .init_resource::<Notices>()
        .add_observer(log_ended)
        .add_systems(
            Last,
            |mut notices: MessageReader<Notice>, mut seen: ResMut<Notices>| {
                seen.0
                    .extend(notices.read().map(|notice| notice.text.clone()));
            },
        );
    app.finish();
    app.world_mut()
        .resource_mut::<Time<Virtual>>()
        .set_max_delta(FRAME);
    app.update();
    let world = app.world_mut();
    let agent = world.query_filtered::<Entity, With<Agent>>().single(world);
    assert!(agent.is_ok(), "the app has an agent");
    let Ok(agent) = agent else {
        return;
    };
    world
        .entity_mut(agent)
        .insert(ModelChoice("gcp.gemini/gemini-4-neon".to_owned()));

    assert_eq!(
        ask(&mut app, &wakes, agent, "hello").as_deref(),
        Some("from-hydrogen")
    );
    assert_eq!(
        a.request_count(),
        1,
        "404 must not burn retries before falling back"
    );
    assert_eq!(b.request_count(), 1);
    let notices = &app.world().resource::<Notices>().0;
    assert!(
        notices
            .iter()
            .any(|text| text == "gemini-4-neon unavailable; continuing on gpt-5"),
        "{notices:?}"
    );
}

/// With `cooldown = "0s"`, failing over through a chain whose models all fail
/// must terminate instead of looping infinitely, and unlisted models in the
/// chain connect via `connect_or_template`.
#[test]
fn zero_cooldown_and_unlisted_chain_models_do_not_loop() {
    let not_found = || {
        vec![MockStreamEvent::Error(MockError::ProviderResponse(
            ProviderResponseError::new(
                http::StatusCode::NOT_FOUND,
                r#"{"error":{"code":404,"status":"NOT_FOUND","message":"models/neon is not found for API version v1beta"}}"#,
            ),
        ))]
    };
    let a = Model::from_stream_turns([not_found(), not_found()]);
    let b = Model::from_stream_turns([not_found(), not_found()]);
    let mut models = Models::default();
    scripted(&mut models, "gcp.gemini", &a);
    scripted(&mut models, "openai", &b);

    let store = MemoryStore::default();
    let (mut app, wakes) = app_on(&store);
    app.set_error_handler(bevy_ecs::error::warn)
        .insert_resource(models)
        .insert_resource(Settings::from_toml(
            "[model-fallback]\n\
             chain = [\"gcp.gemini/gemini-4-neon-unlisted\", \"openai/gpt-5\"]\n\
             cooldown = \"0s\"",
        ))
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CompactionPlugin,
            ModelFallbackPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(FRAME))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    app.finish();
    app.world_mut()
        .resource_mut::<Time<Virtual>>()
        .set_max_delta(FRAME);
    app.update();
    let world = app.world_mut();
    let agent = world.query_filtered::<Entity, With<Agent>>().single(world);
    assert!(agent.is_ok(), "the app has an agent");
    let Ok(agent) = agent else {
        return;
    };
    let conn = world
        .resource::<Models>()
        .connect_or_template("gcp.gemini/gemini-4-neon-unlisted", None);
    assert!(conn.is_ok(), "unlisted model connects");
    let Ok(conn) = conn else {
        return;
    };
    world.entity_mut(agent).insert(conn);

    assert_eq!(ask(&mut app, &wakes, agent, "hello"), None);
    assert_eq!(a.request_count(), 1, "each failing model tried once");
    assert_eq!(
        b.request_count(),
        1,
        "zero cooldown must not loop back to A"
    );
}

rig_defaults_test_support::stages_ordered_test!(ModelFallbackPlugin);

/// The model plugins, loaded together.
#[test]
fn stages_are_ordered_with_the_other_model_plugins() {
    rig_defaults_test_support::assert_stages_ordered((
        ModelFallbackPlugin,
        crate::model_router::ModelRouterPlugin,
        crate::local_models::LocalModelsPlugin,
        corpus_ho::api_key_pool::KeyPoolPlugin,
    ));
}
