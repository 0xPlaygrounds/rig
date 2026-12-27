use std::any::TypeId;
use std::sync::atomic::{AtomicUsize, Ordering};

use bevy_ecs::reflect::{AppTypeRegistry, ReflectEvent};
use rig_core::Model;
use rig_core::catalog::{Catalog, Transport};
use rig_core::effect::HandlerDescriptor;
use rig_core::operation::Completion;
use rig_core::providers::registry::ProviderId;
use rig_core::serve::adapters::ModelAdapter;
use rig_core::serve::{Dispatch, ErasedHandler, Reply};

use super::*;
use crate::spawn::spawn_root;

/// Models serving `test/one`, counting each connection made in `made`.
fn counted(made: &Arc<AtomicUsize>) -> Option<Models> {
    let id = ProviderId::declare("test").ok()?;
    let mut connector = Connector::new(Catalog::default());
    connector
        .catalog_mut()
        .insert(ModelSpec::new(id, "one").with_tools(true));
    let made = Arc::clone(made);
    connector.provide(id, move |spec: &ModelSpec, _: &Catalog, _: &Transport| {
        made.fetch_add(1, Ordering::SeqCst);
        let model = Model::text("hi");
        Ok(ErasedHandler::new(ModelAdapter::<Completion>::new(
            spec.reference(),
            model,
        )))
    });
    Some(Models(connector))
}

#[test]
fn choosing_a_model_for_an_unconnected_agent_connects_it_once() {
    let made = Arc::new(AtomicUsize::new(0));
    let mut world = World::new();
    world.init_resource::<Messages<Notice>>();
    if let Some(models) = counted(&made) {
        world.insert_resource(models);
    }
    world.add_observer(on_set_model);
    world.add_observer(connect);
    let agent = spawn_root(&mut world, ModelRefused("Cannot use test/gone.".into())).id();
    world.trigger(SetModel {
        entity: agent,
        model: "test/one".into(),
        kind: ChoiceKind::ByUser,
    });
    world.flush();
    assert_eq!(made.load(Ordering::SeqCst), 1);
    let chosen = world
        .get::<ModelChoice>(agent)
        .map(|choice| choice.0.clone());
    assert_eq!(chosen.as_deref(), Some("test/one"));
    let connected = world.get::<Connection>(agent).map(|c| c.spec.reference());
    assert_eq!(connected.as_deref(), Some("test/one"));
    assert!(world.get::<ModelRefused>(agent).is_none());
}

#[test]
fn each_settings_event_can_be_triggered_by_reflection() {
    let mut app = bevy_app::App::new();
    app.add_plugins(crate::AgentPlugin);
    let registry = app.world().resource::<AppTypeRegistry>().read();
    let events = [
        TypeId::of::<SetSetting<ReasoningSetting>>(),
        TypeId::of::<SetSetting<CacheSetting>>(),
        TypeId::of::<SetSetting<FastSetting>>(),
    ];
    for event in events {
        assert!(registry.get_type_data::<ReflectEvent>(event).is_some());
    }
}

#[test]
fn a_session_keeps_fast_mode_only_while_it_is_on() {
    let kept = |on| serde_json::to_value(FastSetting(on)).ok();
    assert_eq!(kept(false), Some(serde_json::Value::Null));
    assert_eq!(kept(true), Some(serde_json::json!(true)));
    let read = serde_json::from_value::<FastSetting>(serde_json::json!(true)).ok();
    assert_eq!(read, Some(FastSetting(true)));
}

/// A model's handler whose route refuses every reasoning setting.
struct RefusesReasoning(ErasedHandler);

impl Serve for RefusesReasoning {
    fn descriptor(&self) -> HandlerDescriptor {
        self.0.descriptor()
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        self.0.serve(kind, dispatch).await
    }

    fn check(&self, _: &EffectKind) -> Vec<UnsupportedOption> {
        let why = "wire refuses reasoning";
        vec![UnsupportedOption::new("reasoning", "test", "one", why)]
    }
}

#[test]
fn a_refused_default_setting_stays_without_a_notice() {
    let connection = counted(&Arc::default()).and_then(|models| models.connect("test/one").ok());
    assert!(connection.is_some(), "test/one connects");
    let Some(mut connection) = connection else {
        return;
    };
    connection.handler = Handler(ErasedHandler::new(RefusesReasoning(connection.handler.0)));
    let default = ReasoningSetting::default();
    assert!(default.refusal(&connection).is_some(), "refused");

    let mut app = bevy_app::App::new();
    app.add_plugins(crate::AgentPlugin);
    let agent = spawn_root(app.world_mut(), (connection, default)).id();
    app.update();
    assert_eq!(app.world().get::<ReasoningSetting>(agent), Some(&default));
    let notices = app.world().resource::<Messages<Notice>>();
    let mut cursor = notices.get_cursor();
    let texts: Vec<_> = (cursor.read(notices))
        .map(|notice| notice.text.as_str())
        .collect();
    assert!(texts.is_empty(), "{texts:?}");
}
