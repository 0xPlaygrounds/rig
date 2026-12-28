//! Shared helpers and test doubles for `rig-ecs` integration tests.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use bevy_ecs::error::{FallbackErrorHandler, warn};
use bevy_time::TimeUpdateStrategy;
use futures::StreamExt;
use rig_core::catalog::Catalog;
use rig_core::completion::message::Origin;
use rig_core::completion::{CompletionResponse, Message, Usage};
use rig_core::effect::{EffectKind, EffectRecord, FamilyDescriptor, HandlerDescriptor, HandlerKey};
use rig_core::operation::Completion;
use rig_core::serve::adapters::ModelAdapter;
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_core::streaming::{Item, Relayed};
use rig_core::test_utils::{MockError, MockRuntime, MockScript, MockStreamEvent};
use rig_core::{Model, ProviderResponseError};
use rig_ecs::effects::Handler;
use rig_ecs::prelude::*;
use rig_ecs::session_log::SessionStore;
use rig_memory::MemoryStore;

pub(crate) const DEADLINE: Duration = Duration::from_secs(10);

#[allow(unused_macros)]
macro_rules! need {
    ($opt:expr $(, $($msg:tt)+)?) => {{
        let __opt = $opt;
        assert!(__opt.is_some() $(, $($msg)+)?);
        let Some(__val) = __opt else { return };
        __val
    }};
}
pub(crate) use need;

#[allow(unused_macros)]
macro_rules! need_ok {
    ($res:expr $(, $($msg:tt)+)?) => {{
        let __res = $res;
        assert!(__res.is_ok() $(, $($msg)+)?);
        let Ok(__val) = __res else { return };
        __val
    }};
}
pub(crate) use need_ok;

#[allow(unused_macros)]
macro_rules! _or_ty {
    ($t:ty; $_default:ty) => {
        $t
    };
    (; $default:ty) => {
        $default
    };
}
pub(crate) use _or_ty;

#[allow(unused_macros)]
macro_rules! _or_expr {
    ($e:expr; $_default:expr) => {
        $e
    };
    (; $default:expr) => {
        $default
    };
}
pub(crate) use _or_expr;

#[allow(unused_macros)]
macro_rules! test_tool {
    (
        $ty:ty,
        name = $name:expr,
        desc = $desc:expr
        $(, args = $args:ty)?
        $(, output = $output:ty)?
        $(, params = $params:expr)?
        $(, annotations = $ann:expr)?
        $(, footprint($fp_self:ident, $fp_args:pat_param) => $fp_body:expr)?
        , call($self:ident, $ctx:pat_param, $arg:pat_param) => $body:expr $(,)?
    ) => {
        impl rig_core::tool::Tool for $ty {
            const NAME: &'static str = $name;
            type Args = crate::common::_or_ty!($($args)?; serde_json::Value);
            type Output = crate::common::_or_ty!($($output)?; String);
            type Error = rig_core::tool::ToolExecutionError;
            fn description(&self) -> String { $desc.to_owned() }
            fn parameters(&self) -> serde_json::Value {
                crate::common::_or_expr!($($params)?; serde_json::json!({ "type": "object" }))
            }
            $(fn annotations(&self) -> rig_core::completion::ToolAnnotations { $ann })?
            $(fn footprint(&$fp_self, $fp_args: &Self::Args) -> rig_core::tool::Touches { $fp_body })?
            async fn call(
                &$self,
                $ctx: &mut rig_core::tool::ToolContext,
                $arg: Self::Args,
            ) -> Result<Self::Output, Self::Error> {
                $body
            }
        }
    };
}
pub(crate) use test_tool;

#[derive(Resource, Default)]
pub(crate) struct Ended(pub(crate) Vec<TurnOutcome>);

fn log_ended(settled: On<Add<Settled>>, turns: Query<&TurnOutcome>, mut log: ResMut<Ended>) {
    log.0.extend(turns.get(settled.entity).cloned());
}

pub(crate) fn ended(app: &App) -> Vec<TurnOutcome> {
    app.world().resource::<Ended>().0.clone()
}

pub(crate) fn a_turn_ended(world: &mut World) -> bool {
    !world.resource::<Ended>().0.is_empty()
}

pub(crate) fn answered_text(app: &App) -> Option<String> {
    match app.world().resource::<Ended>().0.as_slice() {
        [TurnOutcome::Answered(message)] => message.final_answer(),
        _ => None,
    }
}

pub(crate) fn assert_ended(app: &mut App) {
    assert!(run_until(app, a_turn_ended), "{:?}", notices(app));
}

pub(crate) fn assert_ended_n(app: &mut App, n: usize) {
    assert!(
        run_until(app, |world| world.resource::<Ended>().0.len() == n),
        "{:?}",
        notices(app)
    );
}

#[derive(Resource, Default)]
pub(crate) struct Written {
    pub(crate) records: Vec<EffectRecord>,
    pub(crate) notices: Vec<String>,
}

fn capture_written(
    mut records: MessageReader<EffectRecorded>,
    mut notices: MessageReader<Notice>,
    mut written: ResMut<Written>,
) {
    written.records.extend(records.read().map(|r| r.0.clone()));
    written
        .notices
        .extend(notices.read().map(|n| n.text.clone()));
}

pub(crate) fn records(app: &App) -> Vec<EffectRecord> {
    app.world().resource::<Written>().records.clone()
}

pub(crate) fn notices(app: &App) -> Vec<String> {
    app.world().resource::<Written>().notices.clone()
}

pub(crate) fn model_records(app: &App) -> Vec<EffectRecord> {
    records(app)
        .into_iter()
        .filter(|r| matches!(r.kind, EffectKind::Completion { .. }))
        .collect()
}

pub(crate) fn tool_record(app: &App, name: &str) -> Option<EffectRecord> {
    records(app)
        .into_iter()
        .find(|r| matches!(&r.kind, EffectKind::ToolCall { name: called, .. } if called == name))
}

pub(crate) fn tick(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

pub(crate) struct FnServe<F> {
    key: &'static str,
    serve: F,
}

impl<F> FnServe<F> {
    pub(crate) fn new(key: &'static str, serve: F) -> Self {
        Self { key, serve }
    }
}

impl<F: Fn(EffectKind, Dispatch) -> Reply + Send + Sync + 'static> Serve for FnServe<F> {
    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from(self.key),
            family: FamilyDescriptor::Custom {
                kind: format!("test:{}", self.key),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        (self.serve)(kind, dispatch)
    }
}

pub(crate) fn stalling_stream_handler(key: &'static str, events: Vec<StreamEvent>) -> Handler {
    Handler(ErasedHandler::new(FnServe::new(key, move |_, _| {
        let items: Vec<_> = events
            .iter()
            .cloned()
            .map(|event| Ok(Relayed::Item(Item::Event(event))))
            .collect();
        Reply::Stream(Box::pin(
            futures::stream::iter(items).chain(futures::stream::pending()),
        ))
    })))
}

pub(crate) fn kernel_app(store: &MemoryStore) -> (App, Receiver<()>) {
    let (sender, wakes) = channel();
    let mut app = App::new();
    app.add_plugins(TaskPoolPlugin::default())
        .insert_resource(Wake::new(move || {
            sender.send(()).ok();
        }))
        .insert_resource(SessionStore::new(store.clone()))
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Ended>()
        .init_resource::<Written>()
        .add_systems(Last, capture_written)
        .add_observer(log_ended);
    app.finish();
    app.world_mut()
        .resource_mut::<Time<Virtual>>()
        .set_max_delta(Duration::from_secs(60));
    (app, wakes)
}

pub(crate) fn stage_app() -> App {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin))
        .insert_resource(FallbackErrorHandler(warn))
        .init_resource::<Ended>()
        .init_resource::<Written>()
        .add_systems(Last, capture_written)
        .add_observer(log_ended);
    app.finish();
    app.update();
    app
}

pub(crate) fn session_app(store: &MemoryStore) -> App {
    let mut app = App::new();
    app.set_error_handler(bevy_ecs::error::warn)
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .insert_resource(SessionStore::new(store.clone()));
    app.finish();
    app.update();
    app
}

pub(crate) fn first_agent(app: &mut App) -> Option<Entity> {
    let world = app.world_mut();
    world
        .query_filtered::<Entity, With<Agent>>()
        .iter(world)
        .next()
}

pub(crate) fn set_handler(app: &mut App, agent: Entity, handler: Handler) {
    if let Some(mut connection) = app.world_mut().get_mut::<Connection>(agent) {
        connection.handler = handler;
    }
}

pub(crate) fn steer(app: &mut App, agent: Entity, text: &str) {
    app.world_mut()
        .trigger(Deliver::new(agent, text, DeliveryMode::Steer));
}

pub(crate) fn connection_for(
    model: &Model<MockScript, MockRuntime>,
    model_id: &str,
) -> Option<Connection> {
    let spec = Catalog::builtin().resolve(model_id).ok()?.shared();
    let handler = Handler(ErasedHandler::new(ModelAdapter::<Completion>::new(
        spec.reference(),
        model.clone(),
    )));
    Some(Connection { spec, handler })
}

pub(crate) fn connection(model: &Model<MockScript, MockRuntime>) -> Option<Connection> {
    connection_for(model, "deepseek/deepseek-flash")
}

pub(crate) fn connection_with(
    model: &Model<MockScript, MockRuntime>,
    tools: bool,
) -> Option<Connection> {
    let mut conn = connection(model)?;
    let mut spec = (*conn.spec).clone();
    spec.tools = tools;
    conn.spec = Arc::new(spec);
    Some(conn)
}

pub(crate) fn mock_response(choice: Vec<AssistantContent>) -> Arc<CompletionResponse> {
    let origin = Origin::new("test.api", "test", "model");
    Arc::new(CompletionResponse::new(
        choice,
        Usage::default(),
        origin,
        serde_json::Value::Null,
    ))
}

pub(crate) fn messages(app: &App, agent: Entity) -> Vec<Message> {
    app.world()
        .get::<Conversation>(agent)
        .map_or_else(Vec::new, |c| {
            c.messages().iter().map(|m| (**m).clone()).collect()
        })
}

pub(crate) fn run_until_wake(
    app: &mut App,
    wakes: &Receiver<()>,
    mut done: impl FnMut(&mut World) -> bool,
) {
    let started = Instant::now();
    while started.elapsed() < DEADLINE {
        app.update();
        if done(app.world_mut()) {
            return;
        }
        wakes.recv_timeout(Duration::from_millis(100)).ok();
    }
}

pub(crate) fn run_until(app: &mut App, mut done: impl FnMut(&mut World) -> bool) -> bool {
    let started = Instant::now();
    while started.elapsed() < DEADLINE {
        app.update();
        if done(app.world_mut()) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    false
}

pub(crate) fn advance(app: &mut App, by: Duration) {
    app.insert_resource(TimeUpdateStrategy::ManualDuration(by));
    app.update();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    for _ in 0..3 {
        app.update();
    }
}

pub(crate) fn reply(calls: &[(&str, &str)]) -> Vec<MockStreamEvent> {
    calls
        .iter()
        .map(|(tool, id)| MockStreamEvent::tool_call(*id, *tool, serde_json::json!({})))
        .chain([MockStreamEvent::final_response_with_default_usage()])
        .collect()
}

pub(crate) fn answer(text: &str) -> Vec<MockStreamEvent> {
    vec![
        MockStreamEvent::text(text),
        MockStreamEvent::final_response_with_default_usage(),
    ]
}

pub(crate) fn overloaded() -> Vec<MockStreamEvent> {
    let error = ProviderResponseError::without_status("overloaded").with_transient(Some(true));
    vec![MockStreamEvent::Error(MockError::ProviderResponse(error))]
}
