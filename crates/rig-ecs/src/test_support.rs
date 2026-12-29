//! Shared helpers and test doubles for `rig-ecs` unit tests.

use std::sync::mpsc::Receiver;
use std::time::Duration;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use futures::StreamExt;
use rig_core::Model;
use rig_core::catalog::Catalog;
use rig_core::completion::Message;
use rig_core::effect::{EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey};
use rig_core::operation::Completion;
use rig_core::serve::adapters::ModelAdapter;
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_core::streaming::{Item, Relayed, StreamEvent};
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_memory::Store;
use web_time::Instant;

use crate::AgentPlugin;
use crate::agent::{Agent, AgentId, Conversation, TurnOutcome};
use crate::effects::Handler;
use crate::model::Connection;
use crate::session_log::{SessionLogPlugin, SessionStore};
use crate::stage::Settled;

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
        $(, footprint($fp_self:ident, $fp_args:pat_param) => $fp_body:expr)?
        , call($self:ident, $ctx:pat_param, $arg:pat_param) => $body:expr $(,)?
    ) => {
        impl rig_core::tool::Tool for $ty {
            const NAME: &'static str = $name;
            type Args = $crate::test_support::_or_ty!($($args)?; serde_json::Value);
            type Output = $crate::test_support::_or_ty!($($output)?; String);
            type Error = rig_core::tool::ToolExecutionError;
            fn description(&self) -> String { $desc.to_owned() }
            fn parameters(&self) -> serde_json::Value {
                $crate::test_support::_or_expr!($($params)?; serde_json::json!({ "type": "object" }))
            }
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

pub(crate) fn log_ended(
    settled: On<Add<Settled>>,
    turns: Query<&TurnOutcome>,
    mut ended: ResMut<Ended>,
) {
    ended.0.extend(turns.get(settled.entity).cloned());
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

pub(crate) fn model_connection(model: &Model<MockScript, MockRuntime>) -> Option<Connection> {
    let spec = Catalog::builtin()
        .resolve("deepseek/deepseek-flash")
        .ok()?
        .shared();
    let handler = Handler(ErasedHandler::new(ModelAdapter::<Completion>::new(
        spec.reference(),
        model.clone(),
    )));
    Some(Connection { spec, handler })
}

pub(crate) fn session_app(store: &(impl Store + Clone)) -> App {
    let mut app = App::new();
    app.set_error_handler(bevy_ecs::error::warn)
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .insert_resource(SessionStore::new(store.clone()));
    app.finish();
    app.update();
    app
}

pub(crate) fn first_agent(app: &mut App) -> Option<Entity> {
    let mut agents = app.world_mut().query_filtered::<Entity, With<Agent>>();
    agents.iter(app.world()).next()
}

pub(crate) fn find_agent(world: &mut World, id: &AgentId) -> Option<Entity> {
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    id.find_in(agents.iter(world))
}

pub(crate) fn edit(
    world: &mut World,
    agent: Entity,
    edit: impl FnOnce(&mut Conversation) + Send + Sync + 'static,
) {
    let run =
        |In((agent, edit)): In<(Entity, Box<dyn FnOnce(&mut Conversation) + Send + Sync>)>,
         mut agents: Query<&mut Conversation>| {
            if let Ok(mut conversation) = agents.get_mut(agent) {
                edit(&mut conversation);
            }
        };
    let edited = world.run_system_cached_with(run, (agent, Box::new(edit)));
    assert!(edited.is_ok(), "{edited:?}");
}

pub(crate) fn push_message(world: &mut World, agent: Entity, message: Message) {
    edit(world, agent, |conversation| {
        conversation.push(message);
    });
}

pub(crate) fn messages_of(app: &App, agent: Entity) -> Vec<Message> {
    app.world()
        .get::<Conversation>(agent)
        .map_or_else(Vec::new, |c| {
            c.messages().iter().map(|m| (**m).clone()).collect()
        })
}

pub(crate) fn run_until_wake(app: &mut App, wakes: &Receiver<()>, done: impl Fn(&World) -> bool) {
    let started = Instant::now();
    while started.elapsed() < DEADLINE {
        app.update();
        if done(app.world()) {
            return;
        }
        wakes.recv_timeout(Duration::from_millis(100)).ok();
    }
}

/// Asserts that what `request` sends says each of `texts` once, in this order.
#[track_caller]
pub(crate) fn assert_sent_in_order(
    request: &rig_core::completion::CompletionRequest,
    texts: &[&str],
) {
    let sent = serde_json::to_string(&request.chat_history).unwrap_or_default();
    let once = texts.iter().all(|text| sent.matches(text).count() == 1);
    let places = texts.iter().map(|text| sent.find(text));
    assert!(once && places.is_sorted(), "{texts:?} in {sent}");
}

pub(crate) fn run_until(app: &mut App, done: impl Fn(&World) -> bool) -> bool {
    let started = Instant::now();
    while started.elapsed() < DEADLINE {
        app.update();
        if done(app.world()) {
            return true;
        }
        #[cfg(not(target_family = "wasm"))]
        std::thread::sleep(Duration::from_millis(1));
    }
    false
}
