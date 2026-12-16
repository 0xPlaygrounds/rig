use std::collections::HashMap;
use std::io;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_ecs::reflect::{AppTypeRegistry, ReflectComponent};
use bevy_reflect::prelude::{ReflectDefault, ReflectDeserialize, ReflectSerialize};
use bevy_reflect::serde::TypedReflectSerializer;
use bevy_reflect::{Reflect, TypePath};
use futures::StreamExt;
use rig_core::completion::{Message, Reasoning, Usage};
use rig_core::conversation::{
    Author, CallRef, Change, Entry, Halt, MessageId, STOPPED, StopCause, TurnEnd,
};
use rig_memory::{Files, LogWriteError, MemoryStore, Store};
use serde_json::Value;

use crate::AgentPlugin;
use crate::agent::{
    Agent, AgentId, CallOf, Conversation, LastUsage, Notice, NoticeLevel, Partial, StopTurn,
    SystemPrompt, ToolAccess, Turn, TurnFailure, TurnOf, TurnOutcome,
};
use crate::effects::Handler;
use crate::inbox::{Deliver, DeliveryMode, Incoming, Recalled, Unsent};
use crate::model::{Connection, ModelChoice, ReasoningSetting};
use crate::restore::{CarryOn, Interrupted, Restored};
use crate::retry::Verdict;
use crate::session_log::tests::{edit, push_message};
use crate::session_log::{
    ConversationChanged, ReflectSaved, SessionLog, SessionLogPlugin, SessionRestored, SessionStore,
};
use crate::stage::{
    AgentPass, Decision, Effect, EffectRequest, ForAgent, HoldOf, Holds, Outcome, PrepareSystems,
    ReadyToSettle, ReadyToStart, Settled, Stage, Started, SupersededBy, Supersedes,
};
use crate::tools::{AppToolsExt, Footprint, ToolRequest};
use crate::turn::{RetryVerdict, TurnCall};
use rig_core::catalog::Catalog;
use rig_core::completion::{CompletionResponse, FinishReason};

use rig_core::Model;
use rig_core::effect::{Decider, EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey};
use rig_core::message::{
    AssistantContent, CallId, Origin, ToolCall, ToolFunction, ToolName, UserContent,
};
use rig_core::operation::Completion;
use rig_core::serve::adapters::ModelAdapter;
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve};
use rig_core::streaming::{Item, Part, Relayed, StreamEvent};
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_core::tool::{
    ExitStatus, Scope, Tool, ToolContext, ToolErrorKind, ToolExecutionError, Touches,
};
use std::sync::Arc;

/// An app on `store`, after its first frame restored the session. Like
/// the harness, it only warns about a command on a despawned entity. The
/// store comes after the plugins: any plugin may insert it.
fn app(store: &(impl Store + Clone)) -> App {
    let mut app = App::new();
    app.set_error_handler(bevy_ecs::error::warn)
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .insert_resource(SessionStore::new(store.clone()));
    app.finish();
    app.update();
    app
}

fn first_agent(app: &mut App) -> Option<Entity> {
    let mut agents = app.world_mut().query_filtered::<Entity, With<Agent>>();
    agents.iter(app.world()).next()
}

fn say(app: &mut App, agent: Entity, message: Message) {
    push_message(app.world_mut(), agent, message);
}

/// A plugin's per-agent counter, as the plugin guide's example keeps one.
#[derive(Component, Reflect, Default)]
#[reflect(Component, Saved)]
struct ToolCounts(HashMap<String, u32>);

/// A plugin's count across the session, saved with it.
#[derive(Resource, Reflect, Default)]
#[reflect(Resource, Saved)]
struct Compactions(u32);

/// Every saved component of the first agent, by type path, as reflection
/// writes it.
fn saved(app: &mut App) -> HashMap<String, Value> {
    let agent = first_agent(app);
    let world = app.world();
    let registry = world.resource::<AppTypeRegistry>().read();
    let entity = agent.and_then(|agent| world.get_entity(agent).ok());
    registry
        .iter_with_data::<ReflectSaved>()
        .filter_map(|(registration, _)| {
            let component = registration.data::<ReflectComponent>()?.reflect(entity?)?;
            let value = TypedReflectSerializer::new(component.as_partial_reflect(), &registry);
            let path = registration.type_info().type_path().to_owned();
            // A `null` is saved as absent.
            let value = serde_json::to_value(value)
                .ok()
                .filter(|value| !value.is_null())?;
            Some((path, value))
        })
        .collect()
}

#[test]
fn a_restored_session_has_its_saved_components_and_resources_and_the_messages_its_summary_kept() {
    let store = MemoryStore::default();
    let mut first = app(&store);
    first.world_mut().insert_resource(Compactions(1));
    first.update();
    assert_eq!(
        store.logs().ok(),
        Some(Vec::new()),
        "nothing said, nothing kept"
    );
    let agent = first_agent(&mut first);
    assert!(agent.is_some());
    let Some(agent) = agent else { return };
    let usage = Usage::new().input_tokens(10).output_tokens(5);
    let counts = |reads| ToolCounts(HashMap::from([("read".to_owned(), reads)]));
    first.world_mut().entity_mut(agent).insert((
        ModelChoice("ollama/deepseek-v4-flash".to_owned()),
        ReasoningSetting(Some(Reasoning::Off)),
        SystemPrompt("You review code.".to_owned()),
        ToolAccess::only(["read"]),
        LastUsage(Some(rig_memory::Anchor {
            usage,
            through: rig_core::conversation::MessageId::default(),
        })),
        counts(1),
    ));
    for n in 0..4 {
        say(&mut first, agent, Message::user(format!("question {n}")));
        say(&mut first, agent, Message::assistant(format!("answer {n}")));
        // The newest value wins.
        first.world_mut().entity_mut(agent).insert(counts(n + 1));
        first.world_mut().insert_resource(Compactions(n + 2));
        first.update();
    }
    edit(first.world_mut(), agent, |conversation| {
        let summary = Message::user("The user asked three questions.");
        let compaction = Author::plugin("compaction");
        let summary = Entry::new(summary).by(compaction.clone());
        conversation.splice(..6, [summary], compaction);
    });
    first.update();
    let live = first.world().get::<Conversation>(agent);
    let live = live.map(|conversation| conversation.messages().to_vec());
    let before = saved(&mut first);
    assert_eq!(before.len(), 6, "{before:?}");
    let newest = serde_json::json!({ "read": 4 });
    assert_eq!(before.get(ToolCounts::type_path()), Some(&newest));
    // The model is saved under the key a library program reads, as a string.
    assert_eq!(ModelChoice::type_path(), rig_memory::MODEL);
    let model = serde_json::json!("ollama/deepseek-v4-flash");
    assert_eq!(before.get(rig_memory::MODEL), Some(&model));
    let id = first.world().get::<AgentId>(agent).cloned();
    drop(first);
    let gone = r#"{"seq":99,"n":99,"t":0,"type":"state","key":"a_plugin::Gone","value":1}"#;
    let id = id.unwrap_or_default().0;
    let len = store.read_log(&id).map_or(0, |log| log.len() as u64);
    assert!(
        store
            .append_log(&id, len, format!("{gone}\n").as_bytes())
            .is_ok()
    );

    let mut second = app(&store);
    // What was saved before the summary still comes back; the resource,
    // which this app had not inserted, too.
    assert_eq!(saved(&mut second), before);
    let compactions = second.world().get_resource::<Compactions>();
    assert_eq!(compactions.map(|count| count.0), Some(5));
    let agent = first_agent(&mut second);
    let world = second.world();
    let notices = world.resource::<Messages<Notice>>();
    let mut cursor = notices.get_cursor();
    let mut texts = cursor.read(notices).map(|notice| notice.text.as_str());
    // A value no plugin of this build saves is no notice.
    assert!(!texts.any(|text| text.contains("a_plugin::Gone")));
    let kept = agent.and_then(|agent| world.get::<Conversation>(agent));
    let kept = kept.map(|conversation| conversation.messages().to_vec());
    assert_eq!(kept, live);
    // The summary is its own entry, before the question it kept.
    let summary = Message::user("The user asked three questions.");
    assert_eq!(
        kept.unwrap_or_default(),
        [
            summary,
            Message::user("question 3"),
            Message::assistant("answer 3")
        ]
        .map(std::sync::Arc::new)
    );
}

#[test]
fn a_restored_model_that_cannot_be_used_is_reported_once() {
    let store = MemoryStore::default();
    let mut first = app(&store);
    let agent = first_agent(&mut first);
    assert!(agent.is_some(), "the first frame spawns an agent");
    let Some(agent) = agent else { return };
    let saved = (
        ModelChoice("nobody/none".to_owned()),
        ReasoningSetting(Some(Reasoning::Off)),
    );
    first.world_mut().entity_mut(agent).insert(saved);
    say(&mut first, agent, Message::user("question"));
    first.update();
    drop(first);

    let mut second = app(&store);
    let agent = first_agent(&mut second);
    let world = second.world();
    let notices = world.resource::<Messages<Notice>>();
    let mut cursor = notices.get_cursor();
    let texts: Vec<_> = cursor.read(notices).map(|notice| &notice.text).collect();
    let refused = texts.iter().filter(|text| text.starts_with("Cannot use"));
    assert_eq!(refused.count(), 1, "{texts:?}");
    let connected = agent.and_then(|agent| world.get::<Connection>(agent));
    assert!(connected.is_none());
}

#[test]
fn every_change_the_log_records_is_committed() {
    let mut app = app(&MemoryStore::default());
    // No model answers it, and a reviewer takes that as final, so the
    // message is taken out, between the turn's record opening and ending;
    // a note is left halted.
    let finally = |calls: Query<Entity, (ReadyToSettle, With<TurnCall>)>,
                   mut commands: Commands| {
        for call in &calls {
            commands.entity(call).insert(RetryVerdict(Verdict::Final));
        }
    };
    app.add_systems(AgentPass, finally.in_set(Stage::Review));
    let agent = first_agent(&mut app);
    assert!(agent.is_some());
    let Some(agent) = agent else { return };
    let hello = Deliver::new(agent, "hello", DeliveryMode::Steer);
    app.world_mut().trigger(hello);
    app.update();
    let note = Deliver::new(agent, "a note", DeliveryMode::Inform);
    app.world_mut().trigger(note);
    app.update();
    let committed = app.world().resource::<Messages<ConversationChanged>>();
    let mut cursor = committed.get_cursor();
    let changes = cursor
        .read(committed)
        .map(|change| match change.change.change {
            Change::Push { .. } => "push",
            Change::Splice { .. } => "splice",
            Change::Halt { .. } => "halt",
            Change::Aside { .. } => "aside",
            Change::Reset { .. } => "reset",
        });
    assert_eq!(
        changes.collect::<Vec<_>>(),
        ["push", "aside", "splice", "aside", "push", "halt"]
    );
}

/// Keeps every restored agent idle: its restored turn is stopped before
/// anything of it starts.
fn stay_idle(turns: Query<&TurnOf, With<Restored>>, mut commands: Commands) {
    for &TurnOf(agent) in &turns {
        commands.trigger(StopTurn::plugin_alone(agent, "stay-idle", "restart"));
    }
}

/// The messages of the one agent of the session in `store`, restored and
/// kept idle, after `act` ran on it.
fn session(store: &MemoryStore, act: impl FnOnce(&mut World, Entity)) -> Vec<Message> {
    let mut app = App::new();
    app.insert_resource(SessionStore::new(store.clone()))
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .add_systems(AgentPass, stay_idle.in_set(Stage::Gate));
    app.finish();
    app.update();
    let world = app.world_mut();
    let Ok(agent) = world.query_filtered::<Entity, With<Agent>>().single(world) else {
        return Vec::new();
    };
    act(world, agent);
    assert!(world.resource::<SessionLog>().flush().is_ok());
    let conversation = world.get::<Conversation>(agent);
    conversation.map_or_else(Vec::new, |conversation| {
        conversation
            .messages()
            .iter()
            .map(|message| (**message).clone())
            .collect()
    })
}

#[test]
fn a_message_after_a_stopped_request_says_it_was_stopped() {
    let store = MemoryStore::default();
    let texts = ["run sleep 120 && echo finished", "what is 2 + 2?"];
    let live = session(&store, |world, agent| {
        for text in texts {
            world.trigger(Deliver::new(agent, text, DeliveryMode::Steer));
            // A pass accepts the message and starts the turn.
            world.run_schedule(AgentPass);
            world.trigger(StopTurn::new(agent));
            world.flush();
        }
    });
    let [first, second] = texts;
    let said = [first, STOPPED, second].map(Message::user);
    assert_eq!(live, said);
    assert_eq!(session(&store, |_, _| {}), live);
}

/// A store on a full disk: it reads, but every log write fails.
#[derive(Clone, Copy)]
struct Full;

impl Files for Full {
    fn write_file(&self, _: &str, _: &[u8]) -> io::Result<()> {
        Err(io::Error::other("disk full"))
    }
    fn append_file(&self, _: &str, _: &[u8]) -> io::Result<()> {
        Err(io::Error::other("disk full"))
    }
    fn read_file(&self, _: &str) -> io::Result<Vec<u8>> {
        Err(io::ErrorKind::NotFound.into())
    }
    fn remove_file(&self, _: &str) -> io::Result<()> {
        Ok(())
    }
    fn files(&self) -> io::Result<Vec<String>> {
        Ok(Vec::new())
    }
}

impl Store for Full {
    fn logs(&self) -> io::Result<Vec<String>> {
        Ok(Vec::new())
    }
    fn read_log(&self, _: &str) -> io::Result<Vec<u8>> {
        Err(io::ErrorKind::NotFound.into())
    }
    fn append_log(&self, _: &str, _: u64, _: &[u8]) -> Result<(), LogWriteError> {
        Err(io::Error::other("disk full").into())
    }
    fn replace_log(&self, _: &str, _: u64, _: &[u8]) -> Result<(), LogWriteError> {
        Err(io::Error::other("disk full").into())
    }
    fn destroy(&self) -> io::Result<()> {
        Ok(())
    }
}

/// A failed log write stops the logging, with a notice, but the session
/// stays restored: what waits for that, such as remembering a model the
/// user picks, still runs.
#[test]
fn a_failed_log_write_leaves_the_session_restored() {
    let mut app = App::new();
    app.add_plugins((AgentPlugin, SessionLogPlugin))
        .insert_resource(SessionStore::new(Full));
    app.finish();
    app.update();
    let agent = first_agent(&mut app);
    assert!(agent.is_some());
    let Some(agent) = agent else { return };
    say(&mut app, agent, Message::user("hello"));
    app.update();
    let notices = app.world().resource::<Messages<Notice>>();
    let stopped = notices
        .iter_current_update_messages()
        .any(|notice| notice.text.starts_with("The session is no longer saved"));
    assert!(stopped);
    assert!(app.world().contains_resource::<SessionRestored>());
}

/// Reads one file, as each call says, so a restart runs its unanswered
/// calls again.
struct Look;

impl Tool for Look {
    const NAME: &'static str = "look";
    type Args = serde_json::Value;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Looks.".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    /// Each call reads one file, whatever its tool's annotations say.
    fn footprint(&self, _: &serde_json::Value) -> Touches {
        Touches::Reads(Scope::Paths(vec!["/work/a.rs".into()]))
    }

    /// Publishes how it ended, as a command does, for its row.
    async fn call(
        &self,
        context: &mut ToolContext,
        _: serde_json::Value,
    ) -> Result<String, ToolExecutionError> {
        context.insert_result(ExitStatus::Exited(7)).ok();
        Ok("seen".to_owned())
    }
}

/// What the call `call` published, as the session saved in `store` keeps
/// it with its result.
fn saved_exit(store: &MemoryStore, call: &str) -> Option<ExitStatus> {
    let session = rig_memory::Session::read(store).ok()?;
    let conversation = session.agents.into_iter().next()?.conversation;
    let call = CallId::from_wire(call);
    let entries: Vec<_> = conversation.entries().collect();
    let facts = entries.windows(2).find_map(|pair| {
        let [reply, results] = pair else { return None };
        let Message::Assistant(message) = reply.message else {
            return None;
        };
        let calls: Vec<_> = CallRef::calls(reply.id, message).collect();
        let facts = results
            .facts
            .of(calls.iter().map(|(at, asked)| (*at, &asked.id)));
        let mut found = calls.iter().zip(facts);
        found.find_map(|((_, asked), facts)| facts.filter(|_| asked.id == call).cloned())
    })?;
    facts.get::<ExitStatus>().ok().flatten()
}

/// May change anything, so a restart answers its unanswered calls as
/// interrupted.
struct Touch;

impl Tool for Touch {
    const NAME: &'static str = "touch";
    type Args = serde_json::Value;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Touches.".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn call(
        &self,
        _: &mut ToolContext,
        _: serde_json::Value,
    ) -> Result<String, ToolExecutionError> {
        Ok("touched".to_owned())
    }
}

/// Each tool call a Gate system saw, by tool, and whether a restart
/// carried it on.
#[derive(Resource, Default)]
struct Gated(Vec<(String, bool)>);

fn note_gated(calls: Query<(&ToolRequest, Has<Restored>), ReadyToStart>, mut gated: ResMut<Gated>) {
    for (request, restored) in &calls {
        let name = request.call.function.name.as_str().to_owned();
        gated.0.push((name, restored));
    }
}

/// Holds every `touch` call, as an approval nobody gave.
fn hold_touches(calls: Query<(Entity, &ToolRequest), ReadyToStart>, mut commands: Commands) {
    for (call, request) in &calls {
        if request.call.function.name.as_str() == "touch" {
            commands.spawn(HoldOf(call));
        }
    }
}

/// How each turn ended.
#[derive(Resource, Default)]
struct Ended(Vec<TurnOutcome>);

/// The session in `store` on `model`, with `look`, `touch`, a gate that
/// notes the calls it sees and what `configure` adds, after its first
/// frame.
fn tools_app(
    store: &(impl Store + Clone),
    model: &Model<MockScript, MockRuntime>,
    configure: impl FnOnce(&mut App),
) -> App {
    let spec = Catalog::builtin().resolve("deepseek/deepseek-flash");
    let connection = spec.ok().map(|spec| {
        let spec = spec.shared();
        let handler = ModelAdapter::<Completion>::new(spec.reference(), model.clone());
        let handler = Handler(ErasedHandler::new(handler));
        Connection { spec, handler }
    });
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin, SessionLogPlugin))
        .insert_resource(SessionStore::new(store.clone()))
        .init_resource::<Gated>()
        .init_resource::<Ended>()
        .add_tool(Look)
        .add_tool(Touch)
        .add_systems(AgentPass, note_gated.in_set(Stage::Gate))
        .add_observer(move |added: On<Add<Agent>>, mut commands: Commands| {
            if let Some(connection) = connection.clone() {
                commands.entity(added.entity).insert(connection);
            }
        })
        .add_observer(
            |settled: On<Add<Settled>>, turns: Query<&TurnOutcome>, mut ended: ResMut<Ended>| {
                ended.0.extend(turns.get(settled.entity).cloned());
            },
        );
    configure(&mut app);
    app.finish();
    app.update();
    app
}

/// Runs frames until `done`, for at most ten seconds; whether it was done.
fn run_until(app: &mut App, done: impl Fn(&World) -> bool) -> bool {
    let started = std::time::Instant::now();
    while started.elapsed() < std::time::Duration::from_secs(10) {
        app.update();
        if done(app.world()) {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    false
}

/// A session whose agent's model asked to `touch`, then `look`, and that
/// exited while a gate held the `touch` call, the `look` call waiting
/// behind it.
fn held_at_exit() -> MemoryStore {
    held_at_exit_with(|_| {})
}

/// As [`held_at_exit`], with what `configure` adds.
fn held_at_exit_with(configure: impl FnOnce(&mut App)) -> MemoryStore {
    let store = MemoryStore::default();
    let call = |id: &str, tool: &str| MockStreamEvent::tool_call(id, tool, serde_json::json!({}));
    let model = Model::from_stream_turns([vec![
        call("t1", "touch"),
        call("l1", "look"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |app| {
        app.add_systems(AgentPass, hold_touches.in_set(Stage::Gate));
        configure(app);
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    let held = |world: &World| {
        let gated = &world.resource::<Gated>().0;
        gated.iter().any(|(tool, _)| tool == "touch")
    };
    assert!(run_until(&mut app, held));
    app.world_mut().write_message(AppExit::Success);
    app.update();
    store
}

/// The conversation of the first agent, as JSON.
fn said(app: &mut App) -> String {
    let agent = first_agent(app);
    let conversation = agent.and_then(|agent| app.world().get::<Conversation>(agent));
    let messages = conversation.map(|conversation| conversation.messages().to_vec());
    serde_json::to_string(&messages).unwrap_or_default()
}

#[test]
fn an_exit_stops_the_running_turn_and_a_restart_carries_nothing_on() {
    let store = held_at_exit();
    // As the user's stop does: neither call ran, the request is halted and
    // the turn's record says why it stopped.
    let saved = rig_memory::Session::read(&store).ok();
    let conversation = saved
        .and_then(|session| session.agents.into_iter().next())
        .map(|agent| agent.conversation);
    assert!(conversation.is_some());
    let Some(conversation) = conversation else {
        return;
    };
    let said = serde_json::to_string(conversation.messages()).unwrap_or_default();
    assert_eq!(said.matches("Not run: the run ended.").count(), 2, "{said}");
    assert_eq!(conversation.halted(), Some(Halt::Stopped));
    let ended = conversation
        .turns()
        .last()
        .and_then(|(_, record)| record.end);
    assert!(
        matches!(&ended, Some(TurnEnd::Stopped { by: Some(StopCause::Exit(why)), .. }) if why == "the run ended"),
        "{ended:?}"
    );
    // The restart starts nothing; the next message reaches the model after
    // the note that the request was stopped.
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::text("done"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |_| {});
    for _ in 0..5 {
        app.update();
    }
    assert!(app.world().resource::<Gated>().0.is_empty());
    assert_eq!(model.request_count(), 0);
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "what now?", DeliveryMode::Steer));
    }
    let ended = |world: &World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, ended));
    let sent = serde_json::to_string(&model.requests()).unwrap_or_default();
    assert!(sent.contains(STOPPED), "{sent}");
}

/// Lets every running turn carry on across a restart.
fn carry_on(turns: Query<Entity, (With<TurnOf>, Without<CarryOn>)>, mut commands: Commands) {
    for turn in &turns {
        commands.entity(turn).insert(CarryOn);
    }
}

#[test]
fn a_turn_a_plugin_carries_on_outlives_an_exit_and_is_gated_again() {
    let with_carry_on = |app: &mut App| {
        app.add_systems(AgentPass, carry_on.in_set(Stage::Gate));
    };
    let store = held_at_exit_with(with_carry_on);
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::text("done"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, with_carry_on);
    let ended = |world: &World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, ended));
    // The held change never started, so it is restored work every gate
    // sees again, as is the read-only call; both run, and the turn goes on.
    let gated = app.world().resource::<Gated>().0.clone();
    assert_eq!(
        gated,
        [("touch".to_owned(), true), ("look".to_owned(), true)]
    );
    let said = said(&mut app);
    assert!(
        said.contains("touched") && said.contains("seen") && said.contains("done"),
        "{said}"
    );
    assert_eq!(model.request_count(), 1);
}

/// A model that streams the start of an answer, then never finishes.
struct Halfway;

impl Serve for Halfway {
    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from("halfway"),
            family: FamilyDescriptor::Custom {
                kind: "test:halfway".into(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(&self, _: EffectKind, _: Dispatch) -> Reply {
        let text = Relayed::Item(Item::Event(StreamEvent::Text {
            part: Part::new(0),
            text: "The answer is".to_owned(),
        }));
        let stalls = futures::stream::iter([Ok(text)]).chain(futures::stream::pending());
        Reply::Stream(Box::pin(stalls))
    }
}

#[test]
fn an_exit_mid_reply_keeps_what_streamed_and_the_restart_writes_no_new_reply() {
    let store = MemoryStore::default();
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let mut app = tools_app(&store, &model, |_| {});
    let Some(agent) = first_agent(&mut app) else {
        return;
    };
    let world = app.world_mut();
    if let Some(mut connection) = world.get_mut::<Connection>(agent) {
        connection.handler = Handler(ErasedHandler::new(Halfway));
    }
    world.trigger(Deliver::new(agent, "explain", DeliveryMode::Steer));
    let streamed = |world: &World| {
        let mut partials = world.iter_entities().filter_map(|it| it.get::<Partial>());
        partials.any(|partial| !partial.text.is_empty())
    };
    assert!(run_until(&mut app, streamed));
    app.world_mut().write_message(AppExit::Success);
    app.update();
    drop(app);
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::text("done"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |_| {});
    for _ in 0..5 {
        app.update();
    }
    let said = said(&mut app);
    assert!(said.contains("The answer is"), "{said}");
    assert_eq!(model.request_count(), 0);
    let agent = first_agent(&mut app);
    let conversation = agent.and_then(|agent| app.world().get::<Conversation>(agent));
    assert_eq!(
        conversation.and_then(|conversation| conversation.halted()),
        Some(Halt::Stopped)
    );
    // The next message is the next request: the model reads what it had
    // written, that it was stopped, then the message.
    if let Some(agent) = agent {
        app.world_mut()
            .trigger(Deliver::new(agent, "go on", DeliveryMode::Steer));
    }
    let ended = |world: &World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, ended));
    let sent = serde_json::to_string(&model.requests()).unwrap_or_default();
    let order = ["The answer is", STOPPED, "go on"].map(|text| sent.find(text));
    assert!(
        order.iter().all(Option::is_some) && order.is_sorted(),
        "{sent}"
    );
    assert_eq!(model.request_count(), 1);
}

/// Once the session can no longer be saved, a call that may change
/// something is answered without running, since a restart could not tell
/// that it ran; a call that only reads still runs, and the user is told
/// once.
#[test]
fn no_changing_call_starts_once_the_session_cannot_be_saved() {
    let call = |id: &str, tool: &str| MockStreamEvent::tool_call(id, tool, serde_json::json!({}));
    let model = Model::from_stream_turns([
        vec![
            call("t1", "touch"),
            call("l1", "look"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let mut app = tools_app(&Full, &model, |app| {
        // The log reports its failure at the end of the frame.
        app.init_resource::<Errors>()
            .add_systems(crate::Persist, note_errors.after(crate::WriteLogs));
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    let ended = |world: &World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, ended));
    let said = said(&mut app);
    let refused = "Not run: the session can no longer be saved (";
    assert!(
        said.contains(refused) && !said.contains("touched") && said.contains("seen"),
        "{said}"
    );
    let errors = &app.world().resource::<Errors>().0;
    assert!(
        matches!(errors.as_slice(), [error] if error.starts_with("The session is no longer saved")),
        "{errors:?}"
    );
}

/// The text of every error notice.
#[derive(Resource, Default)]
struct Errors(Vec<String>);

fn note_errors(mut notices: MessageReader<Notice>, mut errors: ResMut<Errors>) {
    let failed = notices
        .read()
        .filter(|notice| notice.level == NoticeLevel::Error);
    errors.0.extend(failed.map(|notice| notice.text.clone()));
}

/// May change anything, and never answers.
struct Wait;

impl Tool for Wait {
    const NAME: &'static str = "wait";
    type Args = serde_json::Value;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Waits.".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    async fn call(
        &self,
        _: &mut ToolContext,
        _: serde_json::Value,
    ) -> Result<String, ToolExecutionError> {
        std::future::pending::<()>().await;
        Ok(String::new())
    }
}

/// Only reads, and never answers.
struct Peek;

impl Tool for Peek {
    const NAME: &'static str = "peek";
    type Args = serde_json::Value;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Peeks.".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    fn footprint(&self, _: &serde_json::Value) -> Touches {
        Touches::Reads(Scope::Anything)
    }

    async fn call(
        &self,
        _: &mut ToolContext,
        _: serde_json::Value,
    ) -> Result<String, ToolExecutionError> {
        std::future::pending::<()>().await;
        Ok(String::new())
    }
}

#[test]
fn a_read_a_crash_cut_short_is_answered_as_one_that_only_read() {
    let store = MemoryStore::default();
    let call = MockStreamEvent::tool_call("p1", "peek", serde_json::json!({}));
    let model = Model::from_stream_turns([vec![
        call,
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |app| {
        app.add_tool(Peek);
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    let peeking = |world: &World| {
        let mut started = world.iter_entities().filter(|it| it.contains::<Started>());
        started.any(|it| it.contains::<ToolRequest>())
    };
    assert!(run_until(&mut app, peeking));
    // A crash: nothing more is written, and a read's start is not marked.
    drop(app);
    let (_, said, _) = restart_after(store, |app| {
        app.add_tool(Peek);
    });
    let cut = "Stopped: the session restarted. It only read; run it again if you still need it.";
    assert!(said.contains(cut), "{said}");
}

/// A session whose agent's model asked to `first` (`touch` or `look`),
/// then `wait`, that crashed while `wait` ran, `first` settled.
fn crashed_mid_reply(first: &str) -> MemoryStore {
    let store = MemoryStore::default();
    let call = |id: &str, tool: &str| MockStreamEvent::tool_call(id, tool, serde_json::json!({}));
    let model = Model::from_stream_turns([vec![
        call("t1", first),
        call("w1", "wait"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |app| {
        app.add_tool(Wait);
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    let waiting = |world: &World| {
        let started = world
            .iter_entities()
            .filter(|entity| entity.contains::<Started>());
        started
            .filter_map(|entity| entity.get::<ToolRequest>())
            .any(|request| request.call.function.name.as_str() == "wait")
    };
    assert!(run_until(&mut app, waiting));
    // A crash: nothing more is written.
    drop(app);
    store
}

/// Who decided each tool call that settled, by tool.
#[derive(Resource, Default)]
struct Decided(Vec<(String, Option<Decider>)>);

/// [`tools_app`] after a crash mid-reply, with `Wait`, noting who decided
/// each call, with what `configure` adds, run until its turn ended; the
/// conversation as JSON.
fn restart_after_crash(configure: impl FnOnce(&mut App)) -> (App, String, MemoryStore) {
    restart_after(crashed_mid_reply("touch"), configure)
}

/// As [`restart_after_crash`], from `store`.
fn restart_after(
    store: MemoryStore,
    configure: impl FnOnce(&mut App),
) -> (App, String, MemoryStore) {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::text("done"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |app| {
        app.add_tool(Wait).init_resource::<Decided>().add_observer(
            |settled: On<Add<Settled>>,
             calls: Query<(&ToolRequest, &Decision)>,
             mut decided: ResMut<Decided>| {
                if let Ok((request, decision)) = calls.get(settled.entity) {
                    let name = request.call.function.name.as_str().to_owned();
                    decided.0.push((name, decision.by().cloned()));
                }
            },
        );
        configure(app);
    });
    let ended = |world: &World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, ended));
    let said = said(&mut app);
    // Every mark goes with the results.
    let marks = aside_kinds(&mut app);
    assert!(!marks.iter().any(|kind| kind == "rig.call"), "{said}");
    (app, said, store)
}

#[test]
fn a_restart_stops_what_a_crash_left_and_keeps_what_finished() {
    let (mut app, said, store) = restart_after_crash(|_| {});
    // `touch` settled before the crash: its result stands, and it did not
    // run again; `wait` was running: it is answered as cut short. No gate
    // saw either, and the turn stopped before the model was asked again.
    assert!(
        said.contains("touched") && said.contains(&interrupted()) && !said.contains("done"),
        "{said}"
    );
    assert!(app.world().resource::<Gated>().0.is_empty());
    let stopped = matches!(app.world().resource::<Ended>().0.as_slice(),
        [TurnOutcome::Stopped(stop)] if *stop.cause() == StopCause::Restarted);
    assert!(stopped, "{:?}", app.world().resource::<Ended>().0);
    // Only `wait` is drawn as stopped: `touch` keeps its own look.
    let agent = first_agent(&mut app);
    let conversation = agent.and_then(|agent| app.world().get::<Conversation>(agent));
    let ended = conversation.and_then(|it| it.turns().last().and_then(|(_, record)| record.end));
    let called = |at: &CallRef| {
        let conversation = conversation?;
        let reply = conversation
            .messages()
            .get(conversation.index_of(at.reply)?)?;
        let Message::Assistant(reply) = &**reply else {
            return None;
        };
        let call = reply.tool_calls().nth(usize::try_from(at.index).ok()?)?;
        Some(call.id.wire().into_owned())
    };
    let calls: Option<Vec<String>> = match &ended {
        Some(TurnEnd::Stopped { calls, .. }) => calls.iter().map(called).collect(),
        _ => None,
    };
    assert_eq!(calls, Some(vec!["w1".to_owned()]), "{ended:?}");
    // The saved session has no mark left either.
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let saved = rig_memory::Session::read(&store).map(|session| session.agents);
    let marks = saved.map(|agents| {
        let asides = agents.iter().flat_map(|it| it.conversation.asides());
        asides.filter(|(_, aside)| aside.kind == "rig.call").count()
    });
    assert_eq!(marks.ok(), Some(0usize));
}

/// Refuses a restored `wait` that a crash interrupted.
fn answer_waits(mut calls: Query<(&ToolRequest, &Interrupted, &mut Decision), Without<Outcome>>) {
    for (request, interrupted, mut decision) in &mut calls {
        if request.call.function.name.as_str() == "wait"
            && matches!(interrupted, Interrupted::Started)
        {
            let answer = Outcome::refused("not waited for again");
            decision.decide(Decider::plugin("crash-resume"), answer);
        }
    }
}

/// Whether each settled call was refused, by tool.
#[derive(Resource, Default)]
struct Refused(Vec<(String, bool)>);

#[test]
fn a_plugin_answers_a_call_a_crash_interrupted_first() {
    let (app, said, _) = restart_after_crash(|app| {
        app.init_resource::<Refused>()
            .add_systems(AgentPass, answer_waits.in_set(Stage::Gate))
            .add_observer(
                |settled: On<Add<Settled>>,
                 calls: Query<(&ToolRequest, &Outcome)>,
                 mut refused: ResMut<Refused>| {
                    if let Ok((request, outcome)) = calls.get(settled.entity) {
                        let name = request.call.function.name.as_str().to_owned();
                        let refusal = outcome.0.as_ref().is_err_and(|report| report.refusal);
                        refused.0.push((name, refusal));
                    }
                },
            );
    });
    assert!(
        said.contains("not waited for again") && !said.contains(&interrupted()),
        "{said}"
    );
    // The stop keeps the decision as it was made: a refusal, by its plugin.
    let refused = &app.world().resource::<Refused>().0;
    assert!(refused.contains(&("wait".to_owned(), true)), "{refused:?}");
    let decided = &app.world().resource::<Decided>().0;
    let by = Some(Decider::plugin("crash-resume"));
    assert!(decided.contains(&("wait".to_owned(), by)), "{decided:?}");
}

/// Answers each restored `wait` with a key, by a decision.
fn answer_with_key(mut calls: Query<(&ToolRequest, &mut Decision), With<Interrupted>>) {
    for (request, mut decision) in &mut calls {
        if request.call.function.name.as_str() == "wait" {
            let answer = rig_core::tool::ToolResult::success("token ghp_secret".into());
            decision.decide(Decider::plugin("crash-resume"), answer);
        }
    }
}

/// Answers each restored `wait` with a key, on the call itself: a result,
/// or an error.
fn put_answer_with_key(
    error: bool,
) -> impl FnMut(Query<(Entity, &ToolRequest), (With<Interrupted>, Without<Outcome>)>, Commands) {
    move |calls, mut commands| {
        for (call, request) in &calls {
            if request.call.function.name.as_str() == "wait" {
                let answer = match error {
                    false => Outcome::from(rig_core::tool::ToolResult::success(
                        "token ghp_secret".into(),
                    )),
                    true => Outcome(Err(rig_core::error::ErrorReport::new(
                        rig_core::error::ErrorKind::Other,
                        "token ghp_secret",
                    ))),
                };
                commands.entity(call).insert(answer);
            }
        }
    }
}

/// The text of each call's answer as it settles.
#[derive(Resource, Default)]
struct Settling(Vec<String>);

/// A stop puts an answer it commits for a call that never settled, a gate's
/// decision or a result or error on the call, through the `ResultFilter`,
/// in the conversation and on the call as it settles.
#[test]
fn a_stop_puts_an_unsettled_answer_through_the_result_filter() {
    for answered in ["decided", "result", "error"] {
        let (app, said, _) = restart_after_crash(|app| {
            let filter = |answer: &Outcome| {
                let text = answer.tool_result().output().render();
                let text = text.replace("ghp_secret", "[hidden]");
                Some(Outcome::from(rig_core::tool::ToolResult::success(
                    text.into(),
                )))
            };
            app.insert_resource(crate::tools::ResultFilter(Arc::new(filter)))
                .init_resource::<Settling>()
                .add_observer(
                    |settled: On<Add<Settled>>,
                     calls: Query<&Outcome, With<ToolRequest>>,
                     mut settling: ResMut<Settling>| {
                        if let Ok(outcome) = calls.get(settled.entity) {
                            settling.0.push(outcome.tool_result().output().render());
                        }
                    },
                );
            let error = answered == "error";
            match answered {
                "decided" => app.add_systems(AgentPass, answer_with_key.in_set(Stage::Gate)),
                _ => app.add_systems(AgentPass, put_answer_with_key(error).in_set(Stage::Gate)),
            };
        });
        let kept = said.contains("token [hidden]") && !said.contains("ghp_secret");
        assert!(kept, "{answered}: {said}");
        // The call settles with it too, as what reads the call sees it.
        let settled = &app.world().resource::<Settling>().0;
        let hidden = !settled.is_empty() && settled.iter().all(|text| !text.contains("ghp_secret"));
        assert!(hidden, "{answered}: {settled:?}");
    }
}

/// Lets a restored `touch` run again, its turn carried on.
fn rerun_touches(
    calls: Query<(Entity, &ToolRequest, &CallOf), With<Interrupted>>,
    mut commands: Commands,
) {
    for (call, request, &CallOf(turn)) in &calls {
        if request.call.function.name.as_str() == "touch" {
            commands.entity(call).remove::<Interrupted>();
            commands.entity(turn).insert(CarryOn);
        }
    }
}

#[test]
fn a_call_a_plugin_lets_run_again_is_gated_first() {
    let (app, said, _) = restart_after_crash(|app| {
        app.add_systems(AgentPass, rerun_touches.in_set(PrepareSystems::Edit));
    });
    let gated = &app.world().resource::<Gated>().0;
    assert_eq!(gated, &[("touch".to_owned(), true)]);
    let decided = &app.world().resource::<Decided>().0;
    let touch = decided.iter().find(|(tool, _)| tool == "touch");
    assert_eq!(
        touch,
        Some(&("touch".to_owned(), None)),
        "it ran: {decided:?}"
    );
    assert!(
        said.contains("touched") && said.contains(&interrupted()),
        "{said}"
    );
}

#[test]
fn a_restored_turn_a_gate_stops_starts_nothing() {
    let store = crashed_mid_reply("touch");
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let mut app = tools_app(&store, &model, |app| {
        app.add_tool(Wait)
            .add_systems(AgentPass, stay_idle.in_set(Stage::Gate));
    });
    let ended = |world: &World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, ended));
    let stopped = matches!(app.world().resource::<Ended>().0.as_slice(),
        [TurnOutcome::Stopped(stop)]
            if matches!(stop.cause(), StopCause::Plugin { why, .. } if why == "restart"));
    assert!(stopped, "{:?}", app.world().resource::<Ended>().0);
    // What finished keeps its result, what ran is cut short by the gate's
    // stop, and the model was not asked.
    let said = said(&mut app);
    let cut = "Stopped: restart. It may have partly run; check before running it again.";
    assert!(said.contains("touched") && said.contains(cut), "{said}");
    assert_eq!(model.request_count(), 0);
}

/// Carries each restored turn on, holds its interrupted calls, and fails
/// it.
fn hold_and_fail(
    turns: Query<Entity, (With<Restored>, With<TurnOf>, Without<CarryOn>)>,
    calls: Query<(Entity, &CallOf), (With<Interrupted>, Without<Holds>, Without<Settled>)>,
    mut commands: Commands,
) {
    for turn in &turns {
        commands.entity(turn).insert(CarryOn);
    }
    for (call, &CallOf(turn)) in &calls {
        commands.spawn(HoldOf(call));
        commands
            .entity(turn)
            .insert(TurnOutcome::Failed(TurnFailure::final_failure("boom")));
    }
}

#[test]
fn a_failed_restored_turn_keeps_what_finished_and_cuts_short_what_ran() {
    let (app, said, _) = restart_after_crash(|app| {
        app.add_systems(AgentPass, hold_and_fail.in_set(Stage::Gate));
    });
    let failed = matches!(app.world().resource::<Ended>().0.as_slice(),
        [TurnOutcome::Failed(why)] if why.why() == "boom");
    assert!(failed, "{:?}", app.world().resource::<Ended>().0);
    // `touch` settled before the crash: its result stands, once. `wait`
    // was running: it may have partly run.
    let cut =
        "Stopped: the turn failed: boom. It may have partly run; check before running it again.";
    assert_eq!(said.matches("touched").count(), 1, "{said}");
    assert!(said.contains(cut), "{said}");
}

/// Where each restored turn began and its index, as Gate saw it.
#[derive(Resource, Default)]
struct Began(Vec<(u64, MessageId)>);

#[test]
fn a_turn_a_crash_cut_short_carries_on_where_it_began() {
    let (mut app, _, _) = restart_after_crash(|app| {
        let note = |turns: Query<&Turn, (With<Restored>, With<TurnOf>)>,
                    mut began: ResMut<Began>| {
            began
                .0
                .extend(turns.iter().map(|turn| (turn.index, turn.start)));
        };
        app.init_resource::<Began>()
            .add_systems(AgentPass, note.in_set(Stage::Gate));
    });
    let agent = first_agent(&mut app);
    let conversation = agent.and_then(|agent| app.world().get::<Conversation>(agent));
    let go = conversation.and_then(|conversation| {
        let mut entries = conversation.entries();
        entries
            .find(|entry| entry.message == &Message::user("go"))
            .map(|entry| entry.id)
    });
    assert!(go.is_some());
    // The same, first turn, carried on from the message that started it,
    // its one record left open by the crash and closed by the restart.
    let began = &app.world().resource::<Began>().0;
    assert_eq!(began.first().copied(), go.map(|go| (0, go)), "{began:?}");
    let records = conversation
        .into_iter()
        .flat_map(|conversation| conversation.turns());
    let records: Vec<_> = records
        .map(|(_, record)| (record.index, Some(record.start), record.end.is_some()))
        .collect();
    assert_eq!(records, [(0, go, true)]);
}

/// The holds a gate put on restored calls while it asked someone.
#[derive(Resource, Default)]
struct Asking(Vec<Entity>);

/// On a call [`ask`] asked about.
#[derive(Component)]
struct Asked;

/// Holds each restored call a crash interrupted while it asks, once, its
/// turn left to it.
fn ask(
    calls: Query<(Entity, &CallOf), (With<Interrupted>, Without<Outcome>, Without<Asked>)>,
    mut asking: ResMut<Asking>,
    mut commands: Commands,
) {
    for (call, &CallOf(turn)) in &calls {
        commands.entity(call).insert(Asked);
        commands.entity(turn).insert(CarryOn);
        asking.0.push(commands.spawn(HoldOf(call)).id());
    }
}

#[test]
fn a_call_a_crash_interrupted_waits_while_a_plugin_holds_it() {
    let store = crashed_mid_reply("touch");
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::text("done"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |app| {
        app.add_tool(Wait)
            .init_resource::<Asking>()
            .init_resource::<InterruptedKinds>()
            .add_systems(AgentPass, ask.in_set(Stage::Gate))
            .add_observer(note_interrupted_kind);
    });
    for _ in 0..5 {
        app.update();
    }
    let world = app.world_mut();
    let mut answered = world.query_filtered::<(), (With<Interrupted>, With<Outcome>)>();
    assert_eq!(
        answered.iter(world).count(),
        0,
        "nothing is answered while held"
    );
    assert!(world.resource::<Ended>().0.is_empty());
    let holds = std::mem::take(&mut world.resource_mut::<Asking>().0);
    assert_eq!(holds.len(), 2);
    for hold in holds {
        world.despawn(hold);
    }
    let ended = |world: &World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, ended));
    let said = said(&mut app);
    assert!(
        said.contains("touched") && said.contains(&interrupted()),
        "{said}"
    );
    // The call the crash cut short is answered as cancelled, not as a
    // failure of some other kind.
    let kinds = &app.world().resource::<InterruptedKinds>().0;
    assert!(
        !kinds.is_empty()
            && kinds
                .iter()
                .all(|kind| *kind == Some(ToolErrorKind::Cancelled)),
        "{kinds:?}"
    );
}

/// The error kind of each interrupted call's answer, as it was answered.
#[derive(Resource, Default)]
struct InterruptedKinds(Vec<Option<ToolErrorKind>>);

fn note_interrupted_kind(
    answered: On<Add<Outcome>>,
    outcomes: Query<&Outcome, With<Interrupted>>,
    mut kinds: ResMut<InterruptedKinds>,
) {
    if let Ok(outcome) = outcomes.get(answered.entity) {
        let result = outcome.tool_result();
        let kind = result.error().map(ToolExecutionError::kind);
        if kind.is_some() {
            kinds.0.push(kind);
        }
    }
}

#[test]
fn a_calls_facts_are_saved_with_its_result() {
    let store = MemoryStore::default();
    let call = MockStreamEvent::tool_call("l1", "look", serde_json::json!({}));
    let model = Model::from_stream_turns([
        vec![call, MockStreamEvent::final_response_with_default_usage()],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let mut app = tools_app(&store, &model, |_| {});
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    let ended = |world: &World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, ended));
    app.update();
    assert_eq!(saved_exit(&store, "l1"), Some(ExitStatus::Exited(7)));
}

#[test]
fn a_read_that_finished_before_a_crash_keeps_its_result() {
    let (app, said, store) = restart_after(crashed_mid_reply("look"), |_| {});
    // What it published is kept with its result too.
    assert_eq!(saved_exit(&store, "t1"), Some(ExitStatus::Exited(7)));
    // `look` reads only, and settled while `wait` ran: answered with its
    // result, so no gate saw it and it did not run again.
    assert!(
        said.contains("seen") && said.contains(&interrupted()),
        "{said}"
    );
    assert!(app.world().resource::<Gated>().0.is_empty());
}

/// Answers the first model call with a reply asking for `asked`, each a
/// tool and its arguments, under one id, as a replayed or a plugin's
/// answer may: a live stream renames a repeated id, an answer decided for
/// it does not.
fn answer_twice(
    asked: [(&'static str, Value); 2],
) -> impl FnMut(Query<&mut Decision, (With<TurnCall>, ReadyToStart)>, Local<bool>) {
    move |mut calls, mut answered| {
        for mut decision in &mut calls {
            let call = |(tool, args): &(&str, Value)| {
                let name = ToolName::new(*tool).ok()?;
                let function = ToolFunction::new(name, args.clone());
                Some(AssistantContent::ToolCall(ToolCall::from_wire(
                    "c9", function,
                )))
            };
            let choice: Option<Vec<_>> = asked.iter().map(call).collect();
            let origin = Origin::new("test.api", "test", "model");
            let reply = choice.map(|choice| {
                let reply = CompletionResponse::new(choice, Usage::default(), origin, Value::Null);
                Ok(rig_core::effect::Answered::Completion(Arc::new(
                    reply.with_finish_reason(FinishReason::ToolCalls),
                )))
            });
            if let Some(reply) = reply.filter(|_| !*answered) {
                *answered = decision.decide(Decider::plugin("replay"), reply);
            }
        }
    }
}

#[test]
fn each_call_sharing_an_id_keeps_its_own_result_across_a_crash() {
    let store = MemoryStore::default();
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let mut app = tools_app(&store, &model, |app| {
        app.add_tool(Peek);
        let asked = [
            ("peek", serde_json::json!({})),
            ("look", serde_json::json!({})),
        ];
        app.add_systems(AgentPass, answer_twice(asked).in_set(Stage::Gate));
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    // The second call settled, and the session saved it, while the first
    // still runs.
    let saved = store.clone();
    let settled = move |_: &World| {
        let session = rig_memory::Session::read(&saved);
        let agents = session.map(|session| session.agents).unwrap_or_default();
        let asides = agents.iter().flat_map(|agent| agent.conversation.asides());
        let mut states = asides.map(|(_, aside)| aside.value.get("state").cloned());
        states.any(|state| state == Some(Value::from("settled")))
    };
    assert!(run_until(&mut app, settled));
    // A crash: nothing more is written.
    drop(app);
    let (_, said, store) = restart_after(store, |app| {
        app.add_tool(Peek);
    });
    let session = rig_memory::Session::read(&store).map(|session| session.agents);
    let agents = session.unwrap_or_default();
    let conversation = agents.first().map(|agent| &agent.conversation);
    let entries: Vec<_> = conversation
        .into_iter()
        .flat_map(|it| it.entries())
        .collect();
    let answered = entries.windows(2).find_map(|pair| {
        let [reply, results] = pair else { return None };
        let (Message::Assistant(asked), Message::User { content }) =
            (reply.message, results.message)
        else {
            return None;
        };
        let calls: Vec<_> = CallRef::calls(reply.id, asked).collect();
        let facts = results
            .facts
            .of(calls.iter().map(|(at, call)| (*at, &call.id)));
        let results = content.iter().filter_map(|part| match part {
            UserContent::ToolResult(result) => Some(result),
            _ => None,
        });
        let results = results.map(|result| {
            let text = serde_json::to_string(&result.content).unwrap_or_default();
            (result.name.as_str().to_owned(), text.contains("seen"))
        });
        let exits = facts
            .into_iter()
            .map(|facts| facts.and_then(|facts| facts.get::<ExitStatus>().ok().flatten()));
        Some((results.collect::<Vec<_>>(), exits.collect::<Vec<_>>()))
    });
    // `look` keeps what it said and published; `peek` is cut short.
    let calls = vec![("peek".to_owned(), false), ("look".to_owned(), true)];
    let expected = (calls, vec![None, Some(ExitStatus::Exited(7))]);
    assert_eq!(answered, Some(expected), "{said}");
}

/// Replaces each `look` call with a successor of its own, as a reviewer
/// may: its request, parent, turn and agent, but not its place.
fn replace_looks(
    calls: Query<
        (Entity, &ToolRequest, &Effect, &CallOf, &ForAgent),
        (ReadyToStart, Without<SupersededBy>, Without<Supersedes>),
    >,
    chained: Res<Chained>,
    mut commands: Commands,
) {
    for (call, request, effect, &CallOf(turn), &ForAgent(agent)) in &calls {
        if request.call.function.name.as_str() == "look" {
            let parent = effect.parent;
            let successor = || {
                let effect = Effect::with_parent_id(parent);
                (request.clone(), effect, CallOf(turn), ForAgent(agent))
            };
            let next = commands.spawn(successor()).id();
            if chained.0 {
                // Linked from its end: the second successor first.
                let last = commands.spawn(successor()).id();
                commands.entity(next).insert(SupersededBy(last));
            }
            commands.entity(next).add_related::<SupersededBy>(&[call]);
        }
    }
}

/// Whether [`replace_looks`] makes a chain of two successors.
#[derive(Resource)]
struct Chained(bool);

#[test]
fn a_successor_a_plugin_made_keeps_its_result_across_a_crash() {
    successor_keeps_its_result_across_a_crash(false);
}

#[test]
fn the_last_of_a_chain_of_successors_keeps_its_result_across_a_crash() {
    successor_keeps_its_result_across_a_crash(true);
}

fn successor_keeps_its_result_across_a_crash(chained: bool) {
    let store = MemoryStore::default();
    let call = |id: &str, tool: &str| MockStreamEvent::tool_call(id, tool, serde_json::json!({}));
    let model = Model::from_stream_turns([vec![
        call("l1", "look"),
        call("p1", "peek"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |app| {
        app.add_tool(Peek)
            .insert_resource(Chained(chained))
            .add_systems(AgentPass, replace_looks.in_set(Stage::Gate));
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    // The successor settled, and the session saved its result, while
    // `peek` still runs.
    let saved = store.clone();
    let settled = move |_: &World| {
        let session = rig_memory::Session::read(&saved);
        let agents = session.map(|session| session.agents).unwrap_or_default();
        let asides = agents.iter().flat_map(|agent| agent.conversation.asides());
        let mut states = asides.map(|(_, aside)| aside.value.get("state").cloned());
        states.any(|state| state == Some(Value::from("settled")))
    };
    let kept = run_until(&mut app, settled);
    // A crash: nothing more is written.
    drop(app);
    let (app, said, store) = restart_after(store, |app| {
        app.add_tool(Peek);
    });
    // `look` did not run again: its successor's result was kept.
    let gated = &app.world().resource::<Gated>().0;
    assert!(!gated.iter().any(|(tool, _)| tool == "look"), "{gated:?}");
    assert!(kept && said.contains("seen"), "{said}");
    assert_eq!(saved_exit(&store, "l1"), Some(ExitStatus::Exited(7)));
}

/// Changes the one file its call names, and never answers.
struct Edit;

impl Tool for Edit {
    const NAME: &'static str = "edit";
    type Args = serde_json::Value;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Edits.".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object" })
    }

    fn footprint(&self, args: &serde_json::Value) -> Touches {
        let path = args.get("path").and_then(Value::as_str).unwrap_or("/work");
        Touches::Writes(Scope::Paths(vec![path.into()]))
    }

    async fn call(
        &self,
        _: &mut ToolContext,
        _: serde_json::Value,
    ) -> Result<String, ToolExecutionError> {
        std::future::pending::<()>().await;
        Ok(String::new())
    }
}

#[test]
fn each_write_sharing_an_id_that_a_crash_cut_short_is_answered_as_interrupted() {
    let store = MemoryStore::default();
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let edit = |path: &str| ("edit", serde_json::json!({ "path": path }));
    let mut app = tools_app(&store, &model, |app| {
        let asked = [edit("/work/a.rs"), edit("/work/b.rs")];
        app.add_tool(Edit)
            .add_systems(AgentPass, answer_twice(asked).in_set(Stage::Gate));
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    // Both started, each marked so first, and neither finished.
    let editing = |world: &World| {
        let started = world.iter_entities().filter(|it| it.contains::<Started>());
        started.filter(|it| it.contains::<ToolRequest>()).count() == 2
    };
    assert!(run_until(&mut app, editing));
    // A crash: nothing more is written.
    drop(app);
    let (_, said, _) = restart_after(store, |app| {
        app.add_tool(Edit);
    });
    assert_eq!(said.matches(&interrupted()).count(), 2, "{said}");
    assert!(!said.contains("Not run"), "{said}");
}

#[test]
fn a_shared_writer_waits_for_every_turn_even_through_detached_replacements() {
    use crate::stage::{Admitted, Waiting};
    use rig_core::effect::EffectId;

    let mut world = World::new();
    let name = ToolName::new("touch");
    assert!(name.is_ok());
    let Ok(name) = name else { return };
    let request = |id: &str| ToolRequest {
        call: ToolCall::from_wire(id, ToolFunction::new(name.clone(), serde_json::json!({}))),
    };
    let mut reply = |id| {
        let agent = world.spawn(Agent::new()).id();
        let reply = EffectId::from_raw(id);
        let state = Turn {
            reply: Some(reply),
            ..Turn::default()
        };
        let turn = world.spawn((TurnOf(agent), state)).id();
        (reply, turn, agent)
    };
    let first = reply(1);
    let second = reply(2);
    let mut slot = |(reply, turn, agent), index, id| {
        let at = CallRef {
            reply: MessageId::default(),
            index,
        };
        world
            .spawn((
                request(id).in_reply(at, reply, turn, agent),
                Admitted,
                Footprint::default(),
            ))
            .id()
    };
    let blocker = slot(first, 0, "blocker");
    let original = slot(first, 1, "original");
    let writer = slot(second, 0, "writer");
    let mut next = writer;
    for _ in 0..3 {
        next = world.spawn((request("retry"), SupersededBy(next))).id();
    }
    world.entity_mut(original).insert(SupersededBy(next));

    let mut gate = Schedule::default();
    gate.add_systems(crate::turn::wait_in_order);
    for _ in 0..2 {
        gate.run(&mut world);
        assert!(world.get::<Waiting>(writer).is_some());
    }
    world.entity_mut(blocker).insert(Settled);
    gate.run(&mut world);
    assert!(world.get::<Waiting>(writer).is_none());
}

#[test]
fn a_writer_linked_in_gate_waits_while_an_earlier_read_is_held() {
    #[derive(Resource, Default)]
    struct ReadHolds(Option<(Entity, Entity)>);

    fn link(
        ready: Query<(Entity, &ToolRequest), ReadyToStart>,
        mut holds: ResMut<ReadHolds>,
        mut commands: Commands,
    ) {
        let find = |name: &str| {
            ready
                .iter()
                .find_map(|(id, tool)| (tool.call.function.name.as_str() == name).then_some(id))
        };
        let Some(peek) = find("peek") else { return };
        if let Some(look) = find("look") {
            holds.0 = Some((
                commands.spawn(HoldOf(look)).id(),
                commands.spawn(HoldOf(peek)).id(),
            ));
        } else if let Some(writer) = find("wait") {
            commands.entity(peek).insert(SupersededBy(writer));
        }
    }

    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("first", "look", serde_json::json!({})),
        MockStreamEvent::tool_call("second", "peek", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&MemoryStore::default(), &model, |app| {
        app.add_tool(Peek)
            .add_tool(Wait)
            .init_resource::<ReadHolds>()
            .add_systems(AgentPass, link.in_set(Stage::Gate));
    });
    let agent = first_agent(&mut app);
    assert!(agent.is_some());
    let Some(agent) = agent else { return };
    app.world_mut()
        .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    let held = |world: &World| world.resource::<ReadHolds>().0.is_some();
    assert!(run_until(&mut app, held));
    let Some((first, second)) = app.world().resource::<ReadHolds>().0 else {
        return;
    };

    // Both calls are eligible when Gate opens. The new link must block
    // the writer before Start in the same pass.
    let name = ToolName::new("wait");
    assert!(name.is_ok());
    let Ok(name) = name else { return };
    let call = ToolCall::from_wire("writer", ToolFunction::new(name, serde_json::json!({})));
    let writer = app
        .world_mut()
        .spawn((ToolRequest { call }, ForAgent(agent)))
        .id();
    app.world_mut().despawn(second);
    app.update();
    let started = |world: &World| world.get::<Started>(writer).is_some();
    assert!(app.world().get::<Supersedes>(writer).is_some());
    assert!(!started(app.world()));
    assert!(!aside_kinds(&mut app).iter().any(|kind| kind == "rig.call"));
    app.world_mut().despawn(first);
    assert!(run_until(&mut app, started));
}

#[derive(Resource)]
struct ReleasedCall(Entity);

fn two_reads(configure: impl FnOnce(&mut App)) -> App {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("first", "look", serde_json::json!({})),
        MockStreamEvent::tool_call("second", "peek", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&MemoryStore::default(), &model, |app| {
        app.add_tool(Peek).add_tool(Wait);
        configure(app);
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    let released = World::contains_resource::<ReleasedCall>;
    assert!(run_until(&mut app, released));
    app
}

#[test]
fn an_unlinked_call_reaches_gate_before_it_starts() {
    use crate::stage::{Admitted, GateSystems};

    fn combine(calls: Query<(Entity, &ToolRequest), Added<Admitted>>, mut commands: Commands) {
        let find = |name: &str| {
            calls
                .iter()
                .find(|(_, tool)| tool.call.function.name == name)
        };
        if let (Some((look, _)), Some((peek, _))) = (find("look"), find("peek")) {
            commands.entity(peek).insert(SupersededBy(look));
        }
    }

    // Unlike releasing a hold after approval, this exposes a call Gate never saw.
    fn unlink(links: Query<Entity, With<SupersededBy>>, mut commands: Commands) {
        for entity in &links {
            commands.entity(entity).remove::<SupersededBy>();
            commands.insert_resource(ReleasedCall(entity));
        }
    }

    let mut app = two_reads(|app| {
        app.add_systems(AgentPass, combine.in_set(PrepareSystems::Edit))
            .add_systems(AgentPass, unlink.in_set(GateSystems::After));
    });
    let peek = app.world().resource::<ReleasedCall>().0;
    let started = |world: &World| world.get::<Started>(peek).is_some();
    assert!(run_until(&mut app, started));
    let gated = &app.world().resource::<Gated>().0;
    assert!(gated.iter().any(|(name, _)| name == "peek"), "{gated:?}");
}

#[test]
fn a_plugin_releasing_its_wait_cannot_overtake_an_earlier_read() {
    use crate::stage::{Admitted, GateSystems, Waiting};

    #[derive(Resource)]
    struct ReadHold(Entity);

    fn replace(
        reads: Query<(Entity, &ToolRequest, &ForAgent), (ReadyToStart, Added<Admitted>)>,
        mut commands: Commands,
    ) {
        for (entity, request, &ForAgent(agent)) in &reads {
            if request.call.function.name.as_str() == "look" {
                let hold = commands.spawn(HoldOf(entity)).id();
                commands.insert_resource(ReadHold(hold));
            } else if let Ok(name) = ToolName::new("wait") {
                let mut writer = request.clone();
                writer.call.function.name = name;
                commands
                    .spawn((writer, ForAgent(agent), Waiting))
                    .add_related::<SupersededBy>(&[entity]);
            }
        }
    }

    // A later pass admits the writer. The link stays; only the plugin's wait goes.
    fn release(
        writers: Query<Entity, (Added<Admitted>, With<Supersedes>, With<Waiting>)>,
        mut commands: Commands,
    ) {
        for writer in &writers {
            commands.insert_resource(ReleasedCall(writer));
            commands.entity(writer).remove::<Waiting>();
        }
    }

    let mut app = two_reads(|app| {
        app.add_systems(AgentPass, replace.in_set(Stage::Gate))
            .add_systems(AgentPass, release.in_set(GateSystems::After));
    });
    let writer = app.world().resource::<ReleasedCall>().0;
    let hold = app.world().resource::<ReadHold>().0;
    let started = |world: &World| world.get::<Started>(writer).is_some();
    assert!(!started(app.world()));
    app.world_mut().despawn(hold);
    assert!(run_until(&mut app, started));
}

#[test]
fn releasing_a_plugin_wait_after_gate_is_not_an_approval() {
    use crate::stage::{Admitted, GateSystems, Waiting};

    fn hide(calls: Query<(Entity, &ToolRequest), Added<Admitted>>, mut commands: Commands) {
        for (entity, request) in &calls {
            if request.call.function.name.as_str() == "peek" {
                commands.entity(entity).insert(Waiting);
            }
        }
    }

    fn release(hidden: Query<Entity, With<Waiting>>, mut commands: Commands) {
        for entity in &hidden {
            commands.entity(entity).remove::<Waiting>();
            commands.insert_resource(ReleasedCall(entity));
        }
    }

    let mut app = two_reads(|app| {
        app.add_systems(AgentPass, hide.in_set(PrepareSystems::Edit))
            .add_systems(AgentPass, release.in_set(GateSystems::After));
    });
    let peek = app.world().resource::<ReleasedCall>().0;
    let started = |world: &World| world.get::<Started>(peek).is_some();
    assert!(run_until(&mut app, started));
    let gated = &app.world().resource::<Gated>().0;
    assert!(gated.iter().any(|(name, _)| name == "peek"), "{gated:?}");
}

#[test]
fn a_failed_turn_retires_its_detached_writer_before_ending() {
    use crate::stage::Admitted;
    use crate::tools::UnavailableCalls;

    #[derive(Resource)]
    struct Writer(Entity);

    fn replace(
        calls: Query<(Entity, &ToolRequest, &ForAgent), (Added<Admitted>, With<CallOf>)>,
        mut commands: Commands,
    ) {
        for (entity, request, &ForAgent(agent)) in &calls {
            if request.call.function.name.as_str() == "look"
                && let Ok(name) = ToolName::new("wait")
            {
                let mut writer = request.clone();
                writer.call.function.name = name;
                let id = commands.spawn((writer, ForAgent(agent))).id();
                commands.entity(entity).insert(SupersededBy(id));
                commands.insert_resource(Writer(id));
            }
        }
    }

    // The missing tool fails the turn before the replacement is admitted.
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("first", "missing", serde_json::json!({})),
        MockStreamEvent::tool_call("second", "look", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&MemoryStore::default(), &model, |app| {
        app.add_tool(Wait)
            .insert_resource(UnavailableCalls(std::num::NonZeroU32::MIN))
            .add_systems(AgentPass, replace.in_set(PrepareSystems::Edit));
    });
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    assert!(run_until(&mut app, |world| matches!(
        world.resource::<Ended>().0.as_slice(),
        [TurnOutcome::Failed(_)]
    )));
    let writer = app.world().resource::<Writer>().0;
    assert!(app.world().get::<Started>(writer).is_none());
    assert!(app.world().get::<Settled>(writer).is_some());
}

/// Restarts from just the log visible to the writer when it was invoked.
fn check_writer_restart(asked: &[(&str, &str)], resume: bool, configure: impl FnOnce(&mut App)) {
    use crate::stage::Admitted;
    use crate::tools::{InReply, ToolCalled, ToolOptions};

    let mut events: Vec<_> = asked
        .iter()
        .map(|&(id, name)| MockStreamEvent::tool_call(id, name, serde_json::json!({})))
        .collect();
    events.push(MockStreamEvent::final_response_with_default_usage());
    let model = Model::from_stream_turns([events]);
    let cut = MemoryStore::default();
    let snapshot = cut.clone();
    let write = move |called: On<ToolCalled<Value>>, store: Res<SessionStore>| {
        assert_eq!(called.tool_call.id, CallId::from_wire("writer"));
        let id = &called.agent_id.0;
        let log = store.0.read_log(id);
        assert!(log.is_ok_and(|bytes| snapshot.append_log(id, 0, &bytes).is_ok()));
    };
    let mut live = tools_app(&MemoryStore::default(), &model, |app| {
        let options = ToolOptions {
            footprint: Some(Touches::Writes(Scope::Anything)),
        };
        app.add_tool(Peek)
            .add_open_tool("wait", "Write and wait.", options, write);
        configure(app);
    });
    if let Some(agent) = first_agent(&mut live) {
        live.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    }
    let invoked = |_: &World| cut.logs().is_ok_and(|logs| !logs.is_empty());
    assert!(run_until(&mut live, invoked));
    drop(live);

    #[derive(Resource, Default)]
    struct Resumed(Vec<(CallRef, CallId)>);

    let note = |calls: Query<(&InReply, &ToolRequest, Option<&Interrupted>), Added<Admitted>>,
                mut resumed: ResMut<Resumed>| {
        for (at, request, interrupted) in &calls {
            assert!(matches!(interrupted, Some(Interrupted::Started)));
            resumed.0.push((at.at(), request.call.id.clone()));
        }
    };
    let session = rig_memory::Session::read(&cut).ok();
    let marked: Vec<_> = session
        .iter()
        .flat_map(|s| &s.agents)
        .flat_map(|agent| super::marks(&agent.conversation))
        .filter_map(|(_, mark)| match mark {
            super::CallMark::Started { at: Some(at), call } => Some((at, call)),
            _ => None,
        })
        .collect();
    let (mut app, said, _) = restart_after(cut, |app| {
        app.add_tool(Peek)
            .init_resource::<Resumed>()
            .add_systems(AgentPass, note.in_set(Stage::Prepare));
        if resume {
            app.add_systems(AgentPass, carry_on.in_set(Stage::Gate));
        }
    });
    assert!(app.world().resource::<Gated>().0.is_empty());
    let ended = app.world().resource::<Ended>().0.as_slice();
    assert!(matches!(
        (resume, ended),
        (true, [TurnOutcome::Answered(_)]) | (false, [TurnOutcome::Stopped(_)])
    ));
    let mut resumed = app.world_mut().resource_mut::<Resumed>();
    resumed.0.sort_by_key(|(at, _)| *at);
    assert_eq!(resumed.0, marked);
    assert_eq!(marked.len(), asked.len());
    for (index, ((at, id), &(expected, _))) in marked.iter().zip(asked).enumerate() {
        assert_eq!(usize::try_from(at.index).ok(), Some(index));
        assert_eq!(id, &CallId::from_wire(expected));
    }
    assert_eq!(said.matches(&interrupted()).count(), asked.len(), "{said}");
}

#[test]
fn one_writer_replacing_two_reads_marks_both_original_calls_before_dispatch() {
    fn replace(
        calls: Query<(Entity, &CallOf, &ForAgent), (ReadyToStart, With<ToolRequest>)>,
        mut commands: Commands,
    ) {
        let mut calls = calls.iter();
        let (Some((a, &CallOf(turn), &ForAgent(agent))), Some((b, ..))) =
            (calls.next(), calls.next())
        else {
            return;
        };
        let Ok(name) = ToolName::new("wait") else {
            return;
        };
        let call = ToolCall::from_wire("writer", ToolFunction::new(name, serde_json::json!({})));
        commands
            .spawn((ToolRequest { call }, CallOf(turn), ForAgent(agent)))
            .add_related::<SupersededBy>(&[a, b]);
    }
    for resume in [false, true] {
        check_writer_restart(&[("first", "look"), ("second", "peek")], resume, |app| {
            app.add_systems(AgentPass, replace.in_set(Stage::Gate));
        });
    }
}

#[test]
fn a_writer_renamed_in_prepare_marks_the_original_call_before_dispatch() {
    fn rename(mut calls: Query<&mut ToolRequest, Added<crate::stage::Admitted>>) {
        for mut request in &mut calls {
            request.call.id = CallId::from_wire("writer");
        }
    }
    check_writer_restart(&[("original", "wait")], false, |app| {
        app.add_systems(AgentPass, rename.in_set(PrepareSystems::Edit));
    });
}

/// Keeps every message a turn did not send in the inbox.
fn keep_unsent(unsent: Query<Entity, Added<Unsent>>, mut commands: Commands) {
    for message in &unsent {
        commands.entity(message).remove::<Unsent>();
    }
}

/// A session that exited with "also the docs" in its agent's inbox: while
/// a gate held the agent's `touch` call, so the exit stopped that turn, or,
/// `stopped`, after the user stopped it and a plugin kept the message.
fn pending_at_exit(stopped: bool) -> MemoryStore {
    let store = MemoryStore::default();
    let call = |id: &str, tool: &str| MockStreamEvent::tool_call(id, tool, serde_json::json!({}));
    let model = Model::from_stream_turns([vec![
        call("t1", "touch"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let mut app = tools_app(&store, &model, |app| {
        app.add_systems(AgentPass, (hold_touches, keep_unsent).in_set(Stage::Gate));
    });
    let Some(agent) = first_agent(&mut app) else {
        return store;
    };
    let world = app.world_mut();
    world.trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    let held = |world: &World| !world.resource::<Gated>().0.is_empty();
    assert!(run_until(&mut app, held));
    let steer = Incoming::new("also the docs", DeliveryMode::Steer);
    let message = app.world_mut().spawn((steer, ForAgent(agent))).id();
    assert!(run_until(&mut app, |world| {
        world.get::<Started>(message).is_some()
    }));
    if stopped {
        app.world_mut().trigger(StopTurn::new(agent));
        app.update();
    }
    app.world_mut().write_message(AppExit::Success);
    app.update();
    store
}

/// The kinds of the asides of the first agent's conversation.
fn aside_kinds(app: &mut App) -> Vec<String> {
    let agent = first_agent(app);
    let conversation = agent.and_then(|agent| app.world().get::<Conversation>(agent));
    let asides = conversation.into_iter().flat_map(|it| it.asides());
    asides.map(|(_, aside)| aside.kind.clone()).collect()
}

/// The text each [`Recalled`] handed back.
#[derive(Resource, Default)]
struct RecalledTexts(Vec<String>);

#[test]
fn a_message_kept_in_the_inbox_at_exit_comes_back_to_the_user_after_a_restart() {
    for stopped in [false, true] {
        let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
        let mut app = recalling_app(&pending_at_exit(stopped), &model);
        let recalled = |world: &World| !world.resource::<RecalledTexts>().0.is_empty();
        assert!(run_until(&mut app, recalled));
        assert_eq!(app.world().resource::<RecalledTexts>().0, ["also the docs"]);
        assert!(!said(&mut app).contains("also the docs"));
        assert!(!aside_kinds(&mut app).iter().any(|kind| kind == "rig.inbox"));
        assert_eq!(model.request_count(), 0);
    }
}

/// [`tools_app`] on `store`, noting each [`Recalled`] text.
fn recalling_app(store: &MemoryStore, model: &Model<MockScript, MockRuntime>) -> App {
    tools_app(store, model, |app| {
        app.init_resource::<RecalledTexts>().add_systems(
            Last,
            |mut read: MessageReader<Recalled>, mut texts: ResMut<RecalledTexts>| {
                texts.0.extend(read.read().map(|it| it.text.clone()));
            },
        );
    })
}

#[test]
fn a_message_waiting_for_a_model_call_a_crash_cut_comes_back_to_the_user() {
    let store = MemoryStore::default();
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let mut app = tools_app(&store, &model, |_| {});
    let Some(agent) = first_agent(&mut app) else {
        return;
    };
    let world = app.world_mut();
    if let Some(mut connection) = world.get_mut::<Connection>(agent) {
        connection.handler = Handler(ErasedHandler::new(Halfway));
    }
    world.trigger(Deliver::new(agent, "explain", DeliveryMode::Steer));
    let streamed = |world: &World| {
        let mut partials = world.iter_entities().filter_map(|it| it.get::<Partial>());
        partials.any(|partial| !partial.text.is_empty())
    };
    assert!(run_until(&mut app, streamed));
    let steer = Incoming::new("also the docs", DeliveryMode::Steer);
    let message = app.world_mut().spawn((steer, ForAgent(agent))).id();
    assert!(run_until(&mut app, |world| {
        world.get::<Started>(message).is_some()
    }));
    // A crash: nothing more is written.
    drop(app);
    let mut app = recalling_app(&store, &model);
    let recalled = |world: &World| !world.resource::<RecalledTexts>().0.is_empty();
    assert!(run_until(&mut app, recalled));
    assert_eq!(app.world().resource::<RecalledTexts>().0, ["also the docs"]);
    assert!(!said(&mut app).contains("also the docs"));
    assert_eq!(model.request_count(), 0);
}

#[test]
fn a_message_sent_as_the_exit_stops_a_turn_is_kept_for_the_restart() {
    // A report its stopped turn sends, as a subagent's is.
    let report = |settled: On<Add<Settled>>,
                  turns: Query<&ForAgent, With<TurnOutcome>>,
                  mut commands: Commands| {
        if let Ok(&ForAgent(agent)) = turns.get(settled.entity) {
            let report = Incoming::new("the report", DeliveryMode::Inform);
            commands.spawn((report, ForAgent(agent)));
        }
    };
    let store = held_at_exit_with(|app| {
        app.add_observer(report);
    });
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let mut app = recalling_app(&store, &model);
    let recalled = |world: &World| !world.resource::<RecalledTexts>().0.is_empty();
    assert!(run_until(&mut app, recalled));
    assert_eq!(app.world().resource::<RecalledTexts>().0, ["the report"]);
}

/// A plugin's label on a message.
#[derive(
    Component, Reflect, Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize,
)]
#[reflect(opaque, Component, Saved, Default, Clone, Serialize, Deserialize)]
struct Labelled {
    id: u32,
    label: String,
}

/// A session whose agent `main` has said one thing and holds `saved` under
/// the key `key`.
fn session_holding(key: &str, saved: Value) -> MemoryStore {
    let store = MemoryStore::default();
    let opened = rig_memory::Writer::open(std::sync::Arc::new(store.clone()));
    let Ok((writer, _)) = opened else {
        return store;
    };
    writer.start();
    let mut conversation = rig_core::conversation::Conversation::new();
    conversation.push(Message::user("hello"));
    writer.save("main", &mut conversation);
    writer.save_value("main", key, Some(saved), true);
    assert!(writer.flush().is_ok());
    store
}

/// A saved value that no longer reads as its type is skipped with a
/// notice, and its next save replaces it.
#[test]
fn a_saved_value_that_no_longer_reads_is_skipped_and_replaced_at_the_next_save() {
    let path = Labelled::type_path();
    let store = session_holding(path, serde_json::json!("seven"));
    let mut app = app(&store);
    let agent = first_agent(&mut app);
    assert!(agent.is_some_and(|agent| app.world().get::<Labelled>(agent).is_none()));
    let notices = app.world().resource::<Messages<Notice>>();
    let mut cursor = notices.get_cursor();
    let texts: Vec<_> = cursor.read(notices).map(|notice| &notice.text).collect();
    let skipped = texts.iter().filter(|text| {
        text.starts_with(&format!("Skipped saved component `{path}`"))
            && text.ends_with("its next save replaces it.")
    });
    assert_eq!(skipped.count(), 1, "{texts:?}");

    let changed = Labelled {
        id: 1,
        label: "new".to_owned(),
    };
    if let Some(agent) = agent {
        app.world_mut().entity_mut(agent).insert(changed.clone());
    }
    app.update();
    let session = rig_memory::Session::read(&store).unwrap_or_default();
    let now = session
        .agent("main")
        .and_then(|main| main.saved.get(path).cloned());
    assert_eq!(now, serde_json::to_value(&changed).ok());
}

/// A saved value of a type no plugin of this build saves, such as one of a
/// plugin turned off, is no notice: it stays in the session, for a build
/// that saves it again.
#[test]
fn a_saved_value_no_plugin_saves_is_kept_without_a_notice() {
    let key = "gone_plugin::Shown";
    let store = session_holding(key, serde_json::json!("seven"));
    let mut app = app(&store);
    let notices = app.world().resource::<Messages<Notice>>();
    let mut cursor = notices.get_cursor();
    let texts: Vec<_> = cursor.read(notices).map(|notice| &notice.text).collect();
    assert!(texts.iter().all(|text| !text.contains(key)), "{texts:?}");
    if let Some(agent) = first_agent(&mut app) {
        app.world_mut()
            .entity_mut(agent)
            .insert(Labelled::default());
    }
    app.update();
    let session = rig_memory::Session::read(&store).unwrap_or_default();
    let kept = session
        .agent("main")
        .and_then(|main| main.saved.get(key).cloned());
    assert_eq!(kept, Some(serde_json::json!("seven")));
}

/// The goal of a plugin, saved under its stable key.
#[derive(Resource, Reflect, Clone, Debug, Default, PartialEq)]
#[reflect(Resource, Saved, Default)]
struct Goal(String);

/// The same goal after its type was renamed.
#[derive(Resource, Reflect, Clone, Debug, Default, PartialEq)]
#[reflect(Resource, Saved, Default)]
struct RenamedGoal(String);

/// A value saved under a stable key is logged under it, read by a library
/// program by it, and restored into a type renamed since.
#[test]
fn a_value_saved_under_its_key_survives_a_rename_of_its_type() {
    let store = MemoryStore::default();
    let keyed = |app: &mut App, path: &str| {
        let mut keys = app.world_mut().resource_mut::<crate::restore::SavedKeys>();
        assert!(keys.add(path, "goals.goal").is_ok());
        assert_eq!(
            (keys.path("goals.goal"), keys.key(path)),
            (Some(path), Some("goals.goal"))
        );
    };
    let mut first = App::new();
    first
        .set_error_handler(bevy_ecs::error::warn)
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .insert_resource(SessionStore::new(store.clone()));
    keyed(&mut first, Goal::type_path());
    first.finish();
    first.update();
    first
        .world_mut()
        .insert_resource(Goal("ship it".to_owned()));
    if let Some(agent) = first_agent(&mut first) {
        say(&mut first, agent, Message::user("hello"));
    }
    first.update();
    drop(first);
    let session = rig_memory::Session::read(&store).unwrap_or_default();
    let goal = session.value::<String>("goals.goal");
    assert_eq!(goal.and_then(Result::ok).as_deref(), Some("ship it"));

    let mut second = App::new();
    second
        .set_error_handler(bevy_ecs::error::warn)
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .insert_resource(SessionStore::new(store.clone()));
    keyed(&mut second, RenamedGoal::type_path());
    second.finish();
    second.update();
    let goal = second.world().get_resource::<RenamedGoal>().cloned();
    assert_eq!(goal, Some(RenamedGoal("ship it".to_owned())));
}

/// What the model reads of a call that may change something and was
/// running when the session stopped.
fn interrupted() -> String {
    let restarted = StopCause::Restarted;
    format!("Stopped: {restarted}. It may have partly run; check before running it again.")
}

#[test]
fn a_removed_saved_resource_stays_removed_after_a_restart() {
    let store = MemoryStore::default();
    let mut first = app(&store);
    let agent = first_agent(&mut first);
    assert!(agent.is_some());
    let Some(agent) = agent else { return };
    say(&mut first, agent, Message::user("hello"));
    first.world_mut().insert_resource(Compactions(3));
    first.update();
    first.world_mut().remove_resource::<Compactions>();
    first.update();
    drop(first);

    let second = app(&store);
    let compactions = second.world().get_resource::<Compactions>();
    assert_eq!(compactions.map(|count| count.0), None);
}

/// Once the session can no longer be saved, a plugin's own effect whose
/// footprint may change something is answered without starting; one that
/// says nothing of what it touches, such as a question for the user, still
/// starts.
#[test]
fn no_changing_plugin_effect_starts_once_the_session_cannot_be_saved() {
    let mut app = app(&Full);
    let agent = first_agent(&mut app);
    assert!(agent.is_some());
    let Some(agent) = agent else { return };
    say(&mut app, agent, Message::user("hello"));
    app.update();
    assert!(app.world().resource::<SessionLog>().failure().is_some());
    let open = || EffectRequest {
        kind: EffectKind::Custom {
            kind: Arc::from("apply"),
            payload: Value::Null,
        },
        handler: None,
    };
    let world = app.world_mut();
    let changing = world
        .spawn((open(), Footprint::default(), ForAgent(agent)))
        .id();
    let asking = world.spawn((open(), ForAgent(agent))).id();
    let reads = Footprint(Touches::Reads(Scope::Anything));
    let reading = world.spawn((open(), reads, ForAgent(agent))).id();
    app.update();
    let world = app.world();
    let refused = world.get::<Outcome>(changing).and_then(|outcome| {
        let report = outcome.0.as_ref().err()?;
        Some(report.message.clone())
    });
    assert!(world.get::<Started>(changing).is_none());
    assert!(
        refused.is_some_and(|why| why.starts_with("Not run: the session can no longer be saved")),
    );
    assert!(world.get::<Started>(asking).is_some());
    assert!(world.get::<Started>(reading).is_some());
}

#[test]
fn a_saved_resource_removed_after_a_restart_stays_removed_after_the_next() {
    let store = MemoryStore::default();
    let mut first = app(&store);
    let agent = first_agent(&mut first);
    assert!(agent.is_some());
    let Some(agent) = agent else { return };
    say(&mut first, agent, Message::user("hello"));
    first.world_mut().insert_resource(Compactions(3));
    first.update();
    drop(first);

    let mut second = app(&store);
    let restored = second.world().get_resource::<Compactions>();
    assert_eq!(restored.map(|count| count.0), Some(3));
    second.world_mut().remove_resource::<Compactions>();
    second.update();
    drop(second);

    let third = app(&store);
    let compactions = third.world().get_resource::<Compactions>();
    assert_eq!(compactions.map(|count| count.0), None);
}
