mod background;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use bevy_app::prelude::*;
use bevy_ecs::message::Messages;
use bevy_ecs::prelude::*;
use rig_core::Model;
use rig_core::completion::message::Origin;
use rig_core::completion::{CompletionRequest, CompletionResponse, Message, Usage};
use rig_core::conversation::Author;
use rig_core::effect::{Answered, Decider, EffectKind, EffectRecord};
use rig_core::message::{AssistantContent, ToolResultContent, UserContent};
use rig_core::streaming::{Part, PartKind, StreamEvent};
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_core::tool::ToolResult;

use super::{
    Detached, Fed, ModelRequest, StreamDelta, TurnCall, feed, stream_partials, write_unstreamed,
};
use crate::AgentPlugin;
use crate::agent::{ActiveTurn, CallOf, Conversation, StopTurn, TurnFailure, TurnOutcome};
use crate::inbox::{Deliver, DeliveryMode, Incoming};
use crate::nudge::Foreground;
use crate::spawn::spawn_root;
use crate::stage::{
    Admitted, AgentPass, Decision, Effect, EffectRecorded, ForAgent, HoldOf, IfStopped, Outcome,
    ReadyToStart, Resolution, Settled, Stage, Started, SupersededBy, Supersedes, ToolCalls,
};
use crate::tasks::Wake;
use crate::test_support::{
    Ended, assert_sent_in_order, log_ended, model_connection, need, run_until_wake,
};
use crate::tools::{AppToolsExt, InReply, ResultFilter, ToolCalled, ToolOptions, ToolRequest};

/// A world the kernel's delta writers run in.
fn world() -> World {
    let mut world = World::new();
    world.init_resource::<Messages<StreamDelta>>();
    world
}

/// A model call's request.
fn call() -> ModelRequest {
    ModelRequest::new(CompletionRequest::new(Message::user("hi")))
}

/// What a pass does with deltas: what streamed is read in Arrive, and
/// what did not stream is written in Commit.
fn pass(world: &mut World) {
    assert!(world.run_system_cached(stream_partials).is_ok());
    assert!(world.run_system_cached(write_unstreamed).is_ok());
}

/// A reply of `text`, as its outcome.
fn replied(text: &str) -> Resolution {
    let choice = vec![AssistantContent::text(text)];
    let origin = Origin::new("test.api", "test", "model");
    let reply = CompletionResponse::new(choice, Usage::default(), origin, serde_json::Value::Null);
    Resolution(Ok(Answered::Completion(Arc::new(reply))))
}

fn stream_events(world: &World) -> Vec<StreamEvent> {
    let deltas = world.resource::<Messages<StreamDelta>>();
    deltas
        .get_cursor()
        .read(deltas)
        .map(|delta| delta.event.clone())
        .collect()
}

/// Runs [`pass`] `passes` times; the text each call's deltas carried.
fn texts(world: &mut World, passes: usize) -> Vec<(Entity, String)> {
    for _ in 0..passes {
        pass(world);
    }
    let deltas = world.resource::<Messages<StreamDelta>>();
    deltas
        .get_cursor()
        .read(deltas)
        .filter_map(|delta| match &delta.event {
            StreamEvent::Text { text, .. } => Some((delta.effect, text.clone())),
            _ => None,
        })
        .collect()
}

fn text_event(text: &str) -> Fed {
    let text = StreamEvent::Text {
        part: Part::new(0),
        text: text.to_owned(),
    };
    Fed::Item(web_time::SystemTime::now(), Some(text))
}

#[test]
fn a_reply_that_did_not_stream_comes_as_deltas_once() {
    let mut world = world();
    let answered = world
        .spawn((call(), Outcome::answered(replied("in place"))))
        .id();
    // A stream that ended with no event.
    let (sender, fed) = feed();
    let ended = world
        .spawn((call(), fed, Outcome::answered(replied("ended"))))
        .id();
    assert!(
        sender
            .try_send(Fed::Item(web_time::SystemTime::now(), None))
            .is_ok()
    );
    let mut texts = texts(&mut world, 3);
    // Calls are read in no set order.
    texts.sort_by(|left, right| left.1.cmp(&right.1));
    assert_eq!(
        texts,
        [
            (ended, "ended".to_owned()),
            (answered, "in place".to_owned())
        ]
    );
}

#[test]
fn a_reply_that_streamed_any_text_gets_no_copy() {
    let mut world = world();
    // Part of a reply came, then the call was answered otherwise.
    let (sender, fed) = feed();
    let call = world.spawn((call(), fed)).id();
    assert!(sender.try_send(text_event("Hel")).is_ok());
    pass(&mut world);
    world
        .entity_mut(call)
        .insert(Outcome::answered(replied("Hello")));
    assert!(sender.try_send(text_event("lo")).is_ok());
    let texts = texts(&mut world, 2);
    assert_eq!(texts, [(call, "Hel".to_owned()), (call, "lo".to_owned())]);
}

#[test]
fn a_superseded_reply_writes_no_deltas() {
    let mut world = world();
    let successor = world.spawn(call()).id();
    world.spawn((
        call(),
        Outcome::answered(replied("replaced")),
        SupersededBy(successor),
    ));
    assert_eq!(texts(&mut world, 2), []);
}

#[test]
fn each_part_of_a_reply_that_did_not_stream_starts_grows_and_ends() {
    let mut world = world();
    let choice = vec![
        AssistantContent::reasoning("hm"),
        AssistantContent::text(""),
    ];
    let origin = Origin::new("test.api", "test", "model");
    let reply = CompletionResponse::new(choice, Usage::default(), origin, serde_json::Value::Null);
    let reply = Outcome::answered(Ok(Answered::Completion(Arc::new(reply))));
    world.spawn((call(), reply));
    pass(&mut world);
    let events = stream_events(&world);
    let (reasoning, text) = (Part::new(0), Part::new(1));
    assert_eq!(
        events,
        [
            StreamEvent::Start {
                part: reasoning,
                kind: PartKind::Reasoning,
                name: None,
            },
            StreamEvent::Reasoning {
                part: reasoning,
                text: "hm".to_owned(),
            },
            StreamEvent::End {
                part: reasoning,
                content: AssistantContent::reasoning("hm"),
            },
            // An empty text part grows by nothing.
            StreamEvent::Start {
                part: text,
                kind: PartKind::Text,
                name: None,
            },
            StreamEvent::End {
                part: text,
                content: AssistantContent::text(""),
            },
        ]
    );
}

#[test]
fn a_reply_whose_stream_had_no_text_gets_its_text_after_what_streamed() {
    let mut world = world();
    let (sender, fed) = feed();
    let call = world.spawn((call(), fed)).id();
    let reasoning = Part::new(0);
    let began = StreamEvent::Start {
        part: reasoning,
        kind: PartKind::Reasoning,
        name: None,
    };
    let thought = StreamEvent::Reasoning {
        part: reasoning,
        text: "hm".to_owned(),
    };
    for event in [began.clone(), thought.clone()] {
        let item = Fed::Item(web_time::SystemTime::now(), Some(event));
        assert!(sender.try_send(item).is_ok());
    }
    pass(&mut world);
    world
        .entity_mut(call)
        .insert(Outcome::answered(replied("hello")));
    pass(&mut world);
    pass(&mut world);
    let events = stream_events(&world);
    let text = Part::new(1);
    assert_eq!(
        events,
        [
            began,
            thought,
            StreamEvent::Start {
                part: text,
                kind: PartKind::Text,
                name: None,
            },
            StreamEvent::Text {
                part: text,
                text: "hello".to_owned(),
            },
            StreamEvent::End {
                part: text,
                content: AssistantContent::text("hello"),
            },
        ]
    );
}

#[test]
fn what_a_superseded_call_streamed_before_it_was_read_is_still_written() {
    let mut world = world();
    let successor = world.spawn(call()).id();
    let (sender, fed) = feed();
    let call = world.spawn((call(), fed, SupersededBy(successor))).id();
    assert!(sender.try_send(text_event("Hel")).is_ok());
    assert_eq!(texts(&mut world, 1), [(call, "Hel".to_owned())]);
}

/// Open tool calls that started, in start order: `(call_id, entity)`.
#[derive(Resource, Default)]
struct StartedCalls(Vec<(String, Entity)>);

fn step_tool(called: On<ToolCalled<serde_json::Value>>, mut started: ResMut<StartedCalls>) {
    started
        .0
        .push((called.tool_call.id.to_string(), called.call));
}

/// Paired `(call_id, rendered_text)` of each tool call as it settles.
#[derive(Resource, Default)]
struct SettledByCall(Vec<(String, String)>);

fn record_settled_by_call(
    settled: On<Add<Settled>>,
    calls: Query<(&ToolRequest, &Outcome)>,
    mut out: ResMut<SettledByCall>,
) {
    if let Ok((request, outcome)) = calls.get(settled.entity) {
        out.0.push((
            request.call.id.to_string(),
            outcome.tool_result().output().render(),
        ));
    }
}

/// Every `EffectRecorded` message captured in `Last`.
#[derive(Resource, Default)]
struct RecordedEffects(Vec<EffectRecord>);

fn capture_recorded(
    mut records: MessageReader<EffectRecorded>,
    mut captured: ResMut<RecordedEffects>,
) {
    captured
        .0
        .extend(records.read().map(|recorded| recorded.0.clone()));
}

/// Builds a scripted turn that calls `step` with `{}` for each id in `ids`.
fn step_turn(ids: &[&str]) -> Vec<MockStreamEvent> {
    let mut events: Vec<_> = ids
        .iter()
        .map(|id| MockStreamEvent::tool_call(*id, "step", serde_json::json!({})))
        .collect();
    events.push(MockStreamEvent::final_response_with_default_usage());
    events
}

/// Builds a scripted text-only turn.
fn text_turn(text: &str) -> Vec<MockStreamEvent> {
    vec![
        MockStreamEvent::text(text),
        MockStreamEvent::final_response_with_default_usage(),
    ]
}

/// Headless kernel harness with a scripted model and one conflicting open tool
/// (`step`).
struct TurnHarness {
    app: App,
    wakes: Receiver<()>,
    agent: Entity,
}

impl TurnHarness {
    fn new(model: &Model<MockScript, MockRuntime>) -> Option<Self> {
        let (sender, wakes) = channel();
        let mut app = App::new();
        app.add_plugins((TaskPoolPlugin::default(), AgentPlugin))
            .insert_resource(Wake::new(move || {
                sender.send(()).ok();
            }))
            .add_open_tool("step", "Run one step.", ToolOptions::default(), step_tool)
            .init_resource::<StartedCalls>()
            .init_resource::<Ended>()
            .add_observer(log_ended);
        app.finish();
        let connection = model_connection(model)?;
        let agent = spawn_root(app.world_mut(), connection).id();
        app.update();
        Some(Self { app, wakes, agent })
    }

    fn deliver(&mut self, text: &str, mode: DeliveryMode) {
        self.app
            .world_mut()
            .trigger(Deliver::new(self.agent, text, mode));
    }

    fn deliver_msg(&mut self, deliver: Deliver) {
        self.app.world_mut().trigger(deliver);
    }

    fn stop(&mut self) {
        self.app.world_mut().trigger(StopTurn::new(self.agent));
    }

    fn run_until(&mut self, done: impl Fn(&World) -> bool) {
        run_until_wake(&mut self.app, &self.wakes, done);
    }

    fn run_until_started(&mut self, count: usize) {
        self.run_until(|world| world.resource::<StartedCalls>().0.len() >= count);
    }

    fn run_until_ended(&mut self) {
        self.run_until(|world| !world.resource::<Ended>().0.is_empty());
    }

    fn start_first(&mut self, prompt: &str) {
        self.deliver(prompt, DeliveryMode::Steer);
        self.run_until_started(1);
    }

    fn start_and_stop(&mut self, prompt: &str) {
        self.start_first(prompt);
        self.stop();
        self.run_until_ended();
    }

    fn assert_settled_and_saved(&self, id: &str, expected: &str) {
        assert_eq!(self.settled_text(id), Some(expected));
        assert_eq!(
            self.saved_text(id).as_deref(),
            Some(expected),
            "{:?}",
            self.results()
        );
    }

    fn decide_unsettled(&mut self, id: &str, decider: &'static str, result: ToolResult) {
        let entity = self.unsettled_call(id);
        assert!(entity.is_some(), "expected unsettled {id}");
        if let Some(mut decision) = entity.and_then(|e| self.app.world_mut().get_mut::<Decision>(e))
        {
            decision.decide(Decider::plugin(decider), result);
        }
    }

    fn finish_started(&mut self, at: usize, output: &str) {
        let entity = self
            .app
            .world()
            .resource::<StartedCalls>()
            .0
            .get(at)
            .map(|c| c.1);
        let decision = entity.and_then(|e| self.app.world_mut().get_mut::<Decision>(e));
        assert!(decision.is_some(), "started call {at} exists");
        if let Some(mut decision) = decision {
            decision.decide(Decider::plugin("step"), ToolResult::success(output.into()));
        }
    }

    fn started_ids(&self) -> Vec<String> {
        self.app
            .world()
            .resource::<StartedCalls>()
            .0
            .iter()
            .map(|(id, _)| id.clone())
            .collect()
    }

    fn started_entity(&self, at: usize) -> Option<Entity> {
        self.app
            .world()
            .resource::<StartedCalls>()
            .0
            .get(at)
            .map(|c| c.1)
    }

    fn unsettled_call(&mut self, id: &str) -> Option<Entity> {
        self.app
            .world_mut()
            .query_filtered::<(Entity, &ToolRequest), Without<Settled>>()
            .iter(self.app.world())
            .find(|(_, req)| req.call.id.to_string() == id)
            .map(|(entity, _)| entity)
    }

    fn results(&self) -> Vec<(String, bool, String)> {
        self.app
            .world()
            .get::<Conversation>(self.agent)
            .map(|conversation| tool_results(conversation.messages()))
            .unwrap_or_default()
    }

    fn count_user_text(&self, needle: &str) -> usize {
        self.app
            .world()
            .get::<Conversation>(self.agent)
            .map(|conversation| {
                conversation
                    .messages()
                    .iter()
                    .filter(|message| {
                        matches!(
                            &***message,
                            Message::User { content }
                                if content.iter().any(|part| matches!(
                                    part,
                                    UserContent::Text(text) if text.text == needle
                                ))
                        )
                    })
                    .count()
            })
            .unwrap_or(0)
    }

    fn has_assistant_text(&self, needle: &str) -> bool {
        has_assistant_text_in(self.app.world(), self.agent, needle)
    }

    fn ended_answer_text(&self) -> Option<String> {
        self.app
            .world()
            .resource::<Ended>()
            .0
            .first()
            .and_then(|outcome| match outcome {
                TurnOutcome::Answered(Message::Assistant(reply)) => Some(
                    reply
                        .content
                        .iter()
                        .filter_map(|part| match part {
                            AssistantContent::Text(text) => Some(text.text.as_str()),
                            _ => None,
                        })
                        .collect::<String>(),
                ),
                _ => None,
            })
    }

    /// Installs `ResultFilter`, `SettledByCall`, and `RecordedEffects` for
    /// stopper-filter tests.
    fn with_stopper_filter<F>(&mut self, filter: F)
    where
        F: Fn(&Resolution) -> Option<Resolution> + Send + Sync + 'static,
    {
        self.app
            .insert_resource(ResultFilter(Arc::new(filter)))
            .init_resource::<SettledByCall>()
            .init_resource::<RecordedEffects>()
            .add_observer(record_settled_by_call)
            .add_systems(Last, capture_recorded);
    }

    fn settled_text(&self, id: &str) -> Option<&str> {
        self.app
            .world()
            .resource::<SettledByCall>()
            .0
            .iter()
            .find(|(cid, _)| cid == id)
            .map(|(_, t)| t.as_str())
    }

    fn settled_texts(&self) -> Vec<&str> {
        self.app
            .world()
            .resource::<SettledByCall>()
            .0
            .iter()
            .map(|(_, t)| t.as_str())
            .collect()
    }

    fn saved_text(&self, id: &str) -> Option<String> {
        self.results()
            .into_iter()
            .find(|(cid, _, _)| cid == id)
            .map(|(_, _, text)| text)
    }

    fn tool_record(&self, index: Option<u32>) -> Option<&EffectRecord> {
        self.app
            .world()
            .resource::<RecordedEffects>()
            .0
            .iter()
            .find(|record| {
                matches!(record.kind, EffectKind::ToolCall { .. })
                    && index.is_none_or(|want| record.call.is_some_and(|at| at.index == want))
            })
    }
}

fn has_assistant_text_in(world: &World, agent: Entity, needle: &str) -> bool {
    world.get::<Conversation>(agent).is_some_and(|conv| {
        conv.messages().iter().any(|msg| {
            matches!(
                &**msg,
                Message::Assistant(reply)
                    if reply.content.iter().any(|part| matches!(
                        part,
                        AssistantContent::Text(text) if text.text == needle
                    ))
            )
        })
    })
}

fn ok_outcome(text: impl Into<String>) -> Resolution {
    Resolution::from(ToolResult::success(text.into().into()))
}

fn assert_tool_results(request: &CompletionRequest, expected: &[(&str, bool, &str)]) {
    let expected: Vec<_> = expected
        .iter()
        .map(|&(id, err, text)| (id.to_owned(), err, text.to_owned()))
        .collect();
    assert_eq!(tool_results_in(request), expected);
}

fn prefix_filter(prefix: &'static str) -> impl Fn(&Resolution) -> Option<Resolution> + Send + Sync {
    move |outcome: &Resolution| {
        Some(ok_outcome(format!(
            "{prefix}{}",
            outcome.tool_result().output().render()
        )))
    }
}

fn counting_filter(
    evaluations: &Arc<AtomicUsize>,
) -> impl Fn(&Resolution) -> Option<Resolution> + Send + Sync + 'static {
    let counter = Arc::clone(evaluations);
    move |outcome: &Resolution| {
        let count = counter.fetch_add(1, Ordering::SeqCst) + 1;
        Some(ok_outcome(format!(
            "pass-{count}: {}",
            outcome.tool_result().output().render()
        )))
    }
}

fn reviewed_text(record: &EffectRecord) -> Option<String> {
    record
        .reviewed
        .as_ref()
        .map(|reviewed| Resolution(reviewed.clone()).tool_result().output().render())
}

/// Paired `(call_id, is_error, text)` from tool results in a model request's
/// chat history.
fn tool_results_in(request: &CompletionRequest) -> Vec<(String, bool, String)> {
    tool_results(&request.chat_history)
}

/// Paired `(call_id, is_error, text)` from tool results in `messages`.
fn tool_results(messages: &[Arc<Message>]) -> Vec<(String, bool, String)> {
    let mut results = Vec::new();
    for message in messages {
        let Message::User { content } = &**message else {
            continue;
        };
        for item in content {
            if let UserContent::ToolResult(result) = item {
                let text = result
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        ToolResultContent::Text(text) => Some(text.text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                results.push((result.call.to_string(), result.is_error, text));
            }
        }
    }
    results
}

/// User text parts in a model request's chat history, in order.
fn user_texts_in(request: &CompletionRequest) -> Vec<String> {
    let mut texts = Vec::new();
    for message in &request.chat_history {
        let Message::User { content } = &**message else {
            continue;
        };
        for item in content {
            if let UserContent::Text(text) = item {
                texts.push(text.text.clone());
            }
        }
    }
    texts
}

/// A harness whose replies wait for their calls as long as `patience` says.
fn with_patience(
    model: &Model<MockScript, MockRuntime>,
    patience: Option<Duration>,
) -> Option<TurnHarness> {
    let mut h = TurnHarness::new(model)?;
    if let Some(after) = patience {
        crate::nudge::NudgePlugin { after }.install(h.app.world_mut());
    }
    Some(h)
}

/// Whether a user message of `agent`'s conversation contains `needle`.
fn conversation_mentions(world: &World, agent: Entity, needle: &str) -> bool {
    world
        .get::<Conversation>(agent)
        .is_some_and(|conversation| {
            conversation.messages().iter().any(|message| {
                matches!(
                    &**message,
                    Message::User { content } if content.iter().any(|part| matches!(
                        part,
                        UserContent::Text(text) if text.text.contains(needle)
                    ))
                )
            })
        })
}

/// Whether the harness's agent owns background work, read both ways: as a
/// system reads it and as code holding the world does. They must agree.
#[track_caller]
fn background_agrees(h: &mut TurnHarness) -> bool {
    use bevy_ecs::system::RunSystemOnce;
    let agent = h.agent;
    let world = h.app.world_mut();
    let system = move |work: super::BackgroundWork| work.for_agent(agent);
    let as_system = world.run_system_once(system).ok();
    let as_world = super::BackgroundWork::owned_by(world, agent);
    assert_eq!(as_system, Some(as_world));
    as_world
}

#[test]
fn overdue_reply_detaches_its_call_and_the_result_wakes_the_agent_once() {
    let model = Model::from_stream_turns([
        step_turn(&["c1"]),
        text_turn("independent work"),
        text_turn("processed completion"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.start_first("start work");
    let entity = need!(h.started_entity(0));
    let id = need!(h.app.world().get::<Effect>(entity)).id();

    // Nothing below releases the tool before these assertions.
    h.run_until_ended();
    h.app.update();
    assert!(h.has_assistant_text("independent work"));
    assert_eq!(model.request_count(), 2);
    assert!(h.app.world().get::<ActiveTurn>(h.agent).is_none());
    assert_eq!(h.unsettled_call("c1"), Some(entity));
    assert!(h.app.world().get::<CallOf>(entity).is_none());
    assert!(h.app.world().get::<Detached>(entity).is_some());
    assert_eq!(need!(h.app.world().get::<ForAgent>(entity)).0, h.agent);
    assert!(background_agrees(&mut h), "it owns work in no turn");
    let requests = model.requests();
    let receipts = tool_results_in(need!(requests.get(1)));
    let (call, failed, receipt) = need!(receipts.first());
    assert_eq!((receipts.len(), call.as_str(), *failed), (1, "c1", false));
    assert!(receipt.contains(&id.to_string()), "{receipt}");
    assert!(!receipt.contains("payload"));

    h.finish_started(0, "payload");
    h.run_until(|world| world.resource::<Ended>().0.len() == 2);
    h.app.update();
    assert!(h.has_assistant_text("processed completion"));
    assert_eq!(model.request_count(), 3);
    let requests = model.requests();
    let third = need!(requests.get(2));
    assert_eq!(tool_results_in(third), receipts);
    let delivered: usize = user_texts_in(third)
        .iter()
        .map(|text| text.matches("payload").count())
        .sum();
    assert_eq!(delivered, 1);
    assert!(
        user_texts_in(third)
            .iter()
            .any(|text| text.contains(&id.to_string()))
    );
    assert_eq!(h.started_ids(), ["c1"]);
    assert!(h.app.world().get_entity(entity).is_err());
    assert!(!background_agrees(&mut h), "delivered: nothing is owed");
}

/// A handler tool that answers once released.
struct Slow(async_channel::Receiver<()>);
crate::test_support::test_tool!(Slow, name = "slow", desc = "Waits to be released.", call(self, _, _) => {
    self.0.recv().await.ok();
    Ok("payload".to_owned())
});

/// A handler tool that only reads and answers at once.
struct Quick;
crate::test_support::test_tool!(
    Quick,
    name = "quick",
    desc = "Answers.",
    footprint(self, _) => rig_core::tool::Touches::Independent,
    call(self, _, _) => Ok("quick".to_owned())
);

#[test]
fn detached_handler_task_keeps_running_and_reports_once() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("s1", "slow", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        text_turn("independent work"),
        text_turn("processed completion"),
    ]);
    let (release, released) = async_channel::bounded(1);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app.add_tool(Slow(released));
    h.deliver("start work", DeliveryMode::Steer);
    h.run_until_ended();
    h.app.update();
    assert_eq!(model.request_count(), 2);
    assert!(h.unsettled_call("s1").is_some());

    assert!(release.try_send(()).is_ok());
    h.run_until(|world| world.resource::<Ended>().0.len() == 2);
    assert_eq!(model.request_count(), 3);
    let requests = model.requests();
    let delivered: usize = user_texts_in(need!(requests.get(2)))
        .iter()
        .map(|text| text.matches("payload").count())
        .sum();
    assert_eq!(delivered, 1);
}

#[test]
fn reply_without_patience_waits_for_its_call() {
    let model = Model::from_stream_turns([step_turn(&["c1"]), text_turn("done")]);
    let mut h = need!(with_patience(&model, None));
    h.start_first("start work");
    for _ in 0..5 {
        h.app.update();
    }
    assert_eq!(model.request_count(), 1);
    assert!(h.results().is_empty());
    h.finish_started(0, "payload");
    h.run_until_ended();
    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    assert_tool_results(need!(requests.get(1)), &[("c1", false, "payload")]);
}

#[test]
fn user_steer_detaches_a_running_call() {
    let model = Model::from_stream_turns([step_turn(&["c1"]), text_turn("steered")]);
    let mut h = need!(with_patience(&model, None));
    h.start_first("start work");
    let entity = need!(h.started_entity(0));
    h.deliver("do this instead", DeliveryMode::Steer);
    h.run_until_ended();
    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    let second = need!(requests.get(1));
    assert_eq!(tool_results_in(second).len(), 1);
    assert!(
        user_texts_in(second)
            .iter()
            .any(|text| text == "do this instead")
    );
    assert_eq!(h.unsettled_call("c1"), Some(entity));
    assert!(h.app.world().get::<Detached>(entity).is_some());
}

/// A call left running holds back no call of a later reply, even one it
/// conflicts with: each reply orders only its own calls.
#[test]
fn a_later_replys_call_does_not_wait_for_one_left_running() {
    let model = Model::from_stream_turns([
        step_turn(&["c1"]),
        step_turn(&["c2"]),
        text_turn("both left running"),
        text_turn("heard of c2"),
        text_turn("heard of c1"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.start_first("start work");
    h.run_until_ended();
    h.app.update();
    assert_eq!(model.request_count(), 3);
    assert_eq!(h.started_ids(), ["c1", "c2"]);

    h.finish_started(1, "c2 ok");
    let agent = h.agent;
    h.run_until(|world| conversation_mentions(world, agent, "c2 ok"));
    assert!(h.unsettled_call("c1").is_some());
    h.finish_started(0, "c1 ok");
    h.run_until(|world| conversation_mentions(world, agent, "c1 ok"));
}

/// A handler tool that touches no file and answers at once.
struct Aside;
crate::test_support::test_tool!(
    Aside,
    name = "aside",
    desc = "Answers.",
    footprint(self, _) => rig_core::tool::Touches::Reads(rig_core::tool::Scope::Paths(Vec::new())),
    call(self, _, _) => Ok("aside ok".to_owned())
);

/// A writer of anything holds back the calls after it in its reply that
/// may read what it writes, running or left behind, and not a call that
/// touches no file.
#[test]
fn a_call_that_touches_nothing_runs_beside_a_writer_of_its_reply() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("s1", "slow", serde_json::json!({})),
            MockStreamEvent::tool_call("a1", "aside", serde_json::json!({})),
            MockStreamEvent::tool_call("q1", "quick", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        text_turn("carried on"),
        text_turn("heard of one"),
        text_turn("heard of the other"),
    ]);
    let (release, released) = async_channel::bounded(1);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app.add_tool(Slow(released));
    h.app.add_tool(Aside);
    h.app.add_tool(Quick);
    h.deliver("start work", DeliveryMode::Steer);
    h.run_until_ended();
    h.app.update();
    assert_eq!(model.request_count(), 2);
    assert!(h.unsettled_call("s1").is_some());
    let requests = model.requests();
    let results = tool_results_in(need!(requests.get(1)));
    let read = |id: &str| {
        let found = results.iter().find(|(call, ..)| call == id);
        found.map(|(_, _, text)| text.clone()).unwrap_or_default()
    };
    assert_eq!(read("a1"), "aside ok");
    // `quick` is `Independent`: it may read what the writer writes.
    assert!(read("q1").contains("has not started"), "{}", read("q1"));
    assert!(h.unsettled_call("q1").is_some());

    assert!(release.try_send(()).is_ok());
    let agent = h.agent;
    h.run_until(|world| conversation_mentions(world, agent, "quick"));
    assert!(conversation_mentions(h.app.world(), h.agent, "payload"));
}

#[test]
fn user_stop_cancels_a_detached_call_without_waking_the_agent() {
    let model = Model::from_stream_turns([
        step_turn(&["c1"]),
        text_turn("independent work"),
        text_turn("woken by a cancelled call"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.start_first("start work");
    h.run_until_ended();
    h.app.update();
    assert!(h.unsettled_call("c1").is_some());

    h.stop();
    for _ in 0..5 {
        h.app.update();
    }
    assert!(h.unsettled_call("c1").is_none());
    assert_eq!(model.request_count(), 2);
    assert!(h.app.world().get::<ActiveTurn>(h.agent).is_none());
    assert!(conversation_mentions(
        h.app.world(),
        h.agent,
        "was stopped before it finished"
    ));
}

#[test]
fn stop_of_a_detached_call_with_its_own_stop_answer_does_not_wake_the_agent() {
    let model = Model::from_stream_turns([
        step_turn(&["c1"]),
        text_turn("independent work"),
        text_turn("woken by a cancelled call"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.start_first("start work");
    h.run_until_ended();
    h.app.update();
    let entity = need!(h.unsettled_call("c1"));
    // As a command with live output answers a stop: a result, not an error report.
    let partial = ToolResult::failed(rig_core::tool::ToolExecutionError::other("partial output"));
    h.app
        .world_mut()
        .entity_mut(entity)
        .insert(IfStopped(Resolution::from(partial)));

    h.stop();
    for _ in 0..5 {
        h.app.update();
    }
    assert_eq!(model.request_count(), 2);
    assert!(h.app.world().get::<ActiveTurn>(h.agent).is_none());
    assert!(conversation_mentions(
        h.app.world(),
        h.agent,
        "partial output"
    ));
}

#[test]
fn settled_and_detached_calls_of_one_reply_answer_in_call_order() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("q1", "quick", serde_json::json!({})),
            MockStreamEvent::tool_call("s1", "slow", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        text_turn("carried on"),
    ]);
    let (_release, released) = async_channel::bounded::<()>(1);
    let mut h = need!(with_patience(&model, Some(Duration::from_millis(50))));
    h.app.add_tool(Slow(released)).add_tool(Quick);
    h.deliver("start work", DeliveryMode::Steer);
    h.run_until_ended();
    let requests = model.requests();
    let results = tool_results_in(need!(requests.get(1)));
    let ids: Vec<_> = results
        .iter()
        .map(|(id, failed, _)| (id.as_str(), *failed))
        .collect();
    assert_eq!(ids, [("q1", false), ("s1", false)]);
    assert_eq!(
        results.first().map(|(.., text)| text.as_str()),
        Some("quick")
    );
    assert!(h.unsettled_call("s1").is_some());
    assert!(h.unsettled_call("q1").is_none());
}

/// A call that waits for something a nudge would only interrupt is not
/// nudged, however long it takes.
#[test]
fn a_foreground_call_is_not_nudged() {
    let model = Model::from_stream_turns([step_turn(&["c1"]), text_turn("done")]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app.add_observer(
        |started: On<Add<Started>>, calls: Query<(), With<ToolRequest>>, mut commands: Commands| {
            if calls.contains(started.entity) {
                commands.entity(started.entity).insert(Foreground);
            }
        },
    );
    h.start_first("start work");
    for _ in 0..5 {
        h.app.update();
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(model.request_count(), 1);
    h.finish_started(0, "payload");
    h.run_until_ended();
    let requests = model.requests();
    assert_tool_results(need!(requests.get(1)), &[("c1", false, "payload")]);
}

/// A steer is a message and nothing more: the reply's calls are answered
/// with receipts, none is skipped, and they go on in the reply's order.
#[test]
fn a_steer_skips_no_call() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("c1", "step", serde_json::json!({ "file": "a.rs" })),
            MockStreamEvent::tool_call("c2", "step", serde_json::json!({ "file": "b.rs" })),
            MockStreamEvent::tool_call("c3", "step", serde_json::json!({ "file": "test" })),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        text_turn("understood"),
        text_turn("heard of c1"),
        text_turn("heard of c2"),
        text_turn("heard of c3"),
    ]);
    let mut h = need!(with_patience(&model, None));

    h.start_first("run three steps");
    assert_eq!(h.started_ids(), ["c1"]);

    // The user steers while c1 runs and c2 and c3 wait behind it.
    h.deliver("also look at c.rs", DeliveryMode::Steer);
    h.run_until_ended();

    assert_eq!(h.started_ids(), ["c1"]);
    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    let second = need!(requests.get(1), "expected second model request");
    let results = tool_results_in(second);
    let said: Vec<_> = results
        .iter()
        .map(|(id, failed, text)| (id.as_str(), *failed, text.contains("has not started")))
        .collect();
    assert_eq!(
        said,
        [
            ("c1", false, false),
            ("c2", false, true),
            ("c3", false, true)
        ]
    );
    // Steering message comes after the paired tool results.
    let items: Vec<&UserContent> = second
        .chat_history
        .iter()
        .filter_map(|msg| match &**msg {
            Message::User { content } => Some(content.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    let last_result = items
        .iter()
        .rposition(|item| matches!(item, UserContent::ToolResult(_)));
    let steer_pos = items
        .iter()
        .position(|item| matches!(item, UserContent::Text(t) if t.text == "also look at c.rs"));
    assert!(last_result.zip(steer_pos).is_some_and(|(r, s)| r < s));

    // Left behind, they still run one after another.
    h.finish_started(0, "c1 ok");
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c2"]);
    h.finish_started(1, "c2 ok");
    h.run_until_started(3);
    assert_eq!(h.started_ids(), ["c1", "c2", "c3"]);
}

/// Whoever sends a steering message, it frees the turn as the user's
/// does, and skips no call.
#[test]
fn another_agents_steer_frees_the_turn_and_skips_no_call() {
    let model = Model::from_stream_turns([
        step_turn(&["c1", "c2"]),
        text_turn("noted"),
        text_turn("heard of c1"),
        text_turn("heard of c2"),
    ]);
    let mut h = need!(with_patience(&model, None));

    h.start_first("run two steps");
    assert_eq!(h.started_ids(), ["c1"]);

    // A subagent's report arrives with DeliveryMode::Steer while c1 runs.
    h.deliver_msg(
        Deliver::new(h.agent, "subagent finished", DeliveryMode::Steer)
            .with_author(Author::agent("sub-1", None)),
    );
    h.run_until_ended();

    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    let second = need!(requests.get(1), "expected second model request");
    let results = tool_results_in(second);
    assert_eq!(results.len(), 2);
    assert!(
        results
            .iter()
            .all(|(_, failed, text)| !failed && text.contains("Not finished yet")),
        "{results:?}"
    );
    let texts = user_texts_in(second);
    assert!(
        texts
            .last()
            .is_some_and(|t| t.contains("subagent finished")),
        "{texts:?}"
    );

    h.finish_started(0, "c1 ok");
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c2"]);
}

#[test]
fn queued_message_does_not_skip_unstarted_calls() {
    let model = Model::from_stream_turns([
        step_turn(&["c1", "c2"]),
        text_turn("first done"),
        text_turn("follow-up done"),
    ]);
    let mut h = need!(TurnHarness::new(&model));

    h.start_first("run two steps");
    assert_eq!(h.started_ids(), ["c1"]);

    // User queues a follow-up (Tab) while c1 is running.
    h.deliver("follow up later", DeliveryMode::Queue);
    h.app.update();

    h.finish_started(0, "c1 ok");
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c2"]);

    h.finish_started(1, "c2 ok");
    h.run_until_ended();

    assert_eq!(model.request_count(), 3);
    let requests = model.requests();
    let second = need!(requests.get(1), "expected second model request");
    assert_tool_results(second, &[("c1", false, "c1 ok"), ("c2", false, "c2 ok")]);
    assert!(
        user_texts_in(second)
            .iter()
            .all(|t| !t.contains("follow up later")),
        "queued message waits until the turn would end"
    );
    let third = need!(requests.get(2), "expected third model request");
    assert_eq!(
        user_texts_in(third).last().map(String::as_str),
        Some("follow up later")
    );
}

#[test]
fn a_steer_on_the_frame_a_call_completes_skips_nothing() {
    let model = Model::from_stream_turns([
        step_turn(&["c1", "c2"]),
        text_turn("carrying on"),
        text_turn("heard of c2"),
    ]);
    let mut h = need!(with_patience(&model, None));

    h.start_first("run two steps");
    assert_eq!(h.started_ids(), ["c1"]);

    // Answer c1 with Outcome directly (as an async task finishing in Arrive
    // would) and deliver a user steer on the exact same pass.
    let c1 = need!(h.started_entity(0), "c1 should be started");
    h.app
        .world_mut()
        .entity_mut(c1)
        .insert(Outcome::answered(ok_outcome("c1 ok")));
    h.deliver("and the docs", DeliveryMode::Steer);
    h.run_until_ended();

    let requests = model.requests();
    let second = need!(requests.get(1), "expected second model request");
    let results = tool_results_in(second);
    assert_eq!(
        results.first(),
        Some(&("c1".to_owned(), false, "c1 ok".to_owned()))
    );
    let c2 = need!(results.get(1));
    assert!(!c2.1 && c2.2.contains("Not finished yet"), "{c2:?}");
    assert_eq!(
        user_texts_in(second).last().map(String::as_str),
        Some("and the docs")
    );
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c2"]);
}

#[test]
fn a_steer_leaves_a_held_call_held() {
    #[derive(Resource, Default)]
    struct Held(Option<(Entity, Entity)>);

    fn hold_c2(
        calls: Query<(Entity, &ToolRequest), (Added<Admitted>, ToolCalls)>,
        mut held: ResMut<Held>,
        mut commands: Commands,
    ) {
        for (entity, request) in &calls {
            if request.call.id.to_string() == "c2" {
                let hold = commands.spawn(HoldOf(entity)).id();
                held.0 = Some((entity, hold));
            }
        }
    }

    let model = Model::from_stream_turns([
        step_turn(&["c1", "c2", "c3"]),
        text_turn("noted"),
        text_turn("heard"),
        text_turn("heard"),
        text_turn("heard"),
    ]);
    let mut h = need!(with_patience(&model, None));
    h.app
        .init_resource::<Held>()
        .add_systems(AgentPass, hold_c2.in_set(Stage::Prepare));

    h.deliver("run three steps", DeliveryMode::Steer);
    h.run_until(|world| {
        !world.resource::<StartedCalls>().0.is_empty() && world.resource::<Held>().0.is_some()
    });

    h.deliver("steer now", DeliveryMode::Steer);
    h.app.update();

    let (c2, hold) = need!(h.app.world().resource::<Held>().0, "c2 should be held");
    assert!(
        h.app.world().get::<Outcome>(c2).is_none(),
        "held call is not dismissed by steering"
    );
    assert!(
        h.app
            .world()
            .get::<Decision>(c2)
            .is_some_and(|decision| !decision.is_decided()),
        "held call stays undecided while held"
    );

    // The turn went on with receipts for all three, and the hold is as it was.
    h.run_until_ended();
    assert_eq!(model.request_count(), 2);
    assert!(need!(h.saved_text("c2")).contains("has not started"));
    assert!(h.app.world().get::<Outcome>(c2).is_none());

    // Plugin resolves its hold (e.g. user denies the prompt) and c1 finishes:
    // the denial reaches the agent as a message, and c3 runs after both.
    if let Some(mut decision) = h.app.world_mut().get_mut::<Decision>(c2) {
        decision.decide(Decider::plugin("approval"), Resolution::refused("denied"));
    }
    h.app.world_mut().despawn(hold);
    h.finish_started(0, "c1 ok");
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c3"]);
    let agent = h.agent;
    h.run_until(|world| conversation_mentions(world, agent, "denied"));
}

/// A decided call whose answer a plugin took off gets the stop's answer, and
/// its record names no decider.
#[test]
fn a_stop_answers_a_decided_call_that_lost_its_answer() {
    let model = Model::from_stream_turns([step_turn(&["c1", "c2"])]);
    let mut h = need!(TurnHarness::new(&model));
    h.with_stopper_filter(|_| None);
    h.app.add_observer(
        |added: On<Add<Outcome>>,
         calls: Query<&ToolRequest>,
         mut done: Local<bool>,
         mut commands: Commands| {
            let c2 = (calls.get(added.entity)).is_ok_and(|it| it.call.id.to_string() == "c2");
            if c2 && !std::mem::replace(&mut *done, true) {
                commands.entity(added.entity).remove::<Outcome>();
            }
        },
    );
    h.start_first("run two steps");
    let c2 = need!(h.unsettled_call("c2"), "c2 waits");
    h.decide_unsettled("c2", "gate", ToolResult::success("allowed".into()));
    h.app.update();
    assert!(h.app.world().get::<Outcome>(c2).is_none(), "taken off");
    h.stop();
    h.run_until_ended();
    let of_c2 = h
        .results()
        .into_iter()
        .filter(|(id, ..)| id == "c2")
        .count();
    assert_eq!(of_c2, 1, "{:?}", h.results());
    let record = need!(h.tool_record(Some(1)), "a record for c2");
    assert_eq!(record.decided_by, None, "{record:?}");
}

/// A stop answers a running call through the `ResultFilter` on the call as
/// it settles, as in the conversation: the filter sees the same cancelled
/// outcome on both.
#[test]
fn a_stopped_call_settles_with_the_filtered_answer_the_conversation_keeps() {
    let model = Model::from_stream_turns([step_turn(&["c1"])]);
    let mut h = need!(TurnHarness::new(&model));
    h.with_stopper_filter(|outcome: &Resolution| {
        if outcome.0.is_ok() {
            return None;
        }
        prefix_filter("filtered: ")(outcome)
    });
    h.start_and_stop("run a step");

    let kept = h.results();
    let kept = kept.iter().map(|(_, _, text)| text.as_str());
    assert!(kept.clone().all(|text| text.starts_with("filtered: ")));
    assert_eq!(kept.clone().count(), 1);
    let settled = h.settled_texts();
    assert_eq!(settled.len(), 1);
    assert!(settled.iter().copied().eq(kept), "{settled:?}");
}

/// Whether the Review system below has decided the running call and failed
/// its turn.
#[derive(Resource, Default)]
struct DecidedAndFailed(bool);

/// Decides the first started call and fails its turn in the same pass, in
/// Review, once.
fn decide_and_fail(
    started: Res<StartedCalls>,
    mut done: ResMut<DecidedAndFailed>,
    mut calls: Query<(&mut Decision, &CallOf)>,
    mut commands: Commands,
) {
    let Some(&(_, call)) = started.0.first() else {
        return;
    };
    let Ok((mut decision, &CallOf(turn))) = calls.get_mut(call) else {
        return;
    };
    if std::mem::replace(&mut done.0, true) {
        return;
    }
    decision.decide(
        Decider::plugin("step"),
        ToolResult::success("late ok".into()),
    );
    commands
        .entity(turn)
        .insert(TurnOutcome::Failed(TurnFailure::final_failure(
            "a plugin failed it",
        )));
}

/// A turn failed in the pass a running call was decided answers that call
/// with its decision, as a stop does, not as cancelled.
#[test]
fn a_failed_turn_answers_a_call_decided_that_pass_with_its_decision() {
    let model = Model::from_stream_turns([step_turn(&["c1"])]);
    let mut h = need!(TurnHarness::new(&model));
    h.app
        .init_resource::<DecidedAndFailed>()
        .add_systems(AgentPass, decide_and_fail.in_set(Stage::Review));
    h.deliver("run a step", DeliveryMode::Steer);
    h.run_until_ended();
    assert!(h.app.world().resource::<DecidedAndFailed>().0);
    assert_eq!(
        h.results(),
        [("c1".to_owned(), false, "late ok".to_owned())]
    );
}

/// Replaces `c1` with a parentless `ToolRequest` carrying `CallOf(turn)` and
/// `InReply` once in Gate.
fn supersede_c1_parentless(
    calls: Query<
        (Entity, &ToolRequest, &InReply, &CallOf, &ForAgent),
        (ReadyToStart, Without<SupersededBy>, Without<Supersedes>),
    >,
    mut done: Local<bool>,
    mut commands: Commands,
) {
    if *done {
        return;
    }
    for (call, request, &in_reply, &CallOf(turn), &ForAgent(agent)) in &calls {
        if request.call.id.to_string() == "c1" {
            *done = true;
            let successor = commands
                .spawn((
                    request.clone(),
                    in_reply,
                    Effect::default(),
                    CallOf(turn),
                    ForAgent(agent),
                ))
                .id();
            commands
                .entity(successor)
                .add_related::<SupersededBy>(&[call]);
            break;
        }
    }
}

/// A settled parentless successor of a reply's tool call survives frame
/// cleanup while a sibling call stays held, so its finished result reaches the
/// model intact.
#[test]
fn a_parentless_superseding_tool_call_survives_across_frames_while_sibling_is_held() {
    let model = Model::from_stream_turns([step_turn(&["c1", "c2"]), text_turn("all done")]);
    let mut h = need!(TurnHarness::new(&model));
    h.app
        .add_systems(AgentPass, supersede_c1_parentless.in_set(Stage::Gate));

    h.deliver("run two steps", DeliveryMode::Steer);
    h.run_until_started(1);
    assert_eq!(h.started_ids(), ["c1"]);
    let successor = need!(h.started_entity(0));
    assert!(
        h.app
            .world()
            .get::<Effect>(successor)
            .is_some_and(|effect| effect.parent.is_none()),
        "successor must be parentless to exercise keeps_settled"
    );

    // Settle the parentless successor while c2 starts and stays open across frames.
    h.finish_started(0, "c1 from successor");
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c2"]);

    // Hold c2 across extra frames so run_passes executes frame cleanup on settled effects.
    let c2 = need!(h.started_entity(1));
    let hold = h.app.world_mut().spawn(HoldOf(c2)).id();
    h.app.update();
    h.app.update();

    // Release and finish c2; both results must reach the model intact.
    h.app.world_mut().despawn(hold);
    h.finish_started(1, "c2 ok");
    h.run_until_ended();

    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    let second = need!(requests.get(1), "expected second model request");
    assert_tool_results(
        second,
        &[("c1", false, "c1 from successor"), ("c2", false, "c2 ok")],
    );

    // Once the reply has completed, the settled successor is reaped on the next frame.
    h.app.update();
    assert!(
        h.app.world().get_entity(successor).is_err(),
        "settled successor should be reaped after its reply completes"
    );
}

/// Stopping an unsettled running tool call evaluates `ResultFilter` once and
/// writes that exact filtered text to both the saved conversation and
/// settlement observers, while preserving raw provenance and the reviewed split
/// in `EffectRecord`.
#[test]
fn stopper_evaluates_result_filter_once_per_unsettled_stopped_call() {
    let model = Model::from_stream_turns([step_turn(&["c1"])]);
    let mut h = need!(TurnHarness::new(&model));
    let evaluations = Arc::new(AtomicUsize::new(0));
    h.with_stopper_filter(counting_filter(&evaluations));
    h.start_and_stop("run a step");

    assert_eq!(
        evaluations.load(Ordering::SeqCst),
        1,
        "ResultFilter must run exactly once per stopped unsettled call"
    );
    let kept: Vec<String> = h.results().into_iter().map(|(_, _, text)| text).collect();
    assert_eq!(kept.len(), 1);
    assert!(
        kept.first()
            .is_some_and(|text| text.starts_with("pass-1: ")),
        "{kept:?}"
    );
    let settled: Vec<String> = h.settled_texts().into_iter().map(str::to_owned).collect();
    assert_eq!(settled, kept);

    let record = need!(
        h.tool_record(None),
        "expected an EffectRecord for the stopped tool call"
    );
    assert!(
        record.outcome.is_err(),
        "record.outcome must preserve raw stopped answer: {record:?}"
    );
    let raw_text = Resolution(record.outcome.clone())
        .tool_result()
        .output()
        .render();
    assert!(
        !raw_text.starts_with("pass-1: "),
        "record.outcome must not be overwritten with filtered answer: {raw_text:?}"
    );
    let reviewed = reviewed_text(record);
    assert_eq!(
        reviewed.as_deref(),
        Some(format!("pass-1: {raw_text}").as_str()),
        "record.reviewed must hold the filtered answer: {record:?}"
    );
    assert_eq!(reviewed.as_deref(), kept.first().map(String::as_str));
}

/// Replaces both `c1` and `c2` with a single unsettled superseding winner
/// entity in Gate.
fn supersede_pair_with_single_winner(
    calls: Query<
        (Entity, &ToolRequest, &CallOf, &ForAgent),
        (
            With<Admitted>,
            Without<Started>,
            Without<Outcome>,
            Without<Settled>,
            Without<SupersededBy>,
            Without<Supersedes>,
        ),
    >,
    mut done: Local<bool>,
    mut commands: Commands,
) {
    if *done {
        return;
    }
    let mut c1 = None;
    let mut c2 = None;
    for (entity, request, &CallOf(turn), &ForAgent(agent)) in &calls {
        match request.call.id.to_string().as_str() {
            "c1" => c1 = Some((entity, request.clone(), turn, agent)),
            "c2" => c2 = Some(entity),
            _ => {}
        }
    }
    if let (Some((first, request, turn, agent)), Some(second)) = (c1, c2) {
        *done = true;
        let winner = commands
            .spawn((request, Effect::default(), CallOf(turn), ForAgent(agent)))
            .id();
        commands
            .entity(winner)
            .add_related::<SupersededBy>(&[first, second]);
    }
}

/// When two original reply call slots share one unsettled superseding winner
/// entity, stopping evaluates `ResultFilter` once and reuses that single
/// filtered answer for both saved conversation slots.
#[test]
fn stopper_evaluates_result_filter_once_for_shared_superseding_winner() {
    let model = Model::from_stream_turns([step_turn(&["c1", "c2"])]);
    let mut h = need!(TurnHarness::new(&model));
    let evaluations = Arc::new(AtomicUsize::new(0));
    h.with_stopper_filter(counting_filter(&evaluations));
    h.app.add_systems(
        AgentPass,
        supersede_pair_with_single_winner.in_set(Stage::Gate),
    );
    h.start_and_stop("run two steps");

    assert_eq!(
        evaluations.load(Ordering::SeqCst),
        1,
        "ResultFilter must run exactly once per unique superseding winner entity"
    );
    let results = h.results();
    let ids: Vec<&str> = results.iter().map(|(id, _, _)| id.as_str()).collect();
    assert_eq!(
        ids,
        vec!["c1", "c2"],
        "both original reply slots must be answered by their own call IDs: {results:?}"
    );
    let kept: Vec<&str> = results.iter().map(|(_, _, text)| text.as_str()).collect();
    assert!(
        kept.first()
            .is_some_and(|text| text.starts_with("pass-1: ")),
        "{kept:?}"
    );
    assert_eq!(
        kept.first(),
        kept.get(1),
        "both reply slots must receive the same filtered answer: {kept:?}"
    );
    let settled = h.settled_texts();
    assert_eq!(
        settled.len(),
        1,
        "only the shared winner settles with a result"
    );
    assert_eq!(settled.first().copied(), kept.first().copied());
}

/// Stopping two unsettled reply calls must not overwrite a live
/// observer-installed `Outcome` on call B with a cached review of B's
/// discarded stop fallback, and must still pass B's live `Outcome` through
/// `ResultFilter` while preserving raw provenance in `EffectRecord`.
#[test]
fn stopper_does_not_overwrite_observer_outcome_with_discarded_fallback_review() {
    let model = Model::from_stream_turns([step_turn(&["c1", "c2"])]);
    let mut h = need!(TurnHarness::new(&model));
    let observer_fired = Arc::new(AtomicBool::new(false));
    let fired = Arc::clone(&observer_fired);
    h.with_stopper_filter(prefix_filter("filtered: "));
    h.app.add_observer(
        move |added: On<Add<Outcome>>,
              calls: Query<(Entity, &ToolRequest), Without<Settled>>,
              mut commands: Commands| {
            let Ok((_, request)) = calls.get(added.entity) else {
                return;
            };
            if request.call.id.to_string() != "c1" {
                return;
            }
            if let Some((c2, _)) = calls
                .iter()
                .find(|(_, req)| req.call.id.to_string() == "c2")
            {
                fired.store(true, Ordering::SeqCst);
                commands
                    .entity(c2)
                    .insert(Outcome::answered(ok_outcome("observer live answer")));
            }
        },
    );
    h.start_and_stop("run two steps");

    assert!(
        observer_fired.load(Ordering::SeqCst),
        "observer on c1's Outcome must have installed a live Outcome on c2"
    );
    assert!(
        h.settled_text("c1")
            .is_some_and(|text| text.starts_with("filtered: ")),
        "c1 should receive the filtered stop fallback: {:?}",
        h.app.world().resource::<SettledByCall>().0
    );
    h.assert_settled_and_saved("c2", "filtered: observer live answer");
    let record = need!(h.tool_record(Some(1)), "expected EffectRecord for c2");
    assert_eq!(
        Resolution(record.outcome.clone())
            .tool_result()
            .output()
            .render(),
        "observer live answer"
    );
    assert_eq!(
        reviewed_text(record).as_deref(),
        Some("filtered: observer live answer"),
        "{record:?}"
    );
}

/// When an unsettled reply call already had an `Outcome` before stop and a
/// `TurnOutcome::Stopped` observer replaces that `Outcome`, the stopper must
/// discard the stale pre-stop review and re-filter the observer's replacement.
#[test]
fn stopper_refilters_existing_outcome_replaced_by_stop_observer() {
    let model = Model::from_stream_turns([step_turn(&["c1", "c2"])]);
    let mut h = need!(TurnHarness::new(&model));
    let observer_fired = Arc::new(AtomicBool::new(false));
    let fired = Arc::clone(&observer_fired);
    h.with_stopper_filter(prefix_filter("filtered: "));
    h.app.add_observer(
        move |added: On<Add<TurnOutcome>>,
              turns: Query<&TurnOutcome>,
              calls: Query<(Entity, &ToolRequest), Without<Settled>>,
              mut commands: Commands| {
            let Ok(TurnOutcome::Stopped(_)) = turns.get(added.entity) else {
                return;
            };
            if let Some((c2, _)) = calls
                .iter()
                .find(|(_, req)| req.call.id.to_string() == "c2")
            {
                fired.store(true, Ordering::SeqCst);
                commands
                    .entity(c2)
                    .insert(Outcome::answered(ToolResult::success(
                        "observer replacement".into(),
                    )));
            }
        },
    );

    h.start_first("run two steps");
    let c2 = need!(h.unsettled_call("c2"), "expected unsettled c2 entity");
    h.app
        .world_mut()
        .entity_mut(c2)
        .insert(Outcome::answered(ok_outcome("pre-stop answer")));
    h.stop();
    h.run_until_ended();

    assert!(observer_fired.load(Ordering::SeqCst));
    h.assert_settled_and_saved("c2", "filtered: observer replacement");
    let record = need!(h.tool_record(Some(1)), "expected EffectRecord for c2");
    assert_eq!(
        reviewed_text(record).as_deref(),
        Some("filtered: observer replacement"),
        "{record:?}"
    );
}

/// A targeted `Add<Outcome>` observer that edits a freshly installed fallback
/// in place at the same tick, and a `TurnOutcome::Stopped` observer that
/// replaces a gate `Decision` before `apply_decision` runs, both bypass the
/// stale cached review and settle with the freshly filtered live outcome.
#[test]
fn stopper_refilters_same_tick_fallback_edit_and_replaced_decision() {
    let model = Model::from_stream_turns([step_turn(&["c1", "c2"])]);
    let mut h = need!(TurnHarness::new(&model));
    h.with_stopper_filter(prefix_filter("filtered: "));
    h.app
        // Same-tick in-place edit on c1 when its fallback Outcome is added.
        .add_observer(
            |added: On<Add<Outcome>>,
             mut calls: Query<(&ToolRequest, &mut Outcome), Without<Settled>>| {
                if let Ok((req, mut outcome)) = calls.get_mut(added.entity)
                    && req.call.id.to_string() == "c1"
                    && let Some(answer) = outcome.review()
                {
                    *answer = Resolution::from(ToolResult::success("same-tick edited".into()));
                }
            },
        )
        // Replace c2's Decision when TurnOutcome::Stopped fires, before apply_decision.
        .add_observer(
            |added: On<Add<TurnOutcome>>,
             turns: Query<&TurnOutcome>,
             mut calls: Query<(&ToolRequest, &mut Decision), Without<Settled>>| {
                let Ok(TurnOutcome::Stopped(_)) = turns.get(added.entity) else {
                    return;
                };
                for (req, mut decision) in &mut calls {
                    if req.call.id.to_string() == "c2" {
                        *decision = Decision::default();
                        decision.decide(
                            Decider::plugin("stop-override"),
                            ToolResult::success("replaced decision".into()),
                        );
                    }
                }
            },
        );

    h.start_first("run two steps");
    // Give c2 a pre-stop Decision so the stopper caches StopSource::Decided for it.
    h.decide_unsettled(
        "c2",
        "initial-gate",
        ToolResult::success("initial decision".into()),
    );
    h.stop();
    h.run_until_ended();

    h.assert_settled_and_saved("c1", "filtered: same-tick edited");
    h.assert_settled_and_saved("c2", "filtered: replaced decision");
}

/// An observer that replaces a failed tool result with identical serialized
/// fields but a different concrete `ToolExecutionError` source must still
/// bypass the cached stop review so a filter downcasting the source sees it.
#[cfg(not(target_family = "wasm"))]
#[test]
fn stopper_refilters_when_only_tool_error_source_changes() {
    macro_rules! tag_err {
        ($name:ident) => {
            #[derive(Debug)]
            struct $name;
            impl std::fmt::Display for $name {
                fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("source")
                }
            }
            impl std::error::Error for $name {}
        };
    }
    tag_err!(SourceA);
    tag_err!(SourceB);

    let model = Model::from_stream_turns([step_turn(&["c1"])]);
    let mut h = need!(TurnHarness::new(&model));
    h.with_stopper_filter(|outcome: &Resolution| {
        let result = outcome.tool_result();
        let err = result.error().or_else(|| result.refusal())?;
        let tag = if err.downcast_ref::<SourceB>().is_some() {
            "saw-source-b"
        } else if err.downcast_ref::<SourceA>().is_some() {
            "saw-source-a"
        } else {
            "saw-none"
        };
        Some(Resolution::from(ToolResult::success(tag.into())))
    });
    h.app.add_observer(
        |added: On<Add<TurnOutcome>>,
         turns: Query<&TurnOutcome>,
         mut calls: Query<&mut Decision, Without<Settled>>| {
            let Ok(TurnOutcome::Stopped(_)) = turns.get(added.entity) else {
                return;
            };
            for mut decision in &mut calls {
                *decision = Decision::default();
                decision.decide(
                    Decider::plugin("source-override"),
                    ToolResult::failed(
                        rig_core::tool::ToolExecutionError::other("same-wire-fields")
                            .with_source(SourceB),
                    ),
                );
            }
        },
    );

    h.start_first("run step");
    h.decide_unsettled(
        "c1",
        "initial-gate",
        ToolResult::failed(
            rig_core::tool::ToolExecutionError::other("same-wire-fields").with_source(SourceA),
        ),
    );
    h.stop();
    h.run_until_ended();
    h.assert_settled_and_saved("c1", "saw-source-b");
}

/// Triggering two stops on the same running turn before commands flush must
/// commit the stopped tool result, end the turn, and emit a user notice once.
#[test]
fn double_stop_in_same_frame_commits_and_notifies_once() {
    let model = Model::from_stream_turns([step_turn(&["c1"])]);
    let mut h = need!(TurnHarness::new(&model));
    #[derive(Resource, Default)]
    struct SeenNotices(Vec<String>);
    h.app.init_resource::<SeenNotices>().add_systems(
        Last,
        |mut reader: MessageReader<crate::Notice>, mut seen: ResMut<SeenNotices>| {
            for notice in reader.read() {
                seen.0.push(notice.text.clone());
            }
        },
    );

    h.deliver("run step", DeliveryMode::Steer);
    h.run_until_started(1);

    h.stop();
    h.stop();
    h.run_until_ended();

    assert_eq!(h.results().len(), 1);
    assert_eq!(
        h.app.world().resource::<SeenNotices>().0,
        vec!["Stopped.".to_owned()],
        "a duplicate stop in the same frame must not emit a second notice"
    );
}

#[test]
fn an_earlier_replacement_writer_waits_for_a_later_running_read() {
    use crate::tools::{DeclaredFootprint, Footprint};
    use rig_core::tool::{Scope, Touches};

    fn reads(calls: Query<(Entity, &InReply, &CallOf), Added<Admitted>>, mut commands: Commands) {
        for (call, slot, _) in &calls {
            let read = Footprint(Touches::Reads(Scope::Anything));
            commands.entity(call).insert((read, DeclaredFootprint));
            if slot.at().index == 0 {
                commands.spawn(HoldOf(call));
            }
        }
    }

    let model = Model::from_stream_turns([step_turn(&["c1", "c2"])]);
    let mut h = need!(TurnHarness::new(&model));
    h.app.add_systems(AgentPass, reads.in_set(Stage::Prepare));
    h.deliver("go", DeliveryMode::Steer);
    h.run_until_started(1);
    assert_eq!(h.started_ids(), ["c2"]);

    // The detached replacement has the tool's default write footprint.
    let world = h.app.world_mut();
    let mut holds = world.query::<(Entity, &HoldOf)>();
    let (hold, first, request) =
        need!(holds.single(world).ok().and_then(|(hold, &HoldOf(first))| {
            Some((hold, first, world.get::<ToolRequest>(first)?.clone()))
        }));
    let writer = world.spawn((request, ForAgent(h.agent))).id();
    world.entity_mut(first).insert(SupersededBy(writer));
    world.despawn(hold);
    h.app.update();
    assert_eq!(h.started_ids(), ["c2"]);
    assert!(h.app.world().get::<crate::stage::Waiting>(writer).is_some());
    h.finish_started(0, "read complete");
    h.app.update();
    assert_eq!(h.started_ids(), ["c2", "c1"]);
}

/// When two reply slots supersede to one shared unstarted winner with a write
/// footprint, `wait_in_order` must process the winner once so it does not mark
/// itself `Waiting` on its own footprint.
#[test]
fn wait_in_order_does_not_block_shared_superseding_winner_on_itself() {
    let model = Model::from_stream_turns([step_turn(&["c1", "c2"])]);
    let mut h = need!(TurnHarness::new(&model));

    #[derive(Resource, Default)]
    struct HeldWinner(Option<Entity>);

    h.app.init_resource::<HeldWinner>().add_systems(
        AgentPass,
        (
            supersede_pair_with_single_winner.in_set(Stage::Gate),
            (|calls: Query<(Entity, &Supersedes), Without<crate::prelude::Holds>>,
              mut held: ResMut<HeldWinner>,
              mut commands: Commands| {
                for (winner, _) in &calls {
                    commands.spawn(HoldOf(winner));
                    held.0 = Some(winner);
                }
            })
            .in_set(Stage::Gate)
            .after(supersede_pair_with_single_winner),
        ),
    );

    h.deliver("run shared", DeliveryMode::Steer);
    h.run_until(|world| world.resource::<HeldWinner>().0.is_some());
    h.app.update();

    let winner = need!(
        h.app.world().resource::<HeldWinner>().0,
        "expected shared superseding winner"
    );
    assert!(
        h.app.world().get::<Started>(winner).is_none(),
        "winner should still be unstarted while held"
    );
    assert!(
        h.app
            .world()
            .get::<crate::prelude::Waiting>(winner)
            .is_none(),
        "shared superseding winner must not wait on its own footprint"
    );
}

/// Two unbuilt `TurnCall`s for one agent admitted in the same pass deliver a
/// waiting accepted Steer message at most once.
#[test]
fn two_unbuilt_turn_calls_in_one_admit_pass_deliver_steer_message_once() {
    let model =
        Model::from_stream_turns([step_turn(&["c1"]), text_turn("done"), text_turn("done")]);
    let mut h = need!(TurnHarness::new(&model));

    h.deliver("run a step", DeliveryMode::Steer);
    h.run_until_started(1);
    // The reply waits for a call whose answer is in hand and held, steered
    // or not.
    let call = need!(h.started_entity(0));
    let world = h.app.world_mut();
    world
        .entity_mut(call)
        .insert(Outcome::answered(ok_outcome("held")));
    world.spawn(HoldOf(call));

    // Accept a Steer message while the turn is busy so it waits in the inbox.
    h.deliver("steer once", DeliveryMode::Steer);
    h.app.update();

    let turn = need!(
        h.app
            .world()
            .get::<ActiveTurn>(h.agent)
            .map(ActiveTurn::turn),
        "agent should have an active turn"
    );
    // Spawn two unbuilt TurnCalls for the same agent in one Admit pass.
    h.app
        .world_mut()
        .spawn((TurnCall, CallOf(turn), ForAgent(h.agent)));
    h.app
        .world_mut()
        .spawn((TurnCall, CallOf(turn), ForAgent(h.agent)));
    h.app.update();

    assert_eq!(
        h.count_user_text("steer once"),
        1,
        "Steer message must be delivered once"
    );
}

/// Fails a turn and holds its end in Review as soon as a text `TurnCall` is
/// answered, before Commit settles it.
fn fail_turn_on_reply(
    calls: Query<&CallOf, (With<TurnCall>, With<Outcome>, Without<Settled>)>,
    mut done: Local<bool>,
    mut commands: Commands,
) {
    if *done {
        return;
    }
    if let Some(&CallOf(turn)) = calls.iter().next() {
        *done = true;
        commands
            .entity(turn)
            .insert(TurnOutcome::Failed(TurnFailure::final_failure(
                "failed as reply arrived",
            )));
        commands.spawn(HoldOf(turn));
    }
}

/// Holds `TurnCall`s in Gate while `hold_new` is true, recording `(call, hold)`.
#[derive(Resource, Default)]
struct GateHold {
    hold_new: bool,
    held: Vec<(Entity, Entity)>,
}

/// Counts continuation `TurnCall`s admitted once `active` is set.
#[derive(Resource, Default)]
struct SpawnedContinuations {
    active: bool,
    count: usize,
}

/// Every `TurnOutcome` added to a turn entity.
#[derive(Resource, Default)]
struct ProposedOutcomes(Vec<TurnOutcome>);

/// Harness for tests that hold `TurnCall`s in Gate and drive simultaneous
/// reply settlements with waiting inbox messages.
struct HeldTurnHarness {
    inner: TurnHarness,
}

impl HeldTurnHarness {
    fn new(model: &Model<MockScript, MockRuntime>) -> Option<Self> {
        let mut inner = TurnHarness::new(model)?;
        inner
            .app
            .insert_resource(GateHold {
                hold_new: true,
                held: Vec::new(),
            })
            .init_resource::<SpawnedContinuations>()
            .init_resource::<ProposedOutcomes>()
            .add_systems(
                AgentPass,
                (
                    |calls: Query<Entity, (With<TurnCall>, Added<Admitted>, Without<Outcome>)>,
                     mut spawned: ResMut<SpawnedContinuations>| {
                        if spawned.active {
                            spawned.count += calls.iter().count();
                        }
                    },
                )
                    .in_set(Stage::Admit),
            )
            .add_systems(
                AgentPass,
                (
                    |calls: Query<Entity, (With<TurnCall>, ReadyToStart)>,
                     mut gate: ResMut<GateHold>,
                     mut commands: Commands| {
                        if !gate.hold_new {
                            return;
                        }
                        for call in &calls {
                            let hold = commands.spawn(HoldOf(call)).id();
                            gate.held.push((call, hold));
                        }
                    },
                )
                    .in_set(Stage::Gate),
            )
            .add_observer(
                |added: On<Add<TurnOutcome>>,
                 turns: Query<&TurnOutcome>,
                 mut proposed: ResMut<ProposedOutcomes>| {
                    if let Ok(outcome) = turns.get(added.entity) {
                        proposed.0.push(outcome.clone());
                    }
                },
            );
        Some(Self { inner })
    }

    fn start_and_hold(&mut self, prompt: &str) {
        self.inner.deliver(prompt, DeliveryMode::Steer);
        self.inner
            .run_until(|world| !world.resource::<GateHold>().held.is_empty());
    }

    fn waiting_inbox(&mut self, text: &str) -> Option<Entity> {
        self.inner
            .app
            .world_mut()
            .query_filtered::<(Entity, &Incoming), Without<Outcome>>()
            .iter(self.inner.app.world())
            .find(|(_, msg)| msg.text() == text)
            .map(|(entity, _)| entity)
    }

    fn is_waiting(&self, entity: Entity) -> bool {
        self.inner
            .app
            .world()
            .get_entity(entity)
            .is_ok_and(|e| !e.contains::<Outcome>())
    }

    fn settle_pair_simultaneously(
        &mut self,
        first_text: &str,
        second_text: &str,
    ) -> Option<Entity> {
        let turn = self
            .inner
            .app
            .world()
            .get::<ActiveTurn>(self.inner.agent)
            .map(ActiveTurn::turn)?;
        let (first_call, first_hold) = self
            .inner
            .app
            .world_mut()
            .resource_mut::<GateHold>()
            .held
            .pop()?;
        self.inner
            .app
            .world_mut()
            .resource_mut::<SpawnedContinuations>()
            .active = true;
        self.inner.app.world_mut().despawn(first_hold);
        self.inner
            .app
            .world_mut()
            .entity_mut(first_call)
            .insert(Outcome::answered(replied(first_text)));
        self.inner.app.world_mut().spawn((
            TurnCall,
            CallOf(turn),
            ForAgent(self.inner.agent),
            Effect::default(),
            Admitted,
            Outcome::answered(replied(second_text)),
        ));
        self.inner.app.update();
        Some(turn)
    }

    fn release_all_and_finish(&mut self) {
        self.inner
            .app
            .world_mut()
            .resource_mut::<GateHold>()
            .hold_new = false;
        let holds: Vec<Entity> = self
            .inner
            .app
            .world_mut()
            .resource_mut::<GateHold>()
            .held
            .drain(..)
            .map(|(_, hold)| hold)
            .collect();
        for hold in holds {
            self.inner.app.world_mut().despawn(hold);
        }
        self.inner.run_until_ended();
    }
}

/// When a turn is already failing as a text reply settles, the arrived reply
/// is saved to history while waiting carry-on inbox input stays unconsumed.
#[test]
fn failing_turn_does_not_consume_waiting_inbox_message_when_text_reply_settles() {
    let model = Model::from_stream_turns([text_turn("arrived reply")]);
    let mut h = need!(HeldTurnHarness::new(&model));
    h.inner
        .app
        .add_systems(AgentPass, fail_turn_on_reply.in_set(Stage::Review));

    h.start_and_hold("hello");

    // Queue a carry-on message while the turn is active and wait for it to be accepted.
    h.inner.deliver("carry on later", DeliveryMode::Queue);
    h.inner.app.update();
    let queued = need!(
        h.waiting_inbox("carry on later"),
        "carry-on message should be waiting"
    );

    // Release the TurnCall so the text reply arrives while fail_turn_on_reply fails the turn.
    h.inner.app.world_mut().resource_mut::<GateHold>().hold_new = false;
    if let Some((_, hold)) = h
        .inner
        .app
        .world_mut()
        .resource_mut::<GateHold>()
        .held
        .pop()
    {
        h.inner.app.world_mut().despawn(hold);
    }
    let agent = h.inner.agent;
    h.inner
        .run_until(|world| has_assistant_text_in(world, agent, "arrived reply"));

    assert!(
        h.inner.has_assistant_text("arrived reply"),
        "arrived reply must be committed to history"
    );
    assert!(
        h.is_waiting(queued),
        "waiting carry-on inbox message must remain unconsumed when turn is failing"
    );
    assert_eq!(
        h.inner.count_user_text("carry on later"),
        0,
        "waiting carry-on message must not be appended into a failing turn"
    );
}

/// Two text `TurnCall`s for one agent settling in the same `Commit` pass
/// consume a waiting accepted `Queue` message once, spawn one continuation,
/// do not propose a stale `TurnOutcome::Answered` while continuing, and let
/// the continuation supply the turn's final answer.
#[test]
fn two_text_turn_calls_settling_in_one_commit_pass_consume_queued_message_once() {
    let model = Model::from_stream_turns([text_turn("continued final answer")]);
    let mut h = need!(HeldTurnHarness::new(&model));

    h.start_and_hold("start");

    // Accept one Queue message while the turn is active so it waits in the inbox.
    h.inner.deliver("queued once", DeliveryMode::Queue);
    h.inner.app.update();

    let turn = need!(
        h.settle_pair_simultaneously("first text reply", "second text reply"),
        "active turn and held TurnCall should exist"
    );

    assert_eq!(
        h.inner.count_user_text("queued once"),
        1,
        "waiting Queue message must be appended exactly once across simultaneous text TurnCalls"
    );
    assert_eq!(
        h.inner.app.world().resource::<SpawnedContinuations>().count,
        1,
        "only one continuation TurnCall should spawn"
    );
    assert!(
        h.inner
            .app
            .world()
            .resource::<ProposedOutcomes>()
            .0
            .is_empty(),
        "continuing turn must not propose a stale TurnOutcome::Answered: {:?}",
        h.inner.app.world().resource::<ProposedOutcomes>().0
    );
    assert!(
        h.inner.app.world().get::<TurnOutcome>(turn).is_none(),
        "turn must have no TurnOutcome while continuing"
    );

    // Release the held continuation and run the turn to completion.
    h.release_all_and_finish();

    let ended = &h.inner.app.world().resource::<Ended>().0;
    assert_eq!(ended.len(), 1, "turn must end once: {ended:?}");
    assert_eq!(
        h.inner.ended_answer_text().as_deref(),
        Some("continued final answer"),
        "continuation must supply the turn's final answer"
    );
}

/// When two text `TurnCall`s settle in one `Commit` pass while both a `Steer`
/// and a `Queue` message are waiting, only one continuation spawns in that
/// pass (consuming `Steer`), leaving `Queue` waiting for the next continuation.
#[test]
fn two_text_turn_calls_with_steer_and_queue_spawn_one_continuation_per_pass() {
    let model = Model::from_stream_turns([text_turn("after steer"), text_turn("after queue")]);
    let mut h = need!(HeldTurnHarness::new(&model));

    h.start_and_hold("start");

    // Accept both a Steer message and a Queue message while the turn is active.
    h.inner.deliver("steer first", DeliveryMode::Steer);
    h.inner.deliver("queue second", DeliveryMode::Queue);
    h.inner.app.update();

    let queued_entity = need!(
        h.waiting_inbox("queue second"),
        "Queue message must be waiting in inbox"
    );

    need!(
        h.settle_pair_simultaneously("first text reply", "second text reply"),
        "active turn and held TurnCall should exist"
    );

    assert_eq!(
        h.inner.app.world().resource::<SpawnedContinuations>().count,
        1,
        "only one continuation TurnCall may spawn in one Commit pass"
    );
    assert_eq!(
        h.inner.count_user_text("steer first"),
        1,
        "Steer message must be consumed by the single continuation"
    );
    assert_eq!(
        h.inner.count_user_text("queue second"),
        0,
        "Queue message must remain unconsumed in that pass"
    );
    assert!(
        h.is_waiting(queued_entity),
        "Queue inbox entity must still wait for the next continuation"
    );
    assert!(
        h.inner
            .app
            .world()
            .resource::<ProposedOutcomes>()
            .0
            .is_empty(),
        "no TurnOutcome::Answered should be proposed while continuing"
    );

    // Release holds and run to completion: Steer continuation finishes, then
    // Queue carries the turn on for one final answer.
    h.release_all_and_finish();

    assert_eq!(h.inner.count_user_text("steer first"), 1);
    assert_eq!(h.inner.count_user_text("queue second"), 1);
    assert_eq!(h.inner.ended_answer_text().as_deref(), Some("after queue"));
}

/// A message that waits for the calls carries on a turn whose reply had none,
/// in the same turn and before anything queued.
#[test]
fn a_message_for_after_the_calls_follows_a_text_answer_before_what_is_queued() {
    for queued in [false, true] {
        let answers = ["first answer", "second answer", "third answer"];
        let model = Model::from_stream_turns(answers.map(text_turn));
        let mut h = need!(TurnHarness::new(&model));
        // The first request waits, already built, until the messages came.
        h.app.add_systems(
            AgentPass,
            (|calls: Query<Entity, (ReadyToStart, With<TurnCall>)>,
              mut held: Local<bool>,
              mut commands: Commands| {
                for call in &calls {
                    if !std::mem::replace(&mut *held, true) {
                        commands.spawn(HoldOf(call));
                    }
                }
            })
            .in_set(Stage::Gate),
        );
        h.deliver("begin", DeliveryMode::Steer);
        h.app.update();
        if queued {
            h.deliver("later news", DeliveryMode::Queue);
        }
        let fresh = Deliver::new(h.agent, "fresh news", DeliveryMode::AfterCalls);
        h.deliver_msg(fresh.with_author(Author::plugin("fixture")));
        h.app.update();
        assert_eq!(model.request_count(), 0);
        let world = h.app.world_mut();
        let mut holds = world.query_filtered::<Entity, With<HoldOf>>();
        let hold = need!(holds.single(world).ok());
        world.despawn(hold);
        h.run_until_ended();
        for _ in 0..3 {
            h.app.update();
        }

        let requests = model.requests();
        assert_eq!(requests.len(), if queued { 3 } else { 2 });
        let first = need!(requests.first());
        assert_eq!(user_texts_in(first), ["begin"]);
        let second = need!(requests.get(1));
        assert_sent_in_order(second, &["begin", "first answer", "fresh news"]);
        assert!(!user_texts_in(second).contains(&"later news".to_owned()));
        if let Some(third) = requests.get(2) {
            assert_sent_in_order(third, &["fresh news", "second answer", "later news"]);
        }
        // One turn, which ended with the last answer.
        let last = answers.get(requests.len() - 1).copied();
        assert_eq!(h.ended_answer_text().as_deref(), last);
        assert_eq!(h.app.world().resource::<Ended>().0.len(), 1);
        let conversation = need!(h.app.world().get::<Conversation>(h.agent));
        assert_eq!(conversation.turns().count(), 1);
    }
}
