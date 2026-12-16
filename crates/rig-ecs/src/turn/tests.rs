use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use bevy_app::prelude::*;
use bevy_ecs::message::Messages;
use bevy_ecs::prelude::*;
use rig_core::Model;
use rig_core::catalog::Catalog;
use rig_core::completion::message::Origin;
use rig_core::completion::{CompletionRequest, CompletionResponse, Message, Usage};
use rig_core::conversation::Author;
use rig_core::effect::{Answered, Decider, EffectKind, EffectRecord};
use rig_core::message::{AssistantContent, ToolResultContent, UserContent};
use rig_core::operation::Completion;
use rig_core::serve::ErasedHandler;
use rig_core::serve::adapters::ModelAdapter;
use rig_core::streaming::{Part, PartKind, StreamEvent};
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_core::tool::ToolResult;

use super::{
    Fed, ModelRequest, STEERED_SKIP, StreamDelta, TurnCall, feed, stream_partials, write_unstreamed,
};
use crate::AgentPlugin;
use crate::agent::{ActiveTurn, CallOf, Conversation, StopTurn, TurnFailure, TurnOutcome};
use crate::effects::Handler;
use crate::inbox::{Deliver, DeliveryMode, Incoming};
use crate::model::Connection;
use crate::spawn::spawn_root;
use crate::stage::{
    Admitted, AgentPass, Decision, Effect, EffectRecorded, ForAgent, HoldOf, Outcome, ReadyToStart,
    Settled, Stage, Started, SupersededBy, Supersedes, ToolCalls,
};
use crate::tasks::Wake;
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
fn replied(text: &str) -> Outcome {
    let choice = vec![AssistantContent::text(text)];
    let origin = Origin::new("test.api", "test", "model");
    let reply = CompletionResponse::new(choice, Usage::default(), origin, serde_json::Value::Null);
    Outcome(Ok(Answered::Completion(Arc::new(reply))))
}

/// Runs [`pass`] `passes` times; the text each call's deltas
/// carried.
fn texts(world: &mut World, passes: usize) -> Vec<(Entity, String)> {
    for _ in 0..passes {
        pass(world);
    }
    let deltas = world.resource::<Messages<StreamDelta>>();
    let mut cursor = deltas.get_cursor();
    let texts = cursor.read(deltas).filter_map(|delta| match &delta.event {
        StreamEvent::Text { text, .. } => Some((delta.effect, text.clone())),
        _ => None,
    });
    texts.collect()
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
    let answered = world.spawn((call(), replied("in place"))).id();
    // A stream that ended with no event.
    let (sender, fed) = feed();
    let ended = world.spawn((call(), fed, replied("ended"))).id();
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
    world.entity_mut(call).insert(replied("Hello"));
    assert!(sender.try_send(text_event("lo")).is_ok());
    let texts = texts(&mut world, 2);
    assert_eq!(texts, [(call, "Hel".to_owned()), (call, "lo".to_owned())]);
}

#[test]
fn a_superseded_reply_writes_no_deltas() {
    let mut world = world();
    let successor = world.spawn(call()).id();
    world.spawn((call(), replied("replaced"), SupersededBy(successor)));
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
    world.spawn((call(), Outcome(Ok(Answered::Completion(Arc::new(reply))))));
    pass(&mut world);
    let deltas = world.resource::<Messages<StreamDelta>>();
    let events: Vec<StreamEvent> = deltas
        .get_cursor()
        .read(deltas)
        .map(|delta| delta.event.clone())
        .collect();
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
    world.entity_mut(call).insert(replied("hello"));
    pass(&mut world);
    pass(&mut world);
    let deltas = world.resource::<Messages<StreamDelta>>();
    let events: Vec<StreamEvent> = deltas
        .get_cursor()
        .read(deltas)
        .map(|delta| delta.event.clone())
        .collect();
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

/// How long a scripted turn may take before a test gives up.
const DEADLINE: Duration = Duration::from_secs(10);

/// Open tool calls that started, in start order: `(call_id, entity)`.
#[derive(Resource, Default)]
struct StartedCalls(Vec<(String, Entity)>);

/// Turn outcomes recorded as turns settle.
#[derive(Resource, Default)]
struct Ended(Vec<TurnOutcome>);

fn step_tool(called: On<ToolCalled<serde_json::Value>>, mut started: ResMut<StartedCalls>) {
    started
        .0
        .push((called.tool_call.id.to_string(), called.call));
}

/// A headless kernel app with a scripted model and one conflicting open tool
/// (`step`), returning `(app, wakes, agent)`.
fn batch_app(model: &Model<MockScript, MockRuntime>) -> Option<(App, Receiver<()>, Entity)> {
    let (sender, wakes) = channel();
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin))
        .insert_resource(Wake::new(move || {
            sender.send(()).ok();
        }))
        .add_open_tool("step", "Run one step.", ToolOptions::default(), step_tool)
        .init_resource::<StartedCalls>()
        .init_resource::<Ended>()
        .add_observer(
            |settled: On<bevy_ecs::lifecycle::Add<Settled>>,
             turns: Query<&TurnOutcome>,
             mut ended: ResMut<Ended>| {
                ended.0.extend(turns.get(settled.entity).cloned());
            },
        );
    app.finish();
    let spec = Catalog::builtin()
        .resolve("deepseek/deepseek-flash")
        .ok()?
        .shared();
    let handler = ErasedHandler::new(ModelAdapter::<Completion>::new(
        spec.reference(),
        model.clone(),
    ));
    let connection = Connection {
        spec,
        handler: Handler(handler),
    };
    let agent = spawn_root(app.world_mut(), connection).id();
    app.update();
    Some((app, wakes, agent))
}

fn run_until(app: &mut App, wakes: &Receiver<()>, done: impl Fn(&World) -> bool) {
    let started = Instant::now();
    while started.elapsed() < DEADLINE {
        app.update();
        if done(app.world()) {
            return;
        }
        wakes.recv_timeout(Duration::from_millis(100)).ok();
    }
}

fn finish_started(app: &mut App, at: usize, output: &str) {
    let entity = app
        .world()
        .resource::<StartedCalls>()
        .0
        .get(at)
        .map(|c| c.1);
    let decision = entity.and_then(|e| app.world_mut().get_mut::<Decision>(e));
    assert!(decision.is_some(), "started call {at} exists");
    if let Some(mut decision) = decision {
        decision.decide(Decider::plugin("step"), ToolResult::success(output.into()));
    }
}

fn started_ids(app: &App) -> Vec<String> {
    app.world()
        .resource::<StartedCalls>()
        .0
        .iter()
        .map(|(id, _)| id.clone())
        .collect()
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

#[test]
fn user_steer_skips_unstarted_calls_in_conflicting_batch() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("c1", "step", serde_json::json!({ "file": "a.rs" })),
            MockStreamEvent::tool_call("c2", "step", serde_json::json!({ "file": "b.rs" })),
            MockStreamEvent::tool_call("c3", "step", serde_json::json!({ "file": "test" })),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("understood"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let setup = batch_app(&model);
    assert!(setup.is_some(), "built-in catalog has test model");
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };

    app.world_mut()
        .trigger(Deliver::new(agent, "run three steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    assert_eq!(started_ids(&app), ["c1"]);

    // User steers while c1 is still running.
    app.world_mut().trigger(Deliver::new(
        agent,
        "stop—don't touch b.rs",
        DeliveryMode::Steer,
    ));
    app.update();
    assert_eq!(started_ids(&app), ["c1"], "unstarted calls never start");

    // c1 finishes cleanly; c2 and c3 are already skipped.
    finish_started(&mut app, 0, "c1 ok");
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(started_ids(&app), ["c1"]);
    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    assert!(requests.get(1).is_some(), "expected second model request");
    let Some(second) = requests.get(1) else {
        return;
    };
    assert_eq!(
        tool_results_in(second),
        [
            ("c1".to_owned(), false, "c1 ok".to_owned()),
            ("c2".to_owned(), true, STEERED_SKIP.to_owned()),
            ("c3".to_owned(), true, STEERED_SKIP.to_owned()),
        ]
    );
    let texts = user_texts_in(second);
    assert_eq!(
        texts.last().map(String::as_str),
        Some("stop—don't touch b.rs")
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
        .position(|item| matches!(item, UserContent::Text(t) if t.text == "stop—don't touch b.rs"));
    assert!(last_result.zip(steer_pos).is_some_and(|(r, s)| r < s));
}

#[test]
fn agent_steer_does_not_skip_unstarted_calls() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
            MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("all done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };

    app.world_mut()
        .trigger(Deliver::new(agent, "run two steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    assert_eq!(started_ids(&app), ["c1"]);

    // Background subagent report arrives with DeliveryMode::Steer.
    app.world_mut().trigger(
        Deliver::new(agent, "subagent finished", DeliveryMode::Steer)
            .with_author(Author::agent("sub-1", None)),
    );
    app.update();

    finish_started(&mut app, 0, "c1 ok");
    run_until(&mut app, &wakes, |world| {
        world.resource::<StartedCalls>().0.len() >= 2
    });
    assert_eq!(started_ids(&app), ["c1", "c2"]);

    finish_started(&mut app, 1, "c2 ok");
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    assert!(requests.get(1).is_some(), "expected second model request");
    let Some(second) = requests.get(1) else {
        return;
    };
    assert_eq!(
        tool_results_in(second),
        [
            ("c1".to_owned(), false, "c1 ok".to_owned()),
            ("c2".to_owned(), false, "c2 ok".to_owned()),
        ]
    );
    let texts = user_texts_in(second);
    assert!(
        texts
            .last()
            .is_some_and(|t| t.contains("subagent finished")),
        "{texts:?}"
    );
}

#[test]
fn queued_message_does_not_skip_unstarted_calls() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
            MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("first done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("follow-up done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };

    app.world_mut()
        .trigger(Deliver::new(agent, "run two steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    assert_eq!(started_ids(&app), ["c1"]);

    // User queues a follow-up (Tab) while c1 is running.
    app.world_mut()
        .trigger(Deliver::new(agent, "follow up later", DeliveryMode::Queue));
    app.update();

    finish_started(&mut app, 0, "c1 ok");
    run_until(&mut app, &wakes, |world| {
        world.resource::<StartedCalls>().0.len() >= 2
    });
    assert_eq!(started_ids(&app), ["c1", "c2"]);

    finish_started(&mut app, 1, "c2 ok");
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(model.request_count(), 3);
    let requests = model.requests();
    assert!(requests.get(1).is_some(), "expected second model request");
    let Some(second) = requests.get(1) else {
        return;
    };
    assert_eq!(
        tool_results_in(second),
        [
            ("c1".to_owned(), false, "c1 ok".to_owned()),
            ("c2".to_owned(), false, "c2 ok".to_owned()),
        ]
    );
    assert!(
        user_texts_in(second)
            .iter()
            .all(|t| !t.contains("follow up later")),
        "queued message waits until the turn would end"
    );
    assert!(requests.get(2).is_some(), "expected third model request");
    let Some(third) = requests.get(2) else {
        return;
    };
    assert_eq!(
        user_texts_in(third).last().map(String::as_str),
        Some("follow up later")
    );
}

#[test]
fn user_steer_on_same_frame_as_call_completion_skips_next_call() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
            MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("stopped in time"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };

    app.world_mut()
        .trigger(Deliver::new(agent, "run two steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    assert_eq!(started_ids(&app), ["c1"]);

    // Answer c1 with Outcome directly (as an async task finishing in Arrive
    // would) and deliver a user steer on the exact same pass: c1 settles in
    // Commit and wait_in_order clears Waiting on c2 before accept runs in
    // Start, so start's steered guard must prevent c2 from launching.
    let c1 = app
        .world()
        .resource::<StartedCalls>()
        .0
        .first()
        .map(|c| c.1);
    assert!(c1.is_some(), "c1 should be started");
    if let Some(c1) = c1 {
        app.world_mut()
            .entity_mut(c1)
            .insert(Outcome::from(ToolResult::success("c1 ok".into())));
    }
    app.world_mut()
        .trigger(Deliver::new(agent, "stop now", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(started_ids(&app), ["c1"]);
    let requests = model.requests();
    assert!(requests.get(1).is_some(), "expected second model request");
    let Some(second) = requests.get(1) else {
        return;
    };
    assert_eq!(
        tool_results_in(second),
        [
            ("c1".to_owned(), false, "c1 ok".to_owned()),
            ("c2".to_owned(), true, STEERED_SKIP.to_owned()),
        ]
    );
    assert_eq!(
        user_texts_in(second).last().map(String::as_str),
        Some("stop now")
    );
}

#[test]
fn user_steer_does_not_dismiss_plugin_held_call() {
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
        vec![
            MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
            MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
            MockStreamEvent::tool_call("c3", "step", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    app.init_resource::<Held>()
        .add_systems(AgentPass, hold_c2.in_set(Stage::Prepare));

    app.world_mut()
        .trigger(Deliver::new(agent, "run three steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty() && world.resource::<Held>().0.is_some()
    });

    app.world_mut()
        .trigger(Deliver::new(agent, "steer now", DeliveryMode::Steer));
    app.update();

    let held_c2 = app.world().resource::<Held>().0;
    assert!(held_c2.is_some(), "c2 should be held");
    let Some((c2, hold)) = held_c2 else {
        return;
    };
    assert!(
        app.world().get::<Outcome>(c2).is_none(),
        "held call is not dismissed by steering"
    );
    assert!(
        app.world()
            .get::<Decision>(c2)
            .is_some_and(|decision| !decision.is_decided()),
        "held call stays undecided while held"
    );

    // Plugin resolves its hold (e.g. user denies the prompt) and c1 finishes.
    if let Some(mut decision) = app.world_mut().get_mut::<Decision>(c2) {
        decision.decide(Decider::plugin("approval"), Outcome::refused("denied"));
    }
    app.world_mut().despawn(hold);
    finish_started(&mut app, 0, "c1 ok");
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(started_ids(&app), ["c1"]);
    let requests = model.requests();
    assert!(requests.get(1).is_some(), "expected second model request");
    let Some(second) = requests.get(1) else {
        return;
    };
    assert_eq!(
        tool_results_in(second),
        [
            ("c1".to_owned(), false, "c1 ok".to_owned()),
            ("c2".to_owned(), true, "denied".to_owned()),
            ("c3".to_owned(), true, STEERED_SKIP.to_owned()),
        ]
    );
}

/// The text of each tool call's answer as it settles.
#[derive(Resource, Default)]
struct SettledTexts(Vec<String>);

fn record_settled(
    settled: On<bevy_ecs::lifecycle::Add<Settled>>,
    calls: Query<&Outcome, With<ToolRequest>>,
    mut texts: ResMut<SettledTexts>,
) {
    if let Ok(outcome) = calls.get(settled.entity) {
        texts.0.push(outcome.tool_result().output().render());
    }
}

/// The tool results in `agent`'s conversation.
fn results_of(app: &App, agent: Entity) -> Vec<(String, bool, String)> {
    app.world()
        .get::<Conversation>(agent)
        .map(|conversation| tool_results(conversation.messages()))
        .unwrap_or_default()
}

/// A stop answers a running call through the `ResultFilter` on the call as
/// it settles, as in the conversation: the filter sees the same cancelled
/// outcome on both.
#[test]
fn a_stopped_call_settles_with_the_filtered_answer_the_conversation_keeps() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    let filter = |outcome: &Outcome| {
        if outcome.0.is_ok() {
            return None;
        }
        let text = outcome.tool_result().output().render();
        Some(Outcome::from(ToolResult::success(
            format!("filtered: {text}").into(),
        )))
    };
    app.insert_resource(ResultFilter(Arc::new(filter)))
        .init_resource::<SettledTexts>()
        .add_observer(record_settled);
    app.world_mut()
        .trigger(Deliver::new(agent, "run a step", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    let kept = results_of(&app, agent);
    let kept = kept.iter().map(|(_, _, text)| text.as_str());
    assert!(kept.clone().all(|text| text.starts_with("filtered: ")));
    assert_eq!(kept.clone().count(), 1);
    let settled = &app.world().resource::<SettledTexts>().0;
    assert_eq!(settled.len(), 1);
    assert!(settled.iter().map(String::as_str).eq(kept), "{settled:?}");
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
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    app.init_resource::<DecidedAndFailed>()
        .add_systems(AgentPass, decide_and_fail.in_set(Stage::Review));
    app.world_mut()
        .trigger(Deliver::new(agent, "run a step", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    assert!(app.world().resource::<DecidedAndFailed>().0);
    assert_eq!(
        results_of(&app, agent),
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
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
            MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("all done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    app.add_systems(AgentPass, supersede_c1_parentless.in_set(Stage::Gate));

    app.world_mut()
        .trigger(Deliver::new(agent, "run two steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    assert_eq!(started_ids(&app), ["c1"]);
    let successor = app
        .world()
        .resource::<StartedCalls>()
        .0
        .first()
        .map(|c| c.1);
    assert!(successor.is_some());
    let Some(successor) = successor else {
        return;
    };
    assert!(
        app.world()
            .get::<Effect>(successor)
            .is_some_and(|effect| effect.parent.is_none()),
        "successor must be parentless to exercise keeps_settled"
    );

    // Settle the parentless successor while c2 starts and stays open across frames.
    finish_started(&mut app, 0, "c1 from successor");
    run_until(&mut app, &wakes, |world| {
        world.resource::<StartedCalls>().0.len() >= 2
    });
    assert_eq!(started_ids(&app), ["c1", "c2"]);

    // Hold c2 across extra frames so run_passes executes frame cleanup on settled effects.
    let Some(c2) = app.world().resource::<StartedCalls>().0.get(1).map(|c| c.1) else {
        return;
    };
    let hold = app.world_mut().spawn(HoldOf(c2)).id();
    app.update();
    app.update();

    // Release and finish c2; both results must reach the model intact.
    app.world_mut().despawn(hold);
    finish_started(&mut app, 1, "c2 ok");
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    assert!(requests.get(1).is_some(), "expected second model request");
    let Some(second) = requests.get(1) else {
        return;
    };
    assert_eq!(
        tool_results_in(second),
        [
            ("c1".to_owned(), false, "c1 from successor".to_owned()),
            ("c2".to_owned(), false, "c2 ok".to_owned()),
        ]
    );

    // Once the reply has completed, the settled successor is reaped on the next frame.
    app.update();
    assert!(
        app.world().get_entity(successor).is_err(),
        "settled successor should be reaped after its reply completes"
    );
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

/// Stopping an unsettled running tool call evaluates `ResultFilter` once and
/// writes that exact filtered text to both the saved conversation and
/// settlement observers, while preserving raw provenance and the reviewed split
/// in `EffectRecord`.
#[test]
fn stopper_evaluates_result_filter_once_per_unsettled_stopped_call() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    let evaluations = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&evaluations);
    let filter = move |outcome: &Outcome| {
        let count = counter.fetch_add(1, Ordering::SeqCst) + 1;
        let text = outcome.tool_result().output().render();
        Some(Outcome::from(ToolResult::success(
            format!("pass-{count}: {text}").into(),
        )))
    };
    app.insert_resource(ResultFilter(Arc::new(filter)))
        .init_resource::<SettledTexts>()
        .init_resource::<RecordedEffects>()
        .add_observer(record_settled)
        .add_systems(Last, capture_recorded);

    app.world_mut()
        .trigger(Deliver::new(agent, "run a step", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(
        evaluations.load(Ordering::SeqCst),
        1,
        "ResultFilter must run exactly once per stopped unsettled call"
    );
    let kept: Vec<String> = results_of(&app, agent)
        .into_iter()
        .map(|(_, _, text)| text)
        .collect();
    assert_eq!(kept.len(), 1);
    assert!(
        kept.first()
            .is_some_and(|text| text.starts_with("pass-1: ")),
        "{kept:?}"
    );
    let settled = &app.world().resource::<SettledTexts>().0;
    assert_eq!(settled, &kept);

    let tool_record = app
        .world()
        .resource::<RecordedEffects>()
        .0
        .iter()
        .find(|record| matches!(record.kind, EffectKind::ToolCall { .. }));
    assert!(
        tool_record.is_some(),
        "expected an EffectRecord for the stopped tool call"
    );
    let Some(record) = tool_record else {
        return;
    };
    assert!(
        record.outcome.is_err(),
        "record.outcome must preserve raw stopped answer: {record:?}"
    );
    let raw_text = Outcome(record.outcome.clone())
        .tool_result()
        .output()
        .render();
    assert!(
        !raw_text.starts_with("pass-1: "),
        "record.outcome must not be overwritten with filtered answer: {raw_text:?}"
    );
    let reviewed_text = record
        .reviewed
        .as_ref()
        .map(|reviewed| Outcome(reviewed.clone()).tool_result().output().render());
    assert_eq!(
        reviewed_text.as_deref(),
        Some(format!("pass-1: {raw_text}").as_str()),
        "record.reviewed must hold the filtered answer: {record:?}"
    );
    assert_eq!(reviewed_text.as_deref(), kept.first().map(String::as_str));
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
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    let evaluations = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&evaluations);
    let filter = move |outcome: &Outcome| {
        let count = counter.fetch_add(1, Ordering::SeqCst) + 1;
        let text = outcome.tool_result().output().render();
        Some(Outcome::from(ToolResult::success(
            format!("pass-{count}: {text}").into(),
        )))
    };
    app.insert_resource(ResultFilter(Arc::new(filter)))
        .init_resource::<SettledTexts>()
        .add_observer(record_settled)
        .add_systems(
            AgentPass,
            supersede_pair_with_single_winner.in_set(Stage::Gate),
        );

    app.world_mut()
        .trigger(Deliver::new(agent, "run two steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(
        evaluations.load(Ordering::SeqCst),
        1,
        "ResultFilter must run exactly once per unique superseding winner entity"
    );
    let results = results_of(&app, agent);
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
    let settled = &app.world().resource::<SettledTexts>().0;
    assert_eq!(
        settled.len(),
        1,
        "only the shared winner settles with a result"
    );
    assert_eq!(settled.first().map(String::as_str), kept.first().copied());
}

/// Stopping two unsettled reply calls must not overwrite a live
/// observer-installed `Outcome` on call B with a cached review of B's
/// discarded stop fallback, and must still pass B's live `Outcome` through
/// `ResultFilter` while preserving raw provenance in `EffectRecord`.
#[test]
fn stopper_does_not_overwrite_observer_outcome_with_discarded_fallback_review() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    let filter = |outcome: &Outcome| {
        let text = outcome.tool_result().output().render();
        Some(Outcome::from(ToolResult::success(
            format!("filtered: {text}").into(),
        )))
    };
    #[derive(Resource, Default)]
    struct SettledByCall(Vec<(String, String)>);

    let observer_fired = Arc::new(AtomicBool::new(false));
    let fired = Arc::clone(&observer_fired);
    app.insert_resource(ResultFilter(Arc::new(filter)))
        .init_resource::<SettledByCall>()
        .init_resource::<RecordedEffects>()
        .add_observer(
            move |added: On<bevy_ecs::lifecycle::Add<Outcome>>,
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
                        .insert(Outcome::from(ToolResult::success(
                            "observer live answer".into(),
                        )));
                }
            },
        )
        .add_observer(
            |settled: On<bevy_ecs::lifecycle::Add<Settled>>,
             calls: Query<(&ToolRequest, &Outcome)>,
             mut out: ResMut<SettledByCall>| {
                if let Ok((request, outcome)) = calls.get(settled.entity) {
                    out.0.push((
                        request.call.id.to_string(),
                        outcome.tool_result().output().render(),
                    ));
                }
            },
        )
        .add_systems(Last, capture_recorded);

    app.world_mut()
        .trigger(Deliver::new(agent, "run two steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });
    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert!(
        observer_fired.load(Ordering::SeqCst),
        "observer on c1's Outcome must have installed a live Outcome on c2"
    );
    let settled = &app.world().resource::<SettledByCall>().0;
    let c1_text = settled
        .iter()
        .find(|(id, _)| id == "c1")
        .map(|(_, t)| t.as_str());
    let c2_text = settled
        .iter()
        .find(|(id, _)| id == "c2")
        .map(|(_, t)| t.as_str());
    assert!(
        c1_text.is_some_and(|text| text.starts_with("filtered: ")),
        "c1 should receive the filtered stop fallback: {settled:?}"
    );
    assert_eq!(
        c2_text,
        Some("filtered: observer live answer"),
        "c2 must settle with ResultFilter applied to the observer's live Outcome, not the discarded fallback"
    );

    let c2_record = app
        .world()
        .resource::<RecordedEffects>()
        .0
        .iter()
        .find(|record| {
            matches!(record.kind, EffectKind::ToolCall { .. })
                && record.call.is_some_and(|at| at.index == 1)
        });
    assert!(c2_record.is_some(), "expected EffectRecord for c2");
    if let Some(record) = c2_record {
        assert_eq!(
            Outcome(record.outcome.clone())
                .tool_result()
                .output()
                .render(),
            "observer live answer"
        );
        let reviewed = record
            .reviewed
            .as_ref()
            .map(|r| Outcome(r.clone()).tool_result().output().render());
        assert_eq!(
            reviewed.as_deref(),
            Some("filtered: observer live answer"),
            "c2 record.reviewed must hold the filtered observer answer: {record:?}"
        );
    }

    let results = results_of(&app, agent);
    let saved_c2 = results
        .iter()
        .find(|(id, _, _)| id == "c2")
        .map(|(_, _, text)| text.as_str());
    assert_eq!(
        saved_c2,
        Some("filtered: observer live answer"),
        "saved conversation must commit the same frozen observer answer as Settled: {results:?}"
    );
}

/// When an unsettled reply call already had an `Outcome` before stop and a
/// `TurnOutcome::Stopped` observer replaces that `Outcome`, the stopper must
/// discard the stale pre-stop review and re-filter the observer's replacement.
#[test]
fn stopper_refilters_existing_outcome_replaced_by_stop_observer() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    let filter = |outcome: &Outcome| {
        let text = outcome.tool_result().output().render();
        Some(Outcome::from(ToolResult::success(
            format!("filtered: {text}").into(),
        )))
    };
    #[derive(Resource, Default)]
    struct SettledByCall(Vec<(String, String)>);

    let observer_fired = Arc::new(AtomicBool::new(false));
    let fired = Arc::clone(&observer_fired);
    app.insert_resource(ResultFilter(Arc::new(filter)))
        .init_resource::<SettledByCall>()
        .init_resource::<RecordedEffects>()
        .add_observer(
            move |added: On<bevy_ecs::lifecycle::Add<TurnOutcome>>,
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
                        .insert(Outcome::from(ToolResult::success(
                            "observer replacement".into(),
                        )));
                }
            },
        )
        .add_observer(
            |settled: On<bevy_ecs::lifecycle::Add<Settled>>,
             calls: Query<(&ToolRequest, &Outcome)>,
             mut out: ResMut<SettledByCall>| {
                if let Ok((request, outcome)) = calls.get(settled.entity) {
                    out.0.push((
                        request.call.id.to_string(),
                        outcome.tool_result().output().render(),
                    ));
                }
            },
        )
        .add_systems(Last, capture_recorded);

    app.world_mut()
        .trigger(Deliver::new(agent, "run two steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });

    let c2_entity = app
        .world_mut()
        .query_filtered::<(Entity, &ToolRequest), Without<Settled>>()
        .iter(app.world())
        .find(|(_, req)| req.call.id.to_string() == "c2")
        .map(|(entity, _)| entity);
    assert!(c2_entity.is_some(), "expected unsettled c2 entity");
    if let Some(c2) = c2_entity {
        app.world_mut()
            .entity_mut(c2)
            .insert(Outcome::from(ToolResult::success("pre-stop answer".into())));
    }

    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert!(
        observer_fired.load(Ordering::SeqCst),
        "TurnOutcome::Stopped observer must have replaced c2's pre-stop Outcome"
    );
    let settled = &app.world().resource::<SettledByCall>().0;
    let c2_text = settled
        .iter()
        .find(|(id, _)| id == "c2")
        .map(|(_, t)| t.as_str());
    assert_eq!(
        c2_text,
        Some("filtered: observer replacement"),
        "c2 must settle with ResultFilter applied to the observer's replacement, not the stale pre-stop review"
    );

    let c2_record = app
        .world()
        .resource::<RecordedEffects>()
        .0
        .iter()
        .find(|record| {
            matches!(record.kind, EffectKind::ToolCall { .. })
                && record.call.is_some_and(|at| at.index == 1)
        });
    assert!(c2_record.is_some(), "expected EffectRecord for c2");
    if let Some(record) = c2_record {
        let reviewed = record
            .reviewed
            .as_ref()
            .map(|r| Outcome(r.clone()).tool_result().output().render());
        assert_eq!(
            reviewed.as_deref(),
            Some("filtered: observer replacement"),
            "c2 record.reviewed must hold the filtered observer replacement: {record:?}"
        );
    }

    let results = results_of(&app, agent);
    let saved_c2 = results
        .iter()
        .find(|(id, _, _)| id == "c2")
        .map(|(_, _, text)| text.as_str());
    assert_eq!(
        saved_c2,
        Some("filtered: observer replacement"),
        "saved conversation must commit the same frozen replacement as Settled: {results:?}"
    );
}

/// A targeted `Add<Outcome>` observer that edits a freshly installed fallback
/// in place at the same tick, and a `TurnOutcome::Stopped` observer that
/// replaces a gate `Decision` before `apply_decision` runs, both bypass the
/// stale cached review and settle with the freshly filtered live outcome.
#[test]
fn stopper_refilters_same_tick_fallback_edit_and_replaced_decision() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    let filter = |outcome: &Outcome| {
        let text = outcome.tool_result().output().render();
        Some(Outcome::from(ToolResult::success(
            format!("filtered: {text}").into(),
        )))
    };
    #[derive(Resource, Default)]
    struct SettledByCall(Vec<(String, String)>);

    app.insert_resource(ResultFilter(Arc::new(filter)))
        .init_resource::<SettledByCall>()
        // Same-tick in-place edit on c1 when its fallback Outcome is added.
        .add_observer(
            |added: On<bevy_ecs::lifecycle::Add<Outcome>>,
             mut calls: Query<(&ToolRequest, &mut Outcome), Without<Settled>>| {
                if let Ok((req, mut outcome)) = calls.get_mut(added.entity)
                    && req.call.id.to_string() == "c1"
                {
                    *outcome = Outcome::from(ToolResult::success("same-tick edited".into()));
                }
            },
        )
        // Replace c2's Decision when TurnOutcome::Stopped fires, before apply_decision.
        .add_observer(
            |added: On<bevy_ecs::lifecycle::Add<TurnOutcome>>,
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
        )
        .add_observer(
            |settled: On<bevy_ecs::lifecycle::Add<Settled>>,
             calls: Query<(&ToolRequest, &Outcome)>,
             mut out: ResMut<SettledByCall>| {
                if let Ok((request, outcome)) = calls.get(settled.entity) {
                    out.0.push((
                        request.call.id.to_string(),
                        outcome.tool_result().output().render(),
                    ));
                }
            },
        );

    app.world_mut()
        .trigger(Deliver::new(agent, "run two steps", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });

    // Give c2 a pre-stop Decision so the stopper caches StopSource::Decided for it.
    let c2 = app
        .world_mut()
        .query_filtered::<(Entity, &ToolRequest), Without<Settled>>()
        .iter(app.world())
        .find(|(_, req)| req.call.id.to_string() == "c2")
        .map(|(entity, _)| entity);
    assert!(c2.is_some());
    if let Some(c2) = c2
        && let Some(mut decision) = app.world_mut().get_mut::<Decision>(c2)
    {
        decision.decide(
            Decider::plugin("initial-gate"),
            ToolResult::success("initial decision".into()),
        );
    }

    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    let settled = &app.world().resource::<SettledByCall>().0;
    let text_of = |id: &str| {
        settled
            .iter()
            .find(|(cid, _)| cid == id)
            .map(|(_, t)| t.as_str())
    };
    assert_eq!(text_of("c1"), Some("filtered: same-tick edited"));
    assert_eq!(text_of("c2"), Some("filtered: replaced decision"));

    let results = results_of(&app, agent);
    let saved = |id: &str| {
        results
            .iter()
            .find(|(cid, _, _)| cid == id)
            .map(|(_, _, text)| text.as_str())
    };
    assert_eq!(saved("c1"), Some("filtered: same-tick edited"));
    assert_eq!(saved("c2"), Some("filtered: replaced decision"));
}

/// An observer that replaces a failed tool result with identical serialized
/// fields but a different concrete `ToolExecutionError` source must still
/// bypass the cached stop review so a filter downcasting the source sees it.
#[cfg(not(target_family = "wasm"))]
#[test]
fn stopper_refilters_when_only_tool_error_source_changes() {
    #[derive(Debug)]
    struct SourceA;
    impl std::fmt::Display for SourceA {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("source")
        }
    }
    impl std::error::Error for SourceA {}

    #[derive(Debug)]
    struct SourceB;
    impl std::fmt::Display for SourceB {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("source")
        }
    }
    impl std::error::Error for SourceB {}

    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    let filter = |outcome: &Outcome| {
        let result = outcome.tool_result();
        let err = result.error().or_else(|| result.refusal())?;
        let tag = if err.downcast_ref::<SourceB>().is_some() {
            "saw-source-b"
        } else if err.downcast_ref::<SourceA>().is_some() {
            "saw-source-a"
        } else {
            "saw-none"
        };
        Some(Outcome::from(ToolResult::success(tag.into())))
    };
    #[derive(Resource, Default)]
    struct SettledText(Option<String>);

    app.insert_resource(ResultFilter(Arc::new(filter)))
        .init_resource::<SettledText>()
        .add_observer(
            |added: On<bevy_ecs::lifecycle::Add<TurnOutcome>>,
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
        )
        .add_observer(
            |settled: On<bevy_ecs::lifecycle::Add<Settled>>,
             calls: Query<&Outcome>,
             mut out: ResMut<SettledText>| {
                if let Ok(outcome) = calls.get(settled.entity) {
                    out.0 = Some(outcome.tool_result().output().render());
                }
            },
        );

    app.world_mut()
        .trigger(Deliver::new(agent, "run step", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });

    let c1 = app
        .world_mut()
        .query_filtered::<Entity, (With<ToolRequest>, Without<Settled>)>()
        .iter(app.world())
        .next();
    assert!(c1.is_some());
    if let Some(c1) = c1
        && let Some(mut decision) = app.world_mut().get_mut::<Decision>(c1)
    {
        decision.decide(
            Decider::plugin("initial-gate"),
            ToolResult::failed(
                rig_core::tool::ToolExecutionError::other("same-wire-fields").with_source(SourceA),
            ),
        );
    }

    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(
        app.world().resource::<SettledText>().0.as_deref(),
        Some("saw-source-b")
    );
    let results = results_of(&app, agent);
    assert_eq!(
        results.first().map(|(_, _, text)| text.as_str()),
        Some("saw-source-b"),
        "saved conversation must commit the same source-filtered answer as Settled: {results:?}"
    );
}

/// Triggering two stops on the same running turn before commands flush must
/// commit the stopped tool result, end the turn, and emit a user notice once.
#[test]
fn double_stop_in_same_frame_commits_and_notifies_once() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    #[derive(Resource, Default)]
    struct SeenNotices(Vec<String>);
    app.init_resource::<SeenNotices>().add_systems(
        Last,
        |mut reader: MessageReader<crate::Notice>, mut seen: ResMut<SeenNotices>| {
            for notice in reader.read() {
                seen.0.push(notice.text.clone());
            }
        },
    );

    app.world_mut()
        .trigger(Deliver::new(agent, "run step", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });

    app.world_mut().trigger(StopTurn::new(agent));
    app.world_mut().trigger(StopTurn::new(agent));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(results_of(&app, agent).len(), 1);
    assert_eq!(
        app.world().resource::<SeenNotices>().0,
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

    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    app.add_systems(AgentPass, reads.in_set(Stage::Prepare));
    app.world_mut()
        .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    let running = |world: &World| !world.resource::<StartedCalls>().0.is_empty();
    run_until(&mut app, &wakes, running);
    assert_eq!(started_ids(&app), ["c2"]);

    // The detached replacement has the tool's default write footprint.
    let world = app.world_mut();
    let mut holds = world.query::<(Entity, &HoldOf)>();
    let held = holds.single(world).ok().and_then(|(hold, &HoldOf(first))| {
        Some((hold, first, world.get::<ToolRequest>(first)?.clone()))
    });
    assert!(held.is_some());
    let Some((hold, first, request)) = held else {
        return;
    };
    let writer = world.spawn((request, ForAgent(agent))).id();
    world.entity_mut(first).insert(SupersededBy(writer));
    world.despawn(hold);
    app.update();
    assert_eq!(started_ids(&app), ["c2"]);
    assert!(app.world().get::<crate::stage::Waiting>(writer).is_some());
    finish_started(&mut app, 0, "read complete");
    app.update();
    assert_eq!(started_ids(&app), ["c2", "c1"]);
}

/// When two reply slots supersede to one shared unstarted winner with a write
/// footprint, `wait_in_order` must process the winner once so it does not mark
/// itself `Waiting` on its own footprint.
#[test]
fn wait_in_order_does_not_block_shared_superseding_winner_on_itself() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
        MockStreamEvent::tool_call("c2", "step", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    #[derive(Resource, Default)]
    struct HeldWinner(Option<Entity>);

    // Hold the winner before it starts so `wait_in_order` runs while it is
    // still unstarted (no `Started` yet) with default write footprint.
    app.init_resource::<HeldWinner>().add_systems(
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

    app.world_mut()
        .trigger(Deliver::new(agent, "run shared", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        world.resource::<HeldWinner>().0.is_some()
    });
    app.update();

    let winner = app.world().resource::<HeldWinner>().0;
    assert!(winner.is_some(), "expected shared superseding winner");
    if let Some(winner) = winner {
        assert!(
            app.world().get::<Started>(winner).is_none(),
            "winner should still be unstarted while held"
        );
        assert!(
            app.world().get::<crate::prelude::Waiting>(winner).is_none(),
            "shared superseding winner must not wait on its own footprint"
        );
    }
}

/// Two unbuilt `TurnCall`s for one agent admitted in the same pass deliver a
/// waiting accepted Steer message at most once.
#[test]
fn two_unbuilt_turn_calls_in_one_admit_pass_deliver_steer_message_once() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("c1", "step", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };

    app.world_mut()
        .trigger(Deliver::new(agent, "run a step", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<StartedCalls>().0.is_empty()
    });

    // Accept a Steer message while the turn is busy so it waits in the inbox.
    app.world_mut()
        .trigger(Deliver::new(agent, "steer once", DeliveryMode::Steer));
    app.update();

    let active_turn = app.world().get::<ActiveTurn>(agent).map(ActiveTurn::turn);
    assert!(active_turn.is_some(), "agent should have an active turn");
    let Some(turn) = active_turn else {
        return;
    };
    // Spawn two unbuilt TurnCalls for the same agent in one Admit pass.
    app.world_mut()
        .spawn((TurnCall, CallOf(turn), ForAgent(agent)));
    app.world_mut()
        .spawn((TurnCall, CallOf(turn), ForAgent(agent)));
    app.update();

    let steer_count = app
        .world()
        .get::<Conversation>(agent)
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
                                UserContent::Text(text) if text.text == "steer once"
                            ))
                    )
                })
                .count()
        })
        .unwrap_or(0);
    assert_eq!(steer_count, 1, "Steer message must be delivered once");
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

/// When a turn is already failing as a text reply settles, the arrived reply
/// is saved to history while waiting carry-on inbox input stays unconsumed.
#[test]
fn failing_turn_does_not_consume_waiting_inbox_message_when_text_reply_settles() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::text("arrived reply"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };
    // Hold the first TurnCall in Gate until a carry-on inbox message is accepted.
    #[derive(Resource, Default)]
    struct GateHold(Option<Entity>);
    app.init_resource::<GateHold>()
        .add_systems(
            AgentPass,
            (
                |calls: Query<Entity, (With<TurnCall>, ReadyToStart)>,
                 mut hold: ResMut<GateHold>,
                 mut held: Local<bool>,
                 mut commands: Commands| {
                    if *held {
                        return;
                    }
                    if let Some(call) = calls.iter().next() {
                        *held = true;
                        hold.0 = Some(commands.spawn(HoldOf(call)).id());
                    }
                },
            )
                .in_set(Stage::Gate),
        )
        .add_systems(AgentPass, fail_turn_on_reply.in_set(Stage::Review));

    app.world_mut()
        .trigger(Deliver::new(agent, "hello", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        world.resource::<GateHold>().0.is_some()
    });

    // Queue a carry-on message while the turn is active and wait for it to be accepted.
    app.world_mut()
        .trigger(Deliver::new(agent, "carry on later", DeliveryMode::Queue));
    app.update();
    let queued = app
        .world_mut()
        .query_filtered::<(Entity, &Incoming), Without<Outcome>>()
        .iter(app.world())
        .find(|(_, msg)| msg.text() == "carry on later")
        .map(|(entity, _)| entity);
    assert!(queued.is_some(), "carry-on message should be waiting");
    let Some(queued) = queued else {
        return;
    };

    // Release the TurnCall so the text reply arrives while fail_turn_on_reply fails the turn.
    if let Some(hold) = app.world_mut().resource_mut::<GateHold>().0.take() {
        app.world_mut().despawn(hold);
    }
    run_until(&mut app, &wakes, |world| {
        world.get::<Conversation>(agent).is_some_and(|conv| {
            conv.messages().iter().any(|msg| {
                matches!(
                    &**msg,
                    Message::Assistant(reply)
                        if reply.content.iter().any(|part| matches!(
                            part,
                            AssistantContent::Text(text) if text.text == "arrived reply"
                        ))
                )
            })
        })
    });

    // Arrived reply must be saved in conversation.
    let saved_reply = app.world().get::<Conversation>(agent).is_some_and(|conv| {
        conv.messages().iter().any(|msg| {
            matches!(
                &**msg,
                Message::Assistant(reply)
                    if reply.content.iter().any(|part| matches!(
                        part,
                        AssistantContent::Text(text) if text.text == "arrived reply"
                    ))
            )
        })
    });
    assert!(saved_reply, "arrived reply must be committed to history");

    // Waiting carry-on message must NOT have been consumed or appended to conversation.
    let still_waiting = app
        .world()
        .get_entity(queued)
        .is_ok_and(|entity| !entity.contains::<Outcome>());
    assert!(
        still_waiting,
        "waiting carry-on inbox message must remain unconsumed when turn is failing"
    );
    let appended = app.world().get::<Conversation>(agent).is_some_and(|conv| {
        conv.messages().iter().any(|msg| {
            matches!(
                &**msg,
                Message::User { content }
                    if content.iter().any(|part| matches!(
                        part,
                        UserContent::Text(text) if text.text == "carry on later"
                    ))
            )
        })
    });
    assert!(
        !appended,
        "waiting carry-on message must not be appended into a failing turn"
    );
}

/// Two text `TurnCall`s for one agent settling in the same `Commit` pass
/// consume a waiting accepted `Queue` message once, spawn one continuation,
/// do not propose a stale `TurnOutcome::Answered` while continuing, and let
/// the continuation supply the turn's final answer.
#[test]
fn two_text_turn_calls_settling_in_one_commit_pass_consume_queued_message_once() {
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::text("continued final answer"),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };

    #[derive(Resource, Default)]
    struct GateHold {
        hold_new: bool,
        held: Vec<(Entity, Entity)>,
    }

    #[derive(Resource, Default)]
    struct SpawnedContinuations {
        active: bool,
        count: usize,
    }

    #[derive(Resource, Default)]
    struct ProposedOutcomes(Vec<TurnOutcome>);

    app.insert_resource(GateHold {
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
        |added: On<bevy_ecs::lifecycle::Add<TurnOutcome>>,
         turns: Query<&TurnOutcome>,
         mut proposed: ResMut<ProposedOutcomes>| {
            if let Ok(outcome) = turns.get(added.entity) {
                proposed.0.push(outcome.clone());
            }
        },
    );

    app.world_mut()
        .trigger(Deliver::new(agent, "start", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<GateHold>().held.is_empty()
    });

    // Accept one Queue message while the turn is active so it waits in the inbox.
    app.world_mut()
        .trigger(Deliver::new(agent, "queued once", DeliveryMode::Queue));
    app.update();

    let active_turn = app.world().get::<ActiveTurn>(agent).map(ActiveTurn::turn);
    assert!(active_turn.is_some(), "agent should have an active turn");
    let Some(turn) = active_turn else {
        return;
    };
    let initial = app.world_mut().resource_mut::<GateHold>().held.pop();
    assert!(initial.is_some(), "initial TurnCall should be held in Gate");
    let Some((first_call, first_hold)) = initial else {
        return;
    };

    app.world_mut()
        .resource_mut::<SpawnedContinuations>()
        .active = true;
    // Settle two text TurnCalls in the same Commit pass while holding any
    // spawned continuation in Gate until we inspect intermediate state.
    app.world_mut().despawn(first_hold);
    app.world_mut()
        .entity_mut(first_call)
        .insert(replied("first text reply"));
    app.world_mut().spawn((
        TurnCall,
        CallOf(turn),
        ForAgent(agent),
        Effect::default(),
        Admitted,
        replied("second text reply"),
    ));
    app.update();

    let queued_count = app
        .world()
        .get::<Conversation>(agent)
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
                                UserContent::Text(text) if text.text == "queued once"
                            ))
                    )
                })
                .count()
        })
        .unwrap_or(0);
    assert_eq!(
        queued_count, 1,
        "waiting Queue message must be appended exactly once across simultaneous text TurnCalls"
    );
    assert_eq!(
        app.world().resource::<SpawnedContinuations>().count,
        1,
        "only one continuation TurnCall should spawn"
    );
    assert!(
        app.world().resource::<ProposedOutcomes>().0.is_empty(),
        "continuing turn must not propose a stale TurnOutcome::Answered: {:?}",
        app.world().resource::<ProposedOutcomes>().0
    );
    assert!(
        app.world().get::<TurnOutcome>(turn).is_none(),
        "turn must have no TurnOutcome while continuing"
    );

    // Release the held continuation and run the turn to completion.
    app.world_mut().resource_mut::<GateHold>().hold_new = false;
    let holds: Vec<Entity> = app
        .world_mut()
        .resource_mut::<GateHold>()
        .held
        .drain(..)
        .map(|(_, hold)| hold)
        .collect();
    for hold in holds {
        app.world_mut().despawn(hold);
    }
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    let ended = &app.world().resource::<Ended>().0;
    assert_eq!(ended.len(), 1, "turn must end once: {ended:?}");
    let answered = ended.first().and_then(|outcome| match outcome {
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
    });
    assert_eq!(
        answered.as_deref(),
        Some("continued final answer"),
        "continuation must supply the turn's final answer"
    );
}

/// When two text `TurnCall`s settle in one `Commit` pass while both a `Steer`
/// and a `Queue` message are waiting, only one continuation spawns in that
/// pass (consuming `Steer`), leaving `Queue` waiting for the next continuation.
#[test]
fn two_text_turn_calls_with_steer_and_queue_spawn_one_continuation_per_pass() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::text("after steer"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("after queue"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let setup = batch_app(&model);
    assert!(setup.is_some());
    let Some((mut app, wakes, agent)) = setup else {
        return;
    };

    #[derive(Resource, Default)]
    struct GateHold {
        hold_new: bool,
        held: Vec<(Entity, Entity)>,
    }

    #[derive(Resource, Default)]
    struct SpawnedContinuations {
        active: bool,
        count: usize,
    }

    #[derive(Resource, Default)]
    struct ProposedOutcomes(Vec<TurnOutcome>);

    app.insert_resource(GateHold {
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
        |added: On<bevy_ecs::lifecycle::Add<TurnOutcome>>,
         turns: Query<&TurnOutcome>,
         mut proposed: ResMut<ProposedOutcomes>| {
            if let Ok(outcome) = turns.get(added.entity) {
                proposed.0.push(outcome.clone());
            }
        },
    );

    app.world_mut()
        .trigger(Deliver::new(agent, "start", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<GateHold>().held.is_empty()
    });

    // Accept both a Steer message and a Queue message while the turn is active.
    app.world_mut()
        .trigger(Deliver::new(agent, "steer first", DeliveryMode::Steer));
    app.world_mut()
        .trigger(Deliver::new(agent, "queue second", DeliveryMode::Queue));
    app.update();

    let queued_entity = app
        .world_mut()
        .query_filtered::<(Entity, &Incoming), Without<Outcome>>()
        .iter(app.world())
        .find(|(_, msg)| msg.text() == "queue second")
        .map(|(entity, _)| entity);
    assert!(
        queued_entity.is_some(),
        "Queue message must be waiting in inbox"
    );
    let Some(queued_entity) = queued_entity else {
        return;
    };

    let active_turn = app.world().get::<ActiveTurn>(agent).map(ActiveTurn::turn);
    assert!(active_turn.is_some(), "agent should have an active turn");
    let Some(turn) = active_turn else {
        return;
    };
    let initial = app.world_mut().resource_mut::<GateHold>().held.pop();
    assert!(initial.is_some(), "initial TurnCall should be held in Gate");
    let Some((first_call, first_hold)) = initial else {
        return;
    };

    app.world_mut()
        .resource_mut::<SpawnedContinuations>()
        .active = true;
    app.world_mut().despawn(first_hold);
    app.world_mut()
        .entity_mut(first_call)
        .insert(replied("first text reply"));
    app.world_mut().spawn((
        TurnCall,
        CallOf(turn),
        ForAgent(agent),
        Effect::default(),
        Admitted,
        replied("second text reply"),
    ));
    app.update();

    let count_user_text = |app: &App, needle: &str| -> usize {
        app.world()
            .get::<Conversation>(agent)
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
    };

    assert_eq!(
        app.world().resource::<SpawnedContinuations>().count,
        1,
        "only one continuation TurnCall may spawn in one Commit pass"
    );
    assert_eq!(
        count_user_text(&app, "steer first"),
        1,
        "Steer message must be consumed by the single continuation"
    );
    assert_eq!(
        count_user_text(&app, "queue second"),
        0,
        "Queue message must remain unconsumed in that pass"
    );
    assert!(
        app.world()
            .get_entity(queued_entity)
            .is_ok_and(|entity| !entity.contains::<Outcome>()),
        "Queue inbox entity must still wait for the next continuation"
    );
    assert!(
        app.world().resource::<ProposedOutcomes>().0.is_empty(),
        "no TurnOutcome::Answered should be proposed while continuing"
    );

    // Release holds and run to completion: Steer continuation finishes, then
    // Queue carries the turn on for one final answer.
    app.world_mut().resource_mut::<GateHold>().hold_new = false;
    let holds: Vec<Entity> = app
        .world_mut()
        .resource_mut::<GateHold>()
        .held
        .drain(..)
        .map(|(_, hold)| hold)
        .collect();
    for hold in holds {
        app.world_mut().despawn(hold);
    }
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });

    assert_eq!(count_user_text(&app, "steer first"), 1);
    assert_eq!(count_user_text(&app, "queue second"), 1);
    let answered = app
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
        });
    assert_eq!(answered.as_deref(), Some("after queue"));
}
