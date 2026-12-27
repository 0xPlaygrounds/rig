//! The kernel on its own: a headless app with Bevy's task pools, the agent
//! runtime and its session journal, and nothing else: no effect log. A
//! scripted model asks for one tool call, then answers; every call is
//! recorded as it settles, with ids after the ones given; a second app on the same store gets the
//! conversation back; a failed call is sent again once its backoff passed
//! on Bevy's clock; a reasoning setting the model does not take is reset;
//! a plugin's saved component changed on the exit frame is saved; a
//! stopped tool is dropped at once unless it holds a cleanup guard, and
//! then drains until it finishes, a second stop, or its grace passed.
//! Only rig-ecs's public API is used, as a third-party plugin would.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use bevy_ecs::message::Messages;
use bevy_time::TimeUpdateStrategy;
use rig_core::Model;
use rig_core::completion::{Message, Reasoning, Section, ToolDefinition};
use rig_core::effect::{EffectId, HandlerKey, tool_key};
use rig_core::message::{ToolFunction, ToolName, UserContent};
use rig_core::providers::registry::ConnectOptions;
use rig_core::serve::ErasedHandler;
use rig_core::serve::adapters::ToolAdapter;
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent, SilentStreamingClient};
use rig_ecs::effects::Effects;
use rig_ecs::prelude::*;
use rig_ecs::session_log::SessionStore;
use rig_memory::MemoryStore;
use serde::Deserialize;

use crate::common::{
    Ended, Written, a_turn_ended, advance, answer, answered_text, connection, kernel_app as kernel,
    messages, need, need_ok, overloaded, records, run_until_wake as run_until, test_tool, tick,
};

/// Adds two numbers, counting its calls.
struct Add(Arc<AtomicU32>);

#[derive(Deserialize)]
struct AddArgs {
    a: i64,
    b: i64,
}

test_tool!(
    Add,
    name = "add",
    desc = "Adds two integers.",
    args = AddArgs,
    output = i64,
    params = serde_json::json!({
        "type": "object",
        "properties": { "a": { "type": "integer" }, "b": { "type": "integer" } },
        "required": ["a", "b"],
    }),
    call(self, _, args) => {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(args.a + args.b)
    }
);

/// An agent of `app` on `model`.
fn connected(app: &mut App, model: &Model<MockScript, MockRuntime>) -> Option<Entity> {
    let connection = connection(model)?;
    Some(spawn_root(app.world_mut(), connection).id())
}

fn ask(app: &mut App, agent: Entity) {
    // The first frame restores the (empty) session and starts the journal.
    app.update();
    app.world_mut()
        .trigger(Deliver::new(agent, "What is 2 + 3?", DeliveryMode::Steer));
}

/// The agents of `app`, with their ids.
fn agents(app: &mut App) -> Vec<(Entity, AgentId)> {
    let mut agents = app
        .world_mut()
        .query_filtered::<(Entity, &AgentId), With<Agent>>();
    agents
        .iter(app.world())
        .map(|(entity, id)| (entity, id.clone()))
        .collect()
}

/// A kernel app on `store` and `effects` whose agent, on a scripted model, was asked a
/// question; it ran the frames until the turn ended. The model's first
/// reply also calls a tool that does not exist. Returns the app, the agent,
/// the model and how often the tool ran.
fn one_turn(
    store: &MemoryStore,
    effects: Effects,
) -> Option<(App, Entity, Model<MockScript, MockRuntime>, u32)> {
    let (mut app, wakes) = kernel(store);
    app.insert_resource(effects);
    let calls = Arc::new(AtomicU32::new(0));
    app.add_tool(Add(calls.clone()));
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("call-1", "add", serde_json::json!({ "a": 2, "b": 3 })),
            MockStreamEvent::tool_call("call-2", "sub", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        answer("5"),
    ]);
    let agent = connected(&mut app, &model)?;
    ask(&mut app, agent);
    run_until(&mut app, &wakes, a_turn_ended);
    let ran = calls.load(Ordering::Relaxed);
    Some((app, agent, model, ran))
}

#[test]
fn a_turn_ends_answered_after_one_tool_round() {
    let (mut app, agent, model, ran) = need!(
        one_turn(&MemoryStore::default(), Effects::default()),
        "the built-in catalog lists the model"
    );
    assert_eq!(app.world().resource::<Ended>().0.len(), 1);
    assert_eq!(
        answered_text(&app).as_deref(),
        Some("5"),
        "{:?}",
        app.world().resource::<Ended>().0
    );
    assert_eq!(ran, 1, "the tool ran once");
    assert_eq!(model.request_count(), 2, "one tool round, then the answer");
    // The question, the tool calls, their results in call order and the answer.
    let said = messages(&app, agent);
    assert_eq!(said.len(), 4, "{said:?}");
    let results: Vec<(bool, String)> = match said.get(2) {
        Some(Message::User { content }) => content
            .iter()
            .filter_map(|item| match item {
                UserContent::ToolResult(result) => Some((result.is_error, format!("{result:?}"))),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let refused = |text: &String| {
        text.contains(
            "There is no tool named `sub`. Your tools are: `add`. Call one by its exact name.",
        )
    };
    assert!(
        matches!(results.as_slice(), [(false, _), (true, sub)] if refused(sub)),
        "{results:?}"
    );
    // The model takes effort levels, not a reasoning budget: set with the
    // model, as a restore does, the budget is reset.
    let world = app.world_mut();
    let choice = world.get::<Connection>(agent).map(|c| c.spec.reference());
    let budget = ReasoningSetting(Some(Reasoning::Budget { tokens: 1000 }));
    let choice = ModelChoice(choice.unwrap_or_default());
    world.entity_mut(agent).insert(budget).insert(choice);
    world.flush();
    assert_eq!(
        world.get::<ReasoningSetting>(agent),
        Some(&ReasoningSetting(None))
    );
}

#[test]
fn a_new_app_on_the_store_restores_the_conversation() {
    let store = MemoryStore::default();
    let last = Some(EffectId::from_raw(41));
    let (mut app, agent, _, _) = need!(
        one_turn(&store, Effects::continue_after(last)),
        "the built-in catalog lists the model"
    );
    let said = messages(&app, agent);
    assert_eq!(said.len(), 4, "{said:?}");
    // The user's message, both model calls and both tool calls, the
    // refused one too, were recorded as they settled, numbered after the
    // given id.
    let mut log = records(&app);
    log.sort_by_key(|record| record.id);
    let recorded: Vec<_> = log
        .iter()
        .map(|record| (record.id.as_u64(), &record.key, record.outcome.is_ok()))
        .collect();
    let tool = |key: &HandlerKey, name| *key == tool_key(name);
    let message = HandlerKey::new("message");
    assert!(
        matches!(
            recorded.as_slice(),
            [(42, said, true), (43, model, true), (44, add, true), (45, sub, false), (46, again, true)]
                if **said == message && tool(add, "add") && tool(sub, "sub") && model == again
        ),
        "{recorded:?}"
    );
    let before = agents(&mut app);
    drop(app);

    let (mut restored, _wakes) = kernel(&store);
    restored.update();
    let after = agents(&mut restored);
    let ids = |agents: &[(Entity, AgentId)]| -> Vec<AgentId> {
        agents.iter().map(|(_, id)| id.clone()).collect()
    };
    assert_eq!(ids(&after), ids(&before), "the same one agent");
    let (again, _) = need!(after.first());
    assert_eq!(messages(&restored, *again), said);
}

/// A kernel app on a model whose first call fails with an error worth
/// retrying and whose second answers, on a clock that moves only when the
/// test moves it. It ran until the failed call's [`Backoff`] began.
fn backing_off() -> Option<(App, Receiver<()>, Entity, Model<MockScript, MockRuntime>)> {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    let model = Model::from_stream_turns([overloaded(), answer("5")]);
    let agent = connected(&mut app, &model)?;
    ask(&mut app, agent);
    run_until(&mut app, &wakes, |world| {
        world.query::<&Backoff>().iter(world).next().is_some() || a_turn_ended(world)
    });
    Some((app, wakes, agent, model))
}

#[test]
fn a_failed_call_is_sent_again_once_its_backoff_passed_on_the_clock() {
    let (mut app, wakes, _, model) = need!(backing_off(), "the built-in catalog lists the model");
    assert_eq!(
        model.request_count(),
        1,
        "{:?}",
        app.world().resource::<Ended>().0
    );
    // The first backoff is 1.5 to 2 seconds; no time passes on its own.
    advance(&mut app, Duration::from_secs(1));
    assert_eq!(model.request_count(), 1, "still waiting");
    advance(&mut app, Duration::from_secs(1));
    run_until(&mut app, &wakes, a_turn_ended);
    assert_eq!(
        answered_text(&app).as_deref(),
        Some("5"),
        "{:?}",
        app.world().resource::<Ended>().0
    );
    assert_eq!(model.request_count(), 2);
}

/// A plugin's own model call of a turn that carries a [`Recovery`], with no
/// name, is sent again after a failure worth retrying.
#[test]
fn a_plugins_unnamed_call_with_its_own_recovery_is_retried() {
    let (mut app, _wakes) = kernel(&MemoryStore::default());
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    let model = Model::from_stream_turns([overloaded(), answer("5")]);
    let agent = need!(
        connected(&mut app, &model),
        "the built-in catalog lists the model"
    );
    app.update();
    let world = app.world_mut();
    let turn = world.spawn(TurnOf(agent)).id();
    let request = rig_core::completion::CompletionRequest::new(Message::user("2 + 3?"));
    world.spawn((
        ModelRequest::new(request),
        CallOf(turn),
        ForAgent(agent),
        Recovery::default(),
    ));
    for _ in 0..200 {
        app.update();
        let world = app.world_mut();
        if world.query::<&Backoff>().iter(world).next().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(model.request_count(), 1);
    advance(&mut app, Duration::from_secs(3));
    for _ in 0..200 {
        if model.request_count() == 2 {
            break;
        }
        app.update();
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(model.request_count(), 2, "sent again");
}

/// A [`Recovery`] a plugin puts on a turn's own call changes nothing: the
/// call's retries are judged and counted on its turn, so one allowed retry
/// is one retry.
#[test]
fn a_recovery_on_a_turns_own_call_does_not_reset_its_retries() {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
        .insert_resource(rig_ecs::retry::RetryPolicy {
            max_retries: 1,
            ..rig_ecs::retry::RetryPolicy::DEFAULT
        })
        .add_observer(
            |added: On<bevy_ecs::lifecycle::Add<TurnCall>>, mut commands: Commands| {
                commands.entity(added.entity).insert(Recovery::default());
            },
        );
    let model = Model::from_stream_turns([overloaded(), overloaded(), answer("5")]);
    let agent = need!(
        connected(&mut app, &model),
        "the built-in catalog lists the model"
    );
    ask(&mut app, agent);
    for _ in 0..200 {
        if a_turn_ended(app.world_mut()) {
            break;
        }
        advance(&mut app, Duration::from_secs(3));
        wakes.recv_timeout(Duration::from_millis(10)).ok();
    }
    let ended = &app.world().resource::<Ended>().0;
    assert!(
        matches!(ended.as_slice(), [TurnOutcome::Failed(_)]),
        "{ended:?}"
    );
    assert_eq!(model.request_count(), 2, "one retry");
}

#[test]
fn an_interrupt_during_a_backoff_cancels_the_retry() {
    let (mut app, _wakes, agent, model) =
        need!(backing_off(), "the built-in catalog lists the model");
    app.world_mut().trigger(StopTurn::new(agent));
    advance(&mut app, Duration::from_secs(5));
    assert!(
        matches!(
            app.world().resource::<Ended>().0.as_slice(),
            [TurnOutcome::Stopped(stop)] if *stop.cause() == StopCause::User
        ),
        "{:?}",
        app.world().resource::<Ended>().0
    );
    assert_eq!(model.request_count(), 1, "the call was not sent again");
}

/// A plugin's task of its own output type ends as a `Done` with no system
/// of the plugin's; one still running when the app exits is cancelled.
#[test]
fn a_plugin_task_ends_as_done_and_the_exit_cancels_it() {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    let pool = bevy_tasks::AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::default);
    let wake = app.world().resource::<Wake>().clone();
    let world = app.world_mut();
    let done = world
        .spawn(Running::spawn(pool, &wake, async { 7_u8 }))
        .id();
    let stuck = world
        .spawn(Running::spawn(pool, &wake, std::future::pending::<u8>()))
        .id();
    run_until(&mut app, &wakes, |world| {
        world.get::<Done<u8>>(done).is_some()
    });
    assert_eq!(
        app.world().get::<Done<u8>>(done).map(|done| done.0),
        Some(7)
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert!(app.world().get::<Running>(stuck).is_none());
}

/// The entity of the registered tool or prompt section that
/// `is` picks.
fn find<D: Component>(app: &mut App, is: impl Fn(&D) -> bool) -> Option<Entity> {
    let mut found = app.world_mut().query::<(Entity, &D)>();
    found
        .iter(app.world())
        .find(|(_, data)| is(data))
        .map(|(entity, _)| entity)
}

/// What another plugin added is turned off by inserting Bevy's
/// `Disabled` on its entity, which frees its name: a tool and a prompt
/// section give way to their replacements, the tool one registered while
/// the app runs, as an MCP plugin would.
#[test]
fn a_disabled_tool_or_section_gives_way_to_its_replacement() {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    let (old, new) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
    app.add_tool(Add(old.clone()));
    app.world_mut()
        .spawn(PromptSection::new(200, "rules", "the old rules"));
    let picked = [
        find::<ToolDef>(&mut app, |def| def.0.name.as_str() == "add"),
        find::<PromptSection>(&mut app, |section| section.tag == "rules"),
    ];
    for entity in picked.into_iter().flatten() {
        app.world_mut().entity_mut(entity).insert(Disabled);
    }
    let tool = Add(new.clone());
    let name = need_ok!(ToolName::new(<Add as Tool>::NAME));
    let schema = Tool::parameters(&tool);
    let definition = ToolDefinition::new(name, Tool::description(&tool), schema);
    let handler = ErasedHandler::new(ToolAdapter::new(tool));
    // From a system: `commands.queue(move |world: &mut World| { .. })`.
    app.world_mut()
        .spawn_tool(definition, handler, ToolOptions::default());
    app.world_mut()
        .spawn(PromptSection::new(200, "rules", "the new rules"));
    let add = MockStreamEvent::tool_call("call-1", "add", serde_json::json!({ "a": 2, "b": 3 }));
    let model = Model::from_stream_turns([
        vec![add, MockStreamEvent::final_response_with_default_usage()],
        answer("5"),
    ]);
    let agent = need!(
        connected(&mut app, &model),
        "the built-in catalog lists the model"
    );
    ask(&mut app, agent);
    run_until(&mut app, &wakes, a_turn_ended);
    let calls = (old.load(Ordering::Relaxed), new.load(Ordering::Relaxed));
    assert_eq!(calls, (0, 1));
    let prompt = model
        .requests()
        .first()
        .and_then(|request| request.system_instructions().map(str::to_owned))
        .unwrap_or_default();
    assert!(
        prompt.contains("the new rules") && !prompt.contains("the old rules"),
        "{prompt}"
    );
}

/// A Prepare system changes the system prompt, the tools and the options,
/// and sends the turn's call to another model than the agent's; a
/// reasoning setting the other model does not take is left out.
#[test]
fn a_plugin_reshapes_the_request_and_sends_the_turn_to_another_model() {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    app.add_tool(Add(Arc::default()));
    let (own, routed) = (
        Model::from_stream_turns([answer("5")]),
        Model::from_stream_turns([answer("5")]),
    );
    let route = connection(&routed);
    let reshape = move |mut calls: Query<&mut ModelRequest, (Added<Admitted>, With<TurnCall>)>| {
        for mut call in &mut calls {
            if let Some(prompt) = &mut call.prompt {
                prompt
                    .sections
                    .push(Section::new("plan_mode", "Plan only."));
            }
            let request = call.request_mut();
            request.tools.clear();
            request.options.seed = Some(7);
            request.options.reasoning = Some(Reasoning::Budget { tokens: 1000 });
            call.connection = route.clone();
        }
    };
    app.add_systems(AgentPass, reshape.in_set(Stage::Prepare));
    let agent = need!(
        connected(&mut app, &own),
        "the built-in catalog lists the model"
    );
    ask(&mut app, agent);
    run_until(&mut app, &wakes, a_turn_ended);
    assert_eq!((own.request_count(), routed.request_count()), (0, 1));
    let sent = routed.requests();
    let sent = sent.first();
    let prompt = sent.and_then(|request| request.system_instructions());
    assert!(
        prompt.is_some_and(|prompt| prompt.ends_with("<plan_mode>\nPlan only.\n</plan_mode>")),
        "{prompt:?}"
    );
    assert!(sent.is_some_and(|request| request.tools.is_empty()
        && request.options.seed == Some(7)
        && request.options.reasoning.is_none()));
}

#[test]
fn plugins_edit_or_take_over_what_the_user_typed_before_it_is_delivered() {
    let (mut app, _) = kernel(&MemoryStore::default());
    let edit = |mut typed: Query<&mut Incoming, Added<Admitted>>| {
        for mut typed in &mut typed {
            if typed.author.kind == AuthorKind::User && typed.text() == "hi" {
                *typed.text_mut() = "hello".to_owned();
            }
        }
    };
    // Taken over: nothing is sent.
    let take_over =
        |mut typed: Query<(&Incoming, &mut Decision), (ReadyToStart, IncomingMessages)>| {
            for (typed, mut decision) in &mut typed {
                if typed.author.kind == AuthorKind::User && typed.text().starts_with('!') {
                    decision.decide(Decider::plugin("test"), Outcome::custom("shell"));
                }
            }
        };
    app.add_systems(
        AgentPass,
        (edit.in_set(Stage::Prepare), take_over.in_set(Stage::Gate)),
    );
    let agent = spawn_root(app.world_mut(), ()).id();
    app.update();
    let note = |text: &str| Deliver::new(agent, text, DeliveryMode::Inform);
    // The kernel has no slash commands: a `/` line is text to it.
    for typed in [note("hi"), note("!ls"), note("/echo typed")] {
        app.world_mut().trigger(typed);
    }
    app.update();
    let sent: Vec<String> = messages(&app, agent)
        .iter()
        .flat_map(|message| match message {
            Message::User { content } => content.to_vec(),
            _ => Vec::new(),
        })
        .filter_map(|content| match content {
            UserContent::Text(text) => Some(text.text),
            _ => None,
        })
        .collect();
    assert_eq!(sent, ["hello", "/echo typed"]);
}

/// What Gate read of each turn request's history: who changed it, and
/// whether it was a splice at the start.
#[derive(Resource, Default)]
struct Attributed(Vec<(Option<Author>, bool)>);

/// A Prepare edit of a request is attributed to its plugin, goes to the
/// model after the system prompt, and never reaches the conversation or
/// its log.
#[test]
fn a_prepare_edit_of_a_request_is_attributed_and_never_saved() {
    let store = MemoryStore::default();
    let (mut app, wakes) = kernel(&store);
    let note = |mut calls: Query<&mut ModelRequest, (Added<Admitted>, With<TurnCall>)>| {
        for mut call in &mut calls {
            if let Some(history) = &mut call.history {
                let entry = Entry::new(Message::user("Be brief.")).by(Author::plugin("x"));
                history.splice(0..0, [entry], Author::plugin("x"));
            }
        }
    };
    let read = |calls: Query<&ModelRequest, (ReadyToStart, ModelCalls)>,
                mut seen: ResMut<Attributed>| {
        for call in &calls {
            let changes = call.history.iter().flat_map(|history| history.unsaved());
            seen.0.extend(changes.map(|change| {
                let at_start = matches!(change.change, Change::Splice { from: 0, to: 0, .. });
                (change.by.clone(), at_start)
            }));
        }
    };
    app.init_resource::<Attributed>().add_systems(
        AgentPass,
        (note.in_set(PrepareSystems::Edit), read.in_set(Stage::Gate)),
    );
    let model = Model::from_stream_turns([answer("5")]);
    let agent = need!(connected(&mut app, &model));
    app.world_mut()
        .entity_mut(agent)
        .insert(SystemPrompt("You add.".into()));
    ask(&mut app, agent);
    run_until(&mut app, &wakes, a_turn_ended);
    let seen = &app.world().resource::<Attributed>().0;
    assert_eq!(seen, &[(Some(Author::plugin("x")), true)]);
    let sent = model.requests();
    let sent = sent.first().map(|request| request.chat_history.as_slice());
    // The model's wire joins the two user messages.
    let asked = [
        Message::system("You add."),
        Message::User {
            content: vec![
                UserContent::text("Be brief."),
                UserContent::text("What is 2 + 3?"),
            ],
        },
    ]
    .map(Arc::new);
    assert_eq!(sent, Some(asked.as_slice()));
    // Neither the conversation nor its log has the plugin's entry.
    let by_x = |conversation: &rig_core::conversation::Conversation| {
        conversation
            .entries()
            .any(|entry| entry.author == Some(&Author::plugin("x")))
    };
    let kept = app.world().get::<Conversation>(agent);
    assert!(kept.is_some_and(|kept| kept.messages().len() == 2 && !by_x(kept)));
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let saved = Session::read(&store).map(|session| session.agents);
    assert!(saved.is_ok_and(
        |agents| !agents.is_empty() && agents.iter().all(|agent| !by_x(&agent.conversation))
    ));
}

/// A plugin's mode, kept with its agent.
#[derive(Component, Reflect, Default)]
#[reflect(Component, Saved)]
struct Mode(u32);

/// A plugin's last word: on the frame the app exits, it changes every
/// agent's saved `Mode` in `Last`, before the kernel saves it.
fn last_word(mut modes: Query<&mut Mode>) {
    for mut mode in &mut modes {
        mode.0 = 2;
    }
}

fn check_exit_mode_saved(build: impl Fn(&MemoryStore) -> App) {
    let store = MemoryStore::default();
    let mut app = build(&store);
    let agent = need!(
        agents(&mut app).first().map(|(agent, _)| *agent),
        "the kernel spawns the first agent"
    );
    if let Ok(mut agent) = app.world_mut().get_entity_mut(agent) {
        agent.insert(Mode(1));
    }
    app.update();
    app.world_mut().write_message(AppExit::Success);
    app.update();
    drop(app);

    let mut restored = build(&store);
    let mut modes = restored.world_mut().query::<&Mode>();
    let modes: Vec<u32> = modes.iter(restored.world()).map(|mode| mode.0).collect();
    assert_eq!(modes, [2]);
}

#[test]
fn a_saved_component_a_plugin_changes_in_last_on_the_exit_frame_is_saved() {
    check_exit_mode_saved(|store| {
        let (mut app, _wakes) = kernel(store);
        app.add_systems(Last, last_word.run_if(on_message::<AppExit>));
        app.update();
        app
    });
}

#[test]
fn a_saved_component_changed_after_the_turns_stopped_on_exit_is_saved() {
    check_exit_mode_saved(|store| {
        let (mut app, _wakes) = kernel(store);
        app.add_systems(
            Last,
            last_word
                .after(rig_ecs::StopTurnsOnExit)
                .run_if(on_message::<AppExit>),
        );
        app.update();
        app
    });
}

/// A plugin's own schedule after `Last`.
#[derive(bevy_ecs::schedule::ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash)]
struct AfterLast;

/// A kernel app on `store`, started, with [`AfterLast`] inserted after
/// `Last` before the kernel was added, and `last_word` in it on exit.
fn after_last(store: &MemoryStore) -> App {
    let mut app = App::new();
    app.init_schedule(AfterLast);
    app.world_mut()
        .resource_mut::<bevy_app::MainScheduleOrder>()
        .insert_after(Last, AfterLast);
    app.add_plugins(TaskPoolPlugin::default())
        .insert_resource(SessionStore::new(store.clone()))
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .add_systems(AfterLast, last_word.run_if(on_message::<AppExit>));
    app.finish();
    app.update();
    app
}

#[test]
fn a_saved_component_changed_in_a_plugin_schedule_after_last_on_the_exit_frame_is_saved() {
    check_exit_mode_saved(after_last);
}

#[test]
fn unknown_tools_get_filtered_feedback_and_fail_the_turn_on_the_third_call() {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    let ran = Arc::new(AtomicU32::new(0));
    app.add_tool(Add(ran.clone()));
    app.add_open_tool::<serde_json::Value, _>(
        "secret",
        "",
        ToolOptions::default(),
        |_: On<ToolCalled<serde_json::Value>>| {},
    );
    let call = |id: &str, name: &str| {
        MockStreamEvent::tool_call(id, name, serde_json::json!({"a": 2, "b": 3}))
    };
    let reply = |calls: Vec<MockStreamEvent>| {
        let mut events = calls;
        events.push(MockStreamEvent::final_response_with_default_usage());
        events
    };
    // 1. `bash`, missing, three times with good calls between: `secret`,
    // registered but denied, reads and counts as missing; `plan`, offered
    // with nothing serving it, does not count.
    // 2. `bash` twice, then an answer: the count started over.
    // 3. `bash` three times in one reply.
    // 4. `secret` three times: a denied name fails a turn as a missing one.
    let single = |names: &[&str]| {
        names
            .iter()
            .map(|name| reply(vec![call("call", name)]))
            .collect::<Vec<_>>()
    };
    let mut turns = single(&[
        "bash", "add", "plan", "plan", "plan", "secret", "add", "bash", "add", "bash",
    ]);
    turns.extend(single(&["bash", "bash"]));
    turns.push(answer("done"));
    turns.push(reply(["1", "2", "3"].map(|id| call(id, "bash")).to_vec()));
    turns.extend(single(&["secret", "secret", "secret"]));
    let model = Model::from_stream_turns(turns);
    let agent = need!(connected(&mut app, &model));
    // A definition no handler serves is offered all the same.
    let plan = need_ok!(ToolName::new("plan").map(|name| ToolDefinition::new(
        name,
        "",
        serde_json::json!({})
    )));
    app.world_mut().spawn(ToolDef(Arc::new(plan)));
    app.world_mut()
        .entity_mut(agent)
        .insert(ToolAccess::only(["add", "plan"]));
    let reason = |name: &str| {
        format!(
            "the model kept calling `{name}`, which is not one of its tools \
                 (`[tools] max_unavailable_calls` is 3)"
        )
    };
    let feedback = |name: &str| {
        format!(
            "There is no tool named `{name}`. Your tools are: `add`, `plan`. Call one by its \
             exact name."
        )
    };
    // Each turn: the requests made so far, `add`'s runs, the names refused,
    // and the name that failed it, if one did.
    let turns = [
        (
            10,
            3,
            vec!["bash", "plan", "plan", "plan", "secret", "bash", "bash"],
            Some("bash"),
        ),
        (13, 3, vec!["bash", "bash"], None),
        (14, 3, vec!["bash", "bash", "bash"], Some("bash")),
        (17, 3, vec!["secret", "secret", "secret"], Some("secret")),
    ];
    let mut expected = Vec::new();
    for (turn, (requests, added, refused, failed)) in turns.into_iter().enumerate() {
        ask(&mut app, agent);
        run_until(&mut app, &wakes, |world| {
            world.resource::<Ended>().0.len() == turn + 1
        });
        assert_eq!(model.request_count(), requests, "turn {turn}");
        assert_eq!(ran.load(Ordering::Relaxed) as usize, added);
        let ended = app.world().resource::<Ended>().0.last().cloned();
        match failed.map(reason) {
            Some(reason) => {
                assert!(
                    matches!(&ended, Some(TurnOutcome::Failed(why)) if why.why() == reason),
                    "{ended:?}"
                );
                let notices = app
                    .world_mut()
                    .resource_mut::<Messages<Notice>>()
                    .drain()
                    .any(|notice| {
                        notice.level == NoticeLevel::Error
                            && notice.text.to_lowercase().contains(&reason)
                    });
                assert!(notices, "turn {turn}");
            }
            None => assert!(matches!(ended, Some(TurnOutcome::Answered(_))), "{ended:?}"),
        }
        expected.extend(refused.into_iter().map(feedback));
        let errors: Vec<String> = app
            .world()
            .resource::<Written>()
            .records
            .iter()
            .filter_map(|record| record.outcome.as_ref().err())
            .map(|error| error.message.clone())
            .collect();
        assert_eq!(errors, expected, "turn {turn}");
    }
}

/// `[tools] max_unavailable_calls` set higher lets a model call a tool it
/// does not have more often in a turn, each call refused with its tools.
#[test]
fn a_higher_unavailable_call_limit_lets_the_turn_go_on() {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    let ran = Arc::new(AtomicU32::new(0));
    app.add_tool(Add(ran.clone()));
    let most = std::num::NonZeroU32::new(10).unwrap_or(std::num::NonZeroU32::MIN);
    app.insert_resource(rig_ecs::tools::UnavailableCalls(most));
    let call = |name: &str| {
        let call = MockStreamEvent::tool_call("call", name, serde_json::json!({"a": 2, "b": 3}));
        vec![call, MockStreamEvent::final_response_with_default_usage()]
    };
    let mut turns: Vec<_> = ["bash", "bash", "bash", "bash"]
        .iter()
        .map(|name| call(name))
        .collect();
    turns.push(answer("done"));
    let model = Model::from_stream_turns(turns);
    let agent = need!(connected(&mut app, &model));
    ask(&mut app, agent);
    run_until(&mut app, &wakes, a_turn_ended);
    let ended = app.world().resource::<Ended>().0.last().cloned();
    assert!(matches!(ended, Some(TurnOutcome::Answered(_))), "{ended:?}");
    assert_eq!(model.request_count(), 5);
}

/// Ollama's catalog entry says qwen3 reasons, but its wire takes effort
/// levels only: a budget set with it, as settings do, is reset with a
/// warning before any turn, not refused by every call.
#[test]
fn a_budget_the_models_route_refuses_is_reset_with_a_warning() {
    let (mut app, _wakes) = kernel(&MemoryStore::default());
    // Without an HTTP client of its own, rig-ecs alone has none: the check
    // sends nothing, so one that never answers will do.
    let mut models = app.world_mut().resource_mut::<Models>();
    let ollama = models.0.catalog().resolve("ollama/qwen3");
    if let Ok(vendor) = ollama.map(|found| found.spec.provider) {
        let http = ConnectOptions::new().http(SilentStreamingClient);
        models.0.provide(vendor, http);
    }
    let connection = need_ok!(models.connect("ollama/qwen3"));
    let budget = ReasoningSetting(Some(Reasoning::Budget { tokens: 1024 }));
    let agent = spawn_root(app.world_mut(), (connection, budget)).id();
    app.world_mut().flush();
    assert_eq!(
        app.world().get::<ReasoningSetting>(agent),
        Some(&ReasoningSetting(None))
    );
    let notices = app.world().resource::<Messages<Notice>>();
    let warned: Vec<_> = notices
        .iter_current_update_messages()
        .filter(|notice| notice.level == NoticeLevel::Warn)
        .map(|notice| notice.text.as_str())
        .collect();
    assert!(
        matches!(warned.as_slice(), [text] if text.starts_with("Reasoning reset to default: `reasoning` is not supported by ollama model `qwen3`")),
        "{warned:?}"
    );
}

/// How [`Hang`] cleans up once its call is cancelled.
#[derive(Clone, Copy, PartialEq)]
enum Cleanup {
    /// It never asks to, nor waits for the cancel: it is dropped at once.
    Not,
    /// It holds a cleanup guard and finishes at once after the cancel.
    Quick,
    /// It holds a cleanup guard and never finishes.
    Stuck,
    /// It holds a cleanup guard, drops it on the cancel, and never
    /// finishes.
    Release,
}

/// What [`Hang`] saw.
#[derive(Default)]
struct Seen {
    token: std::sync::Mutex<Option<CancelToken>>,
    cleaned: AtomicBool,
    released: AtomicBool,
    dropped: AtomicBool,
}

impl Seen {
    fn reason(&self) -> Option<CancelReason> {
        let token = self.token.lock().ok()?;
        token.as_ref()?.reason()
    }

    fn started(&self) -> bool {
        self.token.lock().is_ok_and(|token| token.is_some())
    }
}

/// Marks its [`Seen`] dropped when the call's future is dropped.
struct OnDrop(Arc<Seen>);

impl Drop for OnDrop {
    fn drop(&mut self) {
        self.0.dropped.store(true, Ordering::Release);
    }
}

/// Waits for its call's cancel, then cleans up, as its [`Cleanup`] says.
struct Hang(Cleanup, Arc<Seen>);

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

test_tool!(
    Hang,
    name = "hang",
    desc = "Waits.",
    args = NoArgs,
    params = serde_json::json!({ "type": "object", "properties": {} }),
    call(self, context, _) => {
        let _dropped = OnDrop(self.1.clone());
        let Some(token) = context.scope::<CancelToken>() else {
            return Err(ToolExecutionError::other("no cancel token"));
        };
        let guard = (self.0 != Cleanup::Not).then(|| token.cleanup_guard());
        if let Ok(mut seen) = self.1.token.lock() {
            *seen = Some((*token).clone());
        }
        if self.0 != Cleanup::Not {
            token.cancelled().await;
        }
        let guard = if self.0 == Cleanup::Release {
            drop(guard);
            self.1.released.store(true, Ordering::Release);
            None
        } else {
            guard
        };
        if self.0 != Cleanup::Quick {
            std::future::pending::<()>().await;
        }
        self.1.cleaned.store(true, Ordering::Release);
        drop(guard);
        Ok("cleaned up".to_owned())
    }
);

/// A kernel app on a still clock whose agent's turn runs one `hang` call
/// cleaning up as `cleanup` says, run until the call started. Its model
/// asks for one more such call when asked again ([`again`]).
fn hanging(cleanup: Cleanup) -> Option<(App, Receiver<()>, Entity, Arc<Seen>)> {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    let seen = Arc::new(Seen::default());
    app.add_tool(Hang(cleanup, seen.clone()));
    if cleanup == Cleanup::Not {
        app.stops_at_once("hang");
    }
    let model = Model::from_stream_turns(["call-1", "call-2"].map(|id| {
        vec![
            MockStreamEvent::tool_call(id, "hang", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ]
    }));
    let agent = connected(&mut app, &model)?;
    ask(&mut app, agent);
    run_until(&mut app, &wakes, |_| seen.started());
    seen.started().then_some((app, wakes, agent, seen))
}

/// The tasks left draining.
fn draining(app: &mut App) -> usize {
    let world = app.world_mut();
    world.query::<&Draining>().iter(world).count()
}

/// Stops `agent`'s turn, as Esc does, and applies the stop.
fn stop(app: &mut App, agent: Entity) {
    app.world_mut().trigger(StopTurn::new(agent));
    app.world_mut().flush();
}

/// Stops the first `hang` call's turn, asks again and runs until the next
/// turn's call started; the first call's token.
fn again(app: &mut App, wakes: &Receiver<()>, agent: Entity, seen: &Seen) -> Option<CancelToken> {
    let first = seen.token.lock().ok()?.take()?;
    stop(app, agent);
    app.world_mut()
        .trigger(Deliver::new(agent, "Again.", DeliveryMode::Steer));
    run_until(app, wakes, |_| seen.started());
    seen.started().then_some(first)
}

/// The entities of the tasks left draining.
fn drains(app: &mut App) -> Vec<Entity> {
    let world = app.world_mut();
    world
        .query_filtered::<Entity, With<Draining>>()
        .iter(world)
        .collect()
}

/// Whether no two records are of one effect, and one is of a `hang` call.
fn settled_once(app: &App) -> bool {
    let records = &app.world().resource::<Written>().records;
    let mut ids: Vec<EffectId> = records.iter().map(|record| record.id).collect();
    ids.sort_unstable();
    ids.dedup();
    let hang = tool_key("hang");
    ids.len() == records.len() && records.iter().any(|record| record.key == hang)
}

#[test]
fn a_tool_that_does_not_ask_to_clean_up_is_dropped_at_once_on_a_stop() {
    let (mut app, wakes, agent, seen) = need!(hanging(Cleanup::Not), "the tool started");
    stop(&mut app, agent);
    assert_eq!(seen.reason(), Some(CancelReason::Stopped(StopCause::User)));
    assert_eq!(draining(&mut app), 0, "nothing drains");
    run_until(&mut app, &wakes, |_| seen.dropped.load(Ordering::Acquire));
    assert!(seen.dropped.load(Ordering::Acquire));
    assert!(!seen.cleaned.load(Ordering::Acquire));
}

#[test]
fn a_tool_holding_a_cleanup_guard_cleans_up_and_a_second_stop_forces_one_that_hangs() {
    let (mut app, wakes, agent, seen) = need!(hanging(Cleanup::Quick), "the tool started");
    stop(&mut app, agent);
    assert_eq!(seen.reason(), Some(CancelReason::Stopped(StopCause::User)));
    // The turn ended at once; the cleanup finished on a still clock.
    assert!(matches!(
        app.world().resource::<Ended>().0.as_slice(),
        [TurnOutcome::Stopped(_)]
    ));
    run_until(&mut app, &wakes, |world| {
        world.query::<&Draining>().iter(world).count() == 0
    });
    assert!(seen.cleaned.load(Ordering::Acquire));
    assert_eq!(draining(&mut app), 0);

    let (mut app, wakes, agent, seen) = need!(hanging(Cleanup::Stuck), "the tool started");
    stop(&mut app, agent);
    assert_eq!(seen.reason(), Some(CancelReason::Stopped(StopCause::User)));
    tick(&mut app, 3);
    assert_eq!(draining(&mut app), 1, "it drains past the stop");
    assert!(!seen.dropped.load(Ordering::Acquire));
    // The agent is idle now: a second stop drops what drains.
    stop(&mut app, agent);
    assert_eq!(draining(&mut app), 0);
    run_until(&mut app, &wakes, |_| seen.dropped.load(Ordering::Acquire));
    assert!(seen.dropped.load(Ordering::Acquire));
    assert!(!seen.cleaned.load(Ordering::Acquire));
}

#[test]
fn a_draining_tool_is_dropped_once_its_grace_passed_on_the_clock() {
    let (mut app, wakes, agent, seen) = need!(hanging(Cleanup::Stuck), "the tool started");
    stop(&mut app, agent);
    advance(&mut app, DRAIN_GRACE - Duration::from_secs(1));
    assert_eq!(draining(&mut app), 1, "still within its grace");
    advance(&mut app, Duration::from_secs(2));
    assert_eq!(draining(&mut app), 0);
    run_until(&mut app, &wakes, |_| seen.dropped.load(Ordering::Acquire));
    assert!(seen.dropped.load(Ordering::Acquire));
}

/// On the effects [`despawn_open_children`] ends with their parent.
#[derive(Component)]
struct Nested;

/// The cancel token of `call` once it started, running frames until then.
fn token_of(app: &mut App, wakes: &Receiver<()>, call: Entity) -> Option<CancelToken> {
    run_until(app, wakes, |world| world.get::<CallCancel>(call).is_some());
    app.world().get::<CallCancel>(call).map(CallCancel::token)
}

/// Registers `wait`, an open tool whose calls stay open until decided.
fn add_wait(app: &mut App) {
    app.add_open_tool(
        "wait",
        "Waits until decided.",
        ToolOptions::default(),
        |_: On<ToolCalled<NoArgs>>| {},
    );
}

/// A call of `wait`.
fn wait() -> Option<ToolRequest> {
    let name = ToolName::new("wait").ok()?;
    let function = ToolFunction::new(name, serde_json::json!({}));
    Some(ToolRequest {
        call: ToolCall::from_wire("", function),
    })
}

#[test]
fn ending_a_call_cancels_its_open_children_and_theirs() {
    let (mut app, wakes) = kernel(&MemoryStore::default());
    add_wait(&mut app);
    app.add_observer(despawn_open_children::<Nested>);
    let agent = spawn_root(app.world_mut(), ()).id();
    app.update();
    let (first, second, third) = (
        need!(wait(), "`wait` is a tool name"),
        need!(wait()),
        need!(wait()),
    );
    let parent = app.world_mut().spawn((first, ForAgent(agent))).id();
    let parent_token = token_of(&mut app, &wakes, parent);
    let child = app
        .world_mut()
        .spawn((second, ForAgent(agent), Nested, ChildOf(parent)))
        .id();
    let child_token = token_of(&mut app, &wakes, child);
    let grandchild = app
        .world_mut()
        .spawn((third, ForAgent(agent), ChildOf(child)))
        .id();
    let grandchild_token = token_of(&mut app, &wakes, grandchild);

    let done = Outcome::from(ToolResult::success("done".into()));
    app.world_mut().entity_mut(parent).insert(done);
    run_until(&mut app, &wakes, |world| world.get_entity(child).is_err());
    let reasons = [&parent_token, &child_token, &grandchild_token]
        .map(|token| token.as_ref().and_then(CancelToken::reason));
    let ended = Some(CancelReason::ParentEnded);
    assert_eq!(reasons, [None, ended.clone(), ended]);
    let world = app.world();
    assert!(world.get_entity(child).is_err() && world.get_entity(grandchild).is_err());
}

#[test]
fn a_stop_forces_what_an_earlier_stop_left_draining_and_lets_its_own_call_drain() {
    let (mut app, wakes, agent, seen) = need!(hanging(Cleanup::Stuck), "the tool started");
    let first = again(&mut app, &wakes, agent, &seen);
    assert!(first.is_some(), "the second turn's call started");
    let earlier = drains(&mut app);
    assert_eq!(earlier.len(), 1, "the first call drains");
    // The agent runs its second turn: this stop forces the first drain.
    stop(&mut app, agent);
    let now = drains(&mut app);
    assert_eq!(now.len(), 1, "only the second call drains");
    assert!(now.iter().all(|drain| !earlier.contains(drain)));
    assert_eq!(seen.reason(), Some(CancelReason::Stopped(StopCause::User)));
}

/// Counts `Outcome` and `Settled` additions per call entity so tests verify
/// a call is never answered or settled twice directly on ECS components.
#[derive(Resource, Default)]
struct CallLifecycle {
    outcomes: std::collections::HashMap<Entity, usize>,
    settled: std::collections::HashMap<Entity, usize>,
}

fn watch_call_lifecycle(app: &mut App) {
    app.init_resource::<CallLifecycle>();
    app.add_observer(
        |added: On<bevy_ecs::lifecycle::Add<Outcome>>,
         calls: Query<(), With<ToolRequest>>,
         mut counts: ResMut<CallLifecycle>| {
            if calls.contains(added.entity) {
                *counts.outcomes.entry(added.entity).or_default() += 1;
            }
        },
    );
    app.add_observer(
        |added: On<bevy_ecs::lifecycle::Add<Settled>>,
         calls: Query<(), With<ToolRequest>>,
         mut counts: ResMut<CallLifecycle>| {
            if calls.contains(added.entity) {
                *counts.settled.entry(added.entity).or_default() += 1;
            }
        },
    );
}

#[test]
fn a_failed_turn_cancels_its_guarded_call_which_settles_once() {
    let (mut app, wakes, agent, seen) = need!(hanging(Cleanup::Quick), "the tool started");
    watch_call_lifecycle(&mut app);
    let call = need!(
        app.world_mut()
            .query_filtered::<Entity, With<ToolRequest>>()
            .iter(app.world())
            .next(),
        "the call exists"
    );
    let turn = need!(
        app.world().get::<ActiveTurn>(agent).map(ActiveTurn::turn),
        "the turn runs"
    );
    let failed = TurnOutcome::Failed(rig_ecs::agent::TurnFailure::final_failure(
        "the test failed it",
    ));
    app.world_mut().entity_mut(turn).insert(failed);
    run_until(&mut app, &wakes, |world| {
        world.query::<&Draining>().iter(world).count() == 0 && a_turn_ended(world)
    });
    assert_eq!(seen.reason(), Some(CancelReason::ParentEnded));
    assert!(seen.cleaned.load(Ordering::Acquire), "it cleaned up");
    assert!(matches!(
        app.world().resource::<Ended>().0.as_slice(),
        [TurnOutcome::Failed(_)]
    ));
    let counts = app.world().resource::<CallLifecycle>();
    assert_eq!(counts.outcomes.get(&call).copied(), Some(1));
    assert_eq!(counts.settled.get(&call).copied(), Some(1));
    assert!(settled_once(&app));
}

#[test]
fn the_exit_cancels_every_open_call_and_keeps_the_first_reason_of_what_drains() {
    let (mut app, wakes, agent, seen) = need!(hanging(Cleanup::Stuck), "the tool started");
    add_wait(&mut app);
    let first = again(&mut app, &wakes, agent, &seen);
    assert!(first.is_some(), "the second turn's call started");
    watch_call_lifecycle(&mut app);
    let second_call = app
        .world_mut()
        .query_filtered::<Entity, (With<ToolRequest>, Without<Settled>)>()
        .iter(app.world())
        .next();
    assert!(second_call.is_some(), "the second call is open");
    let request = need!(wait(), "`wait` is a tool name");
    let open_entity = app.world_mut().spawn((request, ForAgent(agent))).id();
    let open = token_of(&mut app, &wakes, open_entity);
    assert_eq!(draining(&mut app), 1, "the first call drains");

    app.world_mut().write_message(AppExit::Success);
    app.update();
    let exit = Some(CancelReason::Stopped(StopCause::Exit(Exiting::default().0)));
    let reasons = [&first, &open].map(|token| token.as_ref().and_then(CancelToken::reason));
    assert_eq!(
        reasons,
        [Some(CancelReason::Stopped(StopCause::User)), exit.clone()]
    );
    assert_eq!(seen.reason(), exit);
    assert_eq!(draining(&mut app), 0);
    let counts = app.world().resource::<CallLifecycle>();
    assert!(counts.outcomes.values().all(|&n| n <= 1));
    assert!(counts.settled.values().all(|&n| n <= 1));
    assert!(settled_once(&app));

    // A guarded task that finishes cleanup on Exit completes its cleanup
    // during shutdown rather than being immediately dropped.
    let (mut app, _, _, quick_seen) =
        need!(hanging(Cleanup::Quick), "the guarded exit tool started");
    watch_call_lifecycle(&mut app);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert_eq!(
        quick_seen.reason(),
        Some(CancelReason::Stopped(StopCause::Exit(Exiting::default().0)))
    );
    assert!(
        quick_seen.cleaned.load(Ordering::Acquire),
        "exit honored the cleanup guard and let cleanup finish"
    );
    let counts = app.world().resource::<CallLifecycle>();
    assert!(counts.outcomes.values().all(|&n| n <= 1));
    assert!(counts.settled.values().all(|&n| n <= 1));
}

#[test]
fn the_exit_drops_work_that_released_its_cleanup_guard_without_waiting_out_its_grace() {
    let (mut app, _, _, seen) = need!(hanging(Cleanup::Release), "the tool started");
    app.world_mut().write_message(AppExit::Success);
    let exiting = Instant::now();
    app.update();
    // The exit's grace is a second; work that released its guard is
    // cancelled as soon as it did, after actually reaching its release step.
    assert!(exiting.elapsed() < Duration::from_millis(800));
    assert!(
        seen.released.load(Ordering::Acquire),
        "work ran past cancel and released its cleanup guard"
    );
    assert!(seen.dropped.load(Ordering::Acquire));
    assert!(!seen.cleaned.load(Ordering::Acquire));
}
