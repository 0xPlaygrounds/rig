//! The stage rules on their own: plugin effects ([`EffectRequest`]) and a
//! scripted model's tool calls ([`ToolRequest`]) on a headless kernel app,
//! with stage systems as plugins write them. Effects chain within the
//! frame their outcomes arrive in, the first decision wins, Bevy sees two
//! unordered deciders of one kind, holds add up, every Prepare and Gate
//! system sees a late spawn before it starts, reviewers edit an outcome in
//! place in their order and the record keeps the raw one, a failing stage system
//! closes its stage, and every way an effect ends is recorded. A reply's
//! calls start, and their results go back, in the frames they arrive; a
//! gate sees each call when it is about to run; a held call holds back
//! only the later calls that touch what it writes, as Prepare left them; a
//! refusal answers in call order and is recorded as one. A model call that gave up is superseded
//! on another model and the turn goes on; a retry waits on a hold that an
//! interrupt takes away; a refused model call ends its turn and gives the
//! message back; a request too big for the context window fails its turn
//! without a retry and gives the message back; a failed turn gives back
//! the user's messages no model answered; a reply that came as a plugin
//! failed its turn is kept, its calls answered as not run; an image goes
//! to a model that reads none as its name. A side call is built from its
//! agent like a turn's and leaves
//! the conversation alone. A tool's annotations give its footprint, and what it publishes
//! lands on its call. A turn's end is a proposal a reviewer carries on
//! from, holds or replaces, and a new turn call carries on after a length
//! cutoff; a message taken over in Gate never reaches the agent, one
//! accepted carries an answered turn on, and an accepted note or steering
//! message its sender decides is withdrawn, even as the next call is
//! built; a turn a plugin fails starts nothing more; an interrupt ends a
//! turn at once, settling its held and streaming calls.
//!
//! Of the design's twelve rule tests (design.md §5), these land here: 1
//! (single-frame chaining, with a plugin effect and with a reply's calls),
//! 2 (gate when ready), 3 (refusal order), 4 (the conflict rule), 5
//! (admission), 6 (review), 7 (turn endings, and an `Incoming` taken over
//! in Gate is never delivered), 8 (re-entry), 9 (refusal
//! is not failure), 10 (fail closed) and 11 (interrupt). 12 (restore) is
//! in `src/restore/tests.rs`.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy_ecs::error::FallbackErrorHandler;
use bevy_ecs::relationship::Relationship;
use bevy_ecs::schedule::{
    LogLevel, ScheduleBuildError, ScheduleBuildSettings, ScheduleBuildWarning,
};
use bevy_ecs::system::ScheduleSystem;
use bevy_time::TimeUpdateStrategy;
use rig_core::Model;
use rig_core::ProviderResponseError;
use rig_core::catalog::{Catalog, ModelSpec, Transport};
use rig_core::completion::{FinishReason, ToolAnnotations};
use rig_core::effect::{
    Disposition, EffectKind, EffectRecord, FamilyDescriptor, HandlerDescriptor, HandlerKey,
};
use rig_core::error::ErrorKind;
use rig_core::message::{Message, StopReason, ToolFunction, ToolName};
use rig_core::operation::{Completion, Finish};
use rig_core::providers::registry::ProviderId;
use rig_core::serve::adapters::{ModelAdapter, ToolAdapter};
use rig_core::serve::{Dispatch, ErasedHandler, Reply, Serve, stream_truncated};
use rig_core::streaming::{Item, Part, PartKind, Relayed, StreamEvent};
use rig_core::test_utils::{MockError, MockRuntime, MockScript, MockStreamEvent};
use rig_core::tool::{
    ContextValue, DynamicTool, ExitStatus, ToolErrorKind, ToolOutput, ToolResult,
};
use rig_ecs::effects::Handler;
use rig_ecs::prelude::*;
use rig_ecs::retry::RetryPolicy;
use rig_memory::MemoryStore;
use serde::{Deserialize, Serialize};

use crate::common::{
    DEADLINE, Ended, FnServe, Written, a_turn_ended, answer, answered_text, assert_ended,
    assert_ended_n, connection, connection_for, connection_with, ended, first_agent, kernel_app,
    messages as conversation, mock_response, model_records, need, need_ok, notices, overloaded,
    records, reply, run_until, set_handler, stage_app, stalling_stream_handler, steer, test_tool,
    tick, tool_record,
};

/// Adds two numbers.
struct Sum;

#[derive(Deserialize)]
struct AddArgs {
    a: i64,
    b: i64,
}

test_tool!(
    Sum,
    name = "add",
    desc = "Adds two integers.",
    args = AddArgs,
    output = i64,
    call(self, _, args) => Ok(args.a + args.b)
);

/// Never answers.
struct Stall;
test_tool!(Stall, name = "stall", desc = "Waits forever.", call(self, _, _) => {
    std::future::pending::<()>().await;
    Ok(String::new())
});

/// The effect of calling `tool`, run by the kernel.
fn run<T: Tool + 'static>(tool: T, args: &str) -> EffectRequest {
    EffectRequest {
        kind: EffectKind::ToolCall {
            name: T::NAME.to_owned(),
            args: args.to_owned(),
        },
        handler: Some(Handler(ErasedHandler::new(ToolAdapter::new(tool)))),
    }
}

fn add() -> EffectRequest {
    run(Sum, r#"{"a":2,"b":3}"#)
}

/// An open effect of `kind`, which a plugin answers.
fn open(kind: &str) -> EffectRequest {
    EffectRequest {
        kind: EffectKind::Custom {
            kind: Arc::from(kind),
            payload: serde_json::Value::Null,
        },
        handler: None,
    }
}

/// What the stage systems saw, in order.
#[derive(Resource, Default)]
struct Seen(Vec<String>);

/// A headless kernel app, started, that logs stage failures as warnings as
/// rig-harness does.
fn app() -> App {
    let mut app = stage_app();
    app.init_resource::<Seen>();
    app
}

fn seen(app: &App) -> Vec<String> {
    app.world().resource::<Seen>().0.clone()
}

fn has<C: Component>(app: &App, entity: Entity) -> bool {
    app.world().get::<C>(entity).is_some()
}

/// An outcome as it is written in a log.
fn output(outcome: &Result<rig_core::effect::Answered, rig_core::error::ErrorReport>) -> String {
    serde_json::to_string(outcome).unwrap_or_default()
}

/// The chain's step.
#[derive(Component)]
struct Step(u32);

/// The frame number.
#[derive(Resource, Default)]
struct Frame(u32);

/// The time step a Gate system saw on each run, by frame.
#[derive(Resource, Default)]
struct Deltas(Vec<(u32, Duration)>);

#[test]
fn effects_chain_in_the_frame_their_outcomes_arrive_and_time_steps_once() {
    let mut app = app();
    let step = Duration::from_millis(10);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(step))
        .init_resource::<Frame>()
        .init_resource::<Deltas>()
        .add_systems(First, |mut frame: ResMut<Frame>| frame.0 += 1)
        .add_systems(
            AgentPass,
            (|time: Res<Time>, frame: Res<Frame>, mut deltas: ResMut<Deltas>| {
                deltas.0.push((frame.0, time.delta()));
            })
            .in_set(Stage::Gate),
        )
        // Each step that settles asks for the next, up to three.
        .add_observer(
            |settled: On<Add<Settled>>, steps: Query<&Step>, mut commands: Commands| {
                if let Ok(Step(n)) = steps.get(settled.entity)
                    && *n < 3
                {
                    commands.spawn((add(), Step(n + 1)));
                }
            },
        );
    app.world_mut().spawn((add(), Step(1)));
    // Whether the next step had started in the frame each step settled.
    let mut chained = Vec::new();
    let done = run_until(&mut app, |world| {
        let mut steps = world.query::<(&Step, Has<Settled>, Has<Started>)>();
        let steps: Vec<(u32, bool, bool)> = steps
            .iter(world)
            .map(|(step, settled, started)| (step.0, settled, started))
            .collect();
        for &(n, settled, _) in steps.iter().filter(|(n, ..)| *n < 3) {
            if settled {
                chained.push(steps.iter().any(|&(m, _, started)| m == n + 1 && started));
            }
        }
        world.resource::<Written>().records.len() == 3
    });
    assert!(done, "three steps ran");
    assert_eq!(chained, [true, true], "each step started the next at once");
    let records = records(&app);
    let ids: Vec<u64> = records.iter().map(|record| record.id.as_u64()).collect();
    assert!(ids.is_sorted() && ids.len() == 3, "{ids:?}");
    for record in &records {
        assert_eq!(record.disposition, Disposition::Ran);
        assert!(output(&record.outcome).contains('5'), "{record:?}");
        assert!(record.reviewed.is_none());
        assert!(record.started_ms.is_some() && record.finished_ms.is_some());
    }
    // A frame's first pass sees its time step; the passes after it, none.
    let deltas = &app.world().resource::<Deltas>().0;
    let mut frames: Vec<u32> = deltas.iter().map(|(frame, _)| *frame).collect();
    frames.dedup();
    let mut passes = Vec::new();
    for frame in frames {
        let seen: Vec<Duration> = deltas
            .iter()
            .filter(|(at, _)| *at == frame)
            .map(|(_, delta)| *delta)
            .collect();
        assert!(
            matches!(seen.split_first(), Some((first, rest)) if *first == step && rest.iter().all(Duration::is_zero)),
            "frame {frame}: {seen:?}"
        );
        passes.push(seen.len());
    }
    assert!(passes.iter().any(|&n| n > 1), "{passes:?}");
    assert_eq!(app.world().resource::<Time>().delta(), step, "restored");
}

#[test]
fn the_first_decision_wins() {
    let mut app = app();
    app.add_systems(
        AgentPass,
        (
            |mut effects: Query<&mut Decision, (ReadyToStart, PluginEffects)>| {
                for mut decision in &mut effects {
                    decision.decide(Decider::plugin("refuser"), Outcome::refused("not now"));
                }
            },
            // Ordered after the refusal, this one decides too: it loses,
            // and it is told so.
            |mut effects: Query<&mut Decision, (ReadyToStart, PluginEffects)>,
             mut seen: ResMut<Seen>| {
                for mut decision in &mut effects {
                    let allowed = rig_core::tool::ToolResult::skipped("allowed");
                    let won = decision.decide(Decider::plugin("allower"), allowed);
                    seen.0.push(format!("won: {won}"));
                }
            },
        )
            .chain()
            .in_set(Stage::Gate),
    );
    let effect = app.world_mut().spawn(open("deploy")).id();
    app.update();
    assert!(has::<Settled>(&app, effect), "settled in its first frame");
    assert!(!has::<Started>(&app, effect), "never started");
    assert_eq!(seen(&app), ["won: false"]);
    let decided = app.world().get::<Decision>(effect);
    assert!(decided.is_some_and(Decision::is_decided), "still decided");
    let records = records(&app);
    assert_eq!(records.len(), 1, "{records:?}");
    let record = need!(records.first());
    assert_eq!(record.disposition, Disposition::AnsweredBeforeStart);
    assert!(
        matches!(&record.outcome, Err(report) if report.kind == ErrorKind::Denied),
        "{record:?}"
    );
    assert!(record.reviewed.is_none(), "{record:?}");
    assert!(record.started_ms.is_none());
    assert_eq!(record.decided_by, Some(Decider::plugin("refuser")));
}

#[test]
fn an_effect_answered_before_its_decision_was_applied_names_no_decider() {
    let mut app = app();
    let refuse = |mut effects: Query<&mut Decision, (ReadyToStart, PluginEffects)>| {
        for mut decision in &mut effects {
            decision.decide(Decider::plugin("refuser"), Outcome::refused("not now"));
        }
    };
    // Answers `answered` itself, after the refusal and before Start
    // applies it.
    let answer = |effects: Query<(Entity, &EffectRequest), (ReadyToStart, PluginEffects)>,
                  mut commands: Commands| {
        for (entity, request) in &effects {
            if request.kind.name() == "answered" {
                commands.entity(entity).insert(Outcome::custom("answered"));
            }
        }
    };
    app.add_systems(AgentPass, (refuse, answer).chain().in_set(Stage::Gate));
    app.world_mut().spawn(open("refused"));
    app.world_mut().spawn(open("answered"));
    app.update();
    let records = records(&app);
    let decider = |kind: &str| {
        let record = records.iter().find(|record| record.kind.name() == kind);
        record.map(|record| record.decided_by.clone())
    };
    assert_eq!(decider("refused"), Some(Some(Decider::plugin("refuser"))));
    assert_eq!(decider("answered"), Some(None), "{records:?}");
}

/// What the gate in [`after_the_gates_an_answer_sees_their_decisions_and_holds`]
/// does to an effect.
#[derive(Component)]
enum Way {
    Refuse,
    Hold,
    Pass,
}

#[test]
fn after_the_gates_an_answer_sees_their_decisions_and_holds() {
    let mut app = app();
    app.add_systems(
        AgentPass,
        (
            // A stand-in answer, added before the gate but run after it:
            // it answers only what no gate refused or held.
            (|mut effects: Query<
                (&Name, &mut Decision, Has<Holds>),
                (PluginEffects, Without<Outcome>, Without<Settled>),
            >,
              mut seen: ResMut<Seen>| {
                for (name, mut decision, held) in &mut effects {
                    let what = if held {
                        "held"
                    } else if decision.is_decided() {
                        "decided"
                    } else {
                        decision.decide(Decider::plugin("test"), Outcome::custom("cached"));
                        "cached"
                    };
                    let what = format!("{name}: {what}");
                    if !seen.0.contains(&what) {
                        seen.0.push(what);
                    }
                }
            })
            .in_set(GateSystems::After),
            (|mut effects: Query<(Entity, &Way, &mut Decision), (ReadyToStart, PluginEffects)>,
              mut commands: Commands| {
                for (effect, way, mut decision) in &mut effects {
                    match way {
                        Way::Refuse => {
                            decision.decide(Decider::plugin("test"), Outcome::refused("no"));
                        }
                        Way::Hold => {
                            commands.spawn(HoldOf(effect));
                        }
                        Way::Pass => {}
                    }
                }
            })
            .in_set(Stage::Gate),
        ),
    );
    let world = app.world_mut();
    let refused = world
        .spawn((open("job"), Name::new("refused"), Way::Refuse))
        .id();
    let held = world
        .spawn((open("job"), Name::new("held"), Way::Hold))
        .id();
    let passed = world
        .spawn((open("job"), Name::new("passed"), Way::Pass))
        .id();
    app.update();
    let mut seen = seen(&app);
    seen.sort();
    assert_eq!(seen, ["held: held", "passed: cached", "refused: decided"]);
    let outcome = |effect| app.world().get::<Outcome>(effect).map(|outcome| &outcome.0);
    assert!(
        matches!(outcome(refused), Some(Err(report)) if report.kind == ErrorKind::Denied),
        "the gate's refusal stands"
    );
    assert!(
        matches!(outcome(passed), Some(Ok(_))),
        "answered in its place"
    );
    assert!(has::<Settled>(&app, refused) && has::<Settled>(&app, passed));
    assert!(!has::<Started>(&app, refused) && !has::<Started>(&app, passed));
    assert!(
        outcome(held).is_none() && !has::<Started>(&app, held),
        "still held"
    );
}

#[test]
fn a_whole_number_sent_as_a_float_runs_as_that_integer() {
    let mut app = app();
    let call = app.world_mut().spawn(run(Sum, r#"{"a":2.0,"b":3}"#)).id();
    let settled = run_until(&mut app, |world| world.get::<Settled>(call).is_some());
    assert!(settled, "{:?}", notices(&app));
    let records = records(&app);
    let ran = records
        .iter()
        .find(|record| record.disposition == Disposition::Ran);
    assert!(
        ran.is_some_and(|record| record.outcome.is_ok() && output(&record.outcome).contains('5')),
        "{records:?}"
    );
}

/// The open tool `wait`'s arguments.
#[derive(Deserialize, schemars::JsonSchema)]
struct Wait {
    signal: String,
    times: Option<u32>,
}

/// What `wait`'s observer was told of a call, and whether it had started.
#[derive(Debug, PartialEq)]
struct Told {
    tool: Entity,
    call: Entity,
    agent: Entity,
    caller: AgentId,
    effect: rig_core::effect::EffectId,
    parent: Option<rig_core::effect::EffectId>,
    id: String,
    signal: String,
    times: Option<u32>,
    started: bool,
}

#[derive(Resource, Default)]
struct ToldOf(Vec<Told>);

#[test]
fn an_open_tool_starts_a_call_only_once_its_arguments_parse() {
    let mut app = app();
    app.init_resource::<ToldOf>().add_open_tool(
        "wait",
        "Waits for a signal.",
        ToolOptions::default(),
        |called: On<ToolCalled<Wait>>,
         mut calls: Query<(&mut Decision, Has<Started>)>,
         mut told: ResMut<ToldOf>| {
            let Ok((mut decision, started)) = calls.get_mut(called.call) else {
                return;
            };
            decision.decide(Decider::plugin("test"), Outcome::custom("done"));
            told.0.push(Told {
                tool: called.entity,
                call: called.call,
                agent: called.agent,
                caller: called.agent_id.clone(),
                effect: called.effect,
                parent: called.parent,
                id: called.tool_call.id.to_string(),
                signal: called.args.signal.clone(),
                times: called.args.times,
                started,
            });
        },
    );
    let agent = first_agent(&mut app).unwrap_or(Entity::PLACEHOLDER);
    let world = app.world_mut();
    let tool = world
        .query::<(Entity, &ToolDef)>()
        .iter(world)
        .find(|(_, def)| def.0.name.as_str() == "wait")
        .map(|(tool, _)| tool);
    let caller = world.get::<AgentId>(agent).cloned();
    let parent = rig_core::effect::EffectId::from_raw(7);
    let mut call = |id: &str, arguments| {
        let name = ToolName::new("wait").ok()?;
        let call = ToolCall::from_wire(id, ToolFunction::new(name, arguments));
        let spawned = (
            ToolRequest { call },
            ForAgent(agent),
            Effect::with_parent_id(Some(parent)),
        );
        Some(world.spawn(spawned).id())
    };
    let (Some(good), Some(bad)) = (
        call("good", serde_json::json!({ "signal": "go", "times": 2.0 })),
        call("bad", serde_json::json!({ "signal": 5 })),
    ) else {
        return;
    };
    let done = |world: &mut World| {
        world.get::<Settled>(good).is_some() && world.get::<Settled>(bad).is_some()
    };
    assert!(run_until(&mut app, done), "{:?}", notices(&app));
    // The call that fits started, then told its tool every field, a whole
    // number sent as a float as that integer.
    let effect = app.world().get::<Effect>(good).map(Effect::id);
    let told = &app.world().resource::<ToldOf>().0;
    let (Some(effect), Some(tool), Some(caller)) = (effect, tool, caller) else {
        return;
    };
    let good_told = Told {
        tool,
        call: good,
        agent,
        caller,
        effect,
        parent: Some(parent),
        id: "good".to_owned(),
        signal: "go".to_owned(),
        times: Some(2),
        started: true,
    };
    assert_eq!(told.as_slice(), [good_told]);
    // The call that does not fit was answered before it started, with an
    // error of its kind, the model's mistake and no refusal.
    assert!(!has::<Started>(&app, bad), "never started");
    let records = records(&app);
    let refused = records
        .iter()
        .find(|record| matches!(&record.kind, EffectKind::ToolCall { .. }) && record.id != effect);
    assert!(
        refused.is_some_and(|record| {
            record.disposition == Disposition::AnsweredBeforeStart
                && record.started_ms.is_none()
                && matches!(&record.outcome, Err(report)
                    if report.kind == ErrorKind::Tool(ToolErrorKind::InvalidArgs)
                        && !report.refusal)
        }),
        "{records:?}"
    );
    // The answer of the call that fits, which no one edited, is recorded as
    // it came, not as reviewed.
    let answered = records.iter().find(|record| record.id == effect);
    assert!(
        answered.is_some_and(|record| record.reviewed.is_none()),
        "{records:?}"
    );
}

/// A gate that refuses every tool call.
fn refuse_calls(mut calls: Query<&mut Decision, (ReadyToStart, ToolCalls)>) {
    for mut decision in &mut calls {
        decision.decide(Decider::plugin("test"), Outcome::refused("no"));
    }
}

/// Another gate that allows every tool call.
fn allow_calls(mut calls: Query<&mut Decision, (ReadyToStart, ToolCalls)>) {
    for mut decision in &mut calls {
        decision.decide(
            Decider::plugin("test"),
            rig_core::tool::ToolResult::skipped("allowed"),
        );
    }
}

/// A gate that takes every message over.
fn take_messages(mut messages: Query<&mut Decision, (ReadyToStart, IncomingMessages)>) {
    for mut decision in &mut messages {
        decision.decide(Decider::plugin("test"), Outcome::custom("taken"));
    }
}

/// Whether the agent loop with `gates` in Gate holds an unordered pair
/// writing the same data, which `None` means it built without.
fn unordered<M>(gates: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Option<bool> {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin))
        .add_systems(AgentPass, gates.in_set(Stage::Gate));
    let built = app
        .world_mut()
        .try_schedule_scope(AgentPass, |world, pass| {
            pass.set_build_settings(ScheduleBuildSettings {
                ambiguity_detection: LogLevel::Error,
                ..Default::default()
            });
            pass.initialize(world).map(drop)
        })
        .ok()?;
    Some(matches!(
        built,
        Err(ScheduleBuildError::Elevated(
            ScheduleBuildWarning::Ambiguity(_)
        ))
    ))
}

#[test]
fn bevy_sees_two_unordered_deciders_of_one_kind_only() {
    assert_eq!(unordered((refuse_calls, allow_calls)), Some(true));
    assert_eq!(unordered((refuse_calls, allow_calls).chain()), Some(false));
    assert_eq!(unordered((refuse_calls, take_messages)), Some(false));
}

#[test]
fn holds_add_up() {
    let mut app = app();
    let world = app.world_mut();
    let effect = world.spawn(open("job")).id();
    let first = world.spawn(HoldOf(effect)).id();
    let second = world.spawn(HoldOf(effect)).id();
    app.update();
    assert!(has::<Admitted>(&app, effect) && !has::<Started>(&app, effect));
    app.world_mut().despawn(first);
    app.update();
    assert!(!has::<Started>(&app, effect), "one hold is left");
    app.world_mut().entity_mut(second).remove::<HoldOf>();
    app.update();
    assert!(
        has::<Started>(&app, effect),
        "started in the frame of the release"
    );
}

/// What a question holds until it is answered.
#[derive(Component)]
struct Asked {
    call: Entity,
    hold: Entity,
}

#[test]
fn an_effect_decided_as_its_hold_goes_never_starts() {
    let mut app = app();
    // A question is answered in Gate; on its answer, an observer refuses
    // the call it held and lets go of it, as Start opens.
    app.add_systems(
        AgentPass,
        (|mut asked: Query<&mut Decision, (ReadyToStart, With<Asked>)>| {
            for mut decision in &mut asked {
                decision.decide(Decider::plugin("test"), Outcome::custom("no"));
            }
        })
        .in_set(Stage::Gate),
    )
    .add_observer(
        |answered: On<Add<Outcome>>,
         asked: Query<&Asked>,
         mut decisions: Query<&mut Decision>,
         mut commands: Commands| {
            let Ok(asked) = asked.get(answered.entity) else {
                return;
            };
            if let Ok(mut decision) = decisions.get_mut(asked.call) {
                decision.decide(
                    Decider::plugin("test"),
                    Outcome::refused("the user said no"),
                );
            }
            commands.entity(asked.hold).despawn();
        },
    );
    let world = app.world_mut();
    let call = world.spawn(add()).id();
    let hold = world.spawn(HoldOf(call)).id();
    world.spawn((open("question"), Asked { call, hold }));
    let settled = run_until(&mut app, |world| world.get::<Settled>(call).is_some());
    assert!(settled, "the refusal settled the call");
    assert!(!has::<Started>(&app, call), "a refused call never starts");
    let records = records(&app);
    let record = records
        .iter()
        .find(|record| matches!(record.kind, EffectKind::ToolCall { .. }));
    assert!(
        record.is_some_and(
            |record| record.disposition == Disposition::AnsweredBeforeStart
                && matches!(&record.outcome, Err(report) if report.kind == ErrorKind::Denied)
        ),
        "{records:?}"
    );
}

/// A mark that moves an effect to another table.
#[derive(Component)]
struct Moved;

#[test]
fn effects_start_in_the_order_they_were_spawned() {
    let mut app = app();
    let order =
        |started: On<Add<Started>>, effects: Query<&EffectRequest>, mut seen: ResMut<Seen>| {
            if let Ok(request) = effects.get(started.entity) {
                seen.0.push(request.kind.name().to_owned());
            }
        };
    // Marking the first effect after it was spawned puts it after the
    // second in Bevy's query order.
    let mark = |new: Query<(Entity, &EffectRequest), Added<Admitted>>, mut commands: Commands| {
        for (effect, request) in &new {
            if request.kind.name() == "first" {
                commands.entity(effect).insert(Moved);
            }
        }
    };
    app.add_observer(order)
        .add_systems(AgentPass, mark.in_set(Stage::Prepare));
    let world = app.world_mut();
    world.spawn(open("first"));
    world.spawn(open("second"));
    app.update();
    assert_eq!(seen(&app), ["first", "second"]);
}

/// Whether the Gate system spawned the late effect.
#[derive(Resource, Default)]
struct SpawnedLate(bool);

fn noted<'a>(seen: &mut Seen, who: &str, names: impl IntoIterator<Item = &'a Name>) {
    for name in names {
        seen.0.push(format!("{who} {}", name.as_str()));
    }
}

#[test]
fn every_prepare_and_gate_system_sees_a_late_spawn_before_it_starts() {
    let mut app = app();
    app.init_resource::<SpawnedLate>()
        .add_systems(
            AgentPass,
            (
                |names: Query<&Name, Added<Admitted>>, mut seen: ResMut<Seen>| {
                    noted(&mut seen, "prepare a", names);
                },
                |names: Query<&Name, Added<Admitted>>, mut seen: ResMut<Seen>| {
                    noted(&mut seen, "prepare b", names);
                },
            )
                .chain()
                .in_set(Stage::Prepare),
        )
        .add_systems(
            AgentPass,
            (
                |names: Query<&Name, ReadyToStart>,
                 mut seen: ResMut<Seen>,
                 mut late: ResMut<SpawnedLate>,
                 mut commands: Commands| {
                    noted(&mut seen, "gate a", names);
                    if !late.0 {
                        late.0 = true;
                        commands.spawn((open("late"), Name::new("late")));
                    }
                },
                |names: Query<&Name, ReadyToStart>, mut seen: ResMut<Seen>| {
                    noted(&mut seen, "gate b", names);
                },
            )
                .chain()
                .in_set(Stage::Gate),
        )
        .add_observer(
            |started: On<Add<Started>>, names: Query<&Name>, mut seen: ResMut<Seen>| {
                noted(&mut seen, "start", names.get(started.entity));
            },
        );
    app.world_mut().spawn((open("first"), Name::new("first")));
    app.update();
    let order = [
        "prepare a first",
        "prepare b first",
        "gate a first",
        "gate b first",
        "start first",
        "prepare a late",
        "prepare b late",
        "gate a late",
        "gate b late",
        "start late",
    ];
    assert_eq!(seen(&app), order);
}

/// Marks an outcome the first reviewer edited.
#[derive(Component)]
struct Redacted;

/// Marks an outcome the second reviewer edited.
#[derive(Component)]
struct Checked;

/// The first reviewer's hold.
#[derive(Resource, Default)]
struct ReviewHold(Option<Entity>);

#[test]
fn reviews_edit_in_place_in_order_and_the_record_keeps_the_raw_outcome() {
    let mut app = app();
    let redact =
        |mut effects: Query<(Entity, &mut Outcome), (ReadyToSettle, Without<Redacted>)>,
         mut hold: ResMut<ReviewHold>,
         mut commands: Commands| {
            for (effect, mut outcome) in &mut effects {
                *outcome = Outcome::from(rig_core::tool::ToolResult::skipped("redacted"));
                commands.entity(effect).insert(Redacted);
                hold.0 = Some(commands.spawn(HoldOf(effect)).id());
            }
        };
    // Ordered after, it sees the first edit as it would any data.
    let check = |mut effects: Query<
        (Entity, &mut Outcome),
        (ReadyToSettle, With<Redacted>, Without<Checked>),
    >,
                 mut seen: ResMut<Seen>,
                 mut commands: Commands| {
        for (effect, mut outcome) in &mut effects {
            let before = outcome.tool_result().output().render();
            seen.0.push(before.clone());
            let checked = format!("{before}, checked");
            *outcome = Outcome::from(rig_core::tool::ToolResult::skipped(checked));
            commands.entity(effect).insert(Checked);
        }
    };
    app.init_resource::<ReviewHold>()
        .add_systems(AgentPass, (redact, check).chain().in_set(Stage::Review));
    let effect = app.world_mut().spawn(add()).id();
    let held = run_until(&mut app, |world| world.resource::<ReviewHold>().0.is_some());
    assert!(held, "the tool answered");
    tick(&mut app, 3);
    assert!(!has::<Settled>(&app, effect), "a hold keeps it from Commit");
    assert!(seen(&app).is_empty(), "the later reviewer waits too");
    if let Some(hold) = app.world().resource::<ReviewHold>().0 {
        app.world_mut().despawn(hold);
    }
    app.update();
    assert!(has::<Settled>(&app, effect), "settled once released");
    let seen = seen(&app);
    assert!(
        matches!(seen.as_slice(), [only] if only.contains("redacted")),
        "the later reviewer saw the first edit: {seen:?}"
    );
    let records = records(&app);
    assert_eq!(records.len(), 1, "{records:?}");
    let record = need!(records.first());
    assert!(
        output(&record.outcome).contains('5'),
        "the raw outcome: {record:?}"
    );
    let reviewed = record.reviewed.as_ref().map(output);
    assert!(
        reviewed.is_some_and(|reviewed| reviewed.contains("redacted, checked")),
        "both edits: {record:?}"
    );
    assert_eq!(record.disposition, Disposition::Ran);
}

/// Which stage's system fails.
#[derive(Resource, Default)]
struct Broken(Option<Stage>);

fn breaks(broken: &Broken, stage: Stage) -> bevy_ecs::error::Result {
    match broken.0 == Some(stage) {
        true => Err(format!("broke in {stage:?}").into()),
        false => Ok(()),
    }
}

fn prepare_breaks(broken: Res<Broken>) -> bevy_ecs::error::Result {
    breaks(&broken, Stage::Prepare)
}

fn gate_breaks(broken: Res<Broken>) -> bevy_ecs::error::Result {
    breaks(&broken, Stage::Gate)
}

fn review_breaks(broken: Res<Broken>) -> bevy_ecs::error::Result {
    breaks(&broken, Stage::Review)
}

/// A reviewer that turns a model call's "draft" into "approved", unless
/// Review is broken, when it fails before editing.
fn approve(
    broken: Res<Broken>,
    mut calls: Query<&mut Outcome, (With<ModelRequest>, ReadyToSettle)>,
) -> bevy_ecs::error::Result {
    breaks(&broken, Stage::Review)?;
    for mut outcome in &mut calls {
        if outcome.completion().map(|reply| reply.text()).as_deref() == Some("draft") {
            *outcome = replied_with("approved");
        }
    }
    Ok(())
}

/// A model call's answer of `text`.
fn replied_with(text: &str) -> Outcome {
    Outcome(Ok(rig_core::effect::Answered::Completion(mock_response(
        vec![AssistantContent::text(text)],
    ))))
}

#[test]
fn a_failing_stage_system_closes_its_stage() {
    let mut app = app();
    app.init_resource::<Broken>()
        .init_resource::<Streams>()
        .add_systems(
            AgentPass,
            (
                prepare_breaks.in_set(Stage::Prepare),
                gate_breaks.in_set(Stage::Gate),
                review_breaks.in_set(Stage::Review),
                approve.in_set(ReviewSystems::Edit),
            ),
        )
        .add_systems(PostUpdate, capture_streams);
    let failed = |app: &App, stage: &str| {
        let notices = notices(app);
        notices
            .iter()
            .filter(|notice| notice.contains(&format!("in {stage}")))
            .count()
    };

    // A broken gate starts nothing, and says so once.
    app.world_mut().resource_mut::<Broken>().0 = Some(Stage::Gate);
    let gated = app.world_mut().spawn(open("gated")).id();
    app.update();
    app.update();
    assert!(!has::<Started>(&app, gated));
    assert_eq!(failed(&app, "Gate"), 1, "{:?}", notices(&app));
    // Mended, it starts at the next move.
    app.world_mut().resource_mut::<Broken>().0 = None;
    app.world_mut().spawn(open("next"));
    app.update();
    assert!(has::<Started>(&app, gated));

    // A broken Prepare system has what was admitted answered with an error.
    app.world_mut().resource_mut::<Broken>().0 = Some(Stage::Prepare);
    let prepared = app.world_mut().spawn(open("prepared")).id();
    app.update();
    assert!(has::<Settled>(&app, prepared) && !has::<Started>(&app, prepared));
    let refused = records(&app).into_iter().find(|record| {
        record.disposition == Disposition::AnsweredBeforeStart
            && matches!(&record.outcome, Err(report) if report.kind == ErrorKind::Internal)
    });
    assert!(refused.is_some(), "{:?}", records(&app));
    assert_eq!(failed(&app, "Prepare"), 1, "{:?}", notices(&app));

    // A broken reviewer settles nothing.
    app.world_mut().resource_mut::<Broken>().0 = Some(Stage::Review);
    let reviewed = app
        .world_mut()
        .spawn((open("reviewed"), Outcome::refused("no")))
        .id();
    app.update();
    assert!(!has::<Settled>(&app, reviewed));
    assert_eq!(failed(&app, "Review"), 1, "{:?}", notices(&app));
    app.world_mut().resource_mut::<Broken>().0 = None;
    app.world_mut().spawn(open("next"));
    app.update();
    assert!(has::<Settled>(&app, reviewed));

    // A reply that did not stream is written as it settles, as the mended
    // reviewer left it, not as the broken pass saw it.
    app.world_mut().resource_mut::<Broken>().0 = Some(Stage::Review);
    let request = rig_core::completion::CompletionRequest::new(Message::user("hi"));
    let drafted = app
        .world_mut()
        .spawn((ModelRequest::new(request), replied_with("draft")))
        .id();
    app.update();
    assert!(!has::<Settled>(&app, drafted));
    app.world_mut().resource_mut::<Broken>().0 = None;
    app.world_mut().spawn(open("next"));
    app.update();
    assert!(has::<Settled>(&app, drafted));
    assert_eq!(texts_seen(&app), [(Part::new(0), "approved".to_owned())]);
}

#[test]
fn every_way_an_effect_ends_is_recorded() {
    let mut app = app();
    let world = app.world_mut();
    let running = world.spawn(run(Stall, "{}")).id();
    let replaced = world.spawn(open("replaced")).id();
    world.spawn(HoldOf(replaced));
    let dropped = world.spawn(open("dropped")).id();
    let nested = world.spawn((open("nested"), ChildOf(running))).id();
    app.update();
    assert!(has::<Started>(&app, running) && has::<Running>(&app, running));
    let parent = app.world().get::<Effect>(running).map(Effect::id);
    let child = app
        .world()
        .get::<Effect>(nested)
        .and_then(|effect| effect.parent);
    assert_eq!(child, parent, "a child effect's parent");
    // Decided from outside while it runs: its task is cancelled.
    let answer = rig_core::tool::ToolResult::skipped("answered");
    let world = app.world_mut();
    if let Some(mut decision) = world.get_mut::<Decision>(running) {
        decision.decide(Decider::plugin("test"), answer);
    }
    // Replaced while held: it never starts.
    let successor = world.spawn(open("successor")).id();
    world.entity_mut(replaced).insert(SupersededBy(successor));
    // Despawned before it settles.
    world.despawn(dropped);
    app.update();
    assert!(has::<Settled>(&app, running) && !has::<Running>(&app, running));
    assert!(has::<Settled>(&app, replaced) && !has::<Started>(&app, replaced));
    assert!(has::<Started>(&app, successor));
    let records = records(&app);
    // The handler's record, with when it started.
    let stalled = records
        .iter()
        .find(|record| record.key.as_str() == "tool:stall");
    assert!(
        stalled.is_some_and(|record| record.started_ms.is_some() && Some(record.id) == parent),
        "{stalled:?}"
    );
    let disposition = |key: &str| {
        records
            .iter()
            .find(|record| record.key.as_str() == key)
            .map(|record| (record.disposition, output(&record.outcome)))
    };
    let answered = disposition("tool:stall");
    assert!(
        answered.as_ref().is_some_and(|(how, outcome)| {
            *how == Disposition::AnsweredWhileRunning && outcome.contains("answered")
        }),
        "{answered:?}"
    );
    assert_eq!(
        disposition("replaced").map(|(how, _)| how),
        Some(Disposition::Superseded)
    );
    assert_eq!(
        disposition("dropped").map(|(how, _)| how),
        Some(Disposition::Cancelled)
    );
}

/// Counts calls; fails if its descriptor is read twice, or panics when `family` is `None`.
struct CustomCheckHandler {
    family: Option<FamilyDescriptor>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
    described: std::sync::atomic::AtomicBool,
}

impl CustomCheckHandler {
    fn new(family: Option<FamilyDescriptor>, calls: &Arc<std::sync::atomic::AtomicUsize>) -> Self {
        Self {
            family,
            calls: Arc::clone(calls),
            described: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl Serve for CustomCheckHandler {
    #[allow(clippy::panic)]
    fn descriptor(&self) -> HandlerDescriptor {
        let Some(family) = self.family.clone() else {
            panic!("plugin descriptor exploded");
        };
        assert!(
            !self
                .described
                .swap(true, std::sync::atomic::Ordering::SeqCst),
            "descriptor must be read at most once"
        );
        HandlerDescriptor {
            key: self.key(),
            family,
            layers: Vec::new(),
        }
    }

    fn key(&self) -> HandlerKey {
        HandlerKey::from(if self.family.is_some() {
            "notes"
        } else {
            "broken"
        })
    }

    async fn serve(&self, _kind: EffectKind, _dispatch: Dispatch) -> Reply {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Reply::Outcome(Ok(rig_core::effect::Answered::Custom {
            payload: serde_json::Value::Null,
        }))
    }
}

fn settle_custom_erased(
    kind: &str,
    handler: ErasedHandler,
) -> (Option<Option<ErrorKind>>, Vec<Option<ErrorKind>>) {
    let mut app = app();
    let request = EffectRequest {
        kind: EffectKind::Custom {
            kind: Arc::from(kind),
            payload: serde_json::Value::Null,
        },
        handler: Some(Handler(handler)),
    };
    let effect = app.world_mut().spawn(request).id();
    assert!(run_until(&mut app, |world| world
        .get::<Settled>(effect)
        .is_some()));
    let error = app
        .world()
        .get::<Outcome>(effect)
        .map(|outcome| outcome.0.as_ref().err().map(|report| report.kind));
    let records = records(&app)
        .iter()
        .map(|record| record.outcome.as_ref().err().map(|report| report.kind))
        .collect();
    (error, records)
}

#[test]
fn an_effect_of_another_custom_kind_than_its_handler_is_refused_and_recorded() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let note = || FamilyDescriptor::Custom {
        kind: "test:note".into(),
    };
    let refused = (
        Some(Some(ErrorKind::HandlerUnavailable)),
        vec![Some(ErrorKind::HandlerUnavailable)],
    );
    let note_handler = ErasedHandler::new(CustomCheckHandler::new(Some(note()), &calls));
    assert_eq!(
        settle_custom_erased("test:other", note_handler.clone()),
        refused,
        "another custom kind"
    );
    assert_eq!(
        settle_custom_erased(
            "test:note",
            ErasedHandler::new(CustomCheckHandler::new(
                Some(FamilyDescriptor::Retrieve {}),
                &calls,
            ))
        ),
        refused,
        "no custom kind"
    );
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(
        settle_custom_erased("test:note", note_handler),
        (Some(None), vec![None]),
        "its own kind reuses the cached descriptor"
    );
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let panic_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let panicking = ErasedHandler::new(CustomCheckHandler::new(None, &panic_calls));
    assert_eq!(
        settle_custom_erased("test:note", panicking),
        (
            Some(Some(ErrorKind::Internal)),
            vec![Some(ErrorKind::Internal)]
        ),
        "a panicking descriptor settles as an internal error without unwinding Start"
    );
    assert_eq!(panic_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

/// Answers at once; changes nothing, so its calls run side by side.
struct Look;
test_tool!(Look, name = "look", desc = "Looks.", call(self, _, _) => Ok("seen".to_owned()));

/// Answers at once; may change anything, so its calls run alone.
struct Touch;
test_tool!(Touch, name = "touch", desc = "Touches.", call(self, _, _) => Ok("touched".to_owned()));

/// The app's agent on `model`, with `look` and `touch`, asked to go; frames
/// are counted from 1 in `Frame`.
fn agent_on(app: &mut App, model: &Model<MockScript, MockRuntime>) -> Entity {
    let agent = connected(app, model);
    steer(app, agent, "go");
    agent
}

fn assert_messages(app: &mut App, agent: Entity, len: usize) {
    let done = run_until(app, |world| {
        world
            .get::<Conversation>(agent)
            .is_some_and(|c| c.messages().len() == len)
    });
    assert!(done, "{:?}", conversation(app, agent));
}

fn assert_streamed(app: &mut App) {
    let streamed = |world: &mut World| {
        world
            .query_filtered::<&Partial, With<TurnCall>>()
            .iter(world)
            .any(|partial| !partial.text.is_empty())
    };
    assert!(run_until(app, streamed), "{:?}", notices(app));
}

fn start_halfway(app: &mut App) -> Entity {
    let model = Model::from_stream_turns([answer("unused")]);
    let agent = agent_on(app, &model);
    set_handler(app, agent, halfway());
    assert_streamed(app);
    agent
}

fn assert_answered(app: &App, expected: &str) {
    assert_eq!(
        answered_text(app).as_deref(),
        Some(expected),
        "{:?}",
        ended(app)
    );
}

fn assert_failed_why(app: &App, expected: &str) {
    assert!(
        matches!(ended(app).as_slice(), [TurnOutcome::Failed(why)] if why.why() == expected),
        "{:?}",
        ended(app)
    );
}

fn route_turn_calls(
    to: Option<Connection>,
) -> impl FnMut(Query<&mut ModelRequest, (Added<Admitted>, With<TurnCall>)>) {
    move |mut calls| {
        for mut call in &mut calls {
            call.connection = to.clone();
        }
    }
}

/// The app's agent on `model`, with `look` and `touch`, asked nothing.
fn connected(app: &mut App, model: &Model<MockScript, MockRuntime>) -> Entity {
    let read_only = ToolOptions {
        footprint: Some(Touches::Reads(Scope::Anything)),
    };
    app.add_tool_with(Look, read_only)
        .add_tool(Touch)
        .init_resource::<Frame>()
        .add_systems(First, |mut frame: ResMut<Frame>| frame.0 += 1);
    let agent = first_agent(app).unwrap_or(Entity::PLACEHOLDER);
    if let Some(conn) = connection(model) {
        app.world_mut().entity_mut(agent).insert(conn);
    }
    agent
}

/// The calls named by id, with the call ids as the model sent them.
fn call_named(world: &mut World, id: &str) -> Option<Entity> {
    let mut calls = world.query::<(Entity, &ToolRequest)>();
    calls
        .iter(world)
        .find(|(_, request)| request.call.id.to_string() == id)
        .map(|(call, _)| call)
}

/// The tool results of the conversation's message `at`, in order: whether
/// each is an error, and how it reads.
fn results_at(messages: &[Message], at: usize) -> Vec<(bool, String)> {
    match messages.get(at) {
        Some(Message::User { content }) => content
            .iter()
            .filter_map(|item| match item {
                UserContent::ToolResult(result) => Some((result.is_error, format!("{result:?}"))),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

#[test]
fn a_replys_calls_start_and_their_results_go_back_in_the_frames_they_arrive() {
    let mut app = app();
    let model = Model::from_stream_turns([
        reply(&[("look", "l1"), ("look", "l2"), ("look", "l3")]),
        answer("done"),
    ]);
    let agent = agent_on(&mut app, &model);
    // The frame each step was first seen in, after the update. A started
    // model call is seen at the end of its frame even when it settled in
    // it: a settled effect stays until the next frame's loop.
    let (mut replied, mut started, mut answered, mut asked) = (None, None, None, None);
    let mut model_calls = HashSet::new();
    let done = run_until(&mut app, |world| {
        let frame = world.resource::<Frame>().0;
        let said = world
            .get::<Conversation>(agent)
            .map_or(0, |c| c.messages().len());
        let mut calls = world.query_filtered::<(), (With<ToolRequest>, With<Started>)>();
        let running = calls.iter(world).count();
        let mut models = world.query_filtered::<&Effect, (With<TurnCall>, With<Started>)>();
        model_calls.extend(models.iter(world).map(Effect::id));
        replied = replied.or((said >= 2).then_some(frame));
        started = started.or((running == 3).then_some(frame));
        answered = answered.or((said >= 3).then_some(frame));
        asked = asked.or((model_calls.len() == 2).then_some(frame));
        said == 4
    });
    assert!(done, "{:?}", conversation(&app, agent));
    assert!(replied.is_some() && answered.is_some());
    assert_eq!(started, replied, "the calls started in the reply's frame");
    assert_eq!(asked, answered, "the model was asked in the results' frame");
    let results = results_at(&conversation(&app, agent), 2);
    assert_eq!(results.len(), 3, "{results:?}");
}

/// What the gate saw: each call it was asked about, with the calls settled
/// by then.
#[derive(Resource, Default)]
struct Gated {
    seen: Vec<(String, Vec<String>)>,
    hold: Option<Entity>,
    held_once: bool,
}

/// Holds `held` once and refuses `refused`; logs every call it sees.
fn gate(
    mut calls: Query<(Entity, &ToolRequest, &mut Decision), (ReadyToStart, ToolCalls)>,
    settled: Query<&ToolRequest, With<Settled>>,
    mut gated: ResMut<Gated>,
    mut commands: Commands,
) {
    for (call, request, mut decision) in &mut calls {
        let id = request.call.id.to_string();
        let done = settled.iter().map(|done| done.call.id.to_string());
        gated.seen.push((id.clone(), done.collect()));
        match id.as_str() {
            "held" if !gated.held_once => {
                gated.held_once = true;
                gated.hold = Some(commands.spawn(HoldOf(call)).id());
            }
            "refused" => {
                decision.decide(Decider::plugin("test"), Outcome::refused("not this one"));
            }
            _ => {}
        }
    }
}

/// The frames the `refused` call was answered and `l2` started in.
#[derive(Resource, Default)]
struct Refusal {
    answered: Option<u32>,
    started: Option<u32>,
}

#[test]
fn a_gate_sees_each_call_when_it_is_about_to_run() {
    let mut app = app();
    let model = Model::from_stream_turns([
        reply(&[("touch", "a"), ("touch", "b")]),
        reply(&[("touch", "held"), ("look", "l1")]),
        reply(&[("touch", "refused"), ("look", "l2")]),
        answer("done"),
    ]);
    app.init_resource::<Gated>()
        .init_resource::<Refusal>()
        .add_systems(AgentPass, gate.in_set(Stage::Gate))
        .add_observer(
            |answered: On<Add<Outcome>>,
             calls: Query<&ToolRequest>,
             frame: Res<Frame>,
             mut refusal: ResMut<Refusal>| {
                if calls
                    .get(answered.entity)
                    .is_ok_and(|call| call.call.id.to_string() == "refused")
                {
                    refusal.answered = Some(frame.0);
                }
            },
        )
        .add_observer(
            |started: On<Add<Started>>,
             calls: Query<&ToolRequest>,
             frame: Res<Frame>,
             mut refusal: ResMut<Refusal>| {
                if calls
                    .get(started.entity)
                    .is_ok_and(|call| call.call.id.to_string() == "l2")
                {
                    refusal.started = Some(frame.0);
                }
            },
        );
    let agent = agent_on(&mut app, &model);
    let held = run_until(&mut app, |world| world.resource::<Gated>().hold.is_some());
    assert!(held, "the gate held a call");
    tick(&mut app, 3);
    // The held call holds back the read-only call after it.
    let world = app.world_mut();
    let l1 = call_named(world, "l1").unwrap_or(Entity::PLACEHOLDER);
    assert!(has::<Waiting>(&app, l1) && !has::<Started>(&app, l1));
    if let Some(hold) = app.world().resource::<Gated>().hold {
        app.world_mut().despawn(hold);
    }
    assert_messages(&mut app, agent, 8);

    // `b` was gated once `a` had settled, and `l1` once `held` had.
    let seen = &app.world().resource::<Gated>().seen;
    let gated_after = |id: &str, earlier: &str| {
        seen.iter()
            .filter(|(call, _)| call == id)
            .all(|(_, settled)| settled.iter().any(|done| done == earlier))
    };
    assert!(seen.iter().any(|(call, _)| call == "b"), "{seen:?}");
    assert!(
        gated_after("b", "a") && gated_after("l1", "held"),
        "{seen:?}"
    );
    // A refused call holds nothing back: `l2` started in the refusal's frame.
    let refusal = app.world().resource::<Refusal>();
    assert!(refusal.answered.is_some(), "the gate refused");
    assert_eq!(refusal.started, refusal.answered);
}

/// The file a call names.
#[derive(Deserialize)]
struct PathArgs {
    path: PathBuf,
}

/// Reads the file its call names, and touches nothing else.
struct ReadFile;
test_tool!(
    ReadFile,
    name = "read",
    desc = "Reads a file.",
    args = PathArgs,
    params = serde_json::json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
    footprint(self, args) => Touches::Reads(Scope::Paths(vec![args.path.clone()])),
    call(self, _, _) => Ok("read".to_owned())
);

/// Changes the file its call names, and touches nothing else.
struct EditFile;
test_tool!(
    EditFile,
    name = "edit",
    desc = "Edits a file.",
    args = PathArgs,
    params = serde_json::json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
    footprint(self, args) => Touches::Writes(Scope::Paths(vec![args.path.clone()])),
    call(self, _, _) => Ok("edited".to_owned())
);

/// Hands work on; registered as independent of the reply's other calls.
struct Task;
test_tool!(Task, name = "task", desc = "Hands work on.", call(self, _, _) => Ok("handed on".to_owned()));

/// In Prepare, points the call `moved` at `/work/a`.
fn move_to_a(mut calls: Query<&mut ToolRequest, Added<Admitted>>) {
    for mut request in &mut calls {
        if request.call.id.to_string() == "moved" {
            let path = serde_json::json!("/work/a");
            request.call.function.arguments.insert("path".into(), path);
        }
    }
}

#[test]
fn a_held_call_holds_back_only_the_calls_that_touch_what_it_writes() {
    let mut app = app();
    let path = |tool: &str, id: &str, path: &str| {
        MockStreamEvent::tool_call(id, tool, serde_json::json!({ "path": path }))
    };
    let model = Model::from_stream_turns([
        vec![
            path("edit", "held", "/work/a"),
            path("read", "rb", "/work/b"),
            path("read", "ra", "/work/a"),
            MockStreamEvent::tool_call("t", "task", serde_json::json!({})),
            path("read", "moved", "/work/b"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        answer("done"),
    ]);
    let independent = ToolOptions {
        footprint: Some(Touches::Independent),
    };
    app.add_tool(ReadFile)
        .add_tool(EditFile)
        .add_tool_with(Task, independent)
        .init_resource::<Gated>()
        .add_systems(
            AgentPass,
            (move_to_a.in_set(Stage::Prepare), gate.in_set(Stage::Gate)),
        );
    let agent = agent_on(&mut app, &model);
    let held = run_until(&mut app, |world| world.resource::<Gated>().hold.is_some());
    assert!(held, "the gate held the edit");
    tick(&mut app, 3);
    // The read of another file ran past the held edit; the read of its
    // file, the read Prepare moved onto it and the hand-off wait.
    let world = app.world_mut();
    let [rb, ra, t, moved] =
        ["rb", "ra", "t", "moved"].map(|id| call_named(world, id).unwrap_or(Entity::PLACEHOLDER));
    assert!(has::<Started>(&app, rb));
    for waiting in [ra, t, moved] {
        assert!(has::<Waiting>(&app, waiting) && !has::<Started>(&app, waiting));
    }
    if let Some(hold) = app.world().resource::<Gated>().hold {
        app.world_mut().despawn(hold);
    }
    assert_messages(&mut app, agent, 4);
    let seen = &app.world().resource::<Gated>().seen;
    let gated_after = |id: &str| {
        seen.iter()
            .filter(|(call, _)| call == id)
            .all(|(_, settled)| settled.iter().any(|done| done == "held"))
    };
    assert!(
        ["ra", "t", "moved"].into_iter().all(gated_after),
        "{seen:?}"
    );
}

/// In Prepare, declares that the call `held` writes only under `/work/src`.
fn declare_src(mut calls: Query<(Entity, &ToolRequest), Added<Admitted>>, mut commands: Commands) {
    for (call, request) in &mut calls {
        if request.call.id.to_string() == "held" {
            let src = Scope::Paths(vec![PathBuf::from("/work/src/../src")]);
            commands
                .entity(call)
                .insert((Footprint(Touches::Writes(src)), DeclaredFootprint));
        }
    }
}

#[test]
fn a_footprint_a_plugin_declared_on_a_call_stands() {
    let mut app = app();
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("held", "touch", serde_json::json!({})),
            MockStreamEvent::tool_call(
                "docs",
                "read",
                serde_json::json!({ "path": "/work/docs/a.md" }),
            ),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        answer("done"),
    ]);
    app.add_tool(ReadFile).init_resource::<Gated>().add_systems(
        AgentPass,
        (declare_src.in_set(Stage::Prepare), gate.in_set(Stage::Gate)),
    );
    agent_on(&mut app, &model);
    let held = run_until(&mut app, |world| world.resource::<Gated>().hold.is_some());
    assert!(held, "the gate held the shell-like call");
    // Without the declaration, `touch` writes anything and the read waits.
    let docs = run_until(&mut app, |world| {
        call_named(world, "docs").is_some_and(|docs| world.get::<Started>(docs).is_some())
    });
    let world = app.world_mut();
    let held = call_named(world, "held").unwrap_or(Entity::PLACEHOLDER);
    let src = Scope::Paths(vec![PathBuf::from("/work/src")]);
    assert_eq!(
        world.get::<Footprint>(held).map(|f| f.0.clone()),
        Some(Touches::Writes(src))
    );
    assert!(docs, "the read of docs/ ran beside the held call");
}

/// The footprints Gate saw, by call id.
#[derive(Resource, Default)]
struct GatedFootprints(Vec<(String, Touches)>);

fn log_footprints(
    calls: Query<(&ToolRequest, &Footprint), (ReadyToStart, ToolCalls)>,
    mut log: ResMut<GatedFootprints>,
) {
    for (request, footprint) in &calls {
        log.0
            .push((request.call.id.to_string(), footprint.0.clone()));
    }
}

fn at_gate(app: &App, id: &str) -> Option<Touches> {
    app.world()
        .resource::<GatedFootprints>()
        .0
        .iter()
        .find(|(call, _)| call == id)
        .map(|(_, touches)| touches.clone())
}

/// A handler's `..` cannot climb past a guard that compares footprint
/// paths: Gate sees each path folded, and a relative one as anything.
#[test]
fn gate_sees_footprint_paths_normalized() {
    let mut app = app();
    let path = |id: &str, path: &str| {
        MockStreamEvent::tool_call(id, "edit", serde_json::json!({ "path": path }))
    };
    let model = Model::from_stream_turns([
        vec![
            path("climbs", "/work/src/../../etc/./passwd"),
            path("relative", "notes.txt"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        answer("done"),
    ]);
    app.add_tool(EditFile)
        .init_resource::<GatedFootprints>()
        .add_systems(AgentPass, log_footprints.in_set(Stage::Gate));
    let agent = agent_on(&mut app, &model);
    assert_messages(&mut app, agent, 4);
    let etc = Scope::Paths(vec![PathBuf::from("/etc/passwd")]);
    assert_eq!(at_gate(&app, "climbs"), Some(Touches::Writes(etc)));
    assert_eq!(
        at_gate(&app, "relative"),
        Some(Touches::Writes(Scope::Anything))
    );
}

/// A tool registered while the app runs, as an MCP server's is, that
/// says it only reads is taken at its word for running beside readers, not
/// for running again after a restart; a local declaration can trust it.
#[test]
fn a_remote_read_only_hint_is_trusted_only_when_declared() {
    let mut app = app();
    let read_only = ToolAnnotations::default().with_read_only(true);
    let trusted = Some(Touches::Reads(Scope::Anything));
    for (name, footprint) in [("hinted", None), ("trusted", trusted.clone())] {
        let Ok(name) = ToolName::new(name) else {
            return;
        };
        let schema = serde_json::json!({ "type": "object" });
        let tool = DynamicTool::new(name, "Looks.", schema, |_| {
            Box::pin(async { Ok(ToolOutput::text("seen")) })
        });
        let tool = tool.with_annotations(read_only.clone());
        let (definition, handler, _) = tool.into_parts();
        let options = ToolOptions { footprint };
        app.world_mut().spawn_tool(definition, handler, options);
    }
    let model = Model::from_stream_turns([
        reply(&[("hinted", "h1"), ("trusted", "t1")]),
        answer("done"),
    ]);
    app.init_resource::<GatedFootprints>()
        .add_systems(AgentPass, log_footprints.in_set(Stage::Gate));
    let agent = agent_on(&mut app, &model);
    assert_messages(&mut app, agent, 4);
    assert_eq!(at_gate(&app, "h1"), Some(Touches::Independent));
    assert_eq!(at_gate(&app, "t1"), trusted);
}

#[test]
fn a_refused_call_answers_in_call_order_and_is_recorded_as_refused() {
    let mut app = app();
    let model = Model::from_stream_turns([
        reply(&[("touch", "refused"), ("look", "l2")]),
        answer("done"),
    ]);
    app.init_resource::<Gated>()
        .add_systems(AgentPass, gate.in_set(Stage::Gate));
    let agent = agent_on(&mut app, &model);
    assert_messages(&mut app, agent, 4);
    // One message answers both calls, in the reply's order.
    let results = results_at(&conversation(&app, agent), 2);
    assert!(
        matches!(results.as_slice(), [(true, refused), (false, ran)]
            if refused.contains("not this one") && ran.contains("seen")),
        "{results:?}"
    );
    let refused = tool_record(&app, "touch");
    assert!(
        refused.as_ref().is_some_and(|record| record.disposition
            == Disposition::AnsweredBeforeStart
            && record.started_ms.is_none()
            && matches!(&record.outcome, Err(report) if report.kind == ErrorKind::Denied)),
        "{refused:?}"
    );
    let ran = tool_record(&app, "look");
    assert!(
        ran.as_ref()
            .is_some_and(|record| record.disposition == Disposition::Ran && record.outcome.is_ok()),
        "{ran:?}"
    );
}

/// Supersedes each turn call whose retries gave up with the same request
/// on `to`.
fn fall_back(
    to: Option<Connection>,
) -> impl FnMut(
    Query<
        (
            Entity,
            &RetryVerdict,
            &ModelRequest,
            &Effect,
            &CallOf,
            &ForAgent,
        ),
        (ReadyToSettle, With<TurnCall>, Without<SupersededBy>),
    >,
    Commands,
) + Send
+ Sync
+ 'static {
    move |failed, mut commands| {
        for (call, verdict, request, effect, of, agent) in &failed {
            let (Verdict::GaveUp(_), Some(to)) = (&verdict.0, to.clone()) else {
                continue;
            };
            commands
                .spawn((
                    request.clone().on(to),
                    TurnCall,
                    CallOf(of.0),
                    ForAgent(agent.0),
                    Effect::with_parent_id(effect.parent),
                ))
                .add_related::<SupersededBy>(&[call]);
        }
    }
}

#[test]
fn a_call_that_gave_up_is_superseded_on_another_model_and_the_turn_goes_on() {
    let mut app = app();
    let failing = Model::from_stream_turns([overloaded()]);
    let fallback = Model::from_stream_turns([answer("ok")]);
    app // No retries: the first failure gives up.
        .insert_resource(no_retries())
        .add_systems(
            AgentPass,
            fall_back(connection(&fallback)).in_set(Stage::Review),
        );
    let agent = agent_on(&mut app, &failing);
    assert_ended(&mut app);
    assert_answered(&app, "ok");
    assert_eq!((failing.request_count(), fallback.request_count()), (1, 1));
    // The failed call never reached the conversation.
    assert_eq!(conversation(&app, agent).len(), 2);
    let models: Vec<_> = model_records(&app)
        .iter()
        .map(|record| (record.disposition, record.outcome.is_ok()))
        .collect();
    assert_eq!(
        models,
        [(Disposition::Superseded, false), (Disposition::Ran, true)]
    );
}

#[test]
fn a_retry_waits_on_a_hold_and_an_interrupt_during_the_wait_sends_nothing() {
    let mut app = app();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    let model = Model::from_stream_turns([overloaded(), answer("late")]);
    let agent = agent_on(&mut app, &model);
    let waits = |world: &mut World| world.query::<&Backoff>().iter(world).count();
    assert!(run_until(&mut app, |world| waits(world) == 1));
    let world = app.world_mut();
    let mut held = world.query_filtered::<(), (With<TurnCall>, With<Holds>, Without<Settled>)>();
    assert_eq!(held.iter(world).count(), 1, "the failed call waits, held");
    world.trigger(StopTurn::new(agent));
    world.flush();
    assert_eq!(waits(world), 0, "the wait went with the call");
    // Long past the wait, nothing was sent again.
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs(120)));
    app.update();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    tick(&mut app, 3);
    assert_eq!(model.request_count(), 1);
    let world = app.world_mut();
    assert_eq!(world.query::<&TurnCall>().iter(world).count(), 0);
}

/// A 429 asking for a wait past `[retry] max_wait_secs`, in minutes, fails
/// the turn at once and says why, sending nothing again.
#[test]
fn a_rate_limit_asking_for_minutes_fails_the_turn_at_once() {
    let mut app = app();
    let limited = ProviderResponseError::from_body(
        r#"{"error": {"code": 429, "message": "Rate limit reached. Please try again in 6m0s."}}"#,
    );
    let model = Model::from_stream_turns([
        vec![MockStreamEvent::Error(MockError::ProviderResponse(limited))],
        answer("too soon"),
    ]);
    agent_on(&mut app, &model);
    assert_ended(&mut app);
    let why = match ended(&app).as_slice() {
        [TurnOutcome::Failed(why)] => why.to_string(),
        other => format!("{other:?}"),
    };
    assert!(
        why.contains("Not retrying: the provider asks to wait 360 s"),
        "{why}"
    );
    assert_eq!(model.request_count(), 1);
}

/// An overload whose retries ran out fails the turn as an overload, with
/// the status it came with, not as a final failure.
#[test]
fn a_turn_that_gave_up_on_an_overload_fails_as_one() {
    let mut app = app();
    app.insert_resource(no_retries());
    let status = need_ok!(rig_core::http_client::StatusCode::from_u16(529));
    let busy = ProviderResponseError::new(
        status,
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
    );
    let model = Model::from_stream_turns([vec![MockStreamEvent::Error(
        MockError::ProviderResponse(busy),
    )]]);
    agent_on(&mut app, &model);
    assert_ended(&mut app);
    assert!(
        matches!(ended(&app).as_slice(), [TurnOutcome::Failed(failure)]
            if failure.class() == FailureClass::Overloaded && failure.http_status() == Some(529)),
        "{:?}",
        ended(&app)
    );
}

/// Whether [`refuse_when_asked`] refuses the turns' model calls.
#[derive(Resource, Default)]
struct Refusing(bool);

fn refuse_when_asked(
    refusing: Res<Refusing>,
    mut calls: Query<&mut Decision, (ReadyToStart, ModelCalls, With<TurnCall>)>,
) {
    for mut decision in calls.iter_mut().filter(|_| refusing.0) {
        decision.decide(Decider::plugin("test"), Outcome::refused("not now"));
    }
}

/// Each turn is recorded in its agent's conversation with how it ended:
/// an answer by its entry, a failure with why, the request it left halted;
/// a note to an idle agent starts no turn and no record.
#[test]
fn each_turn_is_recorded_with_how_it_ended() {
    let mut app = app();
    app.init_resource::<Refusing>()
        .add_systems(AgentPass, refuse_when_asked.in_set(Stage::Gate));
    let model = Model::from_stream_turns([answer("hello")]);
    let agent = agent_on(&mut app, &model);
    assert_ended_n(&mut app, 1);
    let world = app.world_mut();
    let note =
        Deliver::new(agent, "fyi", DeliveryMode::Inform).with_author(Author::plugin("check"));
    world.trigger(note);
    world.resource_mut::<Refusing>().0 = true;
    world.trigger(Deliver::new(agent, "and?", DeliveryMode::Steer));
    assert_ended_n(&mut app, 2);
    let conversation = need!(app.world().get::<Conversation>(agent));
    let hello = conversation
        .entries()
        .find(|entry| entry.message.final_answer().as_deref() == Some("hello"));
    let records: Vec<_> = conversation
        .turns()
        .map(|(_, record)| (record.index, record.end))
        .collect();
    let failed = TurnEnd::Failed {
        why: "not now".to_owned(),
        // A gate's refusal is a refusal, not a fault.
        class: Some(FailureClass::Refusal),
        code: None,
        http_status: None,
    };
    let answered = TurnEnd::Answered {
        answer: hello.map(|entry| entry.id),
    };
    assert_eq!(records, [(0, Some(answered)), (1, Some(failed))]);
    assert_eq!(conversation.halted(), Some(Halt::Kept));
}

#[test]
fn a_refused_turn_call_ends_the_turn_gives_the_message_back_and_is_not_retried() {
    let mut app = app();
    app.insert_resource(Refusing(true))
        .add_systems(AgentPass, refuse_when_asked.in_set(Stage::Gate));
    let model = Model::from_stream_turns([answer("never")]);
    let agent = agent_on(&mut app, &model);
    assert_ended(&mut app);
    tick(&mut app, 3);
    assert_failed_why(&app, "not now");
    assert_eq!(model.request_count(), 0);
    assert!(conversation(&app, agent).is_empty(), "the message is back");
    let models: Vec<_> = model_records(&app)
        .iter()
        .map(|record| (record.disposition, record.started_ms.is_none()))
        .collect();
    assert_eq!(models, [(Disposition::AnsweredBeforeStart, true)]);
    let world = app.world_mut();
    assert_eq!(world.query::<&Backoff>().iter(world).count(), 0);
}

/// A request that outgrew the model's context window ends its turn at
/// once: the same request would fail the same way, so it is not retried.
/// The user's message goes back to the input, out of the conversation.
#[test]
fn a_request_too_big_for_the_context_window_fails_its_turn_without_a_retry() {
    let mut app = app();
    let too_big = ProviderResponseError::without_status("prompt is too long: 1200000 tokens")
        .with_transient(Some(false));
    let too_big = vec![MockStreamEvent::Error(MockError::ProviderResponse(too_big))];
    let model = Model::from_stream_turns([too_big, answer("never")]);
    let agent = agent_on(&mut app, &model);
    assert_ended(&mut app);
    tick(&mut app, 3);
    assert!(
        matches!(ended(&app).as_slice(), [TurnOutcome::Failed(why)]
            if why.why().contains("does not fit the model's context window")),
        "{:?}",
        ended(&app)
    );
    assert_eq!(model.request_count(), 1, "not retried");
    assert_eq!(conversation(&app, agent), Vec::<Message>::new());
    let world = app.world_mut();
    assert_eq!(world.query::<&Backoff>().iter(world).count(), 0);
}

/// A model call that failed for good or ran out of retries, or a reply
/// cut off before it answered or with no message, takes the user's message
/// out of the conversation, with the failed reply, and gives it back after
/// an error that says why; sent again, it goes once.
#[test]
fn a_failed_turn_gives_the_message_back_and_sent_again_it_goes_once() {
    let empty = vec![MockStreamEvent::final_response_with_default_usage()];
    for (failed, out_of_retries) in [
        (no_credit(), false),
        (cut_off(), false),
        (empty, false),
        (overloaded(), true),
    ] {
        send_again_after(failed, out_of_retries);
    }
}

/// A policy that gives up on the first failure.
fn no_retries() -> RetryPolicy {
    RetryPolicy {
        max_retries: 0,
        ..RetryPolicy::DEFAULT
    }
}

fn send_again_after(failed: Vec<MockStreamEvent>, out_of_retries: bool) {
    let mut app = app();
    collect_recalled(&mut app);
    if out_of_retries {
        // No retries: a failure gives up at once.
        app.insert_resource(no_retries());
    }
    let model = Model::from_stream_turns([failed, answer("ok")]);
    let agent = agent_on(&mut app, &model);
    assert_ended_n(&mut app, 1);
    app.update();
    assert!(matches!(ended(&app).as_slice(), [TurnOutcome::Failed(_)]));
    assert_eq!(
        conversation(&app, agent),
        [],
        "the message and reply are out"
    );
    assert_eq!(app.world().resource::<RecalledTexts>().0, ["go"]);
    let told = notices(&app);
    assert!(
        !told.iter().any(|notice| notice.contains("taken out")),
        "it came back: {told:?}"
    );
    steer(&mut app, agent, "go");
    assert_ended_n(&mut app, 2);
    let answer = match ended(&app).as_slice() {
        [_, TurnOutcome::Answered(message)] => message.final_answer(),
        _ => None,
    };
    assert_eq!(answer.as_deref(), Some("ok"), "{:?}", ended(&app));
    let sent = model.requests();
    let history = sent.last().map(|request| request.chat_history.as_slice());
    let history: Vec<&Message> = history.into_iter().flatten().map(AsRef::as_ref).collect();
    assert_eq!(history, [&Message::user("go")], "the message went once");
}

/// A failed turn gives back, in one recall, the user's messages no model
/// answered: the steering message its last call carried, then a queued one
/// it never sent. The message a tool-calling reply answered stays, and so
/// does a chat bridge user's queued message, which never reaches the local
/// input.
#[test]
fn a_failed_turn_gives_back_its_unanswered_and_unsent_messages_as_one() {
    let mut app = app();
    app.init_resource::<Reviewing>()
        .add_systems(AgentPass, hold_results.in_set(Stage::Review));
    collect_recalled(&mut app);
    let model = Model::from_stream_turns([reply(&[("look", "1")]), no_credit()]);
    let agent = agent_on(&mut app, &model);
    let held = |world: &mut World| !world.resource::<Reviewing>().0.is_empty();
    assert!(run_until(&mut app, held));
    let world = app.world_mut();
    world.trigger(Deliver::new(agent, "then commit", DeliveryMode::Queue));
    world.trigger(Deliver::new(agent, "use tabs", DeliveryMode::Steer));
    // A chat bridge's user, queued too, is not the local user.
    let remote = Incoming::new("ship it", DeliveryMode::Queue);
    let message = remote.with_author(Author::user().titled("ana"));
    world.trigger(Deliver {
        entity: agent,
        message,
    });
    app.update();
    let world = app.world_mut();
    for hold in std::mem::take(&mut world.resource_mut::<Reviewing>().0) {
        world.despawn(hold);
    }
    assert_ended_n(&mut app, 1);
    app.update();
    assert_eq!(model.request_count(), 2);
    let sent = serde_json::to_string(&model.requests()).unwrap_or_default();
    assert!(
        sent.contains("use tabs") && !sent.contains("then commit"),
        "{sent}"
    );
    let recalled = app.world().resource::<RecalledTexts>();
    assert_eq!(recalled.0, ["use tabs\n\nthen commit"]);
    let said = conversation(&app, agent);
    assert_eq!(said.len(), 4, "{said:?}");
    assert_eq!(said.first(), Some(&Message::user("go")));
    let last = said.last().map(serde_json::to_string);
    assert!(
        matches!(&last, Some(Ok(text)) if text.contains("ship it")),
        "{last:?}"
    );
}

/// A request the user stopped stays with its note when a later message
/// fails: only the later one comes back.
#[test]
fn a_failed_turn_leaves_a_stopped_request_with_its_note() {
    let mut app = app();
    collect_recalled(&mut app);
    // The first model call waits in Gate, so the stop always comes first.
    let hold_first = |calls: Query<Entity, (ReadyToStart, With<TurnCall>)>,
                      mut held: Local<bool>,
                      mut commands: Commands| {
        if let Some(call) = calls.iter().next().filter(|_| !*held) {
            commands.spawn(HoldOf(call));
            *held = true;
        }
    };
    app.add_systems(AgentPass, hold_first.in_set(Stage::Gate));
    let model = Model::from_stream_turns([no_credit(), no_credit()]);
    let agent = agent_on(&mut app, &model);
    let running = |world: &mut World| world.get::<ActiveTurn>(agent).is_some();
    assert!(run_until(&mut app, running));
    app.world_mut().trigger(StopTurn::new(agent));
    assert_ended_n(&mut app, 1);
    steer(&mut app, agent, "and lint");
    assert_ended_n(&mut app, 2);
    app.update();
    assert_eq!(app.world().resource::<RecalledTexts>().0, ["and lint"]);
    let said = conversation(&app, agent);
    assert_eq!(said, [Message::user("go"), Message::user(STOPPED)]);
}

/// A reply that comes in after a plugin failed its turn goes into the
/// conversation, but none of its tool calls runs: each is answered as not
/// run, so every call in the history has a result.
#[test]
fn a_reply_after_its_turn_failed_is_kept_and_its_calls_are_answered_not_run() {
    let mut app = app();
    let budget = |calls: Query<&CallOf, (ReadyToSettle, With<TurnCall>)>,
                  mut commands: Commands| {
        for &CallOf(turn) in &calls {
            let over = TurnOutcome::Failed(TurnFailure::final_failure("over budget"));
            commands.entity(turn).insert(over);
        }
    };
    app.add_systems(AgentPass, budget.in_set(Stage::Review));
    let model = Model::from_stream_turns([reply(&[("touch", "t1")]), answer("no")]);
    let agent = agent_on(&mut app, &model);
    assert_ended(&mut app);
    tick(&mut app, 3);
    assert_failed_why(&app, "over budget");
    assert_eq!(model.request_count(), 1);
    let said = conversation(&app, agent);
    assert_eq!(said.len(), 3, "{said:?}");
    let results = results_at(&said, 2);
    assert!(
        matches!(results.as_slice(), [(true, text)] if text.contains("not run")),
        "{results:?}"
    );
    let tools = records(&app).into_iter();
    let ran = tools.filter(|record| matches!(record.kind, EffectKind::ToolCall { .. }));
    assert_eq!(ran.count(), 0, "no call started");
}

/// A failed reply a conversation already holds, such as one restored from
/// an older session, goes with the messages a failed turn gives back: one
/// the provider failed, and one cut off at the token limit before it
/// answered. What comes back is the text typed, not a file attached.
#[test]
fn a_failed_turn_takes_a_stored_failed_reply_with_it() {
    use rig_core::message::{AssistantContent, AssistantMessage};
    let error = AssistantMessage::new(vec![AssistantContent::text("half an answer")])
        .with_stop(StopReason::Error("overloaded".to_owned()));
    let cut = AssistantMessage::new(vec![AssistantContent::reasoning("thinking")])
        .with_stop(StopReason::Length);
    for failed in [error, cut] {
        takes_a_stored_failed_reply(failed);
    }
}

/// Seeds an agent with `initial` messages, runs a `no_credit()` turn (either by
/// sending `"go"` or continuing directly via a `TurnCall`), and returns
/// `(recalled_texts, remaining_conversation)`.
fn fail_with_history(
    initial: impl IntoIterator<Item = Message>,
    send_go: bool,
) -> (Vec<String>, Vec<Message>) {
    let mut app = app();
    collect_recalled(&mut app);
    let model = Model::from_stream_turns([no_credit()]);
    let agent = connected(&mut app, &model);
    let world = app.world_mut();
    if let Some(mut conversation) = world.get_mut::<Conversation>(agent) {
        for message in initial {
            conversation.push(message);
        }
    }
    if send_go {
        world.trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    } else {
        let turn = world.spawn(TurnOf(agent)).id();
        world.spawn((TurnCall, CallOf(turn), ForAgent(agent)));
    }
    assert_ended(&mut app);
    app.update();
    (
        app.world().resource::<RecalledTexts>().0.clone(),
        conversation(&app, agent),
    )
}

/// Builds a `look` tool-call assistant message and its matching tool-result
/// user message + content items.
fn look_call_and_result() -> Option<(Message, Message, Vec<UserContent>)> {
    let name = ToolName::new("look").ok()?;
    let call = ToolCall::from_wire("c1", ToolFunction::new(name.clone(), serde_json::json!({})));
    let asked = Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
        call.clone(),
    )]));
    let result = Message::tool_result(call.id, name, "the file");
    let Message::User { content } = result.clone() else {
        return None;
    };
    Some((asked, result, content))
}

fn takes_a_stored_failed_reply(failed: rig_core::message::AssistantMessage) {
    // A file attached to it does not come back as typed text.
    let file = UserContent::text("<file path=\"a.rs\">\n1  fn a() {}\n</file>");
    let (recalled, said) = fail_with_history(
        [
            Message::user("hi"),
            Message::assistant("hello"),
            Message::User {
                content: vec![UserContent::text("and then?"), file],
            },
            Message::Assistant(failed),
        ],
        true,
    );
    assert_eq!(recalled, ["and then?\n\ngo"]);
    assert_eq!(said, [Message::user("hi"), Message::assistant("hello")]);
}

/// The results the last reply that counts asked for stay with it, though
/// a system note came between, as a restored session may hold them; only
/// the user's later message comes back.
#[test]
fn a_failed_turn_keeps_the_results_of_the_reply_before_it() {
    let (asked, result, _) = need!(look_call_and_result());
    let held = [
        Message::user("read it"),
        asked,
        Message::system("a note"),
        result,
    ];
    let mut initial = held.to_vec();
    initial.push(Message::user("now explain it"));
    let (recalled, said) = fail_with_history(initial, true);
    assert_eq!(recalled, ["now explain it\n\ngo"]);
    assert_eq!(said, held);
}

/// A user's text beside a result the kept reply is owed, where a made-up
/// result puts it, still comes back; the result stays. So does a message
/// shaped like notes on cleared outputs with no owed result beside it.
#[test]
fn a_failed_turn_gives_back_a_users_text_beside_a_result() {
    const NOTES_SHAPED: &str = "<cleared-output-notes>\nNotes on the tool outputs above, written \
         before they were cleared:\nx\n</cleared-output-notes>";
    let (asked, result, mut beside) = need!(look_call_and_result());
    beside.push(UserContent::text("and also this"));
    let read_it = Message::user("read it");
    let initial = [
        read_it.clone(),
        asked.clone(),
        Message::User { content: beside },
        Message::user(NOTES_SHAPED),
    ];
    let held = [read_it, asked, result];
    let (recalled, said) = fail_with_history(initial, true);
    assert_eq!(recalled, [format!("and also this\n\n{NOTES_SHAPED}\n\ngo")]);
    assert_eq!(said, held);
}

/// Notes an earlier version wrote beside cleared outputs, in their whole shape, stay with the
/// owed result they sit beside when a turn fails; a user's text that only starts like them comes
/// back as the user's.
#[test]
fn a_failed_turn_keeps_legacy_notes_with_their_result_and_gives_back_a_lookalike() {
    const NOTES: &str = "<cleared-output-notes>\nNotes on the tool outputs above, written \
         before they were cleared:\nx\n</cleared-output-notes>";
    const LOOKALIKE: &str = "<cleared-output-notes> explain this tag";
    let (asked, _, mut kept) = need!(look_call_and_result());
    kept.push(UserContent::text(NOTES));
    let mut beside = kept.clone();
    beside.push(UserContent::text(LOOKALIKE));
    let read_it = Message::user("read it");
    let initial = [
        read_it.clone(),
        asked.clone(),
        Message::User { content: beside },
    ];
    let held = [read_it, asked, Message::User { content: kept }];
    let (recalled, said) = fail_with_history(initial, true);
    assert_eq!(recalled, [format!("{LOOKALIKE}\n\ngo")]);
    assert_eq!(said, held);
}

/// A failed reply stored after the results of the last reply that counts
/// goes when a call that carries on from those results fails, though no
/// message of the user's comes back.
#[test]
fn a_failed_turn_takes_a_stored_failed_reply_after_results() {
    let (asked, result, _) = need!(look_call_and_result());
    let held = [Message::user("read it"), asked, result];
    let failed = AssistantMessage::new(vec![AssistantContent::text("half")])
        .with_stop(StopReason::Error("overloaded".to_owned()));
    let mut initial = held.to_vec();
    initial.push(Message::Assistant(failed));
    // A call that carries on from the results, as a restart's does.
    let (recalled, said) = fail_with_history(initial, false);
    assert!(recalled.is_empty());
    assert_eq!(said, held);
}

/// A titled user's message, such as a chat bridge's or a skill's, is not
/// the local user's own: a failed turn takes it out of the conversation,
/// as every user's message no model answered, but hands nothing back to
/// the local input, and says it was taken out.
#[test]
fn a_failed_turn_takes_a_titled_users_message_without_giving_it_back() {
    let mut app = app();
    collect_recalled(&mut app);
    let model = Model::from_stream_turns([answer("hi"), no_credit()]);
    let agent = agent_on(&mut app, &model);
    let ended_n = |n| move |world: &mut World| world.resource::<Ended>().0.len() == n;
    assert!(run_until(&mut app, ended_n(1)), "{:?}", notices(&app));
    let remote =
        Incoming::new("deploy it", DeliveryMode::Steer).with_author(Author::user().titled("ana"));
    app.world_mut().trigger(Deliver {
        entity: agent,
        message: remote,
    });
    assert!(run_until(&mut app, ended_n(2)), "{:?}", notices(&app));
    app.update();
    assert!(app.world().resource::<RecalledTexts>().0.is_empty());
    assert_eq!(conversation(&app, agent).len(), 2, "only go and hi stay");
    let told = notices(&app);
    assert!(
        told.iter().any(|notice| notice.contains("taken out")),
        "{told:?}"
    );
}

/// An image sent to a model that does not read images goes as its name,
/// and the user is told; the model call still goes.
#[test]
fn an_image_to_a_model_that_reads_none_goes_as_its_name() {
    let mut app = app();
    let model = Model::from_stream_turns([answer("a cat, I guess")]);
    let mut spec = need_ok!(Catalog::builtin().resolve("deepseek/deepseek-flash"))
        .spec
        .clone();
    spec.input.image = false;
    let spec = Arc::new(spec);
    let handler = ModelAdapter::<Completion>::new(spec.reference(), model.clone());
    let connection = Connection {
        spec,
        handler: Handler(ErasedHandler::new(handler)),
    };
    let agent = first_agent(&mut app).unwrap_or(Entity::PLACEHOLDER);
    let world = app.world_mut();
    world.entity_mut(agent).insert(connection);
    let image = UserContent::image_base64("iVBORw0KGgo=", None, None);
    let mut message = Incoming::new("", DeliveryMode::Steer);
    message.parts = vec![MessagePart::Attachment(Attachment {
        label: "cat.png".to_owned(),
        content: image,
    })];
    world.trigger(Deliver {
        entity: agent,
        message,
    });
    assert_ended(&mut app);
    let sent = model.requests();
    let last = sent.first().and_then(|request| request.chat_history.last());
    let content = match last.map(|message| &**message) {
        Some(Message::User { content }) => content.to_vec(),
        _ => Vec::new(),
    };
    assert_eq!(content, [UserContent::text("cat.png")]);
    let told = notices(&app);
    assert!(
        told.iter()
            .any(|notice| notice
                .ends_with("does not read images, so cat.png is sent as its name only.")),
        "{told:?}"
    );
}

/// Says it exited cleanly; only reads, as its annotations say.
struct Probe;
test_tool!(
    Probe,
    name = "probe",
    desc = "Probes.",
    annotations = ToolAnnotations::default().with_read_only(true),
    call(self, context, _) => {
        context.insert_result(ExitStatus::Exited(0))?;
        Ok("probed".to_owned())
    }
);

/// What settled tool calls published.
#[derive(Resource, Default)]
struct Facts(Vec<ExitStatus>);

#[test]
fn a_tools_annotations_give_its_footprint_and_what_it_publishes_lands_on_its_call() {
    let mut app = app();
    app.add_tool(Probe).init_resource::<Facts>().add_observer(
        |settled: On<Add<Settled>>, calls: Query<&Published>, mut facts: ResMut<Facts>| {
            let published = calls.get(settled.entity).ok();
            let status = published.and_then(|published| published.0.get::<ExitStatus>().ok());
            facts.0.extend(status.flatten());
        },
    );
    let model = Model::from_stream_turns([reply(&[("probe", "p1")]), answer("done")]);
    let agent = agent_on(&mut app, &model);
    assert_messages(&mut app, agent, 4);
    let world = app.world_mut();
    let mut tools = world.query::<(&ToolDef, &Footprint)>();
    let footprint = tools
        .iter(world)
        .find(|(def, _)| def.0.name.as_str() == "probe")
        .map(|(_, footprint)| footprint.0.clone());
    assert_eq!(footprint, Some(Touches::Reads(Scope::Anything)));
    assert_eq!(app.world().resource::<Facts>().0, [ExitStatus::Exited(0)]);
    let probe = records(&app).into_iter().find(
        |record| matches!(&record.kind, EffectKind::ToolCall { name, .. } if name == "probe"),
    );
    let recorded = probe
        .and_then(|record| record.published)
        .and_then(|output| output.get::<ExitStatus>().ok().flatten());
    assert_eq!(recorded, Some(ExitStatus::Exited(0)));
}

/// The answers of side calls, as they settled.
#[derive(Resource, Default)]
struct SideAnswers(Vec<String>);

#[test]
fn a_side_call_is_built_from_its_agent_and_leaves_the_conversation_alone() {
    let mut app = app();
    let ask = |mut calls: Query<&mut ModelRequest, (Added<Admitted>, With<SideCall>)>| {
        for mut call in &mut calls {
            let question = Entry::new(Message::user("And in one word?"));
            if let Some(history) = &mut call.history {
                history.push(question.by(Author::plugin("side")));
            }
        }
    };
    app.init_resource::<SideAnswers>()
        .add_systems(AgentPass, ask.in_set(Stage::Prepare))
        .add_observer(
            |settled: On<Add<Settled>>,
             calls: Query<&Outcome, With<SideCall>>,
             mut answers: ResMut<SideAnswers>| {
                let reply = calls.get(settled.entity).ok().and_then(Outcome::completion);
                let text = reply.and_then(|reply| reply.message()?.final_answer());
                answers.0.extend(text);
            },
        );
    let model = Model::from_stream_turns([answer("hello there"), answer("hi")]);
    let agent = agent_on(&mut app, &model);
    let said = |world: &mut World| world.get::<Conversation>(agent).map(|c| c.messages().len());
    assert!(run_until(&mut app, |world| said(world) == Some(2)));
    app.world_mut().spawn(SideCall(agent));
    let answered = run_until(&mut app, |world| {
        !world.resource::<SideAnswers>().0.is_empty()
    });
    assert!(answered, "{:?}", notices(&app));
    assert_eq!(app.world().resource::<SideAnswers>().0, ["hi"]);
    assert_eq!(
        conversation(&app, agent).len(),
        2,
        "the conversation is left alone"
    );
    let requests = model.requests();
    let (Some(turn), Some(side)) = (requests.first(), requests.get(1)) else {
        return;
    };
    assert_eq!(side.system_instructions(), turn.system_instructions());
    assert_eq!(side.tools.len(), turn.tools.len());
    // The agent has no system prompt here: the conversation and the
    // question.
    assert_eq!(side.chat_history.len(), 3, "{:?}", side.chat_history);
}

/// How each turn that ended was numbered: its index and first message.
#[derive(Resource, Default)]
struct Numbered(Vec<(u64, usize)>);

/// Carries the first turn that would end with an answer on, with a
/// `Queue` nudge from a plugin.
fn nudge(
    turns: Query<(&TurnOf, &TurnOutcome), Added<TurnOutcome>>,
    mut nudged: Local<bool>,
    mut commands: Commands,
) {
    for (&TurnOf(agent), outcome) in &turns {
        if matches!(outcome, TurnOutcome::Answered(_)) && !*nudged {
            *nudged = true;
            let nudge = Deliver::new(agent, "And the tests?", DeliveryMode::Queue);
            commands.trigger(nudge.with_author(Author::plugin("nudge")));
        }
    }
}

#[test]
fn a_reviewer_carries_a_turn_on_with_a_queued_nudge() {
    let mut app = app();
    app.init_resource::<Numbered>()
        .add_observer(
            |settled: On<Add<Settled>>,
             turns: Query<(&Turn, &ForAgent)>,
             agents: Query<&Conversation>,
             mut log: ResMut<Numbered>| {
                let Ok((turn, agent)) = turns.get(settled.entity) else {
                    return;
                };
                let conversation = agents.get(agent.0).ok();
                let first = conversation.map(|conversation| conversation.start_of(turn.start));
                log.0.extend(first.map(|first| (turn.index, first)));
            },
        )
        .add_systems(AgentPass, nudge.in_set(Stage::Review));
    let model = Model::from_stream_turns([answer("first"), answer("second"), answer("third")]);
    let agent = agent_on(&mut app, &model);
    assert_ended_n(&mut app, 1);
    // One turn: the nudge carried it on instead of ending it.
    assert_answered(&app, "second");
    assert_eq!(model.request_count(), 2);
    let second = model.requests().get(1).map(serde_json::to_string);
    assert!(
        matches!(&second, Some(Ok(sent)) if sent.contains("And the tests?")),
        "{second:?}"
    );
    assert!(!has::<ActiveTurn>(&app, agent));
    // The next turn begins after the four messages of the first.
    steer(&mut app, agent, "again");
    assert_ended_n(&mut app, 2);
    assert_eq!(app.world().resource::<Numbered>().0, [(0, 0), (1, 4)]);
}

/// The hold a reviewer put on a turn's proposed end.
#[derive(Resource, Default)]
struct Judging(Option<(Entity, Entity)>);

/// Holds each turn's proposed answer while it is judged.
fn hold_answers(
    turns: Query<(Entity, &TurnOutcome), Added<TurnOutcome>>,
    mut judging: ResMut<Judging>,
    mut commands: Commands,
) {
    for (turn, outcome) in &turns {
        if matches!(outcome, TurnOutcome::Answered(_)) {
            let hold = commands.spawn((Name::new("judging"), HoldOf(turn))).id();
            judging.0 = Some((turn, hold));
        }
    }
}

#[test]
fn a_held_proposal_keeps_the_turn_until_a_reviewer_replaces_it() {
    let mut app = app();
    app.init_resource::<Judging>()
        .add_systems(AgentPass, hold_answers.in_set(Stage::Review));
    let model = Model::from_stream_turns([answer("good enough?")]);
    let agent = agent_on(&mut app, &model);
    let held = |world: &mut World| world.resource::<Judging>().0.is_some();
    assert!(run_until(&mut app, held));
    tick(&mut app, 5);
    // Every call settled and went; the held proposal keeps the turn.
    assert!(has::<ActiveTurn>(&app, agent));
    assert!(ended(&app).is_empty());
    let world = app.world_mut();
    assert_eq!(world.query::<&Effect>().iter(world).count(), 0);
    let (turn, hold) = need!(world.resource::<Judging>().0);
    let failed = TurnOutcome::Failed(TurnFailure::final_failure("not good enough"));
    world.entity_mut(turn).insert(failed);
    world.despawn(hold);
    app.update();
    assert_failed_why(&app, "not good enough");
    assert!(!has::<ActiveTurn>(&app, agent));
}

#[test]
fn a_hold_on_a_proposed_end_goes_when_the_turn_carries_on() {
    let mut app = app();
    app.init_resource::<Judging>()
        .add_systems(AgentPass, hold_answers.in_set(Stage::Review));
    let model = Model::from_stream_turns([answer("first"), answer("second"), answer("third")]);
    let agent = agent_on(&mut app, &model);
    let judged = |app: &App| app.world().resource::<Judging>().0;
    let held = |world: &mut World| world.resource::<Judging>().0.is_some();
    assert!(run_until(&mut app, held));
    let (turn, first) = need!(judged(&app));
    // A message the agent accepts carries the turn on: the hold on the
    // answer it took away goes with it.
    let more = Deliver::new(agent, "more", DeliveryMode::Steer);
    app.world_mut().trigger(more);
    let asked = |count| {
        let model = model.clone();
        move |_: &mut World| model.request_count() == count
    };
    assert!(run_until(&mut app, asked(2)));
    assert!(app.world().get_entity(first).is_err(), "the first hold");
    let held_again = |world: &mut World| {
        world
            .resource::<Judging>()
            .0
            .is_some_and(|(_, hold)| hold != first)
    };
    assert!(run_until(&mut app, held_again));
    let (_, second) = need!(judged(&app));
    // So does a new turn call.
    let call = (TurnCall, CallOf(turn), ForAgent(agent));
    app.world_mut().spawn(call);
    assert!(run_until(&mut app, asked(3)));
    assert!(app.world().get_entity(second).is_err(), "the second hold");
    let held_last = |world: &mut World| {
        world
            .resource::<Judging>()
            .0
            .is_some_and(|(_, hold)| hold != second)
    };
    assert!(run_until(&mut app, held_last));
    // Releasing the one hold left on the last answer ends the turn.
    if let Some((_, last)) = judged(&app) {
        app.world_mut().despawn(last);
    }
    assert_ended(&mut app);
    assert_answered(&app, "third");
}

#[test]
fn a_messages_parts_go_to_the_model_in_its_authors_order() {
    let mut app = app();
    let model = Model::from_stream_turns([answer("a cat")]);
    let agent = first_agent(&mut app).unwrap_or(Entity::PLACEHOLDER);
    let conn = need!(connection_for(&model, "anthropic/claude-fable-5"));
    assert!(conn.spec.input.image);
    let world = app.world_mut();
    world.entity_mut(agent).insert(conn);
    let image = UserContent::image_base64("iVBORw0KGgo=", None, None);
    let mut message =
        Incoming::new("look", DeliveryMode::Steer).with_author(Author::plugin("eyes"));
    let picture = Attachment {
        label: "cat.png".to_owned(),
        content: image.clone(),
    };
    message.parts.push(MessagePart::Attachment(picture));
    world.spawn((message, ForAgent(agent)));
    let done = run_until(&mut app, |world| {
        world
            .get::<Conversation>(agent)
            .is_some_and(|c| c.messages().len() == 2)
    });
    assert!(done, "{:?}", notices(&app));
    let conversation = app.world().get::<Conversation>(agent);
    let first = conversation.and_then(|c| c.entries().next());
    let header = Author::plugin("eyes").header().unwrap_or_default();
    let said = UserContent::text(format!("{header}\nlook"));
    assert!(
        matches!(first, Some(entry)
            if entry.author == Some(&Author::plugin("eyes"))
                && matches!(entry.message, Message::User { content }
                    if content.iter().eq([&said, &image]))),
        "{first:?}"
    );
}

/// Takes over the user's messages that start with `!`, as a shell would.
fn run_in_shell(mut typed: Query<(&Incoming, &mut Decision), (ReadyToStart, IncomingMessages)>) {
    for (typed, mut decision) in &mut typed {
        if typed.author.kind == AuthorKind::User && typed.text().starts_with('!') {
            decision.decide(Decider::plugin("test"), Outcome::custom("ran in a shell"));
        }
    }
}

/// The record of the message whose text is `text`.
fn message_record(app: &App, text: &str) -> Option<EffectRecord> {
    let sent = |record: &EffectRecord| match &record.kind {
        EffectKind::Custom { kind, payload } => {
            &**kind == "message"
                && payload.get("text").and_then(serde_json::Value::as_str) == Some(text)
        }
        _ => false,
    };
    records(app).into_iter().find(sent)
}

#[test]
fn a_message_taken_over_in_gate_is_never_delivered_and_one_accepted_carries_the_turn_on() {
    let mut app = app();
    app.init_resource::<Judging>().add_systems(
        AgentPass,
        (
            hold_answers.in_set(Stage::Review),
            run_in_shell.in_set(Stage::Gate),
        ),
    );
    let model = Model::from_stream_turns([answer("first"), answer("second")]);
    let agent = agent_on(&mut app, &model);
    let held = |world: &mut World| world.resource::<Judging>().0.is_some();
    assert!(run_until(&mut app, held));
    let typed = |text: &str| Deliver::new(agent, text, DeliveryMode::Steer);
    // Taken over while the turn's answer is held: it neither reaches the
    // model nor carries the turn on.
    app.world_mut().trigger(typed("!ls"));
    tick(&mut app, 3);
    assert_eq!(model.request_count(), 1);
    assert!(has::<ActiveTurn>(&app, agent));
    let taken = message_record(&app, "!ls");
    assert!(
        taken.as_ref().is_some_and(|record| {
            record.disposition == Disposition::AnsweredBeforeStart
                && output(&record.outcome).contains("ran in a shell")
        }),
        "{taken:?}"
    );
    // Accepted, a message carries the answered turn on at once.
    let first_hold = app.world().resource::<Judging>().0.map(|(_, hold)| hold);
    app.world_mut().trigger(typed("and the tests?"));
    let asked_again = |_: &mut World| model.request_count() == 2;
    assert!(run_until(&mut app, asked_again), "{:?}", notices(&app));
    let second = model.requests().get(1).map(serde_json::to_string);
    assert!(
        matches!(&second, Some(Ok(sent)) if sent.contains("and the tests?") && !sent.contains("!ls")),
        "{second:?}"
    );
    let held_again =
        |world: &mut World| world.resource::<Judging>().0.map(|(_, hold)| hold) != first_hold;
    assert!(run_until(&mut app, held_again));
    if let Some((_, hold)) = app.world().resource::<Judging>().0 {
        app.world_mut().despawn(hold);
    }
    assert_ended(&mut app);
    assert_answered(&app, "second");
    let said = serde_json::to_string(&conversation(&app, agent)).unwrap_or_default();
    assert!(
        !said.contains("!ls") && said.contains("and the tests?"),
        "{said}"
    );
    // An idle agent starts no turn with a message taken over.
    app.world_mut().trigger(typed("!pwd"));
    tick(&mut app, 3);
    assert!(!has::<ActiveTurn>(&app, agent));
    assert_eq!(model.request_count(), 2);
    assert!(message_record(&app, "!pwd").is_some());
}

/// A sender takes back a note its busy agent accepted and was not given
/// yet by deciding it: it leaves the inbox and never reaches the
/// conversation, though the turn ends without another model call.
#[test]
fn an_accepted_note_withdrawn_by_deciding_it_is_never_delivered() {
    let mut app = app();
    app.init_resource::<Judging>()
        .add_systems(AgentPass, hold_answers.in_set(Stage::Review));
    let model = Model::from_stream_turns([answer("done")]);
    let agent = agent_on(&mut app, &model);
    let held = |world: &mut World| world.resource::<Judging>().0.is_some();
    assert!(run_until(&mut app, held));
    let note = |text: &str| {
        let note = Incoming::new(text, DeliveryMode::Inform).with_author(Author::plugin("check"));
        (note, ForAgent(agent))
    };
    let kept = app.world_mut().spawn(note("the docs build")).id();
    let taken_back = app.world_mut().spawn(note("the tests fail")).id();
    let accepted = |world: &mut World| {
        world.get::<Started>(kept).is_some() && world.get::<Started>(taken_back).is_some()
    };
    assert!(run_until(&mut app, accepted));
    if let Some(mut decision) = app.world_mut().get_mut::<Decision>(taken_back) {
        decision.decide(Decider::plugin("test"), Outcome::custom("withdrawn"));
    }
    app.update();
    if let Some((_, hold)) = app.world().resource::<Judging>().0 {
        app.world_mut().despawn(hold);
    }
    assert_ended(&mut app);
    let said = serde_json::to_string(&conversation(&app, agent)).unwrap_or_default();
    assert!(
        said.contains("the docs build") && !said.contains("the tests fail"),
        "{said}"
    );
    assert_eq!(model.request_count(), 1);
}

/// The holds a reviewer put on tool calls as they answered.
#[derive(Resource, Default)]
struct Reviewing(Vec<Entity>);

/// Holds each tool call's answer while it is reviewed.
fn hold_results(
    calls: Query<Entity, (ReadyToSettle, ToolCalls, Added<Outcome>)>,
    mut reviewing: ResMut<Reviewing>,
    mut commands: Commands,
) {
    for call in &calls {
        reviewing.0.push(commands.spawn(HoldOf(call)).id());
    }
}

/// A steering message its sender takes back by deciding it is never sent,
/// even when the turn's next call is built in the frame it was decided,
/// and the message sent in its place goes instead.
#[test]
fn a_steering_message_taken_back_as_the_next_call_is_built_is_never_sent() {
    let mut app = app();
    app.init_resource::<Reviewing>()
        .add_systems(AgentPass, hold_results.in_set(Stage::Review));
    let turns = [reply(&[("look", "1")]), answer("ok"), answer("done")];
    let model = Model::from_stream_turns(turns);
    let agent = agent_on(&mut app, &model);
    let held = |world: &mut World| !world.resource::<Reviewing>().0.is_empty();
    assert!(run_until(&mut app, held));
    let steer = |text: &str| (Incoming::new(text, DeliveryMode::Steer), ForAgent(agent));
    let old = app.world_mut().spawn(steer("use tabs")).id();
    let accepted = |world: &mut World| world.get::<Started>(old).is_some();
    assert!(run_until(&mut app, accepted));
    // In one frame: taken back, sent again changed, and the result let go.
    let world = app.world_mut();
    if let Some(mut decision) = world.get_mut::<Decision>(old) {
        decision.decide(Decider::plugin("test"), Outcome::custom("taken back"));
    }
    world.spawn(steer("use spaces"));
    for hold in std::mem::take(&mut world.resource_mut::<Reviewing>().0) {
        world.despawn(hold);
    }
    let done =
        |world: &mut World| model.request_count() == 3 && world.get::<ActiveTurn>(agent).is_none();
    assert!(run_until(&mut app, done), "{:?}", notices(&app));
    let sent = serde_json::to_string(&model.requests()).unwrap_or_default();
    assert!(
        !sent.contains("use tabs") && sent.contains("use spaces"),
        "{sent}"
    );
    let said = serde_json::to_string(&conversation(&app, agent)).unwrap_or_default();
    assert!(
        !said.contains("use tabs") && said.contains("use spaces"),
        "{said}"
    );
}

/// The text each [`Recalled`] handed back.
#[derive(Resource, Default)]
struct RecalledTexts(Vec<String>);

/// A model call that fails for good: the account is out of credit.
fn no_credit() -> Vec<MockStreamEvent> {
    let refused =
        ProviderResponseError::without_status("insufficient credit").with_transient(Some(false));
    vec![MockStreamEvent::Error(MockError::ProviderResponse(refused))]
}

/// Keeps the text of each [`Recalled`] in [`RecalledTexts`].
fn collect_recalled(app: &mut App) {
    app.init_resource::<RecalledTexts>().add_systems(
        Last,
        |mut read: MessageReader<Recalled>, mut texts: ResMut<RecalledTexts>| {
            for recalled in read.read() {
                texts.0.push(recalled.text.clone());
            }
        },
    );
}

/// What a stopped turn did not send is handed back to the user, though
/// something holds it.
#[test]
fn a_message_a_stopped_turn_did_not_send_is_handed_back() {
    let mut app = app();
    collect_recalled(&mut app);
    app.init_resource::<Reviewing>()
        .add_systems(AgentPass, hold_results.in_set(Stage::Review));
    let model = Model::from_stream_turns([reply(&[("look", "1")]), answer("done")]);
    let agent = agent_on(&mut app, &model);
    let held = |world: &mut World| !world.resource::<Reviewing>().0.is_empty();
    assert!(run_until(&mut app, held));
    let message = (
        Incoming::new("use tabs", DeliveryMode::Steer),
        ForAgent(agent),
    );
    let message = app.world_mut().spawn(message).id();
    assert!(run_until(&mut app, |world| world
        .get::<Started>(message)
        .is_some()));
    app.world_mut().spawn(HoldOf(message));
    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    assert_eq!(app.world().resource::<RecalledTexts>().0, ["use tabs"]);
    steer(&mut app, agent, "and now?");
    let done =
        |world: &mut World| model.request_count() == 2 && world.get::<ActiveTurn>(agent).is_none();
    assert!(run_until(&mut app, done), "{:?}", notices(&app));
    let last = model.requests().last().map(serde_json::to_string);
    assert!(
        matches!(&last, Some(Ok(sent)) if !sent.contains("use tabs")),
        "{last:?}"
    );
}

/// A held message keeps back those sent to its agent after it, which the
/// gates still see, until it is let go, dropped, replaced or sent to another
/// agent.
#[test]
fn a_held_message_keeps_back_the_later_ones_to_its_agent() {
    for way in ["let go", "dropped", "replaced", "redirected"] {
        let mut app = app();
        let gate = |mut mail: Query<(&Incoming, &mut Decision), ReadyToStart>| {
            for (message, mut decision) in &mut mail {
                if message.text() == "taken" {
                    decision.decide(Decider::plugin("test"), Outcome::custom("taken"));
                }
            }
        };
        app.add_systems(AgentPass, gate.in_set(Stage::Gate));
        let world = app.world_mut();
        let [agent, other] = [(), ()].map(|()| spawn_root(world, ()).id());
        let [first, second, taken, elsewhere] = [
            ("first", agent),
            ("second", agent),
            ("taken", agent),
            ("elsewhere", other),
        ]
        .map(|(text, agent)| {
            let message = Incoming::new(text, DeliveryMode::Inform);
            world.spawn((message, ForAgent(agent))).id()
        });
        let hold = world.spawn(HoldOf(first)).id();
        tick(&mut app, 2);
        assert!(!has::<Started>(&app, first) && !has::<Started>(&app, second));
        assert_eq!(conversation(&app, agent), [], "{way}");
        assert_eq!(conversation(&app, other), [Message::user("elsewhere")]);
        assert!(app.world().get_entity(taken).is_err(), "a gate took it");
        assert!(app.world().get_entity(elsewhere).is_err());
        let world = app.world_mut();
        match way {
            "let go" => world.despawn(hold),
            "dropped" => world.despawn(first),
            "replaced" => {
                let next = Incoming::new("instead", DeliveryMode::Inform);
                let next = world.spawn((next, ForAgent(other))).id();
                world.entity_mut(first).insert(SupersededBy(next));
                true
            }
            _ => {
                world.entity_mut(first).insert(ForAgent(other));
                true
            }
        };
        app.update();
        let left = match way {
            "let go" => vec![Message::user("first"), Message::user("second")],
            _ => vec![Message::user("second")],
        };
        assert_eq!(conversation(&app, agent), left, "{way}");
    }
}

/// A reply cut off at the length limit before it answered.
fn cut_off() -> Vec<MockStreamEvent> {
    vec![
        MockStreamEvent::Reasoning {
            id: "r".to_owned(),
            text: "Let me think about".to_owned(),
        },
        MockStreamEvent::FinalResponse(Finish {
            reason: Some(FinishReason::Length),
            ..Finish::default()
        }),
    ]
}

/// Carries on each turn the kernel proposes to fail, once, by calling the
/// model again.
fn continue_once(
    turns: Query<(Entity, &TurnOf, &TurnOutcome), Added<TurnOutcome>>,
    mut continued: Local<bool>,
    mut commands: Commands,
) {
    for (turn, &TurnOf(agent), outcome) in &turns {
        if matches!(outcome, TurnOutcome::Failed(_)) && !*continued {
            *continued = true;
            commands.spawn((TurnCall, CallOf(turn), ForAgent(agent)));
        }
    }
}

#[test]
fn a_length_cutoff_is_a_proposal_that_a_new_turn_call_carries_on() {
    let mut app = app();
    app.add_systems(AgentPass, continue_once.in_set(Stage::Review));
    let model = Model::from_stream_turns([cut_off(), answer("done")]);
    let agent = agent_on(&mut app, &model);
    assert_ended(&mut app);
    assert_answered(&app, "done");
    assert_eq!(model.request_count(), 2);
    // The proposal was carried on from: no failure shown, the message kept.
    assert!(
        !notices(&app).iter().any(|notice| notice.contains("failed")),
        "{:?}",
        notices(&app)
    );
    let first = conversation(&app, agent).into_iter().next();
    assert!(matches!(first, Some(Message::User { .. })), "{first:?}");
}

#[test]
fn a_turn_a_plugin_fails_starts_nothing_more_and_ends_with_its_reason() {
    let mut app = app();
    let budget = |calls: Query<&CallOf, (ReadyToStart, With<TurnCall>)>, mut commands: Commands| {
        for &CallOf(turn) in &calls {
            let over = TurnOutcome::Failed(TurnFailure::final_failure("over budget"));
            commands.entity(turn).insert(over);
        }
    };
    app.add_systems(AgentPass, budget.in_set(Stage::Gate));
    let model = Model::from_stream_turns([answer("never")]);
    let agent = agent_on(&mut app, &model);
    assert_ended(&mut app);
    assert_failed_why(&app, "over budget");
    assert_eq!(model.request_count(), 0, "the turn's call never started");
    assert_eq!(conversation(&app, agent), [], "the message is given back");
    let models: Vec<_> = model_records(&app)
        .iter()
        .map(|record| (record.disposition, record.started_ms.is_none()))
        .collect();
    assert_eq!(models, [(Disposition::AnsweredBeforeStart, true)]);
}

/// A model that streams the start of an answer, then never finishes.
fn halfway() -> Handler {
    stalling_stream_handler(
        "halfway",
        vec![StreamEvent::Text {
            part: Part::new(0),
            text: "The answer is".to_owned(),
        }],
    )
}

/// A model that opens a `write` call, streams this much of its arguments,
/// then never finishes.
fn halfway_call(fragment: &'static str) -> Handler {
    let part = Part::new(0);
    let mut events = vec![StreamEvent::Start {
        part,
        kind: PartKind::ToolCall,
        name: ToolName::new("write").ok(),
    }];
    if !fragment.is_empty() {
        events.push(StreamEvent::Arguments {
            part,
            json: fragment.to_owned(),
        });
    }
    stalling_stream_handler("halfway-call", events)
}

/// A call stopped while its arguments stream, or before the first of them,
/// is kept in the stopped reply as the model sent it, with nothing made
/// up, named by the stop's record, and never run, nor after a restore.
#[test]
fn a_call_stopped_while_it_streams_is_kept_and_never_runs() {
    for fragment in [r#"{"path": "big.py", "content": "print("#, ""] {
        let mut app = app();
        let model = Model::from_stream_turns([answer("unused")]);
        let agent = agent_on(&mut app, &model);
        set_handler(&mut app, agent, halfway_call(fragment));
        let streaming = |world: &mut World| {
            let mut partials = world.query_filtered::<&Partial, With<TurnCall>>();
            partials.iter(world).any(|partial| {
                partial.calls.iter().any(|call| {
                    call.streaming
                        .as_ref()
                        .is_some_and(|(_, json)| json == fragment)
                })
            })
        };
        assert!(run_until(&mut app, streaming), "{:?}", notices(&app));
        app.world_mut().trigger(StopTurn::new(agent));
        tick(&mut app, 3);
        let said = conversation(&app, agent);
        let reply = said.last().and_then(|message| match message {
            Message::Assistant(reply) if matches!(reply.stop, Some(StopReason::Aborted(_))) => {
                Some(reply)
            }
            _ => None,
        });
        assert!(reply.is_some(), "the stopped reply is kept: {said:?}");
        let calls: Vec<_> = reply
            .into_iter()
            .flat_map(|reply| reply.tool_calls())
            .collect();
        assert_eq!(calls.len(), 1, "{said:?}");
        let call = need!(calls.first());
        assert_eq!(call.function.name.as_str(), "write");
        assert_eq!(call.function.invalid_arguments.as_deref(), Some(fragment));
        let shown = call.function.arguments.get("path");
        let expected = (!fragment.is_empty()).then(|| serde_json::json!("big.py"));
        assert_eq!(shown, expected.as_ref());
        let world = app.world_mut();
        let requests = world.query::<&ToolRequest>().iter(world).count();
        assert_eq!(requests, 0, "the call never became a call to run");
        let conversation = need!(world.get::<Conversation>(agent));
        let ended = conversation
            .turns()
            .last()
            .and_then(|(_, record)| record.end);
        // The cut call is named by its place in the kept reply.
        let reply = conversation.entries().next_back().map(|entry| entry.id);
        let cut = reply.map(|reply| vec![CallRef { reply, index: 0 }]);
        assert!(
            matches!(&ended, Some(TurnEnd::Stopped { calls, .. }) if Some(calls) == cut.as_ref()),
            "{ended:?}"
        );
        // A restore finds nothing owed, so nothing of it runs then either.
        assert_eq!(conversation.pending_calls(), []);
    }
}

#[test]
fn an_interrupt_ends_the_turn_at_once_and_settles_its_held_and_streaming_calls() {
    let mut app = app();
    let agent = start_halfway(&mut app);
    let world = app.world_mut();
    let turn = need!(world.get::<ActiveTurn>(agent).map(ActiveTurn::turn));
    let check = world
        .spawn((open("check"), CallOf(turn), ForAgent(agent)))
        .id();
    let hold = world.spawn(HoldOf(check)).id();
    app.update();
    let world = app.world_mut();
    world.trigger(StopTurn::new(agent));
    world.flush();
    // At once: the hold is gone, the held call answered and settled, the
    // turn ended as stopped, and the streamed text kept.
    assert!(world.get_entity(hold).is_err());
    let answered = world.get::<Outcome>(check).map(|outcome| outcome.0.clone());
    assert!(
        matches!(&answered, Some(Err(report)) if report.message == "the user stopped the turn"),
        "{answered:?}"
    );
    assert!(world.get::<Settled>(check).is_some());
    assert!(world.get::<ActiveTurn>(agent).is_none());
    assert!(matches!(
        world.get::<TurnOutcome>(turn),
        Some(TurnOutcome::Stopped(stop)) if *stop.cause() == StopCause::User
    ));
    assert!(world.get::<Settled>(turn).is_some());
    assert!(world.get::<Started>(check).is_none());
    let said = conversation(&app, agent);
    let kept = said.last().and_then(|message| message.final_answer());
    assert_eq!(kept.as_deref(), Some("The answer is"), "{said:?}");
    // Kept as stopped, never as an answer: the request is halted, and the
    // next message comes after the stopped note.
    let aborted = matches!(said.last(), Some(Message::Assistant(reply))
        if matches!(reply.stop, Some(StopReason::Aborted(_))));
    assert!(aborted, "{said:?}");
    let world = app.world_mut();
    if let Some(mut conversation) = world.get_mut::<Conversation>(agent) {
        assert_eq!(conversation.halted(), Some(Halt::Stopped));
        let ended = conversation
            .turns()
            .last()
            .and_then(|(_, record)| record.end);
        // The record ends at the kept text; the held call was no call of
        // the reply, so the stop answered none.
        let at = conversation.entries().next_back().map(|entry| entry.id);
        let stopped = TurnEnd::Stopped {
            by: Some(StopCause::User),
            at,
            calls: Vec::new(),
        };
        assert_eq!(ended, Some(stopped));
        conversation.push(Message::user("never mind"));
        let note = conversation.entries().rev().nth(1);
        assert!(note.is_some_and(|entry| entry.is_stop_marker()));
    }
    // A late release starts nothing.
    tick(&mut app, 3);
    assert!(app.world().get_entity(check).is_err(), "settled, then gone");
    assert!(
        matches!(ended(&app).as_slice(), [TurnOutcome::Stopped(stop)] if *stop.cause() == StopCause::User),
        "{:?}",
        ended(&app)
    );
    let cancelled: Vec<String> = records(&app)
        .iter()
        .filter(|record| record.disposition == Disposition::Cancelled)
        .map(|record| record.kind.name().to_owned())
        .collect();
    assert_eq!(cancelled, ["completion", "check"], "{:?}", records(&app));
}

/// A turn a plugin stops keeps what streamed, as a user's stop does: the
/// streamed text is kept as an aborted reply, and the request is kept for
/// the next turn.
#[test]
fn a_turn_a_plugin_stops_keeps_what_streamed() {
    let mut app = app();
    let agent = start_halfway(&mut app);
    let budget = StopTurn::plugin_alone(agent, "budget", "over budget");
    app.world_mut().trigger(budget);
    tick(&mut app, 3);
    assert!(
        app.world().get::<ActiveTurn>(agent).is_none(),
        "the turn ended"
    );
    let said = conversation(&app, agent);
    let kept = said.last().and_then(|message| match message {
        Message::Assistant(reply) if matches!(reply.stop, Some(StopReason::Aborted(_))) => {
            message.final_answer()
        }
        _ => None,
    });
    assert_eq!(kept.as_deref(), Some("The answer is"), "{said:?}");
    let halted = app
        .world()
        .get::<Conversation>(agent)
        .and_then(|conversation| conversation.halted());
    assert_eq!(halted, Some(Halt::Kept));
}

/// For each `StopReached`, whether its agent's turn was still on.
#[derive(Resource, Default)]
struct Reached(Vec<bool>);

/// A stop that reaches below, made while a plugin's stop of the turn
/// alone settles it, still reaches the agent: once, after its turn is gone.
#[test]
fn a_stop_made_as_a_plugins_stop_of_the_turn_alone_settles_reaches_the_agent_once_its_turn_is_gone()
{
    let mut app = app();
    let model = Model::from_stream_turns([answer("unused")]);
    let agent = agent_on(&mut app, &model);
    set_handler(&mut app, agent, halfway());
    let stop_all = |ended: On<Add<TurnOutcome>>,
                    turns: Query<(&TurnOutcome, &TurnOf)>,
                    mut commands: Commands| {
        if let Ok((TurnOutcome::Stopped(stop), &TurnOf(agent))) = turns.get(ended.entity)
            && stop.alone()
        {
            commands.trigger(StopTurn::plugin(agent, "policy", "stop all work"));
        }
    };
    let reached =
        |reached: On<StopReached>, on: Query<Has<ActiveTurn>>, mut log: ResMut<Reached>| {
            log.0.extend(on.get(reached.event_target()));
        };
    app.init_resource::<Reached>()
        .add_observer(stop_all)
        .add_observer(reached);
    assert_streamed(&mut app);
    let budget = StopTurn::plugin_alone(agent, "budget", "over budget");
    app.world_mut().trigger(budget);
    app.update();
    assert!(app.world().get::<ActiveTurn>(agent).is_none());
    assert_eq!(app.world().resource::<Reached>().0, [false]);
}

fn active_turn_call(
    world: &mut World,
) -> Option<(
    Entity,
    ModelRequest,
    Option<rig_core::effect::EffectId>,
    Entity,
)> {
    let mut calls = world.query_filtered::<(Entity, &ModelRequest, &Effect, &CallOf), (With<TurnCall>, Without<Settled>)>();
    calls
        .iter(world)
        .next()
        .map(|(call, request, effect, of)| (call, request.clone(), effect.parent, of.0))
}

/// A model call superseded while it streamed is not the turn's reply: an
/// interrupt before it settles keeps none of its text.
#[test]
fn an_interrupt_keeps_no_text_of_a_superseded_call() {
    let mut app = app();
    let agent = start_halfway(&mut app);
    let world = app.world_mut();
    let (loser, request, parent, turn) = need!(active_turn_call(world));
    let connection = need!(world.get::<Connection>(agent).cloned());
    world
        .spawn((
            request.on(connection),
            TurnCall,
            CallOf(turn),
            ForAgent(agent),
            Effect::with_parent_id(parent),
        ))
        .add_related::<SupersededBy>(&[loser]);
    world.flush();
    world.trigger(StopTurn::new(agent));
    world.flush();
    let said = conversation(&app, agent);
    assert!(
        !said
            .iter()
            .filter_map(|message| message.final_answer())
            .any(|text| text.contains("The answer is")),
        "{said:?}"
    );
}

/// Two calls of a turn streaming halfway and a third: once both name the
/// third their successor, only its reply is the turn's, and both are
/// recorded as superseded.
#[test]
fn a_race_of_any_size_commits_only_its_winner() {
    let mut app = app();
    let agent = start_halfway(&mut app);
    let world = app.world_mut();
    let (first, request, parent, turn) = need!(active_turn_call(world));
    let racing = need!(world.get::<Connection>(agent).cloned());
    let winning = Model::from_stream_turns([answer("ok")]);
    let winning = need!(connection(&winning));
    let racer = |request: ModelRequest| {
        (
            request,
            TurnCall,
            CallOf(turn),
            ForAgent(agent),
            Effect::with_parent_id(parent),
        )
    };
    let second = world.spawn(racer(request.clone().on(racing))).id();
    let two_streaming = |world: &mut World| {
        world
            .query_filtered::<&Partial, With<TurnCall>>()
            .iter(world)
            .filter(|partial| !partial.text.is_empty())
            .count()
            == 2
    };
    assert!(run_until(&mut app, two_streaming));
    let world = app.world_mut();
    let winner = world.spawn(racer(request.on(winning))).id();
    world.entity_mut(first).insert(SupersededBy(winner));
    world.entity_mut(second).insert(SupersededBy(winner));
    assert_eq!(world.get::<Supersedes>(winner).map(|of| of.len()), Some(2));
    assert_ended(&mut app);
    assert_answered(&app, "ok");
    assert_eq!(conversation(&app, agent).len(), 2);
    let mut models: Vec<_> = model_records(&app)
        .iter()
        .map(|record| record.disposition)
        .collect();
    models.sort_by_key(|disposition| format!("{disposition:?}"));
    assert_eq!(
        models,
        [
            Disposition::Ran,
            Disposition::Superseded,
            Disposition::Superseded
        ]
    );
}

/// Retires the agent of each turn that ends, as a plugin whose agents do
/// one job each does.
fn retire_when_done(
    settled: On<Add<Settled>>,
    turns: Query<&ForAgent, With<TurnOutcome>>,
    mut commands: Commands,
) {
    if let Ok(&ForAgent(agent)) = turns.get(settled.entity) {
        commands.trigger(Retire { entity: agent });
    }
}

#[test]
fn an_agent_retired_as_its_turn_ends_goes_with_the_turn() {
    let mut app = app();
    // The app's own error handler, which panics on a failed command.
    app.world_mut().remove_resource::<FallbackErrorHandler>();
    app.add_observer(retire_when_done);
    let model = Model::from_stream_turns([answer("done")]);
    let agent = agent_on(&mut app, &model);
    let gone = |world: &mut World| world.get_entity(agent).is_err();
    assert!(run_until(&mut app, gone), "{:?}", notices(&app));
    assert!(
        matches!(ended(&app).as_slice(), [TurnOutcome::Answered(_)]),
        "{:?}",
        ended(&app)
    );
    app.update();
    let world = app.world_mut();
    let turns = world.query_filtered::<(), With<Turn>>().iter(world).count();
    assert_eq!(turns, 0, "the turn went with its agent");
}

/// The agent of a turn whose reply called `stall`, once the call runs and
/// says what its result is if stopped: its output so far.
fn stalled(app: &mut App) -> Option<(Entity, Entity)> {
    app.add_tool(Stall);
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("s1", "stall", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        answer("unused"),
    ]);
    let agent = agent_on(app, &model);
    let running = |world: &mut World| {
        call_named(world, "s1").is_some_and(|call| world.get::<Started>(call).is_some())
    };
    assert!(run_until(app, running), "{:?}", notices(app));
    let call = call_named(app.world_mut(), "s1")?;
    let so_far = ToolResult::success(ToolOutput::text("partial"));
    app.world_mut()
        .entity_mut(call)
        .insert(IfStopped(Outcome::from(so_far)));
    Some((agent, call))
}

/// The record of the call of the tool `tool`: how it ended and its
/// outcome.
fn record_of(app: &App, tool: &str) -> Option<(Disposition, String)> {
    let record = tool_record(app, tool)?;
    Some((record.disposition, output(&record.outcome)))
}

#[test]
fn an_interrupted_call_answers_with_what_it_says_it_is_if_stopped() {
    let mut app = app();
    let (agent, _) = need!(stalled(&mut app));
    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    let said = conversation(&app, agent);
    let results = results_at(&said, said.len().saturating_sub(1));
    assert!(
        matches!(results.as_slice(), [(false, result)] if result.contains("partial")),
        "{said:?}"
    );
    let record = record_of(&app, "stall");
    assert!(
        matches!(&record, Some((Disposition::Cancelled, outcome)) if outcome.contains("partial")),
        "{record:?}"
    );
}

/// Never answers, and reads only.
struct Peek;
test_tool!(Peek, name = "peek", desc = "Reads forever.", call(self, _, _) => {
    std::future::pending::<()>().await;
    Ok(String::new())
});

/// A stopped call that may have changed something, a stopped one that
/// only read, and one that never started each read as rig-core's
/// `not_finished` says, beside a call that finished first. The turn's
/// record names the calls the stop answered, not the finished one.
#[test]
fn a_stopped_call_says_whether_it_ran_and_whether_it_may_have_changed_something() {
    let mut app = app();
    let paths = |path: &str| Scope::Paths(vec![PathBuf::from(path)]);
    let footprint = |touches| ToolOptions {
        footprint: Some(touches),
    };
    app.add_tool_with(Sum, footprint(Touches::Reads(paths("/work/c"))))
        .add_tool_with(Stall, footprint(Touches::Writes(paths("/work/b"))))
        .add_tool_with(Peek, footprint(Touches::Reads(paths("/work/a"))));
    // `touch` may change anything, so it waits behind the others.
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::tool_call("a1", "add", serde_json::json!({"a": 1, "b": 2})),
        MockStreamEvent::tool_call("s1", "stall", serde_json::json!({})),
        MockStreamEvent::tool_call("p1", "peek", serde_json::json!({})),
        MockStreamEvent::tool_call("t1", "touch", serde_json::json!({})),
        MockStreamEvent::final_response_with_default_usage(),
    ]]);
    let agent = agent_on(&mut app, &model);
    let running = |world: &mut World| {
        let added =
            call_named(world, "a1").is_some_and(|call| world.get::<Outcome>(call).is_some());
        added
            && ["s1", "p1"].iter().all(|id| {
                call_named(world, id).is_some_and(|call| world.get::<Started>(call).is_some())
            })
    };
    assert!(run_until(&mut app, running), "{:?}", notices(&app));
    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    let said = conversation(&app, agent);
    let results = results_at(&said, said.len().saturating_sub(1));
    let expected = [
        (false, "3"),
        (
            true,
            "Stopped: the user stopped the turn. It may have partly run; check before running it again.",
        ),
        (
            true,
            "Stopped: the user stopped the turn. It only read; run it again if you still need it.",
        ),
        (true, "Not run: the user stopped the turn."),
    ];
    let read: Vec<bool> = results
        .iter()
        .zip(expected)
        .map(|((error, result), (failed, text))| *error == failed && result.contains(text))
        .collect();
    assert_eq!(read, [true, true, true, true], "{results:?}");
    let ended = app
        .world()
        .get::<Conversation>(agent)
        .and_then(|conversation| {
            let (_, record) = conversation.turns().next_back()?;
            let mut entries = conversation.entries().rev();
            let last = entries.next().map(|entry| entry.id);
            // The reply's last three calls, by their places.
            let reply = entries.next()?.id;
            let cut: Vec<_> = (1..4).map(|index| CallRef { reply, index }).collect();
            match record.end? {
                TurnEnd::Stopped { at, calls, .. } => Some((at == last, calls == cut)),
                _ => None,
            }
        });
    assert_eq!(ended, Some((true, true)));
}

/// Stopping an idle agent's turn stops the running turns of the agents
/// below it, and only theirs, in one flush.
#[test]
fn stopping_an_idle_agent_stops_the_agents_it_spawned() {
    let mut app = app();
    let (child, call) = need!(stalled(&mut app));
    let world = app.world_mut();
    let parent = spawn_root(world, ()).id();
    let other = spawn_root(world, ()).id();
    world
        .entity_mut(child)
        .insert(<SpawnedBy as Relationship>::from(parent));
    world.flush();
    world.trigger(StopTurn::new(other));
    world.flush();
    assert!(world.get::<ActiveTurn>(child).is_some(), "not below it");
    world.trigger(StopTurn::new(parent));
    world.flush();
    assert!(world.get::<ActiveTurn>(child).is_none());
    assert!(world.get::<Settled>(call).is_some());
    let said = conversation(&app, child);
    let results = results_at(&said, said.len().saturating_sub(1));
    assert!(
        matches!(results.as_slice(), [(false, result)] if result.contains("partial")),
        "{said:?}"
    );
}

#[test]
fn a_call_of_a_failed_turn_answers_with_what_it_says_it_is_if_stopped() {
    let mut app = app();
    let (agent, call) = need!(stalled(&mut app));
    let turn = need!(app.world().get::<CallOf>(call).map(|of| of.0));
    let failed = TurnOutcome::Failed(TurnFailure::final_failure("over budget"));
    app.world_mut().entity_mut(turn).insert(failed);
    assert_ended(&mut app);
    let record = record_of(&app, "stall");
    assert!(
        matches!(&record, Some((Disposition::AnsweredWhileRunning, outcome)) if outcome.contains("partial")),
        "{record:?}"
    );
    let said = conversation(&app, agent);
    let results = said
        .iter()
        .enumerate()
        .flat_map(|(at, _)| results_at(&said, at))
        .collect::<Vec<_>>();
    assert!(
        matches!(results.as_slice(), [(false, result)] if result.contains("partial")),
        "{said:?}"
    );
}

/// What model calls streamed, as a `PostUpdate` reader saw it, and each
/// call's latest stream stamp.
#[derive(Resource, Default)]
struct Streams {
    events: Vec<(Entity, StreamEvent)>,
    stamps: Vec<(Entity, StreamTiming)>,
}

fn capture_streams(mut deltas: MessageReader<StreamDelta>, mut seen: ResMut<Streams>) {
    seen.events.extend(
        deltas
            .read()
            .map(|delta| (delta.effect, delta.event.clone())),
    );
}

#[test]
fn every_streamed_event_reaches_a_late_reader_in_order() {
    let mut app = app();
    let thought = MockStreamEvent::ReasoningDelta {
        id: "r".to_owned(),
        reasoning: "hm".to_owned(),
    };
    // Two parallel tool calls whose arguments stream interleaved, then an
    // answer.
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call_name_delta("l1", "look"),
            MockStreamEvent::tool_call_name_delta("t1", "touch"),
            MockStreamEvent::tool_call_arguments_delta("l1", "{\"a\":"),
            MockStreamEvent::tool_call_arguments_delta("t1", "{}"),
            MockStreamEvent::tool_call_arguments_delta("l1", "1}"),
            MockStreamEvent::tool_call_end("l1"),
            MockStreamEvent::tool_call_end("t1"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            thought,
            MockStreamEvent::text("Hel"),
            MockStreamEvent::text("lo"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    app.init_resource::<Streams>().add_systems(
        PostUpdate,
        |mut deltas: MessageReader<StreamDelta>,
         calls: Query<(Entity, &StreamTiming), (With<TurnCall>, Changed<StreamTiming>)>,
         mut seen: ResMut<Streams>| {
            let read = deltas
                .read()
                .map(|delta| (delta.effect, delta.event.clone()));
            seen.events.extend(read);
            for (call, stamp) in &calls {
                seen.stamps.retain(|(seen, _)| *seen != call);
                seen.stamps.push((call, *stamp));
            }
        },
    );
    let agent = agent_on(&mut app, &model);
    assert_ended(&mut app);
    let seen = app.world().resource::<Streams>();
    // Both calls, the one that only called tools too, were stamped. The
    // tool call's last stamp and the text call's first can change in one
    // frame, which the reader then sees in either order, so the calls go in
    // the order their events came.
    assert_eq!(seen.stamps.len(), 2, "{:?}", seen.stamps);
    let mut stamps = seen.stamps.clone();
    stamps.sort_by_key(|(call, _)| seen.events.iter().position(|(effect, _)| effect == call));
    let [(tools, tools_stamp), (text, text_stamp)] = stamps.as_slice() else {
        return;
    };
    let of = |call: &Entity| -> Vec<&StreamEvent> {
        let of_call = seen.events.iter().filter(|(effect, _)| effect == call);
        of_call.map(|(_, event)| event).collect()
    };
    // Each tool call starts named, streams its arguments, and ends with
    // its id: the parts tell the interleaved calls apart.
    let mut started = Vec::new();
    let mut arguments = Vec::new();
    let mut ended = Vec::new();
    for event in of(tools) {
        match event {
            StreamEvent::Start {
                part,
                kind: PartKind::ToolCall,
                name: Some(name),
            } => started.push((*part, name.to_string())),
            StreamEvent::Arguments { part, json } => arguments.push((*part, json.as_str())),
            StreamEvent::End {
                part,
                content: AssistantContent::ToolCall(call),
            } => ended.push((*part, call.id.to_string(), call.function.name.to_string())),
            _ => {}
        }
    }
    assert_eq!(started.len(), 2, "{started:?}");
    let [(look, look_name), (touch, touch_name)] = started.as_slice() else {
        return;
    };
    assert!(look != touch && look_name == "look" && touch_name == "touch");
    assert_eq!(
        arguments,
        [(*look, "{\"a\":"), (*touch, "{}"), (*look, "1}")]
    );
    assert_eq!(
        ended,
        [
            (*look, "l1".to_owned(), "look".to_owned()),
            (*touch, "t1".to_owned(), "touch".to_owned())
        ]
    );
    let fragments: Vec<(&str, &str)> = of(text)
        .into_iter()
        .filter_map(|event| match event {
            StreamEvent::Reasoning { text, .. } => Some(("reasoning", text.as_str())),
            StreamEvent::Text { text, .. } => Some(("text", text.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        fragments,
        [("reasoning", "hm"), ("text", "Hel"), ("text", "lo")]
    );
    // Every event was an item, and so was the end.
    for (call, stamp) in [(tools, tools_stamp), (text, text_stamp)] {
        let events = of(call).len() as u64;
        assert!(stamp.items > events, "{stamp:?}");
        assert!(stamp.last >= stamp.first, "{stamp:?}");
    }
    let said = conversation(&app, agent);
    assert_eq!(
        said.last()
            .and_then(|message| message.final_answer())
            .as_deref(),
        Some("Hello")
    );
}

/// A model that streams these events, then ends: with a reply holding
/// only reasoning, or with a failure.
fn ends(events: Vec<StreamEvent>, end: Result<(), &'static str>) -> Handler {
    Handler(ErasedHandler::new(FnServe::new("ends", move |_, _| {
        let mut items: Vec<_> = events
            .iter()
            .cloned()
            .map(|event| Ok(Relayed::Item(Item::Event(event))))
            .collect();
        items.push(match end {
            Ok(()) => Ok(Relayed::Done(mock_response(vec![
                AssistantContent::reasoning("hm"),
            ]))),
            Err(why) => Err(rig_core::error::ErrorReport::new(ErrorKind::Provider, why)),
        });
        Reply::Stream(Box::pin(futures::stream::iter(items)))
    })))
}

/// A reasoning part, start to end, as a stream writes it.
fn thought() -> Vec<StreamEvent> {
    let part = Part::new(0);
    vec![
        StreamEvent::Start {
            part,
            kind: PartKind::Reasoning,
            name: None,
        },
        StreamEvent::Reasoning {
            part,
            text: "hm".to_owned(),
        },
        StreamEvent::End {
            part,
            content: AssistantContent::reasoning("hm"),
        },
    ]
}

/// Gives each turn call's reply the text "added in place" in Review, where
/// it has none: an answer with only reasoning gets it added, a failure is
/// taken over by it, as a reviewer does in place.
fn add_text_in_review(mut calls: Query<&mut Outcome, (With<TurnCall>, ReadyToSettle)>) {
    for mut outcome in &mut calls {
        let mut choice = match &outcome.0 {
            Ok(rig_core::effect::Answered::Completion(reply)) => reply.choice.clone(),
            Err(_) => Vec::new(),
            Ok(_) => continue,
        };
        if choice
            .iter()
            .any(|content| matches!(content, AssistantContent::Text(_)))
        {
            continue;
        }
        choice.push(AssistantContent::text("added in place"));
        outcome.0 = Ok(rig_core::effect::Answered::Completion(mock_response(
            choice,
        )));
    }
}

/// The text deltas `app`'s reader saw, in order.
fn texts_seen(app: &App) -> Vec<(Part, String)> {
    let seen = &app.world().resource::<Streams>().events;
    let texts = seen.iter().filter_map(|(_, event)| match event {
        StreamEvent::Text { part, text } => Some((*part, text.clone())),
        _ => None,
    });
    texts.collect()
}

/// An app whose reader keeps every delta in [`Streams`], whose turns end
/// in [`Ended`], with `stage_system` added.
fn reading_app<M>(stage_system: impl IntoScheduleConfigs<ScheduleSystem, M>) -> App {
    let mut app = app();
    app.init_resource::<Streams>()
        .add_systems(AgentPass, stage_system)
        .add_systems(PostUpdate, capture_streams);
    app
}

/// A reply that streamed only reasoning and got its text in Review, added
/// to its answer or taking over its failure, has that text written once,
/// in a part after the reasoning, before it settles.
#[test]
fn a_reply_given_its_text_in_review_after_a_stream_gets_its_text_once() {
    for end in [Ok(()), Err("the stream broke")] {
        let mut app = reading_app(add_text_in_review.in_set(ReviewSystems::Edit));
        app.insert_resource(no_retries());
        let model = Model::from_stream_turns([answer("never sent")]);
        let agent = agent_on(&mut app, &model);
        set_handler(&mut app, agent, ends(thought(), end));
        assert!(
            run_until(&mut app, a_turn_ended),
            "{end:?} {:?}",
            notices(&app)
        );
        tick(&mut app, 3);
        let texts = texts_seen(&app);
        assert_eq!(
            texts,
            [(Part::new(1), "added in place".to_owned())],
            "{end:?}"
        );
        let said = conversation(&app, agent);
        let answer = said.last().and_then(|message| message.final_answer());
        assert_eq!(answer.as_deref(), Some("added in place"), "{end:?}");
    }
}

/// A reply whose text began to stream keeps only what streamed when a
/// plugin answers it in place: no copy of the answer's text.
#[test]
fn a_reply_answered_in_place_after_some_text_streamed_writes_no_copy() {
    let mut app = reading_app(answer_streaming_in_place.in_set(Stage::Arrive));
    let model = Model::from_stream_turns([answer("never sent")]);
    let agent = agent_on(&mut app, &model);
    let part = Part::new(0);
    let began = vec![
        StreamEvent::Start {
            part,
            kind: PartKind::Text,
            name: None,
        },
        StreamEvent::Text {
            part,
            text: "Hel".to_owned(),
        },
    ];
    set_handler(&mut app, agent, stalling_stream_handler("stalls", began));
    assert_ended(&mut app);
    tick(&mut app, 3);
    assert_eq!(texts_seen(&app), [(part, "Hel".to_owned())]);
    let said = conversation(&app, agent);
    let answer = said.last().and_then(|message| message.final_answer());
    assert_eq!(answer.as_deref(), Some("hello in place"));
}

/// The reply [`answer_in_place`] and [`answer_streaming_in_place`] give.
fn in_place_reply() -> Outcome {
    let choice = vec![
        AssistantContent::reasoning("hm"),
        AssistantContent::text("hello in place"),
    ];
    Outcome(Ok(rig_core::effect::Answered::Completion(mock_response(
        choice,
    ))))
}

/// Answers each turn call whose stream began, as a plugin taking a reply
/// over does, in Arrive, which runs on every pass.
fn answer_streaming_in_place(
    mut calls: Query<&mut Decision, (With<TurnCall>, With<StreamTiming>, Without<Outcome>)>,
) {
    for mut decision in &mut calls {
        decision.decide(Decider::plugin("test"), in_place_reply());
    }
}

/// A reply answered in place after its stream began with no text, only a
/// text part's start or a reasoning part, gets its text once, in a part of
/// its own after them, and nothing it streamed again.
fn assert_in_place_stream(app: &App, agent: Entity, mut expected: Vec<StreamEvent>) {
    let part = Part::new(1);
    expected.extend([
        StreamEvent::Start {
            part,
            kind: PartKind::Text,
            name: None,
        },
        StreamEvent::Text {
            part,
            text: "hello in place".to_owned(),
        },
        StreamEvent::End {
            part,
            content: AssistantContent::text("hello in place"),
        },
    ]);
    let events: Vec<&StreamEvent> = app
        .world()
        .resource::<Streams>()
        .events
        .iter()
        .map(|(_, event)| event)
        .collect();
    assert_eq!(events, expected.iter().collect::<Vec<_>>());
    let said = conversation(app, agent);
    assert_eq!(
        said.last()
            .and_then(|message| message.final_answer())
            .as_deref(),
        Some("hello in place")
    );
}

#[test]
fn a_reply_answered_in_place_after_a_stream_with_no_text_gets_its_text_once() {
    let began = [
        vec![StreamEvent::Start {
            part: Part::new(0),
            kind: PartKind::Text,
            name: None,
        }],
        thought(),
    ];
    for streamed in began {
        let mut app = reading_app(answer_streaming_in_place.in_set(Stage::Arrive));
        let model = Model::from_stream_turns([answer("never sent")]);
        let agent = agent_on(&mut app, &model);
        set_handler(
            &mut app,
            agent,
            stalling_stream_handler("stalls", streamed.clone()),
        );
        assert_ended(&mut app);
        tick(&mut app, 3);
        assert_in_place_stream(&app, agent, streamed);
    }
}

/// Answers each turn call in Gate with reasoning and text, as a plugin
/// standing in for the model does: nothing streams.
fn answer_in_place(mut calls: Query<&mut Decision, (With<TurnCall>, ReadyToStart)>) {
    for mut decision in &mut calls {
        decision.decide(Decider::plugin("test"), in_place_reply());
    }
}

#[test]
fn a_reply_answered_in_place_streams_its_parts_once() {
    let mut app = reading_app(answer_in_place.in_set(Stage::Gate));
    let model = Model::from_stream_turns([answer("never sent")]);
    let agent = agent_on(&mut app, &model);
    assert_ended(&mut app);
    // Frames after the end, where a second copy would show.
    tick(&mut app, 3);
    assert_eq!(model.request_count(), 0);
    let seen = &app.world().resource::<Streams>().events;
    let calls: HashSet<Entity> = seen.iter().map(|(call, _)| *call).collect();
    assert_eq!(calls.len(), 1, "{seen:?}");
    assert_in_place_stream(&app, agent, thought());
}

#[test]
fn a_chosen_model_the_catalog_lists_only_later_connects_then() {
    let mut app = app();
    let agent = first_agent(&mut app).unwrap_or(Entity::PLACEHOLDER);
    let world = app.world_mut();
    world
        .entity_mut(agent)
        .insert(ModelChoice("later/big".to_owned()));
    app.update();
    assert!(!has::<Connection>(&app, agent), "not in the catalog yet");
    let vendor = need_ok!(ProviderId::declare("later"));
    let mut models = app.world_mut().resource_mut::<Models>();
    let catalog = models.0.catalog_mut();
    catalog.insert(ModelSpec::new(vendor, "big").with_tools(true));
    models
        .0
        .provide(vendor, |spec: &ModelSpec, _: &Catalog, _: &Transport| {
            let model = Model::from_stream_turns([answer("hi")]);
            let model = ModelAdapter::<Completion>::new(spec.reference(), model);
            Ok(ErasedHandler::new(model))
        });
    app.update();
    let connected = app.world().get::<Connection>(agent);
    let connected = connected.map(|connection| connection.spec.reference());
    assert_eq!(connected.as_deref(), Some("later/big"));
}

/// The items a stream put on its entity, in order.
#[derive(Resource, Default)]
struct Items(Vec<u32>);

#[test]
fn a_streams_items_arrive_in_order_and_wake_the_loop() {
    let mut app = app();
    let woken = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&woken);
    let wake = Wake::new(move || {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    app.insert_resource(wake.clone())
        .init_resource::<Items>()
        .add_observer(
            |item: On<Insert<Done<u32>>>, done: Query<&Done<u32>>, mut items: ResMut<Items>| {
                items.0.extend(done.get(item.entity).map(|done| done.0));
            },
        );
    let pool = bevy_tasks::AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::default);
    let items = futures::stream::iter([1_u32, 2, 3]);
    let source = app
        .world_mut()
        .spawn(Running::stream(pool, &wake, items))
        .id();
    assert!(
        app.world()
            .get::<Running>(source)
            .is_some_and(Running::is_stream)
    );
    let ended = |world: &mut World| world.get::<Running>(source).is_none();
    assert!(run_until(&mut app, ended));
    assert_eq!(app.world().resource::<Items>().0, [1, 2, 3]);
    let woken = woken.load(std::sync::atomic::Ordering::Relaxed);
    assert!(woken >= 3, "woken {woken} times");
}

/// A source faster than the frames is held back: at most the stream's
/// bound waits, each frame takes only what came before it looked, and
/// every item arrives, in order.
#[test]
fn a_stream_faster_than_the_frames_is_held_back_and_arrives_whole() {
    let mut app = app();
    #[derive(Resource, Default)]
    struct PerFrame(Vec<usize>);
    app.init_resource::<Items>()
        .init_resource::<PerFrame>()
        .add_observer(
            |item: On<Insert<Done<u32>>>, done: Query<&Done<u32>>, mut items: ResMut<Items>| {
                items.0.extend(done.get(item.entity).map(|done| done.0));
            },
        )
        .add_systems(Last, |items: Res<Items>, mut frames: ResMut<PerFrame>| {
            frames.0.push(items.0.len());
        });
    let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = Arc::clone(&read);
    use futures::StreamExt as _;
    let items = futures::stream::iter(0..2000_u32).inspect(move |_| {
        counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    let pool = bevy_tasks::AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::default);
    let wake = app.world().resource::<Wake>().clone();
    let source = app
        .world_mut()
        .spawn(Running::stream(pool, &wake, items))
        .id();
    // No frame runs: the source reads only what fits, and one item more.
    let since = Instant::now();
    while read.load(std::sync::atomic::Ordering::Relaxed) < 256 && since.elapsed() < DEADLINE {
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(100));
    let early = read.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        (256..=300).contains(&early),
        "read {early} items with no frame"
    );
    let ended = |world: &mut World| world.get::<Running>(source).is_none();
    assert!(run_until(&mut app, ended));
    assert_eq!(
        app.world().resource::<Items>().0,
        (0..2000).collect::<Vec<_>>()
    );
    let frames = &app.world().resource::<PerFrame>().0;
    let steps = frames
        .windows(2)
        .filter_map(|pair| Some(pair.get(1)? - pair.first()?));
    let most = steps.max();
    assert!(
        most.is_some_and(|most| most <= 256),
        "{most:?} in one frame"
    );
}

/// A reply that streams faster than the frames is held back too: a frame
/// takes at most a model call's feed bound, and the text arrives whole.
#[test]
fn a_reply_faster_than_the_frames_is_held_back_and_arrives_whole() {
    let mut app = app();
    #[derive(Resource, Default)]
    struct Fed {
        text: String,
        most: usize,
    }
    let mut events: Vec<_> = (0..3000)
        .map(|n| MockStreamEvent::text(format!("{n},")))
        .collect();
    events.push(MockStreamEvent::final_response_with_default_usage());
    let model = Model::from_stream_turns([events]);
    app.init_resource::<Fed>().add_systems(
        PostUpdate,
        |mut deltas: MessageReader<StreamDelta>, mut fed: ResMut<Fed>| {
            let mut count = 0;
            for delta in deltas.read() {
                if let StreamEvent::Text { text, .. } = &delta.event {
                    fed.text.push_str(text);
                    count += 1;
                }
            }
            fed.most = fed.most.max(count);
        },
    );
    agent_on(&mut app, &model);
    tick(&mut app, 3);
    // The reply streams while no frame runs.
    std::thread::sleep(Duration::from_millis(300));
    assert_ended(&mut app);
    let fed = app.world().resource::<Fed>();
    let whole: String = (0..3000).map(|n| format!("{n},")).collect();
    assert_eq!(fed.text, whole);
    assert!(fed.most <= 1024, "{} deltas in one frame", fed.most);
}

/// The app's agent on a model that calls no tools, answering with
/// `model`, offered `add` besides `look` and `touch`.
fn plain_agent(app: &mut App, model: &Model<MockScript, MockRuntime>) -> Entity {
    let agent = agent_on(app, model);
    app.add_tool(Sum);
    let plain = connection_with(model, false);
    if let Some(plain) = plain {
        app.world_mut().entity_mut(agent).insert(plain);
    }
    agent
}

/// The tools a request offers, by name.
fn offered(request: Option<&rig_core::completion::CompletionRequest>) -> Vec<String> {
    let tools = request.into_iter().flat_map(|request| &request.tools);
    tools.map(|tool| tool.name.to_string()).collect()
}

#[test]
fn an_adapter_applies_to_the_model_a_call_is_finally_routed_to() {
    let mut app = app();
    let own = Model::from_stream_turns([answer("own")]);
    let routed = Model::from_stream_turns([answer("routed")]);
    let adapted = Model::from_stream_turns([answer("adapted")]);
    // What the adapter was given: whether that model calls tools.
    let given = Arc::new(std::sync::Mutex::new(Vec::new()));
    let (seen, wrap) = (Arc::clone(&given), adapted.clone());
    let adapt = move |mut calls: Query<&mut Adapted, (Added<Admitted>, With<TurnCall>)>| {
        for mut adapted in &mut calls {
            if let Ok(mut seen) = seen.lock() {
                seen.push(adapted.0.spec.tools);
            }
            let model = ModelAdapter::<Completion>::new(adapted.0.spec.reference(), wrap.clone());
            adapted.0.handler = Handler(ErasedHandler::new(model));
        }
    };
    app.add_systems(
        AgentPass,
        (
            adapt.in_set(PrepareSystems::Adapt),
            route_turn_calls(connection_with(&routed, true)).in_set(PrepareSystems::Edit),
        ),
    );
    plain_agent(&mut app, &own);
    assert_ended(&mut app);
    assert_answered(&app, "adapted");
    let counts = (own.request_count(), routed.request_count());
    assert_eq!(counts, (0, 0), "only the adapted handler is called");
    assert_eq!(
        given.lock().map(|given| given.clone()).ok(),
        Some(vec![true])
    );
    // The agent's model calls no tools; the model it was routed to does,
    // so the request offers them.
    let tools = offered(adapted.requests().first());
    assert_eq!(tools, ["add", "look", "touch"]);
}

#[test]
fn an_outermost_adapter_added_first_wraps_one_added_later() {
    let mut app = app();
    let own = Model::from_stream_turns([answer("own")]);
    let adapted = Model::from_stream_turns([answer("adapted")]);
    // Each adapter as it was applied, and whether the model it got calls
    // tools.
    let applied = Arc::new(std::sync::Mutex::new(Vec::new()));
    let (seen, wrap) = (Arc::clone(&applied), adapted.clone());
    let outer = Arc::clone(&applied);
    let outermost = move |calls: Query<&Adapted, (Added<Admitted>, With<TurnCall>)>| {
        for adapted in &calls {
            if let Ok(mut applied) = outer.lock() {
                applied.push(("outer", adapted.0.spec.tools));
            }
        }
    };
    let adapt = move |mut calls: Query<&mut Adapted, (Added<Admitted>, With<TurnCall>)>| {
        for mut adapted in &mut calls {
            if let Ok(mut applied) = seen.lock() {
                applied.push(("inner", adapted.0.spec.tools));
            }
            let mut spec = (*adapted.0.spec).clone();
            spec.tools = false;
            let model = ModelAdapter::<Completion>::new(spec.reference(), wrap.clone());
            adapted.0 = Connection {
                spec: Arc::new(spec),
                handler: Handler(ErasedHandler::new(model)),
            };
        }
    };
    app.add_systems(AgentPass, outermost.in_set(PrepareSystems::AdaptOutermost))
        .add_systems(AgentPass, adapt.in_set(PrepareSystems::Adapt));
    agent_on(&mut app, &own);
    assert_ended(&mut app);
    // The outer adapter got what the inner one made: a model that calls no
    // tools, on the inner one's handler.
    assert_eq!(
        applied.lock().map(|applied| applied.clone()).ok(),
        Some(vec![("inner", true), ("outer", false)])
    );
    assert_eq!((own.request_count(), adapted.request_count()), (0, 1));
}

/// The system prompts of the model calls Prepare saw, in parts, and the
/// system message Fit measured.
#[derive(Resource, Default)]
struct Prompts(Vec<(Option<rig_core::completion::SystemPrompt>, Option<Message>)>);

#[test]
fn a_model_that_calls_no_tools_is_sent_none() {
    let mut app = app();
    let own = Model::from_stream_turns([answer("plain")]);
    // Each call's prompt in parts, then as Start sends it.
    let read = |calls: Query<(&ModelRequest, &Adapted), Added<Admitted>>,
                mut prompts: ResMut<Prompts>| {
        for (call, adapted) in &calls {
            let sent = adapted
                .sent(call)
                .chat_history
                .first()
                .map(|it| (**it).clone());
            prompts.0.push((call.prompt.clone(), sent));
        }
    };
    app.init_resource::<Prompts>()
        .add_systems(AgentPass, read.in_set(PrepareSystems::Fit));
    let agent = plain_agent(&mut app, &own);
    app.world_mut()
        .entity_mut(agent)
        .insert(SystemPrompt("You add.".into()));
    app.world_mut()
        .spawn(PromptSection::new(300, "environment", "Today is Monday."));
    assert_ended(&mut app);
    // Prepare sees the parts, and Start sends them as they are.
    let prompts = &app.world().resource::<Prompts>().0;
    let (prompt, measured) = need!(
        prompts.first().and_then(|(p, m)| Some((p.as_ref()?, m))),
        "{prompts:?}"
    );
    assert_eq!(prompt.role, "You add.");
    let tags: Vec<&str> = prompt.sections.iter().map(|s| s.tag.as_str()).collect();
    assert_eq!(tags, ["environment"]);
    let rendered = Message::system(prompt.text());
    assert_eq!(measured.as_ref(), Some(&rendered));
    // The model is sent no tools, and one system message.
    let requests = own.requests();
    let tools = offered(requests.first());
    assert!(tools.is_empty(), "{tools:?}");
    let system: Vec<&Message> = requests
        .iter()
        .flat_map(|request| &request.chat_history)
        .map(|message| &**message)
        .filter(|message| matches!(message, Message::System { .. }))
        .collect();
    assert_eq!(
        system,
        [&Message::system(
            "You add.\n\n<environment>\nToday is Monday.\n</environment>"
        )]
    );
}

/// A model's handler whose wire does not take `seed`.
struct NoSeed(ErasedHandler);

impl Serve for NoSeed {
    fn descriptor(&self) -> HandlerDescriptor {
        self.0.descriptor()
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        self.0.serve(kind, dispatch).await
    }

    fn check(&self, _: &EffectKind) -> Vec<rig_core::completion::UnsupportedOption> {
        vec![rig_core::completion::UnsupportedOption::new(
            "seed", "test", "model", "no seed",
        )]
    }
}

/// What `Adapted::dropped` said in Prepare.
#[derive(Resource, Default)]
struct LeftOut(Vec<Vec<String>>);

fn options(dropped: &[rig_core::completion::UnsupportedOption]) -> Vec<String> {
    dropped.iter().map(|it| it.option.to_string()).collect()
}

#[test]
fn a_call_knows_the_options_its_model_left_out() {
    let mut app = app();
    let model = Model::from_stream_turns([answer("ok")]);
    let ask_top_p = |mut calls: Query<&mut ModelRequest, Added<Admitted>>| {
        for mut call in &mut calls {
            call.request_mut().options.top_p = Some(0.9);
        }
    };
    let measure = |calls: Query<(&ModelRequest, &Adapted), Added<Admitted>>,
                   mut left: ResMut<LeftOut>| {
        for (call, adapted) in &calls {
            left.0.push(options(&adapted.dropped(call)));
        }
    };
    app.init_resource::<LeftOut>().add_systems(
        AgentPass,
        (
            ask_top_p.in_set(PrepareSystems::Edit),
            measure.in_set(PrepareSystems::Fit),
        ),
    );
    let agent = agent_on(&mut app, &model);
    let mut conn = need!(connection_for(&model, "anthropic/claude-fable-5"));
    conn.handler = Handler(ErasedHandler::new(NoSeed(conn.handler.0)));
    app.world_mut().entity_mut(agent).insert(conn);
    assert_ended(&mut app);
    // Fitting to the spec left `top_p` out; the handler's dry run names
    // `seed`.
    let left = &app.world().resource::<LeftOut>().0;
    assert_eq!(left, &[vec!["top_p", "seed"]]);
    let sent = model.requests();
    assert_eq!(
        sent.first().map(|request| request.options.top_p),
        Some(None)
    );
}

/// What an adapter's stream rewrite says of a reply.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Rewritten(bool);

impl ContextValue for Rewritten {
    const KEY: &'static str = "rewritten";
}

/// What a reviewer saw on each model call: whether the model it went to
/// calls tools, the tools the request carried, and the adapter's fact.
#[derive(Resource, Default)]
struct SentCalls(Vec<(bool, usize, Option<Rewritten>)>);

#[test]
fn a_call_knows_the_model_it_went_to_and_what_its_adapters_published() {
    let mut app = app();
    let own = Model::from_stream_turns([answer("hi")]);
    // Says the model calls no tools, and tells the call it saw the reply.
    let adapt = |mut calls: Query<&mut Adapted, (Added<Admitted>, With<TurnCall>)>| {
        for mut adapted in &mut calls {
            let mut spec = (*adapted.0.spec).clone();
            spec.tools = false;
            let handler = adapted
                .0
                .handler
                .0
                .clone()
                .map_stream("plain", |published| {
                    move |item: Relayed| {
                        if let Relayed::Done(_) = &item {
                            published.insert(Rewritten(true)).ok();
                        }
                        vec![item]
                    }
                });
            adapted.0 = Connection {
                spec: Arc::new(spec),
                handler: Handler(handler),
            };
        }
    };
    let review = |calls: Query<(&ModelRequest, &SentTo, Option<&Published>), ReadyToSettle>,
                  mut seen: ResMut<SentCalls>| {
        for (call, sent, published) in &calls {
            let fact = published.and_then(|published| published.0.get::<Rewritten>().ok());
            let sent = (sent.0.spec.tools, call.request.tools.len(), fact.flatten());
            seen.0.push(sent);
        }
    };
    app.init_resource::<SentCalls>().add_systems(
        AgentPass,
        (
            adapt.in_set(PrepareSystems::Adapt),
            review.in_set(Stage::Review),
        ),
    );
    agent_on(&mut app, &own);
    assert_ended(&mut app);
    // The agent's model calls tools; the adapted one does not, so the
    // request went without them.
    assert_eq!(
        app.world().resource::<SentCalls>().0,
        [(false, 0, Some(Rewritten(true)))]
    );
    let recorded = model_records(&app)
        .into_iter()
        .filter_map(|record| record.published)
        .map(|output| output.get::<Rewritten>().ok().flatten())
        .collect::<Vec<_>>();
    assert_eq!(recorded, [Some(Rewritten(true))]);
}

/// A plugin's mark on the message it sends.
#[derive(Component)]
struct Templated;

/// The turns messages were delivered in, and the parents of the turn
/// calls, in the order they were admitted.
#[derive(Resource, Default)]
struct Delivery {
    into: Vec<(Entity, Entity)>,
    parents: Vec<Option<rig_core::effect::EffectId>>,
}

#[test]
fn a_message_names_the_turn_it_went_with_and_starts_its_first_call() {
    let mut app = app();
    let model =
        Model::from_stream_turns([reply(&[("look", "l1")]), answer("done"), answer("read")]);
    let read_only = ToolOptions {
        footprint: Some(Touches::Reads(Scope::Anything)),
    };
    let parents = |calls: Query<&Effect, (Added<Admitted>, With<TurnCall>)>,
                   mut delivery: ResMut<Delivery>| {
        delivery
            .parents
            .extend(calls.iter().map(|call| call.parent));
    };
    app.add_tool_with(Look, read_only)
        .init_resource::<Delivery>()
        .add_observer(
            |delivered: On<Insert<DeliveredIn>>,
             messages: Query<&DeliveredIn>,
             mut delivery: ResMut<Delivery>| {
                if let Ok(&DeliveredIn(turn)) = messages.get(delivered.entity) {
                    delivery.into.push((delivered.entity, turn));
                }
            },
        )
        // A message that steers the turn as its tool call answers: the
        // result goes with the turn's next call, and the message, accepted
        // after that call was built, with the one after.
        .add_observer(
            |call: On<Add<Outcome>>,
             calls: Query<&ForAgent, With<ToolRequest>>,
             mut commands: Commands| {
                if let Ok(&ForAgent(agent)) = calls.get(call.entity) {
                    commands.trigger(Deliver::new(agent, "and then", DeliveryMode::Steer));
                }
            },
        )
        .add_systems(AgentPass, parents.in_set(Stage::Prepare));
    let agent = first_agent(&mut app).unwrap_or(Entity::PLACEHOLDER);
    let world = app.world_mut();
    let task = rig_core::effect::EffectId::from_raw(1000);
    let mut agent_mut = world.entity_mut(agent);
    agent_mut.insert(EffectParent(task));
    if let Some(connection) = connection(&model) {
        agent_mut.insert(connection);
    }
    // The plugin's own message: spawning it is all it takes.
    let typed =
        Incoming::new("go", DeliveryMode::Steer).with_author(Author::user().titled("review"));
    let sent = world.spawn((typed, ForAgent(agent), Templated)).id();
    let message = world
        .get::<Effect>(sent)
        .map(|effect| (effect.id(), effect.parent));
    assert_eq!(message.map(|(_, parent)| parent), Some(Some(task)));
    assert_ended(&mut app);
    let delivery = app.world().resource::<Delivery>();
    let [(first, turn), (steering, steered)] = delivery.into.as_slice() else {
        return assert_eq!(delivery.into.len(), 2, "{:?}", delivery.into);
    };
    assert_eq!(
        (*first, *turn),
        (sent, *steered),
        "both went with the one turn"
    );
    assert_ne!(steering, first);
    // The turn's first call is the message's work; the next are the agent's.
    let first_call = message.map(|(id, _)| id);
    assert_eq!(delivery.parents, [first_call, Some(task), Some(task)]);
    // A user's message keeps its title, and goes to the model as typed.
    let conversation = app.world().get::<Conversation>(agent);
    let author = conversation.and_then(|conversation| conversation.author(0));
    assert_eq!(author, Some(&Author::user().titled("review")));
    let said = conversation.map(|conversation| format!("{:?}", conversation.messages()));
    assert!(said.is_some_and(|said| said.contains("\"go\"") && !said.contains("[Output of")));
}

/// A child saved wider than its parent, as an older build could, is kept
/// within its parent before its first call: it is neither offered nor runs
/// a tool its parent lacks.
#[test]
fn a_child_never_calls_or_is_offered_a_tool_its_parent_lacks() {
    let mut app = app();
    let model = Model::from_stream_turns([reply(&[("touch", "forbidden")]), answer("done")]);
    let child = connected(&mut app, &model);
    let world = app.world_mut();
    let parent = spawn_root(world, ToolAccess::only(["look"])).id();
    world
        .entity_mut(child)
        .insert(<SpawnedBy as Relationship>::from(parent));
    world.trigger(Deliver::new(child, "go", DeliveryMode::Steer));
    assert_ended(&mut app);
    let offered = model.requests().first().map(|request| {
        let names = request.tools.iter().map(|tool| tool.name.to_string());
        names.collect::<Vec<_>>()
    });
    assert_eq!(offered, Some(vec!["look".to_owned()]));
    let touched = tool_record(&app, "touch");
    let refused = touched.and_then(|record| record.outcome.err().map(|report| report.kind));
    assert_eq!(refused, Some(ErrorKind::Denied));
}

#[test]
fn a_tool_the_agent_may_not_use_is_refused_and_reads_as_unknown() {
    let mut app = app();
    let model = Model::from_stream_turns([
        reply(&[("touch", "forbidden"), ("nope", "unknown")]),
        answer("done"),
    ]);
    let agent = agent_on(&mut app, &model);
    let only_look = ToolAccess::only(["look"]);
    app.world_mut().entity_mut(agent).insert(only_look);
    assert_ended(&mut app);
    // The model reads the same for both.
    let results = results_at(&conversation(&app, agent), 2);
    let texts: Vec<String> = results
        .iter()
        .map(|(_, text)| {
            let text = text.replace("touch", "x").replace("nope", "x");
            text.replace("forbidden", "id").replace("unknown", "id")
        })
        .collect();
    assert_eq!(texts.len(), 2, "{results:?}");
    assert_eq!(texts.first(), texts.get(1), "{results:?}");
    // The record of the forbidden call is a refusal, the other's is not.
    let refusal = |name: &str| {
        tool_record(&app, name).and_then(|record| {
            record
                .outcome
                .err()
                .map(|report| (report.kind, report.refusal))
        })
    };
    assert_eq!(refusal("touch"), Some((ErrorKind::Denied, true)));
    assert!(matches!(
        refusal("nope"),
        Some((ErrorKind::Tool(ToolErrorKind::NotFound), false))
    ));
    // The message's record reads back as one.
    let sent = message_record(&app, "go").and_then(|record| MessageRecord::read(&record.kind));
    assert_eq!(
        sent,
        Some(MessageRecord {
            text: "go".to_owned(),
            author: Author::user(),
            mode: DeliveryMode::Steer,
        })
    );
}

#[test]
fn a_turns_calls_are_recorded_with_its_index() {
    let mut app = app();
    let model = Model::from_stream_turns([
        reply(&[("look", "first")]),
        answer("one"),
        reply(&[("look", "second")]),
        answer("two"),
    ]);
    let agent = agent_on(&mut app, &model);
    let ended_n = |n: usize| move |world: &mut World| world.resource::<Ended>().0.len() == n;
    assert!(run_until(&mut app, ended_n(1)), "{:?}", notices(&app));
    steer(&mut app, agent, "again");
    assert!(run_until(&mut app, ended_n(2)), "{:?}", notices(&app));
    let turns = |completions: bool| {
        let records = records(&app).into_iter().filter(|record| {
            completions == matches!(record.kind, EffectKind::Completion { .. })
                && matches!(
                    record.kind,
                    EffectKind::Completion { .. } | EffectKind::ToolCall { .. }
                )
        });
        records.map(|record| record.turn).collect::<Vec<_>>()
    };
    assert_eq!(turns(false), [Some(0), Some(1)]);
    assert_eq!(turns(true), [Some(0), Some(0), Some(1), Some(1)]);
    // A message is not a turn's call.
    assert_eq!(
        message_record(&app, "go").map(|record| record.turn),
        Some(None)
    );
}

/// Spawns a call of `tool`, with no arguments, for the app's agent.
fn spawn_call(world: &mut World, tool: &str, id: &str) -> Entity {
    let agent = world
        .query_filtered::<Entity, With<Agent>>()
        .iter(world)
        .next()
        .unwrap_or(Entity::PLACEHOLDER);
    ToolName::new(tool).map_or(Entity::PLACEHOLDER, |name| {
        let call = ToolCall::from_wire(id, ToolFunction::new(name, serde_json::json!({})));
        world.spawn((ToolRequest { call }, ForAgent(agent))).id()
    })
}

/// A tool call of a group that starts all together or not at all.
#[derive(Component)]
struct Member;

/// A coordinator after the gates: once a member of the group is answered
/// with an error, or refused, it refuses the members still unanswered.
fn coordinate(
    mut members: Query<(Option<&Outcome>, &mut Decision), (With<Member>, Without<Started>)>,
) {
    let refused = members.iter().any(|(outcome, decision)| {
        outcome
            .or(decision.get())
            .is_some_and(|outcome| outcome.0.is_err())
    });
    if !refused {
        return;
    }
    for (outcome, mut decision) in &mut members {
        if outcome.is_none() {
            decision.decide(
                Decider::plugin("group"),
                Outcome::refused("a member was refused"),
            );
        }
    }
}

#[test]
fn a_coordinator_after_the_gates_sees_a_call_the_kernel_refuses() {
    let mut app = app();
    app.add_tool(Look)
        .add_systems(AgentPass, coordinate.in_set(GateSystems::After));
    let world = app.world_mut();
    let look = spawn_call(world, "look", "look");
    let nope = spawn_call(world, "nope", "nope");
    world.entity_mut(look).insert(Member);
    world.entity_mut(nope).insert(Member);
    let done = |world: &mut World| {
        world.get::<Settled>(look).is_some() && world.get::<Settled>(nope).is_some()
    };
    assert!(run_until(&mut app, done), "{:?}", notices(&app));
    // Neither member started: the call of a tool that does not exist was
    // answered before the gates, so the coordinator refused the other.
    assert!(!has::<Started>(&app, look) && !has::<Started>(&app, nope));
    let outcome = |name: &str| {
        tool_record(&app, name).and_then(|record| record.outcome.err().map(|report| report.kind))
    };
    assert_eq!(
        outcome("look"),
        Some(ErrorKind::Denied),
        "{:?}",
        records(&app)
    );
    assert_eq!(
        outcome("nope"),
        Some(ErrorKind::Tool(ToolErrorKind::NotFound)),
        "{:?}",
        records(&app)
    );
}

/// An answer after the gates that stands in for running every tool call,
/// such as a cached result.
fn stand_in(mut calls: Query<&mut Decision, (ReadyToStart, ToolCalls)>) {
    for mut decision in &mut calls {
        decision.decide(Decider::plugin("cache"), ToolResult::skipped("cached"));
    }
}

#[test]
fn a_call_the_agent_may_not_make_is_refused_not_answered_in_its_place() {
    let mut app = app();
    app.add_tool(Look)
        .add_systems(AgentPass, stand_in.in_set(GateSystems::After));
    let world = app.world_mut();
    let call = spawn_call(world, "look", "look");
    let agent = world.get::<ForAgent>(call).map(|of| of.0);
    if let Some(agent) = agent {
        world.entity_mut(agent).insert(ToolAccess::only([]));
    }
    let done = |world: &mut World| world.get::<Settled>(call).is_some();
    assert!(run_until(&mut app, done), "{:?}", notices(&app));
    let outcome = app.world().get::<Outcome>(call).map(|outcome| &outcome.0);
    assert!(
        matches!(outcome, Some(Err(report)) if report.kind == ErrorKind::Denied && report.refusal),
        "{outcome:?}"
    );
    let records = records(&app);
    let record = records
        .iter()
        .find(|record| matches!(record.kind, EffectKind::ToolCall { .. }));
    assert!(
        record.is_some_and(|record| record.decided_by.is_none()
            && record.disposition == Disposition::AnsweredBeforeStart),
        "{records:?}"
    );
}

/// A hold a coordinator keeps until every other hold on its effect is gone.
#[derive(Component)]
struct Mine;

/// Releases each of its holds once it is the last one on its effect.
fn release_when_alone(
    mine: Query<(Entity, &HoldOf), With<Mine>>,
    holds: Query<&Holds>,
    mut commands: Commands,
) {
    for (hold, of) in &mine {
        if holds.get(of.0).is_ok_and(|holds| holds.len() == 1) {
            commands.entity(hold).despawn();
        }
    }
}

#[test]
fn releasing_one_of_two_holds_wakes_the_loop() {
    let mut app = app();
    app.add_systems(AgentPass, release_when_alone.in_set(GateSystems::After));
    let world = app.world_mut();
    let effect = world.spawn(open("job")).id();
    world.spawn((HoldOf(effect), Mine));
    let other = world.spawn(HoldOf(effect)).id();
    app.update();
    assert!(!has::<Started>(&app, effect));
    app.world_mut().despawn(other);
    app.update();
    app.update();
    assert!(has::<Started>(&app, effect), "the coordinator let go");
}

/// `model` as the catalog's DeepSeek model, with the cache retentions it
/// honours.
fn connection_caching(
    model: &Model<MockScript, MockRuntime>,
    retention: Vec<rig_core::completion::CacheRetention>,
) -> Option<Connection> {
    let mut connection = connection(model)?;
    let caching = rig_core::catalog::CacheSupport::new(retention);
    let spec = (*connection.spec).clone().with_caching(caching);
    connection.spec = Arc::new(spec);
    Some(connection)
}

#[test]
fn a_call_routed_to_another_model_asks_for_that_models_caching() {
    use rig_core::completion::{CacheRetention, CompletionRequest};
    let mut app = app();
    let own = Model::from_stream_turns([answer("own")]);
    let routed = Model::from_stream_turns([answer("routed"), answer("summary")]);
    app.add_systems(
        AgentPass,
        route_turn_calls(connection_caching(&routed, vec![CacheRetention::Short]))
            .in_set(PrepareSystems::Edit),
    );
    let agent = agent_on(&mut app, &own);
    if let Some(plain) = connection_caching(&own, Vec::new()) {
        app.world_mut().entity_mut(agent).insert(plain);
    }
    assert_ended(&mut app);
    // A call a plugin makes, leaving its caching to the model.
    let summary = CompletionRequest::from(vec![Message::user("sum it up")]);
    let summary = connection_caching(&routed, vec![CacheRetention::Short])
        .map(|to| ModelRequest::new(summary).on(to));
    if let Some(summary) = summary {
        app.world_mut()
            .spawn((summary, Effect::default(), ForAgent(agent)));
    }
    assert!(run_until(&mut app, |_| routed.request_count() == 2));
    let caching: Vec<_> = routed
        .requests()
        .iter()
        .map(|request| request.options.cache)
        .collect();
    assert_eq!(caching, [Some(CacheRetention::Short); 2]);
    assert_eq!(own.request_count(), 0);
}

#[test]
fn root_agent_and_subagent_pick_their_default_cache_retention_and_honour_overrides() {
    use rig_core::catalog::{CacheSupport, Compat};
    use rig_core::completion::{CacheRetention, CompletionRequest};
    use rig_ecs::spawn::{AgentSpec, Origin};

    // 1. Root agent on a 5m/1h model defaults to Long; subagent defaults to Short.
    let mut app = app();
    let model = Model::from_stream_turns([answer("root"), answer("child"), answer("off")]);
    let root = connected(&mut app, &model);
    let long_capable = connection_caching(
        &model,
        vec![
            CacheRetention::None,
            CacheRetention::Short,
            CacheRetention::Long,
        ],
    );
    if let Some(conn) = long_capable.clone() {
        app.world_mut().entity_mut(root).insert(conn);
    }
    steer(&mut app, root, "go");
    assert_ended(&mut app);

    let child = rig_ecs::spawn::spawn(
        app.world_mut(),
        Origin::ChildOf(root),
        AgentSpec {
            name: "helper".into(),
            ..AgentSpec::default()
        },
    )
    .ok();
    assert!(child.is_some());
    if let Some(child) = child {
        if let Some(conn) = long_capable {
            app.world_mut().entity_mut(child).insert(conn);
        }
        steer(&mut app, child, "help");
        assert!(run_until(&mut app, |_| model.request_count() == 2));
    }

    // An explicit CacheSetting overrides the root agent's default.
    app.world_mut().trigger(SetSetting {
        entity: root,
        setting: CacheSetting(Some(CacheRetention::None)),
        kind: ChoiceKind::ByUser,
    });
    app.update();
    steer(&mut app, root, "again");
    assert!(run_until(&mut app, |_| model.request_count() == 3));

    let retentions: Vec<_> = model
        .requests()
        .iter()
        .map(|request| request.options.cache)
        .collect();
    assert_eq!(
        retentions,
        [
            Some(CacheRetention::Long),
            Some(CacheRetention::Short),
            Some(CacheRetention::None),
        ]
    );

    // 2. Root agent on a prompt_cache_options (30m short / 12h long) model defaults to Short.
    let mut second = self::app();
    let gpt6 = Model::from_stream_turns([answer("ok")]);
    let root = connected(&mut second, &gpt6);
    if let Some(mut conn) = connection(&gpt6) {
        let mut compat = Compat::default();
        compat.prompt_cache_options = true;
        let spec = (*conn.spec)
            .clone()
            .with_compat(compat)
            .with_caching(CacheSupport::new([
                CacheRetention::None,
                CacheRetention::Short,
                CacheRetention::Long,
            ]));
        conn.spec = Arc::new(spec);
        second.world_mut().entity_mut(root).insert(conn);
    }
    steer(&mut second, root, "go");
    assert_ended(&mut second);
    let retentions: Vec<_> = gpt6
        .requests()
        .iter()
        .map(|request| request.options.cache)
        .collect();
    assert_eq!(retentions, [Some(CacheRetention::Short)]);

    // 3. Rerouting an explicit CacheRetention::None (e.g. compaction) to a model
    //    that refuses `None` drops it rather than turning it into `Long`.
    let mut third = self::app();
    let own = Model::from_stream_turns([answer("unused")]);
    let target = Model::from_stream_turns([answer("compacted")]);
    let agent = connected(&mut third, &own);
    let summary = CompletionRequest::new("summarize").cache(CacheRetention::None);
    let tiers = vec![CacheRetention::Short, CacheRetention::Long];
    if let Some(to) = connection_caching(&target, tiers) {
        third.world_mut().spawn((
            ModelRequest::new(summary).on(to),
            Effect::default(),
            ForAgent(agent),
        ));
    }
    assert!(run_until(&mut third, |_| target.request_count() == 1));
    let retentions: Vec<_> = target
        .requests()
        .iter()
        .map(|request| request.options.cache)
        .collect();
    assert_eq!(retentions, [None]);
}

/// The layers of the handler each settled model call went to.
#[derive(Resource, Default)]
struct SentLayers(Vec<Vec<String>>);

fn log_sent_layers(
    settled: On<Add<Settled>>,
    calls: Query<&SentTo, With<TurnCall>>,
    mut seen: ResMut<SentLayers>,
) {
    if let Ok(SentTo(connection)) = calls.get(settled.entity) {
        seen.0.push(connection.handler.0.descriptor().layers);
    }
}

#[test]
fn a_retried_call_is_adapted_once() {
    let mut app = app();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs(30)));
    let model = Model::from_stream_turns([overloaded(), answer("ok")]);
    let adapt = |mut calls: Query<&mut Adapted, (Added<Admitted>, With<TurnCall>)>| {
        for mut adapted in &mut calls {
            let handler = adapted.0.handler.0.clone();
            adapted.0.handler = Handler(handler.map_stream("count", |_| |item| vec![item]));
        }
    };
    app.init_resource::<SentLayers>()
        .add_observer(log_sent_layers)
        .add_systems(AgentPass, adapt.in_set(PrepareSystems::Adapt));
    agent_on(&mut app, &model);
    assert_ended(&mut app);
    assert_eq!(model.request_count(), 2);
    // The failed call and its retry each went through the adapter once.
    let layers = &app.world().resource::<SentLayers>().0;
    let counted: Vec<usize> = layers
        .iter()
        .map(|layers| layers.iter().filter(|it| *it == "count").count())
        .collect();
    assert_eq!(counted, [1, 1], "{layers:?}");
}

/// The hold the gate put on the first turn call it saw.
#[derive(Resource, Default)]
struct FirstHold(Option<Entity>);

#[test]
fn a_held_call_goes_to_the_model_it_was_adapted_for() {
    let mut app = app();
    let first = Model::from_stream_turns([answer("first")]);
    let second = Model::from_stream_turns([answer("second")]);
    let hold_once = |calls: Query<Entity, (ReadyToStart, With<TurnCall>)>,
                     mut held: ResMut<FirstHold>,
                     mut commands: Commands| {
        for call in &calls {
            if held.0.is_none() {
                held.0 = Some(commands.spawn(HoldOf(call)).id());
            }
        }
    };
    app.init_resource::<FirstHold>()
        .add_systems(AgentPass, hold_once.in_set(Stage::Gate));
    let agent = agent_on(&mut app, &first);
    let held = |world: &mut World| world.resource::<FirstHold>().0.is_some();
    assert!(run_until(&mut app, held), "{:?}", notices(&app));
    // While the call is held, the agent's model changes.
    let changed = connection(&second);
    assert!(changed.is_some(), "the second model connects");
    if let Some(changed) = changed {
        app.world_mut().entity_mut(agent).insert(changed);
    }
    if let Some(hold) = app.world().resource::<FirstHold>().0 {
        app.world_mut().despawn(hold);
    }
    assert_ended(&mut app);
    // It goes where Fit measured it: the model it was adapted for.
    assert_eq!((first.request_count(), second.request_count()), (1, 0));
}

/// A reply holding a call whose arguments were cut off, a call whose
/// stream stopped before any argument text, and text.
fn malformed_reply() -> Option<Arc<rig_core::completion::CompletionResponse>> {
    let add = ToolName::new("add").ok()?;
    let cut_off = ToolFunction::parse(add.clone(), r#"{"a": 1"#);
    let empty = ToolFunction {
        invalid_arguments: Some(String::new()),
        ..ToolFunction::parse(add, "")
    };
    let call = |id: &str, function| {
        let id = rig_core::message::CallId::from_wire(id);
        AssistantContent::ToolCall(rig_core::message::ToolCall::new(id, function))
    };
    let choice = vec![
        call("cut", cut_off),
        call("empty", empty),
        AssistantContent::text("and some text"),
    ];
    Some(mock_response(choice))
}

/// A model that answers its first call with [`malformed_reply`] whole, not
/// as a stream, and every later one with text.
fn answers_whole() -> Handler {
    let called = std::sync::atomic::AtomicBool::new(false);
    Handler(ErasedHandler::new(FnServe::new(
        "answers-whole",
        move |_, _| {
            let first = !called.swap(true, std::sync::atomic::Ordering::Relaxed);
            let reply = malformed_reply()
                .filter(|_| first)
                .unwrap_or_else(|| mock_response(vec![AssistantContent::text("done")]));
            Reply::Outcome(Ok(rig_core::effect::Answered::Completion(reply)))
        },
    )))
}

/// Two cut-off calls that share an id are each answered with their own
/// arguments.
#[test]
fn cut_off_calls_that_share_an_id_are_answered_with_their_own_arguments() {
    let mut app = app();
    let model = Model::from_stream_turns([answer("done")]);
    let agent = agent_on(&mut app, &model);
    let called = std::sync::atomic::AtomicBool::new(false);
    let cut_twice = FnServe::new("cut-twice", move |_, _| {
        let id = rig_core::message::CallId::from_wire("same");
        let calls = [r#"{"a": 1"#, r#"{"b": 2"#].into_iter().filter_map(|raw| {
            let function = ToolFunction::parse(ToolName::new("add").ok()?, raw);
            let call = rig_core::message::ToolCall::new(id.clone(), function);
            Some(AssistantContent::ToolCall(call))
        });
        let reply = match called.swap(true, std::sync::atomic::Ordering::Relaxed) {
            false => Arc::new(
                Arc::unwrap_or_clone(mock_response(calls.collect()))
                    .with_finish_reason(FinishReason::Length)
                    .with_unfinished_calls([id.clone()]),
            ),
            true => mock_response(vec![AssistantContent::text("done")]),
        };
        Reply::Outcome(Ok(rig_core::effect::Answered::Completion(reply)))
    });
    set_handler(&mut app, agent, Handler(ErasedHandler::new(cut_twice)));
    assert_ended(&mut app);
    let results = results_at(&conversation(&app, agent), 2);
    assert_eq!(results.len(), 2, "{results:?}");
    for ((failed, said), own) in results.iter().zip(["a\\\": 1", "b\\\": 2"]) {
        assert!(*failed && said.contains("output limit"), "{said}");
        assert!(said.contains(own), "{said}");
    }
}

/// Answers the first turn call in Gate with [`malformed_reply`], as a
/// plugin standing in for the model does: nothing streams.
fn answer_malformed_in_place(
    mut calls: Query<&mut Decision, (With<TurnCall>, ReadyToStart)>,
    mut answered: Local<bool>,
) {
    for mut decision in &mut calls {
        if !std::mem::replace(&mut *answered, true)
            && let Some(reply) = malformed_reply()
        {
            let reply = rig_core::effect::Answered::Completion(reply);
            decision.decide(Decider::plugin("test"), Outcome(Ok(reply)));
        }
    }
}

/// The events the first model call of a run wrote, in order.
fn first_call_events(app: &mut App, agent: Entity) -> Vec<StreamEvent> {
    assert_ended(app);
    tick(app, 3);
    let said = conversation(app, agent);
    assert!(said.len() > 2, "the turn went on past the reply: {said:?}");
    let seen = &app.world().resource::<Streams>().events;
    let first = seen.first().map(|(call, _)| *call);
    let events = seen.iter().filter(|(call, _)| Some(*call) == first);
    events.map(|(_, event)| event.clone()).collect()
}

/// The same reply, holding malformed calls, writes the same events when a
/// handler answers with it whole and when a plugin puts it in place.
#[test]
fn a_reply_a_plugin_puts_in_place_writes_the_events_a_handlers_whole_reply_does() {
    let model = Model::from_stream_turns([answer("done")]);
    let mut handled = reading_app(|| {});
    let agent = agent_on(&mut handled, &model);
    set_handler(&mut handled, agent, answers_whole());
    let from_handler = first_call_events(&mut handled, agent);

    let mut placed = reading_app(answer_malformed_in_place.in_set(Stage::Gate));
    let agent = agent_on(&mut placed, &model);
    let in_place = first_call_events(&mut placed, agent);

    assert_eq!(in_place, from_handler);
    let arguments: Vec<&str> = from_handler
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Arguments { json, .. } => Some(json.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(arguments, [r#"{"a": 1"#]);
    let ends = from_handler
        .iter()
        .filter(|event| matches!(event, StreamEvent::End { .. }));
    assert_eq!(ends.count(), 3, "{from_handler:?}");
}

/// If an observer triggered by applying effect A's decision answers effect B,
/// B's queued decision must not overwrite the observer's answer or stamp its
/// decider.
#[test]
fn observer_answering_sibling_effect_is_not_overwritten_by_deferred_decision() {
    #[derive(Resource)]
    struct Pair {
        first: Entity,
        second: Entity,
    }

    let mut app = app();
    let first = app.world_mut().spawn(open("first")).id();
    let second = app.world_mut().spawn(open("second")).id();
    app.insert_resource(Pair { first, second })
        .add_systems(
            AgentPass,
            (|pair: Res<Pair>, mut decisions: Query<&mut Decision>, mut done: Local<bool>| {
                if *done {
                    return;
                }
                *done = true;
                if let Ok(mut d) = decisions.get_mut(pair.first) {
                    d.decide(Decider::plugin("decider-a"), Outcome::refused("from-a"));
                }
                if let Ok(mut d) = decisions.get_mut(pair.second) {
                    d.decide(Decider::plugin("decider-b"), Outcome::refused("from-b"));
                }
            })
            .in_set(Stage::Gate),
        )
        .add_observer(
            |added: On<Add<Outcome>>, pair: Res<Pair>, mut commands: Commands| {
                if added.entity == pair.first {
                    commands
                        .entity(pair.second)
                        .try_insert(Outcome::custom("from-observer"));
                }
            },
        );

    let second_id = app.world().get::<Effect>(second).map(Effect::id);
    app.update();

    assert!(has::<Settled>(&app, first));
    assert!(has::<Settled>(&app, second));
    let record_b = records(&app)
        .into_iter()
        .find(|record| Some(record.id) == second_id);
    let record_b = need!(record_b, "expected record for second effect");
    assert!(
        matches!(
            &record_b.outcome,
            Ok(rig_core::effect::Answered::Custom { payload }) if payload == "from-observer"
        ),
        "observer-installed answer on B must not be overwritten by B's queued decision: {record_b:?}"
    );
    assert!(
        record_b.reviewed.is_none(),
        "observer-installed answer on B must not be overwritten as reviewed: {record_b:?}"
    );
    assert_eq!(
        record_b.decided_by, None,
        "unapplied decision's decider must not be recorded on B"
    );
}

/// Repairing a fail-closed reviewer settles blocked work on the next
/// `app.update()` without spawning unrelated moves, and a permanently broken
/// reviewer does not spin multiple passes within one frame.
#[test]
fn repaired_reviewer_settles_blocked_effect_without_new_move_and_broken_reviewer_does_not_spin() {
    #[derive(Resource, Default)]
    struct ReviewRuns(usize);

    fn counting_review_breaks(
        broken: Res<Broken>,
        mut runs: ResMut<ReviewRuns>,
    ) -> bevy_ecs::error::Result {
        runs.0 += 1;
        breaks(&broken, Stage::Review)
    }

    let mut app = app();
    app.init_resource::<Broken>()
        .init_resource::<ReviewRuns>()
        .add_systems(AgentPass, counting_review_breaks.in_set(Stage::Review));

    app.world_mut().resource_mut::<Broken>().0 = Some(Stage::Review);
    let reviewed = app
        .world_mut()
        .spawn((open("reviewed"), Outcome::refused("no")))
        .id();
    app.update();
    assert!(!has::<Settled>(&app, reviewed));

    // A permanently broken reviewer must not spin multiple inner passes in one frame.
    app.world_mut().resource_mut::<ReviewRuns>().0 = 0;
    app.update();
    assert!(!has::<Settled>(&app, reviewed));
    assert_eq!(
        app.world().resource::<ReviewRuns>().0,
        1,
        "broken reviewer must run once per frame, not spin inner passes"
    );

    // Repair ONLY the reviewer's resource (no unrelated spawn!) and update.
    app.world_mut().resource_mut::<Broken>().0 = None;
    app.update();
    assert!(
        has::<Settled>(&app, reviewed),
        "repaired reviewer must settle pending effect without an unrelated component move"
    );

    // Once recovered and settled, the loop returns to quiescence.
    app.world_mut().resource_mut::<ReviewRuns>().0 = 0;
    app.update();
    assert_eq!(
        app.world().resource::<ReviewRuns>().0,
        0,
        "recovered loop should return to quiescence"
    );
}

/// Falling back from a rejected primary model via `(TurnCall, Rebuilt, fallback_conn)`
/// rebuilds a fresh `ModelRequest` with intact `prompt` and `history` for `Prepare` plugins,
/// restores tools stripped by the primary model's `Start`, applies the fallback model's own
/// defaults (never inheriting the primary's `cache` default), and drops reasoning refused by
/// the fallback's wire.
#[test]
fn rebuilt_route_to_rebuilds_fresh_request_with_target_capabilities_and_defaults() {
    use rig_core::catalog::ReasoningSupport;
    use rig_core::completion::{CacheRetention, Effort, Reasoning, UnsupportedOption};
    use rig_core::http_client::StatusCode;

    struct RefusesReasoning(ErasedHandler);
    impl Serve for RefusesReasoning {
        fn descriptor(&self) -> HandlerDescriptor {
            self.0.descriptor()
        }
        async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
            self.0.serve(kind, dispatch).await
        }
        fn check(&self, _: &EffectKind) -> Vec<UnsupportedOption> {
            vec![UnsupportedOption::new(
                "reasoning",
                "test",
                "hydrogen",
                "wire refuses reasoning",
            )]
        }
    }

    #[derive(Resource, Default)]
    struct PrepareObserved {
        calls: usize,
        saw_prompt_and_history: Vec<bool>,
    }

    #[derive(Resource, Clone)]
    struct FallbackTarget(Connection);

    let not_found = MockStreamEvent::Error(MockError::ProviderResponse(
        rig_core::ProviderResponseError::new(
            StatusCode::NOT_FOUND,
            r#"{"error":{"code":404,"status":"NOT_FOUND","message":"models/neon is not found for API version v1beta"}}"#,
        ),
    ));
    let primary = Model::from_stream_turns([vec![not_found]]);
    let fallback = Model::from_stream_turns([answer("from-hydrogen")]);

    // Primary: no tools, Short caching (so its Start clears tools and enables Short cache).
    let primary_conn = connection_caching(&primary, vec![CacheRetention::Short]);
    assert!(primary_conn.is_some(), "primary connection");
    let Some(mut primary_conn) = primary_conn else {
        return;
    };
    let mut primary_spec = (*primary_conn.spec).clone();
    primary_spec.tools = false;
    primary_spec.reasoning = ReasoningSupport::Unknown { default: None };
    primary_conn.spec = Arc::new(primary_spec);

    // Fallback: supports tools, unknown caching (empty retention -> must NOT inherit Short!),
    // unknown reasoning in catalog spec, but its wire refuses reasoning.
    let fallback_conn = connection_caching(&fallback, Vec::new());
    assert!(fallback_conn.is_some(), "fallback connection");
    let Some(mut fallback_conn) = fallback_conn else {
        return;
    };
    let mut fallback_spec = (*fallback_conn.spec).clone();
    fallback_spec.tools = true;
    fallback_spec.reasoning = ReasoningSupport::Unknown { default: None };
    fallback_conn.spec = Arc::new(fallback_spec);
    fallback_conn.handler = Handler(ErasedHandler::new(RefusesReasoning(
        fallback_conn.handler.0,
    )));

    // Prepare plugin simulating attachment repair / prompt inspection.
    fn prepare_observer(
        calls: Query<&ModelRequest, (Added<Admitted>, With<TurnCall>)>,
        mut observed: ResMut<PrepareObserved>,
    ) {
        for call in &calls {
            observed.calls += 1;
            observed
                .saw_prompt_and_history
                .push(call.prompt.is_some() && call.history.is_some());
        }
    }

    fn fallback_on_model_unavailable(
        failed: Query<
            (Entity, &Outcome, &Effect, &CallOf, &ForAgent),
            (ReadyToSettle, With<TurnCall>, Without<SupersededBy>),
        >,
        target: Res<FallbackTarget>,
        mut commands: Commands,
    ) {
        for (call, Outcome(outcome), effect, &CallOf(turn), &ForAgent(agent)) in &failed {
            if let Err(report) = outcome
                && report.is_model_unavailable()
            {
                commands
                    .spawn((
                        TurnCall,
                        Rebuilt,
                        target.0.clone(),
                        CallOf(turn),
                        ForAgent(agent),
                        Effect::with_parent_id(effect.parent),
                    ))
                    .add_related::<SupersededBy>(&[call]);
            }
        }
    }

    let mut app = app();
    app.init_resource::<PrepareObserved>()
        .insert_resource(FallbackTarget(fallback_conn))
        .add_systems(AgentPass, prepare_observer.in_set(PrepareSystems::Edit))
        .add_systems(
            AgentPass,
            fallback_on_model_unavailable.in_set(ReviewSystems::Act),
        );
    // Register a tool so we can verify primary stripped it and fallback got it back.
    app.add_tool(ReadFile);
    let agent = agent_on(&mut app, &primary);
    app.world_mut().entity_mut(agent).insert((
        primary_conn,
        ReasoningSetting(Some(Reasoning::Effort(Effort::High))),
    ));
    let done = |world: &mut World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, done), "{:?}", notices(&app));

    let ended = &app.world().resource::<Ended>().0;
    assert_eq!(
        ended.last().and_then(|o| match o {
            TurnOutcome::Answered(m) => m.final_answer(),
            _ => None,
        }),
        Some("from-hydrogen".to_owned())
    );
    let observed = app.world().resource::<PrepareObserved>();
    assert_eq!(observed.calls, 2);
    assert_eq!(
        observed.saw_prompt_and_history,
        vec![true, true],
        "rebuilt fallback call must expose intact prompt and history to Prepare plugins"
    );
    assert_eq!(primary.request_count(), 1);
    assert_eq!(fallback.request_count(), 1);
    let primary_reqs = primary.requests();
    let fallback_reqs = fallback.requests();
    let (Some(primary_req), Some(fallback_req)) = (primary_reqs.first(), fallback_reqs.first())
    else {
        return;
    };
    assert!(primary_req.tools.is_empty(), "primary has tools: false");
    assert_eq!(
        primary_req.options.cache,
        Some(CacheRetention::Short),
        "primary gets its own Short cache default"
    );
    assert!(
        !fallback_req.tools.is_empty(),
        "fallback must receive agent tools, not primary's stripped request"
    );
    assert_eq!(
        fallback_req.options.cache, None,
        "fallback must NOT inherit primary's Short cache default"
    );
    assert_eq!(
        primary_req.options.reasoning,
        Some(Reasoning::Effort(Effort::High))
    );
    assert_eq!(
        fallback_req.options.reasoning, None,
        "fallback must drop reasoning refused by the target wire"
    );
}

/// A `PrepareSystems::Edit` reroute (such as a PostHog model-flag selector)
/// carries and checks reasoning against the routed connection, just like a
/// `Rebuilt` fallback call.
#[test]
fn prepare_edit_reroute_drops_wire_refused_reasoning() {
    use rig_core::catalog::ReasoningSupport;
    use rig_core::completion::{Effort, Reasoning, UnsupportedOption};

    struct RefusesReasoning(ErasedHandler);
    impl Serve for RefusesReasoning {
        fn descriptor(&self) -> HandlerDescriptor {
            self.0.descriptor()
        }
        async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
            self.0.serve(kind, dispatch).await
        }
        fn check(&self, _: &EffectKind) -> Vec<UnsupportedOption> {
            vec![UnsupportedOption::new(
                "reasoning",
                "test",
                "neon",
                "wire refuses reasoning",
            )]
        }
    }

    #[derive(Resource, Clone)]
    struct FlagTarget(Connection);

    let default_model = Model::from_stream_turns([answer("from-default")]);
    let flagged_model = Model::from_stream_turns([answer("from-flagged")]);
    let Some(mut default_conn) = connection_caching(&default_model, Vec::new()) else {
        return;
    };
    let mut default_spec = (*default_conn.spec).clone();
    default_spec.reasoning = ReasoningSupport::Unknown { default: None };
    default_conn.spec = Arc::new(default_spec);

    let Some(mut flagged_conn) = connection_caching(&flagged_model, Vec::new()) else {
        return;
    };
    let mut flagged_spec = (*flagged_conn.spec).clone();
    flagged_spec.reasoning = ReasoningSupport::Unknown { default: None };
    flagged_conn.spec = Arc::new(flagged_spec);
    flagged_conn.handler = Handler(ErasedHandler::new(RefusesReasoning(flagged_conn.handler.0)));

    fn flag_select(
        mut calls: Query<&mut ModelRequest, (Added<Admitted>, With<TurnCall>)>,
        target: Res<FlagTarget>,
    ) {
        for mut call in &mut calls {
            call.connection = Some(target.0.clone());
        }
    }

    let mut app = app();
    app.insert_resource(FlagTarget(flagged_conn))
        .add_systems(AgentPass, flag_select.in_set(PrepareSystems::Edit));
    let agent = agent_on(&mut app, &default_model);
    app.world_mut().entity_mut(agent).insert((
        default_conn,
        ReasoningSetting(Some(Reasoning::Effort(Effort::High))),
    ));
    let done = |world: &mut World| !world.resource::<Ended>().0.is_empty();
    assert!(run_until(&mut app, done), "{:?}", notices(&app));
    assert_eq!(default_model.request_count(), 0);
    assert_eq!(flagged_model.request_count(), 1);
    assert_eq!(
        flagged_model
            .requests()
            .first()
            .and_then(|r| r.options.reasoning),
        None,
        "PrepareSystems::Edit reroute must drop wire-refused reasoning"
    );
}

/// Stops the turn when it sees the call `b`, as one that breaks loops does.
fn stop_at_b(
    calls: Query<(&ToolRequest, &ForAgent), (ReadyToStart, ToolCalls)>,
    mut commands: Commands,
) {
    for (request, &ForAgent(agent)) in &calls {
        if request.call.id.to_string() == "b" {
            commands.trigger(StopTurn::plugin_alone(agent, "loop-breaker", "looping"));
        }
    }
}

/// A gate that stops the turn over one call of a reply: what ran keeps its
/// result, that call and the ones after it never run, the model is not asked
/// again, and a restart finds nothing to carry on.
#[test]
fn a_gate_that_stops_the_turn_over_a_call_starts_nothing_more_across_a_restart() {
    let store = MemoryStore::default();
    let (mut app, _wakes) = kernel_app(&store);
    app.add_systems(AgentPass, stop_at_b.in_set(Stage::Gate));
    app.update();
    let model = Model::from_stream_turns([
        reply(&[("touch", "a"), ("touch", "b"), ("look", "c")]),
        answer("never"),
    ]);
    let agent = agent_on(&mut app, &model);
    assert_ended(&mut app);
    tick(&mut app, 3);
    let ended_as = ended(&app);
    assert!(
        matches!(ended_as.as_slice(), [TurnOutcome::Stopped(stop)]
            if matches!(stop.cause(), StopCause::Plugin { why, .. } if why == "looping")),
        "{ended_as:?}"
    );
    assert_eq!(model.request_count(), 1);
    let said = conversation(&app, agent);
    let results: Vec<_> = (0..said.len())
        .flat_map(|at| results_at(&said, at))
        .collect();
    assert!(
        matches!(results.as_slice(), [(false, a), (_, b), (_, c)]
            if a.contains("touched") && !b.contains("touched") && !c.contains("seen")),
        "{results:?}"
    );
    let ran = records(&app).into_iter().filter(|record| {
        matches!(record.kind, EffectKind::ToolCall { .. }) && record.started_ms.is_some()
    });
    assert_eq!(ran.count(), 1, "only the first call ran");
    drop(app);

    let (mut app, _wakes) = kernel_app(&store);
    app.update();
    let model = Model::from_stream_turns([answer("never")]);
    let agent = connected(&mut app, &model);
    tick(&mut app, 5);
    assert!(!has::<ActiveTurn>(&app, agent));
    assert_eq!((ended(&app).len(), model.request_count()), (0, 0));
    assert_eq!(conversation(&app, agent), said);
}

/// Answers with its arguments; changes nothing.
struct Echo;
test_tool!(Echo, name = "echo", desc = "Echoes.", call(self, _, args) => Ok(args.to_string()));

/// On a call [`hold_each`] held: once is enough.
#[derive(Component)]
struct HeldOnce;

/// Holds each tool call about to start, on a hold of its own.
fn hold_each(
    calls: Query<Entity, (ReadyToStart, ToolCalls, Without<HeldOnce>)>,
    mut commands: Commands,
) {
    for call in &calls {
        commands.entity(call).insert(HeldOnce);
        commands.spawn(HoldOf(call));
    }
}

/// The call `id`, with every hold on it released.
fn let_go(app: &mut App, id: &str) -> Entity {
    let world = app.world_mut();
    let call = call_named(world, id).unwrap_or(Entity::PLACEHOLDER);
    let holds: Vec<Entity> = world
        .get::<Holds>(call)
        .map(|holds| holds.iter().collect())
        .unwrap_or_default();
    assert!(!holds.is_empty(), "{id} is held");
    for hold in holds {
        world.despawn(hold);
    }
    call
}

/// Three calls of one reply, each on holds of its own, as a plugin that runs
/// a script before and after each call has them: one is refused, one starts
/// with other arguments and one has its result extended. They are released
/// in another order than they were made, and their results go back at once,
/// in the reply's order.
#[test]
fn calls_of_one_reply_held_apart_are_changed_apart_and_answer_in_order() {
    let mut app = app();
    let read_only = ToolOptions {
        footprint: Some(Touches::Reads(Scope::Anything)),
    };
    app.init_resource::<Reviewing>()
        .add_tool_with(Echo, read_only)
        .add_systems(
            AgentPass,
            (
                hold_each.in_set(Stage::Gate),
                hold_results.in_set(Stage::Review),
            ),
        );
    let echo =
        |id: &str| MockStreamEvent::tool_call(id, "echo", serde_json::json!({ "say": "before" }));
    let model = Model::from_stream_turns([
        vec![
            echo("refused"),
            echo("changed"),
            echo("extended"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        answer("done"),
    ]);
    let agent = agent_on(&mut app, &model);
    let held = |world: &mut World| {
        let mut held = world.query_filtered::<(), (With<HeldOnce>, With<Holds>)>();
        held.iter(world).count() == 3
    };
    assert!(run_until(&mut app, held), "{:?}", notices(&app));
    let answered = |app: &mut App, count: usize| {
        run_until(app, |world| world.resource::<Reviewing>().0.len() == count)
    };

    let extended = let_go(&mut app, "extended");
    assert!(answered(&mut app, 1), "it ran beside the held ones");
    if let Some(mut outcome) = app.world_mut().get_mut::<Outcome>(extended) {
        let text = format!("{} and more", outcome.tool_result().output().render());
        *outcome = Outcome::from(ToolResult::success(text.into()));
    }
    let refused = let_go(&mut app, "refused");
    if let Some(mut decision) = app.world_mut().get_mut::<Decision>(refused) {
        decision.decide(Decider::plugin("test"), Outcome::refused("not this one"));
    }
    assert!(answered(&mut app, 2));
    let changed = let_go(&mut app, "changed");
    if let Some(mut request) = app.world_mut().get_mut::<ToolRequest>(changed) {
        let arguments = &mut request.call.function.arguments;
        arguments.insert("say".to_owned(), "after".into());
    }
    assert!(answered(&mut app, 3));

    // Every result is held apart too: none goes back before the last.
    for id in ["changed", "refused"] {
        let_go(&mut app, id);
        tick(&mut app, 2);
        assert_eq!(conversation(&app, agent).len(), 2, "{id}");
    }
    let_go(&mut app, "extended");
    assert_messages(&mut app, agent, 4);
    let results = results_at(&conversation(&app, agent), 2);
    assert!(
        matches!(results.as_slice(), [(true, refused), (false, changed), (false, extended)]
            if refused.contains("not this one")
                && changed.contains("after") && !changed.contains("before")
                && extended.contains("before") && extended.contains("and more")),
        "{results:?}"
    );
    assert_eq!(model.request_count(), 2);
}

/// On a turn a plugin started: the model its calls go to.
#[derive(Component)]
struct RetryOn(Connection);

/// Sends the calls of a turn with [`RetryOn`] to its model.
fn retry_on(
    mut calls: Query<(&mut ModelRequest, &CallOf), (Added<Admitted>, With<TurnCall>)>,
    turns: Query<&RetryOn>,
) {
    for (mut call, &CallOf(turn)) in &mut calls {
        if let Ok(RetryOn(connection)) = turns.get(turn) {
            call.connection = Some(connection.clone());
        }
    }
}

/// A plugin takes the last answer out and starts a turn of its own that asks
/// another model the same message. The agent keeps its own model, which the
/// next turn goes to.
#[test]
fn a_turn_a_plugin_starts_on_another_model_answers_anew_and_leaves_the_agents_model() {
    let mut app = app();
    app.add_systems(AgentPass, retry_on.in_set(PrepareSystems::Edit));
    let own = Model::from_stream_turns([answer("first"), answer("third")]);
    let other = Model::from_stream_turns([answer("second")]);
    let agent = agent_on(&mut app, &own);
    assert_ended_n(&mut app, 1);
    let to = need!(connection(&other), "the scripted model connects");
    let world = app.world_mut();
    if let Some(mut conversation) = world.get_mut::<Conversation>(agent) {
        conversation.splice(1.., [], Author::plugin("retry"));
    }
    let turn = world.spawn((TurnOf(agent), RetryOn(to))).id();
    world.spawn((TurnCall, CallOf(turn), ForAgent(agent)));
    assert_ended_n(&mut app, 2);
    let said = conversation(&app, agent);
    assert!(
        matches!(said.as_slice(), [Message::User { .. }, reply]
            if reply.final_answer().as_deref() == Some("second")),
        "{said:?}"
    );
    let asked = other.requests();
    let asked: Vec<usize> = asked.iter().map(|it| it.chat_history.len()).collect();
    assert_eq!(asked, [1], "the message, without the answer taken out");

    steer(&mut app, agent, "and now?");
    assert_ended_n(&mut app, 3);
    assert_eq!((own.request_count(), other.request_count()), (2, 1));
    let last = conversation(&app, agent)
        .last()
        .and_then(Message::final_answer);
    assert_eq!(last.as_deref(), Some("third"));
}

/// A write a replay answers from its record in `FromRecord`: a gate that
/// would refuse it now sees it decided, and the tool never runs.
#[test]
fn a_call_answered_from_a_record_is_not_judged_by_a_gate_again() {
    let mut app = app();
    let replay = |mut calls: Query<&mut Decision, (ReadyToStart, ToolCalls)>| {
        for mut decision in &mut calls {
            let answer = ToolResult::success("recorded".into());
            decision.decide(Decider::plugin("replay"), answer);
        }
    };
    app.init_resource::<Gated>()
        .add_systems(AgentPass, gate.in_set(Stage::Gate))
        .add_systems(AgentPass, replay.in_set(GateSystems::FromRecord));
    let model = Model::from_stream_turns([reply(&[("touch", "refused")]), answer("done")]);
    let agent = agent_on(&mut app, &model);
    assert_messages(&mut app, agent, 4);
    assert_eq!(app.world().resource::<Gated>().seen.len(), 1);
    let results = results_at(&conversation(&app, agent), 2);
    let kept = matches!(results.as_slice(), [(false, said)] if said.contains("recorded"));
    assert!(kept, "{results:?}");
    let call = need!(tool_record(&app, "touch"));
    assert_eq!(call.started_ms, None, "the tool never ran");
}

/// A plugin starts a call as a streaming reply finishes asking for it, and
/// the stream then fails: the reply is asked for again without a trace of
/// the call or its result.
#[test]
fn a_call_started_before_its_reply_failed_is_not_in_the_retry() {
    use futures::{StreamExt as _, stream};

    let mut app = app();
    let start_early = |mut deltas: MessageReader<StreamDelta>,
                       replies: Query<(&CallOf, &ForAgent)>,
                       mut commands: Commands| {
        for delta in deltas.read() {
            if let StreamEvent::End { content, .. } = &delta.event
                && let Some(call) = content.as_tool_call().cloned()
                && let Ok((of, agent)) = replies.get(delta.effect)
            {
                commands.spawn((ToolRequest { call }, CallOf(of.0), ForAgent(agent.0)));
            }
        }
    };
    app.insert_resource(RetryPolicy {
        first_backoff: Duration::ZERO,
        ..RetryPolicy::DEFAULT
    })
    .add_systems(PostUpdate, start_early);
    let agent = agent_on(&mut app, &Model::from_stream_turns([answer("unused")]));
    // The first reply asks for `look`, and fails once `failing` is closed.
    let (failing, failed) = async_channel::bounded::<()>(1);
    let look = need_ok!(ToolName::new("look"));
    let look = AssistantContent::tool_call("l", look, serde_json::json!({}));
    let serve = move |_: EffectKind, _: Dispatch| {
        if failed.is_closed() {
            let said = mock_response(vec![AssistantContent::text("ok")]);
            return Reply::Stream(Box::pin(stream::iter([Ok(Relayed::Done(said))])));
        }
        let (part, content) = (Part::new(0), look.clone());
        let asked = Relayed::Item(Item::Event(StreamEvent::End { part, content }));
        let failed = failed.clone();
        let fail = async move {
            failed.recv().await.ok();
            Err(stream_truncated())
        };
        let reply = stream::iter([Ok(asked)]).chain(stream::once(fail));
        Reply::Stream(Box::pin(reply))
    };
    let handler = Handler(ErasedHandler::new(FnServe::new("fails-once", serve)));
    set_handler(&mut app, agent, handler);
    let looked = |world: &mut World| {
        let mut calls =
            world.query_filtered::<(), (With<ToolRequest>, With<Started>, With<Settled>)>();
        calls.iter(world).next().is_some()
    };
    assert!(run_until(&mut app, looked), "it ran before the reply ended");
    failing.close();
    assert_ended(&mut app);
    assert_answered(&app, "ok");
    // Every call and every result names its tool, and nothing else said here
    // has that word: none is in either request or in the conversation.
    let mut heard = format!("{:?}", conversation(&app, agent));
    for record in model_records(&app) {
        if let EffectKind::Completion { request, .. } = &record.kind {
            heard += &format!("\n{:?}", request.chat_history);
        }
    }
    assert_eq!(heard.lines().count(), 3, "{heard}");
    assert!(!heard.contains("look"), "{heard}");
}
