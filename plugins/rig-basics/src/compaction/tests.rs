use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::catalog::ReasoningSupport;
use rig_core::completion::{Effort, Message, Reasoning};
use rig_core::conversation::Entry;
use rig_core::message::{AssistantContent, AssistantMessage, CallId, ToolName};
use rig_core::test_utils::{MockError, MockRuntime, MockScript, MockStreamEvent};
use rig_memory::CompactionSettings;

use super::*;
use crate::test_support::{need, notices};
use rig_harness_test_support::{
    Ended, MemoryStore, app_on, collect, commit_message, connect, first_agent, log_ended, reply,
    run_until,
};

mod pending;

fn start_with(
    store: &MemoryStore,
    keep: u64,
    before: impl FnOnce(&mut App),
) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    before(&mut app);
    app.set_error_handler(bevy_ecs::error::warn)
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    rig_harness::load::<CompactionPlugin>(&mut app, "rig-basics", "path plugins/rig-basics");
    app.finish();
    app.update();
    app.insert_resource(CompactionDefault(CompactionSettings {
        keep_recent_tokens: keep,
        ..CompactionSettings::default()
    }));
    collect::<Notice>(&mut app);
    (app, wakes)
}

fn agent(
    app: &mut App,
    model: &Model<MockScript, MockRuntime>,
    window: u32,
    messages: Vec<Message>,
) -> Option<Entity> {
    let mut connection = connect(model)?;
    let spec = connection.spec.as_ref().clone().with_context_window(window);
    connection.spec = Arc::new(spec.with_max_output_tokens(8_000));
    let world = app.world_mut();
    let agent = world
        .query_filtered::<Entity, With<Agent>>()
        .iter(world)
        .next()?;
    world.entity_mut(agent).insert(connection);
    for message in messages {
        commit_message(world, agent, message).ok()?;
    }
    Some(agent)
}

fn ask(app: &mut App, wakes: &Receiver<()>, agent: Entity, text: &str, turns: usize) {
    app.world_mut()
        .trigger(Deliver::new(agent, text, DeliveryMode::Steer));
    run_until(app, wakes, |world| {
        world.resource::<Ended>().0.len() >= turns
    });
}

fn compact(app: &mut App, wakes: &Receiver<()>, agent: Entity, focus: &str, turns: usize) {
    app.world_mut().trigger(Compact {
        entity: agent,
        focus: focus.to_owned(),
    });
    run_until(app, wakes, |world| {
        world.resource::<Ended>().0.len() >= turns
    });
}

fn answer(app: &App) -> Option<String> {
    match app.world().resource::<Ended>().0.last() {
        Some(TurnOutcome::Answered(message)) => message.final_answer(),
        _ => None,
    }
}

fn stopped_by_user(app: &App) -> bool {
    matches!(
        app.world().resource::<Ended>().0.last(),
        Some(TurnOutcome::Stopped(stop)) if *stop.cause() == rig_core::conversation::StopCause::User
    )
}

fn holds_summary(entry: &Entry) -> bool {
    entry.author == Some(summary_author())
}

fn entries(world: &World, agent: Entity) -> Vec<Entry> {
    let Some(conversation) = world.get::<Conversation>(agent) else {
        return Vec::new();
    };
    (0..conversation.messages().len())
        .filter_map(|at| conversation.entry(at))
        .collect()
}

fn sent(model: &Model<MockScript, MockRuntime>) -> Vec<String> {
    model
        .requests()
        .iter()
        .map(|r| serde_json::to_string(r).unwrap_or_default())
        .collect()
}

fn tool_pair(id: &str, tool: &str, output: String) -> Vec<Message> {
    let Ok(name) = ToolName::new(tool) else {
        return Vec::new();
    };
    let call = AssistantContent::tool_call(id, name.clone(), serde_json::json!({}));
    vec![
        Message::Assistant(AssistantMessage::new(vec![call])),
        Message::tool_result(CallId::from_wire(id), name, output),
    ]
}

fn turns(from: usize, count: usize) -> Vec<Message> {
    (from..from + count)
        .flat_map(|turn| {
            [
                Message::user(format!("question {turn}: {}", "word ".repeat(200))),
                Message::assistant(format!("answer {turn}")),
            ]
        })
        .collect()
}

fn overflow_error() -> Vec<MockStreamEvent> {
    vec![MockStreamEvent::Error(MockError::Provider(
        "prompt too long".to_owned(),
    ))]
}

struct Capped {
    inner: rig_core::serve::ErasedHandler,
    limit: u64,
    refusals: Arc<AtomicUsize>,
}

impl Capped {
    fn check(&self, request: &CompletionRequest) -> RequestFit {
        let actual = serde_json::to_vec(&request.chat_history)
            .unwrap_or_default()
            .len() as u64;
        if actual > self.limit {
            RequestFit::Over {
                actual,
                limit: self.limit,
                unit: "bytes",
            }
        } else {
            RequestFit::Fits
        }
    }
}

impl Serve for Capped {
    fn descriptor(&self) -> rig_core::effect::HandlerDescriptor {
        self.inner.descriptor()
    }

    fn request_fit(&self, request: &CompletionRequest, _: Projection) -> RequestFit {
        self.check(request)
    }

    async fn serve(
        &self,
        kind: rig_core::effect::EffectKind,
        dispatch: rig_core::serve::Dispatch,
    ) -> rig_core::serve::Reply {
        if let rig_core::effect::EffectKind::Completion { request, .. } = &kind
            && self.check(request) != RequestFit::Fits
        {
            self.refusals.fetch_add(1, Ordering::Relaxed);
            return rig_core::serve::Reply::Outcome(Err(ErrorReport::new(
                ErrorKind::Provider,
                "prompt too long",
            )
            .with_code("context_length_exceeded")));
        }
        self.inner.handle(kind, dispatch).await
    }
}

/// Switching a 2,000-message session onto a bridge-like 160 KB cold limit completes in ONE
/// summary call (never a serial chunk loop), preserves user goals/corrections, and answers the
/// pending prompt without refusal.
#[test]
fn model_switch_2000_messages_into_160kb_cold_limit_uses_one_summary_call() {
    let model = Model::from_stream_turns([
        reply("## Goal\nShip single-call compaction with all safety checks."),
        reply("Resumed cleanly."),
    ]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 20_000, |_| {});
    let mut history = Vec::with_capacity(2_000);
    history.push(Message::user(
        "INITIAL_GOAL: fix 20-minute model switch compaction",
    ));
    for i in 0..990 {
        if i % 200 == 100 {
            history.push(Message::user(format!(
                "USER_CORRECTION_{i}: preserve invariants"
            )));
        }
        history.extend(tool_pair(
            &format!("c{i}"),
            "shell",
            format!("log {i}: {}", "x".repeat(800)),
        ));
    }
    history.push(Message::assistant(
        "Latest progress before switching models.",
    ));
    assert!(history.len() >= 1_980);

    let id = need!(agent(&mut app, &model, 1_048_576, history));
    let refusals = Arc::new(AtomicUsize::new(0));
    if let Some(mut connection) = app.world_mut().get_mut::<Connection>(id) {
        connection.handler.0 = rig_core::serve::ErasedHandler::new(Capped {
            inner: connection.handler.0.clone(),
            limit: 160_000,
            refusals: refusals.clone(),
        });
    }

    ask(&mut app, &wakes, id, "Continue after switching models.", 1);
    assert_eq!(refusals.load(Ordering::Relaxed), 0, "{:?}", notices(&app));
    assert_eq!(answer(&app).as_deref(), Some("Resumed cleanly."));

    let requests = model.requests();
    assert_eq!(
        requests.len(),
        2,
        "expected 1 summary call + 1 turn call: {:?}",
        notices(&app)
    );
    let summary_req = need!(requests.first());
    let summary_bytes = serde_json::to_vec(&summary_req.chat_history)
        .unwrap_or_default()
        .len();
    assert!(summary_bytes <= 160_000, "summary_bytes={summary_bytes}");

    let summary_json = serde_json::to_string(summary_req).unwrap_or_default();
    let live = entries(app.world(), id);
    assert!(live.first().is_some_and(holds_summary));
    let live_json = serde_json::to_string(&live).unwrap_or_default();
    assert!(summary_json.contains("INITIAL_GOAL: fix 20-minute model switch compaction"));
    for i in [100, 300, 500, 700] {
        let needle = format!("USER_CORRECTION_{i}: preserve invariants");
        assert!(
            summary_json.contains(&needle),
            "summarized prefix dropped {needle}"
        );
    }
    assert!(
        summary_json.contains("USER_CORRECTION_900: preserve invariants")
            || live_json.contains("USER_CORRECTION_900: preserve invariants"),
        "USER_CORRECTION_900 lost from both summary prompt and kept tail"
    );
    assert!(live_json.contains("Continue after switching models."));
}

/// Compaction never inherits `High` reasoning effort; it caps to `Off` when disableable or `Low`.
#[test]
fn compaction_caps_reasoning_effort_to_off_or_low() {
    for (can_disable, expected) in [
        (true, Some(Reasoning::Off)),
        (false, Some(Reasoning::Effort(Effort::Low))),
    ] {
        let model = Model::from_stream_turns([reply("## Goal\nShort summary.")]);
        let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
        let id = need!(agent(&mut app, &model, 200_000, turns(0, 4)));
        if let Some(mut connection) = app.world_mut().get_mut::<Connection>(id) {
            let mut spec = connection.spec.as_ref().clone();
            spec.reasoning = ReasoningSupport::Listed {
                levels: vec![Effort::Low, Effort::Medium, Effort::High],
                budget: None,
                can_disable,
                default: Some(Effort::High),
            };
            connection.spec = Arc::new(spec);
        }
        app.world_mut()
            .entity_mut(id)
            .insert(ReasoningSetting(Some(Reasoning::Effort(Effort::High))));

        compact(&mut app, &wakes, id, "", 1);
        let requests = model.requests();
        assert_eq!(requests.len(), 1, "{:?}", notices(&app));
        assert_eq!(
            requests.first().and_then(|r| r.options.reasoning),
            expected,
            "can_disable={can_disable}"
        );
    }
}

/// Opaque overflow during summarization retries at most once with half the budget, then stops.
#[test]
fn opaque_summary_overflow_retries_once_and_never_loops() {
    let model = Model::from_stream_turns([overflow_error(), reply("## Goal\nCompacted on retry.")]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let id = need!(agent(&mut app, &model, 200_000, turns(0, 8)));
    compact(&mut app, &wakes, id, "", 1);
    let reqs = sent(&model);
    assert_eq!(reqs.len(), 2, "{:?}", notices(&app));
    let (first, second) = (need!(reqs.first()), need!(reqs.get(1)));
    assert!(
        second.len() < first.len(),
        "retry should halve prompt: {} vs {}",
        second.len(),
        first.len()
    );
    assert!(entries(app.world(), id).first().is_some_and(holds_summary));

    let model = Model::from_stream_turns([
        overflow_error(),
        overflow_error(),
        reply("must never be sent"),
    ]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let id = need!(agent(&mut app, &model, 200_000, turns(0, 8)));
    compact(&mut app, &wakes, id, "", 1);
    assert_eq!(model.requests().len(), 2, "must not loop past 1 retry");
    assert!(!entries(app.world(), id).iter().any(holds_summary));
}

/// If the conversation prefix changes while summarization is in flight, `apply_summary` aborts
/// cleanly without clobbering the concurrent edit.
#[test]
fn concurrent_edit_during_summarization_aborts_splice() {
    fn mutate_in_flight(
        calls: Query<&ForAgent, (ReadyToSettle, With<Summarizing>)>,
        mut conversations: Query<&mut Conversation>,
    ) {
        for &ForAgent(agent) in &calls {
            if let Ok(mut conv) = conversations.get_mut(agent) {
                conv.edit_each(Author::plugin("concurrent"), |_| {
                    Some(Message::user("CONCURRENT_EDIT"))
                });
            }
        }
    }

    let model = Model::from_stream_turns([reply("## Goal\nStale summary.")]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |app| {
        app.add_systems(AgentPass, mutate_in_flight.in_set(ReviewSystems::Act));
    });
    let id = need!(agent(&mut app, &model, 200_000, turns(0, 4)));
    compact(&mut app, &wakes, id, "", 1);
    let live = entries(app.world(), id);
    assert!(
        !live.iter().any(holds_summary),
        "stale summary must not splice"
    );
    assert!(
        serde_json::to_string(&live)
            .unwrap_or_default()
            .contains("CONCURRENT_EDIT")
    );
    assert!(
        notices(&app)
            .iter()
            .any(|n| n.contains("changed meanwhile")),
        "{:?}",
        notices(&app)
    );
}

/// Near-window auto-compaction runs before the turn call and preserves the pending user prompt.
#[test]
fn threshold_auto_compaction_preserves_pending_prompt() {
    let model = Model::from_stream_turns([reply("## Goal\nPrior work."), reply("Done.")]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let id = need!(agent(&mut app, &model, 17_000, turns(0, 12)));
    ask(&mut app, &wakes, id, "PENDING_PROMPT_TEXT", 1);
    assert_eq!(answer(&app).as_deref(), Some("Done."));
    let reqs = sent(&model);
    assert_eq!(reqs.len(), 2, "{:?}", notices(&app));
    assert!(
        !reqs
            .first()
            .unwrap_or(&String::new())
            .contains("PENDING_PROMPT_TEXT")
    );
    assert!(
        reqs.get(1)
            .unwrap_or(&String::new())
            .contains("PENDING_PROMPT_TEXT")
    );
    assert!(entries(app.world(), id).first().is_some_and(holds_summary));
}

/// Overflow recovery runs once per turn; a second overflow in the same turn fails final keeping prompt.
#[test]
fn overflow_recovery_runs_once_per_turn() {
    let model = Model::from_stream_turns([
        overflow_error(),
        reply("## Goal\nRecovered."),
        reply("Succeeded after recovery."),
    ]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let id = need!(agent(&mut app, &model, 200_000, turns(0, 4)));
    ask(&mut app, &wakes, id, "keep going", 1);
    assert_eq!(answer(&app).as_deref(), Some("Succeeded after recovery."));
    assert_eq!(model.requests().len(), 3);

    let model = Model::from_stream_turns([
        overflow_error(),
        reply("## Goal\nRecovered once."),
        overflow_error(),
        reply("must never run"),
    ]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let id = need!(agent(&mut app, &model, 200_000, turns(0, 4)));
    ask(&mut app, &wakes, id, "PRESERVED_PROMPT", 1);
    assert_eq!(model.requests().len(), 3);
    assert!(matches!(
        app.world().resource::<Ended>().0.as_slice(),
        [TurnOutcome::Failed(f)] if f.class() == FailureClass::Final && f.keeps_prompt()
    ));
    assert!(
        serde_json::to_string(&entries(app.world(), id))
            .unwrap_or_default()
            .contains("PRESERVED_PROMPT")
    );
}

/// `/compact <focus>` updates any previous summary and forwards the focus instructions.
#[test]
fn second_compaction_updates_previous_summary_with_focus() {
    let model = Model::from_stream_turns([
        reply("## Goal\nRelease code ZX-4471."),
        reply("## Goal\nRelease code ZX-4471, tests pass."),
    ]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |_| {});
    let id = need!(agent(&mut app, &model, 200_000, turns(0, 4)));
    compact(&mut app, &wakes, id, "", 1);
    for msg in turns(4, 4) {
        let _ = commit_message(app.world_mut(), id, msg);
    }
    compact(&mut app, &wakes, id, "keep the release code", 2);
    let reqs = sent(&model);
    assert_eq!(reqs.len(), 2, "{:?}", notices(&app));
    let second = reqs.get(1).cloned().unwrap_or_default();
    assert!(second.contains("<previous-summary>"), "{second}");
    assert!(second.contains("ZX-4471"), "{second}");
    assert!(second.contains("keep the release code"), "{second}");
    assert!(
        app.world()
            .get::<Conversation>(id)
            .and_then(|conv| previous_summary(conv))
            .is_some_and(|s| s.contains("tests pass"))
    );
}

/// A reviewer in `ReviewSystems::Act` can cancel compaction by clearing `Summarizing.summary`.
#[test]
fn reviewer_can_cancel_compaction() {
    fn cancel(mut calls: Query<&mut Summarizing, ReadyToSettle>) {
        for mut s in &mut calls {
            s.summary = None;
        }
    }
    let model = Model::from_stream_turns([reply("## Goal\nWould have spliced.")]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), 100, |app| {
        app.add_systems(AgentPass, cancel.in_set(ReviewSystems::Act));
    });
    let id = need!(agent(&mut app, &model, 200_000, turns(0, 4)));
    compact(&mut app, &wakes, id, "", 1);
    assert!(!entries(app.world(), id).iter().any(holds_summary));
    assert!(notices(&app).iter().any(|n| n.contains("cancelled")));
}

/// Puts a note right after each summary a compaction spliced in, in the conversation and in the
/// turn's request already built from it.
fn note_after_summary(
    mut changes: MessageReader<ConversationChanged>,
    mut agents: Query<&mut Conversation>,
    mut calls: Query<(&mut ModelRequest, &ForAgent), (Added<Admitted>, With<TurnCall>)>,
) {
    let by = || Author::plugin("working-set");
    let note = || Entry::new(Message::user("WORKING_SET")).by(by());
    for ConversationChanged { agent, change } in changes.read() {
        let Some(summary) = summary_in(&change.change) else {
            continue;
        };
        let Ok(mut conversation) = agents.get_mut(*agent) else {
            continue;
        };
        let Some(at) = conversation.index_of(summary) else {
            continue;
        };
        let summary = conversation.messages().get(at).cloned();
        conversation.splice(at + 1..at + 1, [note()], by());
        for (mut call, _) in calls.iter_mut().filter(|(_, of)| of.0 == *agent) {
            let Some(history) = &mut call.history else {
                continue;
            };
            let mut sent = history.messages().iter();
            let at = sent.position(|sent| Some(sent) == summary.as_ref());
            if let Some(at) = at {
                history.splice(at + 1..at + 1, [note()], by());
            }
        }
    }
}

/// A plugin that follows each summary with an entry of its own sees each compaction once: the
/// entry is in the next request and the saved session once, and a restart adds no other.
#[test]
fn a_plugins_entry_after_the_summary_goes_in_once_across_a_restart() {
    fn noting(app: &mut App) {
        app.add_systems(AgentPass, note_after_summary.in_set(PrepareSystems::Edit));
    }
    let model = Model::from_stream_turns([reply("## Goal\nShip it."), reply("On it.")]);
    let store = MemoryStore::default();
    let (mut app, wakes) = start_with(&store, 100, noting);
    let id = need!(agent(&mut app, &model, 200_000, turns(0, 4)));
    compact(&mut app, &wakes, id, "", 1);
    ask(&mut app, &wakes, id, "Go on.", 2);
    let next = sent(&model).pop().unwrap_or_default();
    let (summary, note) = (next.find("Ship it."), next.find("WORKING_SET"));
    assert!(summary.is_some() && summary < note, "{next}");
    assert_eq!(next.matches("WORKING_SET").count(), 1, "{next}");
    app.update();
    drop(app);

    let (mut app, _wakes) = start_with(&store, 100, noting);
    app.update();
    let id = need!(first_agent(app.world_mut()));
    let saved = serde_json::to_string(&entries(app.world(), id)).unwrap_or_default();
    assert_eq!(saved.matches("WORKING_SET").count(), 1, "{saved}");
}
