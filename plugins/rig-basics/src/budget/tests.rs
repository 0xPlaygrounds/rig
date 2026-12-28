use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::catalog::Catalog;
use rig_core::completion::Usage;
use rig_core::streaming::Relayed;
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_ecs::inbox::Recalled;
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, app_on, collect, connect, first_agent, log_ended, reply,
    run_until,
};

use super::*;
use crate::telemetry::usage::tests::{reported, stalling, streaming, text};
use crate::telemetry::usage::{Spent, StoppedUsage};
use crate::test_support::{need, need_ok};

/// The text of every notice written so far.
fn seen(app: &App) -> Vec<String> {
    let notices = &app.world().resource::<Collected<Notice>>().0;
    notices.iter().map(|notice| notice.text.clone()).collect()
}

/// An app on `settings` with the budget, its agent on `model`.
fn budgeted(settings: &str, model: &Model<MockScript, MockRuntime>) -> (App, Receiver<()>) {
    budgeted_on(&MemoryStore::default(), settings, model)
}

/// As [`budgeted`], on `store`.
fn budgeted_on(
    store: &MemoryStore,
    settings: &str,
    model: &Model<MockScript, MockRuntime>,
) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    app.insert_resource(Settings::from_toml(settings))
        .add_plugins((AgentPlugin, SessionLogPlugin, BudgetPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    collect::<Notice>(&mut app);
    collect::<Recalled>(&mut app);
    app.finish();
    app.cleanup();
    // Not what a budget run this test runs under handed down.
    app.insert_resource(HandedDown(Limit::default()));
    app.update();
    let world = app.world_mut();
    if let (Some(agent), Some(connection)) = (first_agent(world), connect(model)) {
        world.entity_mut(agent).insert(connection);
    }
    (app, wakes)
}

/// Delivers `text` to the primary agent and waits until `ended` turns have ended.
fn deliver_turn(app: &mut App, wakes: &Receiver<()>, text: &str, ended: usize) {
    if let Some(agent) = first_agent(app.world_mut()) {
        app.world_mut()
            .trigger(Deliver::new(agent, text, DeliveryMode::Steer));
    }
    run_until(app, wakes, |world| {
        world.resource::<Ended>().0.len() == ended
    });
}

/// Runs `/line` for the agent, and returns the notices it wrote.
fn command(app: &mut App, line: &str) -> Vec<String> {
    let before = seen(app).len();
    if let Some(agent) = first_agent(app.world_mut()) {
        let run = RunCommand::new(agent, line.to_owned());
        app.world_mut().trigger(run);
    }
    app.update();
    seen(app).into_iter().skip(before).collect()
}

fn record_spent(world: &mut World, agent: Option<Entity>, input: u64, output: u64) {
    world.trigger(Spent {
        agent,
        turn: None,
        model: None,
        purpose: None,
        usage: Usage::new().input_tokens(input).output_tokens(output),
    });
}

/// Has the agent stall mid-call while 30 tokens are recorded, past a limit of
/// 20: the turn stops with `why`, which an error notice tells, and the next
/// turn's model call is refused.
fn stops_the_running_turn_and_refuses_the_next_call(settings: &str, handed: Limit, why: &str) {
    let model = Model::from_stream_turns([reply("never sent")]);
    let (mut app, wakes) = budgeted(settings, &model);
    app.insert_resource(HandedDown(handed));
    let agent = need!(first_agent(app.world_mut()));
    let connection = need!(stalling(Vec::new()));
    app.world_mut().entity_mut(agent).insert(connection);
    app.world_mut()
        .trigger(Deliver::new(agent, "Go.", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| streaming(world, agent, None));
    record_spent(app.world_mut(), Some(agent), 20, 10);
    run_until(&mut app, &wakes, |world| {
        world.resource::<Ended>().0.len() == 1
    });
    let ended = format!("{:?}", app.world().resource::<Ended>().0);
    assert!(ended.contains("Stopped") && ended.contains(why), "{ended}");
    let spent = app.world().resource::<SessionUsage>().0.total;
    assert_eq!(spent.total_tokens(), 30, "recorded spend is in");
    let errors = &app.world().resource::<Collected<Notice>>().0;
    let said = errors
        .iter()
        .any(|notice| notice.level == NoticeLevel::Error && notice.text.contains(why));
    assert!(said, "an error notice says why");
    let connection = need!(connect(&model));
    app.world_mut().entity_mut(agent).insert(connection);
    deliver_turn(&mut app, &wakes, "Again.", 2);
    let ended = format!("{:?}", app.world().resource::<Ended>().0.get(1));
    assert!(
        ended.contains("Budget reached: 30 of 20 tokens spent") && ended.contains(why),
        "{ended}"
    );
    assert_eq!(model.request_count(), 0, "the refused call was never sent");
}

/// A subagent the budget stops is told why in its own view, as its idle
/// root is.
#[test]
fn a_stopped_subagent_is_told_why() {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, wakes) = budgeted("[budget]\ntokens = 20", &model);
    let world = app.world_mut();
    let root = need!(first_agent(world));
    let spec = rig_ecs::spawn::AgentSpec::default();
    let child = need_ok!(rig_ecs::spawn::spawn(
        world,
        rig_ecs::spawn::Origin::ChildOf(root),
        spec
    ));
    let connection = need!(stalling(Vec::new()));
    world.entity_mut(child).insert(connection);
    world.trigger(Deliver::new(child, "Go.", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| streaming(world, child, None));
    record_spent(app.world_mut(), Some(child), 20, 10);
    run_until(&mut app, &wakes, |world| {
        world.resource::<Ended>().0.len() == 1
    });
    let errors = &app.world().resource::<Collected<Notice>>().0;
    let told = |agent: Entity| {
        errors.iter().any(|notice| {
            notice.level == NoticeLevel::Error
                && notice.agent == Some(agent)
                && notice.text.starts_with("Budget reached")
        })
    };
    assert!(told(child) && told(root), "{errors:?}");
}

#[test]
fn a_reached_budget_stops_the_running_turn_and_refuses_the_next_call() {
    let why = "Raise it with /budget";
    let unlimited = Limit::default();
    stops_the_running_turn_and_refuses_the_next_call("[budget]\ntokens = 20", unlimited, why);
}

/// A run given 20 tokens via environment variables holds itself to them, with
/// no budget of its own.
#[test]
fn a_handed_down_limit_stops_the_running_turn_and_refuses_the_next_call() {
    let left = Limit {
        usd: None,
        tokens: Some(20),
    };
    let why = "the limit in RIG_BUDGET_TOKENS, set in the environment: \
               start this rig again with more.";
    stops_the_running_turn_and_refuses_the_next_call("", left, why);
}

/// The end of a reply of a million output tokens, which the catalog's
/// DeepSeek price makes cost something.
fn costly() -> MockStreamEvent {
    MockStreamEvent::final_response(Usage::new().input_tokens(0).output_tokens(1_000_000))
}

#[test]
fn a_dollar_budget_refuses_once_spent_and_is_kept_with_the_session() {
    let spec = need_ok!(
        Catalog::builtin().resolve("deepseek/deepseek-flash"),
        "the catalog lists DeepSeek"
    )
    .shared();
    let model = Model::from_stream_turns([
        vec![MockStreamEvent::text("one"), costly()],
        vec![MockStreamEvent::text("never sent"), costly()],
    ])
    .priced_as(spec);
    let store = MemoryStore::default();
    let (mut app, wakes) = budgeted_on(&store, "", &model);
    command(&mut app, "budget 0.01");
    deliver_turn(&mut app, &wakes, "Go.", 1);
    let spent = app.world().resource::<SessionUsage>().0.total.cost;
    assert!(spent > 0.01, "the first call is priced past it: ${spent}");
    deliver_turn(&mut app, &wakes, "Again.", 2);
    let ended = format!("{:?}", app.world().resource::<Ended>().0.get(1));
    assert!(
        ended.contains(&format!("Budget reached: ${spent:.2} of $0.01 spent")),
        "{ended}"
    );
    assert_eq!(model.request_count(), 1, "the refused call was never sent");

    // The session keeps its budget.
    app.update();
    drop(app);
    let (restarted, _) = budgeted_on(&store, "", &model);
    let kept = restarted.world().resource::<Budget>().0.usd;
    assert_eq!(kept, Some(0.01));
}

#[test]
fn what_was_handed_down_holds_a_run_without_a_budget_of_its_own() {
    let model = Model::from_stream_turns([reply("never sent")]);
    let (mut app, wakes) = budgeted("", &model);
    // Garbled variables allow nothing, as a child left nothing gets.
    let handed = handed_down(Some("NaN".to_owned()), Some("lots".to_owned()));
    assert_eq!(
        handed,
        Limit {
            usd: Some(0.0),
            tokens: Some(0)
        }
    );
    assert_eq!(handed_down(None, None), Limit::default());
    let not_utf8 = std::env::VarError::NotUnicode(std::ffi::OsString::new());
    let unread = handed_down(variable(Err(not_utf8)), None);
    assert_eq!(
        unread.usd,
        Some(0.0),
        "a value that is not UTF-8 allows nothing"
    );
    app.insert_resource(HandedDown(handed));
    assert_eq!(
        command(&mut app, "budget"),
        [
            "No budget: 0 tokens spent. Against the limits in RIG_BUDGET_USD and \
             RIG_BUDGET_TOKENS: $0.00 of $0.00 and 0 of 0 tokens spent."
        ]
    );
    deliver_turn(&mut app, &wakes, "Go.", 1);
    let ended = format!("{:?}", app.world().resource::<Ended>().0);
    assert!(ended.contains(USD_VARIABLE), "{ended}");
    assert_eq!(model.request_count(), 0);

    // `/budget` says what was spent against the variables that are set.
    app.insert_resource(HandedDown(Limit {
        usd: None,
        tokens: Some(8000),
    }));
    record_spent(app.world_mut(), None, 2500, 500);
    assert_eq!(
        command(&mut app, "budget"),
        [
            "No budget: 3.0k tokens spent. Against the limit in RIG_BUDGET_TOKENS: 3.0k of 8.0k tokens spent."
        ]
    );
}

#[test]
fn budget_sets_shows_and_removes_the_sessions_budget() {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, _wakes) = budgeted("[budget]\nusd = 5.0", &model);
    assert_eq!(
        command(&mut app, "budget"),
        ["Budget: $0.00 of $5.00 spent."]
    );
    assert_eq!(
        command(&mut app, "budget 1k tokens"),
        ["Budget: $0.00 of $5.00 and 0 of 1.0k tokens spent."]
    );
    // A refused command comes back to the input with why.
    command(&mut app, "budget lots");
    let recalled = &app.world().resource::<Collected<Recalled>>().0;
    let why = recalled.last().map(|recalled| recalled.why.as_deref());
    assert!(
        why.flatten()
            .is_some_and(|why| why.starts_with("Not a budget: lots")),
        "{why:?}"
    );
    assert_eq!(
        command(&mut app, "budget off"),
        ["No budget: 0 tokens spent."]
    );
    assert_eq!(app.world().resource::<Budget>().0, Limit::default());

    // A call with no price is in no dollar budget, and both say so.
    let world = app.world_mut();
    let agent = first_agent(world);
    record_spent(world, agent, 900, 100);
    let said = command(&mut app, "budget 1.00");
    assert_eq!(
        said,
        [
            "Budget: $0.00 of $1.00 spent. 1 of 1 calls had no price, such as a subscription \
             model's, and are not in the dollars: /budget 500000 tokens counts them."
        ]
    );
    command(&mut app, "budget 1200 tokens");
    #[cfg(feature = "tui")]
    shows_in_the_status_line(&app);
}

/// The status line's budget: the dollars marked as leaving out a call,
/// red past 80% of the tokens.
#[cfg(feature = "tui")]
fn shows_in_the_status_line(app: &App) {
    let status = &app.world().resource::<rig_tui::AppStatus>().0;
    let item = status.iter().find(|item| item.name == "budget");
    let shown = item.map(|item| (item.text.as_str(), item.tone));
    assert_eq!(
        shown,
        Some(("$0.00+/$1.00 1.0k/1.2k tokens", rig_tui::Tone::Red)),
        "past 80% of the tokens"
    );
}

#[test]
fn lowering_the_budget_below_what_was_spent_stops_the_running_turn() {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, wakes) = budgeted("[budget]\ntokens = 100", &model);
    let agent = need!(first_agent(app.world_mut()));
    let connection = need!(stalling(Vec::new()));
    app.world_mut().entity_mut(agent).insert(connection);
    app.world_mut()
        .trigger(Deliver::new(agent, "Go.", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| streaming(world, agent, None));
    record_spent(app.world_mut(), Some(agent), 20, 10);
    app.update();
    assert_eq!(
        app.world()
            .resource::<SessionUsage>()
            .0
            .total
            .total_tokens(),
        30
    );
    assert!(app.world().resource::<Ended>().0.is_empty(), "it works on");
    assert_eq!(
        command(&mut app, "budget 25 tokens"),
        [
            "Budget: 30 of 25 tokens spent.",
            "Budget reached: 30 of 25 tokens spent. Raise it with /budget and send again, \
             or [budget] in settings.toml for new sessions."
        ]
    );
    run_until(&mut app, &wakes, |world| {
        world.resource::<Ended>().0.len() == 1
    });
    let ended = format!("{:?}", app.world().resource::<Ended>().0);
    assert!(ended.contains("Raise it with /budget"), "{ended}");
}

/// A loop of calls each stopped mid-stream on a model relaying `items`,
/// under a budget of 50 tokens: the budget refuses a call within a bounded
/// number of them, whatever the provider reported, `streamed` being what
/// each reply streamed before its stop, if anything.
fn stopped_calls_reach_the_budget(
    items: &[Relayed],
    streamed: Option<&str>,
) -> Option<(App, Receiver<()>, Entity)> {
    let model = Model::from_stream_turns([reply("unused")]);
    let (mut app, wakes) = budgeted("[budget]\ntokens = 50", &model);
    let connection = stalling(items.to_vec())?;
    let agent = first_agent(app.world_mut())?;
    app.world_mut().entity_mut(agent).insert(connection);
    let ended = |world: &World| world.resource::<Ended>().0.len();
    let mut refused = false;
    for _ in 0..30 {
        let before = ended(app.world());
        app.world_mut()
            .trigger(Deliver::new(agent, "Go.", DeliveryMode::Steer));
        run_until(&mut app, &wakes, |world| {
            ended(world) > before || streaming(world, agent, streamed)
        });
        if ended(app.world()) > before {
            let last = format!("{:?}", app.world().resource::<Ended>().0.last());
            refused = last.contains("Budget reached");
            assert!(refused, "{last}");
            break;
        }
        app.world_mut().trigger(StopTurn::new(agent));
        run_until(&mut app, &wakes, |world| ended(world) > before);
        app.update();
    }
    assert!(refused, "{:?}", seen(&app));
    Some((app, wakes, agent))
}

#[test]
fn stopped_calls_whose_provider_reported_usage_reach_the_budget() {
    let items = [text("The answer"), reported(30, 7), text(" is")];
    stopped_calls_reach_the_budget(&items, Some("The answer is"));
}

#[test]
fn stopped_calls_with_an_estimate_reach_the_budget() {
    let items = [text("The answer is")];
    stopped_calls_reach_the_budget(&items, Some("The answer is"));
}

/// A call stopped before anything came refuses the next, and setting the
/// budget again accepts it.
#[test]
fn calls_stopped_before_anything_streamed_reach_the_budget() {
    let (mut app, wakes, agent) = need!(stopped_calls_reach_the_budget(&[], None));
    assert_eq!(app.world().resource::<StoppedUsage>().unknown, 1);
    let shown = command(&mut app, "budget").join("\n");
    assert!(
        shown.contains("what 1 model call spent") && shown.contains("Set /budget again to go on."),
        "{shown}"
    );
    command(&mut app, "budget 50 tokens");
    app.world_mut()
        .trigger(Deliver::new(agent, "Go on.", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| streaming(world, agent, None));
}

#[test]
fn tokens_accepts_lowercase_m_suffix() {
    assert_eq!(tokens("2m"), Some(2_000_000));
    assert_eq!(tokens("2M"), Some(2_000_000));
    assert_eq!(tokens("500k"), Some(500_000));
    assert_eq!(tokens("500K"), Some(500_000));
}
