//! Bounded scout: the tool `scout` sends a helper with a fresh conversation
//! and tools that only read to answer one question in at most `max_requests`
//! model requests. With its last one it has no tools and must answer, so the
//! agent hears from it in any case. The helper goes once its call is answered.
//! `[scout] model` is the helper's model, else it has the agent's.

use std::collections::BTreeSet;

use bevy_ecs::system::SystemParam;
use rig_ecs::StartupSystems;
use rig_ecs::retry::Verdict;
use rig_ecs::turn::BackgroundWork;
use rig_harness::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;

const NAME: &str = "scout";
const DESCRIPTION: &str = "Send a helper to find something out. It reads but changes nothing, and \
    it knows only the question. You get its answer; call it several times in one reply to look \
    for several things side by side.";
const PROMPT: &str = "You are a scout: find out what you are asked and answer briefly, with the \
    places you found it in. You can read but not change anything, and you have few requests.";
const LAST: &str = "This is your last request and you have no tools left. Answer now with what \
    you have found, and say what is still open.";

/// The requests a helper has when the call does not say.
const REQUESTS: u32 = 6;

/// `[scout]` in `settings.toml`.
#[derive(Resource, Deserialize, Clone, Default)]
#[serde(default, deny_unknown_fields)]
struct ScoutSettings {
    /// The helpers' model, as `vendor/model`.
    model: Option<String>,
}

/// The arguments of a `scout` call.
#[derive(Deserialize, JsonSchema)]
struct Search {
    /// What to find out, in full: the helper knows nothing else.
    question: String,
    /// The most model requests it may make; 6 unless given.
    max_requests: Option<std::num::NonZeroU32>,
}

/// On a helper, and saved, so that a restart finds those it left behind.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Saved, Default, Clone, Debug)]
struct Helper;

/// On a helper: the call it works for and the requests it made.
#[derive(Component)]
struct Scout {
    call: Entity,
    max: u32,
    made: u32,
}

/// On a call: its helper.
#[derive(Component)]
struct SentOut(Entity);

/// Adds the tool `scout`.
#[derive(Default)]
pub struct BoundedScoutPlugin;

impl Plugin for BoundedScoutPlugin {
    fn build(&self, app: &mut App) {
        // Scouts only read, so they run beside each other.
        let options = ToolOptions {
            footprint: Some(Touches::Reads(Scope::Anything)),
        };
        app.add_setting::<ScoutSettings>(NAME)
            .register_type::<Helper>()
            .add_open_tool(NAME, DESCRIPTION, options, send)
            .add_systems(Startup, clear.before(StartupSystems::Reconcile))
            .add_systems(
                AgentPass,
                (
                    last_request.in_set(PrepareSystems::Edit),
                    stay_within.in_set(Stage::Gate),
                    no_retry.in_set(ReviewSystems::Edit),
                ),
            )
            .add_observer(count)
            .add_observer(cut_short)
            .add_observer(ended)
            .add_observer(call_over);
    }
}

/// Starts the helper of a call.
fn send(
    called: On<ToolCalled<Search>>,
    agents: Query<&ToolAccess>,
    tools: Query<(&ToolDef, &Footprint)>,
    settings: Res<ScoutSettings>,
    mut spawner: Spawner,
    mut decisions: Query<&mut Decision>,
) {
    let access = agents.get(called.agent).cloned().unwrap_or_default();
    let reading = tools.iter().filter(|(_, touches)| touches.0.reads_only());
    let names = reading.map(|(tool, _)| tool.0.name.as_str());
    let names = names.filter(|&name| name != NAME && access.keeps(name));
    let spec = AgentSpec {
        name: NAME.to_owned(),
        model: settings.model.clone(),
        tools: Some(names.map(str::to_owned).collect()),
        system_prompt: Some(PROMPT.to_owned()),
        under: Some(called.effect),
        ..AgentSpec::default()
    };
    match spawner.spawn(Origin::ChildOf(called.agent), spec) {
        Ok(mut helper) => {
            let max = called.args.max_requests.map_or(REQUESTS, |max| max.get());
            let call = called.call;
            helper.insert((Helper, Scout { call, max, made: 0 }));
            let id = helper.id();
            let ask = Deliver::new(id, called.args.question.as_str(), DeliveryMode::Steer);
            let author = Author::agent(called.agent_id.0.as_str(), None);
            let mut commands = helper.commands();
            commands.entity(call).insert(SentOut(id));
            commands.trigger(ask.with_author(author));
        }
        Err(why) => {
            if let Ok(mut decision) = decisions.get_mut(called.call) {
                decision.decide(Decider::plugin(NAME), failed(why.to_string()));
            }
        }
    }
}

fn failed(why: String) -> ToolResult {
    ToolResult::failed(ToolExecutionError::other(why))
}

/// Retires the helpers an app that was killed left behind.
fn clear(helpers: Query<Entity, With<Helper>>, mut commands: Commands) {
    for entity in &helpers {
        commands.trigger(Retire { entity });
    }
}

/// Counts each request a helper sends, one sent again too.
fn count(
    started: On<Add<Started>>,
    requests: Query<&ForAgent, With<TurnCall>>,
    mut scouts: Query<&mut Scout>,
) {
    if let Ok(&ForAgent(helper)) = requests.get(started.entity)
        && let Ok(mut scout) = scouts.get_mut(helper)
    {
        scout.made += 1;
    }
}

/// Takes the tools off a helper's last request and tells it to answer.
fn last_request(
    mut requests: Query<(&mut ModelRequest, &ForAgent), (With<TurnCall>, Added<Admitted>)>,
    scouts: Query<&Scout>,
) {
    for (mut request, &ForAgent(helper)) in &mut requests {
        if scouts
            .get(helper)
            .is_ok_and(|scout| scout.made + 1 == scout.max)
        {
            request.request_mut().tools.clear();
            if let Some(history) = &mut request.history {
                history.push(Entry::new(message::Message::user(LAST)).by(Author::plugin(NAME)));
            }
        }
    }
}

/// Refuses a request past the limit, such as the last one sent again by
/// another plugin.
fn stay_within(
    mut requests: Query<(&ForAgent, &mut Decision), (ReadyToStart, With<TurnCall>)>,
    scouts: Query<&Scout>,
) {
    for (&ForAgent(helper), mut decision) in &mut requests {
        if scouts
            .get(helper)
            .is_ok_and(|scout| scout.made >= scout.max)
        {
            let why = Outcome::refused("the scout has no request left");
            decision.decide(Decider::plugin(NAME), why);
        }
    }
}

/// Lets a failure of the last request stand.
fn no_retry(
    mut failures: Query<(&mut RetryVerdict, &ForAgent), (With<TurnCall>, ReadyToSettle)>,
    scouts: Query<&Scout>,
) {
    for (mut verdict, &ForAgent(helper)) in &mut failures {
        let last = scouts.get(helper).is_ok_and(|it| it.made >= it.max);
        if last && matches!(verdict.0, Verdict::Retry(_)) {
            verdict.0 = Verdict::Final;
        }
    }
}

/// Answers the calls of helpers.
#[derive(SystemParam)]
struct Answers<'w, 's> {
    scouts: Query<'w, 's, (&'static Scout, &'static Conversation)>,
    decisions: Query<'w, 's, &'static mut Decision>,
    commands: Commands<'w, 's>,
}

impl Answers<'_, '_> {
    /// Ends `helper` and answers its call with what it said last, or why it
    /// said nothing.
    fn finish(&mut self, helper: Entity, said: Result<String, String>) {
        let Ok((scout, conversation)) = self.scouts.get(helper) else {
            return;
        };
        let made = scout.made;
        let result = match said {
            Err(why) => failed(format!("The scout failed: {why}")),
            Ok(text) if text.trim().is_empty() => {
                let used = used(conversation);
                failed(format!(
                    "The scout made {made} requests and gave no answer. It used: {used}."
                ))
            }
            Ok(text) if made >= scout.max => ToolResult::success(
                format!("The search was cut short after {made} requests. What it has:\n{text}")
                    .into(),
            ),
            Ok(text) => ToolResult::success(text.into()),
        };
        if let Ok(mut decision) = self.decisions.get_mut(scout.call) {
            decision.decide(Decider::plugin(NAME), result);
        }
        self.commands.trigger(Retire { entity: helper });
    }
}

/// The tools the replies in `conversation` called, by name.
fn used(conversation: &Conversation) -> String {
    let replies = conversation.messages().iter();
    let calls = replies.flat_map(|message| match &**message {
        message::Message::Assistant(reply) => reply.tool_calls().collect(),
        _ => Vec::new(),
    });
    let names: BTreeSet<_> = calls.map(|call| call.function.name.as_str()).collect();
    if names.is_empty() {
        return "no tool".to_owned();
    }
    names.into_iter().collect::<Vec<_>>().join(", ")
}

/// Takes the reply to a helper's last request as its answer, whatever tools
/// it still calls.
fn cut_short(
    settled: On<Add<Settled>>,
    requests: Query<(&ForAgent, &Outcome), (With<TurnCall>, Without<SupersededBy>)>,
    mut answers: Answers,
) {
    let Ok((&ForAgent(helper), outcome)) = requests.get(settled.entity) else {
        return;
    };
    let last = (answers.scouts.get(helper)).is_ok_and(|(scout, _)| scout.made >= scout.max);
    if let Some(reply) = outcome.completion().filter(|_| last) {
        answers.finish(helper, Ok(reply.text()));
    }
}

/// Takes the end of a helper's turn as its answer, unless a call it left
/// running still owes it a result, which starts another turn.
fn ended(
    settled: On<Add<Settled>>,
    turns: Query<(&ForAgent, &TurnOutcome)>,
    background: BackgroundWork,
    mut answers: Answers,
) {
    let Ok((&ForAgent(helper), outcome)) = turns.get(settled.entity) else {
        return;
    };
    let said = match outcome {
        TurnOutcome::Answered(_) if background.awaiting(helper) => return,
        TurnOutcome::Answered(message::Message::Assistant(reply)) => Ok(reply.text()),
        TurnOutcome::Answered(_) => Ok(String::new()),
        TurnOutcome::Failed(why) => Err(why.to_string()),
        TurnOutcome::Stopped(stop) => Err(stop.cause().to_string()),
    };
    answers.finish(helper, said);
}

/// Ends the helper of a call that is over some other way, such as by a stop.
fn call_over(settled: On<Add<Settled>>, calls: Query<&SentOut>, mut commands: Commands) {
    if let Ok(&SentOut(entity)) = calls.get(settled.entity) {
        commands.trigger(Retire { entity });
    }
}

#[cfg(test)]
mod tests;
