//! Check-in: once a turn has made as many model requests as `[check_in]
//! every` says, 10 unless set, the next one waits while the user is asked
//! whether to go on. What the user types meanwhile counts as yes and goes
//! with that request; no answer, or nobody to ask, stops the turn.

use std::num::NonZeroU32;

use rig_harness::prelude::*;

/// Who the plugin decides as.
const NAME: &str = "check-in";
const CONTINUE: &str = "continue";

/// `[check_in]` in `settings.toml`.
#[derive(Resource, serde::Deserialize, Clone, Copy)]
#[serde(default, deny_unknown_fields)]
struct CheckIn {
    /// The requests a turn makes before the user is asked, each time.
    every: NonZeroU32,
}

impl Default for CheckIn {
    fn default() -> Self {
        let every = NonZeroU32::MIN.saturating_add(9);
        Self { every }
    }
}

/// On a turn: what it did.
#[derive(Component, Default)]
struct Made {
    requests: u32,
    calls: u32,
    /// The requests since the user last let it go on.
    since: u32,
}

/// On the question, which holds the request it is about.
#[derive(Component)]
struct Question;

/// On a request that needs no yes, or no further one: the user gave it.
#[derive(Component)]
struct Cleared;

/// On a request sent again after a failure: it was counted, and let go.
#[derive(Component)]
struct Again;

/// Asks the user every so many requests of a turn whether to go on.
#[derive(Default)]
pub struct CheckInPlugin;

impl Plugin for CheckInPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<CheckIn>("check_in")
            .register_required_components::<TurnOf, Made>()
            .add_systems(AgentPass, (answered, ask).chain().in_set(Stage::Gate))
            .add_observer(count)
            .add_observer(sent_again)
            .add_observer(typed)
            // Another plugin may put another request in the place of a held one.
            .add_observer(follow_successor::<Question>);
    }
}

/// Counts what a turn starts.
fn count(
    started: On<Add<Started>>,
    calls: Query<
        (&CallOf, Has<TurnCall>),
        (Or<(With<TurnCall>, With<ToolRequest>)>, Without<Again>),
    >,
    mut turns: Query<&mut Made>,
) {
    if let Ok((&CallOf(turn), request)) = calls.get(started.entity)
        && let Ok(mut made) = turns.get_mut(turn)
    {
        made.requests += u32::from(request);
        made.since += u32::from(request);
        made.calls += u32::from(!request);
    }
}

/// Marks the request that takes the place of one that was sent.
fn sent_again(
    replaced: On<Add<SupersededBy>>,
    sent: Query<&SupersededBy, (With<TurnCall>, With<Started>)>,
    mut commands: Commands,
) {
    if let Ok(by) = sent.get(replaced.entity) {
        commands.entity(by.successor()).insert(Again);
    }
}

/// Holds the request that would be one too many with a question.
fn ask(
    requests: Query<
        (Entity, &CallOf, &ForAgent, &Decision),
        (
            ReadyToStart,
            With<TurnCall>,
            Without<Cleared>,
            Without<Again>,
        ),
    >,
    turns: Query<&Made>,
    every: Res<CheckIn>,
    answerers: Answerers,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    for (request, &CallOf(turn), &ForAgent(agent), decision) in &requests {
        let Ok(made) = turns.get(turn) else {
            continue;
        };
        if made.since < every.every.get() || decision.is_decided() {
            continue;
        }
        let so_far = format!("{} requests and {} tool calls", made.requests, made.calls);
        if !answerers.can_answer(Some(agent)) {
            let why = format!("after {so_far} nobody is there to say whether to go on");
            notices.write(Notice::error(agent, format!("The turn is stopped: {why}.")));
            commands.trigger(StopTurn::plugin(agent, NAME, &why));
            continue;
        }
        let question = Ask::new("Go on with this turn?")
            .body(format!("It has made {so_far}."))
            .choice(CONTINUE, "Continue")
            .choice("stop", "Stop");
        commands.spawn((question, Question, ForAgent(agent), HoldOf(request)));
    }
}

/// Lets the request go, or stops the turn as the user's stop does.
fn answered(
    questions: Query<(Entity, &Outcome, &HoldOf, &ForAgent), (With<Question>, Added<Outcome>)>,
    requests: Query<&CallOf>,
    mut turns: Query<&mut Made>,
    mut commands: Commands,
) {
    for (question, outcome, &HoldOf(request), &ForAgent(agent)) in &questions {
        if !Answer::of(outcome).is_some_and(|answer| answer.is(CONTINUE)) {
            commands.trigger(StopTurn::new(agent));
            continue;
        }
        start_anew(request, &requests, &mut turns);
        commands.entity(request).insert(Cleared);
        commands.entity(question).remove::<HoldOf>();
    }
}

/// Counts to the next question from here.
fn start_anew(request: Entity, requests: &Query<&CallOf>, turns: &mut Query<&mut Made>) {
    if let Ok(&CallOf(turn)) = requests.get(request)
        && let Ok(mut made) = turns.get_mut(turn)
    {
        made.since = 0;
    }
}

/// What the user types instead of an answer is a yes. The request that waits
/// was built without it, so one that has it takes its place; a queued
/// message has its own time.
fn typed(
    accepted: On<Add<Started>>,
    messages: Query<(&Incoming, &ForAgent)>,
    questions: Query<(Entity, &HoldOf, &ForAgent), With<Question>>,
    requests: Query<&CallOf>,
    mut turns: Query<&mut Made>,
    mut commands: Commands,
) {
    let Ok((message, &ForAgent(agent))) = messages.get(accepted.entity) else {
        return;
    };
    if message.author.kind != AuthorKind::User {
        return;
    }
    for (question, &HoldOf(request), _) in questions.iter().filter(|it| it.2.0 == agent) {
        start_anew(request, &requests, &mut turns);
        commands.entity(question).despawn();
        if message.mode == DeliveryMode::Queue {
            commands.entity(request).insert(Cleared);
        } else if let Ok(&CallOf(turn)) = requests.get(request) {
            let next = (TurnCall, Rebuilt, Cleared, CallOf(turn), ForAgent(agent));
            commands.spawn(next).add_related::<SupersededBy>(&[request]);
        }
    }
}

#[cfg(test)]
mod tests;
