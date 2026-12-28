//! Session replay: with `--replay SESSION` the user's messages of a saved
//! session are sent anew, and each model and tool call is answered from its
//! record. The run ends as a success when it came to the same conversation,
//! and as a failure at the first request that differs. Every other run keeps
//! such a record, in the plugin's files of the session.

mod compare;
mod record;

use std::mem;
use std::time::SystemTime;

use rig_harness::prelude::*;
use rig_harness::rig_ecs::retry::RetryPolicy;
use rig_harness::rig_ecs::{Persist, WriteLogs};

use record::{Line, Replay};

/// Who the plugin decides as, and its folder.
const NAME: &str = "session-replay";
const FLAG: &str = "replay";

/// Runs a saved session again from its record.
#[derive(Default)]
pub struct SessionReplayPlugin;

impl Plugin for SessionReplayPlugin {
    fn build(&self, app: &mut App) {
        let flag = Flag::new(FLAG, "Run a saved session again from its record");
        app.add_flag(flag.value("SESSION")).keeps_files(NAME);
    }

    fn finish(&self, app: &mut App) {
        let invoked = app.world().get_resource::<Invoked>();
        let session = invoked
            .and_then(|it| it.flag_value(FLAG))
            .map(str::to_owned);
        let Some(session) = session else {
            app.init_resource::<record::Kept>()
                .add_observer(record::keep_typed)
                .add_observer(record::keep_settled)
                .add_systems(Persist, record::write.in_set(WriteLogs));
            return;
        };
        match Replay::load(app.world(), &session) {
            Ok(replay) => {
                app.insert_resource(replay)
                    .add_systems(AgentPass, answer.in_set(GateSystems::FromRecord))
                    .add_systems(
                        Update,
                        go_on
                            .before(AgentLoop)
                            .run_if(|start: Res<RunStart>| start.is_over()),
                    )
                    .add_observer(replayed);
            }
            Err(why) => {
                app.refuse_run(format!("--replay {session}: {why}"));
            }
        }
    }
}

/// Answers each call from the record that nothing answered or started yet,
/// held or not, before any gate sees it. A call that is
/// not the turn's own is refused, as nothing may run.
fn answer(
    mut requests: Query<
        (
            Entity,
            &ModelRequest,
            Option<&Adapted>,
            Option<&mut Partial>,
            (Option<&CallOf>, Has<TurnCall>, Option<&ForAgent>),
            &mut Decision,
        ),
        (
            (
                With<Admitted>,
                Without<Started>,
                Without<Outcome>,
                Without<Settled>,
                Without<SupersededBy>,
            ),
            ModelCalls,
        ),
    >,
    mut calls: Query<
        (
            Entity,
            &ToolRequest,
            Option<&InReply>,
            &ForAgent,
            &mut Decision,
        ),
        (
            (
                With<Admitted>,
                Without<Started>,
                Without<Outcome>,
                Without<Settled>,
                Without<SupersededBy>,
            ),
            ToolCalls,
        ),
    >,
    turns: Query<&Recovery>,
    policy: Res<RetryPolicy>,
    mut replay: ResMut<Replay>,
    mut ending: Ending,
) {
    let refused = || Outcome::refused("a replay runs nothing that its record does not answer");
    for (call, request, adapted, partial, (turn, own, agent), mut decision) in &mut requests {
        if decision.is_decided() {
            continue;
        }
        let Some(&ForAgent(agent)) = agent.filter(|_| own && !replay.over) else {
            decision.decide(Decider::plugin(NAME), refused());
            continue;
        };
        replay.asked += 1;
        let nth = replay.asked;
        let Some(Line { record, seen }) = replay.requests.pop_front() else {
            let why = format!("Request {nth} has no answer in the record.");
            ending.fail(&mut replay, agent, why);
            continue;
        };
        // One that never started was not sent, and has no whole request.
        if record.started_ms.is_some()
            && let Some(differs) = compare::differences(&record, request, adapted)
        {
            let why = format!("Request {nth} is not the recorded one.\n{differs}");
            ending.fail(&mut replay, agent, why);
            continue;
        }
        if let Some(cause) = &seen.stopped {
            if let Some(mut partial) = partial {
                *partial = seen.partial();
            }
            ending.stop(agent, cause);
            continue;
        }
        if let (Err(why), Some(_)) = (&record.outcome, record.started_ms) {
            // The kernel judges, and sends again, only what its handler failed.
            let retries = turn.and_then(|&CallOf(turn)| turns.get(turn).ok());
            let retries = retries.map_or(0, |recovery| recovery.retries);
            let verdict = match policy.verdict(why, retries, SystemTime::now()) {
                Verdict::Retry(_) => Verdict::Retry(Duration::ZERO),
                verdict => verdict,
            };
            ending.commands.entity(call).insert(RetryVerdict(verdict));
        }
        let by = record.decided_by.unwrap_or(Decider::plugin(NAME));
        decision.decide(by, record.outcome);
        // What the user sent while that request ran.
        for message in replay.sent_meanwhile() {
            ending.send(agent, message);
        }
    }
    let mut stopped = None;
    for (call, request, place, &ForAgent(agent), mut decision) in &mut calls {
        if decision.is_decided() {
            continue;
        }
        let Some(place) = place.filter(|_| !replay.over) else {
            decision.decide(Decider::plugin(NAME), refused());
            continue;
        };
        let Some(Line { record, seen }) = replay.calls.get(&place.at()) else {
            let tool = request.call.function.name.as_str();
            let why = format!("A call of `{tool}` has no answer in the record.");
            ending.fail(&mut replay, agent, why);
            continue;
        };
        let outcome = Outcome::from(record.outcome.clone());
        if let Some(published) = &record.published {
            let published = Published(published.clone());
            ending.commands.entity(call).insert(published);
        }
        if let Some(cause) = &seen.stopped {
            ending.commands.entity(call).insert(IfStopped(outcome));
            stopped = Some((agent, cause.clone()));
        } else {
            let by = record.decided_by.clone();
            decision.decide(by.unwrap_or(Decider::plugin(NAME)), outcome);
        }
    }
    // Once each call of the reply has what it answers.
    if let Some((agent, cause)) = stopped {
        ending.stop(agent, &cause);
    }
}

/// Takes a tool call that settled off the record: what is left was not made.
fn replayed(
    settled: On<Add<Settled>>,
    calls: Query<&InReply, Without<SupersededBy>>,
    mut replay: ResMut<Replay>,
) {
    if let Ok(place) = calls.get(settled.entity)
        && replay.calls.remove(&place.at()).is_some()
    {
        replay.called += 1;
    }
}

/// Sends what the user sent next once the agent is idle, and ends the run
/// when that was all.
fn go_on(
    agents: Query<(Entity, &Conversation), Without<ActiveTurn>>,
    coming: Query<(), (With<Incoming>, Without<Settled>)>,
    mut replay: ResMut<Replay>,
    mut ending: Ending,
) {
    let Ok((agent, conversation)) = agents.single() else {
        return;
    };
    if replay.over || !coming.is_empty() {
        return;
    }
    let next = replay.sent_next();
    if !next.is_empty() {
        for message in next {
            ending.send(agent, message);
        }
        return;
    }
    let (requests, calls) = (replay.requests.len(), replay.calls.len());
    if requests + calls > 0 {
        let why =
            format!("Left over in the record: {requests} model calls and {calls} tool calls.");
        ending.fail(&mut replay, agent, why);
    } else if conversation.messages() != replay.conversation {
        let why = "Every call was replayed, but the conversation is not the recorded one.";
        ending.fail(&mut replay, agent, why.to_owned());
    } else {
        replay.over = true;
        let text = format!(
            "The replay came to the same conversation: {} model calls and {} tool calls.",
            replay.asked, replay.called
        );
        ending.notices.write(Notice::info(agent, text));
        ending.commands.trigger(Exit(ExitReason::Quit));
    }
}

/// What a replay does to the run.
#[derive(bevy_ecs::system::SystemParam)]
struct Ending<'w, 's> {
    notices: MessageWriter<'w, Notice>,
    commands: Commands<'w, 's>,
}

impl Ending<'_, '_> {
    fn send(&mut self, agent: Entity, message: Incoming) {
        self.commands.spawn((message, ForAgent(agent)));
    }

    /// Stops the turn as it was stopped when recorded.
    fn stop(&mut self, agent: Entity, cause: &StopCause) {
        self.commands.trigger(match cause {
            StopCause::Plugin { by, why } => StopTurn::plugin(agent, by, why),
            _ => StopTurn::new(agent),
        });
    }

    /// Ends the run as a failure, once: nothing of its turn goes on.
    fn fail(&mut self, replay: &mut Replay, agent: Entity, why: String) {
        if !mem::replace(&mut replay.over, true) {
            self.notices.write(Notice::error(agent, why));
            let stop = StopTurn::plugin_alone(agent, NAME, "the replay ended");
            self.commands.trigger(stop);
            let failed = ExitReason::Failed(FailCode::FAILURE);
            self.commands.trigger(Exit(failed));
        }
    }
}

#[cfg(test)]
mod tests;
