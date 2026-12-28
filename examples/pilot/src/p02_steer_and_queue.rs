//! Steer and queue: a message sent while the agent works joins the running
//! turn, which the kernel does, or waits for a turn of its own. What waits
//! is a list saved with the agent: queued messages, sent one by one as turns
//! are answered, and steering ones a turn ended without sending, which go at
//! the start of the user's next message. `/pending` shows and changes it.

use rig_ecs::session_log::Reset;
use rig_harness::prelude::*;
use serde::{Deserialize, Serialize};

/// The user's messages that wait outside the running turn, in the order they
/// will be sent: steering ones that were not sent in time, then queued ones.
#[derive(Component, Reflect, Serialize, Deserialize, Clone, Default)]
#[reflect(
    opaque,
    Component,
    Saved(Reset),
    Default,
    Clone,
    Serialize,
    Deserialize
)]
#[serde(transparent)]
struct Pending(Vec<Incoming>);

/// On a queued message whose turn it is.
#[derive(Component)]
struct Next;

/// Keeps what the user sends while the agent works.
#[derive(Default)]
pub struct SteerAndQueuePlugin;

impl Plugin for SteerAndQueuePlugin {
    fn build(&self, app: &mut App) {
        let help = "What waits to be sent: /pending, /pending drop N, /pending steer N";
        app.register_required_components::<Agent, Pending>()
            .add_command("pending", help, pending)
            // After the gates, so that what one of them refuses is not kept.
            .add_systems(
                AgentPass,
                (keep_unsent, keep_queued, send_kept)
                    .chain()
                    .in_set(GateSystems::After),
            )
            .add_observer(send_next);
    }
}

fn kept() -> (Decider, Outcome) {
    (Decider::plugin("steer-and-queue"), Outcome::custom("kept"))
}

/// Keeps the steering messages a turn ended without sending, rather than
/// have them back in the input.
fn keep_unsent(
    mut unsent: Query<(&Effect, &Incoming, &ForAgent, &mut Decision), With<Unsent>>,
    mut agents: Query<&mut Pending, Without<ActiveTurn>>,
) {
    let unsent = unsent.iter_mut();
    let mut unsent: Vec<_> = unsent.filter(|it| is_users(it.1)).collect();
    unsent.sort_unstable_by_key(|it| it.0.id());
    for (_, message, &ForAgent(agent), mut decision) in unsent {
        let (by, outcome) = kept();
        if let Ok(mut pending) = agents.get_mut(agent)
            && decision.decide(by, outcome)
        {
            pending.steer(message.clone());
        }
    }
}

/// Keeps what the user queues while the agent works, or while others queue.
fn keep_queued(
    mut messages: Query<
        (&Effect, &Incoming, &ForAgent, &mut Decision, Has<Next>),
        (ReadyToStart, IncomingMessages),
    >,
    mut agents: Query<(&mut Pending, Has<ActiveTurn>)>,
    mut commands: Commands,
) {
    let messages = messages.iter_mut();
    let mut messages: Vec<_> = messages
        .filter(|it| is_users(it.1) && it.1.mode == DeliveryMode::Queue)
        .collect();
    messages.sort_unstable_by_key(|it| it.0.id());
    for (_, message, &ForAgent(agent), mut decision, next) in messages {
        let Ok((mut pending, busy)) = agents.get_mut(agent) else {
            continue;
        };
        if !busy && (next || pending.next().is_none()) {
            continue;
        }
        let (by, outcome) = kept();
        if !decision.decide(by, outcome) {
            continue;
        }
        // One whose turn it was already is still the first.
        let first = pending.next().filter(|_| next);
        let at = first.unwrap_or(pending.0.len());
        pending.0.insert(at, message.clone());
        if !busy {
            pending.send_next(agent, &mut commands);
        }
    }
}

/// Puts the steering messages kept at the start of the user's next one.
fn send_kept(
    mut messages: Query<
        (&Effect, &mut Incoming, &ForAgent, &Decision),
        (ReadyToStart, IncomingMessages),
    >,
    mut agents: Query<&mut Pending>,
) {
    let messages = messages.iter_mut();
    let mut messages: Vec<_> = messages
        .filter(|it| is_users(&it.1) && !it.3.is_decided())
        .collect();
    messages.sort_unstable_by_key(|it| it.0.id());
    for (_, mut message, &ForAgent(agent), _) in messages {
        let Ok(mut pending) = agents.get_mut(agent) else {
            continue;
        };
        let steers = |it: &mut Incoming| it.mode == DeliveryMode::Steer;
        let kept = pending.0.extract_if(.., steers);
        let kept: Vec<_> = kept.flat_map(|message| message.parts).collect();
        if !kept.is_empty() {
            message.parts.splice(0..0, kept).for_each(drop);
        }
    }
}

/// Sends the first queued message once a turn was answered.
fn send_next(
    ended: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent)>,
    mut agents: Query<&mut Pending>,
    mut commands: Commands,
) {
    if let Ok((TurnOutcome::Answered(_), &ForAgent(agent))) = turns.get(ended.entity)
        && let Ok(mut pending) = agents.get_mut(agent)
    {
        pending.send_next(agent, &mut commands);
    }
}

impl Pending {
    /// Where the first queued message is.
    fn next(&self) -> Option<usize> {
        let mut messages = self.0.iter();
        messages.position(|message| message.mode == DeliveryMode::Queue)
    }

    /// Keeps a steering message, before what is queued.
    fn steer(&mut self, message: Incoming) {
        let at = self.next().unwrap_or(self.0.len());
        self.0.insert(at, message);
    }

    fn send_next(&mut self, agent: Entity, commands: &mut Commands) {
        if let Some(at) = self.next() {
            commands.spawn((self.0.remove(at), Next, ForAgent(agent)));
        }
    }
}

/// Whether the user typed it, as text for the agent.
fn is_users(message: &Incoming) -> bool {
    message.author.kind == AuthorKind::User && message.command().is_none()
}

/// `/pending`, `/pending drop <n>` and `/pending steer <n>`.
fn pending(
    In(args): In<CommandArgs>,
    mut agents: Query<(&mut Pending, Has<ActiveTurn>)>,
    // On their way, or taken by the agent and not sent to its model yet.
    mut inbox: Query<
        (Entity, &Effect, &Incoming, &ForAgent, &mut Decision),
        (Without<Outcome>, Without<Settled>, Without<SupersededBy>),
    >,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let agent = args.agent;
    let Ok((mut pending, busy)) = agents.get_mut(agent) else {
        return;
    };
    let mine = inbox.iter().filter(|it| it.3.0 == agent);
    let mut sent: Vec<_> = mine
        .filter(|it| !it.4.is_decided())
        .map(|it| (it.1.id(), it.0))
        .collect();
    sent.sort_unstable();

    let mut words = args.args.split_whitespace();
    let (action, number) = (words.next(), words.next());
    let Some(action) = action else {
        let messages = sent
            .iter()
            .filter_map(|(_, it)| Some(inbox.get(*it).ok()?.2));
        let lines = (1..).zip(messages.chain(&pending.0));
        let lines: Vec<_> = lines.map(|(at, it)| line(at, it)).collect();
        let list = match lines.is_empty() {
            true => "Nothing waits to be sent.".to_owned(),
            false => lines.join("\n"),
        };
        notices.write(Notice::info(agent, list));
        return;
    };
    let number = number.and_then(|it| it.parse::<usize>().ok());
    let at = number.and_then(|it| it.checked_sub(1));
    let Some(at) = at.filter(|at| *at < sent.len() + pending.0.len()) else {
        let why = "/pending needs the number of a message it lists";
        notices.write(Notice::error(agent, why));
        return;
    };
    let in_inbox = sent.get(at).map(|(_, message)| *message);
    let kept_at = at.saturating_sub(sent.len());
    match (action, in_inbox) {
        ("drop", Some(message)) => {
            if let Ok((.., mut decision)) = inbox.get_mut(message) {
                let by = Decider::plugin("steer-and-queue");
                decision.decide(by, Outcome::custom("dropped"));
            }
        }
        ("drop", None) => {
            pending.0.remove(kept_at);
        }
        // It goes with the next request as it is.
        ("steer", Some(_)) => {}
        ("steer", None) => {
            let mut message = pending.0.remove(kept_at);
            message.mode = DeliveryMode::Steer;
            if busy {
                commands.spawn((message, ForAgent(agent)));
            } else {
                pending.steer(message);
            }
        }
        _ => {
            let why = "/pending takes `drop N` or `steer N`";
            notices.write(Notice::error(agent, why));
        }
    }
}

/// A message in the list.
fn line(at: usize, message: &Incoming) -> String {
    let kind = match message.mode {
        DeliveryMode::Steer => "steering",
        DeliveryMode::AfterCalls => "after its calls",
        DeliveryMode::Queue => "queued",
        DeliveryMode::Inform => "a note",
    };
    let from = match message.author.kind {
        AuthorKind::User => String::new(),
        _ => format!(" from {}", message.author.label()),
    };
    format!("{at}. ({kind}{from}) {}", message.joined_text())
}

#[cfg(test)]
mod tests;
