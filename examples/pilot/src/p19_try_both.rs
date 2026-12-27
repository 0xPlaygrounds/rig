//! Try both: `/both <model> <prompt>` answers a prompt twice from the same
//! conversation, with the agent's own model and with another, and the user
//! picks. Each attempt is a child of the agent with a copy of its
//! conversation and tools that only read. The agent itself stays idle and
//! its conversation as it was until the chosen attempt's messages are added;
//! what is sent to it meanwhile waits.

use bevy_ecs::system::SystemParam;
use rig_ecs::StartupSystems;
use rig_ecs::turn::BackgroundWork;
use rig_harness::prelude::*;

const NAME: &str = "both";
/// The choice of the own model's answer.
const OWN: &str = "own";

/// On an agent two attempts work for.
#[derive(Component)]
struct Both {
    prompt: String,
    /// The first message id an attempt adds to its copy.
    since: MessageId,
    own: Try,
    other: Try,
}

/// One attempt, and how it ended: its answer or why it has none.
struct Try {
    agent: Entity,
    model: String,
    said: Option<Result<String, String>>,
}

/// On an attempt, and saved, so that a restart finds those it left behind.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Saved, Default, Clone, Debug)]
struct Attempt;

/// On the question which answer is better.
#[derive(Component)]
struct Choosing;

/// On the hold of a message sent to this agent before the choice.
#[derive(Component)]
struct Early(Entity);

/// Adds `/both`.
#[derive(Default)]
pub struct TryBothPlugin;

impl Plugin for TryBothPlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<Attempt>()
            .add_command(
                NAME,
                "Answer with two models and pick: /both <vendor/model> <prompt>",
                both,
            )
            .add_systems(Startup, clear.before(StartupSystems::Reconcile))
            .add_systems(
                AgentPass,
                (
                    keep_prompt.in_set(ReviewSystems::Edit),
                    (chosen, compare).chain().in_set(ReviewSystems::Act),
                    hold_early.in_set(Stage::Gate).after(AskSystems),
                ),
            )
            .add_observer(ended)
            .add_observer(stopped);
    }
}

fn both(
    In(args): In<CommandArgs>,
    agents: Query<(
        &Conversation,
        &ToolAccess,
        Option<&ModelChoice>,
        Has<ActiveTurn>,
        Has<Both>,
    )>,
    tools: Query<(&ToolDef, &Footprint)>,
    background: BackgroundWork,
    mut spawner: Spawner,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let agent = args.agent;
    let Ok((conversation, access, model, busy, trying)) = agents.get(agent) else {
        return;
    };
    let Some((other, prompt)) = args.args.split_once(char::is_whitespace) else {
        notices.write(Notice::error(agent, "/both takes a model and a prompt."));
        return;
    };
    if busy || trying || background.for_agent(agent) {
        notices.write(Notice::error(agent, "The agent is working; stop it first."));
        return;
    }
    let Some(ModelChoice(own)) = model else {
        notices.write(Notice::error(agent, "The agent has no model of its own."));
        return;
    };
    let reading = tools.iter().filter(|(_, touches)| touches.0.reads_only());
    let names = reading.map(|(tool, _)| tool.0.name.as_str());
    let names = names.filter(|name| access.keeps(name)).map(str::to_owned);
    let names: Vec<_> = names.collect();
    let prompt = prompt.trim();
    let mut start = |name: &str, model: Option<&str>| {
        let spec = AgentSpec {
            name: name.to_owned(),
            model: model.map(str::to_owned),
            tools: Some(names.clone()),
            ..AgentSpec::default()
        };
        let mut attempt = spawner.spawn(Origin::ChildOf(agent), spec)?;
        attempt.insert((Attempt, Conversation(conversation.request_view())));
        let entity = attempt.id();
        let ask = Deliver::new(entity, prompt, DeliveryMode::Steer);
        attempt.commands().trigger(ask.literal());
        Ok::<_, SpawnRefused>(Try {
            agent: entity,
            model: name.to_owned(),
            said: None,
        })
    };
    // The other first: when its model is unknown, nothing was started.
    let tries = start(other, Some(other)).and_then(|other| Ok((start(own, None)?, other)));
    match tries {
        Ok((own, other)) => {
            let both = Both {
                prompt: prompt.to_owned(),
                since: conversation.next_id(),
                own,
                other,
            };
            commands.entity(agent).insert(both);
        }
        Err(why) => {
            notices.write(Notice::error(agent, why.to_string()));
        }
    }
}

/// Retires the attempts an app that ended left behind.
fn clear(attempts: Query<Entity, With<Attempt>>, mut commands: Commands) {
    for entity in &attempts {
        commands.trigger(Retire { entity });
    }
}

/// Keeps the kernel from giving the prompt of a failed attempt back: the
/// other may have answered it.
fn keep_prompt(
    mut turns: Query<(&ForAgent, &mut TurnOutcome), Without<Holds>>,
    attempts: Query<(), With<Attempt>>,
) {
    for (&ForAgent(agent), mut outcome) in &mut turns {
        if let TurnOutcome::Failed(why) = &*outcome
            && !why.keeps_prompt()
            && attempts.contains(agent)
        {
            let kept = why.clone().keeping_prompt();
            *outcome = TurnOutcome::Failed(kept);
        }
    }
}

/// Holds what is sent to an agent before the choice, but its commands.
fn hold_early(
    messages: Query<(Entity, &ForAgent, &Decision), (ReadyToStart, IncomingMessages)>,
    trying: Query<(), With<Both>>,
    mut commands: Commands,
) {
    for (message, &ForAgent(agent), decision) in &messages {
        if trying.contains(agent) && !decision.is_decided() {
            let name = Name::new("waiting for the choice of an answer");
            commands.spawn((name, HoldOf(message), Early(agent)));
        }
    }
}

/// Notes how an attempt ended, unless a call it left running still owes it a
/// result, which starts another turn.
fn ended(
    settled: On<Add<Settled>>,
    turns: Query<(&ForAgent, &TurnOutcome)>,
    background: BackgroundWork,
    mut trying: Query<&mut Both>,
) {
    let Ok((&ForAgent(attempt), outcome)) = turns.get(settled.entity) else {
        return;
    };
    let said = match outcome {
        TurnOutcome::Answered(_) if background.awaiting(attempt) => return,
        TurnOutcome::Answered(message::Message::Assistant(reply)) => Ok(reply.text()),
        TurnOutcome::Answered(_) => Ok(String::new()),
        TurnOutcome::Failed(why) => Err(why.to_string()),
        TurnOutcome::Stopped(stop) => Err(stop.cause().to_string()),
    };
    for both in &mut trying {
        let Both { own, other, .. } = both.into_inner();
        if let Some(it) = [own, other].into_iter().find(|it| it.agent == attempt) {
            it.said = Some(said);
            return;
        }
    }
}

/// Ends a comparison.
#[derive(SystemParam)]
struct End<'w, 's> {
    conversations: Query<'w, 's, &'static mut Conversation>,
    early: Query<'w, 's, (Entity, &'static HoldOf, &'static Early)>,
    recalled: MessageWriter<'w, Recalled>,
    commands: Commands<'w, 's>,
}

impl End<'_, '_> {
    /// Adds what the attempt `winner` made to the conversation of `agent`,
    /// and lets go what was sent meanwhile.
    fn keep(&mut self, agent: Entity, both: &Both, winner: &Try) {
        let made: Vec<Entry> = match self.conversations.get(winner.agent) {
            Ok(copy) => (0..copy.messages().len())
                .filter_map(|at| copy.entry(at))
                .filter(|entry| entry.id >= Some(both.since))
                .collect(),
            Err(_) => Vec::new(),
        };
        if let Ok(mut conversation) = self.conversations.get_mut(agent) {
            // Not pushed: the copy has the note on a stopped request already.
            let end = conversation.messages().len();
            conversation.splice(end.., made, Author::plugin(NAME));
        }
        for (hold, _, _) in self.early.iter().filter(|(.., it)| it.0 == agent) {
            self.commands.entity(hold).despawn();
        }
        self.close(agent, both);
    }

    /// Gives the prompt back, and with it what was sent meanwhile, as the
    /// kernel does for a turn that failed.
    fn give_back(&mut self, agent: Entity, both: &Both) {
        self.recalled.write(Recalled {
            agent,
            text: both.prompt.clone(),
            why: None,
        });
        for (hold, &HoldOf(message), _) in self.early.iter().filter(|(.., it)| it.0 == agent) {
            self.commands.entity(message).insert(Unsent { ended: None });
            self.commands.entity(hold).despawn();
        }
        self.close(agent, both);
    }

    fn close(&mut self, agent: Entity, both: &Both) {
        self.commands.entity(agent).remove::<Both>();
        for entity in [both.own.agent, both.other.agent] {
            self.commands.trigger(Retire { entity });
        }
    }
}

/// Once both attempts ended, asks which is better; one alone counts without
/// a question.
fn compare(
    trying: Query<(Entity, &Both), Changed<Both>>,
    answerers: Answerers,
    mut notices: MessageWriter<Notice>,
    mut end: End,
) {
    for (agent, both) in &trying {
        let (own, other) = (&both.own, &both.other);
        let (Some(own_said), Some(other_said)) = (&own.said, &other.said) else {
            continue;
        };
        let failed = |it: &Try, why: &str| format!("{} failed: {why}", it.model);
        match (own_said, other_said) {
            (Ok(_), Ok(_)) if !answerers.can_answer(Some(agent)) => {
                let text = format!("Nobody can pick, so {}'s answer counts.", own.model);
                notices.write(Notice::warn(agent, text));
                end.keep(agent, both, own);
            }
            (Ok(first), Ok(second)) => {
                let body = format!("{}:\n{first}\n\n{}:\n{second}", own.model, other.model);
                let ask = Ask::new("Which answer is better?")
                    .body(body)
                    .choice(OWN, own.model.as_str())
                    .choice("other", other.model.as_str());
                // A request of the agent, so that a stop takes it back.
                let of = (ForAgent(agent), RequestOf(agent));
                end.commands.spawn((ask, of, Choosing));
            }
            (Ok(_), Err(why)) => {
                notices.write(Notice::warn(agent, failed(other, why)));
                end.keep(agent, both, own);
            }
            (Err(why), Ok(_)) => {
                notices.write(Notice::warn(agent, failed(own, why)));
                end.keep(agent, both, other);
            }
            (Err(first), Err(second)) => {
                let text = format!("{}\n{}", failed(own, first), failed(other, second));
                notices.write(Notice::error(agent, text));
                end.give_back(agent, both);
            }
        }
    }
}

/// Goes on from the answer picked; closing the question picks the own one.
fn chosen(
    answers: Query<(&Outcome, &ForAgent), (With<Choosing>, Added<Outcome>)>,
    trying: Query<&Both>,
    mut end: End,
) {
    for (outcome, &ForAgent(agent)) in &answers {
        if let Ok(both) = trying.get(agent) {
            let other = Answer::of(outcome).is_some_and(|answer| !answer.is(OWN));
            let winner = if other { &both.other } else { &both.own };
            end.keep(agent, both, winner);
        }
    }
}

/// The user's stop reaches the attempts by itself, as children.
fn stopped(stop: On<StopReached>, trying: Query<&Both>, mut end: End) {
    let agent = stop.event_target();
    if let Ok(both) = trying.get(agent) {
        end.give_back(agent, both);
    }
}

#[cfg(test)]
mod tests;
