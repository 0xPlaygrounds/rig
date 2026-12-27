//! Crash resume: after a crash in the middle of a turn, the next start shows
//! what the turn had done and asks whether to go on with it, discard it or
//! leave it. The calls the crash cut short are answered at once, never run
//! again, so all that waits for the user is the turn's next model request.

use rig_harness::prelude::*;

/// Who the plugin acts as.
const NAME: &str = "crash-resume";
/// The kind of the aside that keeps the reply that streams, for a restart.
const PARTIAL: &str = "crash-resume.partial";
/// How often that is saved.
const EVERY: Duration = Duration::from_secs(1);

const CONTINUE: &str = "continue";
const DISCARD: &str = "discard";

/// On a turn a crash cut short, until the user says what becomes of it.
#[derive(Component)]
struct Undecided;

/// On the question, which holds the turn's next request.
#[derive(Component)]
struct Question;

/// On what holds that request once the user left the question.
#[derive(Component)]
struct Left;

/// Asks what becomes of a turn that a crash cut short.
#[derive(Default)]
pub struct CrashResumePlugin;

impl Plugin for CrashResumePlugin {
    fn build(&self, app: &mut App) {
        let save = save_partial.run_if(on_timer(EVERY)).before(AgentLoop);
        app.add_systems(Update, save)
            // Before the gates, so that none asks about a call that never runs.
            .add_systems(AgentPass, answer_calls.in_set(GateSystems::FromRecord))
            .add_systems(
                AgentPass,
                (keep_turns, answered, ask).chain().in_set(Stage::Gate),
            )
            .add_observer(ask_again);
    }
}

/// Saves what the running reply streamed so far, after the last entry.
fn save_partial(
    calls: Query<(&Partial, &ForAgent), (With<TurnCall>, With<Started>, Without<Outcome>)>,
    mut agents: Query<&mut Conversation>,
) {
    for (Partial { text, .. }, &ForAgent(agent)) in &calls {
        let Ok(mut conversation) = agents.get_mut(agent) else {
            continue;
        };
        if *text == partial(&conversation).unwrap_or_default() {
            continue;
        }
        let last = conversation.entries().next_back().map(|entry| entry.id);
        let aside = Aside::new(PARTIAL, Author::plugin(NAME), text.clone().into()).after(last);
        let earlier = conversation.asides().find(|(_, it)| it.kind == PARTIAL);
        if let Some(id) = earlier.map(|(id, _)| id) {
            conversation.replace_aside(id, aside);
        } else {
            conversation.add_aside(aside);
        }
    }
}

/// The text of the reply the conversation still waits for, as last saved.
fn partial(conversation: &Conversation) -> Option<String> {
    let last = conversation.entries().next_back().map(|entry| entry.id);
    let mut asides = conversation.asides();
    let text = asides.find_map(|(_, aside)| {
        let text = aside.read::<String>(PARTIAL)?;
        (aside.after == last).then_some(text)
    });
    text.filter(|text| !text.is_empty())
}

/// Answers each call the crash left without a result.
fn answer_calls(
    mut calls: Query<
        (Option<&Interrupted>, &ForAgent, &mut Decision),
        (With<Restored>, ToolCalls, Without<Outcome>),
    >,
    helpers: Query<(), With<SpawnedBy>>,
) {
    for (interrupted, &ForAgent(agent), mut decision) in &mut calls {
        if decision.is_decided() || helpers.contains(agent) {
            continue;
        }
        let result = match interrupted {
            Some(Interrupted::Settled(result)) => result.clone(),
            Some(Interrupted::Started) => {
                let why = "The app ended while this call ran: it may or may not have completed. \
                    Check before you run it again.";
                ToolResult::failed(ToolExecutionError::cancelled(why))
            }
            None => ToolResult::skipped("The app ended first: not run."),
        };
        decision.decide(Decider::plugin(NAME), result);
    }
}

/// Keeps the kernel from stopping a turn the user has not decided about,
/// now and when the app exits.
fn keep_turns(
    turns: Query<(Entity, &TurnOf), (Or<(With<Restored>, With<Undecided>)>, Without<CarryOn>)>,
    helpers: Query<(), With<SpawnedBy>>,
    mut commands: Commands,
) {
    for (turn, &TurnOf(agent)) in &turns {
        if !helpers.contains(agent) {
            commands.entity(turn).insert((Undecided, CarryOn));
        }
    }
}

/// Holds the next request of an undecided turn with the question.
fn ask(
    requests: Query<(Entity, &CallOf, &ForAgent), (ReadyToStart, With<TurnCall>)>,
    turns: Query<Has<Restored>, With<Undecided>>,
    mut agents: Query<&mut Conversation>,
    answerers: Answerers,
    mut commands: Commands,
) {
    for (request, &CallOf(turn), &ForAgent(agent)) in &requests {
        let (Ok(restored), Ok(mut conversation)) = (turns.get(turn), agents.get_mut(agent)) else {
            continue;
        };
        if !answerers.can_answer(Some(agent)) {
            go_on(request, turn, agent, &mut conversation, &mut commands);
            // Until the kernel took the turn up, it stops one without this.
            if restored {
                commands.entity(turn).insert(CarryOn);
            }
            continue;
        }
        let question = (question(&conversation), Question);
        commands.spawn((question, ForAgent(agent), HoldOf(request)));
    }
}

fn question(conversation: &Conversation) -> Ask {
    let mut body = "The conversation shows what it had done.".to_owned();
    if let Some(text) = partial(conversation) {
        body = format!("{body} Its reply had begun:\n\n{text}");
    }
    Ask::new("The app ended in the middle of this turn. Go on with it?")
        .body(body)
        .choice(CONTINUE, "Continue")
        .choice(DISCARD, "Discard")
        .choice("leave", "Leave")
}

/// Does what the user chose. A question closed without a choice is left.
fn answered(
    questions: Query<(&Outcome, &HoldOf, &ForAgent), (With<Question>, Added<Outcome>)>,
    requests: Query<&CallOf>,
    turns: Query<&Turn>,
    mut agents: Query<&mut Conversation>,
    mut recalled: MessageWriter<Recalled>,
    mut commands: Commands,
) {
    for (outcome, &HoldOf(request), &ForAgent(agent)) in &questions {
        let Ok(&CallOf(turn)) = requests.get(request) else {
            continue;
        };
        let (Ok(state), Ok(mut conversation)) = (turns.get(turn), agents.get_mut(agent)) else {
            continue;
        };
        let answer = Answer::of(outcome).unwrap_or_default();
        if answer.is(CONTINUE) {
            go_on(request, turn, agent, &mut conversation, &mut commands);
        } else if answer.is(DISCARD) {
            let text = take_back(&mut conversation, state);
            let why = None;
            recalled.write(Recalled { agent, text, why });
            let stop = StopTurn::plugin_alone(agent, NAME, "the user discarded it");
            commands.trigger(stop);
        } else {
            let name = Name::new("left until the user decides");
            commands.spawn((name, Left, ForAgent(agent), HoldOf(request)));
        }
    }
}

/// Lets the turn go on with a request built anew, which has the reply that
/// was cut off and what the user wrote since.
fn go_on(
    request: Entity,
    turn: Entity,
    agent: Entity,
    conversation: &mut Conversation,
    commands: &mut Commands,
) {
    if let Some(text) = partial(conversation) {
        let text = vec![AssistantContent::text(text)];
        let reply = AssistantMessage::aborted(None, text, "the app ended");
        conversation.push(message::Message::Assistant(reply));
    }
    commands.entity(turn).remove::<(Undecided, CarryOn)>();
    let next = (TurnCall, Rebuilt, CallOf(turn), ForAgent(agent));
    commands.spawn(next).add_related::<SupersededBy>(&[request]);
}

/// Takes the turn out of the conversation, from the message that asked for
/// it on; what the user typed in it.
fn take_back(conversation: &mut Conversation, turn: &Turn) -> String {
    let asked = conversation.request(turn.start).map(|entry| entry.index);
    let from = asked.unwrap_or_else(|| conversation.start_of(turn.start));
    let entries = from..conversation.entries().len();
    let texts: Vec<_> = entries.filter_map(|at| typed(conversation, at)).collect();
    conversation.splice(from.., [], Author::plugin(NAME));
    texts.join("\n\n")
}

/// Asks again as the user writes. What held the request becomes the question:
/// let go of here, where messages are accepted, it would start unseen.
fn ask_again(
    accepted: On<Add<Started>>,
    messages: Query<(&Incoming, &ForAgent)>,
    left: Query<(Entity, &ForAgent), With<Left>>,
    agents: Query<&Conversation>,
    mut commands: Commands,
) {
    if let Ok((message, &ForAgent(agent))) = messages.get(accepted.entity)
        && message.author.kind == AuthorKind::User
        && let Ok(conversation) = agents.get(agent)
    {
        for (hold, _) in left.iter().filter(|(_, of)| of.0 == agent) {
            let question = (question(conversation), Question);
            commands.entity(hold).remove::<Left>().insert(question);
        }
    }
}

#[cfg(test)]
mod tests;
