//! Escalate on doubt: the agent's model may begin a reply with `UNSURE:`. Its
//! reply is then thrown away and the model `[escalate_on_doubt] model` names
//! answers in its place, and for the rest of the turn. When that one is out,
//! the doubted reply counts after all.

use rig_harness::prelude::*;
use rig_harness::rig_core::completion::{CompletionResponse, Section};
use rig_harness::rig_core::effect::Answered;

/// What a reply in doubt begins with.
const DOUBT: &str = "UNSURE:";

/// `[escalate_on_doubt]` in `settings.toml`.
#[derive(Resource, serde::Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct EscalateOnDoubt {
    /// The strong model, as `vendor/model`; without one nothing changes.
    model: Option<String>,
}

impl EscalateOnDoubt {
    fn is(&self, connection: &Connection) -> bool {
        self.model.as_ref() == Some(&connection.spec.reference())
    }
}

/// On a turn that changed over: the strong model, unless it was out.
#[derive(Component)]
struct ChangedOver(Option<Connection>);

/// On the strong model's call in place of a doubted one: the doubted reply,
/// without the word.
#[derive(Component)]
struct Doubted(CompletionResponse);

/// Has a stronger model answer when the agent's is not sure.
#[derive(Default)]
pub struct EscalateOnDoubtPlugin;

impl Plugin for EscalateOnDoubtPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<EscalateOnDoubt>("escalate_on_doubt")
            .add_systems(
                AgentPass,
                (
                    ask_for_doubt.in_set(PrepareSystems::Compose),
                    route.in_set(PrepareSystems::Edit),
                    review.in_set(ReviewSystems::Act),
                ),
            )
            .add_observer(follow_successor::<Doubted>);
    }
}

/// Tells each agent that is not on the strong model how to say it is unsure.
fn ask_for_doubt(
    mut calls: Query<(&mut ModelRequest, &ForAgent), (With<TurnCall>, Added<Admitted>)>,
    agents: Query<&Connection>,
    strong: Res<EscalateOnDoubt>,
) {
    for (mut request, &ForAgent(agent)) in &mut calls {
        if strong.model.is_none() || agents.get(agent).is_ok_and(|own| strong.is(own)) {
            continue;
        }
        if let Some(prompt) = &mut request.prompt {
            let text = format!("Begin your reply with `{DOUBT}` if you are not sure.");
            prompt.sections.push(Section::new("doubt", text));
        }
    }
}

/// Sends the calls of a turn that changed over to the strong model.
fn route(
    mut calls: Query<(&mut ModelRequest, &CallOf), (With<TurnCall>, Added<Admitted>)>,
    turns: Query<&ChangedOver>,
) {
    for (mut request, &CallOf(turn)) in &mut calls {
        if let Ok(ChangedOver(Some(strong))) = turns.get(turn) {
            request.connection = Some(strong.clone());
        }
    }
}

/// Sends a doubted request again, for the strong model, and puts the doubted
/// reply in the place of its failure.
fn review(
    mut calls: Query<
        (
            Entity,
            &mut Outcome,
            Option<&Doubted>,
            Option<&RetryVerdict>,
            Option<&SentTo>,
            (&CallOf, &ForAgent),
        ),
        (With<TurnCall>, ReadyToSettle, Without<SupersededBy>),
    >,
    changed_over: Query<(), With<ChangedOver>>,
    (strong, models): (Res<EscalateOnDoubt>, Res<Models>),
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let Some(name) = &strong.model else {
        return;
    };
    for (call, mut outcome, doubted, verdict, sent, (&CallOf(turn), &ForAgent(agent))) in &mut calls
    {
        let again = matches!(verdict, Some(RetryVerdict(Verdict::Retry(_))));
        if let (Err(why), Some(Doubted(reply)), false) = (&outcome.0, doubted, again) {
            let why = &why.message;
            let text = format!("{name} did not answer ({why}), so the doubted reply counts.");
            notices.write(Notice::error(agent, text));
            *outcome = answer(reply.clone());
            commands.entity(turn).insert(ChangedOver(None));
            continue;
        }
        let Some(reply) = outcome.completion().and_then(without_doubt) else {
            continue;
        };
        // A turn changes over once.
        if changed_over.contains(turn) {
            *outcome = answer(reply);
            continue;
        }
        if sent.is_none_or(|SentTo(own)| strong.is(own)) {
            continue;
        }
        let connection = match models.connect(name) {
            Ok(connection) => {
                let text = format!("The model is not sure, so {name} answers.");
                notices.write(Notice::info(agent, text));
                commands.entity(call).insert(Doubted(reply));
                commands.queue(resend(call));
                Some(connection)
            }
            Err(why) => {
                notices.write(Notice::error(agent, Models::cannot_use(name, why)));
                *outcome = answer(reply);
                None
            }
        };
        commands.entity(turn).insert(ChangedOver(connection));
    }
}

fn answer(reply: CompletionResponse) -> Outcome {
    Outcome(Ok(Answered::Completion(reply.into())))
}

/// `reply` without the word, if it begins with it.
fn without_doubt(reply: &CompletionResponse) -> Option<CompletionResponse> {
    let mut reply = reply.clone();
    let text = reply.choice.iter_mut().find_map(|part| match part {
        AssistantContent::Text(text) if !text.text.trim().is_empty() => Some(&mut text.text),
        _ => None,
    })?;
    *text = text
        .trim_start()
        .strip_prefix(DOUBT)?
        .trim_start()
        .to_owned();
    Some(reply)
}

#[cfg(test)]
mod tests;
