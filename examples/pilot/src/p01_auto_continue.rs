//! Auto-continue: a reply the output limit cut off is no reply yet. The model
//! is asked to go on, at most three times, and its pieces become one reply,
//! whose tool calls then run. A call cut in its middle is asked for again.

use rig_harness::prelude::*;
use rig_harness::rig_core::completion::{CompletionResponse, FinishReason, Message};
use rig_harness::rig_core::conversation::pairing::close_pending_with;
use rig_harness::rig_core::effect::Answered;

/// Who the plugin writes as.
const NAME: &str = "auto-continue";
/// How often one reply is continued.
const LIMIT: u32 = 3;
/// The shortest text at a seam that counts as said twice.
const REPEATED: usize = 4;

/// On a model call that continues a reply.
#[derive(Component)]
struct Carried {
    /// The pieces so far, without a call that was cut.
    reply: CompletionResponse,
    /// How often it was continued, this call included.
    times: u32,
    /// The tool whose call was cut in the last piece.
    cut: Option<String>,
}

/// On a model call whose reply was put together.
#[derive(Component)]
struct Whole;

/// Has the model finish a reply that reached the output limit.
#[derive(Default)]
pub struct AutoContinuePlugin;

impl Plugin for AutoContinuePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            AgentPass,
            (
                go_on.in_set(ReviewSystems::Edit),
                ask_for_the_rest.in_set(PrepareSystems::Edit),
            ),
        )
        .add_observer(follow_successor::<Carried>)
        .add_observer(tell_what_never_ran);
    }
}

/// Continues a reply that was cut, and puts the pieces of one that ended, or
/// that cannot go on, in its place.
fn go_on(
    mut calls: Query<
        (
            Entity,
            &mut Outcome,
            Option<&Carried>,
            Option<&RetryVerdict>,
            &ForAgent,
        ),
        (
            With<TurnCall>,
            ReadyToSettle,
            Without<Whole>,
            Without<SupersededBy>,
        ),
    >,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    for (call, mut outcome, carried, verdict, &ForAgent(agent)) in &mut calls {
        // The kernel sends it again, and `Carried` follows.
        if matches!(verdict, Some(RetryVerdict(Verdict::Retry(_)))) {
            continue;
        }
        let piece = outcome.completion();
        let ended = piece.is_some_and(|it| it.finish_reason() != Some(FinishReason::Length));
        if ended && carried.is_none() {
            continue;
        }
        let cut = match piece {
            Some(piece) => piece.cut_off_calls().last().map(tool_name),
            None => carried.and_then(|carried| carried.cut.clone()),
        };
        let so_far = carried.map(|carried| &carried.reply);
        let Some(reply) = join(so_far, piece) else {
            continue;
        };
        let times = carried.map_or(0, |carried| carried.times);
        if piece.is_some() && !ended && times < LIMIT {
            let times = times + 1;
            let carried = Carried { reply, times, cut };
            commands.entity(call).insert(carried);
            commands.queue(resend(call));
            continue;
        }
        if !ended {
            let text = "The reply is not complete: the output limit cut it off.";
            notices.write(Notice::warn(agent, text));
            if let Some(tool) = cut {
                let text = format!("The call to `{tool}` was cut off and did not run.");
                tell(&mut commands, agent, text);
            }
        }
        *outcome = Outcome(Ok(Answered::Completion(reply.into())));
        commands.entity(call).insert(Whole);
    }
}

fn tool_name(call: &ToolCall) -> String {
    call.function.name.as_str().to_owned()
}

/// The reply `so_far` with `piece` after it, without the calls cut in it:
/// what is neither text nor a call, then the text, then the calls.
fn join(
    so_far: Option<&CompletionResponse>,
    piece: Option<&CompletionResponse>,
) -> Option<CompletionResponse> {
    let mut reply = piece.or(so_far)?.clone();
    let (mut parts, mut text, mut calls) = (Vec::new(), String::new(), Vec::new());
    for piece in so_far.into_iter().chain(piece) {
        for part in &piece.choice {
            match part {
                AssistantContent::Text(_) => {}
                AssistantContent::ToolCall(call) => {
                    if piece.cut_off_calls().all(|cut| cut.id != call.id) {
                        calls.push(part.clone());
                    }
                }
                _ => parts.push(part.clone()),
            }
        }
        let more = piece.text();
        let (_, new) = more.split_at(repeated(&text, &more));
        text.push_str(new);
    }
    if !text.is_empty() {
        parts.push(AssistantContent::text(text));
    }
    parts.append(&mut calls);
    reply.choice = parts;
    Some(reply)
}

/// How many bytes at the start of `more` repeat the end of `text`.
fn repeated(text: &str, more: &str) -> usize {
    let ends = more.char_indices().map(|(at, c)| at + c.len_utf8());
    let same = ends
        .skip(REPEATED - 1)
        .filter(|&end| text.ends_with(more.split_at(end).0));
    same.last().unwrap_or(0)
}

/// Puts the pieces so far and the request to go on at the end of a request
/// that continues a reply, and what the user saw at the start of what
/// streams, so a stop keeps it.
fn ask_for_the_rest(
    mut calls: Query<(&mut ModelRequest, &mut Partial, &Carried), Added<Admitted>>,
) {
    for (mut request, mut partial, Carried { reply, cut, .. }) in &mut calls {
        partial.text = reply.text();
        partial.reasoning = reply.reasoning();
        partial.calls = reply.tool_calls().cloned().map(PartialCall::from).collect();
        let Some(history) = &mut request.history else {
            continue;
        };
        let mut text = "Your reply was cut off at the output limit. Go on exactly where it \
                        stopped, and repeat nothing."
            .to_owned();
        if let Some(tool) = cut {
            text += &format!(" Your call to `{tool}` was cut off and did not run: make it again.");
        }
        let waiting = "not run yet: it runs once your reply is complete";
        let mut waiting = Some(close_pending_with(reply.tool_calls(), waiting));
        waiting.take_if(|_| reply.tool_calls().next().is_none());
        let more = reply.message().into_iter().chain(waiting);
        for message in more.chain([Message::user(text)]) {
            history.push(Entry::from(message).by(Author::plugin(NAME)));
        }
    }
}

/// A stop keeps the text and calls of the pieces, but a model reads only the
/// text of a reply that was stopped: it is told of the calls.
fn tell_what_never_ran(
    settled: On<Add<Settled>>,
    calls: Query<(&Carried, &CallOf, &ForAgent), Without<SupersededBy>>,
    turns: Query<&TurnOutcome>,
    mut commands: Commands,
) {
    let Ok((Carried { reply, cut, .. }, &CallOf(turn), &ForAgent(agent))) =
        calls.get(settled.entity)
    else {
        return;
    };
    if !matches!(turns.get(turn), Ok(TurnOutcome::Stopped(_))) {
        return;
    }
    let whole = reply.tool_calls().map(|call| {
        let arguments = call.function.arguments_json();
        format!("{} {arguments}", tool_name(call))
    });
    let unrun: Vec<_> = whole.chain(cut.clone()).collect();
    if !unrun.is_empty() {
        let text = format!(
            "These calls of the stopped reply did not run:\n{}",
            unrun.join("\n")
        );
        tell(&mut commands, agent, text);
    }
}

/// Tells the model something with its next request.
fn tell(commands: &mut Commands, agent: Entity, text: String) {
    let note = Deliver::new(agent, text, DeliveryMode::Inform);
    commands.trigger(note.with_author(Author::plugin(NAME)));
}

#[cfg(test)]
mod tests;
