//! Send to background: `/background` lets the agent go on while its tool
//! calls still run, and `/background list` names those that do. `/wait`
//! leaves the agent alone until its calls are done. Both need nothing of
//! their own to follow a call: the kernel answers an unfinished call with a
//! receipt when a message steers the turn, and sends its result later.

use rig_harness::prelude::*;

const NAME: &str = "background";
const GO_ON: &str = "The user sent the calls that are not finished to the background. Go on \
    without them.";

/// Adds `/background` and `/wait`.
#[derive(Default)]
pub struct SendToBackgroundPlugin;

impl Plugin for SendToBackgroundPlugin {
    fn build(&self, app: &mut App) {
        app.add_command(
            NAME,
            "Go on while tool calls still run: /background [list]",
            background,
        )
        .add_command(
            "wait",
            "Leave the agent alone until its calls are done",
            wait,
        );
    }
}

fn background(
    In(args): In<CommandArgs>,
    // A call in the background is no longer one its turn waits for.
    unfinished: Query<&ForAgent, (ToolCalls, With<CallOf>, Without<Outcome>, Without<Detached>)>,
    detached: Query<(&Detached, &ToolRequest, Option<&Started>), Without<Outcome>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let agent = args.agent;
    match args.args.as_str() {
        "" if unfinished.iter().any(|of| of.0 == agent) => {
            let go_on = Deliver::new(agent, GO_ON, DeliveryMode::Steer);
            commands.trigger(go_on.with_author(Author::plugin(NAME)));
        }
        "" => {
            let none = "No call is running that is not in the background already.";
            notices.write(Notice::info(agent, none));
        }
        "list" => {
            let own = detached.iter().filter(|(of, ..)| of.agent() == agent);
            let lines: Vec<_> = own.map(|(_, call, started)| line(call, started)).collect();
            let text = match lines.is_empty() {
                true => "No call is in the background.".to_owned(),
                false => format!("In the background:\n{}", lines.join("\n")),
            };
            notices.write(Notice::info(agent, text));
        }
        other => {
            let why = format!("/background takes list or nothing, not `{other}`.");
            notices.write(Notice::error(agent, why));
        }
    }
}

/// A call and how long it has run, such as `shell {"command":"make"}: 12 s`.
fn line(ToolRequest { call }: &ToolRequest, started: Option<&Started>) -> String {
    let ran = match started {
        Some(started) => {
            let ran = started.at.elapsed().unwrap_or_default();
            format!("{} s", ran.as_secs())
        }
        None => "not started".to_owned(),
    };
    let tool = &call.function;
    format!("{} {}: {ran}", tool.name.as_str(), tool.raw_arguments())
}

fn wait(
    In(args): In<NoArgs>,
    unfinished: Query<
        (Entity, &ForAgent),
        (ToolCalls, With<CallOf>, Without<Outcome>, Without<Detached>),
    >,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let calls = unfinished.iter().filter(|(_, of)| of.0 == args.agent);
    let mut waited = 0;
    for (call, _) in calls {
        commands.entity(call).insert(Foreground);
        waited += 1;
    }
    let text = match waited {
        0 => "No call is running to wait for.".to_owned(),
        _ => format!("The agent waits until its calls are done ({waited})."),
    };
    notices.write(Notice::info(args.agent, text));
}

#[cfg(test)]
mod tests;
