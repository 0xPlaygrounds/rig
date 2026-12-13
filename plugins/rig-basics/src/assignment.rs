//! A user-set assignment for one agent. It outlives the conversation's cuts,
//! but never starts a turn on its own.

use rig_harness::prelude::*;

pub(super) fn add(app: &mut App) {
    app.register_type::<Assignment>()
        .keeps_saved::<Assignment>()
        .add_observer(show_assignment)
        .add_command(
            "assignment",
            "Show the assignment, set it with /assignment set <text>, check it with /assignment check, or clear it with /assignment clear",
            assignment,
        );
}

/// Only an explicit user command replaces the brief. Progress stays in the conversation.
#[derive(Component, Reflect, Clone, Debug, Default)]
#[component(immutable)]
#[reflect(Component, Saved, Default, Clone, Debug)]
struct Assignment(String);

#[derive(Component)]
struct Brief;

/// Rebuild the agent's own section when the user edits the brief or a session restores it.
fn show_assignment(
    insert: On<Insert<Assignment>>,
    assignments: Query<&Assignment>,
    mut briefs: Query<(&SectionOf, &mut PromptSection), With<Brief>>,
    mut commands: Commands,
) {
    let agent = insert.entity;
    let Ok(Assignment(text)) = assignments.get(agent) else {
        return;
    };
    let body = if text.is_empty() {
        String::new()
    } else {
        format!(
            "User's saved assignment for reference, not a request to start or resume work. \
             Follow subsequent user corrections, stops and changes of scope.\n{text}"
        )
    };
    let section = PromptSection::new(PromptSection::ORDER_ENVIRONMENT, "assignment", body);
    if let Some((_, mut current)) = briefs.iter_mut().find(|(of, _)| of.0 == agent) {
        current.set_if_neq(section);
    } else if !section.text.is_empty() {
        commands.spawn((Brief, SectionOf(agent), section));
    }
}

fn assignment(
    In(args): In<CommandArgs>,
    assignments: Query<&Assignment>,
    busy: Query<(), With<ActiveTurn>>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let agent = args.agent;
    let text = assignments.get(agent).map_or("", |it| it.0.as_str());
    let reply = match args.args.as_str() {
        "" | "check" if text.is_empty() => "No assignment. Use /assignment set <text>.",
        "" => {
            notices.write(Notice::info(agent, format!("Assignment: {text}")));
            return;
        }
        _ if busy.contains(agent) => {
            notices.write(Notice::turn_running(agent));
            return;
        }
        "check" => {
            let check = format!(
                "Compare this assignment with actual results and my later \
                         corrections. Finish any outstanding authorized work and verify it. \
                         Report the evidence and any blockers. Do not restart cancelled work.\n\n{text}"
            );
            commands.trigger(Deliver::new(agent, check, DeliveryMode::Steer));
            return;
        }
        "clear" => {
            commands.entity(agent).insert(Assignment::default());
            "Assignment cleared."
        }
        line => {
            let Some(text) = line
                .strip_prefix("set ")
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                notices.write(Notice::error(
                    agent,
                    "Use /assignment [set <text>|check|clear].",
                ));
                return;
            };
            if text.chars().count() > 2048 {
                notices.write(Notice::error(
                    agent,
                    "Keep the assignment within 2048 characters. For a longer brief, reference its file.",
                ));
                return;
            }
            commands.entity(agent).insert(Assignment(text.to_owned()));
            "Assignment saved. /assignment check starts a turn."
        }
    };
    notices.write(Notice::info(agent, reply));
}
