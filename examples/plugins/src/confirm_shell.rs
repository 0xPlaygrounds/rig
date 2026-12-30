//! Asks before a risky command. A `shell` call whose command holds a text of
//! [`RISKY`] is held at Gate by a question that any front answers: run it
//! once, always in this session, or not, with a typed reason the model reads.
//! With nobody to answer, it is refused at once. What the user always allows
//! is saved with the session.

use rig_harness::prelude::*;

/// A command that holds one of these is asked about.
pub const RISKY: [&str; 3] = ["rm -r", "git push --force", "git reset --hard"];

/// The tool whose calls are checked.
const TOOL: &str = "shell";

const ONCE: &str = "once";
const ALWAYS: &str = "always";
const DENY: &str = "deny";

/// The texts of [`RISKY`] the user always allows, saved with the
/// session.
#[derive(Resource, Reflect, Clone, Debug, Default)]
#[reflect(Resource, Saved, Default)]
pub struct AlwaysAllowed(pub Vec<String>);

/// On a question: the risky text its command holds.
#[derive(Component)]
struct Risk(&'static str);

/// On a call the user allowed: the gate lets it run.
#[derive(Component)]
struct Allowed;

/// Asks before a `shell` call that holds a text of [`RISKY`] runs.
#[derive(Default)]
pub struct ConfirmShellPlugin;

impl Plugin for ConfirmShellPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AlwaysAllowed>()
            .add_systems(AgentPass, (answered, ask).chain().in_set(Stage::Gate));
    }
}

/// Holds each risky call about to run with a question, or refuses it when
/// nobody can answer one.
fn ask(
    mut calls: Query<
        (Entity, &ToolRequest, &ForAgent, &mut Decision),
        (ReadyToStart, ToolCalls, Without<Allowed>),
    >,
    always: Res<AlwaysAllowed>,
    answerers: Answerers,
    mut commands: Commands,
) {
    for (call, request, &ForAgent(agent), mut decision) in &mut calls {
        let function = &request.call.function;
        // A gate before this one decided it already: nothing to ask.
        if function.name.as_str() != TOOL || decision.is_decided() {
            continue;
        }
        let command = function.arguments.get("command");
        let command = command.and_then(|it| it.as_str()).unwrap_or_default();
        let allowed = |risk: &str| always.0.iter().any(|it| it == risk);
        let mut risks = RISKY.into_iter().filter(|risk| command.contains(risk));
        let Some(risk) = risks.find(|risk| !allowed(risk)) else {
            continue;
        };
        if !answerers.can_answer(Some(agent)) {
            let why = format!("`{command}` needs the user's yes, and nobody can answer");
            decision.decide(Decider::plugin("confirm-shell"), Resolution::refused(why));
            continue;
        }
        let question = Ask::new(format!("Run `{command}`?"))
            .body(format!("It holds `{risk}`. Type why not to refuse it."))
            .choice(DENY, "No")
            .choice(ONCE, "Yes")
            .choice(ALWAYS, "Yes, and always in this session")
            .free_text();
        commands.spawn((question, Risk(risk), ForAgent(agent), HoldOf(call)));
    }
}

/// Carries out each answer and lets go of the call.
fn answered(
    questions: Query<(Entity, &Outcome, &HoldOf, &Risk), (With<Ask>, Added<Outcome>)>,
    mut calls: Query<&mut Decision, ToolCalls>,
    mut always: ResMut<AlwaysAllowed>,
    mut commands: Commands,
) {
    for (question, outcome, &HoldOf(call), &Risk(risk)) in &questions {
        let answer = Answer::of(outcome).unwrap_or_default();
        if answer.is(ALWAYS) {
            always.0.push(risk.to_owned());
        }
        if answer.is(ALWAYS) || answer.is(ONCE) {
            commands.entity(call).insert(Allowed);
        } else if let Ok(mut decision) = calls.get_mut(call) {
            let why = answer.text.unwrap_or_else(|| "no reason given".to_owned());
            let refused = Resolution::refused(format!("The user refused it: {why}"));
            decision.decide(Decider::plugin("confirm-shell"), refused);
        }
        commands.entity(question).remove::<HoldOf>();
    }
}

#[cfg(test)]
mod tests;
