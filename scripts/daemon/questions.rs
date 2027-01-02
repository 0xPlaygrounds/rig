//! A session plugin for the local and paired window tests.
use rig_harness::ask::{Answer, Ask};
use rig_harness::prelude::*;

#[derive(Default)]
pub struct Questions;

impl Plugin for Questions {
    fn build(&self, app: &mut App) {
        app.add_command("fruit", "Pick a fruit", ask)
            .add_command("held-fruit", "Ask while holding an effect", held)
            .add_command("picked", "What was chosen", picked)
            .init_resource::<Choice>()
            .add_systems(Update, save);
    }
}

#[derive(Resource, Default)]
struct Choice(String);

#[derive(Component)]
struct Fruit;

fn ask(In(args): In<NoArgs>, mut commands: Commands) {
    let ask = Ask::new("Which fruit?")
        .body("For the pie")
        .choice("a", "Apple")
        .choice("p", "Pear")
        .free_text();
    commands.spawn((ask, Fruit, ForAgent(args.agent)));
}

fn held(In(args): In<NoArgs>, mut commands: Commands) {
    let held = commands.spawn_empty().id();
    commands.spawn((Ask::yes_no("Allow?"), ForAgent(args.agent), HoldOf(held)));
}

fn save(questions: Query<&Outcome, (With<Fruit>, Added<Outcome>)>, mut choice: ResMut<Choice>) {
    for question in &questions {
        if let Some(answer) = Answer::of(question) {
            choice.0 = format!(
                "{}: {}",
                answer.choices.join(","),
                answer.text.unwrap_or_default()
            );
        }
    }
}

fn picked(In(args): In<NoArgs>, choice: Res<Choice>, mut notes: MessageWriter<Notice>) {
    notes.write(Notice::info(args.agent, choice.0.clone()));
}
