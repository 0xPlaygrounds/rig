//! Scripted answers: `--answers FILE` names a file that answers what the
//! plugins ask in a run without a person. A question no entry fits is closed,
//! and the run then ends as a failure.
//!
//! ```toml
//! [[answer]]
//! when = "rm x"     # in the question's title or body
//! answer = "yes"    # one of its choices, or a text if it takes one
//! always = true     # more than once
//! ```

use std::fs;
use std::path::Path;

use rig_harness::prelude::*;

/// Who the plugin answers as.
const NAME: &str = "scripted-answers";
/// The option that names the file.
const ANSWERS: &str = "answers";

/// The file.
#[derive(Resource, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Script {
    #[serde(default, rename = "answer")]
    entries: Vec<Entry>,
    /// Whether a question found no answer here.
    #[serde(skip)]
    failed: bool,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    when: String,
    answer: String,
    #[serde(default)]
    always: bool,
    #[serde(skip)]
    used: bool,
}

impl Script {
    fn read(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|why| why.to_string())?;
        toml::from_str(&text).map_err(|why| why.to_string())
    }
}

/// An open question or list.
struct Question<'a> {
    entity: Entity,
    agent: Option<Entity>,
    title: &'a str,
    body: &'a str,
    /// What each choice goes by.
    choices: Vec<[&'a str; 2]>,
    free_text: bool,
}

impl Question<'_> {
    fn says(&self, text: &str) -> bool {
        self.title.contains(text) || self.body.contains(text)
    }

    fn offers(&self, answer: &str) -> Option<Chosen> {
        let choice = self.choices.iter().position(|it| it.contains(&answer));
        let text = || self.free_text.then(|| Chosen::text(answer));
        choice.map(Chosen::item).or_else(text)
    }
}

/// Answers questions and lists from the file `--answers` names.
#[derive(Default)]
pub struct ScriptedAnswersPlugin;

impl Plugin for ScriptedAnswersPlugin {
    fn build(&self, app: &mut App) {
        let help = "Answer the agent's questions from this file";
        app.add_flag(Flag::new(ANSWERS, help).value("FILE"));
    }

    fn finish(&self, app: &mut App) {
        let world = app.world();
        let Some(file) = world.resource::<Invoked>().flag_value(ANSWERS) else {
            return;
        };
        let path = world.resource::<ProjectRoot>().0.join(file);
        match Script::read(&path) {
            Ok(script) => {
                // Plugins ask only when somebody answers.
                app.world_mut().spawn((Answerer::default(), ShowsPickers));
                app.insert_resource(script)
                    .add_systems(Update, answer.after(AgentLoop))
                    .add_observer(end);
            }
            Err(why) => {
                app.refuse_run(format!("--{ANSWERS} {}: {why}", path.display()));
            }
        }
    }
}

/// Answers what is open and nobody answered yet, or closes it.
fn answer(
    asks: Query<
        (Entity, &Ask, &Effect, &Decision, Option<&ForAgent>),
        (Without<Outcome>, Without<Settled>, Without<SupersededBy>),
    >,
    pickers: Query<(Entity, &Picker)>,
    mut script: ResMut<Script>,
    wake: Res<Wake>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let asks = asks
        .iter()
        .filter(|(_, _, _, decision, _)| !decision.is_decided());
    let mut asks: Vec<_> = asks.collect();
    asks.sort_unstable_by_key(|(_, _, effect, ..)| effect.id());
    let asks = asks.into_iter().map(|(entity, ask, _, _, agent)| Question {
        entity,
        agent: agent.map(|agent| agent.0),
        title: &ask.title,
        body: &ask.body,
        choices: ask.choices.iter().map(|it| [&*it.id, &*it.label]).collect(),
        free_text: ask.free_text,
    });
    let pickers = pickers.iter().map(|(entity, picker)| Question {
        entity,
        agent: picker.agent,
        title: &picker.title,
        body: &picker.body,
        choices: picker.items.iter().map(|it| [&*it.label; 2]).collect(),
        free_text: picker.free_text,
    });
    for question in asks.chain(pickers) {
        let title = question.title;
        let mut not_offered = String::new();
        let mut chosen = None;
        for entry in &mut script.entries {
            if (entry.used && !entry.always) || !question.says(&entry.when) {
                continue;
            }
            chosen = question.offers(&entry.answer);
            if chosen.is_some() {
                entry.used = true;
                let said = format!("“{title}”: {}, for `{}`.", entry.answer, entry.when);
                notices.write(Notice::info(question.agent, said));
                break;
            }
            not_offered += &format!(" It does not offer “{}”.", entry.answer);
        }
        if chosen.is_none() {
            script.failed = true;
            let why = format!("No scripted answer fits “{title}”.{not_offered}");
            notices.write(Notice::error(question.agent, why));
        }
        commands.trigger(Pick {
            entity: question.entity,
            chosen,
            by: Decider::plugin(NAME),
        });
        // The answer is carried out in the next frame.
        wake.wake();
    }
}

/// Names what was not used, and makes a run with an open question fail.
fn end(
    exit: On<Exit>,
    script: Res<Script>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    for entry in script.entries.iter().filter(|entry| !entry.used) {
        let unused = format!("The scripted answer for `{}` was not used.", entry.when);
        notices.write(Notice::info(None, unused));
    }
    if script.failed && exit.0 == ExitReason::Quit {
        commands.insert_resource(ExitReason::Failed(FailCode::FAILURE));
    }
}

#[cfg(test)]
mod tests;
