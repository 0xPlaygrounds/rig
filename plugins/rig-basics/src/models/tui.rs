//! The terminal view's part: `/model`'s completions, and each agent's model
//! and reasoning setting in its status line.

use rig_core::completion::Reasoning;
use rig_harness::prelude::*;
use rig_tui::{
    AppStatusPartsExt, CompletionSource, Editor, MainEditor, Side, StatusItem, StatusItems,
    StatusSystems, Tone,
};

use super::pick::catalog;
use super::{ModelItem, ModelLabel, effort_name};

/// Where the model is: always shown.
const MODEL: StatusItem = StatusItem::new("model", Side::Right, 50, u8::MAX);
/// Where the reasoning setting is, after the model.
const REASONING: StatusItem = StatusItem::new("reasoning", Side::Right, 60, 12);

pub(super) fn add(app: &mut App) {
    app.add_systems(PostUpdate, show.in_set(StatusSystems::Show))
        .add_systems(Update, complete_models)
        .add_status_part(&MODEL, "Model")
        .add_status_part(&REASONING, "Reasoning effort");
}

/// On the entity of `/model`'s completions.
#[derive(Component)]
struct ModelCompletions;

/// Offers the [`ModelItem`]s' names and the catalog's usable models as
/// `/model`'s argument, each with its line: built once the input is a
/// `/model` command, again only after the catalog or the choices plugins
/// add changed. Listing the catalog asks each provider whether it connects,
/// too slow for every start.
fn complete_models(
    models: Res<Models>,
    items: Query<&ModelItem>,
    changed: Query<(), Changed<ModelItem>>,
    mut gone: RemovedComponents<ModelItem>,
    input: Option<Single<&Editor, With<MainEditor>>>,
    completions: Query<Entity, With<ModelCompletions>>,
    mut current: Local<bool>,
    mut commands: Commands,
) {
    if models.is_changed() || !changed.is_empty() || gone.read().count() > 0 {
        *current = false;
    }
    let typed = input.is_some_and(|input| {
        let command = input.text().strip_prefix('/');
        command.and_then(|line| line.split_whitespace().next()) == Some("model")
    });
    if *current || !typed {
        return;
    }
    *current = true;
    let mut contributed: Vec<&ModelItem> = items.iter().collect();
    contributed.sort_by(|a, b| a.name.cmp(&b.name));
    let mut completion = CompletionSource::arg("model");
    for item in contributed {
        completion = completion.candidate(item.name.clone(), item.label.clone());
    }
    for listed in catalog(&models.0) {
        let detail = listed
            .line
            .strip_prefix(&listed.reference)
            .unwrap_or_default();
        completion = completion.candidate(listed.reference.clone(), detail.trim_start());
    }
    match completions.iter().next() {
        Some(entity) => {
            commands.entity(entity).insert(completion);
        }
        None => {
            commands.spawn((Name::new("completions:model"), ModelCompletions, completion));
        }
    }
}

/// Each agent's model, its [`ModelLabel`] or else its choice, and its
/// reasoning setting unless it is the model's default, when one of them
/// changed. Without a model, how to get one.
fn show(
    mut agents: Query<(
        Option<&ModelChoice>,
        Option<&ModelLabel>,
        &ReasoningSetting,
        Option<&Connection>,
        &mut StatusItems,
    )>,
    changed: Query<
        Entity,
        Or<(
            Changed<ModelChoice>,
            Changed<ReasoningSetting>,
            Changed<ModelLabel>,
            Changed<Connection>,
        )>,
    >,
    mut unlabeled: RemovedComponents<ModelLabel>,
    sign_in: Option<Res<super::CanSignIn>>,
) {
    for agent in changed.iter().chain(unlabeled.read()) {
        let Ok((model, label, &effort, connection, mut items)) = agents.get_mut(agent) else {
            continue;
        };
        let Some(model) = label.map(|label| &label.0).or(model.map(|model| &model.0)) else {
            items.show(MODEL.says(super::no_model(sign_in.is_some()), Tone::Bold));
            items.hide(REASONING.name);
            continue;
        };
        items.show(MODEL.says(model, Tone::Plain));
        let name = effort_name(connection, effort);
        let says = match effort.0 {
            // An empty item hides it.
            None => String::new(),
            Some(Reasoning::Effort(_)) => name,
            // `off` or a number of tokens alone would not say of what.
            Some(_) => format!("reasoning {name}"),
        };
        items.show(REASONING.says(says, Tone::Dim));
    }
}
