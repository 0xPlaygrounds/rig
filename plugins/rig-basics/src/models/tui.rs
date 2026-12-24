//! The terminal view's part: `/model` and `/cache` completions, and each
//! agent's model, reasoning and cache retention settings in its status line.

use rig_harness::prelude::*;
use rig_tui::{
    AppStatusPartsExt, CompletionSource, Editor, MainEditor, Side, StatusItem, StatusItems,
    StatusSystems, Tone,
};

use super::pick::{catalog, contributions};
use super::{ModelItem, ModelLabel, effort_name};

/// Where the model is: always shown.
const MODEL: StatusItem = StatusItem::new("model", Side::Left, 30, u8::MAX);
/// Where the reasoning setting is.
const REASONING: StatusItem = StatusItem::new("reasoning", Side::Left, 40, 12);
/// Where the prompt-cache retention setting is.
const CACHE_RETENTION: StatusItem = StatusItem::new("cache_retention", Side::Left, 45, 11);

pub(super) fn add(app: &mut App) {
    app.add_systems(PostUpdate, show.in_set(StatusSystems::Show))
        .add_systems(Update, (complete_models, complete_cache))
        .add_status_part(&MODEL, "Model")
        .add_status_part(&REASONING, "Reasoning effort")
        .add_status_part(&CACHE_RETENTION, "Cache retention");
}

/// On the entity of `/model`'s completions.
#[derive(Component)]
struct ModelCompletions;

/// On the entity of `/cache`'s completions.
#[derive(Component)]
struct CacheCompletions;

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
    let mut completion = CompletionSource::arg("model");
    for item in contributions(items.iter()) {
        completion = completion.candidate(item.name.clone(), item.label.clone());
    }
    for (spec, note) in catalog(&models.0, None) {
        let detail = format!("{}{note}", spec.display_name);
        completion = completion.candidate(spec.reference(), detail.trim_start());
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

/// Offers the main agent's connected model's prompt-cache choices as `/cache`'s
/// argument whenever the model changes or `/cache` is typed.
fn complete_cache(
    agents: MainAgentQuery,
    connections: Query<&Connection>,
    changed: Query<(), Changed<Connection>>,
    input: Option<Single<&Editor, With<MainEditor>>>,
    completions: Query<Entity, With<CacheCompletions>>,
    mut current: Local<bool>,
    mut commands: Commands,
) {
    if !changed.is_empty() {
        *current = false;
    }
    let typed = input.is_some_and(|input| {
        let command = input.text().strip_prefix('/');
        command.and_then(|line| line.split_whitespace().next()) == Some("cache")
    });
    if *current || !typed {
        return;
    }
    *current = true;
    let mut completion = CompletionSource::arg("cache");
    if let Some(spec) = main_agent(&agents)
        .and_then(|agent| connections.get(agent).ok())
        .map(|connection| &connection.spec)
    {
        for choice in spec.cache_choices() {
            let detail = choice.detail.unwrap_or_default();
            completion = completion.candidate(choice.name, detail);
        }
    }
    match completions.iter().next() {
        Some(entity) => {
            commands.entity(entity).insert(completion);
        }
        None => {
            commands.spawn((Name::new("completions:cache"), CacheCompletions, completion));
        }
    }
}

/// Each agent's model, its [`ModelLabel`] or else its choice, its reasoning
/// setting and its prompt-cache retention, when one of them changed.
fn show(
    mut agents: Query<(
        Option<&ModelChoice>,
        Option<&ModelLabel>,
        &ReasoningSetting,
        &CacheSetting,
        Has<SpawnedBy>,
        Option<&Connection>,
        &mut StatusItems,
    )>,
    changed: Query<
        Entity,
        Or<(
            Changed<ModelChoice>,
            Changed<ReasoningSetting>,
            Changed<CacheSetting>,
            Changed<ModelLabel>,
            Changed<Connection>,
        )>,
    >,
    mut unlabeled: RemovedComponents<ModelLabel>,
    sign_in: Option<Res<super::CanSignIn>>,
) {
    for agent in changed.iter().chain(unlabeled.read()) {
        let Ok((model, label, &effort, &cache, subagent, connection, mut items)) =
            agents.get_mut(agent)
        else {
            continue;
        };
        let model = match (label, model) {
            (Some(label), _) => &label.0,
            (None, Some(model)) => &model.0,
            (None, None) => super::no_model(sign_in.is_some()),
        };
        items.show(MODEL.says(model, Tone::Bold));
        let effort = effort_name(connection, effort);
        items.show(REASONING.says(format!("reasoning {effort}"), Tone::Dim));
        let cache_text = connection.and_then(|connection| {
            let spec = &connection.spec;
            let ttl = match cache.0 {
                None => {
                    let default = if subagent {
                        spec.subagent_default_cache()
                    } else {
                        spec.agent_default_cache()
                    };
                    default
                        .and_then(|retention| spec.cache_ttl_label(retention))
                        .map(str::to_owned)
                }
                Some(retention) => Some(
                    spec.cache_ttl_label(retention)
                        .map_or_else(|| spec.cache_name_of(Some(retention)), str::to_owned),
                ),
            }?;
            Some(format!("cache {ttl}"))
        });
        items.show(CACHE_RETENTION.says(cache_text.unwrap_or_default(), Tone::Dim));
    }
}
