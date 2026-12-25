//! The model and reasoning setting a new session starts with: `[model]`
//! in the app's `settings.toml` ([`Home::settings`], [`RigHome`]), whose
//! `default` and `effort` the user may set by hand, and which the last
//! choice of the user for an agent they talk to rewrites once that agent's
//! model answered with it. A choice made for one run, such as by
//! `--model`, an editor or an automatic pick, is never kept; a restored
//! session keeps its own, and subagents never change it. Only the user's
//! own file is read: a project cannot pick the model. `effort` is read
//! once the agent's model connects, as that model reads the text, and
//! written as that model names the setting, so `high` is a budget on a
//! model that takes a budget and no levels.
//!
//! ```toml
//! [model]
//! default = "openai/gpt-5.5"
//! effort = "high"   # default, off, a level, or "1024 tokens"
//! cache = "long"    # default, off, short, long, or a duration like "1h"
//! ```

use std::marker::PhantomData;

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_log::warn;
use rig_core::catalog::{CacheSupport, ModelSpec, ReasoningSupport};
use rig_harness::harness_protocol::Home;
use rig_harness::harness_protocol::config::{Error, SettingsFile, edit, set_text, table};
use rig_harness::host::launcher::Invoked;
use rig_harness::services::RigHome;
use rig_harness::settings::AppSettingsExt;
use serde::Deserialize;

use rig_ecs::agent::{Agent, Notice, SpawnedBy, TurnOutcome};
use rig_ecs::model::{
    CacheSetting, ChoiceKind, ChoiceTaken, Connection, ModelChoice, ReasoningSetting,
};
use rig_ecs::stage::{ForAgent, Settled};

/// Remembers the model, reasoning and prompt-cache settings the user last
/// chose, once they answered, and gives them to an agent that starts without
/// a model.
#[derive(Default)]
pub struct DefaultsPlugin;

impl Plugin for DefaultsPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<ModelTable>("model")
            .add_systems(PostStartup, apply_defaults)
            .add_observer(hold)
            .add_observer(remember)
            .add_observer(resolve::<ReasoningSetting>)
            .add_observer(forget::<ReasoningSetting>)
            .add_observer(resolve::<CacheSetting>)
            .add_observer(forget::<CacheSetting>);
    }
}

/// `[model]` in `settings.toml`: the model's id, reasoning setting and
/// prompt-cache setting. Read as a setting at start-up, so a table that does
/// not read, such as an `effort` or `cache` no setting is named, refuses the
/// run; [`ModelTable::read`] reads the file again later, unvalidated.
#[derive(Resource, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct ModelTable {
    default: Option<String>,
    #[serde(deserialize_with = "effort_word")]
    effort: Option<String>,
    #[serde(deserialize_with = "cache_word")]
    cache: Option<String>,
}

/// An `effort` that could name a reasoning setting on some model.
fn effort_word<'de, D: serde::Deserializer<'de>>(words: D) -> Result<Option<String>, D::Error> {
    let word = String::deserialize(words)?;
    match ReasoningSupport::reads(&word) {
        true => Ok(Some(word)),
        false => Err(serde::de::Error::custom(format!(
            "`{word}` is not `default`, `off`, a level or `<n> tokens`"
        ))),
    }
}

/// A `cache` that could name a prompt-cache setting on some model.
fn cache_word<'de, D: serde::Deserializer<'de>>(words: D) -> Result<Option<String>, D::Error> {
    let word = String::deserialize(words)?;
    match CacheSupport::reads(&word) {
        true => Ok(Some(word)),
        false => Err(serde::de::Error::custom(format!(
            "`{word}` is not `default`, `off`, `short`, `long` or a duration such as `1h`"
        ))),
    }
}

impl ModelTable {
    /// The ones in `home`'s `settings.toml` now.
    fn read(home: &Home) -> Self {
        let file = SettingsFile::read(&home.settings()).ok();
        let table = file.as_ref().and_then(|file| file.document.get("model"));
        let text = |key: &str| {
            let value = table.and_then(|table| table.get(key));
            value.and_then(|value| value.as_str()).map(str::to_owned)
        };
        Self {
            default: text("default"),
            effort: text("effort"),
            cache: text("cache"),
        }
    }

    /// Writes them into `[model]` of `home`'s `settings.toml`, keeping the
    /// rest of the file and the comments beside them.
    fn write(home: &Home, model: &str, effort: &str, cache: Option<&str>) {
        let path = home.settings();
        let written = edit(&path, |file| {
            let Some(table) = table(&mut file.document, "model") else {
                return Err(Error::Table {
                    path: file.path.clone(),
                    table: "model".to_owned(),
                    problem: "not a table".to_owned(),
                });
            };
            let mut changed = set_text(table, "default", model) | set_text(table, "effort", effort);
            if let Some(cache) = cache {
                changed |= set_text(table, "cache", cache);
            }
            Ok((changed, ()))
        });
        if let Err(failure) = written {
            warn!(
                "could not remember the model in {}: {failure}",
                path.display()
            );
        }
    }
}

/// On an agent the user chose a model or reasoning setting for that its
/// model has not answered with yet: the model the user chose in this run,
/// if they chose one.
#[derive(Component, Debug)]
struct Unsaved {
    model: Option<ModelChoice>,
}

/// On an agent given a remembered setting: its text, read once the agent's
/// model connects ([`resolve`]).
#[derive(Component, Debug)]
struct Saved<S>(String, PhantomData<fn() -> S>);

impl<S> Saved<S> {
    fn new(text: String) -> Self {
        Self(text, PhantomData)
    }
}

/// A model-dependent setting remembered in `[model]` of `settings.toml`.
trait SavedSetting: Component<Mutability = bevy_ecs::component::Immutable> + Sized {
    const LABEL: &'static str;
    fn parse(spec: &ModelSpec, text: &str) -> Result<Self, String>;
}

impl SavedSetting for ReasoningSetting {
    const LABEL: &'static str = "Reasoning";
    fn parse(spec: &ModelSpec, text: &str) -> Result<Self, String> {
        spec.reasoning
            .parse(text)
            .map(Self)
            .map_err(|why| why.to_string())
    }
}

impl SavedSetting for CacheSetting {
    const LABEL: &'static str = "Cache";
    fn parse(spec: &ModelSpec, text: &str) -> Result<Self, String> {
        spec.parse_cache(text)
            .map(Self)
            .map_err(|why| why.to_string())
    }
}

/// Gives each agent the user talks to that has no model yet, such as the
/// first agent of a new session, the remembered model, reasoning and cache;
/// only reasoning and cache when `--model` names the model.
fn apply_defaults(
    agents: Query<Entity, (With<Agent>, Without<ModelChoice>, Without<SpawnedBy>)>,
    invoked: Option<Res<Invoked>>,
    home: Res<RigHome>,
    mut commands: Commands,
) {
    if agents.is_empty() {
        return;
    }
    let defaults = ModelTable::read(&home.0);
    let named = invoked.is_some_and(|invoked| invoked.args.model.is_some());
    let model = defaults.default.filter(|_| !named).map(ModelChoice);
    for agent in &agents {
        let mut agent = commands.entity(agent);
        // The file is read again here, unvalidated: skip a text no model reads.
        let effort = defaults.effort.as_ref();
        if let Some(effort) = effort.filter(|effort| ReasoningSupport::reads(effort)) {
            agent.insert(Saved::<ReasoningSetting>::new(effort.clone()));
        }
        let cache = defaults.cache.as_ref();
        if let Some(cache) = cache.filter(|cache| CacheSupport::reads(cache)) {
            agent.insert(Saved::<CacheSetting>::new(cache.clone()));
        }
        if let Some(model) = &model {
            agent.insert(model.clone());
        }
    }
}

/// Gives an agent its remembered setting `S` as its connected model reads the
/// text, whichever of the two came last; a text that model does not take
/// leaves the default, with a warning naming the ones it does.
fn resolve<S: SavedSetting>(
    inserted: On<Insert<(Connection, Saved<S>)>>,
    agents: Query<(&Connection, &Saved<S>)>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let agent = inserted.entity;
    let Ok((connection, Saved(text, _))) = agents.get(agent) else {
        return;
    };
    let mut entity = commands.entity(agent);
    entity.remove::<Saved<S>>();
    match S::parse(&connection.spec, text) {
        Ok(setting) => {
            entity.insert(setting);
        }
        Err(why) => {
            notices.write(Notice::warn(
                agent,
                format!("{} reset to default: {why}.", S::LABEL),
            ));
        }
    }
}

/// Drops the remembered setting `S` of an agent given another one before its
/// model connected, such as by restoring a session.
fn forget<S: SavedSetting>(
    inserted: On<Insert<S>>,
    saved: Query<(), With<Saved<S>>>,
    mut commands: Commands,
) {
    if saved.contains(inserted.entity) {
        commands.entity(inserted.entity).remove::<Saved<S>>();
    }
}

/// Holds a choice the user made for an agent they talk to until its model
/// answers. A model chosen for this run only drops what was held: those
/// choices were made for the model it replaces.
fn hold(
    taken: On<ChoiceTaken>,
    agents: Query<Option<&Unsaved>, (With<Agent>, Without<SpawnedBy>)>,
    mut commands: Commands,
) {
    let Ok(unsaved) = agents.get(taken.entity) else {
        return;
    };
    let model = match (taken.kind, &taken.model) {
        (ChoiceKind::ByUser, Some(model)) => Some(model.clone()),
        (ChoiceKind::ByUser, None) => unsaved.and_then(|held| held.model.clone()),
        (ChoiceKind::ForThisRun, Some(_)) => {
            commands.entity(taken.entity).remove::<Unsaved>();
            return;
        }
        (ChoiceKind::ForThisRun, None) => return,
    };
    commands.entity(taken.entity).insert(Unsaved { model });
}

/// Once a turn of an agent holding a choice is answered, remembers its
/// model and reasoning setting if its model is the user's: the one chosen
/// in this run, else the one remembered. A failed or stopped turn keeps
/// the choice held. A failed write does not stop it.
fn remember(
    settled: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent)>,
    agents: Query<(
        &Unsaved,
        &ModelChoice,
        &ReasoningSetting,
        &CacheSetting,
        &Connection,
    )>,
    home: Res<RigHome>,
    mut commands: Commands,
) {
    let Ok((TurnOutcome::Answered(_), &ForAgent(agent))) = turns.get(settled.entity) else {
        return;
    };
    let Ok((unsaved, model, effort, cache, connection)) = agents.get(agent) else {
        return;
    };
    commands.entity(agent).remove::<Unsaved>();
    let kept = ModelTable::read(&home.0);
    let users = unsaved.model.as_ref().map(|users| users.0.as_str());
    if users.or(kept.default.as_deref()) != Some(model.0.as_str()) {
        return;
    }
    let effort = connection.spec.reasoning.name_of(effort.0);
    let cache = connection.spec.cache_name_of(cache.0);
    let write_cache = (cache != "default" || kept.cache.is_some()).then_some(cache.as_str());
    let cache_changed = write_cache.is_some_and(|next| kept.cache.as_deref() != Some(next));
    if kept.default.as_ref() != Some(&model.0)
        || kept.effort.as_ref() != Some(&effort)
        || cache_changed
    {
        ModelTable::write(&home.0, &model.0, &effort, write_cache);
    }
}
