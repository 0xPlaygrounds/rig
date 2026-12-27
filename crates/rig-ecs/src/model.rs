//! An agent's model: the catalog model it chose, the reasoning setting it
//! sends, and how the choice is connected. The catalog and how its models
//! are reached are rig-core's [`Connector`].

use std::fmt::{Debug, Display};
use std::sync::Arc;

use bevy_ecs::component::Immutable;
use bevy_ecs::prelude::*;
use bevy_reflect::prelude::*;
use rig_core::catalog::{Connector, ModelSpec, UnknownCache, UnknownReasoning};
use rig_core::completion::{
    CacheRetention, CompletionRequest, GenerationOptions, Reasoning, ServiceTier, UnsupportedOption,
};
use rig_core::effect::EffectKind;
use rig_core::providers::registry::ConnectError;
use rig_core::serve::Serve;
use serde::{Deserialize, Serialize};

use super::agent::{ActiveTurn, Agent, Notice, SpawnedBy};
use super::effects::Handler;
use super::session_log::ReflectSaved;

/// The models agents can use and how each is reached: rig's built-in
/// catalog by default. A plugin adds a sign-in with
/// [`Connector::add_sign_in`], or replaces the catalog. After a change, the
/// next frame connects the agents whose chosen model was not usable before.
/// The [`Connector`] is `Send` and `Sync` except on browser wasm, where its
/// providers may hold JavaScript values, and Bevy asks for both on every
/// target.
#[derive(Resource, Clone, Default)]
pub struct Models(pub Connector);

// SAFETY: browser wasm without the `atomics` target feature runs one
// thread, so `Models` is never sent to or shared with another one.
#[cfg(all(
    target_arch = "wasm32",
    target_os = "unknown",
    not(target_feature = "atomics")
))]
unsafe impl Send for Models {}
// SAFETY: as for `Send`: there is no other thread.
#[cfg(all(
    target_arch = "wasm32",
    target_os = "unknown",
    not(target_feature = "atomics")
))]
unsafe impl Sync for Models {}

impl Models {
    /// A connection to the catalog model `reference` (`vendor/model`), such
    /// as for a turn or a call a plugin sends to another model than its
    /// agent's.
    ///
    /// # Errors
    ///
    /// Why it cannot be used, which [`Self::cannot_use`] words.
    pub fn connect(&self, reference: &str) -> Result<Connection, ConnectError> {
        Self::wrap(self.0.connect(reference))
    }

    fn wrap(
        result: Result<(Arc<ModelSpec>, rig_core::serve::ErasedHandler), ConnectError>,
    ) -> Result<Connection, ConnectError> {
        let (spec, handler) = result?;
        Ok(Connection {
            spec,
            handler: Handler(handler),
        })
    }

    /// Connect directly to an explicit [`ModelSpec`] without mutating the catalog.
    pub fn connect_spec(
        &self,
        spec: impl Into<Arc<ModelSpec>>,
    ) -> Result<Connection, ConnectError> {
        Self::wrap(self.0.connect_spec(spec))
    }

    /// Connect to `reference` (`vendor/model`, or bare `model` with a template),
    /// falling back to a transient spec derived from `template` when unlisted.
    pub fn connect_or_template(
        &self,
        reference: &str,
        template: Option<&ModelSpec>,
    ) -> Result<Connection, ConnectError> {
        Self::wrap(self.0.connect_or_template(reference, template))
    }

    /// The sentence refusing the model `reference` for the reason `why`.
    pub fn cannot_use(reference: &str, why: impl Display) -> String {
        format!("Cannot use {reference}: {why}.")
    }
}

/// How the app words a [`ConnectError`] in the notices and [`ModelRefused`]
/// of a refused model: the reason to show, or `None` for the error's own
/// text, which is also what an app without this resource shows.
#[derive(Resource, Clone, Copy)]
pub struct ConnectWording(pub fn(&World, &ConnectError) -> Option<String>);

/// The sentence refusing the model `reference` for the reason `why`, in the
/// app's [`ConnectWording`].
fn refusal(world: &World, reference: &str, why: &ConnectError) -> String {
    let worded = (world.get_resource::<ConnectWording>()).and_then(|words| words.0(world, why));
    match worded {
        Some(worded) => Models::cannot_use(reference, worded),
        None => Models::cannot_use(reference, why),
    }
}

/// The chosen catalog model, as `vendor/model`. It never changes in place:
/// choosing another model inserts a new one, which rebuilds the agent's
/// [`Connection`]. Saved with the session as a string under rig-memory's
/// `MODEL` (its type path, `rig::model`), which a library program reads.
#[derive(Component, Reflect, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[component(immutable)]
#[reflect(Component, Saved, Clone)]
#[type_path = "rig"]
#[type_name = "model"]
#[serde(transparent)]
pub struct ModelChoice(pub String);

/// On an agent whose [`ModelChoice`] could not be connected: why, as the
/// error notice that refused it said. Gone once a model connects.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct ModelRefused(pub String);

impl ModelChoice {
    fn is_connected(&self, connection: Option<&Connection>) -> bool {
        connection.is_some_and(|connection| connection.spec.reference() == self.0)
    }

    /// The model and reasoning setting of an agent spawned by an agent with
    /// `parent`'s: `model`, a reference to a catalog model that calls tools,
    /// when given, else the parent's; the reasoning setting `effort` names
    /// for that model ([`ReasoningSupport::parse`]) when given, else the
    /// parent's with the parent's model.
    ///
    /// [`ReasoningSupport::parse`]: rig_core::catalog::ReasoningSupport::parse
    pub fn inherit(
        models: &Connector,
        parent: (Option<&ModelChoice>, ReasoningSetting),
        model: Option<&str>,
        effort: Option<&str>,
    ) -> Result<(Option<ModelChoice>, ReasoningSetting), String> {
        fn asked(text: Option<&str>) -> Option<&str> {
            text.map(str::trim).filter(|text| !text.is_empty())
        }
        let resolve = |text: &str| models.catalog().resolve(text).map(|found| found.spec);
        let model = match asked(model) {
            Some(asked) => {
                let spec = resolve(asked).map_err(|why| format!("{why}; use vendor/model"))?;
                if !spec.tools {
                    return Err(format!("{asked} cannot call tools"));
                }
                Some(ModelChoice(spec.reference()))
            }
            None => parent.0.cloned(),
        };
        let effort = match (asked(effort), &model) {
            (Some(text), Some(model)) => {
                let spec = resolve(&model.0).map_err(|why| why.to_string())?;
                let parsed = spec.reasoning.parse(text);
                ReasoningSetting(parsed.map_err(|why| format!("{}: {why}", spec.display_name))?)
            }
            _ if model.is_some() && model.as_ref() == parent.0 => parent.1,
            _ => ReasoningSetting::default(),
        };
        Ok((model, effort))
    }
}

/// The connected model of an agent with a [`ModelChoice`]: its catalog
/// entry and the effect handler every model call is dispatched to. Built
/// from the environment once per choice, and not saved: restoring the
/// choice rebuilds it.
#[derive(Component, Reflect, Clone)]
#[reflect(opaque, Component, Clone)]
pub struct Connection {
    /// The model's catalog entry.
    pub spec: Arc<ModelSpec>,
    /// The model as an effect handler.
    pub handler: Handler,
}

/// The last runtime window observed for a specific model on this agent.
#[derive(Component, Reflect, Clone, Serialize, Deserialize)]
#[reflect(opaque, Component, Saved, Clone, Serialize, Deserialize)]
pub struct ReportedWindow {
    /// Vendor that supplied the report.
    pub vendor: String,
    /// Model id within that vendor.
    pub model: String,
    /// Reported input limit in tokens.
    pub limit: u32,
}

/// The reasoning setting sent with each request, or `None` for the
/// provider's default. It never changes in place. Saved with the session.
#[derive(
    Component, Reflect, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize,
)]
#[component(immutable)]
#[reflect(opaque, Component, Saved, Default, Clone, Serialize, Deserialize)]
pub struct ReasoningSetting(pub Option<Reasoning>);

/// The prompt-cache setting sent with each request, or `None` for the
/// agent's default policy. It never changes in place. Saved with the session.
#[derive(
    Component, Reflect, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize,
)]
#[component(immutable)]
#[reflect(opaque, Component, Saved, Default, Clone, Serialize, Deserialize)]
pub struct CacheSetting(pub Option<CacheRetention>);

/// Whether each request asks for faster, dearer processing
/// ([`ServiceTier::Priority`]). Off for a new agent, whoever made it. It
/// never changes in place. Saved with the session.
#[derive(
    Component, Reflect, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize,
)]
#[component(immutable)]
#[reflect(opaque, Component, Saved, Default, Clone, Serialize, Deserialize)]
pub struct FastSetting(#[serde(serialize_with = "true_or_null")] pub bool);

/// Off is the default, and like every other setting's not kept in a session.
fn true_or_null<S: serde::Serializer>(on: &bool, serializer: S) -> Result<S::Ok, S::Error> {
    on.then_some(true).serialize(serializer)
}

/// A text that turns fast mode neither on nor off.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("fast mode is `on` or `off`, not `{0}`")]
pub struct UnknownFast(pub String);

/// Who made a model or reasoning choice, which says whether it outlives
/// the run.
#[derive(Reflect, Clone, Copy, Debug, PartialEq, Eq)]
#[reflect(Clone, Debug, PartialEq)]
pub enum ChoiceKind {
    /// The user, with a command of their own such as `/model`: a plugin
    /// may keep it for later runs.
    ByUser,
    /// For this run only, such as a command-line flag, an editor that sets
    /// the model of each session, an automatic pick or a plugin's own.
    ForThisRun,
}

/// Choose the agent's model by catalog reference (`vendor/model`).
#[derive(EntityEvent, Reflect, Clone, Debug)]
#[reflect(Event, Clone, Debug)]
pub struct SetModel {
    /// The agent.
    pub entity: Entity,
    /// The catalog reference.
    pub model: String,
    /// Who chose it.
    pub kind: ChoiceKind,
}

/// A setting of an agent sent with each request, which its model may refuse:
/// [`ReasoningSetting`], [`CacheSetting`] or [`FastSetting`]. The default leaves it to the
/// provider or the agent, and stays even on a model that refuses it.
pub trait ModelSetting:
    Component<Mutability = Immutable> + Copy + Default + PartialEq + Debug
{
    /// What notices call the setting.
    const LABEL: &'static str;

    /// Why a text is no setting of a model.
    type Unknown: std::error::Error;

    /// The setting `text` names for `spec`.
    ///
    /// # Errors
    ///
    /// The settings `spec` takes, when `text` names none of them.
    fn parse(spec: &ModelSpec, text: &str) -> Result<Self, Self::Unknown>;

    /// Why the connected model cannot take the setting, or `None` when it can.
    fn refusal(self, connection: &Connection) -> Option<UnsupportedOption>;

    /// The setting as notices show it, on `spec` and an agent that is a
    /// `subagent` or not.
    fn label(self, spec: &ModelSpec, subagent: bool) -> String;
}

impl ModelSetting for ReasoningSetting {
    const LABEL: &'static str = "Reasoning";
    type Unknown = UnknownReasoning;

    fn parse(spec: &ModelSpec, text: &str) -> Result<Self, UnknownReasoning> {
        spec.reasoning.parse(text).map(Self)
    }

    fn refusal(self, connection: &Connection) -> Option<UnsupportedOption> {
        connection.refuses(self.0)
    }

    fn label(self, spec: &ModelSpec, _: bool) -> String {
        spec.reasoning.name_of(self.0)
    }
}

impl ModelSetting for CacheSetting {
    const LABEL: &'static str = "Cache";
    type Unknown = UnknownCache;

    fn parse(spec: &ModelSpec, text: &str) -> Result<Self, UnknownCache> {
        spec.parse_cache(text).map(Self)
    }

    fn refusal(self, connection: &Connection) -> Option<UnsupportedOption> {
        connection.refuses_cache(self.0)
    }

    fn label(self, spec: &ModelSpec, subagent: bool) -> String {
        spec.cache_label_of(self.0, subagent)
    }
}

impl ModelSetting for FastSetting {
    const LABEL: &'static str = "Fast mode";
    type Unknown = UnknownFast;

    fn parse(_: &ModelSpec, text: &str) -> Result<Self, UnknownFast> {
        match text.trim() {
            "on" => Ok(Self(true)),
            "off" => Ok(Self(false)),
            other => Err(UnknownFast(other.to_owned())),
        }
    }

    fn refusal(self, connection: &Connection) -> Option<UnsupportedOption> {
        let mut refusal = connection.refuses_tier(self.tier())?;
        refusal.option = "fast mode".into();
        Some(refusal)
    }

    fn label(self, _: &ModelSpec, _: bool) -> String {
        (if self.0 { "on" } else { "off" }).to_owned()
    }
}

impl FastSetting {
    /// The tier a request asks for.
    pub(crate) fn tier(self) -> Option<ServiceTier> {
        self.0.then_some(ServiceTier::Priority)
    }
}

/// Choose the agent's [`ModelSetting`] `S`.
#[derive(EntityEvent, Reflect, Clone, Debug)]
#[reflect(Event, Clone, Debug)]
pub struct SetSetting<S: ModelSetting> {
    /// The agent.
    pub entity: Entity,
    /// The setting.
    pub setting: S,
    /// Who chose it.
    pub kind: ChoiceKind,
}

/// A [`SetModel`] or [`SetSetting`] the agent took: the new value is on
/// it. A refused one triggers nothing.
#[derive(EntityEvent, Clone, Debug)]
pub struct ChoiceTaken {
    /// The agent.
    pub entity: Entity,
    /// Who chose it.
    pub kind: ChoiceKind,
    /// The model chosen, or `None` for a [`ModelSetting`].
    pub model: Option<ModelChoice>,
}

/// Chooses the agent's model: a catalog model that connects replaces the
/// agent's [`ModelChoice`] and connects it, or keeps its [`Connection`] when
/// it is to the same model, and is [`ChoiceTaken`]. A connected agent keeps
/// its reasoning setting by the name its model gives it, read again by the
/// new model ([`carried`]). An unknown one, or another one that does not
/// connect, such as one with no key, keeps it and its connection, with an
/// error notice naming the closest models or why, and the one kept. The
/// agent's own model, chosen again when it no longer connects, is refused
/// as [`connect`] refuses it.
pub(crate) fn on_set_model(
    set: On<SetModel>,
    agents: Query<
        (
            Has<ActiveTurn>,
            Option<&ModelChoice>,
            Option<&Connection>,
            Option<&ReasoningSetting>,
        ),
        With<Agent>,
    >,
    models: Res<Models>,
    world: &World,
    mut commands: Commands,
) {
    let Ok((busy, current, connected, effort)) = agents.get(set.entity) else {
        return;
    };
    if busy {
        commands.write_message(Notice::turn_running(set.entity));
        return;
    }
    let agent = set.entity;
    let keep = |why: String| match current {
        Some(ModelChoice(model)) => Notice::error(agent, format!("{why} Still on {model}.")),
        None => Notice::error(agent, why),
    };
    let model = match models.0.catalog().resolve(&set.model) {
        Ok(found) => ModelChoice(found.spec.reference()),
        Err(why) => {
            let stop = if why.suggestions.is_empty() { "." } else { "" };
            commands.write_message(keep(format!("Not picked: {why}{stop}")));
            return;
        }
    };
    match models.connect(&model.0) {
        Ok(connection) => {
            if model.is_connected(connected) {
                commands.entity(agent).insert(model.clone());
            } else {
                let choice = (model.clone(), effort.copied().unwrap_or_default());
                connection.install(&mut commands, agent, connected, Some(choice));
            }
            commands.trigger(ChoiceTaken {
                entity: agent,
                kind: set.kind,
                model: Some(model),
            });
        }
        Err(why) if current == Some(&model) => {
            refuse(&mut commands, world, agent, (&model.0, &why))
        }
        Err(why) => {
            commands.write_message(keep(refusal(world, &model.0, &why)));
        }
    }
}

/// Connects an agent whose [`ModelChoice`] was inserted, by [`SetModel`],
/// by restoring a session or by a plugin, unless it is connected to that
/// model already: each choice is connected, or refused, once, so requests
/// never re-resolve the provider. Only a change of a connected agent's
/// model is announced: spawning and restoring an agent are silent, since
/// views show its model anyway.
pub(crate) fn connect(
    inserted: On<Insert<ModelChoice>>,
    agents: Query<(&ModelChoice, Option<&Connection>)>,
    models: Res<Models>,
    world: &World,
    mut commands: Commands,
) {
    let agent = inserted.entity;
    let Ok((choice, connected)) = agents.get(agent) else {
        return;
    };
    if choice.is_connected(connected) {
        return;
    }
    match models.connect(&choice.0) {
        Ok(connection) => connection.install(&mut commands, agent, connected, None),
        Err(why) => refuse(&mut commands, world, agent, (&choice.0, &why)),
    }
}

/// Refuses `agent` the model `why` names, which did not connect for the
/// error it gives: says so, and takes its connection off ([`ModelRefused`]).
fn refuse(commands: &mut Commands, world: &World, agent: Entity, why: (&str, &ConnectError)) {
    let why = refusal(world, why.0, why.1);
    commands.write_message(Notice::error(agent, why.clone()));
    let mut refused = commands.entity(agent);
    refused.remove::<Connection>().insert(ModelRefused(why));
}

/// `effort`, set on the model `from`, for the model `to`: by the name
/// `from` gives it, so a budget `from` calls `high` is `to`'s `high`. Kept
/// as it is when `to` takes no setting by that name; [`check_setting`] then
/// resets it out loud.
pub(crate) fn carried(
    from: &ModelSpec,
    effort: ReasoningSetting,
    to: &ModelSpec,
) -> ReasoningSetting {
    let name = from.reasoning.name_of(effort.0);
    to.reasoning.parse(&name).map_or(effort, ReasoningSetting)
}

/// Connects each agent whose [`ModelChoice`] is not connected once the
/// [`Models`] changed, such as a model a plugin found or added to the
/// catalog after the choice was restored, quietly as [`connect`] does for a
/// restored choice. A choice still not usable is left as it is: its
/// refusal was shown when it was made.
pub(crate) fn reconnect(
    agents: Query<(Entity, &ModelChoice), (With<Agent>, Without<Connection>)>,
    models: Res<Models>,
    mut commands: Commands,
) {
    for (agent, choice) in &agents {
        if let Ok(connection) = models.connect(&choice.0) {
            let mut agent = commands.entity(agent);
            agent.try_insert(connection).try_remove::<ModelRefused>();
        }
    }
}

impl Connection {
    /// Applies a new choice and its connection together, or just the
    /// connection when the choice is already on the agent.
    fn install(
        self,
        commands: &mut Commands,
        agent: Entity,
        previous: Option<&Self>,
        choice: Option<(ModelChoice, ReasoningSetting)>,
    ) {
        let spec = &self.spec;
        if previous.is_some() {
            let text = format!("Model: {} ({}).", spec.display_name, spec.reference());
            commands.write_message(Notice::info(agent, text));
        }
        let mut agent = commands.entity(agent);
        // One insert, so `check_setting` never sees an old setting with a new model.
        match (choice, previous) {
            (Some((model, effort)), Some(old)) => {
                let effort = carried(&old.spec, effort, spec);
                agent.insert((model, self, effort))
            }
            (Some((model, _)), None) => agent.insert((model, self)),
            (None, _) => agent.insert(self),
        }
        .remove::<ModelRefused>();
    }

    /// Why this model cannot take `options` for `option`: its catalog entry
    /// refuses it ([`ModelSpec::validate`]), or its route does, as the
    /// handler's check says with nothing sent.
    fn refusal(&self, options: GenerationOptions, option: &str) -> Option<UnsupportedOption> {
        if let Err(refusal) = self.spec.validate(&options) {
            return Some(refusal);
        }
        let kind = EffectKind::Completion {
            request: CompletionRequest::new("").options(options).into(),
            stream: true,
        };
        self.handler
            .0
            .check(&kind)
            .into_iter()
            .find(|refusal| refusal.option == option)
    }

    /// Why this model cannot take `effort`: its catalog entry refuses it
    /// ([`ModelSpec::validate`]), or its route does, as the handler's check
    /// says with nothing sent. `None` when it takes it.
    pub(crate) fn refuses(&self, effort: Option<Reasoning>) -> Option<UnsupportedOption> {
        self.refusal(self.spec.default_options(effort), "reasoning")
    }

    /// Why this model cannot take `cache`: its catalog entry refuses it
    /// ([`ModelSpec::validate`]), or its route does, as the handler's check
    /// says with nothing sent. `None` when it takes it or `cache` is `None`.
    pub(crate) fn refuses_cache(&self, cache: Option<CacheRetention>) -> Option<UnsupportedOption> {
        self.refusal(GenerationOptions::default().cache(cache?), "cache")
    }

    /// Why this model cannot take `tier`, as [`Self::refuses_cache`] says of
    /// a cache retention.
    pub(crate) fn refuses_tier(&self, tier: Option<ServiceTier>) -> Option<UnsupportedOption> {
        self.refusal(
            GenerationOptions::default().service_tier(tier?),
            "service_tier",
        )
    }
}

/// Restore the window before a queued turn can read the static catalog probe.
pub(crate) fn restore_window(
    inserted: On<Insert<(Connection, ReportedWindow)>>,
    agents: Query<(&Connection, &ReportedWindow)>,
    mut commands: Commands,
) {
    let Ok((conn, window)) = agents.get(inserted.entity) else {
        return;
    };
    if conn.spec.provider.vendor() == window.vendor
        && conn.spec.id == window.model
        && let Some(limit) = conn.handler.0.restore_window(window.limit)
        && conn.spec.input_limit() != Some(limit)
    {
        let spec = (*conn.spec)
            .clone()
            .with_context_window(limit)
            .with_max_input_tokens(limit);
        commands.entity(inserted.entity).insert(Connection {
            spec: Arc::new(spec),
            handler: conn.handler.clone(),
        });
    }
}

/// Resets a setting the agent's model does not take, whichever of the two
/// was inserted last, with a warning. The default stays: there is nothing to
/// reset it to.
pub(crate) fn check_setting<S: ModelSetting>(
    inserted: On<Insert<(Connection, S)>>,
    agents: Query<(&Connection, &S)>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let agent = inserted.entity;
    let Ok((connection, &setting)) = agents.get(agent) else {
        return;
    };
    if setting != S::default()
        && let Some(refusal) = setting.refusal(connection)
    {
        commands.entity(agent).insert(S::default());
        notices.write(Notice::warn(
            agent,
            format!("{} reset to default: {refusal}.", S::LABEL),
        ));
    }
}

/// Sets the agent's setting after checking it against the model, and says
/// it was [`ChoiceTaken`].
pub(crate) fn on_set_setting<S: ModelSetting>(
    set: On<SetSetting<S>>,
    agents: Query<(Option<&Connection>, Has<ActiveTurn>, Has<SpawnedBy>), With<Agent>>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Ok((connection, busy, subagent)) = agents.get(set.entity) else {
        return;
    };
    if busy {
        notices.write(Notice::turn_running(set.entity));
        return;
    }
    let Some(connection) = connection else {
        notices.write(Notice::no_model(set.entity));
        return;
    };
    match set.setting.refusal(connection) {
        None => {
            commands.entity(set.entity).insert(set.setting);
            commands.trigger(ChoiceTaken {
                entity: set.entity,
                kind: set.kind,
                model: None,
            });
            let label = set.setting.label(&connection.spec, subagent);
            notices.write(Notice::info(set.entity, format!("{}: {label}.", S::LABEL)));
        }
        Some(refusal) => {
            notices.write(Notice::error(set.entity, format!("{refusal}.")));
        }
    }
}

#[cfg(test)]
mod tests;
