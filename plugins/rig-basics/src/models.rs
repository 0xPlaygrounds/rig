//! Choosing a model and its reasoning setting: `--model`, `/model`,
//! `/effort` ([`ModelsPlugin`]), with the terminal view's pickers and both
//! in each agent's status line under the default `tui` feature, and the
//! ones a new session starts with, the last ones the user chose
//! ([`DefaultsPlugin`](defaults::DefaultsPlugin)).
//!
//! `/model` lists the catalog's models that can be used now (a key is set,
//! a sign-in offers them, or a local server is configured), says how to
//! make one usable when none is, opens on the agent's model, and completes
//! its argument with them; a provider plugin adds
//! to the catalog through rig-core's [`Connector`] (in [`Models`]). It
//! lists the [`ModelItem`]s other plugins spawn too, for choices
//! that are no catalog model, such as a router that picks the model per
//! request. Such a plugin says what an agent's model is with a
//! [`ModelLabel`], which the status line shows in place of its
//! [`ModelChoice`].
//!
//! A run that names no model with `--model`, restores none with its
//! session and has no saved default starts on the [`FirstPick`], for that
//! run only, in every front alike.
//!
//! [`Connector`]: rig_harness::rig_core::catalog::Connector

use bevy_ecs::name::Name;
use rig_ecs::commands::SlashCommand;
use rig_harness::prelude::*;
use rig_harness::rig_core::catalog::{Connector, ReasoningSupport};
use rig_harness::rig_core::providers::{
    chatgpt::{DEFAULT_MODEL, PROVIDER_NAME},
    registry::ConnectError,
};
use rig_harness::run::{RunStart, RunStartSystems};

pub mod defaults;
mod pick;

/// That `/login` is there to sign in with: [`LoginPlugin`](crate::login::LoginPlugin) runs.
#[derive(Resource)]
pub(crate) struct CanSignIn;

/// What the terminal view says in place of the model of an agent with none.
#[cfg(feature = "tui")]
pub(crate) fn no_model(sign_in: bool) -> &'static str {
    match sign_in {
        true => "no model: /login signs in, /model picks one",
        false => "no model: /model picks one",
    }
}
#[cfg(feature = "tui")]
mod tui;

/// Gives the agent the user talks to the model `--model` names, or no
/// model when the catalog lists none by that name, else the [`FirstPick`]
/// when it has none, and adds `/model`, `/effort` and `/cache`, each a picker
/// without arguments; with the `tui` feature, each agent's status line
/// shows its model, reasoning and cache retention settings.
#[derive(Default)]
pub struct ModelsPlugin;

impl Plugin for ModelsPlugin {
    fn build(&self, app: &mut App) {
        word_refusals(app);
        app.add_command(
            "model",
            "Pick the model, or set it with /model vendor/model",
            model,
        )
        .add_command(
            "effort",
            "Pick the reasoning setting, or set it with /effort <level> or /effort <n> tokens",
            effort,
        )
        .add_command(
            "cache",
            "Pick the prompt-cache retention, or set it with /cache <default|off|short|long|duration>",
            cache,
        )
        .init_resource::<TypedChoices>()
        .add_systems(First, choose_invoked_model);
        app.ensure_plugin(FirstPickPlugin);
        let relist = pick::relist.run_if(any_with_component::<pick::ModelList>);
        #[cfg(feature = "tui")]
        let relist = relist.before(rig_tui::ChoiceSystems);
        app.add_systems(Update, relist);
        #[cfg(feature = "tui")]
        tui::add(app);
    }
}

/// A choice `/model` offers besides the catalog's models, such as a router
/// that picks the model per request: spawn one. `/model <name>` runs its
/// `command`, and the picker lists it, before the catalog's models, by
/// `name`. Bevy's `Disabled` on the entity leaves it out.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Clone, Debug, Default)]
pub struct ModelItem {
    /// What `/model` takes for it, such as `router`.
    pub name: String,
    /// What the picker shows, such as `router  the cheapest model that fits`.
    pub label: String,
    /// The command line it runs, without the `/`, such as `route on`.
    pub command: String,
}

impl ModelItem {
    /// `/model name`, shown as `label`, runs `command`.
    pub fn new(
        name: impl Into<String>,
        label: impl Into<String>,
        command: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            label: label.into(),
            command: command.into(),
        }
    }
}

/// What a model or reasoning setting chosen with a command, `/model`,
/// `/effort` or their pickers, is in this run: [`ChoiceKind::ByUser`]
/// unless a front whose client owns the choice inserts
/// [`ChoiceKind::ForThisRun`], as ACP does, where the editor sets the
/// model of every session.
#[derive(Resource, Clone, Copy, Debug)]
pub struct TypedChoices(pub ChoiceKind);

impl Default for TypedChoices {
    fn default() -> Self {
        Self(ChoiceKind::ByUser)
    }
}

/// The model a run that names none starts on, in a home with no default:
/// the terminal view's, a headless run's or an editor's new session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FirstPick {
    /// A sign-in is still finding out which of its models the account
    /// offers: ask again once the [`Models`] changed.
    Checking,
    /// The first model that can be reached, by its reference.
    Model(String),
    /// None can be reached, with why when a saved key file cannot be read
    /// or a sign-in's models cannot be used.
    Nothing(Option<String>),
}

impl FirstPick {
    /// The first pick among `models`: [`Self::Checking`] while a sign-in
    /// is still asking its account; then the ChatGPT plan's default model
    /// when the account offers it; else the first model that can be
    /// reached, in the order [`Connector::reachable`] gives: a provider's
    /// with a key set or a sign-in's, in catalog order, then a local
    /// server's. A sign-in goes before keys because the user signed in
    /// within rig, while a key in the environment may be there for other
    /// tools.
    ///
    /// [`Connector::reachable`]: rig_harness::rig_core::catalog::Connector::reachable
    pub fn of(models: &Models) -> Self {
        use rig_harness::rig_core::catalog::ModelStatus;
        let statuses = models.0.statuses();
        if statuses
            .iter()
            .any(|(_, status)| *status == ModelStatus::Checking)
        {
            return Self::Checking;
        }
        let usable = statuses
            .iter()
            .filter(|(_, status)| *status == ModelStatus::Usable);
        usable
            .min_by_key(|(spec, _)| {
                spec.provider.vendor() != PROVIDER_NAME || spec.id != DEFAULT_MODEL
            })
            .map(|(spec, _)| Self::Model(spec.reference()))
            .unwrap_or_else(|| Self::Nothing(pick::unusable_reason_in(models, &statuses)))
    }
}

/// The system that gives the agent the user talks to the [`FirstPick`], in
/// `Update` after the run's start ends and before the agent loop: a front
/// that reads the agent's model in that frame orders itself after it.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FirstPickSystems;

/// Gives the agent the user talks to the [`FirstPick`] for this run once
/// the run's start is over, in [`FirstPickSystems`]. [`ModelsPlugin`] and
/// every front that sends the agent work without a person to pick, such
/// as print mode and ACP, add it, so the rule holds without the picker.
#[derive(Default)]
pub struct FirstPickPlugin;

impl Plugin for FirstPickPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<FirstPickSettled>()
            .configure_sets(
                Update,
                FirstPickSystems.after(RunStartSystems).before(AgentLoop),
            )
            .add_systems(
                Update,
                start_on_first_pick
                    .in_set(FirstPickSystems)
                    .run_if(resource_exists::<RunStart>),
            );
    }
}

/// Whether the first pick is settled for this run: given, found to be
/// nothing, or not needed because the agent has a model. A front that
/// answers with the agent's model, such as ACP's opening, waits for it
/// rather than deciding again.
#[derive(Resource, Default, Debug)]
pub struct FirstPickSettled(bool);

impl FirstPickSettled {
    /// Whether the first pick is settled.
    pub fn is_settled(&self) -> bool {
        self.0
    }
}

/// The agent's model when `--model` names none and neither the restored
/// session nor the saved default gave it one, nor a plugin that connects
/// it itself or labels its model, such as a router. It waits while a
/// sign-in checks its account or a turn runs; a model chosen meanwhile
/// stands.
fn start_on_first_pick(
    (start, invoked): (Res<RunStart>, Option<Res<Invoked>>),
    agents: MainAgentQuery,
    unchosen: Query<
        Has<ActiveTurn>,
        (
            Without<ModelChoice>,
            Without<ModelLabel>,
            Without<Connection>,
        ),
    >,
    models: Res<Models>,
    mut settled: ResMut<FirstPickSettled>,
    mut commands: Commands,
) {
    if settled.0 || !start.is_over() {
        return;
    }
    let Some(agent) = main_agent(&agents) else {
        return;
    };
    let named = invoked.is_some_and(|invoked| invoked.args.model.is_some());
    if !named && let Ok(busy) = unchosen.get(agent) {
        if busy {
            return;
        }
        match FirstPick::of(&models) {
            FirstPick::Checking => return,
            FirstPick::Model(model) => commands.trigger(SetModel {
                entity: agent,
                model,
                kind: ChoiceKind::ForThisRun,
            }),
            FirstPick::Nothing(_) => {}
        }
    }
    settled.0 = true;
}

/// On an agent: what its model is, when no [`ModelChoice`] says it, such
/// as `router` for a plugin that picks the model per request. The status
/// line shows it in place of the choice. It never changes in place.
#[derive(Component, Reflect, Clone, Debug, PartialEq, Eq)]
#[component(immutable)]
#[reflect(Component, Clone, Debug)]
pub struct ModelLabel(pub String);

/// The name of the command that saves a key or signs in.
const LOGIN: &str = "/login";

/// Suggest `/login` only when the command exists and takes this vendor.
fn no_key<'a>(
    models: &Connector,
    why: &ConnectError,
    mut slash: impl Iterator<Item = &'a Name>,
) -> Option<String> {
    let ConnectError::MissingKey { vendor, tried } = why else {
        return None;
    };
    let login = slash.any(|name| name.as_str() == LOGIN);
    let vendor: &str = vendor;
    let how = if login && vendor == PROVIDER_NAME {
        format!("sign in with /login {vendor} or ")
    } else if login && crate::login::keys::key_vendors(models).contains(&vendor) {
        format!("save one with /login {vendor} or ")
    } else {
        String::new()
    };
    let envs = tried
        .iter()
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>()
        .join(" or ");
    Some(format!("no key for `{vendor}`: {how}set {envs}"))
}

/// Has refused models worded by [`connect_wording`], unless the app chose
/// its own [`ConnectWording`].
pub(crate) fn word_refusals(app: &mut App) {
    (app.world_mut()).get_resource_or_insert_with(|| ConnectWording(connect_wording));
}

/// Words a missing key as `--model` does, for every model refused; other
/// errors keep their own text.
fn connect_wording(world: &World, why: &ConnectError) -> Option<String> {
    let models = world.get_resource::<Models>()?;
    let mut slash = world.try_query_filtered::<&Name, With<SlashCommand>>()?;
    no_key(&models.0, why, slash.iter(world))
}

/// Gives the agent the user talks to the model `--model` names, once the
/// session is restored and a remembered model given, so `--model` wins;
/// a turn the restored session continues ends first, as a model is not
/// changed under a running turn, and the agent is told so. A model the
/// catalog does not list, or one that does not connect, such as one with
/// no key, leaves the agent with none at once, even under a continued
/// turn, with one error notice naming the closest ones or why, and for a
/// missing key the `/login` that saves one, when there is one, or the
/// variable that holds it:
/// no request goes to a model nobody named.
fn choose_invoked_model(
    invoked: Option<Res<Invoked>>,
    (agents, busy, models): (MainAgentQuery, Query<Has<ActiveTurn>>, Res<Models>),
    (mut done, mut told): (Local<bool>, Local<bool>),
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
    slash: Query<&Name, With<SlashCommand>>,
) {
    if *done {
        return;
    }
    let model = invoked
        .as_ref()
        .and_then(|invoked| invoked.args.model.as_ref());
    let (Some(model), Some(agent)) = (model, main_agent(&agents)) else {
        *done = true;
        return;
    };
    let refused = match models.0.catalog().resolve(model) {
        Ok(found) => {
            let reference = found.spec.reference();
            models.0.connect(&reference).err().map(|why| {
                let why = no_key(&models.0, &why, slash.iter()).unwrap_or_else(|| why.to_string());
                format!("cannot use {reference}: {why}.")
            })
        }
        Err(why) => {
            let stop = if why.suggestions.is_empty() { "." } else { "" };
            Some(format!("{why}{stop}"))
        }
    };
    if let Some(why) = refused {
        *done = true;
        let mut picked = commands.entity(agent);
        picked.remove::<(ModelChoice, Connection, ModelRefused)>();
        let text = format!("--model: {why} No model is picked.");
        notices.write(Notice::error(agent, text));
        return;
    }
    if busy.get(agent).unwrap_or_default() {
        if !*told {
            let text = format!("--model {model} applies once the current turn ends.");
            notices.write(Notice::info(agent, text));
            *told = true;
        }
        return;
    }
    *done = true;
    commands.trigger(SetModel {
        entity: agent,
        model: model.clone(),
        kind: ChoiceKind::ForThisRun,
    });
}

/// `/model vendor/model` sets the agent's model, and `/model <name>` runs
/// the [`ModelItem`] of that name; without arguments, a picker lets the
/// user pick one.
fn model(
    In(args): In<CommandArgs>,
    items: Query<&ModelItem>,
    typed: Res<TypedChoices>,
    (models, chosen): (Res<Models>, Query<&ModelChoice>),
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    if args.args.is_empty() {
        let agent = args.agent;
        if let Some((items, selected)) =
            pick::model_items(&models, &items, Some(agent), &chosen, &mut notices)
        {
            let picker = Picker {
                items,
                selected,
                ..Picker::new("Model").for_agent(agent)
            };
            commands.spawn((picker, pick::ModelList));
        }
        return;
    }
    if let Some(item) = items.iter().find(|item| item.name == args.args.trim()) {
        commands.trigger(RunCommand::new(args.agent, item.command.clone()));
        return;
    }
    commands.trigger(SetModel {
        entity: args.agent,
        model: args.args,
        kind: typed.0,
    });
}

/// `/effort <setting>` sets the agent's reasoning setting, as its model
/// reads the text ([`ReasoningSupport::parse`]); without arguments, a
/// picker lets the user pick one. Refused without a model.
///
/// [`ReasoningSupport::parse`]: rig_harness::rig_core::catalog::ReasoningSupport::parse
fn effort(
    In(args): In<CommandArgs>,
    agents: Query<&Connection>,
    typed: Res<TypedChoices>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Ok(Connection { spec, .. }) = agents.get(args.agent) else {
        notices.write(Notice::error(
            args.agent,
            "Pick a model first: /model <vendor/model>.",
        ));
        return;
    };
    if args.args.is_empty() {
        pick::pick_effort(args.agent, spec, &mut commands);
        return;
    }
    match spec.reasoning.parse(&args.args) {
        Ok(reasoning) => {
            commands.trigger(SetReasoning {
                entity: args.agent,
                effort: ReasoningSetting(reasoning),
                kind: typed.0,
            });
        }
        Err(why) => {
            let why = format!("{}: {why}.", spec.display_name);
            notices.write(Notice::error(args.agent, why));
        }
    }
}

/// `/cache <setting>` sets the agent's prompt-cache retention, as its model
/// reads the text ([`ModelSpec::parse_cache`]); without arguments, a picker
/// lets the user pick one. Refused without a model.
///
/// [`ModelSpec::parse_cache`]: rig_harness::rig_core::catalog::ModelSpec::parse_cache
fn cache(
    In(args): In<CommandArgs>,
    agents: Query<(&Connection, Has<SpawnedBy>)>,
    typed: Res<TypedChoices>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Ok((Connection { spec, .. }, subagent)) = agents.get(args.agent) else {
        notices.write(Notice::error(
            args.agent,
            "Pick a model first: /model <vendor/model>.",
        ));
        return;
    };
    if args.args.is_empty() {
        pick::pick_cache(args.agent, spec, subagent, &mut commands);
        return;
    }
    match spec.parse_cache(&args.args) {
        Ok(cache) => {
            commands.trigger(SetCache {
                entity: args.agent,
                cache: CacheSetting(cache),
                kind: typed.0,
            });
        }
        Err(why) => {
            let why = format!("{}: {why}.", spec.display_name);
            notices.write(Notice::error(args.agent, why));
        }
    }
}

/// The text of the agent's reasoning setting as its connected model reads
/// it back, such as `high` for a budget the model calls that; without a
/// connection, as any model reads it.
pub(crate) fn effort_name(connection: Option<&Connection>, effort: ReasoningSetting) -> String {
    let any = ReasoningSupport::default();
    let reasoning = connection.map_or(&any, |connection| &connection.spec.reasoning);
    reasoning.name_of(effort.0)
}

#[cfg(test)]
mod tests;
