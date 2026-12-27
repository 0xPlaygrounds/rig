use std::fs;
use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_harness::harness_protocol::{Home, Invocation, SessionId};
use rig_harness::rig_core::catalog::Catalog;
use rig_harness_test_support::{
    Ended, Offline, app_in, collect, first_agent, log_ended, reply, run_until, scratch_home,
    scripted_models,
};

use super::defaults::DefaultsPlugin;
use super::*;
use crate::test_support::{ask_turn as ask, need, need_ok, notices as told, run_cmd};

/// Whether the `route` command ran.
#[derive(Resource, Default)]
struct Routed(bool);

/// An app choosing models, with a plugin's `router` choice whose command
/// is `route on`, and an agent.
fn routed() -> (App, Entity) {
    let mut app = App::new();
    app.add_plugins((AgentPlugin, ModelsPlugin))
        .init_resource::<Routed>()
        .add_command(
            "route",
            "Route each request",
            |_: In<CommandArgs>, mut routed: ResMut<Routed>| {
                routed.0 = true;
            },
        );
    let world = app.world_mut();
    world.spawn(ModelItem::new("router", "router  per request", "route on"));
    let agent = spawn_root(world, ()).id();
    (app, agent)
}

fn run(app: &mut App, agent: Entity, line: &str) {
    run_cmd(app.world_mut(), agent, line);
}

fn invoked_with_model(model: &str) -> App {
    let mut app = App::new();
    app.insert_resource(Invoked {
        args: Invocation {
            model: Some(model.to_owned()),
            ..Invocation::default()
        },
        terminal: false,
    })
    .add_plugins((AgentPlugin, ModelsPlugin));
    app
}

fn tell(app: &mut App) {
    collect::<Notice>(app);
}

#[test]
fn the_agent_starts_on_the_model_named_with_model() {
    let model = Model::from_stream_turns([reply("hi")]);
    let mut app = invoked_with_model("corpus-test/one");
    app.insert_resource(scripted_models([("corpus-test/one", &model)]));
    app.update();
    app.update();
    let world = app.world_mut();
    let chosen: Vec<String> = world
        .query::<&ModelChoice>()
        .iter(world)
        .map(|choice| choice.0.clone())
        .collect();
    assert_eq!(chosen, ["corpus-test/one"]);
}

#[test]
fn model_waits_for_the_turn_a_resumed_session_continues() {
    let model = Model::from_stream_turns([reply("hi")]);
    let mut app = invoked_with_model("corpus-test/one");
    app.insert_resource(scripted_models([("corpus-test/one", &model)]));
    tell(&mut app);
    // The continued turn, there before the first frame.
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    let turn = world.spawn(TurnOf(agent)).id();
    app.update();
    assert_eq!(
        told(&app),
        ["--model corpus-test/one applies once the current turn ends."]
    );
    assert_eq!(app.world().get::<ModelChoice>(agent), None);
    app.world_mut().entity_mut(turn).despawn();
    app.update();
    app.update();
    let chosen = app
        .world()
        .get::<ModelChoice>(agent)
        .map(|choice| choice.0.as_str());
    assert_eq!(chosen, Some("corpus-test/one"));
    let notices = told(&app);
    let waits = notices.iter().filter(|text| text.starts_with("--model "));
    assert_eq!(waits.count(), 1, "{notices:?}");
}

#[test]
fn an_unknown_model_given_with_model_leaves_the_agent_without_one() {
    let mut app = invoked_with_model("deepseek/deepseek-flsh");
    tell(&mut app);
    // The remembered model, as `[model]` gives it.
    app.add_systems(
        PostStartup,
        |agents: Query<Entity, With<Agent>>, mut commands: Commands| {
            for agent in &agents {
                let remembered = ModelChoice("deepseek/deepseek-flash".to_owned());
                commands.entity(agent).insert(remembered);
            }
        },
    );
    let agent = spawn_root(app.world_mut(), ()).id();
    app.update();
    app.update();
    let world = app.world();
    assert_eq!(world.get::<ModelChoice>(agent), None);
    assert!(world.get::<Connection>(agent).is_none());
    let notices = told(&app);
    let refused: Vec<&String> = notices
        .iter()
        .filter(|text| text.contains("deepseek-flsh"))
        .collect();
    assert_eq!(
        refused,
        [
            "--model: the catalog lists no model `deepseek/deepseek-flsh`; did you mean one \
          of `deepseek/deepseek-flash`, `deepseek/deepseek-v4-pro`? No model is picked."
        ],
        "{notices:?}"
    );
}

#[test]
fn an_unknown_model_keeps_the_current_one_and_says_so() {
    let (mut app, agent) = routed();
    let current = ModelChoice("deepseek/deepseek-flash".to_owned());
    app.world_mut().entity_mut(agent).insert(current.clone());
    run(&mut app, agent, "model deepseek/deepseek-flsh");
    let world = app.world();
    assert_eq!(world.get::<ModelChoice>(agent), Some(&current));
    // A refused command line is recalled, with why.
    let why: Vec<Option<&str>> = world
        .resource::<Messages<Recalled>>()
        .iter_current_update_messages()
        .map(|recalled| recalled.why.as_deref())
        .collect();
    assert_eq!(
        why,
        [Some(
            "Not picked: the catalog lists no model `deepseek/deepseek-flsh`; did you mean one \
              of `deepseek/deepseek-flash`, `deepseek/deepseek-v4-pro`? Still on \
              deepseek/deepseek-flash."
        )]
    );
}

#[test]
fn model_with_a_contributed_name_runs_its_command() {
    let (mut app, agent) = routed();
    run(&mut app, agent, "model router");
    assert!(app.world().resource::<Routed>().0);
    assert!(app.world().get::<ModelChoice>(agent).is_none());
}

#[cfg(feature = "tui")]
#[test]
fn the_picker_lists_contributed_choices_first_and_the_status_line_their_label() {
    let (mut app, agent) = routed();
    run(&mut app, agent, "model");
    let world = app.world_mut();
    let mut pickers = world.query::<&rig_harness::pick::Picker>();
    let items: Vec<_> = pickers
        .iter(world)
        .flat_map(|picker| picker.items.clone())
        .collect();
    let first = items.first().map(|item| item.command.as_str());
    assert_eq!(first, Some("route on"), "{items:?}");

    world.entity_mut(agent).insert((
        rig_tui::StatusItems::default(),
        ModelLabel("router".to_owned()),
    ));
    app.update();
    let shown = app.world().get::<rig_tui::StatusItems>(agent);
    let says = |text: &str| shown.is_some_and(|items| items.iter().any(|item| item.text == text));
    assert!(says("router"), "{shown:?}");
    app.world_mut().entity_mut(agent).remove::<ModelLabel>();
    app.update();
    let shown = app.world().get::<rig_tui::StatusItems>(agent);
    let says = |text: &str| shown.is_some_and(|items| items.iter().any(|item| item.text == text));
    assert!(says(no_model(false)), "{shown:?}");
}

/// What `[model]` of `settings.toml` holds before each test, with a
/// comment of the user's: a model no test chooses.
const SAVED: &str = "# mine\n[model]\ndefault = \"corpus-test/saved\" # kept\n";

/// An app in a scratch home named `name` whose saved default is `saved`,
/// choosing among scripted `corpus-test/saved` and `corpus-test/chosen`,
/// which answers as `chosen` does, with the defaults plugin and what
/// `setup` adds; `-m` names `invoked`. Its first frame ran; returns its
/// loop's wakes, the home and the agent.
fn remembering(
    name: &str,
    chosen: &Model<MockScript, MockRuntime>,
    (invoked, saved): (Option<&str>, Option<&str>),
    setup: impl FnOnce(&mut App),
) -> (App, Receiver<()>, Home, Entity) {
    let home = scratch_home(name);
    fs::create_dir_all(home.root()).ok();
    if let Some(saved) = saved {
        fs::write(home.settings(), saved).ok();
    }
    let saved = Model::from_stream_turns([reply("saved")]);
    let (mut app, wakes) = app_in(&home, &SessionId::generate());
    let served = [
        ("corpus-test/saved", &saved),
        ("corpus-test/chosen", chosen),
    ];
    app.insert_resource(scripted_models(served))
        .insert_resource(Invoked {
            args: Invocation {
                model: invoked.map(str::to_owned),
                ..Invocation::default()
            },
            terminal: false,
        })
        .add_plugins((AgentPlugin, SessionLogPlugin, ModelsPlugin, DefaultsPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    setup(&mut app);
    app.finish();
    app.update();
    let agent = first_agent(app.world_mut()).unwrap_or(Entity::PLACEHOLDER);
    app.update();
    (app, wakes, home, agent)
}

/// What `settings.toml` in `home` holds.
fn saved(home: &Home) -> String {
    fs::read_to_string(home.settings()).unwrap_or_default()
}

/// The model `agent` is on.
fn model_of(app: &App, agent: Entity) -> Option<&str> {
    let choice = app.world().get::<ModelChoice>(agent);
    choice.map(|choice| choice.0.as_str())
}

fn first_picker(world: &mut World) -> Option<rig_harness::pick::Picker> {
    world
        .query::<&rig_harness::pick::Picker>()
        .iter(world)
        .next()
        .cloned()
}

fn sonnet_remembering(
    name: &str,
    invoked: Option<&str>,
    saved: &str,
) -> (App, Receiver<()>, Home, Entity) {
    let model = Model::from_stream_turns([reply("hi")]);
    remembering(name, &model, (invoked, Some(saved)), |app| {
        app.insert_resource(sonnet(&model));
        tell(app);
    })
}

#[test]
fn a_model_named_with_model_is_used_for_that_run_only() {
    let chosen = Model::from_stream_turns([reply("hi")]);
    let (mut app, wakes, home, agent) = remembering(
        "defaults-flag",
        &chosen,
        (Some("corpus-test/chosen"), Some(SAVED)),
        |_| {},
    );
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(model_of(&app, agent), Some("corpus-test/chosen"));
    assert_eq!(chosen.request_count(), 1);
    assert_eq!(saved(&home), SAVED);
}

#[test]
fn a_headless_runs_automatic_pick_is_used_for_that_run_only() {
    use crate::print::AppHeadlessExt;

    let chosen = Model::from_stream_turns([reply("hi")]);
    let headless = |app: &mut App| {
        app.add_plugins(rig_harness::host::exit::ExitPlugin)
            .run_headless(Some("Hello.".to_owned()));
    };
    let (mut app, wakes, home, agent) =
        remembering("defaults-headless", &chosen, (None, None), headless);
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    let ended = &app.world().resource::<Ended>().0;
    assert!(
        matches!(ended.first(), Some(TurnOutcome::Answered(_))),
        "{ended:?}"
    );
    assert!(model_of(&app, agent).is_some());
    assert!(!home.settings().exists());
}

#[test]
fn a_model_picked_with_model_is_remembered_once_it_answered() {
    let chosen = Model::from_stream_turns([reply("hi")]);
    let (mut app, wakes, home, agent) =
        remembering("defaults-picked", &chosen, (None, Some(SAVED)), |_| {});
    assert!(model_of(&app, agent).is_some());
    run(&mut app, agent, "model corpus-test/chosen");
    app.update();
    assert_eq!(model_of(&app, agent), Some("corpus-test/chosen"));
    assert_eq!(saved(&home), SAVED, "not before it answered");
    ask(&mut app, &wakes, agent, "Hello.");
    let kept = saved(&home);
    assert!(
        kept.contains("default = \"corpus-test/chosen\" # kept"),
        "{kept}"
    );
    assert!(
        kept.starts_with("# mine\n"),
        "the user's comments stay: {kept}"
    );
}

#[test]
fn a_model_picked_with_model_is_not_remembered_while_it_fails() {
    let failure = MockStreamEvent::error("no credit");
    let chosen = Model::from_stream_turns([vec![failure], reply("hi")]);
    let (mut app, wakes, home, agent) =
        remembering("defaults-failed", &chosen, (None, Some(SAVED)), |_| {});
    run(&mut app, agent, "model corpus-test/chosen");
    ask(&mut app, &wakes, agent, "Hello.");
    let ended = &app.world().resource::<Ended>().0;
    assert!(
        matches!(ended.last(), Some(TurnOutcome::Failed(_))),
        "{ended:?}"
    );
    assert_eq!(saved(&home), SAVED);
    // Kept until it answers.
    ask(&mut app, &wakes, agent, "Again.");
    assert!(
        saved(&home).contains("\"corpus-test/chosen\""),
        "{}",
        saved(&home)
    );
}

#[test]
fn a_model_picked_while_a_turn_runs_is_not_remembered() {
    let chosen = Model::from_stream_turns([reply("hi")]);
    let (mut app, wakes, home, agent) = remembering(
        "defaults-busy",
        &chosen,
        (Some("corpus-test/chosen"), Some(SAVED)),
        |_| {},
    );
    // A turn runs, as one a resumed session continues.
    let turn = app.world_mut().spawn(TurnOf(agent)).id();
    assert!(app.world().get::<ActiveTurn>(agent).is_some());
    // Refused: a model is not changed under a running turn.
    run(&mut app, agent, "model corpus-test/chosen");
    app.world_mut().entity_mut(turn).despawn();
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(chosen.request_count(), 1);
    assert_eq!(saved(&home), SAVED);
}

#[test]
fn a_choice_the_next_model_for_this_run_replaces_is_not_remembered() {
    use rig_harness::rig_core::completion::Reasoning;

    let chosen = Model::from_stream_turns([reply("hi")]);
    let (mut app, wakes, home, agent) =
        remembering("defaults-replaced", &chosen, (None, Some(SAVED)), |_| {});
    run(&mut app, agent, "model corpus-test/chosen");
    // `/effort off` on the model just picked.
    let effort = ReasoningSetting(Some(Reasoning::Off));
    app.world_mut().trigger(SetSetting {
        entity: agent,
        setting: effort,
        kind: ChoiceKind::ByUser,
    });
    app.update();
    assert_eq!(app.world().get::<ReasoningSetting>(agent), Some(&effort));
    // Then the saved model again, for this run only, as `/login` switches.
    app.world_mut().trigger(SetModel {
        entity: agent,
        model: "corpus-test/saved".to_owned(),
        kind: ChoiceKind::ForThisRun,
    });
    app.update();
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(model_of(&app, agent), Some("corpus-test/saved"));
    assert_eq!(saved(&home), SAVED);
}

#[test]
fn a_model_put_on_an_agent_without_a_choice_is_never_remembered() {
    let chosen = Model::from_stream_turns([reply("hi")]);
    let (mut app, wakes, home, agent) =
        remembering("defaults-inserted", &chosen, (None, Some(SAVED)), |_| {});
    // As restoring a session or forking an agent does.
    let choice = ModelChoice("corpus-test/chosen".to_owned());
    app.world_mut().entity_mut(agent).insert(choice);
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(chosen.request_count(), 1);
    assert_eq!(saved(&home), SAVED);
}

#[test]
fn an_effort_picked_is_remembered_with_the_users_model_only() {
    let found = need_ok!(
        Catalog::builtin().resolve("deepseek/deepseek-flash"),
        "the catalog lists DeepSeek Flash"
    );
    let choices = found.spec.reasoning.choices();
    let level = need!(
        choices.iter().find(|choice| choice.reasoning.is_some()),
        "DeepSeek Flash has a reasoning level"
    );
    let effort = ReasoningSetting(level.reasoning);
    for (name, users) in [
        ("defaults-effort-own", true),
        ("defaults-effort-flag", false),
    ] {
        let model = Model::from_stream_turns([reply("hi")]);
        let (mut app, wakes, home, agent) = remembering(name, &model, (None, Some(SAVED)), |_| {});
        let saved_before = match users {
            true => "[model]\ndefault = \"deepseek/deepseek-flash\"\n",
            false => SAVED,
        };
        fs::write(home.settings(), saved_before).ok();
        // On DeepSeek as `--model` leaves an agent: not the user's choice.
        let connected = need!(rig_harness_test_support::connect(&model));
        let choice = ModelChoice("deepseek/deepseek-flash".to_owned());
        app.world_mut()
            .entity_mut(agent)
            .insert((connected, choice));
        app.world_mut().trigger(SetSetting {
            entity: agent,
            setting: effort,
            kind: ChoiceKind::ByUser,
        });
        app.update();
        assert_eq!(saved(&home), saved_before, "not before it answered");
        ask(&mut app, &wakes, agent, "Hello.");
        let kept = saved(&home);
        assert_eq!(kept != saved_before, users, "{name}: {kept}");
    }
}

/// `{vendor}/small`, scripted, and `{vendor}-locked/big`, whose provider
/// has no key.
fn one_without_a_key(vendor: &str) -> Option<Models> {
    use std::borrow::Cow;

    use rig_harness::rig_core::catalog::{ModelSpec, Transport};
    use rig_harness::rig_core::providers::registry::{ConnectError, ProviderId};

    let small = Model::from_stream_turns([reply("hi")]);
    let Models(mut connector) = scripted_models([(format!("{vendor}/small").as_str(), &small)]);
    let locked = format!("{vendor}-locked");
    let corp = ProviderId::declare(&locked).ok()?;
    connector
        .catalog_mut()
        .insert(ModelSpec::new(corp, "big").with_tools(true));
    connector.provide(corp, move |_: &ModelSpec, _: &Catalog, _: &Transport| {
        Err(ConnectError::MissingKey {
            vendor: locked.clone(),
            tried: vec![Cow::Borrowed("CORP_KEY")],
        })
    });
    Some(Models(connector))
}

/// Why each command line refused so far was refused.
fn recalled(app: &App) -> Vec<String> {
    let recalled = app.world().resource::<Messages<Recalled>>();
    let why = recalled.iter_current_update_messages();
    why.filter_map(|recalled| recalled.why.clone()).collect()
}

#[cfg(feature = "tui")]
#[test]
fn a_model_without_its_key_is_neither_listed_nor_offered_as_the_argument() {
    let models = need!(one_without_a_key("rig-models-corp"));
    let (mut app, agent) = routed();
    app.insert_resource(models);
    let input = (rig_tui::Editor::default(), rig_tui::MainEditor);
    let input = app.world_mut().spawn(input).id();
    if let Some(mut input) = app.world_mut().get_mut::<rig_tui::Editor>(input) {
        input.set("/model rig");
    }
    app.update();
    run(&mut app, agent, "model");
    let world = app.world_mut();
    let mut pickers = world.query::<&rig_harness::pick::Picker>();
    let commands: Vec<String> = pickers
        .iter(world)
        .flat_map(|picker| picker.items.iter().map(|item| item.command.clone()))
        .collect();
    assert_eq!(commands, ["route on", "model rig-models-corp/small"]);
    let mut completions = world.query::<&rig_tui::CompletionSource>();
    let offered: Vec<String> = completions
        .iter(world)
        .flat_map(|completion| completion.candidates.iter().map(|item| item.text.clone()))
        .collect();
    assert_eq!(offered, ["router", "rig-models-corp/small"]);
}

#[test]
fn the_picker_lists_the_agents_model_first_with_why_it_cannot_be_used() {
    let models = need!(one_without_a_key("rig-models-gone"));
    let (mut app, agent) = routed();
    app.insert_resource(models);
    // As a resumed session whose key is gone has it.
    let current = ModelChoice("rig-models-gone-locked/big".to_owned());
    app.world_mut().entity_mut(agent).insert(current);
    run(&mut app, agent, "model");
    let picker = first_picker(app.world_mut());
    let rows: Vec<(&str, Option<&str>)> = picker
        .iter()
        .flat_map(|picker| &picker.items)
        .map(|item| (item.label.as_str(), item.detail.as_deref()))
        .collect();
    assert_eq!(
        rows,
        [
            ("router  per request", None),
            (
                "rig-models-gone-locked/big  big  (no key: set CORP_KEY)",
                Some("current")
            ),
            ("rig-models-gone/small  small  (no key needed)", None),
        ]
    );
    assert_eq!(picker.map(|picker| picker.selected), Some(1));
}

#[test]
fn with_no_model_to_use_the_picker_says_how_to_get_one() {
    use rig_harness::rig_core::catalog::Connector;

    let mut app = App::new();
    app.add_plugins((AgentPlugin, ModelsPlugin))
        .insert_resource(Models(Connector::new(Catalog::default())));
    let agent = spawn_root(app.world_mut(), ()).id();
    run(&mut app, agent, "model");
    assert_eq!(
        recalled(&app),
        [
            "No model can be used now: export a provider's API key, such as OPENAI_API_KEY, \
          sign in with /login, or name a local server with OLLAMA_API_BASE_URL."
        ]
    );
    let world = app.world_mut();
    let mut pickers = world.query::<&rig_harness::pick::Picker>();
    assert_eq!(pickers.iter(world).count(), 0);
}

#[test]
fn model_picker_reports_unreadable_saved_key_reason() {
    use rig_harness::rig_core::catalog::{Connector, ModelSpec, Transport};
    use rig_harness::rig_core::providers::registry::{ConnectError, ProviderId};

    let mut connector = Connector::new(Catalog::default());
    let corp = need_ok!(ProviderId::declare("rig-models-unreadable-key"));
    connector
        .catalog_mut()
        .insert(ModelSpec::new(corp, "big").with_tools(true));
    let reason = "cannot read the saved API key /tmp/key.json: bad json";
    connector.provide(corp, move |_: &ModelSpec, _: &Catalog, _: &Transport| {
        Err(ConnectError::Provider(reason.to_owned()))
    });
    let mut app = App::new();
    app.add_plugins((AgentPlugin, ModelsPlugin))
        .insert_resource(Models(connector));
    let agent = spawn_root(app.world_mut(), ()).id();
    run(&mut app, agent, "model");
    assert_eq!(
        recalled(&app),
        [format!("No model can be used now: {reason}.")]
    );
}

#[test]
fn checking_model_does_not_mask_concrete_unusable_reason() {
    use rig_harness::rig_core::catalog::{Connector, ModelSpec, ModelStatus, SignIn, Transport};
    use rig_harness::rig_core::providers::registry::{ConnectError, ProviderId};
    use rig_harness::rig_core::serve::ErasedHandler;

    struct MixedSignIn {
        checking: ProviderId,
        broken: ProviderId,
    }

    impl SignIn for MixedSignIn {
        fn handler(
            &self,
            spec: &ModelSpec,
            _: &Transport,
        ) -> Option<Result<ErasedHandler, ConnectError>> {
            (spec.provider == self.checking || spec.provider == self.broken).then(|| {
                Err(ConnectError::Provider(
                    "account service unreachable".to_owned(),
                ))
            })
        }

        fn plan(&self, spec: &ModelSpec) -> Option<&'static str> {
            (spec.provider == self.checking || spec.provider == self.broken).then_some("Account")
        }

        fn offers(&self, spec: &ModelSpec, _: &Transport) -> ModelStatus {
            if spec.provider == self.checking {
                ModelStatus::Checking
            } else {
                ModelStatus::Unavailable("account service unreachable".to_owned())
            }
        }
    }

    let checking = need_ok!(ProviderId::declare("rig-models-checking-mixed"));
    let broken = need_ok!(ProviderId::declare("rig-models-broken-mixed"));

    let mut connector = Connector::new(Catalog::default());
    for (vendor, name, id) in [
        (checking, "rig-models-checking-mixed", "pending"),
        (broken, "rig-models-broken-mixed", "down"),
    ] {
        connector
            .catalog_mut()
            .insert(ModelSpec::new(vendor, id).with_tools(true));
        connector.provide(vendor, move |_: &ModelSpec, _: &Catalog, _: &Transport| {
            Err(ConnectError::MissingKey {
                vendor: name.to_owned(),
                tried: vec![],
            })
        });
    }
    connector.add_sign_in(MixedSignIn { checking, broken });

    let models = Models(connector);
    assert_eq!(FirstPick::of(&models), FirstPick::Checking);
    assert_eq!(
        pick::unusable_reason(&models).as_deref(),
        Some("account service unreachable")
    );
    assert_eq!(
        pick::nothing_usable(&models),
        "No model can be used now: account service unreachable."
    );
}

#[test]
fn a_model_without_its_key_keeps_the_current_one_connected() {
    let models = need!(one_without_a_key("rig-models-keyless"));
    let (mut app, agent) = routed();
    app.insert_resource(models);
    let current = ModelChoice("rig-models-keyless/small".to_owned());
    app.world_mut().entity_mut(agent).insert(current.clone());
    app.update();
    assert!(app.world().get::<Connection>(agent).is_some());
    run(&mut app, agent, "model rig-models-keyless-locked/big");
    assert_eq!(
        recalled(&app),
        ["Cannot use rig-models-keyless-locked/big: no key for \
              `rig-models-keyless-locked`: set `CORP_KEY`. Still on \
              rig-models-keyless/small."]
    );
    app.update();
    let world = app.world();
    assert_eq!(world.get::<ModelChoice>(agent), Some(&current));
    let connected = world.get::<Connection>(agent);
    let connected = connected.map(|connection| connection.spec.reference());
    assert_eq!(connected.as_deref(), Some("rig-models-keyless/small"));
    assert!(world.get::<ModelRefused>(agent).is_none());
}

/// For each [`ModelRefused`] inserted, whether its notice was written first.
#[derive(Resource, Default)]
struct NoticeFirst(Vec<bool>);

/// `/model`, a model restored or set by a plugin and the agent's own model
/// chosen again say what `--model` says of a missing key, with or without
/// `/login`, and a refusal stored on the agent was written as a notice first.
#[test]
fn a_model_without_its_key_is_refused_in_the_words_of_model_everywhere() {
    for (login, how) in [
        (
            true,
            "no key for `openai`: save one with /login openai or set `OPENAI_API_KEY`.",
        ),
        (false, "no key for `openai`: set `OPENAI_API_KEY`."),
    ] {
        let (reference, models) = need!(builtin_without_a_key("openai", "OPENAI_API_KEY"));
        let (mut app, agent) = routed();
        app.insert_resource(models)
            .init_resource::<NoticeFirst>()
            .add_observer(
                |added: On<Insert<ModelRefused>>,
                 refused: Query<&ModelRefused>,
                 notices: Res<Messages<Notice>>,
                 mut first: ResMut<NoticeFirst>| {
                    let written = refused.get(added.entity).is_ok_and(|refused| {
                        (notices.iter_current_update_messages())
                            .any(|notice| notice.text == refused.0)
                    });
                    first.0.push(written);
                },
            );
        if login {
            let login = |_: In<rig_ecs::commands::NoArgs>| {};
            app.add_command("login", "Sign in", login);
        }
        run(&mut app, agent, &format!("model {reference}"));
        let said = format!("Cannot use {reference}: {how}");
        assert_eq!(recalled(&app), std::slice::from_ref(&said));

        let world = app.world_mut();
        world
            .entity_mut(agent)
            .insert(ModelChoice(reference.clone()));
        world.flush();
        let refused = Some(ModelRefused(said));
        assert_eq!(world.get::<ModelRefused>(agent), refused.as_ref());

        world.entity_mut(agent).remove::<ModelRefused>();
        run(&mut app, agent, &format!("model {reference}"));
        let world = app.world();
        assert_eq!(world.get::<ModelRefused>(agent), refused.as_ref());
        assert_eq!(world.resource::<NoticeFirst>().0, [true, true]);
    }
}

/// `LoginPlugin` alone words a missing key, naming itself, and a wording
/// the app set first stays, whichever plugins run.
#[test]
fn login_alone_words_a_missing_key_and_an_apps_own_wording_stays() {
    fn mine(_: &World, _: &ConnectError) -> Option<String> {
        Some("mine".to_owned())
    }
    for own in [false, true] {
        let (reference, models) = need!(builtin_without_a_key("openai", "OPENAI_API_KEY"));
        let home = scratch_home("models-login-wording");
        let (mut app, _) = app_in(&home, &SessionId::generate());
        app.insert_resource(models);
        if own {
            app.insert_resource(ConnectWording(mine));
        }
        app.add_plugins(AgentPlugin);
        if own {
            app.add_plugins(ModelsPlugin);
        }
        app.add_plugins(crate::login::LoginPlugin);
        let world = app.world_mut();
        let agent = spawn_root(world, ()).id();
        world
            .entity_mut(agent)
            .insert(ModelChoice(reference.clone()));
        world.flush();
        let how = if own {
            "mine"
        } else {
            "no key for `openai`: save one with /login openai or set `OPENAI_API_KEY`"
        };
        assert_eq!(
            world.get::<ModelRefused>(agent),
            Some(&ModelRefused(format!("Cannot use {reference}: {how}.")))
        );
        fs::remove_dir_all(home.root()).ok();
    }
}

#[test]
fn a_model_without_its_key_given_with_model_leaves_the_agent_without_one() {
    let models = need!(one_without_a_key("rig-models-flag"));
    let mut app = invoked_with_model("rig-models-flag-locked/big");
    app.insert_resource(models);
    tell(&mut app);
    // The remembered model, as `[model]` gives it.
    app.add_systems(
        PostStartup,
        |agents: Query<Entity, With<Agent>>, mut commands: Commands| {
            for agent in &agents {
                let remembered = ModelChoice("rig-models-flag/small".to_owned());
                commands.entity(agent).insert(remembered);
            }
        },
    );
    let agent = spawn_root(app.world_mut(), ()).id();
    app.update();
    app.update();
    let world = app.world();
    assert_eq!(world.get::<ModelChoice>(agent), None);
    assert!(world.get::<Connection>(agent).is_none());
    assert_eq!(
        told(&app),
        [
            "--model: cannot use rig-models-flag-locked/big: no key for \
              `rig-models-flag-locked`: set `CORP_KEY`. No model is picked."
        ]
    );
}

#[test]
fn a_model_without_its_key_given_with_model_names_the_login_command_when_there_is_one() {
    let told = |vendor: &str, env: &'static str, login: bool| {
        let Some((reference, models)) = builtin_without_a_key(vendor, env) else {
            return Vec::new();
        };
        let mut app = App::new();
        app.insert_resource(Invoked {
            args: Invocation {
                model: Some(reference),
                ..Invocation::default()
            },
            terminal: false,
        })
        .insert_resource(models)
        .add_plugins((AgentPlugin, ModelsPlugin));
        if login {
            // `/login` as `LoginPlugin` registers it, after `ModelsPlugin`.
            let login = |_: In<rig_ecs::commands::NoArgs>| {};
            app.add_command("login", "Sign in", login);
        }
        tell(&mut app);
        spawn_root(app.world_mut(), ());
        app.update();
        told(&app)
    };
    let says = |told: &[String], what: &str| told.iter().any(|text| text.contains(what));
    let chatgpt = told("chatgpt", "CHATGPT_ACCESS_TOKEN", true);
    assert!(
        says(
            &chatgpt,
            "no key for `chatgpt`: sign in with /login chatgpt or set `CHATGPT_ACCESS_TOKEN`."
        ),
        "{chatgpt:?}"
    );
    let openai = told("openai", "OPENAI_API_KEY", true);
    assert!(
        says(
            &openai,
            "no key for `openai`: save one with /login openai or set `OPENAI_API_KEY`."
        ),
        "{openai:?}"
    );
    let no_login = told("chatgpt", "CHATGPT_ACCESS_TOKEN", false);
    assert!(
        says(
            &no_login,
            "no key for `chatgpt`: set `CHATGPT_ACCESS_TOKEN`. No model is picked."
        ),
        "{no_login:?}"
    );
    for text in chatgpt.iter().chain(&openai).chain(&no_login) {
        assert!(!text.contains("ConnectOptions"), "{text}");
    }
}

/// The built-in catalog, with `vendor`'s models refusing to connect for
/// want of the key `env` holds; and one of them.
fn builtin_without_a_key(vendor: &str, env: &'static str) -> Option<(String, Models)> {
    use std::borrow::Cow;

    use rig_harness::rig_core::catalog::{Connector, ModelSpec, Transport};
    use rig_harness::rig_core::providers::registry::{ConnectError, ProviderId};

    let mut connector = Connector::new(Catalog::builtin().clone());
    let reference = connector
        .catalog()
        .iter()
        .find(|spec| spec.provider.vendor() == vendor && spec.tools)?
        .reference();
    let owned = vendor.to_owned();
    connector.provide(
        ProviderId::catalog(vendor)?,
        move |_: &ModelSpec, _: &Catalog, _: &Transport| {
            Err(ConnectError::MissingKey {
                vendor: owned.clone(),
                tried: vec![Cow::Borrowed(env)],
            })
        },
    );
    Some((reference, Models(connector)))
}

#[cfg(feature = "tui")]
#[test]
fn the_model_picker_opens_on_the_agents_model_and_says_it_is_current() {
    let model = Model::from_stream_turns([reply("hi")]);
    let (mut app, agent) = routed();
    let served = [("corpus-test/one", &model), ("corpus-test/two", &model)];
    app.insert_resource(scripted_models(served));
    let choice = ModelChoice("corpus-test/two".to_owned());
    app.world_mut().entity_mut(agent).insert(choice);
    run(&mut app, agent, "model");
    let picker = first_picker(app.world_mut());
    let selected = picker
        .as_ref()
        .and_then(|picker| picker.items.get(picker.selected));
    assert_eq!(
        selected.map(|item| (item.command.as_str(), item.detail.as_deref())),
        Some(("model corpus-test/two", Some("current")))
    );
    let marked = picker.as_ref().map(|picker| {
        picker
            .items
            .iter()
            .filter(|item| item.detail.is_some())
            .count()
    });
    assert_eq!(marked, Some(1));
}

/// The catalog's own models, each refusing HTTP but Claude Sonnet 4.5,
/// which takes a reasoning budget and no effort level, answered by `model`.
fn sonnet(model: &Model<MockScript, MockRuntime>) -> Models {
    use rig_core::catalog::{Connector, ModelSpec, Transport};
    use rig_core::http_client::DynHttpClient;
    use rig_core::operation::Completion;
    use rig_core::providers::registry::ProviderId;
    use rig_core::serve::ErasedHandler;
    use rig_core::serve::adapters::ModelAdapter;

    let mut connector = Connector::new(Catalog::builtin().clone());
    connector.wrap_http(|_| DynHttpClient::new(Offline));
    let model = model.clone();
    if let Some(anthropic) = ProviderId::catalog("anthropic") {
        connector.provide(
            anthropic,
            move |spec: &ModelSpec, _: &Catalog, _: &Transport| {
                let model = ModelAdapter::<Completion>::new(spec.reference(), model.clone());
                Ok(ErasedHandler::new(model))
            },
        );
    }
    Models(connector)
}

/// `[model]` naming Claude Sonnet 4.5.
const HAIKU: &str = "[model]\ndefault = \"anthropic/claude-haiku-4-5\"\n";

#[test]
fn an_effort_level_in_settings_is_its_budget_on_a_model_that_takes_a_budget() {
    use rig_harness::rig_core::completion::Reasoning;

    let saved = format!("{HAIKU}effort = \"high\"\n");
    let (app, _, _, agent) = sonnet_remembering("defaults-budget-level", None, &saved);
    assert_eq!(model_of(&app, agent), Some("anthropic/claude-haiku-4-5"));
    let high = ReasoningSetting(Some(Reasoning::Budget { tokens: 16384 }));
    assert_eq!(app.world().get::<ReasoningSetting>(agent), Some(&high));
    let notices = told(&app);
    assert!(
        !notices.iter().any(|text| text.contains("Reasoning")),
        "{notices:?}"
    );
}

/// An app on Claude Sonnet 4.5 from `[model]`, answering `turns` times,
/// whose notices are [`Told`].
fn on_sonnet(name: &str, turns: usize) -> (App, Receiver<()>, Home, Entity) {
    let model = Model::from_stream_turns((0..turns).map(|_| reply("hi")));
    remembering(name, &model, (None, Some(HAIKU)), |app| {
        app.insert_resource(sonnet(&model));
        tell(app);
    })
}

#[test]
fn an_effort_in_settings_the_model_does_not_take_is_reset_out_loud() {
    let written = format!("{HAIKU}effort = \"xhigh\"\n");
    let (app, _, home, agent) = sonnet_remembering("defaults-budget-xhigh", None, &written);
    assert_eq!(
        app.world().get::<ReasoningSetting>(agent),
        Some(&ReasoningSetting(None))
    );
    let notices = told(&app);
    let reset = notices.iter().filter(|text| {
        text.starts_with("Reasoning reset to default: the reasoning settings are default, off, low")
            && text.ends_with("not `xhigh`.")
    });
    assert_eq!(reset.count(), 1, "{notices:?}");
    assert_eq!(saved(&home), written, "the file is left as written");
}

#[test]
fn an_effort_level_picked_on_a_budget_model_is_saved_by_its_name() {
    let (mut app, wakes, home, agent) = on_sonnet("defaults-budget-picked", 1);
    run(&mut app, agent, "effort high");
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(saved(&home), format!("{HAIKU}effort = \"high\"\n"));
}

#[test]
fn an_effort_picked_is_kept_by_its_name_on_the_next_model() {
    use rig_harness::rig_core::completion::{Effort, Reasoning};

    // Fable 5 takes levels only; Sonnet 4.6 takes levels and budgets.
    for next in ["anthropic/claude-fable-5", "anthropic/claude-sonnet-4-6"] {
        let (mut app, wakes, home, agent) = on_sonnet("defaults-budget-switched", 2);
        run(&mut app, agent, "effort high");
        ask(&mut app, &wakes, agent, "Hello.");
        run(&mut app, agent, &format!("model {next}"));
        app.update();
        let high = ReasoningSetting(Some(Reasoning::Effort(Effort::High)));
        assert_eq!(
            app.world().get::<ReasoningSetting>(agent),
            Some(&high),
            "{next}"
        );
        ask(&mut app, &wakes, agent, "Again.");
        let saved_now = format!("[model]\ndefault = \"{next}\"\neffort = \"high\"\n");
        assert_eq!(saved(&home), saved_now);
        let notices = told(&app);
        assert!(
            !notices.iter().any(|text| text.contains("reset")),
            "{notices:?}"
        );
    }
}

#[test]
fn an_effort_that_refuses_the_run_is_not_also_reset() {
    for typo in ["hihg", "HIGHH", "4096 token"] {
        let written = format!("{HAIKU}effort = \"{typo}\"\n");
        let (app, _, _, _) = sonnet_remembering("defaults-budget-typo", None, &written);
        let notices = told(&app);
        assert!(
            !notices.iter().any(|text| text.contains("reset")),
            "{notices:?}"
        );
    }
}

#[test]
fn an_effort_in_tokens_is_taken_and_saved() {
    use rig_harness::rig_core::completion::Reasoning;

    let (mut app, wakes, home, agent) = on_sonnet("defaults-budget-tokens", 1);
    run(&mut app, agent, "effort 4096 tokens");
    let notices = told(&app);
    assert!(
        !notices
            .iter()
            .any(|text| text.contains("reasoning settings")),
        "{notices:?}"
    );
    let budget = ReasoningSetting(Some(Reasoning::Budget { tokens: 4096 }));
    assert_eq!(app.world().get::<ReasoningSetting>(agent), Some(&budget));
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(saved(&home), format!("{HAIKU}effort = \"4096 tokens\"\n"));
}

#[test]
fn an_effort_no_setting_is_named_refuses_the_run() {
    let mut app = App::new();
    app.insert_resource(rig_harness::settings::Settings::from_toml(
        "[model]\ndefault = \"x/y\"\neffort = \"hihg\"\n",
    ))
    .add_plugins(DefaultsPlugin);
    let settings = app.world().resource::<rig_harness::settings::Settings>();
    let problems = settings.problems().join("\n");
    assert!(
        problems.contains("[model]") && problems.contains("hihg"),
        "{problems}"
    );
}

/// A hand-written `effort` with no `default` reaches the model `--model`
/// names.
#[test]
fn an_effort_without_a_default_reaches_the_model_named_with_model() {
    use rig_harness::rig_core::completion::Reasoning;
    let (mut app, wakes, _, agent) = sonnet_remembering(
        "defaults-effort-no-default",
        Some("anthropic/claude-haiku-4-5"),
        "[model]\neffort = \"high\"\n",
    );
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(model_of(&app, agent), Some("anthropic/claude-haiku-4-5"));
    let high = ReasoningSetting(Some(Reasoning::Budget { tokens: 16384 }));
    assert_eq!(app.world().get::<ReasoningSetting>(agent), Some(&high));
}

#[test]
fn cache_command_picks_sets_refuses_and_remembers_retention() {
    use rig_harness::rig_core::completion::CacheRetention;

    // `/cache` without args opens a picker listing default, off, short, long.
    let (mut app, wakes, home, agent) = on_sonnet("defaults-cache-picker", 3);
    run(&mut app, agent, "cache");
    let picker = first_picker(app.world_mut());
    assert!(picker.is_some());
    if let Some(picker) = picker {
        let commands: Vec<&str> = picker
            .items
            .iter()
            .map(|item| item.command.as_str())
            .collect();
        assert_eq!(
            commands,
            ["cache default", "cache off", "cache short", "cache long"]
        );
    }

    // `/cache 5m` resolves to Short and persists once the turn answers.
    run(&mut app, agent, "cache 5m");
    assert_eq!(
        app.world().get::<CacheSetting>(agent),
        Some(&CacheSetting(Some(CacheRetention::Short)))
    );
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(
        saved(&home),
        format!("{HAIKU}effort = \"default\"\ncache = \"short\"\n")
    );

    // `/cache default` resets to None and updates the existing `cache` key.
    run(&mut app, agent, "cache default");
    assert_eq!(
        app.world().get::<CacheSetting>(agent),
        Some(&CacheSetting(None))
    );
    ask(&mut app, &wakes, agent, "Again.");
    assert_eq!(
        saved(&home),
        format!("{HAIKU}effort = \"default\"\ncache = \"default\"\n")
    );

    // Invalid `/cache` argument recalls the command with the valid choices.
    run(&mut app, agent, "cache 30m");
    let refused = recalled(&app);
    assert!(
        refused
            .iter()
            .any(|text| text.contains("cache settings") && text.contains("30m")),
        "{refused:?}"
    );
}

#[test]
fn fast_command_picks_sets_and_refuses() {
    let (mut app, _, _, agent) = on_sonnet("fast", 1);
    let fast = |app: &App| app.world().get::<FastSetting>(agent).copied();
    assert_eq!(fast(&app), Some(FastSetting(false)));
    run(&mut app, agent, "fast");
    let commands = first_picker(app.world_mut()).map(|picker| {
        let items = picker.items.iter();
        items.map(|item| item.command.clone()).collect::<Vec<_>>()
    });
    assert_eq!(
        commands,
        Some(vec!["fast on".to_owned(), "fast off".to_owned()])
    );
    run(&mut app, agent, "fast on");
    assert_eq!(fast(&app), Some(FastSetting(true)));
    run(&mut app, agent, "fast maybe");
    assert_eq!(fast(&app), Some(FastSetting(true)));
    let refused = recalled(&app);
    assert!(
        refused.iter().any(|text| text.contains("not `maybe`")),
        "{refused:?}"
    );
    run(&mut app, agent, "fast off");
    assert_eq!(fast(&app), Some(FastSetting(false)));
}

#[test]
fn a_saved_cache_setting_is_applied_and_invalid_settings_refuse_the_run() {
    use rig_harness::rig_core::completion::CacheRetention;

    let (mut app, wakes, _, agent) = sonnet_remembering(
        "defaults-cache-saved",
        None,
        &format!("{HAIKU}cache = \"off\"\n"),
    );
    ask(&mut app, &wakes, agent, "Hello.");
    assert_eq!(
        app.world().get::<CacheSetting>(agent),
        Some(&CacheSetting(Some(CacheRetention::None)))
    );

    let mut bad = App::new();
    bad.insert_resource(rig_harness::settings::Settings::from_toml(
        "[model]\ndefault = \"x/y\"\ncache = \"bogus\"\n",
    ))
    .add_plugins(DefaultsPlugin);
    let settings = bad.world().resource::<rig_harness::settings::Settings>();
    let problems = settings.problems().join("\n");
    assert!(
        problems.contains("[model]") && problems.contains("bogus"),
        "{problems}"
    );
}
