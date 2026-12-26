use std::fs;

use rig_harness::harness_protocol::{Home, Invocation};
use rig_harness::host::launcher::Invoked;
use rig_harness::pick::{Chosen, Highlighted, Pick, PickPreview, Ticked};
use rig_harness::rig_ecs::inbox::Recalled;
use rig_harness::services::RigHome;
use rig_harness_test_support::scratch_home;

use super::*;
use crate::test_support::need;

const SESSIONS: &str = "rig_basics::sessions::SessionsPlugin";
const FORKS: &str = "rig_basics::sessions::forks::ForksPlugin";
const LATER: &str = "Later, at the next start";
const KEEP: &str = "Keep editing";

/// Every notice written so far, and why each refused line was.
#[derive(Resource, Default)]
struct Told(Vec<String>);

/// A `/plugins` test harness over a scratch home, app, and root agent.
struct PluginsSession {
    home: Home,
    app: App,
    agent: Entity,
}

impl PluginsSession {
    fn new(name: &str) -> Self {
        Self::custom(name, None, true, crate::reload::ReloadPlugin, |_| {})
    }

    fn with_settings(name: &str, toml: &str) -> Self {
        Self::custom(name, Some(toml), true, crate::reload::ReloadPlugin, |_| {})
    }

    fn custom(
        name: &str,
        toml: Option<&str>,
        terminal: bool,
        rebuild: impl Plugin,
        add: impl FnOnce(&mut App),
    ) -> Self {
        let home = scratch_home(name);
        if let Some(toml) = toml {
            fs::create_dir_all(home.root()).ok();
            fs::write(home.settings(), toml).ok();
        }
        let mut app = App::new();
        app.add_plugins((
            rig_harness::rig_ecs::AgentPlugin,
            rig_harness::pick::PickPlugin,
            PluginsPlugin,
        ))
        .add_plugins(rebuild)
        .insert_resource(RigHome(home.clone()))
        .insert_resource(Invoked {
            args: Invocation::default(),
            terminal,
        })
        .init_resource::<Told>()
        .add_systems(
            Last,
            |mut notices: MessageReader<Notice>,
             mut refused: MessageReader<Recalled>,
             mut told: ResMut<Told>| {
                told.0
                    .extend(notices.read().map(|notice| notice.text.clone()));
                told.0
                    .extend(refused.read().filter_map(|line| line.why.clone()));
            },
        );
        add(&mut app);
        let agent = spawn_root(app.world_mut(), ()).id();
        Self { home, app, agent }
    }

    fn open(&mut self) {
        self.run("plugins");
    }

    fn open_picker(&mut self) -> Option<(Entity, Picker)> {
        self.open();
        self.picker()
    }

    fn choose_shown(&mut self, label: &str) -> Option<Picker> {
        let (entity, shown) = self.picker()?;
        self.choose(entity, &shown, label);
        Some(shown)
    }

    fn leave(&mut self, list: Entity, choice: &str) -> Option<Picker> {
        self.cancel(list);
        self.choose_shown(choice)
    }

    fn run(&mut self, line: &str) {
        let world = self.app.world_mut();
        world.trigger(RunCommand::new(self.agent, line.to_owned()));
        world.flush();
        self.app.update();
    }

    fn picker(&mut self) -> Option<(Entity, Picker)> {
        let world = self.app.world_mut();
        let mut pickers = world.query::<(Entity, &Picker)>();
        let open: Vec<(Entity, Picker)> = pickers
            .iter(world)
            .map(|(entity, picker)| (entity, picker.clone()))
            .collect();
        match open.as_slice() {
            [one] => Some(one.clone()),
            _ => None,
        }
    }

    fn picker_of(&self, list: Entity) -> Picker {
        self.app
            .world()
            .get::<Picker>(list)
            .cloned()
            .unwrap_or_default()
    }

    fn tick(&mut self, list: Entity, on: &[&str], off: &[&str]) {
        self.tick_unseen(list, on, off);
        self.app.update();
    }

    fn tick_unseen(&mut self, list: Entity, on: &[&str], off: &[&str]) {
        let Some(shown) = self.app.world().get::<Picker>(list).cloned() else {
            return;
        };
        let ticked = (shown.items.iter().enumerate())
            .filter(|(_, item)| {
                on.contains(&item.label.as_str())
                    || item.checked && !off.contains(&item.label.as_str())
            })
            .map(|(index, _)| index)
            .collect();
        self.app.world_mut().entity_mut(list).insert(Ticked(ticked));
    }

    fn pick(&mut self, entity: Entity, chosen: Option<Chosen>) {
        let world = self.app.world_mut();
        world.trigger(Pick::person(entity, chosen));
        world.flush();
        self.app.update();
    }

    fn choose(&mut self, entity: Entity, shown: &Picker, label: &str) {
        self.pick(entity, at(shown, label).map(Chosen::item));
    }

    fn cancel(&mut self, entity: Entity) {
        self.pick(entity, None);
    }

    fn highlight(&mut self, entity: Entity, row: usize) {
        self.app
            .world_mut()
            .entity_mut(entity)
            .insert(Highlighted(row));
        self.app.update();
    }

    fn settings(&self) -> String {
        fs::read_to_string(self.home.settings()).unwrap_or_default()
    }

    fn preview(&self, picker: Entity) -> String {
        match self.app.world().get::<PickPreview>(picker) {
            Some(PickPreview::Text(text)) => text.clone(),
            _ => String::new(),
        }
    }

    fn told(&self) -> &[String] {
        &self.app.world().resource::<Told>().0
    }

    fn picked_rows(&mut self) -> Vec<Row> {
        let world = self.app.world_mut();
        let mut pickers = world.query::<&PluginsPicker>();
        pickers
            .iter(world)
            .next()
            .map(|picker| picker.tree.rows(None).cloned().collect())
            .unwrap_or_default()
    }
}

fn at(picker: &Picker, label: &str) -> Option<usize> {
    picker.items.iter().position(|item| item.label == label)
}

fn detail(picker: &Picker, label: &str) -> String {
    picker
        .items
        .iter()
        .find(|item| item.label == label)
        .and_then(|item| item.detail.clone())
        .unwrap_or_default()
}

fn checked(picker: &Picker, label: &str) -> Option<bool> {
    picker
        .items
        .iter()
        .find(|item| item.label == label)
        .map(|item| item.checked)
}

fn parent_of(picker: &Picker, label: &str) -> Option<String> {
    let item = picker.items.iter().find(|item| item.label == label)?;
    let parent = picker.items.get(item.parent?)?;
    Some(parent.label.clone())
}

fn extras_toml(extras: &[(&str, &str)]) -> String {
    extras
        .iter()
        .map(|(krate, plugin)| {
            format!("[[plugins.extra]]\ncrate = \"{krate}\"\npath = \"{krate}\"\nplugin = \"{plugin}\"\n")
        })
        .collect()
}

fn default_on_plugins() -> Vec<&'static str> {
    BUILT_IN
        .iter()
        .filter(|built_in| built_in.on && built_in.available())
        .map(|built_in| built_in.plugin)
        .collect()
}

#[test]
fn plugins_opens_from_settings_with_short_names_and_a_preview_from_the_start() {
    let mut s = PluginsSession::with_settings(
        "plugins-opens",
        "[plugins]\ndisable = [\"rig_basics::welcome::WelcomePlugin\"]\n",
    );
    let (picker, shown) = need!(s.open_picker(), "{:?}", s.told());
    let labels: Vec<&str> = shown.items.iter().map(|item| item.label.as_str()).collect();
    assert!(labels.contains(&"Terminal view"), "{labels:?}");
    assert!(
        labels.iter().all(|label| !label.contains("::")),
        "{labels:?}"
    );

    let first = s.preview(picker);
    let first_plugin = BUILT_IN.first();
    let first_path = first_plugin.map_or("-", |built_in| built_in.plugin);
    let first_name = first_plugin.map_or("-", |built_in| built_in.name);
    assert_eq!(labels.first(), Some(&"rig-basics"));
    assert!(
        first.contains("rig-basics") && first.contains(first_name),
        "{first:?}"
    );
    let more = (shown.items.iter())
        .find(|item| item.label == first_name)
        .and_then(|item| item.more.as_deref());
    assert!(
        more.is_some_and(|more| more.starts_with(first_path)),
        "typing the type path finds it: {more:?}"
    );

    let welcome = need!(at(&shown, "Welcome"), "{labels:?}");
    assert_eq!(
        shown.items.get(welcome).map(|item| item.checked),
        Some(false),
        "off in settings, unticked"
    );
    s.highlight(picker, welcome);
    let text = s.preview(picker);
    assert!(
        text.contains("rig_basics::welcome::WelcomePlugin")
            && text.contains("The welcome at the top of the transcript")
            && text.contains("default on")
            && text.contains("off in settings"),
        "{text}"
    );

    // A filter that leaves no row leaves no plugin in the preview.
    s.app.world_mut().entity_mut(picker).remove::<Highlighted>();
    s.app.update();
    assert_eq!(s.preview(picker), NONE_HIGHLIGHTED);
    s.highlight(picker, welcome);
    assert_eq!(s.preview(picker), text);
}

#[test]
fn a_row_says_what_waits_for_the_next_reload_and_what_an_essential_takes_away() {
    let mut s = PluginsSession::with_settings(
        "plugins-states",
        &format!(
            "[plugins]\ndisable = [\"rig_basics::welcome::WelcomePlugin\"]\n\
             enable = [\"rig_basics::budget::BudgetPlugin\"]\n{}",
            extras_toml(&[
                ("viz", "viz::Charts"),
                ("viz", "viz::Tables"),
                ("viz", "viz::charts::Plugin"),
                ("viz", "viz::tables::Plugin"),
            ])
        ),
    );
    // This build runs the terminal view and the welcome, which settings.toml
    // now turns off.
    for plugin in ["rig_tui::TuiPlugin", "rig_basics::welcome::WelcomePlugin"] {
        s.app.world_mut().spawn((
            Name::new(plugin),
            PluginSource {
                package: String::new(),
                source: String::new(),
            },
        ));
    }
    s.open();
    let rows = s.picked_rows();
    let row = |plugin: &str| rows.iter().find(|row| row.plugin == plugin);
    let shown = |plugin: &str| row(plugin).map(|row| (row.name.as_str(), row.state.as_str()));

    assert_eq!(
        shown("rig_basics::welcome::WelcomePlugin"),
        Some(("Welcome", "off · next reload"))
    );
    assert_eq!(
        shown("rig_basics::budget::BudgetPlugin"),
        Some(("Budget", "on · next reload"))
    );
    assert_eq!(shown("rig_tui::TuiPlugin"), Some(("Terminal view", "on")));
    let about = |plugin: &str| row(plugin).map_or("", |row| row.about.as_str());
    assert!(about("rig_basics::welcome::WelcomePlugin").contains("Runs until the next reload"));
    assert!(about("rig_basics::budget::BudgetPlugin").contains("Takes effect at the next reload"));
    assert!(
        about("rig_tui::TuiPlugin")
            .contains("Essential: turning it off takes away the terminal view"),
        "{}",
        about("rig_tui::TuiPlugin")
    );
    assert_eq!(
        shown("viz::Charts").map(|(name, _)| name),
        Some("viz Charts")
    );
    assert_eq!(
        shown("viz::Tables").map(|(name, _)| name),
        Some("viz Tables")
    );
    assert_eq!(
        shown("viz::charts::Plugin").map(|(name, _)| name),
        Some("viz::charts::Plugin")
    );
    assert_eq!(
        shown("viz::tables::Plugin").map(|(name, _)| name),
        Some("viz::tables::Plugin")
    );
}

#[test]
fn an_unreadable_settings_file_is_named_with_what_to_do() {
    let mut s = PluginsSession::with_settings(
        "plugins-unreadable",
        "[plugins]\nenable = [\"nope::NopePlugin\"]\n",
    );
    s.open();

    assert!(s.picker().is_none());
    let settings = s.home.settings().display().to_string();
    assert!(
        s.told().iter().any(|text| text.contains(&settings)
            && text.contains("nope::NopePlugin")
            && text.contains("rig plugin disable")),
        "{:?}",
        s.told()
    );
}

#[test]
fn settings_that_are_not_toml_are_named_without_a_command_that_cannot_read_them() {
    let mut s = PluginsSession::with_settings("plugins-not-toml", "[plugins\n");
    s.open();

    let settings = s.home.settings().display().to_string();
    assert!(
        s.told().iter().any(|text| text.contains(&settings)
            && text.contains("not TOML")
            && text.contains("Edit the file")
            && !text.contains("rig plugin disable")),
        "{:?}",
        s.told()
    );
}

#[test]
fn every_row_has_a_name_of_its_own() {
    let extras = [
        ("Welcome", "welcome::Plugin"),
        ("viz", "viz::charts::Plugin"),
        ("viz", "viz::tables::Plugin"),
        ("Plugin", "other::Other"),
        ("lone", "lone::Plugin"),
        ("Model", "model::picker"),
        ("Model", "model::picker2"),
        ("picker", "x::picker"),
    ];
    let mut s = PluginsSession::with_settings("plugins-names", &extras_toml(&extras));
    s.open();
    let rows = s.picked_rows();
    assert_eq!(rows.len(), BUILT_IN.len() + extras.len(), "{:?}", s.told());
    let mut names: Vec<&str> = rows.iter().map(|row| row.name.as_str()).collect();
    names.sort_unstable();
    let before = names.len();
    names.dedup();
    assert_eq!(names.len(), before, "{names:?}");
}

#[test]
fn enter_ticks_and_the_list_marks_and_counts_changes_against_the_settings() {
    let mut s = PluginsSession::new("plugins-ticks");
    let (list, _) = need!(s.open_picker(), "no picker: {:?}", s.told());
    #[cfg(feature = "tui")]
    {
        let keys = s.app.world().get::<rig_tui::ChoiceKeys>(list);
        let enter = (keys.iter().flat_map(|keys| keys.0.iter())).any(|(code, action)| {
            *code == rig_tui::crossterm::event::KeyCode::Enter
                && *action == rig_tui::ChoiceAction::Tick
        });
        assert!(enter, "Enter ticks in /plugins: {keys:?}");
    }

    s.tick(list, &["Budget"], &["Welcome"]);
    let shown = s.picker_of(list);
    assert!(detail(&shown, "Welcome").contains("- off"), "{shown:#?}");
    assert!(detail(&shown, "Budget").contains("+ on"), "{shown:#?}");
    assert!(shown.body.contains("2 changes"), "{}", shown.body);
    assert!(shown.body.contains("Enter ticks"), "{}", shown.body);
    assert_eq!(s.settings(), "", "ticking writes nothing");

    // Back as it was: no change is counted.
    s.tick(list, &["Welcome"], &["Budget"]);
    let shown = s.picker_of(list);
    assert!(!detail(&shown, "Welcome").contains("off"), "{shown:#?}");
    assert!(!shown.body.contains("change"), "{}", shown.body);
}

#[test]
fn esc_with_no_change_closes_and_asks_nothing() {
    let mut s = PluginsSession::new("plugins-esc-unchanged");
    let (list, _) = need!(s.open_picker(), "no picker");
    s.tick(list, &[], &[]);
    s.cancel(list);

    assert!(s.picker().is_none());
    assert_eq!(s.settings(), "");
    assert_eq!(s.told(), Vec::<String>::new());
}

#[test]
fn esc_with_changes_asks_to_reload_now_or_later_naming_them() {
    let mut s = PluginsSession::new("plugins-esc-changed");
    let (list, _) = need!(s.open_picker(), "no picker");
    s.tick(list, &["Budget"], &["Welcome", "Plugins picker"]);
    s.cancel(list);

    let (question, asked) = need!(s.picker(), "no question");
    let labels: Vec<&str> = asked.items.iter().map(|item| item.label.as_str()).collect();
    assert!(
        asked.body.contains("Turn on: Budget")
            && asked.body.contains("Turn off: ")
            && asked.body.contains("Welcome")
            && asked.body.contains("/plugins itself"),
        "{}",
        asked.body
    );
    // Without the launcher a reload cannot run, so it is not offered.
    assert_eq!(labels, [LATER, KEEP, "Leave without writing"]);
    assert!(asked.body.contains("`rig`"), "{}", asked.body);
    assert_eq!(s.settings(), "", "asking writes nothing");

    // Keep editing: the list again, with the ticks kept.
    s.choose(question, &asked, KEEP);
    let (list, again) = need!(s.picker(), "no list");
    assert_eq!(checked(&again, "Budget"), Some(true));
    assert_eq!(checked(&again, "Welcome"), Some(false));
    assert!(detail(&again, "Welcome").contains("- off"), "{again:#?}");
    assert_eq!(s.settings(), "");

    // Esc asks again; Later writes the changes and does not reload.
    s.tick(list, &[], &["Plugins picker"]);
    assert!(s.app.world().get::<Ticked>(list).is_some());
    need!(s.leave(list, LATER), "no question");
    assert!(s.picker().is_none());
    let written = s.settings();
    assert!(
        written.contains("rig_basics::budget::BudgetPlugin")
            && written.contains("rig_basics::welcome::WelcomePlugin")
            && written.contains("rig_basics::reload::plugins::PluginsPlugin"),
        "{written}"
    );
    let chosen = config::chosen(&s.home).unwrap_or_default();
    assert!(
        chosen
            .on
            .iter()
            .any(|on| on == "rig_basics::budget::BudgetPlugin")
    );
    assert!(
        !chosen
            .on
            .iter()
            .any(|on| on == "rig_basics::welcome::WelcomePlugin")
    );
    assert_eq!(
        *s.app.world().resource::<ReloadStatus>(),
        ReloadStatus::Idle
    );
}

#[test]
fn plugins_defaults_asks_to_go_back_to_rigs_defaults() {
    let mut s = PluginsSession::with_settings(
        "plugins-defaults",
        "[plugins]\ndisable = [\"rig_basics::welcome::WelcomePlugin\"]\n\
         enable = [\"rig_basics::budget::BudgetPlugin\"]\n",
    );
    s.run("plugins defaults");
    let asked = need!(s.choose_shown(LATER), "no question: {:?}", s.told());
    assert!(
        asked.body.contains("Turn on: Welcome") && asked.body.contains("Turn off: Budget"),
        "{}",
        asked.body
    );
    assert_eq!(
        config::chosen(&s.home).unwrap_or_default().on,
        default_on_plugins()
    );

    // At the defaults already, it says so and asks nothing.
    s.run("plugins defaults");
    assert!(s.picker().is_none());
    assert!(
        s.told().iter().any(|text| text.contains("defaults")),
        "{:?}",
        s.told()
    );
}

#[test]
fn the_question_says_why_it_cannot_reload_and_esc_goes_back_to_the_list() {
    // `/update` keeps the rebuild machinery, but no `/reload` to run.
    let mut s = PluginsSession::custom(
        "plugins-no-reload",
        None,
        true,
        crate::reload::update::UpdatePlugin,
        |_| {},
    );
    let (list, _) = need!(s.open_picker(), "no list");
    s.tick(list, &["Budget"], &[]);
    s.cancel(list);
    let (question, shown) = need!(s.picker(), "no question");
    assert!(shown.body.contains("Reload plugin"), "{}", shown.body);

    // Esc with a filter typed that matches no answer, so nothing is
    // highlighted: back to the list with the ticks, nothing written.
    s.cancel(question);
    let (list, again) = need!(s.picker(), "no reopened list");
    assert_eq!(again.title, "Plugins");
    assert_eq!(checked(&again, "Budget"), Some(true));
    assert_eq!(s.settings(), "");

    // Later says when the changes apply, naming no /reload that cannot run.
    s.tick(list, &[], &[]);
    need!(s.leave(list, LATER), "no question");
    let said = s
        .told()
        .iter()
        .find(|text| text.contains("turned on Budget"));
    assert!(
        said.is_some_and(|text| text.contains("starts again") && !text.contains("/reload")),
        "{:?}",
        s.told()
    );
}

#[test]
fn a_plugin_of_an_off_branch_keeps_its_own_tick_and_says_its_branch_is_off() {
    let mut s = PluginsSession::with_settings(
        "plugins-branch-off",
        "[plugins]\noff = [\"rig-basics/sessions\"]\n",
    );
    let (list, shown) = need!(s.open_picker(), "{:?}", s.told());
    assert_eq!(
        checked(&shown, "Sessions"),
        Some(true),
        "its own choice is on"
    );
    assert!(
        detail(&shown, "Sessions").starts_with("off with its branch"),
        "{shown:#?}"
    );
    assert!(detail(&shown, "Skills").starts_with("on"));

    // Enter changes only that plugin's own choice; the branch stays off.
    s.tick(list, &["Forks and rewind"], &[]);
    need!(s.leave(list, LATER), "no question");
    let chosen = config::chosen(&s.home).unwrap_or_default();
    assert_eq!(chosen.off, ["rig-basics/sessions"]);
    assert!(chosen.own.iter().any(|plugin| plugin == FORKS));
    assert!(chosen.own.iter().any(|plugin| plugin == SESSIONS));
}

#[test]
fn plugins_defaults_turns_off_branches_back_on() {
    let mut s = PluginsSession::with_settings(
        "plugins-defaults-branch",
        "[plugins]\noff = [\"rig-basics/sessions\"]\n",
    );
    s.run("plugins defaults");
    let asked = need!(s.choose_shown(LATER), "{:?}", s.told());
    assert!(asked.body.contains("rig-basics/sessions"), "{}", asked.body);
    let back = config::chosen(&s.home).unwrap_or_default();
    assert!(back.off.is_empty(), "{}", s.settings());
    assert_eq!(back.on, default_on_plugins());
}

#[test]
fn keep_editing_keeps_the_branches_plugins_defaults_turns_back_on() {
    let mut s = PluginsSession::with_settings(
        "plugins-defaults-edit",
        "[plugins]\noff = [\"rig-basics/sessions\"]\n",
    );
    s.run("plugins defaults");
    need!(s.choose_shown(KEEP), "no question");
    let (list, shown) = need!(s.picker(), "no list");
    assert_eq!(shown.title, "Plugins");
    s.tick(list, &["Budget"], &[]);
    let asked = need!(s.leave(list, LATER), "no question");
    assert!(asked.body.contains("rig-basics/sessions"), "{}", asked.body);
    let back = config::chosen(&s.home).unwrap_or_default();
    assert!(back.off.is_empty(), "{}", s.settings());
    assert!(
        back.on
            .iter()
            .any(|plugin| plugin == "rig_basics::budget::BudgetPlugin"),
        "{}",
        s.settings()
    );
}

#[test]
fn extras_are_in_the_trees_order_by_crate_then_area() {
    let extras = [
        ("a", "a::sessions::One"),
        ("b", "b::B"),
        ("a", "a::tools::Two"),
        ("a", "a::sessions::Three"),
    ];
    let mut s = PluginsSession::with_settings("plugins-extras-tree", &extras_toml(&extras));
    s.open();
    let rows = s.picked_rows();
    let order: Vec<&str> = (rows.iter().skip(BUILT_IN.len()))
        .map(|row| row.plugin.as_str())
        .collect();
    assert_eq!(
        order,
        [
            "a::sessions::One",
            "a::sessions::Three",
            "a::tools::Two",
            "b::B"
        ]
    );
    // The subtree must stop at its next sibling, including a singleton
    // whose area heading was omitted. Compare to the settings predicate.
    let world = s.app.world_mut();
    let mut lists = world.query::<&PluginsPicker>();
    for list in lists.iter(world) {
        for (at, (node, _)) in list.tree.nodes.iter().enumerate() {
            if let Node::Branch(name) = node {
                let expected = rows
                    .iter()
                    .filter(|row| config::holds(name, &row.krate, &row.plugin));
                assert!(list.tree.rows(Some(at)).eq(expected), "{name}");
            }
        }
    }
}

#[test]
fn a_row_off_by_its_own_choice_too_says_its_branch_keeps_it_off() {
    let mut s = PluginsSession::with_settings(
        "plugins-branch-own-off",
        &format!("[plugins]\noff = [\"rig-basics/sessions\"]\ndisable = [\"{FORKS}\"]\n"),
    );
    let (list, shown) = need!(s.open_picker(), "no list");
    let stays = "stays off with its branch rig-basics/sessions";
    assert!(
        detail(&shown, "Forks and rewind").contains("off with its branch rig-basics/sessions"),
        "{}",
        detail(&shown, "Forks and rewind")
    );
    s.tick(list, &["Forks and rewind"], &[]);
    s.cancel(list);
    let (question, asked) = need!(s.picker(), "no question");
    assert!(asked.body.contains(stays), "{}", asked.body);
    s.choose(question, &asked, LATER);
    assert!(
        s.told()
            .iter()
            .any(|text| text.contains("turned on") && text.contains(stays)),
        "{:?}",
        s.told()
    );
}

#[test]
fn plugins_defaults_can_be_left_without_writing_after_keep_editing() {
    let before = "[plugins]\noff = [\"rig-basics/sessions\"]\n";
    let mut s = PluginsSession::with_settings("plugins-defaults-leave", before);
    s.run("plugins defaults");
    let (question, asked) = need!(s.picker(), "no question");
    s.choose(question, &asked, KEEP);
    let (list, _) = need!(s.picker(), "no list");
    // Esc with nothing ticked differently, as a terminal reports it.
    s.tick(list, &[], &[]);
    s.cancel(list);
    let (question, asked) = need!(s.picker(), "no question");
    let leave = need!(at(&asked, "Leave without writing"), "{asked:#?}");
    s.pick(question, Some(Chosen::item(leave)));
    assert!(s.picker().is_none());
    assert_eq!(s.settings(), before);
}

#[test]
fn plugins_defaults_says_no_plugin_stays_off_under_a_branch_it_turns_back_on() {
    let mut s = PluginsSession::with_settings(
        "plugins-defaults-own-off",
        &format!("[plugins]\noff = [\"rig-basics/sessions\"]\ndisable = [\"{SESSIONS}\"]\n"),
    );
    s.run("plugins defaults");
    let (question, asked) = need!(s.picker(), "no question");
    assert!(asked.body.contains("Sessions"), "{}", asked.body);
    assert!(!asked.body.contains("stays off"), "{}", asked.body);
    s.choose(question, &asked, LATER);
    assert!(
        s.told().iter().any(|text| text.contains("Sessions"))
            && !s.told().iter().any(|text| text.contains("stays off")),
        "{:?}",
        s.told()
    );
    let back = config::chosen(&s.home).unwrap_or_default();
    assert!(
        back.on.iter().any(|plugin| plugin == SESSIONS),
        "{}",
        s.settings()
    );
}

#[test]
fn a_plugin_another_loaded_shows_on_added_by_it() {
    let mut s = PluginsSession::with_settings(
        "plugins-added-by",
        "[plugins]\nenable = [\"rig_basics::subagents::SubagentsPlugin\"]\n\
         disable = [\"rig_basics::approval::ApprovalPlugin\"]\n",
    );
    rig_harness::load::<crate::subagents::SubagentsPlugin>(&mut s.app, "rig-basics", "");
    s.open();
    let shown = s.picker().map(|(_, shown)| shown).unwrap_or_default();
    let approvals = detail(&shown, "Approvals");
    assert!(
        approvals.starts_with("on, added by Subagents"),
        "{approvals}"
    );
}

#[test]
fn a_plugin_another_loaded_under_an_off_branch_says_it_runs_not_that_the_branch_keeps_it_off() {
    let mut s = PluginsSession::with_settings(
        "plugins-added-under-off",
        "[plugins]\noff = [\"rig-basics/approval\"]\n\
         enable = [\"rig_basics::subagents::SubagentsPlugin\"]\n",
    );
    rig_harness::load::<crate::subagents::SubagentsPlugin>(&mut s.app, "rig-basics", "");
    s.open();
    let rows = s.picked_rows();
    let about = rows
        .iter()
        .find(|row| row.name == "Approvals")
        .map(|row| row.about.clone())
        .unwrap_or_default();
    assert!(about.contains("running now, added by Subagents"), "{about}");
    assert!(!about.contains("keeps it off"), "{about}");
}

#[test]
fn plugins_opens_as_a_tree_of_crates_then_areas() {
    let mut s = PluginsSession::new("plugins-tree");
    let (_, shown) = need!(s.open_picker(), "no picker: {:?}", s.told());
    // A crate of several plugins is a branch, and so is an area of several.
    assert_eq!(parent_of(&shown, "rig-basics"), None);
    assert_eq!(parent_of(&shown, "sessions").as_deref(), Some("rig-basics"));
    assert_eq!(parent_of(&shown, "Sessions").as_deref(), Some("sessions"));
    assert_eq!(
        parent_of(&shown, "Forks and rewind").as_deref(),
        Some("sessions")
    );
    // A crate or an area of one plugin is that plugin's row.
    assert_eq!(parent_of(&shown, "Database sessions"), None);
    assert!(at(&shown, "rig-db-sessions").is_none());
    assert_eq!(
        parent_of(&shown, "Folded output").as_deref(),
        Some("rig-plugins")
    );
    assert_eq!(parent_of(&shown, "Skills").as_deref(), Some("rig-basics"));
    assert!(at(&shown, "skills").is_none());
    // Every branch comes before what it holds, and is ticked while it is on.
    for (index, item) in shown.items.iter().enumerate() {
        assert!(item.parent.is_none_or(|parent| parent < index), "{item:?}");
    }
    assert_eq!(checked(&shown, "sessions"), Some(true));
    assert!(detail(&shown, "rig-basics").contains("on"), "{shown:#?}");
}

#[test]
fn a_branch_unticked_goes_into_off_and_one_ticked_comes_out() {
    let mut s = PluginsSession::with_settings(
        "plugins-branch-tick",
        "[plugins]\noff = [\"rig-basics/telemetry\"]\n",
    );
    let (list, shown) = need!(s.open_picker(), "no picker: {:?}", s.told());
    assert_eq!(checked(&shown, "telemetry"), Some(false));
    assert_eq!(checked(&shown, "Usage"), Some(true), "its own choice");

    s.tick(list, &["telemetry"], &["sessions"]);
    let shown = s.picker_of(list);
    assert!(detail(&shown, "Sessions").contains("- off"), "{shown:#?}");
    assert!(detail(&shown, "Usage").contains("+ on"), "{shown:#?}");
    assert!(shown.body.contains("2 changes"), "{}", shown.body);
    let asked = need!(s.leave(list, LATER), "no question");
    assert!(
        asked.body.contains("rig-basics/sessions") && asked.body.contains("rig-basics/telemetry"),
        "{}",
        asked.body
    );
    let chosen = config::chosen(&s.home).unwrap_or_default();
    assert_eq!(chosen.off, ["rig-basics/sessions"], "{}", s.settings());
    assert!(chosen.own.iter().any(|plugin| plugin == SESSIONS));
    assert!(
        chosen
            .on
            .iter()
            .any(|plugin| plugin == "rig_basics::telemetry::usage::UsagePlugin")
    );
}

/// The preview of a branch gives the state its tick box shows and what Enter
/// does from there, adds what an unticked branch above means, and follows the
/// ticks without the highlight moving.
#[test]
fn a_branchs_preview_follows_its_tick_box() {
    const COUNTS: &str = "Enter turns it back on, and what is under it follows its own ticks. \
                          While it is off, the choices under it count as off, though another \
                          plugin can still turn one on.";
    const KEEPS: &str = "Enter turns it off, into [plugins] off, and each plugin keeps its own \
                         choice for when it is back on.";
    const NONE_ON: &str = "On, but every plugin under it is unticked or held off by a branch. \
                           Enter ticks everything under it.";
    let opened = |name: &str, toml: &str| {
        let mut s = PluginsSession::with_settings(name, toml);
        s.open();
        let (list, shown) = s.picker().unwrap_or((s.agent, Picker::default()));
        (s, list, shown)
    };
    let highlight = |s: &mut PluginsSession, list: Entity, shown: &Picker, label: &str| {
        s.highlight(list, at(shown, label).unwrap_or(usize::MAX));
    };
    // The paragraph about the branch's state. The preview must be only the
    // branch's name, that paragraph, and one line listing its plugins, so no
    // other text can contradict the state.
    let state = |s: &PluginsSession, list: Entity| {
        let text = s.preview(list);
        let parts: Vec<&str> = text.split("\n\n").collect();
        let head = parts.first().and_then(|part| part.split_once('\n'));
        let held = parts.get(1..).and_then(|rest| match rest {
            [held] => held.strip_prefix("Branch of ")?.strip_suffix(".\n"),
            _ => None,
        });
        let listed = held
            .and_then(|held| held.split_once(" plugins: "))
            .filter(|(n, names)| {
                !names.contains('\n') && n.parse() == Ok(names.split(", ").count())
            });
        match (head, listed) {
            (Some((name, state)), Some(_)) if !name.contains(char::is_whitespace) => {
                state.to_owned()
            }
            _ => format!("not a branch preview: {text}"),
        }
    };

    let telemetry_off = "[plugins]\noff = [\"rig-basics/telemetry\"]\n";
    let forks_on = format!("[plugins]\nenable = [\"{FORKS}\"]\n");
    let sessions_off = format!("[plugins]\ndisable = [\"{SESSIONS}\"]\n");
    let named = format!("Off: [plugins] off names it. {COUNTS}");
    let leaving = format!("Off if you write this on leaving: it goes into [plugins] off. {COUNTS}");
    let partly =
        format!("Partly on: some plugins under it are unticked or held off by a branch. {KEEPS}");
    let all_on = format!("On. {KEEPS}");
    let cases: [(&str, &str, &str, &[&str], &str); 5] = [
        ("named", telemetry_off, "telemetry", &[], &named),
        (
            "leaving",
            telemetry_off,
            "sessions",
            &["sessions"],
            &leaving,
        ),
        ("none-on", &sessions_off, "sessions", &[], NONE_ON),
        ("partly", telemetry_off, "sessions", &[], &partly),
        ("all-on", &forks_on, "sessions", &[], &all_on),
    ];
    for (name, toml, label, unticked, expected) in cases {
        let (mut s, list, shown) = opened(&format!("plugins-preview-{name}"), toml);
        highlight(&mut s, list, &shown, label);
        s.tick(list, &[], unticked);
        assert_eq!(state(&s, list), expected, "{name}");
        // The box keeps its state under an unticked parent, which adds its own.
        let parent: Vec<&str> = unticked.iter().copied().chain(["rig-basics"]).collect();
        s.tick(list, &[], &parent);
        assert_eq!(
            state(&s, list),
            format!(
                "{expected} rig-basics above it is off, so this branch's choices count as off \
                 until rig-basics is back on."
            ),
            "{name} under an unticked parent"
        );
    }

    // It follows the ticks, and says when a branch of `off` comes out of it.
    let (mut s, list, shown) = opened("plugins-preview-follows", telemetry_off);
    highlight(&mut s, list, &shown, "sessions");
    s.tick(list, &[], &["sessions"]);
    assert_eq!(state(&s, list), leaving);
    s.tick(list, &[], &[]);
    assert_eq!(state(&s, list), partly);
    highlight(&mut s, list, &shown, "telemetry");
    s.tick(list, &["telemetry"], &[]);
    assert_eq!(
        state(&s, list),
        format!("Comes out of [plugins] off if you write this on leaving. {partly}")
    );

    // A crate whose only ticked plugin sits under an unticked area shows `[ ]`.
    let (mut s, list, shown) = opened("plugins-preview-held", telemetry_off);
    let plugin = (shown.items.iter()).position(|item| {
        item.more
            .as_deref()
            .is_some_and(|more| more.starts_with(SESSIONS))
    });
    let ticked = [at(&shown, "rig-basics"), plugin];
    assert!(ticked.iter().all(Option::is_some), "{ticked:?}");
    let ticked = ticked.into_iter().flatten().collect();
    s.app.world_mut().entity_mut(list).insert(Ticked(ticked));
    highlight(&mut s, list, &shown, "rig-basics");
    assert_eq!(state(&s, list), NONE_ON);
}

#[test]
fn the_question_adds_up_what_a_branch_takes_away_and_keep_editing_keeps_it() {
    let budget = "[plugins]\nenable = [\"rig_basics::budget::BudgetPlugin\"]\n";
    let mut s = PluginsSession::with_settings("plugins-branch-question", budget);
    let (list, _) = need!(s.open_picker(), "no picker: {:?}", s.told());
    s.tick(list, &[], &["reload", "telemetry"]);
    let shown = s.picker_of(list);
    assert_eq!(
        detail(&shown, "Usage"),
        "- off with its branch",
        "{shown:#?}"
    );
    s.cancel(list);
    let (question, asked) = need!(s.picker(), "no question");
    for said in [
        "/reload",
        "/plugins itself",
        "With their branch, off: ",
        "Usage",
    ] {
        assert!(asked.body.contains(said), "{said} not in {}", asked.body);
    }

    s.choose(question, &asked, KEEP);
    let (_, again) = need!(s.picker(), "no list");
    assert_eq!(checked(&again, "reload"), Some(false));
    assert_eq!(checked(&again, "telemetry"), Some(false));
    assert_eq!(
        checked(&again, "Reload"),
        Some(true),
        "its own choice is kept"
    );
    assert!(
        detail(&again, "Plugins picker").contains("- off"),
        "{again:#?}"
    );
    assert_eq!(s.settings(), budget);
}

#[test]
fn the_way_back_to_an_essential_names_every_command_it_needs() {
    let mut s = PluginsSession::new("plugins-essential-back");
    let (list, _) = need!(s.open_picker(), "no picker");
    s.tick(list, &[], &["rig-basics", "reload", "Plugins picker"]);
    s.cancel(list);
    let (_, asked) = need!(s.picker(), "no question");
    // A changed own tick is not counted again as a branch-only change.
    let branched = asked
        .body
        .lines()
        .find_map(|line| line.strip_prefix("With their branch, off: "))
        .unwrap_or_default();
    assert!(
        branched.split(", ").any(|name| name == "Reload"),
        "{branched}"
    );
    assert!(!branched.contains("Plugins picker"), "{branched}");
    // Each essential's own warning, with its commands one per line.
    let warning = |name: &str| {
        asked
            .body
            .split("Turning off ")
            .find(|part| part.starts_with(name))
            .map(|part| part.lines().map(str::trim).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    let branches = [
        "rig plugin enable rig-basics",
        "rig plugin enable rig-basics/reload",
    ];
    let own = "rig plugin enable rig_basics::reload::plugins::PluginsPlugin";
    for (name, commands) in [
        ("Reload ", branches.as_slice()),
        ("Plugins picker ", branches.as_slice()),
    ] {
        let said = warning(name);
        for command in commands {
            assert!(
                said.contains(command),
                "{command} not for {name}: {}",
                asked.body
            );
        }
        assert_eq!(
            said.contains(&own),
            name == "Plugins picker ",
            "{}",
            asked.body
        );
    }
}

/// Typing a branch's name in `/plugins` selects that branch, not the first
/// plugin under it, and typing a plugin's name selects the plugin, the
/// crate on or off.
#[cfg(feature = "tui")]
#[test]
fn typing_a_name_in_plugins_selects_the_row_of_that_name() {
    for (off, typed) in [
        ("", "reload"),
        ("", "rig-basics"),
        ("", "Subagents"),
        ("", "Plugins picker"),
        ("off = [\"rig-basics\"]", "rig-basics"),
    ] {
        let toml = format!("[plugins]\n{off}\n");
        let mut s = PluginsSession::custom(
            "plugins-typed-name",
            Some(&toml),
            true,
            crate::reload::ReloadPlugin,
            |app| {
                app.insert_resource(rig_tui::TuiTestScreen::new(120, 40));
                rig_harness_test_support::tui_view(app);
            },
        );
        // No `finish`: on a terminal the view's would add itself again.
        s.app.update();
        s.app
            .world_mut()
            .trigger(rig_tui::ShowAgent { entity: s.agent });
        s.open();
        let keys: Vec<&str> = (typed.split(""))
            .filter(|key| !key.is_empty())
            .map(|key| if key == " " { "space" } else { key })
            .collect();
        rig_harness_test_support::press(&mut s.app, &keys.join(" "));
        let (list, shown) = need!(s.picker(), "no picker");
        let highlighted = s.app.world().get::<Highlighted>(list).copied();
        assert_eq!(
            highlighted.map(|row| row.0),
            at(&shown, typed),
            "{typed} with {off:?}"
        );
    }
}

/// The status line parts of these tests: two declared, of which only
/// `cost` is drawn.
#[cfg(feature = "tui")]
const COST: rig_tui::StatusItem = rig_tui::StatusItem::new("cost", rig_tui::Side::Right, 30, 3);
#[cfg(feature = "tui")]
const BUDGET: rig_tui::StatusItem = rig_tui::StatusItem::new("budget", rig_tui::Side::Right, 35, 6);

#[cfg(feature = "tui")]
impl PluginsSession {
    /// Session on a terminal with the status line, `toml` in its file, the
    /// parts `Cost` and `Budget left` declared, and `cost` and the undeclared
    /// `git` drawn on the agent.
    fn with_status(name: &str, toml: &str) -> Self {
        use rig_tui::status::{AppStatusPartsExt, StatusLinePlugin};
        use rig_tui::{Side, StatusItem, StatusItems, Tone};

        let mut s = Self::with_settings(name, toml);
        s.app
            .add_plugins(StatusLinePlugin)
            .add_status_part(&COST, "Cost")
            .add_status_part(&BUDGET, "Budget left");
        let mut items = StatusItems::default();
        items.show(COST.says("$0.12", Tone::Dim));
        items.show(StatusItem::new("git", Side::Left, 50, 5).says("main", Tone::Plain));
        s.app.world_mut().entity_mut(s.agent).insert(items);
        s.app.update();
        s
    }

    fn hidden(&self) -> Vec<String> {
        self.app
            .world()
            .get_resource::<rig_tui::status::StatusSettings>()
            .map(|settings| settings.hide.clone())
            .unwrap_or_default()
    }

    fn written_hide(&self) -> Option<Vec<String>> {
        let file = config::SettingsFile::read(&self.home.settings()).ok()?;
        let hide = file.document.get("status")?.get("hide")?.as_array()?;
        Some(
            hide.iter()
                .filter_map(|name| name.as_str().map(str::to_owned))
                .collect(),
        )
    }

    /// Enter on the item labelled `label` as the view does: its tick flipped
    /// among the ticks the view holds for the list, then the frame after it.
    fn press_row(&mut self, list: Entity, label: &str) {
        let Some(shown) = self.app.world().get::<Picker>(list).cloned() else {
            return;
        };
        let mut ticked = self.app.world().get::<Ticked>(list).map_or_else(
            || {
                (shown.items.iter().enumerate())
                    .filter(|(_, item)| item.checked)
                    .map(|(index, _)| index)
                    .collect()
            },
            |ticked| ticked.0.clone(),
        );
        let Some(index) = at(&shown, label) else {
            return;
        };
        match ticked.binary_search(&index) {
            Ok(found) => {
                ticked.remove(found);
            }
            Err(found) => ticked.insert(found, index),
        }
        self.app.world_mut().entity_mut(list).insert(Ticked(ticked));
        self.app.update();
    }
}

#[cfg(feature = "tui")]
#[test]
fn status_line_parts_are_a_branch_of_settings_declared_or_drawn() {
    let mut s = PluginsSession::with_status(
        "plugins-status-parts",
        "[status]\nhide = [\"budget\", \"by-hand\"]\n",
    );
    let (_, shown) = need!(s.open_picker(), "no picker: {:?}", s.told());
    let branch = "Status line parts";
    assert_eq!(parent_of(&shown, branch), None);
    // Declared, drawn or not, and drawn though undeclared, by its name.
    for part in ["Cost", "Budget left", "git"] {
        assert_eq!(parent_of(&shown, part).as_deref(), Some(branch), "{part}");
    }
    // A name hidden by hand that nothing draws or declares is no row.
    assert!(at(&shown, "by-hand").is_none());
    assert_eq!(checked(&shown, "Cost"), Some(true));
    assert_eq!(checked(&shown, "Budget left"), Some(false));
    assert!(detail(&shown, "Cost").contains("shown"), "{shown:#?}");
    assert!(
        detail(&shown, "Budget left").contains("hidden"),
        "{shown:#?}"
    );
}

#[cfg(feature = "tui")]
#[test]
fn a_status_part_switch_writes_status_hide_at_once_and_leaving_asks_nothing() {
    let mut s = PluginsSession::with_status(
        "plugins-status-switch",
        "# mine\n[status]\nhide = [\"by-hand\"]\n",
    );
    let (list, _) = need!(s.open_picker(), "no picker");
    s.tick(list, &[], &["Cost"]);
    assert_eq!(
        s.written_hide(),
        Some(vec!["by-hand".to_owned(), "cost".to_owned()])
    );
    assert!(s.settings().contains("# mine"), "{}", s.settings());
    assert_eq!(s.hidden(), ["by-hand", "cost"]);
    let shown = s.picker_of(list);
    assert!(detail(&shown, "Cost").contains("hidden"), "{shown:#?}");
    assert!(!shown.body.contains("change"), "{}", shown.body);

    // Shown again, the name leaves the list; leaving asks nothing.
    s.tick(list, &["Cost"], &[]);
    assert_eq!(s.hidden(), ["by-hand"]);
    assert!(!s.settings().contains("cost"), "{}", s.settings());
    s.cancel(list);
    assert!(s.picker().is_none(), "the leave question ignores parts");
}

#[cfg(feature = "tui")]
#[test]
fn plugins_defaults_shows_every_status_part_again() {
    let mut s = PluginsSession::with_status(
        "plugins-status-defaults",
        "# mine\n[status]\nhide = [\"cost\", \"by-hand\"]\n",
    );
    s.run("plugins defaults");
    assert_eq!(s.hidden(), [] as [String; 0]);
    assert!(!s.settings().contains("cost"), "{}", s.settings());
    // The emptied table keeps the comment above it.
    assert!(s.settings().contains("# mine"), "{}", s.settings());
    assert!(
        s.told().iter().any(|text| text.contains("status line")),
        "{:?}",
        s.told()
    );
    assert!(s.picker().is_none());
}

#[cfg(feature = "tui")]
#[test]
fn a_status_part_switch_that_cannot_be_written_flips_back_with_a_notice() {
    let mut s = PluginsSession::with_status("plugins-status-unwritable", "");
    let (list, _) = need!(s.open_picker(), "no picker");
    // The file can no longer be read or written.
    fs::remove_file(s.home.settings()).ok();
    fs::create_dir_all(s.home.settings()).ok();
    s.tick(list, &[], &["Cost"]);
    assert_eq!(s.hidden(), [] as [String; 0]);
    assert!(
        s.told().iter().any(|text| text.contains("is unchanged")),
        "{:?}",
        s.told()
    );
    s.app.update();
    let (_, shown) = need!(s.picker(), "the list stays open");
    assert_eq!(checked(&shown, "Cost"), Some(true));
    assert!(detail(&shown, "Cost").contains("shown"), "{shown:#?}");
}

#[cfg(feature = "tui")]
#[test]
fn a_status_part_switch_keeps_every_comment_on_status_hide() {
    let files = [
        "[status]\nhide = [\"budget\", \"by-hand\"] # mine\n",
        "[status]\nhide = [\n  # mine\n  \"budget\",\n  \"by-hand\",\n]\n",
        "[status]\n# mine\nhide = [\"budget\", \"by-hand\"]\n",
    ];
    for (idx, file) in files.into_iter().enumerate() {
        let mut s = PluginsSession::with_status(&format!("plugins-status-comment-{idx}"), file);
        let (list, _) = need!(s.open_picker(), "no picker for {file}");
        s.tick(list, &["Budget left"], &["Cost"]);
        let text = s.settings();
        assert!(text.contains("# mine"), "{file} became {text}");
        assert_eq!(
            s.written_hide(),
            Some(vec!["by-hand".to_owned(), "cost".to_owned()]),
            "{text}"
        );
    }
}

#[cfg(feature = "tui")]
#[test]
fn plugins_defaults_off_a_terminal_writes_no_status_hide_and_says_how_to_clear_it() {
    let file = "[status]\nhide = [\"cost\", \"by-hand\"]\n";
    let mut s = PluginsSession::with_status("plugins-status-defaults-print", file);
    s.app.insert_resource(Invoked {
        args: Invocation::default(),
        terminal: false,
    });
    s.run("plugins defaults");
    assert_eq!(s.settings(), file);
    assert_eq!(s.hidden(), ["cost", "by-hand"]);
    let told = s.told().join("\n");
    assert!(
        told.contains("hide") && told.contains(&s.home.settings().display().to_string()),
        "{told}"
    );
    assert!(!told.contains("shown again"), "{told}");
}

#[cfg(feature = "tui")]
#[test]
fn a_status_part_ticked_and_left_in_one_frame_is_hidden() {
    let mut s = PluginsSession::with_status(
        "plugins-status-enter-esc",
        "[status]\nhide = [\"by-hand\"]\n",
    );
    let (list, _) = need!(s.open_picker(), "no picker");
    s.tick_unseen(list, &[], &["Cost"]);
    s.cancel(list);
    assert_eq!(s.hidden(), ["by-hand", "cost"]);
    assert_eq!(
        s.written_hide(),
        Some(vec!["by-hand".to_owned(), "cost".to_owned()])
    );
}

#[cfg(feature = "tui")]
#[test]
fn a_status_part_ticked_after_unticking_its_branch_is_shown() {
    let mut s = PluginsSession::with_status("plugins-status-branch-child", "");
    let (list, _) = need!(s.open_picker(), "no picker");
    s.tick(list, &[], &["Status line parts"]);
    assert!(s.hidden().iter().any(|name| name == "cost"));
    let (list, _) = need!(s.picker(), "the list stays open");
    s.press_row(list, "Cost");
    assert!(
        !s.hidden().iter().any(|name| name == "cost"),
        "{:?}",
        s.hidden()
    );
    assert!(!s.settings().contains("cost"), "{}", s.settings());
    let shown = s.picker().map(|(_, shown)| shown).unwrap_or_default();
    assert!(detail(&shown, "Cost").contains("shown"), "{shown:#?}");
}

#[test]
fn plugins_defaults_clears_status_hide_without_the_status_line() {
    let mut s = PluginsSession::with_settings(
        "plugins-status-defaults-off",
        "[keep]\nthis = 1\n\n[status]\nhide = [\"cost\"]\n",
    );
    s.run("plugins defaults");
    let text = s.settings();
    let file = config::SettingsFile::read(&s.home.settings());
    assert!(file.is_ok(), "{text}");
    let status = (file.iter()).find_map(|file| file.document.get("status"));
    assert!(
        status.is_none_or(|status| status.get("hide").is_none()),
        "{text}"
    );
    assert!(text.contains("[keep]\nthis = 1"), "{text}");
    let told = s.told().join("\n");
    assert!(told.contains("shown again"), "{told}");
}

#[test]
fn plugins_defaults_off_a_terminal_names_the_status_hide_line_in_any_build() {
    let file = "[status]\nhide = [\"cost\"]\n";
    let mut s = PluginsSession::custom(
        "plugins-status-defaults-print-any",
        Some(file),
        false,
        crate::reload::ReloadPlugin,
        |_| {},
    );
    s.run("plugins defaults");
    assert_eq!(s.settings(), file);
    let told = s.told().join("\n");
    assert!(
        told.contains("delete the `hide` line under [status]"),
        "{told}"
    );
}
