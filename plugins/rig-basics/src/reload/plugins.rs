//! `/plugins`: rig's plugins and the extras of `RIG_HOME/settings.toml`,
//! read from that file in this process, each with whether it is on and
//! whether this build runs it (its `PluginSource` entity) and which plugin
//! loaded it, if one did (its `ProvidedBy`). In the terminal view it is a
//! picker with a tree: crates at the top, then areas, then
//! plugins by short name, branches folded, each plugin's own choice ticked
//! and each branch ticked while `[plugins] off` leaves it on, with the
//! highlighted row's detail beside it ([`PickPreview`]). A crate or an area
//! of one plugin is that plugin's row, unless `off` names it. Enter ticks
//! and unticks a plugin's own choice, and switches a branch over its
//! plugins as the view does ([`PickItem::parent`]); each row that differs
//! from the file shows `+ on` or `- off`, worked out by making the changes
//! to a copy of the file. Leaving with changes asks whether to reload now
//! ([`ReloadStatus::ask`]), at the next start, to keep editing or to leave
//! without writing, and adds up what the changes take away; either of the
//! first two writes every change in one edit of the file
//! ([`config::turn`]). `/plugins defaults` asks the same about going back
//! to rig's defaults, branches turned back on. Without a terminal it lists
//! them. While the status line runs, a last branch holds its parts,
//! settings rather than plugins: ticking one writes `[status] hide` and
//! changes the running line at once, outside the question, and
//! `/plugins defaults` shows them all again.
//!
//! `rig plugin enable` and `rig plugin disable` change the same file from a
//! shell, with the same rules.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::sync::Arc;

use rig_harness::harness_protocol::config::{
    self, BUILT_IN, BuiltIn, Extra, Plugins, SettingsFile,
};
use rig_harness::harness_protocol::{self, Home};
use rig_harness::pick::{Highlighted, PickPreview, Picked, Picker, TickBox, Ticked};
use rig_harness::prelude::*;
use rig_harness::services::RigHome;

use crate::reload::{Rebuild, ReloadStatus};

#[cfg(feature = "tui")]
mod parts;

/// `/plugins`.
#[derive(Default)]
pub struct PluginsPlugin;

impl Plugin for PluginsPlugin {
    fn build(&self, app: &mut App) {
        app.add_command(
            "plugins",
            "List every plugin, on and off, and turn them on and off in settings.toml; \
             `/plugins defaults` goes back to rig's defaults",
            plugins,
        );
        let mark = (preview, unhighlighted, mark);
        #[cfg(feature = "tui")]
        let mark = mark.before(rig_tui::ChoiceSystems);
        app.add_systems(Update, mark);
    }
}

/// One plugin as `/plugins` shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    /// Its type path, which settings.toml names.
    plugin: String,
    /// Its crate, the top of its place in the tree.
    krate: String,
    /// What the list shows: a built-in's short name, an extra's crate.
    name: String,
    /// Whether its own choice in settings.toml is on.
    on: bool,
    /// Whether the settings enable it, ignoring dependencies loaded at runtime.
    enabled: bool,
    /// Whether rig's defaults turn it on here: an extra always.
    default: bool,
    /// The `target_os` values it builds on, when this is none of them.
    unbuilt: Option<&'static [&'static str]>,
    /// Its state, short: `on`, `off`, or why it is off.
    state: String,
    /// What goes when it is off, for an essential plugin.
    essential: Option<&'static str>,
    /// Everything about it, for the preview.
    about: String,
}

/// A part of the status line, a setting rather than a plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Part {
    /// Its items' name, which `[status] hide` takes.
    name: &'static str,
    /// What the list shows.
    label: &'static str,
    /// Whether the running `[status] hide` leaves it out.
    shown: bool,
}

/// A row of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Node {
    /// A crate or `crate/area`, as named in `[plugins] off`.
    Branch(String),
    /// A plugin with its own tick.
    Plugin(Row),
    /// The branch of the status line's parts.
    Parts,
    Part(Part),
}

/// The label of the branch of the status line's parts.
const PARTS: &str = "Status line parts";

/// The `/plugins` list against settings.toml: its plugins, its tree, and
/// the file as read with what it turns on, which changes are tried on.
struct Tree {
    /// The tree's rows in its order, each with the position of its branch.
    nodes: Vec<(Node, Option<usize>)>,
    file: SettingsFile,
    before: Plugins,
}

/// What ticking a [`Tree`]'s rows makes of settings.toml.
struct Trial<'a> {
    /// The changes to write: a plugin or a branch and whether it is on.
    changes: Vec<(&'a str, bool)>,
    /// What the file turns on with them, or why it would not read.
    after: Result<Cow<'a, Plugins>, config::Error>,
    /// The plugins ticked on that do not build here, which stay off.
    unbuilt: Vec<&'a Row>,
}

impl Tree {
    /// The tree of the plugins `before` that `file` turns on, with whether
    /// `running` holds each and the plugin that added it, and the status
    /// line's `parts`.
    fn new(
        file: SettingsFile,
        before: Plugins,
        running: &[(&str, Option<&str>)],
        parts: Vec<Part>,
    ) -> Self {
        let rows = rows(&before, running);
        let mut nodes = nodes(rows, &before.off);
        if !parts.is_empty() {
            let branch = nodes.len();
            nodes.push((Node::Parts, None));
            for part in parts {
                nodes.push((Node::Part(part), Some(branch)));
            }
        }
        Tree {
            nodes,
            file,
            before,
        }
    }

    /// In tree order, optionally only under one branch. Its subtree ends
    /// at the first parent outside it, including the next root.
    fn rows(&self, branch: Option<usize>) -> impl Iterator<Item = &Row> {
        self.nodes
            .iter()
            .skip(branch.map_or(0, |at| at + 1))
            .take_while(move |(_, parent)| *parent >= branch)
            .filter_map(|(node, _)| match node {
                Node::Plugin(row) => Some(row),
                _ => None,
            })
    }

    /// Each plugin's own choice, each branch out of `[plugins] off`.
    fn on(&self, node: &Node) -> bool {
        match node {
            Node::Branch(name) => !self.before.off.contains(name),
            Node::Plugin(row) => row.on,
            Node::Parts => true,
            Node::Part(part) => part.shown,
        }
    }

    /// rig's defaults: each plugin's default, every branch and part on.
    fn defaults(&self) -> Vec<bool> {
        self.nodes
            .iter()
            .map(|(node, _)| match node {
                Node::Plugin(row) => row.default,
                _ => true,
            })
            .collect()
    }

    /// The plugins and branches `on` changes, including unbuilt plugins.
    fn changed<'a>(&'a self, on: &'a [bool]) -> impl Iterator<Item = (&'a Node, bool)> {
        self.nodes
            .iter()
            .zip(on)
            .filter_map(move |((node, _), &now)| {
                (!matches!(node, Node::Parts | Node::Part(_)) && self.on(node) != now)
                    .then_some((node, now))
            })
    }

    /// What ticking the nodes as `on` makes of settings.toml, tried on a
    /// copy of it.
    fn trial<'a>(&'a self, on: &'a [bool]) -> Trial<'a> {
        let mut changes = Vec::new();
        let mut unbuilt = Vec::new();
        for (node, now) in self.changed(on) {
            match node {
                Node::Parts | Node::Part(_) => {}
                Node::Branch(name) => changes.push((name.as_str(), now)),
                Node::Plugin(row) if now && row.unbuilt.is_some() => unbuilt.push(row),
                Node::Plugin(row) => changes.push((row.plugin.as_str(), now)),
            }
        }
        let after = if changes.is_empty() {
            Ok(Cow::Borrowed(&self.before))
        } else {
            let mut file = self.file.clone();
            config::turn(&mut file, &changes)
                .and_then(|_| config::plugins(&file))
                .map(Cow::Owned)
        };
        Trial {
            changes,
            after,
            unbuilt,
        }
    }

    /// What the preview says of node `node` while `on` is ticked.
    fn about(&self, node: usize, on: &[bool]) -> String {
        match self.nodes.get(node) {
            Some((Node::Branch(name), _)) => self.branch_about(name, node, on),
            Some((Node::Parts, _)) => PARTS_ABOUT.to_owned(),
            Some((Node::Part(part), _)) => part.about(),
            Some((Node::Plugin(row), _)) => row.about.clone(),
            None => String::new(),
        }
    }

    /// What the preview says of the branch `name` at node `node` while `on`
    /// is ticked: the state its tick box shows, what Enter does there and an
    /// unticked branch above it, then the plugins it holds.
    fn branch_about(&self, name: &str, node: usize, on: &[bool]) -> String {
        // The state and Enter come before the list of plugins: the pane does
        // not scroll.
        const COUNTS: &str = "Enter turns it back on, and what is under it follows its own \
                              ticks. While it is off, the choices under it count as off, though \
                              another plugin can still turn one on.";
        const KEEPS: &str = "Enter turns it off, into [plugins] off, and each plugin keeps its \
                             own choice for when it is back on.";
        let held: Vec<_> = self.rows(Some(node)).map(|row| row.name.as_str()).collect();
        let parents: Vec<_> = self.nodes.iter().map(|(_, parent)| *parent).collect();
        let ticked: Vec<usize> = (on.iter().enumerate())
            .filter_map(|(at, on)| on.then_some(at))
            .collect();
        let parent = |at: usize| parents.get(at).copied().flatten();
        let above = std::iter::successors(parent(node), |at| parent(*at))
            .find(|at| !ticked.contains(at))
            .and_then(|at| match self.nodes.get(at) {
                Some((Node::Branch(name), _)) => Some(name.as_str()),
                _ => None,
            });
        let named = self.before.off.iter().any(|off| off == name);
        let own = ticked.contains(&node);
        let state = match (own, TickBox::of(&parents, node, &ticked)) {
            (false, _) if named => format!("Off: [plugins] off names it. {COUNTS}"),
            (false, _) => {
                format!("Off if you write this on leaving: it goes into [plugins] off. {COUNTS}")
            }
            (true, TickBox::Off) => "On, but every plugin under it is unticked or held off by a \
                                     branch. Enter ticks everything under it."
                .to_owned(),
            (true, TickBox::Mixed) => format!(
                "Partly on: some plugins under it are unticked or held off by a branch. {KEEPS}"
            ),
            (true, TickBox::On) => format!("On. {KEEPS}"),
        };
        let back = if named && own {
            "Comes out of [plugins] off if you write this on leaving. "
        } else {
            ""
        };
        let up = above.map_or_else(String::new, |up| {
            format!(
                " {up} above it is off, so this branch's choices count as off until {up} is \
                 back on."
            )
        });
        format!(
            "{name}\n{back}{state}{up}\n\nBranch of {} plugins: {}.\n",
            held.len(),
            held.join(", ")
        )
    }
}

/// What the preview says of the branch of the status line's parts.
const PARTS_ABOUT: &str = "Status line parts\nSettings, not plugins: the parts of the status line \
under the input, as [status] hide in settings.toml leaves them in or out.\n\nEnter on a part \
shows or hides it at once, and writes [status] hide; unticking the branch hides them all. A part a \
plugin draws without declaring it shows here once it is drawn.\n";

impl Part {
    /// What the preview says of it.
    fn about(&self) -> String {
        format!(
            "{}\nStatus line part `{}`, a setting\n\nEnter shows or hides it at once, and \
             writes [status] hide in settings.toml. Other plugins still read it.\n",
            self.label, self.name
        )
    }
}

impl Trial<'_> {
    fn count(&self) -> usize {
        self.changes.len() + self.unbuilt.len()
    }

    /// What the file turns on with the changes, when it reads.
    fn after(&self) -> Option<&Plugins> {
        self.after.as_deref().ok()
    }
}

/// Whether `plugins` turns `plugin` on.
fn runs(plugins: &Plugins, plugin: &str) -> bool {
    plugins.on.iter().any(|on| on == plugin)
}

/// The `/plugins` list: its tree, against settings.toml, and the agent it
/// is for.
#[derive(Component, Clone)]
struct PluginsPicker {
    tree: Arc<Tree>,
    agent: Entity,
}

/// The question asked on leaving the list with changes: the list's tree,
/// which nodes are ticked, the node highlighted and the answers offered.
#[derive(Component)]
struct LeaveQuestion {
    list: PluginsPicker,
    on: Vec<bool>,
    at: usize,
    answers: &'static [Leave],
}

/// An answer to [`LeaveQuestion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leave {
    /// Write the changes and rebuild once no turn runs.
    Reload,
    /// Write the changes for the next start.
    Later,
    /// Back to the list, with the ticks.
    Edit,
    /// Close the list and write nothing.
    Discard,
}

impl Leave {
    /// Its label in the question.
    fn label(self) -> &'static str {
        match self {
            Leave::Reload => "Reload now",
            Leave::Later => "Later, at the next start",
            Leave::Edit => "Keep editing",
            Leave::Discard => "Leave without writing",
        }
    }
}

/// `/plugins`: the picker on an interactive terminal, else the list;
/// `/plugins defaults`: the question about going back to rig's defaults.
fn plugins(
    In(args): In<CommandArgs>,
    home: Option<Res<RigHome>>,
    invoked: Option<Res<Invoked>>,
    running: Query<(&Name, Option<&ProvidedBy>), With<PluginSource>>,
    slash_commands: Query<&Name, With<SlashCommand>>,
    #[cfg(feature = "tui")] mut status: parts::Status,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let defaults = match args.args.as_str() {
        "" => false,
        "defaults" => true,
        other => {
            notices.write(Notice::error(
                args.agent,
                format!("/plugins takes nothing or `defaults`, not `{other}`."),
            ));
            return;
        }
    };
    let settings = settings_path(home.as_deref());
    let read = SettingsFile::read(&settings)
        .and_then(|file| config::plugins(&file).map(|chosen| (file, chosen)));
    let (file, chosen) = match read {
        Ok(read) => read,
        Err(why) => {
            // An unknown plugin's refusal names its own fix.
            let fix = match &why {
                config::Error::Unavailable { plugin, .. } => {
                    format!("`rig plugin disable {plugin}` in a shell turns it off.")
                }
                _ => "Edit the file to fix it.".to_owned(),
            };
            notices.write(Notice::error(
                args.agent,
                format!(
                    "{} does not read, so /plugins cannot tell which plugins are on: {why}\n{fix}",
                    settings.display()
                ),
            ));
            return;
        }
    };
    let running: Vec<_> = running
        .iter()
        .map(|(name, by)| {
            let by = by
                .and_then(|by| running.get(by.0).ok())
                .map(|(name, _)| config::built_in(name).map_or(name.as_str(), |it| it.name));
            (name.as_str(), by)
        })
        .collect();
    #[cfg(feature = "tui")]
    let parts = status.parts();
    #[cfg(not(feature = "tui"))]
    let parts = Vec::new();
    let list = PluginsPicker {
        tree: Arc::new(Tree::new(file, chosen, &running, parts)),
        agent: args.agent,
    };
    let tree = &list.tree;
    let interactive = invoked.is_some_and(|invoked| invoked.interactive());
    if defaults {
        let on = tree.defaults();
        #[cfg(feature = "tui")]
        let hidden = || status.hidden(&settings);
        #[cfg(not(feature = "tui"))]
        let hidden = || hidden_in(&settings);
        let hides = !hidden().is_empty();
        let unchanged = tree.changed(&on).next().is_none();
        if unchanged && !hides {
            notices.write(Notice::info(
                args.agent,
                format!("{} already runs rig's defaults.", settings.display()),
            ));
            return;
        }
        // The question needs a terminal to show it, and without one
        // nothing is written, `[status] hide` included.
        if !interactive {
            let mut commands: Vec<String> = (tree.trial(&on).changes.iter())
                .map(|(name, on)| {
                    let verb = if *on { "enable" } else { "disable" };
                    format!("  rig plugin {verb} {name}")
                })
                .collect();
            if hides {
                commands.push(format!(
                    "  delete the `hide` line under [status] in {}",
                    settings.display()
                ));
            }
            notices.write(Notice::error(
                args.agent,
                format!(
                    "/plugins defaults asks before it writes, which needs rig on a terminal. \
                     These go back to rig's defaults:\n{}",
                    commands.join("\n")
                ),
            ));
            return;
        }
        if hides {
            let hidden = hidden();
            if !cfg!(feature = "tui") || !hidden.is_empty() {
                let changes: Vec<_> = hidden.iter().map(|name| (name.as_str(), true)).collect();
                #[cfg(feature = "tui")]
                let written = status.switch(&settings, &changes);
                #[cfg(not(feature = "tui"))]
                let written = write_hide(&settings, &changes);
                notices.write(shown_again(&settings, &hidden, args.agent, written));
            }
        }
        if unchanged {
            return;
        }
        ask(&mut commands, list, on, 0, &slash_commands);
        return;
    }
    if !interactive {
        let names = tree.rows(None).map(|row| row.name.len()).max().unwrap_or(0);
        let paths = tree
            .rows(None)
            .map(|row| row.plugin.len())
            .max()
            .unwrap_or(0);
        let lines: Vec<String> = tree
            .rows(None)
            .map(|row| {
                format!(
                    "{:<names$}  {:<paths$}  {}",
                    row.name, row.plugin, row.state
                )
            })
            .collect();
        notices.write(Notice::info(args.agent, lines.join("\n")));
        return;
    }
    let on: Vec<_> = tree.nodes.iter().map(|(node, _)| tree.on(node)).collect();
    open_list(&mut commands, list, &on, 0);
}

/// Opens the list with `on` ticked and node `at` selected.
fn open_list(commands: &mut Commands, list: PluginsPicker, on: &[bool], at: usize) {
    let tree = &list.tree;
    let mut picker = Picker::new("Plugins").for_agent(list.agent).multiple();
    picker.selected = at;
    picker.items = tree
        .nodes
        .iter()
        .zip(on)
        .map(|((node, parent), ticked)| {
            let (label, more) = match node {
                Node::Branch(name) => (
                    name.split_once('/').map_or(name.as_str(), |(_, area)| area),
                    name.clone(),
                ),
                Node::Parts => (PARTS, "[status] hide".to_owned()),
                Node::Part(part) => (part.label, format!("[status] hide: {}", part.name)),
                // Typing a type path finds its plugin.
                Node::Plugin(row) => (row.name.as_str(), format!("{}: {}", row.plugin, row.state)),
            };
            PickItem {
                checked: *ticked,
                more: Some(more),
                parent: *parent,
                ..PickItem::new(label, "")
            }
        })
        .collect();
    annotate(&mut picker, tree, on);
    // The terminal view gives the preview its half of the screen from the
    // first frame only when the picker comes with one.
    let shown = tree.about(at, on);
    let mut list = commands.spawn((picker, PickPreview::Text(shown), list));
    #[cfg(feature = "tui")]
    list.insert(rig_tui::ChoiceKeys(vec![(
        rig_tui::crossterm::event::KeyCode::Enter,
        rig_tui::ChoiceAction::Tick,
    )]));
    list.observe(leave);
}

/// Project the same trial onto a new list or one already on screen.
fn annotate(picker: &mut Picker, tree: &Tree, on: &[bool]) {
    let trial = tree.trial(on);
    let keys = "Enter ticks or unticks a plugin or a branch, → and ← open and close branches, \
                Esc leaves, type to find. Status line parts apply at once.";
    picker.body = match trial.count() {
        0 => format!("{keys} Nothing is written until you leave."),
        1 => format!("{keys} 1 change: leaving asks whether to reload now or later."),
        changes => {
            format!("{keys} {changes} changes: leaving asks whether to reload now or later.")
        }
    };
    let nodes = picker.items.iter_mut().zip(tree.nodes.iter().zip(on));
    for (at, (item, ((node, parent), &now))) in nodes.enumerate() {
        item.detail = Some(match node {
            Node::Parts => parts_detail(tree, on),
            Node::Part(_) if now && ticked(on, *parent) => "shown".to_owned(),
            Node::Part(_) => "hidden".to_owned(),
            Node::Branch(_) => branch_detail(tree, at, (tree.on(node), now), &trial),
            Node::Plugin(row) => detail(row, now, &trial),
        });
    }
}

/// The names `[status] hide` in the settings file at `path` hides; none
/// when the file does not read.
fn hidden_in(path: &std::path::Path) -> Vec<String> {
    let file = SettingsFile::read(path).ok();
    (file.as_ref())
        .and_then(|file| file.document.get("status")?.get("hide")?.as_array())
        .into_iter()
        .flatten()
        .filter_map(|name| name.as_str().map(str::to_owned))
        .collect()
}

/// Shows each part `changes` names `true` and hides each named `false`, in
/// `[status] hide` of the settings file at `path`, keeping every other
/// line, name and comment.
///
/// # Errors
///
/// When the file does not read, its `[status]` is not a table or its `hide`
/// not a list, or it cannot be written, naming the file.
fn write_hide(path: &std::path::Path, changes: &[(&str, bool)]) -> Result<(), config::Error> {
    config::edit(path, |file| {
        let hides = changes.iter().any(|(_, shown)| !shown);
        if !hides && file.document.get("status").is_none() {
            return Ok((false, ()));
        }
        let path = file.path.clone();
        let problem = |problem: &str| config::Error::Table {
            path: path.clone(),
            table: "status".to_owned(),
            problem: problem.to_owned(),
        };
        let table =
            config::table(&mut file.document, "status").ok_or_else(|| problem("not a table"))?;
        if table.get("hide").is_some_and(|hide| !hide.is_array()) {
            return Err(problem("its hide is not a list"));
        }
        let changed = changes.iter().fold(false, |changed, (name, shown)| {
            let switched = if *shown {
                config::drop_name(table, "hide", name)
            } else {
                config::add_name(table, "hide", name)
            };
            switched | changed
        });
        Ok((changed, ()))
    })?;
    Ok(())
}

/// What `/plugins defaults` tells `agent` once it has written the file at
/// `path` to show every part of `hidden` again, or why it could not.
fn shown_again(
    path: &std::path::Path,
    hidden: &[String],
    agent: Entity,
    written: Result<(), config::Error>,
) -> Notice {
    match written {
        Ok(()) => Notice::info(
            agent,
            format!(
                "{}: every status line part is shown again; [status] hide named {}.",
                path.display(),
                hidden.join(", ")
            ),
        ),
        Err(why) => Notice::error(agent, format!("{} is unchanged: {why}", path.display())),
    }
}

fn ticked(on: &[bool], parent: Option<usize>) -> bool {
    parent.and_then(|at| on.get(at)).copied().unwrap_or(false)
}

/// A part is shown when both it and its branch are ticked.
fn parts_shown<'a>(tree: &'a Tree, on: &'a [bool]) -> impl Iterator<Item = (&'a Part, bool)> {
    tree.nodes
        .iter()
        .zip(on)
        .filter_map(move |((node, parent), &now)| match node {
            Node::Part(part) => Some((part, now && ticked(on, *parent))),
            _ => None,
        })
}

fn parts_detail(tree: &Tree, on: &[bool]) -> String {
    let parts = parts_shown(tree, on);
    let (count, hidden) = parts.fold((0, 0), |(count, hidden), (_, shown)| {
        (count + 1, hidden + usize::from(!shown))
    });
    match hidden {
        0 => "all shown".to_owned(),
        hidden => format!("{hidden} of {count} hidden"),
    }
}

/// What the list shows beside the branch at `at`, on in settings.toml or
/// not and ticked or not (`was`, `now`) as `trial` tries.
fn branch_detail(tree: &Tree, at: usize, (was, now): (bool, bool), trial: &Trial) -> String {
    match (was, now) {
        (true, false) => "- off".to_owned(),
        (false, true) => "+ on".to_owned(),
        (false, false) => "off ([plugins] off)".to_owned(),
        (true, true) => {
            let plugins = trial.after().unwrap_or(&tree.before);
            let (on, count) = tree.rows(Some(at)).fold((0, 0usize), |(on, count), row| {
                (on + usize::from(runs(plugins, &row.plugin)), count + 1)
            });
            format!("{on} of {count} on")
        }
    }
}

/// What the list shows beside `row`, ticked or not (`now`), as `trial`
/// tries: its state, or how the ticks change it.
fn detail(row: &Row, now: bool, trial: &Trial) -> String {
    if let Some(targets) = row.unbuilt.filter(|_| now && !row.on) {
        return format!("+ on, but it builds on {} only", targets.join("/"));
    }
    let Some(after) = trial.after() else {
        return row.state.clone();
    };
    let will = runs(after, &row.plugin);
    let what = (row.essential.filter(|_| row.enabled && !will))
        .map(|what| format!(", takes away {what}"))
        .unwrap_or_default();
    match (row.on, now) {
        (true, false) => format!("- off{what}"),
        (false, true) => match after.off_with(&row.plugin) {
            Some(branch) => format!("+ on, still off with its branch {branch}"),
            None => "+ on".to_owned(),
        },
        // With the own choice unchanged, only a branch can change the result.
        _ if row.enabled != will => {
            let word = if will { "+ on" } else { "- off" };
            format!("{word} with its branch{what}")
        }
        _ => row.state.clone(),
    }
}

/// Which of `count` nodes `positions` ticks.
fn ticks(count: usize, positions: &[usize]) -> Vec<bool> {
    let mut on = vec![false; count];
    for &index in positions {
        if let Some(tick) = on.get_mut(index) {
            *tick = true;
        }
    }
    on
}

/// Every plugin, rig's and then the extras, in the tree's order
/// ([`config::tree_order`]), with their own choice in `chosen`, the
/// branch keeping each off, and whether `running` holds each and the
/// plugin that added it.
fn rows(chosen: &Plugins, running: &[(&str, Option<&str>)]) -> Vec<Row> {
    let row = |krate: &str, plugin: &str, name: String, builtin: Option<&BuiltIn>| {
        let on = chosen.own.iter().any(|own| own == plugin);
        let branch_off = chosen.off_with(plugin);
        let found = running.iter().find(|(runs, _)| *runs == plugin);
        let runs = found.is_some();
        let by = found.and_then(|(_, by)| *by);
        let enabled = on && branch_off.is_none();
        let runs_on = enabled || by.is_some();
        let essential = builtin.and_then(|it| it.essential);
        let unbuilt = builtin.filter(|it| !it.available()).map(|it| it.targets);
        let word = |on: bool| if on { "on" } else { "off" };
        let prefix = if builtin.is_some() {
            ""
        } else {
            "Your plugins · "
        };
        let mut about = format!("{name}\n{prefix}{}\n{plugin}\n\n", place(krate, plugin));
        if let Some(it) = builtin {
            let _ = write!(about, "default {} · ", word(it.on));
        }
        let _ = write!(about, "{} in settings · ", word(on));
        let mut state = if let Some(branch) = branch_off {
            let held = format!("off with its branch {branch}");
            let _ = write!(about, "{held} · ");
            held
        } else {
            word(on).to_owned()
        };
        if let Some(by) = by {
            state = format!("on, added by {by}");
            let _ = writeln!(about, "running now, added by {by}");
        } else if runs {
            about.push_str("running now\n");
        } else {
            about.push_str("not running\n");
        }
        if let Some(it) = builtin.filter(|it| !it.targets.is_empty()) {
            let _ = writeln!(about, "Builds on {} only.", it.targets.join(" and "));
        }
        if let Some(branch) = branch_off.filter(|_| by.is_none()) {
            let _ = writeln!(
                about,
                "Its branch {branch} is off ([plugins] off), which keeps it off whatever its own \
                 choice. Enter changes only its own choice; Enter on {branch} turns the branch \
                 back on."
            );
        }
        if runs_on != runs {
            state.push_str(" · next reload");
            about.push_str(if runs_on {
                "Takes effect at the next reload.\n"
            } else {
                "Runs until the next reload.\n"
            });
        }
        if let Some(targets) = unbuilt {
            state = format!("off here: {} only", targets.join("/"));
        }
        if let Some(what) = essential {
            if runs_on {
                let _ = writeln!(about, "Essential: turning it off takes away {what}.");
            } else {
                let _ = write!(state, " [warning: takes away {what}]");
                let _ = writeln!(about, "Warning: off, which takes away {what}.");
            }
        }
        about.push('\n');
        if let Some(it) = builtin {
            about.push_str(it.about);
        }
        Row {
            plugin: plugin.to_owned(),
            krate: krate.to_owned(),
            name,
            on,
            enabled,
            default: builtin.is_none_or(|it| it.on && it.available()),
            unbuilt,
            state,
            essential,
            about,
        }
    };
    let built_ins = BUILT_IN
        .iter()
        .map(|it| row(it.krate, it.plugin, it.name.to_owned(), Some(it)));
    let extras = chosen.extra.iter().map(|extra| {
        let name = extra_name(extra, &chosen.extra);
        let mut row = row(&extra.krate, &extra.plugin, name, None);
        let _ = write!(row.about, "From {}.", extra.source);
        row
    });
    // Every extra's crate is after rig's.
    config::tree_order(built_ins.chain(extras).collect(), |row: &Row| {
        (row.krate.as_str(), row.plugin.as_str())
    })
}

/// The terminal's plugin list for another front, without crate paths or repository URLs.
/// `chosen` describes the settings file, while `on` reports the running session.
pub fn catalogue(world: &mut World, chosen: &Plugins) -> Vec<serde_json::Value> {
    use serde_json::json;
    let mut query = world.query_filtered::<(&Name, Option<&ProvidedBy>), With<PluginSource>>();
    let running: Vec<_> = query
        .iter(world)
        .map(|(name, by)| {
            let by = by
                .and_then(|by| world.get::<Name>(by.0))
                .map(|name| config::built_in(name).map_or(name.as_str(), |it| it.name));
            (name.as_str(), by)
        })
        .collect();
    let tree = nodes(rows(chosen, &running), &chosen.off);
    tree.iter().filter_map(|(node, parent)| {
        let parent = parent.and_then(|at| match &tree.get(at)?.0 {
            Node::Branch(name) => Some(name),
            _ => None,
        });
        Some(match node {
            Node::Branch(name) => {
                let on = running.iter().any(|(id,_)| chosen.krate(id).is_some_and(|krate| config::holds(name,krate,id)));
                json!({"id":name,"name":name,"parent":parent,"branch":true,"on":on,
                    "wanted":!chosen.off.contains(name),"default":true,"help":"","more":"","state":"","needs":[],"why":null})
            }
            Node::Plugin(row) => {
                let found = running.iter().find(|(id,_)| *id == row.plugin);
                let needs: Vec<_> = found.and_then(|(_,by)| *by).into_iter().collect();
                let builtin = config::built_in(&row.plugin);
                let help = builtin.map_or("User plugin", |it| it.about);
                let more = builtin.map_or(row.plugin.as_str(), |_| row.about.as_str());
                json!({"id":row.plugin,"name":row.name,"parent":parent,"branch":false,
                    "on":found.is_some(),"wanted":row.on,"default":row.default,"state":row.state,
                    "help":help,"more":more,"needs":needs,"why":row.essential,"unavailable":row.unbuilt.is_some()})
            }
            Node::Parts | Node::Part(_) => return None,
        })
    }).collect()
}

/// The tree over `rows`, in the tree's order: a branch for each crate and
/// each area of several plugins, or that `off` names, before what it
/// holds, and a node for each plugin, each with the position of its
/// branch.
fn nodes(rows: Vec<Row>, off: &[String]) -> Vec<(Node, Option<usize>)> {
    let mut nodes = Vec::with_capacity(rows.len());
    let mut rows = rows.into_iter().peekable();
    let mut krate = None;
    let mut parent = None;
    let (mut new_crate, mut new_area) = (true, true);
    // tree_order makes each crate and area contiguous. One look ahead
    // distinguishes singleton branches without counting their leaves.
    while let Some(row) = rows.next() {
        let mut branch = |name: String, parent, multiple| {
            if multiple || off.contains(&name) {
                nodes.push((Node::Branch(name), parent));
                Some(nodes.len() - 1)
            } else {
                parent
            }
        };
        let area = config::area(&row.plugin);
        let next = rows.peek().filter(|next| next.krate == row.krate);
        let same_area = next.is_some_and(|next| config::area(&next.plugin) == area);
        if new_crate {
            krate = branch(row.krate.clone(), None, next.is_some());
        }
        if new_area {
            parent = match area {
                Some(name) => branch(format!("{}/{name}", row.krate), krate, same_area),
                None => krate,
            };
        }
        new_crate = next.is_none();
        new_area = !same_area;
        nodes.push((Node::Plugin(row), parent));
    }
    nodes
}

/// Where a plugin of `krate` sits in the tree, for its preview: the crate,
/// and the area's title and branch name when it has one.
fn place(krate: &str, plugin: &str) -> String {
    match config::area(plugin) {
        Some(area) => {
            let words = area.replace('_', " ");
            let mut chars = words.chars();
            let title: String = chars.next().map_or_else(String::new, |first| {
                first.to_uppercase().chain(chars).collect()
            });
            format!("{title} · {krate}/{area}")
        }
        None => krate.to_owned(),
    }
}

/// Extras have disjoint labels: a crate, a crate and type separated by a
/// space, or a unique path containing `::`. Only built-ins can collide.
fn extra_name(extra: &Extra, extras: &[Extra]) -> String {
    let taken = |name: &str| BUILT_IN.iter().any(|it| it.name == name);
    let mut others = extras
        .iter()
        .filter(|other| other.krate == extra.krate && other.plugin != extra.plugin)
        .peekable();
    let last = extra.plugin.rsplit("::").next().unwrap_or_default();
    if others.peek().is_none() {
        if !taken(&extra.krate) {
            return extra.krate.clone();
        }
    } else if !others.any(|other| other.plugin.rsplit("::").next() == Some(last)) {
        let label = format!("{} {last}", extra.krate);
        if !taken(&label) {
            return label;
        }
    }
    if taken(&extra.plugin) {
        format!("{}: {}", extra.krate, extra.plugin)
    } else {
        extra.plugin.clone()
    }
}

/// Shows the highlighted row's detail beside each `/plugins` picker, as
/// its rows are ticked now.
fn preview(
    pickers: Query<
        (
            Entity,
            &PluginsPicker,
            &Picker,
            &Highlighted,
            Option<&Ticked>,
            Option<&PickPreview>,
        ),
        Or<(Changed<Highlighted>, Changed<Ticked>)>,
    >,
    mut commands: Commands,
) {
    for (entity, list, picker, highlighted, ticked, shown) in &pickers {
        if highlighted.0 >= list.tree.nodes.len() {
            continue;
        }
        let on: Vec<bool> = match ticked {
            Some(ticked) => ticks(list.tree.nodes.len(), &ticked.0),
            None => picker.items.iter().map(|item| item.checked).collect(),
        };
        let preview = PickPreview::Text(list.tree.about(highlighted.0, &on));
        if shown != Some(&preview) {
            commands.entity(entity).insert(preview);
        }
    }
}

/// What the preview says while no plugin is highlighted.
const NONE_HIGHLIGHTED: &str = "No plugin matches the filter.";

/// Says so in the preview of each `/plugins` picker whose filter left no
/// row to highlight; [`preview`] shows the plugin again once one is.
fn unhighlighted(
    mut removed: RemovedComponents<Highlighted>,
    pickers: Query<(), (With<PluginsPicker>, Without<Highlighted>)>,
    mut commands: Commands,
) {
    for entity in removed.read() {
        if pickers.contains(entity) {
            let none = PickPreview::Text(NONE_HIGHLIGHTED.to_owned());
            commands.entity(entity).insert(none);
        }
    }
}

/// The `settings.toml` path from `home`, or the environment's home.
fn settings_path(home: Option<&RigHome>) -> std::path::PathBuf {
    home.map_or_else(Home::from_env, |h| h.0.clone()).settings()
}

/// Draws `+ on`, `- off` and the count of changes on each list as the
/// user ticks, and shows or hides the status line's parts ticked at once,
/// then ticks each part as shown; a part that cannot be written is ticked
/// back, with an error notice.
fn mark(
    lists: Query<(Entity, &PluginsPicker, &Picker, &Ticked), Changed<Ticked>>,
    #[cfg(feature = "tui")] (home, highlights, mut status, mut notices): (
        Option<Res<RigHome>>,
        Query<&Highlighted>,
        parts::Status,
        MessageWriter<Notice>,
    ),
    mut commands: Commands,
) {
    for (entity, list, shown, ticked) in &lists {
        let on = ticks(list.tree.nodes.len(), &ticked.0);
        #[cfg(feature = "tui")]
        let on = {
            status.apply(home.as_deref(), list, &on, &mut notices);
            // A branch switch leaves its parts' own ticks behind: the list
            // opens again with each part ticked as shown.
            let mut running = on;
            if status.reset(&list.tree, &mut running) {
                let at = highlights.get(entity).map_or(shown.selected, |h| h.0);
                commands.entity(entity).try_despawn();
                open_list(&mut commands, list.clone(), &running, at);
                continue;
            }
            running
        };
        let mut picker = shown.clone();
        annotate(&mut picker, &list.tree, &on);
        if picker != *shown {
            commands.entity(entity).insert(picker);
        }
    }
}

/// On leaving the list: the status line's parts ticked since the last
/// frame shown or hidden, then the question when what is ticked differs
/// from settings.toml, else nothing. A front that answers with the items
/// picked rather than ticks them gives those; one that closes it without
/// ever saying what is ticked never showed it.
fn leave(
    picked: On<Picked>,
    lists: Query<(
        &PluginsPicker,
        &Picker,
        Option<&Ticked>,
        Option<&Highlighted>,
    )>,
    slash_commands: Query<&Name, With<SlashCommand>>,
    #[cfg(feature = "tui")] (home, mut status, mut notices): (
        Option<Res<RigHome>>,
        parts::Status,
        MessageWriter<Notice>,
    ),
    mut commands: Commands,
) {
    let Ok((list, shown, ticked, highlighted)) = lists.get(picked.entity) else {
        return;
    };
    let count = list.tree.nodes.len();
    let on = match (&picked.chosen, ticked) {
        (Some(chosen), _) => ticks(count, &chosen.items),
        (None, Some(ticked)) => ticks(count, &ticked.0),
        (None, None) => return,
    };
    #[cfg(feature = "tui")]
    status.apply(home.as_deref(), list, &on, &mut notices);
    if list.tree.changed(&on).next().is_none() {
        return;
    }
    let at = highlighted.map_or(shown.selected, |h| h.0);
    ask(&mut commands, list.clone(), on, at, &slash_commands);
}

/// The changes for the question and receipt. Name the branch when
/// turning on a plugin still leaves it off.
fn turned_lines(tree: &Tree, trial: &Trial, verb: &str, sep: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for (word, want) in [("on", true), ("off", false)] {
        let mut plugins = Vec::new();
        let mut branches = Vec::new();
        for &(name, on) in &trial.changes {
            if on != want {
                continue;
            }
            let Some(row) = tree.rows(None).find(|row| row.plugin == name) else {
                branches.push(name);
                continue;
            };
            let held = trial
                .after()
                .filter(|after| on && !runs(after, name))
                .and_then(|after| after.off_with(name));
            plugins.push(match held {
                Some(branch) => format!("{} (stays off with its branch {branch})", row.name),
                None => row.name.clone(),
            });
        }
        if !plugins.is_empty() {
            lines.push(format!("{verb} {word}{sep}{}", plugins.join(", ")));
        }
        if !branches.is_empty() {
            let back = if want { "back on" } else { "off" };
            lines.push(format!(
                "{verb} {back} the branches{sep}{}",
                branches.join(", ")
            ));
        }
    }
    lines
}

/// What `trial` takes away beyond the changes themselves: the plugins
/// switched by a branch, every command that brings each essential back,
/// and the plugins ticked on that do not build here.
fn sum(tree: &Tree, trial: &Trial, after: &Plugins) -> Vec<String> {
    let mut lines = Vec::new();
    for (word, gone) in [("off", true), ("on", false)] {
        let branched: Vec<_> = tree
            .rows(None)
            .filter(|row| row.enabled == gone && runs(after, &row.plugin) != gone)
            .filter(|row| row.on && after.own.contains(&row.plugin))
            .map(|row| row.name.as_str())
            .collect();
        if !branched.is_empty() {
            lines.push(format!(
                "With their branch, {word}: {}",
                branched.join(", ")
            ));
        }
    }
    for row in tree.rows(None).filter(|row| row.enabled) {
        let plugin = row.plugin.as_str();
        if let Some(what) = row.essential.filter(|_| !runs(after, plugin)) {
            // Every branch that holds it, and its own choice when that is off.
            let own = after.own.iter().any(|on| on == plugin);
            let back: Vec<String> = (after.off.iter())
                .filter(|branch| config::holds(branch, &row.krate, plugin))
                .map(String::as_str)
                .chain((!own).then_some(plugin))
                .map(|back| format!("  rig plugin enable {back}"))
                .collect();
            let these = if back.len() == 1 {
                "this brings"
            } else {
                "these bring"
            };
            lines.push(format!(
                "\nTurning off {} takes away {what}. In a shell, {these} it back:\n{}",
                row.name,
                back.join("\n")
            ));
        }
    }
    for row in &trial.unbuilt {
        let targets = row.unbuilt.unwrap_or_default().join(" and ");
        lines.push(format!(
            "\n{} stays off: it builds on {targets} only.",
            row.name
        ));
    }
    lines
}

/// Offer only choices that can be applied: an unreadable trial cannot be
/// written, and a reload needs both the command and the launcher.
fn ask(
    commands: &mut Commands,
    list: PluginsPicker,
    on: Vec<bool>,
    at: usize,
    slash: &Query<&Name, With<SlashCommand>>,
) {
    let tree = &list.tree;
    let trial = tree.trial(&on);
    let mut lines = turned_lines(tree, &trial, "Turn", ": ");
    let answers: &[Leave] = match &trial.after {
        Err(why) => {
            lines.push(format!(
                "\nWith these changes, settings.toml would not read: {why}"
            ));
            &[Leave::Edit, Leave::Discard]
        }
        Ok(after) => {
            lines.extend(sum(tree, &trial, after));
            let blocked = if !slash.iter().any(|name| name.as_str() == "/reload") {
                Some(
                    "Reloading now needs the Reload plugin, which is off; the changes apply when \
                      rig starts again.",
                )
            } else if harness_protocol::launcher().is_none() {
                Some(
                    "Reloading now needs rig started with `rig`; the changes apply when it starts \
                      again.",
                )
            } else {
                None
            };
            if let Some(why) = blocked {
                lines.push(format!("\n{why}"));
                &[Leave::Later, Leave::Edit, Leave::Discard]
            } else {
                &[Leave::Reload, Leave::Later, Leave::Edit, Leave::Discard]
            }
        }
    };
    lines.push("Esc goes back to the list.".to_owned());
    let title = match trial.count() {
        1 => "1 plugin change".to_owned(),
        count => format!("{count} plugin changes"),
    };
    let mut picker = Picker::new(title)
        .for_agent(list.agent)
        .body(lines.join("\n"));
    picker.items = (answers.iter())
        .map(|answer| PickItem::new(answer.label(), ""))
        .collect();
    drop(trial);
    let question = LeaveQuestion {
        list,
        on,
        at,
        answers,
    };
    commands.spawn((picker, question)).observe(answer);
}

/// Carries out the answer to the question: writes the changes to
/// settings.toml in one edit, and reloads for [`Leave::Reload`]; back to
/// the list for [`Leave::Edit`] or Esc. Closed with no choice where no
/// one sits at a terminal, no front showed it: nothing happens, so a
/// refused question never reopens the list.
fn answer(
    picked: On<Picked>,
    questions: Query<&LeaveQuestion>,
    invoked: Option<Res<Invoked>>,
    home: Option<Res<RigHome>>,
    status: Option<ResMut<ReloadStatus>>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Ok(question) = questions.get(picked.entity) else {
        return;
    };
    let leave = match &picked.chosen {
        Some(chosen) => chosen
            .items
            .first()
            .and_then(|index| question.answers.get(*index)),
        None if invoked.is_some_and(|invoked| invoked.interactive()) => Some(&Leave::Edit),
        None => None,
    };
    let Some(&leave) = leave else {
        return;
    };
    let list = &question.list;
    match leave {
        Leave::Edit => {
            open_list(&mut commands, list.clone(), &question.on, question.at);
            return;
        }
        Leave::Discard => return,
        Leave::Reload | Leave::Later => {}
    }
    let trial = list.tree.trial(&question.on);
    let changes = &trial.changes;
    let path = settings_path(home.as_deref());
    let edited = config::edit(&path, |file| {
        config::turn(file, changes).map(|changed| (changed, ()))
    });
    if let Err(why) = edited {
        notices.write(Notice::error(
            list.agent,
            format!("{} is unchanged: {why}", path.display()),
        ));
        return;
    }
    let said = turned_lines(&list.tree, &trial, "turned", " ");
    let then = match (leave, status) {
        (Leave::Reload, Some(mut status)) => match status.ask(list.agent, Rebuild::Build) {
            Ok(()) => "Reloading once no turn runs.",
            Err(why) => why,
        },
        _ if question.answers.contains(&Leave::Reload) => {
            "They apply when rig starts again, or at /reload."
        }
        _ => "They apply when rig starts again.",
    };
    notices.write(Notice::info(
        list.agent,
        format!("{}: {}. {then}", path.display(), said.join("; ")),
    ));
}

#[cfg(test)]
mod tests;
