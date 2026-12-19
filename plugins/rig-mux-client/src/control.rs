//! Only the addresses the user configured can be opened. A menu row carries
//! the identity it showed rather than an index into a changing directory.

use super::*;
use crossbeam_channel::{Receiver, bounded};
use rig_harness::harness_protocol::{RunDir, fs};
use rig_tui::crossterm::event::KeyCode;
use rig_tui::{AppKeyBindingsExt, KeyBinding, KeyPress, KeyPressed};
use std::collections::BTreeMap;
use std::io;

#[derive(Clone)]
enum Action {
    Switch(usize),
    Cycle(bool),
    Open(Route, Option<String>),
    Detach,
    Stop,
    List,
    Older,
    Latest,
    Reload,
}

#[derive(Component)]
struct Menu(Vec<Action>);

struct Environment {
    route: Route,
    rows: Vec<(String, String)>,
    listing: Option<Receiver<Option<Vec<(String, String)>>>>,
    offline: bool,
}

#[derive(Resource, Default)]
pub(super) struct Directory(Vec<Environment>);

impl Directory {
    fn refresh(&mut self, wake: &Wake) {
        for env in &mut self.0 {
            if env.listing.is_some() {
                continue;
            }
            let (tx, rx) = bounded(1);
            let route = env.route.clone();
            let wake = wake.clone();
            env.listing = Some(rx);
            let _ = std::thread::Builder::new()
                .name("mux-list".into())
                .spawn(move || {
                    let _ = tx.send(route.list().ok().map(|(_, rows)| rows));
                    wake.wake();
                });
        }
    }
}

fn collect(
    mut directory: ResMut<Directory>,
    workspace: Res<Workspace>,
    mut menus: Query<(&mut Picker, &mut Menu)>,
) {
    let mut refresh = false;
    for host in &mut directory.0 {
        if let Some(rx) = &host.listing
            && let Ok(rows) = rx.try_recv()
        {
            host.offline = rows.is_none();
            host.rows = rows.unwrap_or_default();
            host.listing = None;
            refresh = true;
        }
    }
    if refresh {
        for (mut picker, mut menu) in &mut menus {
            let (updated, actions) = listing(&workspace, &directory);
            picker.set_if_neq(updated);
            *menu = actions;
        }
    }
}

fn menu(world: &mut World, workspace: &Workspace) {
    let wake = world.resource::<Wake>().clone();
    let mut directory = world.resource_mut::<Directory>();
    directory.refresh(&wake);
    let rows = listing(workspace, &directory);
    world.spawn(rows);
}

fn listing(workspace: &Workspace, directory: &Directory) -> (Picker, Menu) {
    let mut picker =
        Picker::new("Sessions").body("F6 previous · F7 next · Enter selects · Esc closes");
    let mut actions = Vec::new();
    let mut add = |label: String, action| {
        picker.items.push(PickItem::new(label, ""));
        actions.push(action);
    };
    for (i, tab) in workspace.tabs.iter().enumerate() {
        add(tab.label(), Action::Switch(i));
    }
    for host in &directory.0 {
        let route = &host.route;
        let note = if host.offline { " (unavailable)" } else { "" };
        add(
            format!("New on {} · {}{note}", route.name, route.directory),
            Action::Open(route.clone(), None),
        );
        for (id, label) in &host.rows {
            if !workspace.tabs.iter().any(|t| {
                t.route.name == route.name && t.address.as_ref().is_some_and(|a| a.session == *id)
            }) {
                add(
                    format!("{} / {id} · {label}", route.name),
                    Action::Open(route.clone(), Some(id.clone())),
                );
            }
        }
    }
    add("Detach this view (leave running)".into(), Action::Detach);
    add("Stop this session".into(), Action::Stop);
    (picker, Menu(actions))
}

fn chosen(pick: On<Picked>, menus: Query<&Menu>, mut commands: Commands) {
    if let Ok(menu) = menus.get(pick.entity)
        && let Some(index) = pick.chosen.as_ref().and_then(|answer| answer.items.first())
        && let Some(action) = menu.0.get(*index)
    {
        act(&mut commands, action.clone());
    }
}

fn act(commands: &mut Commands, action: Action) {
    commands.queue(move |world: &mut World| {
        world.resource_scope(|world, mut workspace: Mut<Workspace>| {
            let mux = &mut *workspace;
            let at = mux.active;
            let count = mux.tabs.len();
            let detach = matches!(action, Action::Detach);
            // Submit follows the tail. These view commands instead retain
            // the top row of the last layout, before this key was dispatched.
            if matches!(action, Action::Older | Action::Reload)
                && let Ok((pane, view)) = world
                    .query_filtered::<(Entity, &rig_tui::TranscriptView), With<rig_tui::MainPane>>()
                    .single(world)
                && let Some((item, row)) = view.top().cloned()
            {
                world.trigger(rig_tui::ScrollTo {
                    pane,
                    item: Some(item),
                    row: rig_tui::ItemRow::Top(row),
                });
            }
            let next = match action {
                Action::List => return menu(world, mux),
                Action::Reload => {
                    if let Some(run) = RunDir::from_env() {
                        match fs::replace(&run.path().join("client-reload"), b"reload\n") {
                            Ok(()) => {
                                world.write_message(Notice::info(
                                    None,
                                    "Building the local client…",
                                ));
                            }
                            Err(error) => {
                                world.write_message(Notice::error(None, error.to_string()));
                            }
                        }
                    }
                    return;
                }
                Action::Older | Action::Latest => {
                    if let Some(tab) = mux.current()
                        && let Some(agent) = tab.state.shown.clone()
                        && let Some(history) = tab.history.get(&agent)
                        && let Some(state) = tab.state.agents.iter().find(|a| a.id == agent)
                    {
                        let start = if matches!(action, Action::Older) {
                            let start = history.start.saturating_sub(PAGE);
                            tab.windows.insert(agent.clone(), start);
                            start
                        } else {
                            tab.windows.remove(&agent);
                            state.len.saturating_sub(PAGE)
                        };
                        tab.fetch(&agent, state.revision, start);
                    }
                    return;
                }
                Action::Switch(i) => i,
                Action::Cycle(forward) if count > 1 => {
                    if forward {
                        (at + 1) % count
                    } else {
                        (at + count - 1) % count
                    }
                }
                Action::Cycle(_) => return,
                Action::Open(route, session) => {
                    mux.tabs
                        .push(Tab::start(route, session, world.resource::<Wake>().clone()));
                    count
                }
                Action::Stop => {
                    if let Some(tab) = mux.current()
                        && tab.send(Intent::Stop)
                    {
                        tab.status = "stopping".into();
                        tab.changed = true;
                        tab.stopping = true;
                    }
                    return;
                }
                Action::Detach => {
                    if at >= count {
                        return;
                    }
                    mux.tabs.remove(at);
                    if mux.tabs.is_empty() {
                        world.write_message(AppExit::Success);
                        return;
                    }
                    at.min(mux.tabs.len() - 1)
                }
            };
            if !detach {
                if at == next || next >= mux.tabs.len() {
                    return;
                }
                if let Some(tab) = mux.current() {
                    tab.position = capture(world);
                }
            }
            mux.clear(world);
            mux.active = next;
            if let Some(tab) = mux.current() {
                tab.changed = true;
                restore(world, &tab.position);
            }
            mux.paint(world);
        });
    });
}

pub(super) fn local(text: &str, workspace: &Workspace, commands: &mut Commands) -> bool {
    let text = text.trim();
    let (verb, argument) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    // A holder must never switch out from under the address its readers
    // follow. Session navigation belongs to this client.
    if verb == "/new" || verb == "/resume" && !argument.is_empty() {
        if let Some(tab) = workspace.tabs.get(workspace.active) {
            let target = argument.trim();
            if verb == "/new" && !target.is_empty() {
                commands.write_message(Notice::warn(None, "/new takes no arguments"));
            } else if let Some(index) = workspace.tabs.iter().position(|candidate| {
                candidate
                    .address
                    .as_ref()
                    .is_some_and(|a| a.environment == tab.route.environment && a.session == target)
            }) {
                act(commands, Action::Switch(index));
            } else {
                act(
                    commands,
                    Action::Open(
                        tab.route.clone(),
                        (!target.is_empty()).then(|| target.to_owned()),
                    ),
                );
            }
        }
        return true;
    }
    let action = match text {
        "/sessions" | "/resume" => Action::List,
        "/client reload" => Action::Reload,
        _ if verb == "/client" => {
            commands.write_message(Notice::warn(
                None,
                "Use /client reload to rebuild the local client",
            ));
            return true;
        }
        "/older" => Action::Older,
        "/latest" => Action::Latest,
        "/detach" => Action::Detach,
        "/quit" => {
            commands.write_message(AppExit::Success);
            return true;
        }
        _ => return false,
    };
    act(commands, action);
    true
}

/// Pickers normally take all keys. The two switch bindings must remain
/// reachable while an owner is waiting for an answer, even when offline.
#[derive(Component)]
struct Cycle;

fn while_choosing(
    input: Res<rig_tui::InputContext>,
    choices: Query<(), With<RemoteChoice>>,
    keys: Query<(Entity, &KeyBinding), With<Cycle>>,
    mut pending: ResMut<rig_tui::PendingInput>,
    mut commands: Commands,
) {
    use rig_tui::crossterm::event::{Event, KeyEventKind};
    if !input.picking().is_some_and(|e| choices.contains(e)) {
        return;
    }
    let Some(rig_tui::KeyInput::Event(Event::Key(key))) = pending.0.first() else {
        return;
    };
    if key.kind == KeyEventKind::Press
        && let Some((entity, _)) = keys
            .iter()
            .find(|(_, binding)| binding.keys.presses() == [KeyPress::of(key)])
    {
        pending.0.remove(0);
        commands.trigger(KeyPressed {
            entity,
            agent: None,
            released: false,
        });
    }
}

pub(super) fn install(app: &mut App) {
    app.init_resource::<Directory>()
        .add_systems(Update, collect.before(rig_tui::ChoiceSystems))
        .add_systems(
            rig_tui::TuiKeys,
            while_choosing.in_set(rig_tui::InputSystems::Filter),
        )
        .add_observer(chosen);
    for (key, label, action) in [
        (5, "Sessions", Action::List),
        (6, "Previous session", Action::Cycle(false)),
        (7, "Next session", Action::Cycle(true)),
    ] {
        let cycle = matches!(action, Action::Cycle(_));
        let binding = app.add_key_binding(
            KeyBinding::new(KeyPress::key(KeyCode::F(key)), label),
            move |pressed: On<KeyPressed>, mut commands: Commands| {
                if !pressed.released {
                    act(&mut commands, action.clone());
                }
            },
        );
        if cycle && let Some(entity) = binding {
            app.world_mut().entity_mut(entity).insert(Cycle);
        }
    }
    for (name, help) in [
        ("/sessions", "Switch, open, detach or stop a session"),
        ("/client", "reload: rebuild this graphical client"),
        ("/older", "Fetch older messages"),
        ("/latest", "Return to recent messages"),
        ("/detach", "Leave this session running"),
    ] {
        register(app.world_mut(), name, help, true);
    }
    app.world_mut().spawn(
        rig_tui::CompletionSource::arg("client").candidate("reload", "Rebuild the local client"),
    );
}

pub(super) fn routes() -> io::Result<Vec<Route>> {
    let home = Home::from_env();
    let file = home.root().join("client/environments.json");
    let local = Route {
        name: "local".into(),
        environment: String::new(),
        directory: std::env::current_dir()?.display().to_string(),
        launcher: std::env::var("RIG_MUX_LAUNCHER").unwrap_or_else(|_| "rig".into()),
        remote: None,
    };
    let mut routes = vec![local];
    if let Some(bytes) = fs::optional(fs::read(file))? {
        for (name, remote) in serde_json::from_slice::<BTreeMap<String, link::Remote>>(&bytes)? {
            if name == "local"
                || name.is_empty()
                || remote.environment.is_empty()
                || remote.ssh.starts_with('-')
                || !remote.launcher.starts_with('/')
                || !remote.directory.starts_with('/')
            {
                return Err(io::Error::other(format!(
                    "invalid remote environment {name}"
                )));
            }
            routes.push(Route {
                name,
                environment: remote.environment.clone(),
                directory: remote.directory.clone(),
                launcher: remote.launcher.clone(),
                remote: Some(remote),
            });
        }
    }
    Ok(routes)
}

pub(super) fn discover(routes: Vec<Route>, wake: &Wake) -> Directory {
    let mut directory = Directory(
        routes
            .into_iter()
            .map(|route| Environment {
                route,
                rows: Vec::new(),
                listing: None,
                offline: false,
            })
            .collect(),
    );
    directory.refresh(wake);
    directory
}

#[cfg(test)]
mod tests;
