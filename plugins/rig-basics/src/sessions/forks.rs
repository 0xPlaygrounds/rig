//! In-session branch navigation with `/tree` and rewind, and independent session
//! extraction with `/fork`. Enable [`ForksPlugin`] to add these commands.

use std::collections::HashMap;
use std::io;
use std::sync::Arc;

use rig_core::conversation::{Entry, Lineage};
use rig_core::serde_json;
use rig_ecs::commands::{AppCommandsExt, CommandArgs};
use rig_ecs::fork::{ForkAgent, ForkBase, ForkResult, ForkedFrom};
use rig_ecs::prelude::*;
use rig_ecs::session_log::{SessionLog, SessionStore};
#[cfg(test)]
use rig_harness::harness_protocol::Home;
use rig_harness::host::cli::Cli;
use rig_harness::pick::{Highlighted, PickPreview, Picked, Picker};
use rig_harness::prelude::{RigHome, SessionPaths, ShownAgent, StoreOpener};
use rig_memory::{Session, SessionError, history, summarized_in_log};

use crate::agent_picker::{AgentPickerPlugin, BranchGrouping, show};
use crate::session_picker::{SessionPicker, SessionPickerPlugin, SessionSource};
use tree::{BranchLabels, Label, Row, Selection, Snapshot, Tree, TreeFilter, project_tree};

#[cfg(feature = "tui")]
mod rewind;
mod summary;
pub(crate) mod tree;

/// `/tree`, `/fork`, rewind with the `tui` feature, and `/agents`.
#[derive(Default)]
pub struct ForksPlugin;

impl Plugin for ForksPlugin {
    fn build(&self, app: &mut App) {
        app.ensure_plugin(SessionPickerPlugin);
        rig_harness::load::<AgentPickerPlugin>(app, "rig-basics", "");
        app.insert_resource(BranchGrouping(true));
        app.register_type::<BranchLabels>()
            .add_command(
                "tree",
                "Browse branches: /tree [all|user|no-tools|labeled], /tree label [m4] [text]",
                browse,
            )
            .add_command("fork", "Extract a new session: /fork [at|<message>]", fork)
            .add_systems(Update, preview);
        #[cfg(feature = "tui")]
        rewind::add(app);
    }
}

fn saved(world: &mut World, agent: Entity) -> Result<AgentId, SessionError> {
    let missing = || io::Error::other("the session is not logged or the agent is gone");
    let log = world
        .get_resource::<SessionLog>()
        .cloned()
        .ok_or_else(missing)?;
    let id = world.get::<AgentId>(agent).cloned().ok_or_else(missing)?;
    if world.get_resource::<SessionStore>().is_none() {
        return Err(missing().into());
    }
    let mut conversation = world.get_mut::<Conversation>(agent).ok_or_else(missing)?;
    let changes = log.checkpoint(&id, &mut conversation)?;
    world.write_message_batch(
        changes
            .into_iter()
            .map(|change| ConversationChanged { agent, change }),
    );
    Ok(id)
}

fn snapshots(world: &mut World, agent: Entity) -> Result<Vec<Snapshot>, SessionError> {
    let missing = || io::Error::other("the session is not logged or the agent is gone");
    let id = world.get::<AgentId>(agent).ok_or_else(missing)?;
    let family = tree::family(id, world.get::<ForkedFrom>(agent)).to_owned();
    let mut agents = world.query::<(Entity, &AgentId, Option<&ForkedFrom>)>();
    let mut members: Vec<_> = agents
        .iter(world)
        .filter(|(_, id, from)| tree::family(id, *from) == family)
        .map(|(entity, id, _)| (&id.0, entity))
        .collect();
    // Prefer cuts in the shown branch when multiple logs hold the same node.
    members.sort_by(|a, b| (a.1 != agent, a).cmp(&(b.1 != agent, b)));
    let members: Vec<_> = members.into_iter().map(|(_, entity)| entity).collect();
    let store = world
        .get_resource::<SessionStore>()
        .cloned()
        .ok_or_else(missing)?;
    let mut snapshots = Vec::with_capacity(members.len());
    for entity in members {
        let id = saved(world, entity)?;
        let live = world.get::<Conversation>(entity).ok_or_else(missing)?;
        snapshots.push(Snapshot {
            entity,
            base: world.get::<ForkBase>(entity).cloned(),
            from: world.get::<ForkedFrom>(entity).cloned(),
            live: live.0.clone(),
            history: history(&*store.0, &id.0)?,
            archives: summarized_in_log(&*store.0, &id.0)?,
            id,
        });
    }
    Ok(snapshots)
}

#[derive(Component)]
struct Browsing {
    tree: Tree,
    rows: Vec<Row>,
    versions: HashMap<Entity, (Lineage, u64)>,
}

fn browse(In(args): In<CommandArgs>, mut commands: Commands) {
    commands.queue(move |world: &mut World| {
        let agent = args.agent;
        let snapshots = match snapshots(world, agent) {
            Ok(snapshots) => snapshots,
            Err(error) => {
                world.write_message(Notice::error(agent, format!("Cannot open branch history: {error}")));
                return;
            }
        };
        let tree = project_tree(&snapshots, agent);
        let input = args.args.trim();
        let (command, rest) = input.split_once(char::is_whitespace).unwrap_or((input, ""));
        if command == "label" {
            return label(world, agent, &tree, rest.trim());
        }
        let filter = match input {
            "" => TreeFilter::Default,
            "all" => TreeFilter::All,
            "no-tools" => TreeFilter::NoTools,
            "user" => TreeFilter::UserOnly,
            "labeled" => TreeFilter::LabeledOnly,
            _ => {
                world.write_message(Notice::error(agent, "Use /tree [all|no-tools|user|labeled] or /tree label [m4] [text]."));
                return;
            }
        };
        let versions = snapshots.into_iter().map(|s| (s.entity, (s.live.lineage(), s.live.revision()))).collect();
        let mut labels = world.query::<(&AgentId, &BranchLabels)>();
        let labels: HashMap<_, _> = labels.iter(world).collect();
        let mut picker = Picker::new("Session branches").for_agent(agent).body("Choose a message to branch there or a tip to switch. /tree label [m4] [text] bookmarks a message.");
        picker.open_all = true;
        let rows = tree.rows(&mut picker, |tip| world.get::<AgentId>(tip), filter, |key, lineage| {
            labels.get(&key.origin)?.0.iter().find(|label| (label.id, label.seq, label.lineage) == (key.id, key.seq, lineage)).map(|label| label.text.clone())
        });
        world.spawn((picker, Browsing { tree, rows, versions })).observe(picked);
    });
}

fn preview(
    mut commands: Commands,
    highlights: Query<(Entity, &Browsing, &Highlighted), Changed<Highlighted>>,
) {
    for (picker, browsing, highlighted) in &highlights {
        let Some(row) = browsing.rows.get(highlighted.0) else {
            continue;
        };
        match row {
            Row::Message(_, text) => {
                commands
                    .entity(picker)
                    .try_insert(PickPreview::Text(text.clone()));
            }
            Row::Tip(tip) => {
                let tip = *tip;
                commands.queue(move |world: &mut World| {
                    if let Some(conversation) = world.get::<Conversation>(tip).map(|c| c.0.clone())
                        && let Ok(mut picker) = world.get_entity_mut(picker)
                    {
                        picker.insert(PickPreview::Conversation {
                            conversation,
                            at: None,
                        });
                    }
                });
            }
        }
    }
}

fn label(world: &mut World, agent: Entity, tree: &Tree, input: &str) {
    let (first, rest) = input.split_once(char::is_whitespace).unwrap_or((input, ""));
    let (id, text) = first.parse::<MessageId>().map_or_else(
        |_| {
            (
                world
                    .get::<Conversation>(agent)
                    .and_then(|c| c.entries().next_back())
                    .map(|entry| entry.id),
                input,
            )
        },
        |id| (Some(id), rest.trim()),
    );
    let Some((key, lineage)) = id
        .and_then(|id| tree.node_at(agent, id))
        .and_then(|index| tree.label_key(index))
    else {
        world.write_message(Notice::error(agent, "No such message to label."));
        return;
    };
    let mut ids = world.query::<(Entity, &AgentId)>();
    let Some((origin, _)) = ids.iter(world).find(|(_, id)| **id == key.origin) else {
        world.write_message(Notice::error(agent, "The original branch is unavailable."));
        return;
    };
    let Ok(mut owner) = world.get_entity_mut(origin) else {
        return;
    };
    let mut labels = owner.entry::<BranchLabels>().or_default().into_mut();
    labels
        .0
        .retain(|label| (label.id, label.seq, label.lineage) != (key.id, key.seq, lineage));
    if !text.is_empty() {
        labels.0.push(Label {
            id: key.id,
            seq: key.seq,
            lineage,
            text: text.to_owned(),
        });
    }
    world.write_message(Notice::info(
        agent,
        if text.is_empty() {
            "Bookmark cleared."
        } else {
            "Bookmark saved."
        },
    ));
}

#[derive(Component, Clone)]
struct Plan {
    old: Entity,
    action: Selection,
    versions: ((Lineage, u64), (Lineage, u64)),
    abandoned: Vec<Entry>,
    window: Option<Rewound>,
}

fn picked(pick: On<Picked>, browsers: Query<&Browsing>, mut commands: Commands) {
    let Ok(browser) = browsers.get(pick.entity) else {
        return;
    };
    let Some(row) = pick
        .chosen
        .as_ref()
        .and_then(|choice| choice.items.first())
        .and_then(|&row| browser.rows.get(row))
    else {
        return;
    };
    let (index, action) = match row {
        Row::Tip(tip) => (None, Selection::SwitchToExistingTip(*tip)),
        Row::Message(index, _) => {
            let Some(action) = browser.tree.resolve_selection(*index, true) else {
                return;
            };
            (Some(*index), action)
        }
    };
    let Some((&old, &source)) = browser
        .versions
        .get(&browser.tree.active)
        .zip(browser.versions.get(&action.source()))
    else {
        return;
    };
    let abandoned = browser.tree.abandoned_suffix((index, &action));
    let plan = Plan {
        old: browser.tree.active,
        action,
        versions: (old, source),
        abandoned,
        window: None,
    };
    commands.queue(move |world: &mut World| offer(world, plan));
}

/// Reports a branch and its draft to the requesting view, or why it failed.
pub type Rewound = Arc<dyn Fn(Result<(AgentId, Option<String>), Notice>) + Send + Sync>;

/// Whether this session offers the transcript rewind binding.
pub fn can_rewind(world: &World) -> bool {
    world
        .get_resource::<BranchGrouping>()
        .is_some_and(|group| group.0)
}

/// Rewinds `agent` at `id` using the same cut as the branch picker. A window
/// receives the result directly instead of changing the terminal's focus.
pub fn rewind_at(world: &mut World, agent: Entity, id: MessageId, window: Option<Rewound>) {
    if !can_rewind(world) {
        refused(
            world,
            &window,
            Notice::error(agent, "Forks and rewind is not enabled."),
        );
        return;
    }
    let action = snapshots(world, agent)
        .ok()
        .map(|family| project_tree(&family, agent))
        .and_then(|tree| tree.resolve_selection(tree.node_at(agent, id)?, false));
    if let Some((action, version)) = action.zip(version(world, agent)) {
        // The keyboard shortcut remains an immediate rewind without a summary.
        execute(
            world,
            Plan {
                old: agent,
                action,
                versions: (version, version),
                abandoned: Vec::new(),
                window,
            },
        );
    } else {
        refused(
            world,
            &window,
            Notice::error(agent, "That message cannot be rewound."),
        );
    }
}

fn version(world: &World, agent: Entity) -> Option<(Lineage, u64)> {
    let c = world.get::<Conversation>(agent)?;
    Some((c.lineage(), c.revision()))
}

fn background_pending(world: &mut World, agent: Entity, source: Entity) -> bool {
    let owns = |agent| super::BackgroundWork::owned_by(world, agent);
    owns(agent) || owns(source)
}

fn refused(world: &mut World, window: &Option<Rewound>, notice: Notice) {
    if let Some(reply) = window {
        reply(Err(notice));
    } else {
        world.write_message(notice);
    }
}

fn allowed(world: &mut World, plan: &Plan) -> bool {
    let source = plan.action.source();
    if [plan.old, source]
        .into_iter()
        .any(|agent| world.get::<ActiveTurn>(agent).is_some())
    {
        refused(world, &plan.window, Notice::turn_running(plan.old));
        return false;
    }
    if background_pending(world, plan.old, source) {
        refused(
            world,
            &plan.window,
            Notice::error(plan.old, super::BACKGROUND_PENDING),
        );
        return false;
    }
    if (plan.window.is_none()
        && world.get_resource::<ShownAgent>().and_then(|shown| shown.0) != Some(plan.old))
        || (version(world, plan.old), version(world, source))
            != (Some(plan.versions.0), Some(plan.versions.1))
    {
        refused(
            world,
            &plan.window,
            Notice::error(plan.old, "Branch history changed; reopen /tree."),
        );
        return false;
    }
    true
}

fn offer(world: &mut World, mut plan: Plan) {
    if !plan.abandoned.is_empty() && world.get::<Connection>(plan.action.source()).is_some() {
        if !allowed(world, &plan) {
            return;
        }
        let mut picker = Picker::new("Switch branches?").for_agent(plan.old);
        picker.items = ["Switch without summary", "Summarize abandoned branch"]
            .into_iter()
            .map(|label| rig_harness::pick::PickItem::new(label, ""))
            .collect();
        world.spawn((picker, plan)).observe(confirm);
    } else {
        plan.abandoned.clear();
        execute(world, plan);
    }
}

fn confirm(pick: On<Picked>, plans: Query<&Plan>, mut commands: Commands) {
    let (Ok(plan), Some(&choice)) = (
        plans.get(pick.entity),
        pick.chosen.as_ref().and_then(|choice| choice.items.first()),
    ) else {
        return;
    };
    let mut plan = plan.clone();
    match choice {
        0 => plan.abandoned.clear(),
        1 => {}
        _ => return,
    }
    commands.queue(move |world: &mut World| execute(world, plan));
}

fn execute(world: &mut World, plan: Plan) {
    if !allowed(world, &plan) {
        return;
    }
    let cut = match &plan.action {
        Selection::SwitchToExistingTip(agent) => {
            switched(world, *agent, plan);
            return;
        }
        Selection::Branch { cut, .. } => *cut,
        Selection::NotAtBoundary {
            fallback_target,
            notice,
        } => {
            world.write_message(Notice::info(plan.old, *notice));
            *fallback_target
        }
    };
    world
        .spawn((
            ForkAgent::checkpoint(cut.source, cut.lineage, cut.seq),
            plan,
        ))
        .observe(
            move |made: On<Add<ForkResult>>,
                  requests: Query<(&ForkResult, &Plan)>,
                  mut commands: Commands| {
                let Ok((ForkResult(result), plan)) = requests.get(made.entity) else {
                    return;
                };
                match result {
                    Ok(target) => {
                        let target = *target;
                        let plan = plan.clone();
                        commands.queue(move |world: &mut World| {
                            if allowed(world, &plan) {
                                switched(world, target, plan);
                            } else {
                                world.trigger(Retire { entity: target });
                            }
                        });
                    }
                    Err(error) => {
                        let (agent, text) = (plan.old, format!("Could not branch: {error}"));
                        let reply = plan.window.clone();
                        commands.queue(move |world: &mut World| {
                            refused(world, &reply, Notice::error(agent, text))
                        });
                    }
                }
            },
        );
}

fn switched(world: &mut World, target: Entity, plan: Plan) {
    let old = plan.old;
    if target == old {
        return;
    }
    if let Some(reply) = plan.window {
        let draft = match plan.action {
            Selection::Branch { draft, .. } => draft,
            _ => None,
        };
        reply(
            world
                .get::<AgentId>(target)
                .cloned()
                .map(|id| (id, draft))
                .ok_or_else(|| Notice::error(old, "The branch is gone.")),
        );
        return;
    }
    show(target, &mut world.commands());
    if let Selection::Branch {
        draft: Some(text), ..
    } = plan.action
    {
        world.write_message(Recalled {
            agent: target,
            text,
            why: None,
        });
    }
    summary::start(world, target, &plan.abandoned);
    if let Some(id) = world.get::<AgentId>(old)
        && world.get::<ForkedFrom>(old).is_some()
        && world
            .get::<Conversation>(old)
            .is_some_and(|c| c.messages().is_empty())
        && world
            .get::<BranchLabels>(old)
            .is_none_or(|labels| labels.0.is_empty())
        && world
            .get::<Spawned>(old)
            .is_none_or(|children| children.iter().next().is_none())
    {
        let id = id.0.clone();
        let mut forks = world.query::<&ForkedFrom>();
        if !forks
            .iter(world)
            .any(|from| from.agents().any(|ancestor| ancestor == id))
        {
            world.commands().trigger(Retire { entity: old });
        }
    }
}

fn fork(In(args): In<CommandArgs>, mut commands: Commands) {
    commands.queue(move |world: &mut World| {
        let agent = args.agent;
        if world.get_resource::<Cli>().is_some_and(Cli::sessionless)
            || !world.contains_resource::<SessionPaths>()
            || !world.contains_resource::<SessionStore>()
        {
            world.write_message(Notice::error(
                agent,
                "Cannot extract a session: this run does not keep a session.",
            ));
            return;
        }
        let through = match args.args.trim() {
            "" => None,
            "at" => {
                let id = world.get::<AgentId>(agent).map(|id| id.0.clone());
                world.spawn((
                    Picker::new("Extract through which message?").for_agent(agent),
                    SessionPicker {
                        source: SessionSource::Entries {
                            session: None,
                            agent: id,
                        },
                        command: "fork {entry}".to_owned(),
                        ..Default::default()
                    },
                ));
                return;
            }
            named => match named.parse::<MessageId>() {
                Ok(id) => Some(id),
                Err(_) => {
                    world.write_message(Notice::error(
                        agent,
                        "Use /fork at or name a message such as m4.",
                    ));
                    return;
                }
            },
        };
        if world.query::<&TurnOf>().iter(world).next().is_some() {
            world.write_message(Notice::turn_running(agent));
            return;
        }
        if background_pending(world, agent, agent) {
            world.write_message(Notice::error(agent, super::BACKGROUND_PENDING));
            return;
        }
        let result = extract(world, agent, through);
        match result {
            Ok(id) => world.write_message(Notice::info(
                agent,
                format!("Created session {id}. Open it with rig --resume {id}."),
            )),
            Err(error) => world.write_message(Notice::error(
                agent,
                format!("Could not extract session: {error}"),
            )),
        };
    });
}

fn setting<T: TypePath + serde::Serialize>(
    keys: Option<&SavedKeys>,
    value: Option<&T>,
) -> io::Result<Option<(String, serde_json::Value)>> {
    let Some(value) = value else { return Ok(None) };
    let path = T::type_path();
    let key = keys.and_then(|keys| keys.key(path)).unwrap_or(path);
    Ok(Some((key.to_owned(), serde_json::to_value(value)?)))
}

fn extract(
    world: &mut World,
    agent: Entity,
    through: Option<MessageId>,
) -> Result<rig_harness::harness_protocol::SessionId, SessionError> {
    let id = saved(world, agent)?;
    let missing = || io::Error::other("source agent or session store is unavailable");
    let source = world.get_resource::<SessionStore>().ok_or_else(missing)?;
    let opener = world.get_resource::<StoreOpener>().ok_or_else(missing)?;
    let keys = world.get_resource::<SavedKeys>();
    let settings = [
        setting(keys, world.get::<ModelChoice>(agent))?,
        setting(keys, world.get::<ReasoningSetting>(agent))?,
        setting(keys, world.get::<CacheSetting>(agent))?,
        setting(keys, world.get::<SystemPrompt>(agent))?,
    ]
    .into_iter()
    .flatten()
    .collect();
    let (session_id, paths) = RigHome::of(world).new_session()?;
    let result = (|| {
        let destination = opener.open(&paths)?;
        rig_memory::fork::extract(
            &*source.0,
            &*destination,
            (&id.0, &AgentId::default().0),
            through,
            settings,
        )?;
        let session = Session::read(&*destination)?;
        opener.relist(&*destination, &session)?;
        paths.mark_saved()?;
        Ok(session_id)
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(paths.path());
    }
    result
}

#[cfg(test)]
mod tests;
