//! What a page needs for the line to write in and the row of names: which agents belong to which, the
//! files that `@` can mean, the person's keys and what they wrote before.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bevy_ecs::prelude::*;
use rig_harness::prelude::*;
use rig_harness::rig_core::redact;
use rig_harness::rig_ecs::inbox::Recalled;
use rig_harness::rig_ecs::turn::BackgroundWork;
use rig_harness::services::{ProjectRoot, WorkDir};
use rig_harness::workspace::ProjectWorkspace;
use rig_tools::attach::Reference;
use rig_tools::find;
use serde_json::{Value, json};

/// How many files are offered, and how much of what was written before is sent.
const FILES: usize = 20;
const BEFORE: usize = 200;
/// The most of one such text, and of all.
const LONG: usize = 64 * 1024;
const ALL: usize = 128 * 1024;
/// How old a list of files can be before the folder is looked through again.
const OLD: Duration = Duration::from_secs(5);
/// Where the terminal keeps what was written in a project.
const HISTORY: &str = "tui/history.jsonl";

/// Each agent, whose it is, and whether it has work in the background.
pub(super) fn tree(world: &mut World) -> Value {
    let mut agents = world.query_filtered::<(Entity, &AgentId, Option<&SpawnedBy>), With<Agent>>();
    let agents = agents.iter(world).map(|(agent, id, by)| {
        let of = by.and_then(|by| world.get::<AgentId>(by.parent()));
        json!({
            "agent": id.0,
            "of": of.map(|of| &of.0),
            "background": BackgroundWork::owned_by(world, agent),
        })
    });
    json!({ "agents": agents.collect::<Vec<_>>() })
}

type Found = Arc<Vec<String>>;

/// The files of the folder that was looked through last.
#[derive(Resource, Default)]
struct Files {
    root: PathBuf,
    found: Found,
    at: Option<Instant>,
    looks: Option<Mutex<Receiver<Option<Found>>>>,
}

/// The files that the reference at the end of `text` can mean. `more` says that the folder is still
/// looked through, so that asking again soon tells more.
pub(super) fn complete(world: &mut World, agent: Entity, text: &str) -> Value {
    let Some(reference) = Reference::typing(text) else {
        return json!({ "items": [], "more": false });
    };
    let dir = world.get::<WorkDir>(agent).map(|dir| dir.0.clone());
    let root = dir.or_else(|| {
        world
            .get_resource::<ProjectRoot>()
            .map(|root| root.0.clone())
    });
    let root = root.unwrap_or_else(|| PathBuf::from("."));
    let workspace = world.get_resource::<ProjectWorkspace>().cloned();
    let workspace = workspace.unwrap_or_default().0;
    let wake = world.get_resource::<Wake>().cloned();
    let mut files = world.get_resource_or_init::<Files>();
    if files.root != root {
        *files = Files {
            root: root.clone(),
            ..Files::default()
        };
    }
    let looked = files.looks.as_mut().map(|looks| match looks.get_mut() {
        Ok(looks) => looks.try_recv(),
        Err(_) => Err(TryRecvError::Disconnected),
    });
    match looked {
        Some(Err(TryRecvError::Empty)) | None => {}
        Some(found) => {
            files.looks = None;
            files.at = Some(Instant::now());
            // Of a folder that could not be read, what was there before is better than nothing.
            if let Ok(Some(found)) = found {
                files.found = found;
            }
        }
    }
    if files.looks.is_none() && files.at.is_none_or(|at| at.elapsed() > OLD) {
        let (tell, looks) = channel();
        let look = move || {
            tell.send(find::paths(&*workspace, &root).ok().map(Arc::new))
                .ok();
            if let Some(wake) = wake {
                wake.wake();
            }
        };
        let thread = std::thread::Builder::new().name("rig-node-files".to_owned());
        files.looks = thread.spawn(look).is_ok().then(|| Mutex::new(looks));
    }
    let items = find::best(&files.found, &reference.path.to_lowercase(), FILES);
    let items = items.into_iter().map(|path| {
        // A folder is gone into, so its name stays open.
        let whole = Reference::format(path);
        json!({ "path": path, "text": whole, "folder": path.ends_with('/') })
    });
    let before = text.get(..reference.span.start).unwrap_or_default();
    json!({
        // As a browser counts.
        "start": before.encode_utf16().count(),
        "items": items.collect::<Vec<_>>(),
        "more": files.looks.is_some(),
    })
}

/// The person's own keys from `settings.toml`, and what they wrote before in this project.
pub(super) fn writing(world: &mut World) -> Value {
    let settings = RigHome::of(world).settings();
    let settings = rig_harness::harness_protocol::config::SettingsFile::read(&settings).ok();
    let keys = settings
        .as_ref()
        .and_then(|file| file.document.get("multiplexer"));
    let keys = keys.and_then(|keys| keys.as_table_like()).map(|keys| {
        let named = keys
            .iter()
            .filter_map(|(name, key)| Some((name.to_owned(), key.as_str()?.into())));
        named.collect::<serde_json::Map<_, Value>>()
    });
    let kept = world
        .get_resource::<PluginData>()
        .map(|data| data.project.clone());
    let kept = kept.and_then(|files| files.read_file(HISTORY).ok());
    let kept = String::from_utf8_lossy(&kept.unwrap_or_default()).into_owned();
    let (mut before, mut size) = (Vec::<String>::new(), 0);
    for text in kept
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<String>(line).ok())
    {
        if before.len() == BEFORE || size + text.len() > ALL {
            break;
        }
        if text.len() <= LONG && !before.contains(&text) {
            size += text.len();
            before.push(text);
        }
    }
    before.reverse();
    json!({ "keys": keys.unwrap_or_default(), "before": before, "rewind": rig_basics::sessions::forks::can_rewind(world) })
}

/// Puts `text` in the history of the project, as the terminal does with a draft that was thrown away.
/// A plugin that keeps secrets out of that history has its say there. Without a terminal view
/// secrets that [`redact`] knows by their look are masked here.
pub(super) fn keep(world: &mut World, text: &str) -> std::io::Result<()> {
    if world.contains_resource::<Messages<rig_tui::Sent>>() {
        world.write_message(rig_tui::Sent(text.to_owned()));
        return Ok(());
    }
    let Some(data) = world.get_resource::<PluginData>() else {
        return Ok(());
    };
    let line = format!("{}\n", json!(redact::text(text.trim())));
    data.project.append_file(HISTORY, line.as_bytes())
}

/// What a turn that was stopped left over of the person's words, by agent.
#[derive(Resource, Default)]
struct Back(HashMap<Entity, Vec<String>>);

/// The most that is kept of these for an agent nobody asks about.
const LEFT: usize = 20;

pub(super) fn install(app: &mut App) {
    app.init_resource::<Back>().add_systems(
        Last,
        |mut recalled: MessageReader<Recalled>, mut back: ResMut<Back>| {
            // A refused command is told to who gave it.
            for Recalled { agent, text, .. } in recalled.read().filter(|it| it.why.is_none()) {
                let left = back.0.entry(*agent).or_default();
                left.push(text.clone());
                let over = left.len().saturating_sub(LEFT);
                left.drain(..over);
            }
        },
    );
}

/// Gives back words that no model got, as [`SessionCommand::Unsent`] says.
pub(crate) fn unsent(world: &mut World, agent: Entity, newest: bool) -> Value {
    let back = world.get_resource_mut::<Back>();
    let back = back.and_then(|mut back| back.0.remove(&agent));
    let mut texts = back.unwrap_or_default();
    let mut waiting = world.query_filtered::<
        (Entity, &Incoming, &ForAgent, &Effect),
        (Without<DeliveredIn>, Without<Outcome>, Without<Settled>),
    >();
    let waiting = waiting
        .iter(world)
        .filter(|(_, message, of, _)| of.0 == agent && message.author.kind == AuthorKind::User);
    let mut waiting: Vec<_> = waiting
        .map(|(entity, message, _, effect)| (effect.id(), entity, message.joined_text()))
        .collect();
    waiting.sort_by_key(|(id, ..)| *id);
    if newest {
        let others = waiting.len().saturating_sub(1);
        waiting.drain(..others);
    }
    for (_, entity, text) in waiting {
        // The copy that is kept for a restart goes with it.
        world.despawn(entity);
        texts.push(text.trim().to_owned());
    }
    json!({ "texts": texts })
}

#[cfg(test)]
mod tests;
