//! The plugin choices of this session and the progress of its normal reload.
use super::*;
use rig_basics::reload::{Rebuild, ReloadStatus, plugins::catalogue};
use rig_harness::PackagedPlugins;
use rig_harness::harness_protocol::config::{self, Plugins};
use uuid::Uuid;

fn blocked(world: &World) -> Option<&'static str> {
    match std::env::var(rig_harness::harness_protocol::env::BUILD_BLOCKED).as_deref() {
        Ok("source") => {
            Some("This machine needs RIG_SOURCE set to a Rig checkout to build plugins.")
        }
        Ok("cargo") => Some("This machine cannot build because Cargo is not on PATH."),
        _ if !world.contains_resource::<ReloadStatus>() => {
            Some("Reload is disabled in this session.")
        }
        _ => None,
    }
}

fn included(packed: Option<&PackagedPlugins>, id: &str) -> bool {
    packed.is_some_and(|packed| {
        if id.contains("::") {
            return packed.0.contains(&id);
        }
        packed
            .0
            .iter()
            .filter_map(|name| config::built_in(name))
            .any(|it| config::holds(id, it.krate, it.plugin))
    })
}

#[derive(Resource)]
struct Snapshot(Plugins, String);

fn progress(world: &World) -> Option<serde_json::Value> {
    let status = world.get_resource::<ReloadStatus>()?;
    let now = match status {
        ReloadStatus::Idle => return None,
        ReloadStatus::Queued { .. } => "Waiting for work to finish",
        ReloadStatus::Building { .. } => "Building the agent",
        ReloadStatus::Ready => "Restarting",
        ReloadStatus::Failed => world
            .get_resource::<rig_basics::reload::ReloadFailure>()
            .map_or("The rebuild failed.", |failure| failure.0),
    };
    Some(json!({"now":now,"failed":matches!(status, ReloadStatus::Failed)}))
}

pub(super) fn apply(world: &mut World, agent: Entity, command: &SessionCommand) -> Reply {
    let home = RigHome::of(world);
    let Ok(mut chosen) = config::chosen(&home) else {
        return invalid("Check the plugins in settings.toml on this machine.");
    };
    let revision = match command {
        SessionCommand::Turn { revision, .. } | SessionCommand::Build { revision } => {
            Some(revision)
        }
        _ => None,
    };
    if let Some(revision) = revision
        && !world
            .get_resource::<Snapshot>()
            .is_some_and(|old| old.0 == chosen && &old.1 == revision)
    {
        return Reply::Rejected(Reject::Conflict);
    }
    let blocked = blocked(world);
    let packed = world.get_resource::<PackagedPlugins>();
    match command {
        SessionCommand::Turn { changes, .. } => {
            let changes: Vec<_> = changes
                .iter()
                .map(|change| (change.id.as_str(), change.on))
                .collect();
            if let Some(reason) = blocked
                && changes.iter().any(|&(id, _)| !included(packed, id))
            {
                return invalid(reason);
            }
            let edited = config::edit(&home.settings(), |file| {
                if config::plugins(file)? != chosen {
                    return Ok::<_, config::Error>((false, None));
                }
                let changed = config::turn(file, &changes)?;
                Ok((changed, Some(config::plugins(file)?)))
            });
            chosen = match edited {
                Ok((_, Some(next))) => next,
                Ok((_, None)) => return Reply::Rejected(Reject::Conflict),
                Err(_) => {
                    return invalid(
                        "Cannot apply those plugin changes. Check the list and settings.toml.",
                    );
                }
            };
        }
        SessionCommand::Build { .. } => {
            if let Some(reason) = blocked {
                return invalid(reason);
            }
            let Some(mut status) = world.get_resource_mut::<ReloadStatus>() else {
                return invalid("Reload is disabled in this session.");
            };
            if let Err(reason) = status.ask(agent, Rebuild::Build) {
                return invalid(reason);
            }
        }
        _ => {}
    }
    let mut list = catalogue(world, &chosen);
    let packed = world.get_resource::<PackagedPlugins>();
    if blocked.is_some() {
        for row in &mut list {
            if let Some(id) = row.get("id").and_then(serde_json::Value::as_str)
                && !included(packed, id)
                && let Some(fields) = row.as_object_mut()
            {
                fields.insert("unavailable".into(), json!(true));
            }
        }
    }
    let packaged = packed.is_some();
    if world
        .get_resource::<Snapshot>()
        .is_none_or(|old| old.0 != chosen)
    {
        world.insert_resource(Snapshot(chosen, Uuid::new_v4().to_string()));
    }
    let revision = &world.resource::<Snapshot>().1;
    Reply::Command(
        json!({"ok":{"revision":revision,"plugins":list,"blocked":blocked,"packaged":packaged,"build":progress(world)}}),
    )
}
