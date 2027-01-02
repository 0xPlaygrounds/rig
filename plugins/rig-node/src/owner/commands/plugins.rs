//! The plugin choices of this session and the progress of its normal reload.
use super::*;
use rig_basics::reload::{Rebuild, ReloadStatus, plugins::catalogue};
use rig_harness::harness_protocol::config::{self, Plugins};
use uuid::Uuid;

#[derive(Resource)]
struct Snapshot(Plugins, String);

fn progress(world: &World) -> Option<serde_json::Value> {
    let status = world.get_resource::<ReloadStatus>()?;
    let now = match status {
        ReloadStatus::Idle => return None,
        ReloadStatus::Queued { .. } => "Waiting for work to finish",
        ReloadStatus::Building { .. } => "Building the agent",
        ReloadStatus::Ready => "Restarting",
        ReloadStatus::Failed => {
            "Build failed. The previous agent is still running. Check build.log on its machine."
        }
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
    match command {
        SessionCommand::Turn { changes, .. } => {
            let changes: Vec<_> = changes
                .iter()
                .map(|change| (change.id.as_str(), change.on))
                .collect();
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
            let Some(mut status) = world.get_resource_mut::<ReloadStatus>() else {
                return invalid("Reload is disabled in this session.");
            };
            if let Err(reason) = status.ask(agent, Rebuild::Build) {
                return invalid(reason);
            }
        }
        _ => {}
    }
    let list = catalogue(world, &chosen);
    if world
        .get_resource::<Snapshot>()
        .is_none_or(|old| old.0 != chosen)
    {
        world.insert_resource(Snapshot(chosen, Uuid::new_v4().to_string()));
    }
    let revision = &world.resource::<Snapshot>().1;
    Reply::Command(json!({"ok":{"revision":revision,"plugins":list,"build":progress(world)}}))
}
