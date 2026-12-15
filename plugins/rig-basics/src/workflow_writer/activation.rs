//! The handoff lasts one launcher run. Only its selected trial may vote to
//! install the approved workflow after session restoration and registration.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use rig_harness::harness_protocol::{RunDir, SessionId, StartReason, fs, workflow};
use rig_harness::prelude::*;
use workflow::{Sources, trial};

use super::build::{Checked, Staged, Work};
use super::{Installed, RUN, unique};
use crate::reload::{CancelReload, ReloadStatus};

#[derive(Resource)]
pub(crate) struct Outgoing {
    agent: Entity,
    owner: String,
    staged: Arc<Staged>,
    armed: bool,
}

#[derive(Component)]
struct IncomingTrial {
    dir: PathBuf,
    stopped: bool,
    voted: Option<(Instant, Entity, String, String)>,
}

pub(super) fn add(app: &mut App) {
    app.add_observer(settled)
        .add_observer(stopped)
        .add_observer(cancelled)
        .add_systems(Startup, begin)
        .add_systems(
            Last,
            publish
                .in_set(OnAppExitSystems)
                .after(rig_ecs::StopTurnsOnExit)
                .run_if(on_message::<AppExit>),
        )
        .configure_sets(
            Update,
            AgentLoop.run_if(|trial: Query<(), With<IncomingTrial>>| trial.is_empty()),
        )
        .add_systems(
            Update,
            resume
                .after(rig_harness::run::RunStartSystems)
                .before(AgentLoop),
        );
}

fn settled(
    event: On<Add<Settled>>,
    jobs: Query<(
        &ForAgent,
        &Outcome,
        &Work,
        &Done<Result<Checked, ToolExecutionError>>,
    )>,
    agents: Query<&AgentId>,
    mut status: Option<ResMut<ReloadStatus>>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Ok((&ForAgent(agent), outcome, work, done)) = jobs.get(event.entity) else {
        return;
    };
    let Ok(checked) = &done.0 else { return };
    if !outcome.tool_result().is_success() {
        return;
    }
    if matches!(work, Work::Check(..)) {
        commands.entity(agent).try_insert(checked.clone());
        return;
    }
    let mut prepare = || -> io::Result<()> {
        let state = status
            .as_deref_mut()
            .ok_or_else(|| io::Error::other("Reload unavailable"))?;
        if !matches!(state, ReloadStatus::Idle | ReloadStatus::Failed) {
            return Err(io::Error::other("A reload is already pending"));
        }
        let owner = agents.get(agent).map_err(io::Error::other)?;
        let staged = checked
            .staged
            .clone()
            .ok_or_else(|| io::Error::other("Missing private workflow build"))?;
        commands.entity(agent).try_remove::<Checked>();
        commands.insert_resource(Outgoing {
            agent,
            owner: owner.0.clone(),
            staged,
            armed: false,
        });
        *state = ReloadStatus::Ready;
        Ok(())
    };
    if let Err(error) = prepare() {
        notices.write(Notice::error(
            agent,
            format!("Cannot activate workflow: {error}"),
        ));
    }
}

fn stopped(
    stop: On<StopReached>,
    outgoing: Option<Res<Outgoing>>,
    main: MainAgentQuery,
    mut trials: Query<&mut IncomingTrial>,
    mut commands: Commands,
) {
    if main_agent(&main) == Some(stop.event_target()) {
        for mut trial in &mut trials {
            trial.stopped = true;
        }
    }
    if outgoing.is_some_and(|outgoing| outgoing.agent == stop.event_target()) {
        commands.trigger(CancelReload);
    }
}

fn cancelled(
    _: On<CancelReload>,
    outgoing: Option<Res<Outgoing>>,
    status: Option<ResMut<ReloadStatus>>,
    mut commands: Commands,
) {
    if outgoing.is_none() {
        return;
    }
    if let Some(mut status) = status {
        *status = ReloadStatus::Idle;
    }
    commands.remove_resource::<Outgoing>();
}

/// Arms only the reload selected by the reload system, not other exits.
pub(crate) fn request_reload(outgoing: &mut Outgoing) {
    outgoing.armed = true;
}

fn publish(
    outgoing: Option<Res<Outgoing>>,
    reason: Option<Res<ExitReason>>,
    status: Option<Res<ReloadStatus>>,
) {
    let Some(outgoing) = outgoing.filter(|outgoing| outgoing.armed) else {
        return;
    };
    if !matches!(reason.as_deref(), Some(ExitReason::Reload))
        || !matches!(status.as_deref(), Some(ReloadStatus::Ready))
    {
        return;
    }
    let publish = || -> io::Result<()> {
        let run = RunDir::from_env().ok_or_else(|| io::Error::other("No launcher run"))?;
        let child: SessionId = std::env::var(workflow::RELOAD_ENV)
            .map_err(io::Error::other)?
            .parse()
            .map_err(io::Error::other)?;
        fs::replace(
            &outgoing.staged.dir.join(trial::OWNER),
            outgoing.owner.as_bytes(),
        )?;
        fs::replace(
            &workflow::reload_request(&run, &child),
            outgoing.staged.id.as_str().as_bytes(),
        )
        .map_err(|error| {
            io::Error::other(format!("Cannot publish reload request: {}", error.kind()))
        })?;
        outgoing.staged.hand_off();
        Ok(())
    };
    if let Err(error) = publish() {
        eprintln!("Cannot activate workflow: {error}");
    }
}

fn begin(mut commands: Commands) {
    let (Some(run), Ok(attempt)) = (RunDir::from_env(), std::env::var(workflow::TRIAL_ENV)) else {
        return;
    };
    match attempt.parse() {
        Ok(attempt) => {
            commands.spawn((
                IncomingTrial {
                    dir: workflow::attempt_dir(&run, &attempt),
                    stopped: false,
                    voted: None,
                },
                KeepRunning,
            ));
        }
        Err(error) => eprintln!("Invalid workflow trial: {error}"),
    }
}

fn resume(
    trial: Option<Single<(Entity, &mut IncomingTrial, Has<WakeAt>, Has<Due>)>>,
    (start, reason, invoked): (Res<RunStart>, Option<Res<ExitReason>>, Option<Res<Invoked>>),
    main: MainAgentQuery,
    agents: Query<(&AgentId, &ToolAccess)>,
    installed: Query<&Installed>,
    tools: Query<&ToolDef>,
    turns: Query<(), With<TurnOf>>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Some(trial) = trial else { return };
    let (entity, mut incoming, timed, due) = trial.into_inner();
    if reason.is_some() {
        commands.entity(entity).try_despawn();
        return;
    }
    if !start.is_over() || (timed && !due) {
        return;
    }
    if incoming.voted.is_none() && !RunDir::from_env().is_some_and(|run| run.heard_ready()) {
        commands
            .entity(entity)
            .try_insert(WakeAt::after(Duration::from_millis(100)));
        return;
    }
    let check = || -> io::Result<_> {
        if incoming.stopped {
            return Err(io::Error::other(
                "Workflow trial stopped before installation",
            ));
        }
        let (_, [session, name, revision, _]) = Sources::decode(fs::open(
            std::fs::File::options().read(true),
            incoming.dir.join(trial::INPUT),
        )?)?;
        let agent = main_agent(&main).ok_or_else(|| io::Error::other("No main agent restored"))?;
        let (owner, access) = agents.get(agent).map_err(io::Error::other)?;
        if owner.0 != fs::read_to_string(incoming.dir.join(trial::OWNER))?
            || SessionId::from_env()
                .map_err(io::Error::other)?
                .as_ref()
                .map(SessionId::as_str)
                != Some(session.as_str())
            || StartReason::from_env() != Some(StartReason::Reloaded)
        {
            return Err(io::Error::other("Workflow trial session or owner changed"));
        }
        if !turns.is_empty() {
            return Err(io::Error::other("Workflow trial restored an active turn"));
        }
        if unique(installed.iter(), &name).is_none_or(|item| item.revision != revision) {
            return Err(io::Error::other(
                "Expected workflow was not uniquely registered",
            ));
        }
        let only = invoked
            .as_ref()
            .filter(|args| args.flag(rig_harness::run::TOOLS))
            .map(|args| args.flag_value(rig_harness::run::TOOLS).unwrap_or_default());
        for name in [RUN, "task", "read"] {
            if !access.allows(name)
                || !tools.iter().any(|t| t.0.name.as_str() == name)
                || only.is_some_and(|list| !list.split(',').any(|tool| tool.trim() == name))
            {
                return Err(io::Error::other(format!("Missing tool or grant: {name}")));
            }
        }
        fs::replace(&incoming.dir.join(trial::VOTE), b"accept")?;
        Ok((Instant::now(), agent, name, revision))
    };
    let result = if let Some((since, agent, name, revision)) = &incoming.voted {
        match fs::optional(fs::read_to_string(incoming.dir.join(trial::RESULT))) {
            Ok(Some(result)) if result.is_empty() => {
                Ok(Some((*agent, name.clone(), revision.clone())))
            }
            Ok(Some(error)) => Err(io::Error::other(error)),
            Ok(None) if since.elapsed() < Duration::from_secs(15) => Ok(None),
            Ok(None) => Err(io::Error::other(
                "Install was not confirmed. No continuation was queued; inspect settings before retrying.",
            )),
            Err(error) => Err(error),
        }
    } else {
        match check() {
            Ok(voted) => {
                incoming.voted = Some(voted);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    };
    match result {
        Ok(None) => {
            commands
                .entity(entity)
                .try_insert(WakeAt::after(Duration::from_millis(100)));
        }
        Ok(Some((agent, name, revision))) => {
            commands.entity(entity).try_despawn();
            if incoming.stopped || main_agent(&main) != Some(agent) || !turns.is_empty() {
                notices.write(Notice::error(None, format!("Workflow {name} revision {revision} installed, not resumed: the restored agent stopped, changed or started another turn.")));
                return;
            }
            let note = format!(
                "Rig installed {name} revision {revision}. Its loaded revision is listed in run_workflow. Check the staged result and the original request. If that request includes pending work, continue it. Do not repeat completed or uncertain effects. Installation does not authorize new work."
            );
            commands.trigger(
                Deliver::new(agent, note, DeliveryMode::Queue)
                    .with_author(Author::plugin("workflow_writer")),
            );
        }
        Err(error) => {
            commands.entity(entity).try_despawn();
            notices.write(Notice::error(None, format!("Workflow activation: {error}")));
            commands.trigger(Exit(ExitReason::Failed(FailCode::FAILURE)));
        }
    }
}

#[cfg(test)]
mod tests;
