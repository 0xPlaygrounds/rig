//! Checks each file the agent writes, with the command `[check_writes]
//! command = "typos"` in `settings.toml` names, which gets the file's path as
//! its last argument. Once a `write` or `edit` succeeded, a hold keeps its result while the
//! command runs off the main thread, and when the command fails its output
//! goes at the end of the result, so the model reads both at once.

use bevy_tasks::{IoTaskPool, TaskPool};
use rig_harness::prelude::*;
use rig_harness::rig_core::effect::Answered;
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::rig_tools::{Shell, ShellArgs};
use serde::Deserialize;

/// How long a command may run.
const SECONDS: u64 = 30;

/// The `[check_writes]` table of `settings.toml`.
#[derive(
    rig_harness::rig_core::schemars::JsonSchema, Resource, Deserialize, Clone, Debug, Default,
)]
#[schemars(crate = "rig_harness::rig_core::schemars")]
#[serde(default, deny_unknown_fields)]
pub struct CheckWrites {
    /// The command that checks a file; without one nothing is checked.
    pub command: Option<String>,
}

/// On a call whose file is being or was checked: once is enough.
#[derive(Component)]
struct Checked;

/// What a check said, once it ran; `None` when the file is fine.
struct Report(Option<String>);

/// On a call whose check failed, until its result says so.
#[derive(Component)]
struct Findings(String);

/// The plugin's Review systems, for other plugins to order against.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CheckWritesSystems;

/// Runs [`CheckWrites::command`] on what the agent writes.
#[derive(Default)]
pub struct CheckWritesPlugin;

impl Plugin for CheckWritesPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<CheckWrites>("check_writes")
            .init_resource::<ProjectRoot>()
            .init_resource::<Processes>()
            .configure_sets(AgentPass, CheckWritesSystems.in_set(ReviewSystems::Edit))
            .add_systems(
                AgentPass,
                (add_findings, check).chain().in_set(CheckWritesSystems),
            )
            .add_observer(checked);
    }
}

/// Holds each successful write while the command runs on its file.
fn check(
    calls: Query<
        (Entity, &ToolRequest, &Outcome, &ForAgent),
        (ReadyToSettle, ToolCalls, Without<Checked>),
    >,
    dirs: Query<&WorkDir>,
    (settings, root): (Res<CheckWrites>, Res<ProjectRoot>),
    (processes, wake): (Res<Processes>, Res<Wake>),
    mut commands: Commands,
) {
    let Some(command) = &settings.command else {
        return;
    };
    for (call, request, outcome, &ForAgent(agent)) in &calls {
        let function = &request.call.function;
        if !matches!(function.name.as_str(), "write" | "edit")
            || !outcome.tool_result().is_success()
        {
            continue;
        }
        let path = function.arguments.get("path");
        let path = path.and_then(|it| it.as_str()).unwrap_or_default();
        // Where the tool took a relative path from.
        let dir = dirs.get(agent).map_or(&root.0, |dir| &dir.0);
        let shell = Shell {
            launcher: processes.launcher().in_dir(dir),
            ..Shell::default()
        };
        let quoted = path.replace('\'', r"'\''");
        let args = ShellArgs::new(format!("{command} '{quoted}'")).timeout_secs(SECONDS);
        let work = async move {
            Report(match shell.run(args).await {
                Ok(ran) if ran.status.success() => None,
                Ok(ran) => Some(ran.output),
                Err(why) => Some(why.to_string()),
            })
        };
        let pool = IoTaskPool::get_or_init(TaskPool::default);
        let running = Running::spawn(pool, &wake, work);
        commands.entity(call).insert(Checked);
        commands.spawn((Name::new("checking the file"), HoldOf(call), running));
    }
}

/// A check ran: what it said goes to its call, which the hold lets go.
fn checked(
    done: On<Add<Done<Report>>>,
    checks: Query<(&Done<Report>, &HoldOf)>,
    mut commands: Commands,
) {
    let Ok((Done(Report(said)), &HoldOf(call))) = checks.get(done.entity) else {
        return;
    };
    if let Some(said) = said {
        commands.entity(call).insert(Findings(said.clone()));
    }
    commands.entity(done.entity).despawn();
}

/// Puts what a failed check said at the end of its call's result.
fn add_findings(
    mut calls: Query<(Entity, &Findings, &mut Outcome), (ReadyToSettle, ToolCalls)>,
    mut commands: Commands,
) {
    for (call, Findings(said), mut outcome) in &mut calls {
        commands.entity(call).remove::<Findings>();
        let Ok(Answered::ToolResult { result }) = &outcome.0 else {
            continue;
        };
        let text = format!(
            "{}\n\nThe file's check failed:\n{said}",
            result.output().render()
        );
        let result = result.clone().with_output(ToolOutput::text(text));
        if let Some(answer) = outcome.review() {
            *answer = Resolution::from(result);
        }
    }
}

#[cfg(test)]
mod tests;
