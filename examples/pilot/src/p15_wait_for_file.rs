//! Wait for file: the tool `wait_for_file` waits until a file is there, or a
//! line of it holds a text, such as a server's log line. It looks every half
//! a second of the app's clock, changes nothing and holds nothing up.

use std::path::PathBuf;

use bevy_tasks::{IoTaskPool, TaskPool};
use rig_harness::prelude::*;
use rig_harness::rig_tools::MAX_FILE_BYTES;
use rig_harness::rig_tools::workspace::{Root, Stat, Workspace};
use schemars::JsonSchema;
use serde::Deserialize;

/// How often it looks.
const EVERY: Duration = Duration::from_millis(500);
/// The seconds a wait takes when the call names none, and at most.
const SECS: u64 = 60;
const MOST_SECS: u64 = 600;
/// How many of the file's last lines a wait that found nothing shows.
const LAST: usize = 5;

const DESCRIPTION: &str = "Wait until a file exists or, with `contains`, until a line of it holds \
    that text, such as a log line of a server that starts. Use it instead of `sleep` or reading \
    the file again and again. If it has not happened in time, the result says so and shows the \
    file's last lines.";

#[derive(Deserialize, JsonSchema, Clone)]
#[serde(deny_unknown_fields)]
struct Args {
    /// The file; a relative path is taken from the working directory.
    path: String,
    /// The text a line of the file must hold.
    contains: Option<String>,
    /// How long to wait at most: 60 unless given, no more than 600.
    timeout_secs: Option<u64>,
}

/// On a call that waits.
#[derive(Component, Clone)]
struct Wait {
    args: Args,
    file: PathBuf,
    /// When it began, by the app's clock.
    since: Duration,
}

/// What a look at the file saw.
#[derive(Default)]
struct Look {
    /// What the call waits for, once it is so.
    found: Option<String>,
    /// The file's last lines, or that it is not there.
    last: String,
}

/// The tool `wait_for_file`.
#[derive(Default)]
pub struct WaitForFilePlugin;

impl Plugin for WaitForFilePlugin {
    fn build(&self, app: &mut App) {
        // A call that touches no file, for the calls beside it: one of them
        // may write the very file.
        let options = ToolOptions {
            footprint: Some(Touches::Reads(Scope::Paths(Vec::new()))),
        };
        let look_again = look_again.run_if(on_timer(EVERY)).before(AgentLoop);
        app.add_open_tool("wait_for_file", DESCRIPTION, options, begin)
            .add_systems(Update, look_again)
            .add_observer(looked);
    }
}

/// Starts looking, at once.
fn begin(
    called: On<ToolCalled<Args>>,
    places: PerCallTools,
    workspace: Res<ProjectWorkspace>,
    (time, wake): (Res<Time>, Res<Wake>),
    mut calls: Query<&mut Decision>,
    mut commands: Commands,
) {
    let args = called.args.clone();
    let root = Root::from(places.place(Some(called.agent), workspace.0.clone()));
    let file = match root.place(&args.path) {
        Ok(file) => file,
        Err(why) => {
            if let Ok(mut decision) = calls.get_mut(called.call) {
                decision.decide(by(), ToolResult::failed(why));
            }
            return;
        }
    };
    let since = time.elapsed();
    let wait = Wait { args, file, since };
    // A reminder that the call still runs would only interrupt it.
    let waits = (wait.clone(), Foreground, KeepAwake(EVERY));
    commands.entity(called.call).insert(waits);
    look(called.call, &wait, &workspace, &wake, &mut commands);
}

fn look_again(
    calls: Query<(Entity, &Wait), (Without<Running>, Without<Outcome>)>,
    workspace: Res<ProjectWorkspace>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    for (call, wait) in &calls {
        look(call, wait, &workspace, &wake, &mut commands);
    }
}

/// Looks at the file: here when it is on this machine, else in a task.
fn look(
    call: Entity,
    wait: &Wait,
    workspace: &ProjectWorkspace,
    wake: &Wake,
    commands: &mut Commands,
) {
    if workspace.0.host_for(&wait.file).is_none() {
        let look = Done(wait.look(&*workspace.0));
        commands.entity(call).insert(look);
        return;
    }
    let (wait, workspace) = (wait.clone(), workspace.0.clone());
    let look = blocking(move || Ok(wait.look(&*workspace)));
    let look = async move { look.await.unwrap_or_default() };
    let pool = IoTaskPool::get_or_init(TaskPool::default);
    let running = Running::spawn(pool, wake, look);
    commands.entity(call).insert(running);
}

/// Ends the wait when what it waits for is so, or its time is over.
fn looked(
    done: On<Insert<Done<Look>>>,
    mut calls: Query<(&Wait, &Done<Look>, &mut Decision)>,
    time: Res<Time>,
    mut commands: Commands,
) {
    let Ok((wait, Done(look), mut decision)) = calls.get_mut(done.entity) else {
        return;
    };
    let waited = time.elapsed().saturating_sub(wait.since);
    let secs = waited.as_secs_f32();
    let Args { path, .. } = &wait.args;
    let said = if let Some(found) = &look.found {
        format!("{found}\n(after {secs:.1} s)")
    } else if waited >= wait.limit() {
        let last = &look.last;
        format!("It has not happened yet, after {secs:.0} s of waiting for `{path}`. {last}")
    } else {
        let last = &look.last;
        let why = format!("Stopped after {secs:.0} s, while waiting for `{path}`. {last}");
        let stopped = ToolResult::failed(ToolExecutionError::cancelled(why));
        let stopped = IfStopped(Outcome::from(stopped));
        commands.entity(done.entity).insert(stopped);
        return;
    };
    decision.decide(by(), ToolResult::success(said.into()));
    commands.entity(done.entity).remove::<(Wait, KeepAwake)>();
}

fn by() -> Decider {
    Decider::plugin("wait-for-file")
}

impl Wait {
    fn limit(&self) -> Duration {
        let secs = self.args.timeout_secs.unwrap_or(SECS);
        Duration::from_secs(secs.min(MOST_SECS))
    }

    fn look(&self, workspace: &dyn Workspace) -> Look {
        let path = &self.args.path;
        if let Ok(Stat::Missing) | Err(_) = workspace.stat(&self.file) {
            return Look {
                found: None,
                last: "There is no such file.".to_owned(),
            };
        }
        let Some(wanted) = &self.args.contains else {
            return Look {
                found: Some(format!("`{path}` is there.")),
                last: String::new(),
            };
        };
        // What is no text, or no file at all, has no line that holds it.
        let text = workspace.read(&self.file, MAX_FILE_BYTES);
        let text = text.map(|read| read.text()).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        let last = lines.get(lines.len().saturating_sub(LAST)..);
        let last = last.unwrap_or_default().join("\n");
        let found = lines.iter().find(|line| line.contains(wanted));
        Look {
            found: found.map(|line| format!("`{path}` holds the line:\n{line}")),
            last: format!("The file's last lines:\n{last}"),
        }
    }
}

#[cfg(test)]
mod tests;
