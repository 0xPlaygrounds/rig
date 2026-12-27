//! Format on write: once a tool changed a file, the formatter and the linter
//! set for its extension run, and what they did goes in the call's result.
//! Each is a command that gets the file's path as its last argument.
//!
//! ```toml
//! [format_on_write.rs]
//! formatter = "rustfmt --edition 2024"
//! linter = "typos"
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_tasks::{IoTaskPool, TaskPool};
use rig_harness::prelude::*;
use rig_harness::rig_core::tool::{
    ContentHash, FileState, FilesChanged, HunkLine, ToolOutput, content_hash,
};
use rig_harness::rig_tools::fs::file_change;
use rig_harness::rig_tools::process::{Launcher, Spawn};
use rig_harness::rig_tools::workspace::Workspace;

/// How long a command may run.
const PATIENCE: Duration = Duration::from_secs(60);
/// The most lines a result shows of what the formatter changed.
const SHOWN: usize = 40;

/// `[format_on_write]` in `settings.toml`: what runs, by file extension.
#[derive(Resource, serde::Deserialize, Default)]
#[serde(transparent)]
struct FormatOnWrite(HashMap<String, Tools>);

#[derive(serde::Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Tools {
    formatter: Option<String>,
    linter: Option<String>,
}

/// On a call whose file the tools work on or worked on: what they did, until
/// its result says so.
#[derive(Component)]
struct Report(Option<String>);

/// What the tools did, as their work ends.
struct Did(String);

/// Formats and checks each file a tool changed.
#[derive(Default)]
pub struct FormatOnWritePlugin;

impl Plugin for FormatOnWritePlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<FormatOnWrite>("format_on_write")
            .add_systems(
                AgentPass,
                (add_report, format).chain().in_set(ReviewSystems::Edit),
            )
            .add_observer(formatted);
    }
}

/// Holds the result of each call that changed a file while the tools run, so
/// that a later call of the reply that reads the file waits for them too.
fn format(
    calls: Query<
        (Entity, &Effect, &Outcome, &Published, &ForAgent),
        (ReadyToSettle, ToolCalls, Without<Report>),
    >,
    agents: Query<(Option<&WorkDir>, &FilesSeen)>,
    settings: Res<FormatOnWrite>,
    (root, workspace): (Res<ProjectRoot>, Res<ProjectWorkspace>),
    (processes, wake): (Res<Processes>, Res<Wake>),
    mut commands: Commands,
) {
    for (call, effect, outcome, published, &ForAgent(agent)) in &calls {
        let Ok(Some(FilesChanged(changes))) = published.0.get() else {
            continue;
        };
        // A file tool changes one file per call.
        let Some(change) = changes.into_iter().next() else {
            continue;
        };
        let path = PathBuf::from(change.path);
        let extension = path.extension().and_then(|it| it.to_str());
        let tools = extension.and_then(|it| settings.0.get(it));
        let written = change.after.and_then(|FileState { hash, .. }| hash);
        let (Some(tools), Some(written), Ok((dir, seen))) = (tools, written, agents.get(agent))
        else {
            continue;
        };
        if !outcome.tool_result().is_success() {
            continue;
        }
        let dir = dir.map_or(&root.0, |dir| &dir.0);
        let job = Job {
            tools: tools.clone(),
            path,
            written,
            seen: seen.clone(),
            copy: format!("format-{}-{}", std::process::id(), effect.id()),
            workspace: workspace.0.clone(),
            launcher: processes.launcher().in_dir(dir),
        };
        let work = async move {
            let did = blocking(move || Ok(job.run())).await;
            Did(did.unwrap_or_else(|why| format!("Formatting failed: {}", why.message())))
        };
        let pool = IoTaskPool::get_or_init(TaskPool::default);
        let running = Running::spawn(pool, &wake, work);
        commands.entity(call).insert(Report(None));
        commands.spawn((Name::new("formatting the file"), HoldOf(call), running));
    }
}

/// The tools are done: what they did goes to the call, which is let go.
fn formatted(
    done: On<Add<Done<Did>>>,
    holds: Query<(&Done<Did>, &HoldOf)>,
    mut commands: Commands,
) {
    if let Ok((Done(Did(what)), &HoldOf(call))) = holds.get(done.entity) {
        commands.entity(call).insert(Report(Some(what.clone())));
        commands.entity(done.entity).despawn();
    }
}

/// Puts what the tools did at the end of the call's result.
fn add_report(mut calls: Query<(&mut Report, &mut Outcome), (ReadyToSettle, ToolCalls)>) {
    for (mut report, mut outcome) in &mut calls {
        if let Some(did) = report.0.take() {
            let result = outcome.tool_result();
            let text = format!("{}\n\n{did}", result.output().render());
            *outcome = result.with_output(ToolOutput::text(text)).into();
        }
    }
}

/// The work on one file, on a thread of its own. A stop ends the command
/// that runs and lets the thread finish.
struct Job {
    tools: Tools,
    path: PathBuf,
    /// The hash of what the tool wrote.
    written: ContentHash,
    seen: FilesSeen,
    /// What the name of the copy the formatter works on begins with.
    copy: String,
    workspace: Arc<dyn Workspace>,
    launcher: Launcher,
}

impl Job {
    /// Formats the file, then checks it; what that did, for the model.
    fn run(self) -> String {
        let mut did = Vec::new();
        if let Some(formatter) = &self.tools.formatter {
            did.push(match self.format(formatter) {
                Ok(lines) if lines.is_empty() => format!("`{formatter}` changed nothing."),
                Ok(lines) => format!(
                    "Formatted by `{formatter}`. The lines it changed now read:\n{}",
                    lines.trim_end()
                ),
                Err(why) => format!(
                    "Formatting by `{formatter}` failed, so the file is as you wrote it: {why}"
                ),
            });
        }
        if let Some(linter) = &self.tools.linter {
            let (Ok(said) | Err(said)) = self.command(linter, &self.path);
            did.push(match said.as_str() {
                "" => format!("`{linter}` found nothing."),
                said => format!("`{linter}` says:\n{said}"),
            });
        }
        did.join("\n\n")
    }

    /// Formats a copy beside the file, where the formatter finds its own
    /// settings, and puts it in place in one step: whatever goes wrong, the
    /// file is whole. The lines that changed.
    fn format(&self, formatter: &str) -> Result<String, String> {
        const CHANGED: &str = "something else changed it meanwhile";
        let read = |path: &Path| {
            let text = self.workspace.read_text(path);
            text.map_err(|why| why.message().to_owned())
        };
        let before = read(&self.path)?;
        if content_hash(before.as_bytes()) != self.written {
            return Err(CHANGED.to_owned());
        }
        let name = self.path.file_name().unwrap_or_default().to_string_lossy();
        let copy = self.path.with_file_name(format!(".{}-{name}", self.copy));
        let made = self.workspace.write(&copy, before.as_bytes());
        let after = made
            .map_err(|why| why.to_string())
            .and_then(|()| self.command(formatter, &copy))
            .and_then(|_| read(&copy));
        self.workspace.remove(&copy).ok();
        let after = after?;
        let held = Some(&self.written);
        let put = self.workspace.write_if(&self.path, after.as_bytes(), held);
        if put.map_err(|why| why.to_string())?.is_some() {
            return Err(CHANGED.to_owned());
        }
        // The agent reads the changed lines, so it knows the file.
        self.seen.0.saw_whole(&self.path, &after);
        let change = file_change("", Some(&before), Some(&after));
        let lines = change.hunks.iter().flat_map(|hunk| &hunk.lines);
        let changed = lines.filter_map(|line| match line {
            HunkLine::Added(text) => Some(text.as_str()),
            _ => None,
        });
        Ok(changed.take(SHOWN).collect())
    }

    /// Runs `command` on `file`: what it printed, as an error if it failed.
    fn command(&self, command: &str, file: &Path) -> Result<String, String> {
        let line = format!("{command} \"$1\"");
        let args = ["-c".into(), line.into(), "sh".into(), file.into()];
        let how = Spawn {
            merge_stderr: true,
            ..Spawn::default()
        };
        let dir = self.launcher.cwd.as_deref();
        let ran = self
            .workspace
            .spawn(&self.launcher, dir, "sh".as_ref(), &args, how)
            .and_then(|process| process.output(Some(PATIENCE)))
            .map_err(|why| why.to_string())?;
        let said = String::from_utf8_lossy(&ran.stdout).trim().to_owned();
        match ran.status.success() {
            true => Ok(said),
            false if said.is_empty() => Err(ran.status.to_string()),
            false => Err(said),
        }
    }
}

#[cfg(test)]
mod tests;
