//! Native draft checks and per-session trial builds through the installed launcher.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use bevy_tasks::{AsyncComputeTaskPool, TaskPool};
use rig_harness::harness_protocol::{self, Home, RunDir, SessionId, config, env, fs, workflow};
use rig_harness::prelude::*;
use rig_tools::process::{Ended, OutputLine, Process, Spawn};
use serde_json::{Value, json};

use super::draft::{Package, base};
use crate::reload::ReloadStatus;

#[derive(Component, Clone)]
pub(super) struct Checked {
    pub package: Package,
    pub settings: String,
    pub evidence: Value,
    pub staged: Option<Arc<Staged>>,
}

pub(super) struct Staged {
    pub id: SessionId,
    pub dir: PathBuf,
    handed_off: AtomicBool,
}

impl Staged {
    fn new(run: &RunDir) -> io::Result<Self> {
        let id = SessionId::generate();
        let dir = workflow::attempt_dir(run, &id);
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        fs::create_dir(&builder, &dir)?;
        Ok(Self {
            id,
            dir,
            handed_off: AtomicBool::new(false),
        })
    }

    pub fn hand_off(&self) {
        self.handed_off.store(true, Ordering::Relaxed);
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.handed_off.load(Ordering::Relaxed) {
            fs::optional(fs::remove_dir_all(&self.dir)).ok();
        }
    }
}

/// The exact material presented for this decision, not a model-supplied path.
#[derive(Clone, Component)]
pub(super) enum Work {
    Check(Package, Vec<u8>),
    Stage(Checked),
}

impl Work {
    pub fn package(&self) -> &Package {
        match self {
            Self::Check(package, _) => package,
            Self::Stage(checked) => &checked.package,
        }
    }

    pub fn start(
        &self,
        call: Entity,
        home: &Home,
        processes: &Processes,
        wake: &Wake,
        commands: &mut Commands,
    ) {
        let work = self.clone();
        let home = home.clone();
        let launcher = processes.launcher();
        let running = Running::spawn(
            AsyncComputeTaskPool::get_or_init(TaskPool::default),
            wake,
            rig_tools::blocking(move || {
                work.build(&home, launcher)
                    .map_err(ToolExecutionError::from_error)
            }),
        );
        commands.entity(call).try_insert((running, self.clone()));
    }

    fn build(self, home: &Home, launcher: rig_tools::process::Launcher) -> io::Result<Checked> {
        let rig = harness_protocol::launcher().ok_or_else(|| {
            io::Error::other("Start the agent with rig to build a native workflow")
        })?;
        let session = SessionId::from_env()
            .map_err(io::Error::other)?
            .ok_or_else(|| io::Error::other("No launcher session"))?;
        let file = config::SettingsFile::read(&home.settings())
            .map_err(|_| io::Error::other("Could not check workflow settings"))?;
        let settings = base(&file);
        let settings_text = file.document.to_string();
        let (package, operation, input) = match self {
            Self::Check(package, examples) => {
                package.write(home)?;
                (package, "probe-workflow", Some(examples))
            }
            Self::Stage(checked) => {
                if settings != checked.settings {
                    return Err(io::Error::other(
                        "Settings changed after the probe. Check the workflow again.",
                    ));
                }
                (checked.package, "stage-workflow", None)
            }
        };
        let sources = &package.sources;
        package.verify(home)?;
        workflow::candidate(home, &package.name, &package.revision)?;
        let probe = input.is_some();
        let mut command = launcher.command(rig);
        command.args([
            "plugin",
            operation,
            &package.name,
            package.revision.as_str(),
        ]);
        let run = RunDir::from_env().ok_or_else(|| io::Error::other("No launcher run"))?;
        command
            .current_dir(home.root())
            .env(env::HOME, home.root())
            .env(env::RUN, run.path());
        let (bytes, staged) = if let Some(examples) = input {
            let examples = std::str::from_utf8(&examples).map_err(io::Error::other)?;
            (sources.encode(&[examples]), None)
        } else {
            let staged = Arc::new(Staged::new(&run)?);
            command
                .arg(staged.id.as_str())
                .env(env::SESSION, session.as_str());
            (sources.encode(&[&settings_text]), Some(staged))
        };
        let mut process = Process::start(
            command,
            Spawn {
                stdin: Some(bytes),
                ..Default::default()
            },
        )?;
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let end = process.run(Some(Instant::now() + Duration::from_secs(300)), |line| {
            match line {
                OutputLine::Out(bytes) => stdout.extend(bytes),
                OutputLine::Err(bytes) => stderr.extend(bytes),
            }
            stdout.len() + stderr.len() <= 1024 * 1024
        })?;
        if !matches!(end, Ended::Exited(status) if status.success()) {
            let diagnostics: String = String::from_utf8_lossy(&stderr)
                .chars()
                .take(8192)
                .collect();
            return Err(io::Error::other(format!(
                "{operation} failed ({end:?}): {diagnostics}"
            )));
        }
        package.verify(home)?;
        if base(
            &config::SettingsFile::read(&home.settings())
                .map_err(|_| io::Error::other("Could not check workflow settings"))?,
        ) != settings
        {
            return Err(io::Error::other(
                "Settings changed during workflow build. Check the workflow again.",
            ));
        }
        let evidence = if probe {
            serde_json::from_slice(&stdout)
                .map_err(|e| io::Error::other(format!("Invalid probe output: {e}")))?
        } else {
            Value::Null
        };
        Ok(Checked {
            package,
            settings,
            evidence,
            staged,
        })
    }
}

pub(super) fn add(app: &mut App) {
    app.add_observer(finished);
}

fn finished(
    event: On<Add<Done<Result<Checked, ToolExecutionError>>>>,
    jobs: Query<(&Done<Result<Checked, ToolExecutionError>>, &Work), Without<Outcome>>,
    status: Option<Res<ReloadStatus>>,
    mut commands: Commands,
) {
    let call = event.entity;
    let Ok((job, work)) = jobs.get(call) else {
        return;
    };
    let result = match &job.0 {
        Err(error) => ToolResult::failed(ToolExecutionError::other(error.to_string())),
        Ok(checked) => {
            let package = &checked.package;
            if matches!(work, Work::Stage(_)) {
                if matches!(
                    status.as_deref(),
                    Some(ReloadStatus::Idle | ReloadStatus::Failed)
                ) {
                    ToolResult::success(format!("Staged {} revision {} for a trial, not yet installed. End this turn now. Check for confirmation after reload. Do not repeat the action.", package.name, package.revision).into())
                } else {
                    ToolResult::failed(ToolExecutionError::other(
                        "Reload unavailable or already pending. The workflow was not activated.",
                    ))
                }
            } else {
                let passed = checked.evidence.get("passed").and_then(Value::as_bool) == Some(true);
                let output = rig_core::tool::ToolOutput::json(json!({
                    "name": package.name, "revision": package.revision.as_str(), "probe": checked.evidence,
                }));
                if passed {
                    ToolResult::success(output)
                } else {
                    ToolResult::failed(ToolExecutionError::other(
                        "Probe failed. Inspect the requests and decisions before revising.",
                    ))
                    .with_output(output)
                }
            }
        }
    };
    commands
        .entity(call)
        .try_insert_if_new(Outcome::from(result));
}
