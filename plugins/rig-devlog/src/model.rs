//! Persistent cross-session state model, task checklist validation, and secret scrubbing.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;

use rig_basics::external_session::{OutcomeKind, PlanItem, PlanStatus};
use rig_core::redact::{REDACTED, has_secret, text as redact_text};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current schema version written to `state.json`.
pub const STATE_VERSION: u32 = 1;

/// Minimum byte length required before treating a loaded secret string as an explicit redaction
/// literal.
const MIN_SECRET_LEN: usize = 8;

/// Error returned when mutating or validating [`DevlogState`] tasks.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum TaskError {
    /// A task entry had a blank identifier.
    #[error("task id cannot be empty")]
    EmptyId,
    /// A task entry had a blank title.
    #[error("task `{0}` title cannot be empty")]
    EmptyTitle(String),
    /// Two tasks shared the same identifier.
    #[error("duplicate task id `{0}`")]
    DuplicateId(String),
    /// An update referenced a task identifier absent from the plan.
    #[error("unknown task id `{0}`")]
    UnknownTask(String),
}

/// Execution state of one task in [`DevlogState`].
#[derive(Serialize, Deserialize, JsonSchema, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    /// Not started yet.
    #[default]
    Pending,
    /// Currently in progress.
    InProgress,
    /// Completed.
    Completed,
    /// Dropped or no longer applicable.
    Canceled,
}

impl fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pending => f.write_str("pending"),
            Self::InProgress => f.write_str("in_progress"),
            Self::Completed => f.write_str("completed"),
            Self::Canceled => f.write_str("canceled"),
        }
    }
}

impl From<TaskStatus> for PlanStatus {
    fn from(status: TaskStatus) -> Self {
        match status {
            TaskStatus::Pending => Self::Pending,
            TaskStatus::InProgress => Self::InProgress,
            TaskStatus::Completed => Self::Completed,
            TaskStatus::Canceled => Self::Canceled,
        }
    }
}

/// Input specification used when defining or adding a task.
#[derive(Serialize, Deserialize, JsonSchema, Clone, Debug, PartialEq, Eq)]
pub struct TaskSpec {
    /// Short stable identifier such as `"T1"`.
    pub id: String,
    /// Concise task description.
    pub title: String,
    /// Initial or updated status; defaults to [`TaskStatus::Pending`].
    #[serde(default)]
    pub status: Option<TaskStatus>,
    /// Optional context or implementation notes.
    #[serde(default)]
    pub notes: Option<String>,
}

/// A tracked task in the issue's ordered checklist.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Task {
    /// Short stable identifier such as `"T1"`.
    pub id: String,
    /// Concise task description.
    pub title: String,
    /// Current lifecycle state.
    #[serde(default)]
    pub status: TaskStatus,
    /// Optional freeform implementation notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

impl Task {
    fn from_spec(spec: TaskSpec) -> Self {
        Self {
            id: spec.id.trim().to_owned(),
            title: spec.title.trim().to_owned(),
            status: spec.status.unwrap_or_default(),
            notes: normalize_opt(spec.notes),
        }
    }
}

/// Summary of a shell command run during a session.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct CommandRecord {
    /// Command string as executed.
    pub command: String,
    /// Process exit code when reported by the shell tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// Whether the command completed cleanly.
    pub succeeded: bool,
}

/// How an individual agent run ended.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunOutcome {
    /// Finished via `OutcomeKind::Done` or a clean quit without interruption.
    Done,
    /// Paused awaiting user clarification via `OutcomeKind::NeedsInput`.
    NeedsInput,
    /// Stopped as uncompletable via `OutcomeKind::GaveUp`.
    GaveUp,
    /// Interrupted or ended before completion.
    Stopped,
    /// Exited with a non-zero launcher or runner failure.
    Failed,
}

impl RunOutcome {
    /// Whether this outcome leaves work paused or incomplete, making an out-of-band Git WIP
    /// commit capture appropriate.
    pub const fn should_capture_wip(self) -> bool {
        matches!(self, Self::NeedsInput | Self::Stopped | Self::Failed)
    }

    /// Short display label for Markdown rendering.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::NeedsInput => "needs_input",
            Self::GaveUp => "gave_up",
            Self::Stopped => "stopped",
            Self::Failed => "failed",
        }
    }
}

impl From<OutcomeKind> for RunOutcome {
    fn from(kind: OutcomeKind) -> Self {
        match kind {
            OutcomeKind::Done => Self::Done,
            OutcomeKind::NeedsInput => Self::NeedsInput,
            OutcomeKind::GaveUp => Self::GaveUp,
        }
    }
}

/// Record of a single run in the devlog.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct RunEntry {
    /// 1-based sequential run number.
    pub run: u32,
    /// RFC 3339 timestamp when the run completed or exited.
    pub timestamp: String,
    /// External session identifier (such as an agent session ID).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Web URL for the external session, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_url: Option<String>,
    /// How this run ended.
    pub outcome: RunOutcome,
    /// Concise summary of work accomplished and next steps.
    pub summary: String,
    /// Clarifying options offered when `outcome` is [`RunOutcome::NeedsInput`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    /// Workspace-relative file paths read during the run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_read: Vec<String>,
    /// Workspace-relative file paths created, edited, or deleted during the run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_modified: Vec<String>,
    /// Commands executed during the run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<CommandRecord>,
    /// Out-of-band Git WIP commit SHA captured at exit, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wip_commit: Option<String>,
    /// Workspace-relative paths omitted from the WIP commit because they matched sensitive path
    /// patterns or contained secret literals.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wip_skipped_files: Vec<String>,
}

/// Complete cross-session state persisted to `state.json`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct DevlogState {
    /// Schema format version.
    #[serde(default = "default_version")]
    pub version: u32,
    /// Issue or session key such as `"ENG-123"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub issue: Option<String>,
    /// Saved working branch name when not on the default branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    /// HEAD commit SHA recorded at the end of the latest run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    /// Ordered task checklist shared across runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tasks: Vec<Task>,
    /// Architectural decisions and user answers preserved across runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<String>,
    /// Chronological run entries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<RunEntry>,
}

const fn default_version() -> u32 {
    STATE_VERSION
}

impl Default for DevlogState {
    fn default() -> Self {
        Self::new(None)
    }
}

impl DevlogState {
    /// Creates an empty state initialized for `issue`.
    pub fn new(issue: Option<String>) -> Self {
        Self {
            version: STATE_VERSION,
            issue,
            branch: None,
            head: None,
            tasks: Vec::new(),
            decisions: Vec::new(),
            runs: Vec::new(),
        }
    }

    /// Whether any prior run, task, or decision has already been recorded.
    pub fn has_history(&self) -> bool {
        !self.runs.is_empty() || !self.tasks.is_empty() || !self.decisions.is_empty()
    }

    /// Replaces the task checklist after validating IDs and titles.
    pub fn set_plan(&mut self, specs: Vec<TaskSpec>) -> Result<(), TaskError> {
        let tasks: Vec<Task> = specs.into_iter().map(Task::from_spec).collect();
        validate_tasks(&tasks)?;
        self.tasks = tasks;
        Ok(())
    }

    /// Appends one new task after validating non-empty fields and ID uniqueness in place.
    pub fn add_task(&mut self, spec: TaskSpec) -> Result<(), TaskError> {
        let task = Task::from_spec(spec);
        if task.id.is_empty() {
            return Err(TaskError::EmptyId);
        }
        if task.title.is_empty() {
            return Err(TaskError::EmptyTitle(task.id));
        }
        if self.tasks.iter().any(|existing| existing.id == task.id) {
            return Err(TaskError::DuplicateId(task.id));
        }
        self.tasks.push(task);
        Ok(())
    }

    /// Updates an existing task by `id` in place.
    pub fn update_task(
        &mut self,
        id: &str,
        title: Option<String>,
        status: Option<TaskStatus>,
        notes: Option<String>,
    ) -> Result<(), TaskError> {
        let target_id = id.trim();
        let next_title = match title {
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(TaskError::EmptyTitle(target_id.to_owned()));
                }
                Some(trimmed.to_owned())
            }
            None => None,
        };
        let task = self
            .tasks
            .iter_mut()
            .find(|task| task.id == target_id)
            .ok_or_else(|| TaskError::UnknownTask(target_id.to_owned()))?;
        if let Some(new_title) = next_title {
            task.title = new_title;
        }
        if let Some(status) = status {
            task.status = status;
        }
        if notes.is_some() {
            task.notes = normalize_opt(notes);
        }
        Ok(())
    }

    /// Appends a non-empty decision if it is not already recorded.
    pub fn add_decision(&mut self, decision: impl Into<String>) -> bool {
        let trimmed = decision.into();
        let trimmed = trimmed.trim();
        if trimmed.is_empty() || self.decisions.iter().any(|existing| existing == trimmed) {
            return false;
        }
        self.decisions.push(trimmed.to_owned());
        true
    }

    /// Maps all tasks into [`PlanItem`]s for external session progress syncing.
    pub fn to_plan_items(&self) -> Vec<PlanItem> {
        self.tasks
            .iter()
            .map(|task| PlanItem::new(format!("{}: {}", task.id, task.title), task.status.into()))
            .collect()
    }

    /// Replaces any secret values across persisted prose fields with `[REDACTED]`.
    pub fn scrub_secrets(&mut self, sorted_secrets: &[String]) {
        for task in &mut self.tasks {
            task.title = scrub_text(&task.title, sorted_secrets);
            task.notes = task.notes.as_deref().map(|s| scrub_text(s, sorted_secrets));
        }
        for decision in &mut self.decisions {
            *decision = scrub_text(decision, sorted_secrets);
        }
        for run in &mut self.runs {
            run.summary = scrub_text(&run.summary, sorted_secrets);
            run.session_url = run
                .session_url
                .as_deref()
                .map(|s| scrub_text(s, sorted_secrets));
            for option in &mut run.options {
                *option = scrub_text(option, sorted_secrets);
            }
            for cmd in &mut run.commands {
                cmd.command = scrub_text(&cmd.command, sorted_secrets);
            }
        }
    }
}

/// Filters `secrets` to values of at least 8 bytes, sorted longest-first and deduplicated.
pub fn sort_secrets(secrets: &[String]) -> Vec<String> {
    let mut sorted: Vec<String> = secrets
        .iter()
        .filter(|secret| secret.len() >= MIN_SECRET_LEN)
        .cloned()
        .collect();
    sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    sorted.dedup();
    sorted
}

/// Detects known secret bytes in any file and structured token patterns in UTF-8 files.
pub fn contains_secret(input: &[u8], sorted_secrets: &[String]) -> bool {
    if let Ok(text) = std::str::from_utf8(input) {
        return has_secret(text)
            || sorted_secrets
                .iter()
                .any(|secret| secret.len() >= MIN_SECRET_LEN && text.contains(secret.as_str()));
    }
    sorted_secrets.iter().any(|secret| {
        secret.len() >= MIN_SECRET_LEN
            && input
                .windows(secret.len())
                .any(|window| window == secret.as_bytes())
    })
}

/// Replaces explicit pre-sorted secret values and structured token patterns with `[REDACTED]`.
pub fn scrub_text(input: &str, sorted_secrets: &[String]) -> String {
    let mut cleaned = Cow::Borrowed(input);
    for secret in sorted_secrets {
        if secret.len() >= MIN_SECRET_LEN && cleaned.contains(secret.as_str()) {
            cleaned = Cow::Owned(cleaned.replace(secret.as_str(), REDACTED));
        }
    }
    redact_text(&cleaned).into_owned()
}

fn normalize_opt(value: Option<String>) -> Option<String> {
    value.and_then(|s| {
        let trimmed = s.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    })
}

/// Validates non-empty task IDs, non-empty titles, and uniqueness.
pub fn validate_tasks(tasks: &[Task]) -> Result<(), TaskError> {
    let mut seen = HashSet::with_capacity(tasks.len());
    for task in tasks {
        if task.id.is_empty() {
            return Err(TaskError::EmptyId);
        }
        if task.title.is_empty() {
            return Err(TaskError::EmptyTitle(task.id.clone()));
        }
        if !seen.insert(task.id.as_str()) {
            return Err(TaskError::DuplicateId(task.id.clone()));
        }
    }
    Ok(())
}
