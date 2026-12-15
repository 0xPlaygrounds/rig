//! Cross-session devlog, task checklist, and uncommitted WIP persistence under out-of-band Git
//! refs.
//!
//! [`DevlogPlugin`] reads and writes `devlog.md` and `state.json` under `refs/rig/devlog/<ISSUE>`
//! (configurable via `[devlog]` in `settings.toml` or `RIG_DEVLOG_REF_PREFIX`) and stores any
//! paused/incomplete uncommitted edits as an out-of-band Git WIP commit under a sibling ref
//! (`refs/rig/devlog-wip/<ISSUE>` by default). On resume onto a clean checkout, it restores the
//! saved branch and cherry-picks the WIP commit back onto the working tree as unstaged edits,
//! injects a compact `<devlog>` [`PromptSection`], keeps [`SessionPlan`] synchronized with
//! external session fronts, and publishes a [`SessionLink`] before [`SessionCloseSystems`].
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_devlog::DevlogPlugin;
//!
//! let mut app = App::new();
//! app.add_plugins(DevlogPlugin::default());
//! ```

use std::path::{Path, PathBuf};

use bevy_log::{info, warn};
use chrono::Utc;
use rig_basics::external_session::{
    ExternalSession, OutcomeKind, PlanItem, ReportedOutcome, SessionCloseSystems, SessionInputWait,
    SessionLink, SessionPlan,
};
use rig_basics::redact::{RecordRedactSystems, RedactPlugin};
use rig_core::completion::AssistantContent;
use rig_core::effect::{Answered, EffectKind, EffectRecord};
use rig_core::tool::{ExitStatus, FilesChanged};
use rig_harness::prelude::*;
use rig_harness::rig_ecs::StopTurnsOnExit;
use rig_harness::rig_ecs::stage::AgentLoop;
use rig_harness::services::Processes;
use rig_tools::process::Launcher;
use serde::Deserialize;
use serde_json::Value;

pub(crate) mod git;
pub(crate) mod model;
pub(crate) mod render;
pub(crate) mod tool;

#[cfg(test)]
mod tests;

use git::{
    DEFAULT_REF_PREFIX, GitStore, RestoreStatus, discover_repo_root, inspect_worktree,
    ref_for_issue,
};
use model::{CommandRecord, DevlogState, RunEntry, RunOutcome, scrub_text};
use render::render_prompt_section;

const MAX_FILES_PER_RUN: usize = 64;
const MAX_COMMANDS_PER_RUN: usize = 24;
const MAX_COMMAND_LEN: usize = 240;
const DEFAULT_REMOTE: &str = "origin";

/// Prompt section XML tag name used for cold-start devlog injection.
pub const PROMPT_TAG: &str = "devlog";

/// Variable enabling or disabling devlog persistence (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`).
pub const ENABLED_ENV: &str = "RIG_DEVLOG_ENABLED";

/// Variable naming the issue or session key used to derive the devlog Git ref.
pub const ISSUE_ENV: &str = "RIG_DEVLOG_ISSUE";

/// Variable naming an explicit Git ref path override.
pub const REF_ENV: &str = "RIG_DEVLOG_REF";

/// Variable naming the Git ref prefix override (default: `refs/rig/devlog`).
pub const REF_PREFIX_ENV: &str = "RIG_DEVLOG_REF_PREFIX";

/// Variable naming the repository directory override.
pub const REPO_ENV: &str = "RIG_DEVLOG_REPO";

/// Variable naming the Git remote override (`""` disables push/fetch).
pub const REMOTE_ENV: &str = "RIG_DEVLOG_REMOTE";

/// Settings loaded from `[devlog]` in `settings.toml` or supplied to
/// [`DevlogPlugin::with_settings`].
#[derive(Resource, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct DevlogSettings {
    /// Explicit enable/disable override (`None` activates when an issue, ref, or
    /// [`ExternalSession`] is present).
    pub enabled: Option<bool>,
    /// Repository directory override (`None` uses current working directory).
    pub repo: Option<PathBuf>,
    /// Explicit Git ref override (`None` derives `<ref_prefix>/<ISSUE>`).
    pub ref_name: Option<String>,
    /// Ref prefix for `<ref_prefix>/<ISSUE>` (`refs/rig/devlog` by default).
    pub ref_prefix: Option<String>,
    /// Explicit issue or session key override.
    pub issue: Option<String>,
    /// Remote name (`None` defaults to `"origin"`; `Some("")` disables push/fetch).
    pub remote: Option<String>,
}

/// Bevy plugin providing cross-session devlog persistence and the `devlog` tool.
#[derive(Default)]
pub struct DevlogPlugin {
    settings: Option<DevlogSettings>,
}

impl DevlogPlugin {
    /// Creates a plugin reading `[devlog]` from `settings.toml` and `RIG_DEVLOG_*` environment
    /// variables.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a plugin with explicit [`DevlogSettings`] overrides.
    pub fn with_settings(settings: DevlogSettings) -> Self {
        Self {
            settings: Some(settings),
        }
    }
}

/// System set in `Last` that saves `devlog.md`/`state.json`, manages out-of-band WIP commits,
/// and spawns [`SessionLink`] before [`SessionCloseSystems`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DevlogSaveSystems;

/// Runtime state held by [`DevlogPlugin`] for the lifetime of a single run.
#[derive(Resource, Default)]
pub(crate) struct DevlogRuntime {
    pub(crate) active: bool,
    pub(crate) tool_registered: bool,
    pub(crate) loaded: bool,
    pub(crate) prompt_attached: bool,
    pub(crate) saved_on_exit: bool,
    checkpoint: Option<WaitCheckpoint>,
    pub(crate) settings: DevlogSettings,
    pub(crate) store: Option<GitStore>,
    pub(crate) repo_root: Option<PathBuf>,
    pub(crate) restore_status: RestoreStatus,
    pub(crate) state: DevlogState,
    pub(crate) current_run_summary: Option<String>,
    pub(crate) files_read: Vec<String>,
    pub(crate) files_modified: Vec<String>,
    pub(crate) commands: Vec<CommandRecord>,
    pub(crate) last_assistant_reply: Option<String>,
}

struct WaitCheckpoint {
    wait: Entity,
    saved: bool,
}

/// Marker component identifying the spawned `<devlog>` [`PromptSection`] entity.
#[derive(Component)]
struct DevlogPromptSection;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Activation {
    Disabled,
    Immediate,
    AwaitExternalIssue,
}

#[derive(Component)]
struct DevlogStarting;

impl Plugin for DevlogPlugin {
    fn build(&self, app: &mut App) {
        let override_settings = self
            .settings
            .clone()
            .or_else(|| app.world().get_resource::<DevlogSettings>().cloned());
        app.add_setting::<DevlogSettings>("devlog");
        if let Some(settings) = override_settings {
            app.insert_resource(settings);
        }

        let initial_resolved = resolve_settings(app.world().resource::<DevlogSettings>(), &env_var);
        if initial_resolved.enabled != Some(false) {
            rig_harness::load::<RedactPlugin>(app, "rig-basics", "");
        }

        if !app.world().contains_resource::<DevlogRuntime>() {
            app.init_resource::<DevlogRuntime>();
        }

        app.configure_sets(
            Last,
            DevlogSaveSystems
                .after(StopTurnsOnExit)
                .after(RecordRedactSystems)
                .before(SessionCloseSystems),
        )
        .add_systems(Startup, startup_load)
        .add_systems(
            Update,
            (
                startup_load,
                ensure_prompt_section,
                release_devlog_starting,
                ApplyDeferred,
            )
                .chain()
                .before(rig_harness::run::RunStartSystems)
                .before(AgentLoop),
        )
        .add_systems(
            AgentPass,
            // Only removes `devlog` from subagent `ModelRequest.request.tools`,
            // which commutes with other `PrepareSystems::Edit` systems.
            hide_devlog_from_subagents
                .in_set(PrepareSystems::Edit)
                .ambiguous_with(PrepareSystems::Edit),
        )
        .add_systems(
            Last,
            (observe_effects, save_handoff, ApplyDeferred)
                .chain()
                .in_set(DevlogSaveSystems),
        );
    }

    fn finish(&self, app: &mut App) {
        let resolved = resolve_settings(app.world().resource::<DevlogSettings>(), &env_var);
        let activation = activation_state(&resolved, app.world().get_resource::<ExternalSession>());
        if activation == Activation::Disabled {
            return;
        }

        if activation == Activation::AwaitExternalIssue {
            use rig_harness::run::{AppRunExt, Starting};
            app.run_after_start();
            app.world_mut()
                .spawn((Name::new("devlog"), DevlogStarting, Starting));
        }

        let already = app
            .world()
            .get_resource::<DevlogRuntime>()
            .is_some_and(|r| r.tool_registered);
        if !already {
            tool::register_tool(app);
            if let Some(mut runtime) = app.world_mut().get_resource_mut::<DevlogRuntime>() {
                runtime.settings = resolved;
                runtime.tool_registered = true;
                runtime.active = true;
            }
        }
    }
}

/// Removes the main-agent-only `devlog` tool from subagent model requests before admission.
fn hide_devlog_from_subagents(
    mut calls: Query<(&ForAgent, &mut ModelRequest), Added<Admitted>>,
    agents: MainAgentQuery,
) {
    let main = main_agent(&agents);
    for (for_agent, mut call) in &mut calls {
        if main != Some(for_agent.0)
            && call
                .request
                .tools
                .iter()
                .any(|tool| tool.name.as_str() == tool::TOOL_NAME)
        {
            call.request_mut()
                .tools
                .retain(|tool| tool.name.as_str() != tool::TOOL_NAME);
        }
    }
}

pub(crate) fn sync_session_plan(world: &mut World, items: Vec<PlanItem>) {
    if let Some(mut plan) = world.get_resource_mut::<SessionPlan>() {
        if plan.0 != items {
            plan.0 = items;
        }
    } else {
        world.insert_resource(SessionPlan(items));
    }
}

pub(crate) fn resolve_settings(
    settings: &DevlogSettings,
    env: &dyn Fn(&str) -> Option<String>,
) -> DevlogSettings {
    let enabled = bool_env(ENABLED_ENV, env).or(settings.enabled);
    let repo = non_empty_opt(env(REPO_ENV))
        .map(PathBuf::from)
        .or_else(|| settings.repo.clone());
    let ref_name = non_empty_opt(env(REF_ENV))
        .or_else(|| settings.ref_name.as_deref().and_then(non_empty_trim));
    let ref_prefix = non_empty_opt(env(REF_PREFIX_ENV))
        .or_else(|| settings.ref_prefix.as_deref().and_then(non_empty_trim));
    let issue = non_empty_opt(env(ISSUE_ENV))
        .or_else(|| settings.issue.as_deref().and_then(non_empty_trim));
    let remote = match env(REMOTE_ENV) {
        Some(raw) => Some(raw.trim().to_owned()),
        None => settings.remote.as_deref().map(|s| s.trim().to_owned()),
    };

    DevlogSettings {
        enabled,
        repo,
        ref_name,
        ref_prefix,
        issue,
        remote,
    }
}

fn activation_state(settings: &DevlogSettings, external: Option<&ExternalSession>) -> Activation {
    if settings.enabled == Some(false) {
        return Activation::Disabled;
    }

    let has_ref = settings
        .ref_name
        .as_deref()
        .and_then(non_empty_trim)
        .is_some();
    let has_issue = resolve_issue(settings, external).is_some();
    if has_ref || has_issue {
        return Activation::Immediate;
    }

    if external.is_some() {
        return Activation::AwaitExternalIssue;
    }

    Activation::Disabled
}

fn startup_load(
    external: Option<Res<ExternalSession>>,
    processes: Option<Res<Processes>>,
    agents: MainAgentQuery,
    mut runtime: ResMut<DevlogRuntime>,
    mut commands: Commands,
) {
    if !runtime.active || runtime.loaded {
        return;
    }

    let prefix = runtime
        .settings
        .ref_prefix
        .as_deref()
        .and_then(non_empty_trim)
        .or_else(|| Some(DEFAULT_REF_PREFIX.to_owned()));
    let issue = resolve_issue(&runtime.settings, external.as_deref());
    let ref_name = runtime
        .settings
        .ref_name
        .as_deref()
        .and_then(non_empty_trim)
        .or_else(|| {
            issue
                .as_deref()
                .map(|key| ref_for_issue(prefix.as_deref(), key))
        });
    let Some(ref_name) = ref_name else {
        return;
    };

    let launcher = processes
        .as_deref()
        .map(Processes::launcher)
        .unwrap_or_default();
    let settings = runtime.settings.clone();
    load_store_and_attach(
        &launcher,
        &settings,
        &ref_name,
        issue,
        &agents,
        &mut runtime,
        &mut commands,
    );
}

fn ensure_prompt_section(
    agents: MainAgentQuery,
    mut runtime: ResMut<DevlogRuntime>,
    existing: Query<(), With<DevlogPromptSection>>,
    mut commands: Commands,
) {
    let has_content =
        runtime.state.has_history() || !matches!(runtime.restore_status, RestoreStatus::CleanNoWip);
    if !runtime.active || runtime.prompt_attached || !has_content {
        return;
    }
    if !existing.is_empty() {
        runtime.prompt_attached = true;
        return;
    }
    let Some(agent) = main_agent(&agents) else {
        return;
    };
    spawn_prompt_section(
        agent,
        &runtime.state,
        &runtime.restore_status,
        &mut commands,
    );
    runtime.prompt_attached = true;
}

fn release_devlog_starting(
    devlog_starting: Query<Entity, With<DevlogStarting>>,
    other_starting: Query<(), (With<rig_harness::run::Starting>, Without<DevlogStarting>)>,
    runtime: Option<Res<DevlogRuntime>>,
    external: Option<Res<ExternalSession>>,
    mut commands: Commands,
) {
    if devlog_starting.is_empty() {
        return;
    }
    let loaded_or_off = runtime.is_none_or(|rt| !rt.active || rt.loaded);
    let no_external = external.is_none();
    let stalled_without_issue = other_starting.is_empty()
        && external
            .as_deref()
            .and_then(|ext| ext.issue.as_deref())
            .is_none();
    if loaded_or_off || no_external || stalled_without_issue {
        for entity in &devlog_starting {
            commands.entity(entity).despawn();
        }
    }
}

fn load_store_and_attach(
    launcher: &Launcher,
    settings: &DevlogSettings,
    ref_name: &str,
    issue: Option<String>,
    agents: &MainAgentQuery,
    runtime: &mut DevlogRuntime,
    commands: &mut Commands,
) {
    let Some(repo_root) = resolve_repo_root(launcher, settings) else {
        handoff_failure(&format!("no git repository found for ref {ref_name}"), None);
        runtime.active = false;
        runtime.store = None;
        runtime.loaded = true;
        return;
    };

    let remote = effective_remote(settings);
    let mut store = GitStore::new(repo_root.clone(), ref_name.to_owned(), remote);

    let loaded = match store.load_from_ref(launcher) {
        Ok(value) => value,
        Err(err) => {
            handoff_failure(&format!("unable to load {ref_name}: {err}"), None);
            runtime.active = false;
            runtime.loaded = true;
            return;
        }
    };
    let state = loaded.as_ref().map(|loaded| &loaded.state);
    let resume_state = state.filter(|state| {
        store.observed.wip.is_some()
            || state
                .runs
                .last()
                .is_none_or(|run| run.outcome.should_capture_wip())
    });
    runtime.restore_status = match store.restore_checkout_if_clean(
        launcher,
        resume_state.and_then(|s| s.branch.as_deref()),
        resume_state.and_then(|s| s.head.as_deref()),
        store.observed.wip.as_deref(),
    ) {
        Ok(status) => status,
        Err(err) => {
            handoff_failure(&format!("unable to restore {ref_name}: {err}"), None);
            runtime.active = false;
            runtime.loaded = true;
            return;
        }
    };
    match loaded {
        Some(loaded) => {
            info!(
                "devlog: loaded {} prior run(s) from {}",
                loaded.state.runs.len(),
                ref_name
            );
            let in_flight_tasks = std::mem::take(&mut runtime.state.tasks);
            let in_flight_decisions = std::mem::take(&mut runtime.state.decisions);
            runtime.state = loaded.state;
            if !in_flight_tasks.is_empty() {
                runtime.state.tasks = in_flight_tasks;
            }
            for decision in in_flight_decisions {
                if !runtime.state.decisions.contains(&decision) {
                    runtime.state.decisions.push(decision);
                }
            }
            if runtime.state.issue.is_none() {
                runtime.state.issue = issue;
            }
            if !runtime.state.tasks.is_empty() {
                let items = runtime.state.to_plan_items();
                commands.queue(move |world: &mut World| {
                    sync_session_plan(world, items);
                });
            }
            if (runtime.state.has_history()
                || !matches!(runtime.restore_status, RestoreStatus::CleanNoWip))
                && let Some(agent) = main_agent(agents)
            {
                spawn_prompt_section(agent, &runtime.state, &runtime.restore_status, commands);
                runtime.prompt_attached = true;
            }
        }
        None => {
            if runtime.state.issue.is_none() {
                runtime.state.issue = issue;
            }
        }
    }

    runtime.repo_root = Some(repo_root);
    runtime.store = Some(store);
    runtime.loaded = true;
}

fn spawn_prompt_section(
    agent: Entity,
    state: &DevlogState,
    restore_status: &RestoreStatus,
    commands: &mut Commands,
) {
    let text = render_prompt_section(state, restore_status);
    commands.spawn((
        Name::new("prompt:devlog"),
        DevlogPromptSection,
        PromptSection::new(PromptSection::ORDER_PROJECT, PROMPT_TAG, text),
        SectionOf(agent),
    ));
}

fn observe_effects(
    mut recorded: MessageReader<EffectRecorded>,
    agents: MainAgentQuery,
    ids: Query<&AgentId>,
    secrets: Option<Res<Secrets>>,
    mut runtime: ResMut<DevlogRuntime>,
) {
    let main_id = main_agent(&agents)
        .and_then(|agent| ids.get(agent).ok())
        .map(|id| id.0.as_str());
    let repo_root = runtime.repo_root.clone();
    for EffectRecorded(record) in recorded.read() {
        if !runtime.active {
            continue;
        }
        let is_main = match (main_id, record.scope.as_deref()) {
            (Some(main), Some(scope)) => scope == main,
            (None, _) | (_, None) => true,
        };
        ingest_effect(
            record,
            is_main,
            repo_root.as_deref(),
            &mut runtime,
            secrets.as_deref(),
        );
    }
}

fn ingest_effect(
    record: &EffectRecord,
    is_main: bool,
    repo_root: Option<&Path>,
    runtime: &mut DevlogRuntime,
    secrets: Option<&Secrets>,
) {
    if let Ok(Answered::Completion(response)) = &record.outcome
        && record.purpose.as_deref() != Some("compaction")
    {
        if is_main {
            let text = response
                .choice
                .iter()
                .filter_map(|item| match item {
                    AssistantContent::Text(t) => Some(t.text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                runtime.last_assistant_reply = Some(trimmed.to_owned());
            }
        }
        return;
    }

    if let EffectKind::ToolCall { name, args } = &record.kind {
        let parsed_args: Value = serde_json::from_str(args).unwrap_or(Value::Null);
        let tool_succeeded = matches!(
            &record.outcome,
            Ok(Answered::ToolResult { result })
                if result.error().is_none() && result.refusal().is_none()
        );

        match name.as_str() {
            "read" | "read_file" => {
                if tool_succeeded
                    && let Some(path) = parsed_args.get("path").and_then(Value::as_str)
                {
                    let rel = normalize_repo_path(path, repo_root);
                    push_unique_bounded(&mut runtime.files_read, rel, MAX_FILES_PER_RUN);
                }
            }
            "edit" | "edit_file" | "write" | "write_file" | "delete" => {
                if !tool_succeeded {
                    return;
                }
                let mut recorded_any = false;
                if let Some(published) = &record.published
                    && let Ok(Some(FilesChanged(changes))) = published.get::<FilesChanged>()
                {
                    for change in changes {
                        let rel = normalize_repo_path(&change.path, repo_root);
                        push_unique_bounded(&mut runtime.files_modified, rel, MAX_FILES_PER_RUN);
                        recorded_any = true;
                    }
                }
                if !recorded_any && let Some(path) = parsed_args.get("path").and_then(Value::as_str)
                {
                    let rel = normalize_repo_path(path, repo_root);
                    push_unique_bounded(&mut runtime.files_modified, rel, MAX_FILES_PER_RUN);
                }
            }
            "shell" | "bash" => {
                let Some(command) = parsed_args.get("command").and_then(Value::as_str) else {
                    return;
                };
                let trimmed = command.trim();
                if trimmed.is_empty() {
                    return;
                }
                let exit_status = record
                    .published
                    .as_ref()
                    .and_then(|published| published.get::<ExitStatus>().ok().flatten());
                let (exit_code, cmd_succeeded) = match exit_status {
                    Some(ExitStatus::Exited(code)) => (Some(code), code == 0 && tool_succeeded),
                    Some(_) => (None, false),
                    None => (None, tool_succeeded),
                };
                let scrubbed = scrub_text(command, secrets);
                record_command(
                    &mut runtime.commands,
                    CommandRecord {
                        command: cap_command(&single_line_command(&scrubbed), MAX_COMMAND_LEN),
                        exit_code,
                        succeeded: cmd_succeeded,
                    },
                );
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn save_handoff(
    mut exits: MessageReader<AppExit>,
    waiting: Query<Entity, With<SessionInputWait>>,
    secrets: Option<Res<Secrets>>,
    reported: Option<Res<ReportedOutcome>>,
    external: Option<Res<ExternalSession>>,
    reason_res: Option<Res<ExitReason>>,
    processes: Option<Res<Processes>>,
    mut runtime: ResMut<DevlogRuntime>,
    mut commands: Commands,
) {
    let last_exit = exits.read().last().cloned();
    if !runtime.active || runtime.saved_on_exit {
        return;
    }
    let wait = waiting.iter().next();
    if !reported
        .as_ref()
        .is_some_and(|outcome| outcome.status == OutcomeKind::NeedsInput)
    {
        runtime.checkpoint = None;
    }
    let previous = runtime
        .checkpoint
        .as_ref()
        .filter(|checkpoint| wait.is_none_or(|wait| wait == checkpoint.wait));
    let exiting = last_exit.is_some();
    if previous.is_some_and(|checkpoint| checkpoint.saved)
        || (!exiting && (wait.is_none() || previous.is_some()))
    {
        return;
    }

    let Some(mut store) = runtime.store.clone() else {
        return;
    };
    runtime.saved_on_exit = exiting;
    runtime.checkpoint = wait.map(|wait| WaitCheckpoint { wait, saved: false });

    let launcher = processes
        .as_deref()
        .map(Processes::launcher)
        .unwrap_or_default();
    let exit_reason = reason_res
        .as_deref()
        .cloned()
        .or_else(|| last_exit.as_ref().map(ExitReason::of))
        .unwrap_or(ExitReason::Quit);
    let secrets = secrets.as_deref();
    let save_failure = |message: String| {
        if exiting {
            handoff_failure(&message, secrets);
        } else {
            warn!("devlog: {}", scrub_text(&message, secrets));
        }
    };

    let (outcome, summary, options) =
        resolve_run_outcome(reported.as_deref(), &exit_reason, &runtime);
    let snapshot = inspect_worktree(&launcher, &store.repo, store.remote.as_deref());

    let preserve_checkout = matches!(
        runtime.restore_status,
        RestoreStatus::SkippedDirty { .. }
            | RestoreStatus::SkippedCheckout { .. }
            | RestoreStatus::WipConflict { .. }
    );
    let mut wip_skipped_files = Vec::new();
    let mut run_wip = None;
    let wip = if preserve_checkout {
        if outcome.should_capture_wip() && store.checkout_is_dirty(&launcher).unwrap_or(true) {
            handoff_failure(
                &format!(
                    "prior checkout and WIP preserved for {}; unsaved edits remain in {}",
                    store.ref_name,
                    store.repo.display()
                ),
                secrets,
            );
        }
        store.observed.wip.clone()
    } else if outcome.should_capture_wip() {
        match store.save_wip_commit(&launcher, secrets) {
            Ok(Some(saved)) => {
                wip_skipped_files = saved.skipped_files;
                run_wip = Some(saved.commit.clone());
                Some(saved.commit)
            }
            Ok(None) => None,
            Err(err) => {
                save_failure(format!(
                    "unable to capture WIP for {}: {err}",
                    store.ref_name
                ));
                return;
            }
        }
    } else {
        None
    };

    if runtime.state.issue.is_none() {
        runtime.state.issue = external.as_ref().and_then(|ext| ext.issue.clone());
    }
    if !preserve_checkout {
        runtime.state.branch = snapshot.branch;
        runtime.state.head = snapshot.head;
    }

    let run_number = runtime.state.runs.last().map_or(1, |r| r.run + 1);
    let entry = RunEntry {
        run: run_number,
        timestamp: Utc::now().to_rfc3339(),
        session_id: external.as_ref().and_then(|ext| ext.session_id.clone()),
        session_url: external.as_ref().and_then(|ext| ext.url.clone()),
        outcome,
        summary,
        options,
        files_read: std::mem::take(&mut runtime.files_read),
        files_modified: std::mem::take(&mut runtime.files_modified),
        commands: std::mem::take(&mut runtime.commands),
        wip_commit: run_wip,
        wip_skipped_files,
    };
    runtime.state.runs.push(entry);
    runtime.state.scrub_secrets(secrets);

    let saved = store.checkpoint(&launcher, &runtime.state, wip.as_deref());
    let ref_name = store.ref_name.clone();
    runtime.store = Some(store);
    match saved {
        Ok(saved) => {
            if let Some(checkpoint) = runtime.checkpoint.as_mut() {
                checkpoint.saved = true;
            }
            runtime.current_run_summary = None;
            runtime.last_assistant_reply = None;
            if let Some(url) = saved.url {
                let redacted_url = scrub_text(&url, secrets);
                commands.spawn((
                    Name::new("session-link:devlog"),
                    SessionLink::new("Dev log", redacted_url),
                ));
            }
        }
        Err(err) => {
            if let Some(entry) = runtime.state.runs.pop() {
                runtime.files_read = entry.files_read;
                runtime.files_modified = entry.files_modified;
                runtime.commands = entry.commands;
            }
            save_failure(format!("could not publish {ref_name}: {err}"));
        }
    }
}

fn handoff_failure(message: &str, secrets: Option<&Secrets>) {
    let message = scrub_text(message, secrets);
    warn!("devlog: {message}");
    if let Some(marker) =
        std::env::var_os("RIG_DEVLOG_FAILURE_MARKER").filter(|path| !path.is_empty())
        && let Err(err) = std::fs::write(marker, format!("{message}\n"))
    {
        warn!("devlog: could not write handoff failure marker: {err}");
    }
}

fn resolve_run_outcome(
    reported: Option<&ReportedOutcome>,
    exit_reason: &ExitReason,
    runtime: &DevlogRuntime,
) -> (RunOutcome, String, Vec<String>) {
    if let Some(reported) = reported {
        let summary = match (
            reported.summary.trim().is_empty(),
            runtime.current_run_summary.as_deref().map(str::trim),
        ) {
            (false, Some(note)) if !note.is_empty() && !reported.summary.contains(note) => {
                format!("{}\n\n{note}", reported.summary.trim())
            }
            (false, _) => reported.summary.trim().to_owned(),
            (true, Some(note)) if !note.is_empty() => note.to_owned(),
            (true, _) => fallback_summary(runtime, RunOutcome::from(reported.status)),
        };
        let options = if reported.status == OutcomeKind::NeedsInput {
            reported.options.clone()
        } else {
            Vec::new()
        };
        return (reported.status.into(), summary, options);
    }

    let outcome = match exit_reason {
        ExitReason::Quit => RunOutcome::Done,
        ExitReason::Failed(_) | ExitReason::Refused(_) => RunOutcome::Failed,
        ExitReason::Signal | ExitReason::Reload | ExitReason::Switch(_) => RunOutcome::Stopped,
    };
    let summary = runtime
        .current_run_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| runtime.last_assistant_reply.clone())
        .unwrap_or_else(|| fallback_summary(runtime, outcome));

    (outcome, summary, Vec::new())
}

fn fallback_summary(runtime: &DevlogRuntime, outcome: RunOutcome) -> String {
    let completed = runtime
        .state
        .tasks
        .iter()
        .filter(|task| task.status == model::TaskStatus::Completed)
        .count();
    let total = runtime.state.tasks.len();
    let modified = runtime.files_modified.len();
    if total > 0 {
        format!(
            "Run ended with outcome `{}` ({completed}/{total} tasks completed, {modified} file(s) modified).",
            outcome.label()
        )
    } else {
        format!(
            "Run ended with outcome `{}` ({modified} file(s) modified).",
            outcome.label()
        )
    }
}

fn resolve_issue(settings: &DevlogSettings, external: Option<&ExternalSession>) -> Option<String> {
    settings
        .issue
        .as_deref()
        .and_then(non_empty_trim)
        .or_else(|| external.and_then(|ext| ext.issue.as_deref().and_then(non_empty_trim)))
}

fn resolve_repo_root(launcher: &Launcher, settings: &DevlogSettings) -> Option<PathBuf> {
    if let Some(repo) = &settings.repo {
        return discover_repo_root(launcher, repo);
    }
    let cwd = std::env::current_dir().ok()?;
    discover_repo_root(launcher, &cwd)
}

fn effective_remote(settings: &DevlogSettings) -> Option<String> {
    match &settings.remote {
        Some(raw) => non_empty_trim(raw),
        None => Some(DEFAULT_REMOTE.to_owned()),
    }
}

fn normalize_repo_path(path: &str, repo_root: Option<&Path>) -> String {
    let trimmed = path.trim();
    if let Some(root) = repo_root
        && let Ok(rel) = Path::new(trimmed).strip_prefix(root)
    {
        return rel.to_string_lossy().into_owned();
    }
    trimmed.to_owned()
}

fn push_unique_bounded(target: &mut Vec<String>, item: String, max: usize) {
    if item.is_empty() || target.len() >= max || target.iter().any(|existing| existing == &item) {
        return;
    }
    target.push(item);
}

fn record_command(commands: &mut Vec<CommandRecord>, entry: CommandRecord) {
    if commands.len() < MAX_COMMANDS_PER_RUN {
        commands.push(entry);
        return;
    }
    if let Some(idx) = commands.iter().position(|existing| existing.succeeded) {
        commands.remove(idx);
        commands.push(entry);
    }
}

fn single_line_command(cmd: &str) -> String {
    cmd.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn cap_command(cmd: &str, max_bytes: usize) -> String {
    if cmd.len() <= max_bytes {
        return cmd.to_owned();
    }
    let mut end = max_bytes.saturating_sub(3);
    while end > 0 && !cmd.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = cmd.get(..end).unwrap_or_default().trim_end();
    format!("{prefix}...")
}

fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn bool_env(name: &str, env: &dyn Fn(&str) -> Option<String>) -> Option<bool> {
    let val = env(name)?;
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" => Some(false),
        "1" | "true" | "yes" | "on" => Some(true),
        _ => None,
    }
}

fn non_empty_opt(raw: Option<String>) -> Option<String> {
    raw.and_then(|s| non_empty_trim(&s))
}

fn non_empty_trim(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}
