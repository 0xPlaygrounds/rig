use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rig_basics::external_session::{
    ExternalSession, OutcomeKind, PlanStatus, ReportedOutcome, SessionCloseSystems,
    SessionInputWait, SessionLink, SessionPlan,
};
use rig_core::completion::{CompletionRequest, CompletionResponse, ToolDefinition, Usage};
use rig_core::effect::{Answered, EffectId, EffectKind, EffectRecord};
use rig_core::message::{AssistantContent, Origin, ToolCall, ToolFunction, ToolName};
use rig_core::tool::{
    ExitStatus, FileChange, FilesChanged, ToolContext, ToolOutput, ToolResult, args_schema,
};
use rig_harness::host::exit::ExitReason;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::AgentPlugin;
use rig_harness::rig_ecs::spawn::spawn_root;
use rig_harness::rig_ecs::stage::{
    Admitted, AgentPass, ForAgent, Outcome, PrepareSystems, Settled,
};
use rig_tools::process::{Launcher, Process, Spawn};
use serde_json::{Value, json};

use crate::git::{GitStore, RestoreStatus, parse_github_slug, ref_for_issue, wip_ref_for};
use crate::model::{DevlogState, RunOutcome, TaskSpec, TaskStatus};
use crate::tool::DevlogToolArgs;
use crate::{
    DevlogPlugin, DevlogRuntime, DevlogSettings, ENABLED_ENV, ISSUE_ENV, PROMPT_TAG, REF_ENV,
    REF_PREFIX_ENV, REMOTE_ENV, REPO_ENV, resolve_settings,
};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempRepoDir(PathBuf);

impl TempRepoDir {
    fn new(label: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rig-devlog-test-{label}-{}-{id}",
            std::process::id()
        ));
        let created = fs::create_dir_all(&dir);
        assert!(created.is_ok(), "create temp test dir: {created:?}");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRepoDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_git_raw(dir: &Path, args: &[&str]) -> Result<std::process::Output, std::io::Error> {
    let mut cmd = Launcher::default().command("git");
    cmd.arg("-C")
        .arg(dir)
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_AUTHOR_NAME", "Test User")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "Test User")
        .env("GIT_COMMITTER_EMAIL", "test@example.com");
    Process::start(cmd, Spawn::default())?.output(None)
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = run_git_raw(dir, args);
    assert!(out.is_ok(), "run git {}: {out:?}", args.join(" "));
    let Ok(out) = out else {
        return String::new();
    };
    assert!(
        out.status.success(),
        "git {} failed in {}: {}",
        args.join(" "),
        dir.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn write_file(path: &Path, content: impl AsRef<[u8]>) {
    if let Some(parent) = path.parent() {
        let created = fs::create_dir_all(parent);
        assert!(created.is_ok(), "create parent dir: {created:?}");
    }
    let res = fs::write(path, content);
    assert!(res.is_ok(), "write {}: {res:?}", path.display());
}

fn read_file(path: &Path) -> String {
    let res = fs::read_to_string(path);
    assert!(res.is_ok(), "read {}: {res:?}", path.display());
    res.unwrap_or_default()
}

fn read_bytes(path: &Path) -> Vec<u8> {
    let res = fs::read(path);
    assert!(res.is_ok(), "read {}: {res:?}", path.display());
    res.unwrap_or_default()
}

fn setup_remote_and_clone(
    root: &Path,
    remote_name: &str,
    default_branch: &str,
    clone_name: &str,
) -> (PathBuf, PathBuf, String) {
    let bare = root.join(format!("{remote_name}.git"));
    if !bare.exists() {
        let created = fs::create_dir_all(&bare);
        assert!(created.is_ok(), "create bare dir: {created:?}");
        git(
            &bare,
            &[
                "init",
                "--bare",
                &format!("--initial-branch={default_branch}"),
            ],
        );
    }

    let work = root.join(clone_name);
    let bare_str = bare.to_string_lossy().into_owned();
    let work_str = work.to_string_lossy().into_owned();
    git(
        root,
        &[
            "clone",
            "--quiet",
            "--origin",
            remote_name,
            &bare_str,
            &work_str,
        ],
    );
    git(&work, &["config", "user.name", "Test User"]);
    git(&work, &["config", "user.email", "test@example.com"]);

    let head_ref = format!("refs/heads/{default_branch}");
    let has_default = run_git_raw(&bare, &["rev-parse", "--verify", "--quiet", &head_ref])
        .is_ok_and(|out| out.status.success());
    if !has_default {
        git(&work, &["switch", "--orphan", default_branch]);
        write_file(&work.join("README.md"), "# repo\n");
        git(&work, &["add", "README.md"]);
        git(&work, &["commit", "-m", "chore: initial commit"]);
        git(&work, &["push", "-u", remote_name, default_branch]);
    } else {
        git(&work, &["switch", default_branch]);
    }

    let _ = run_git_raw(
        &work,
        &[
            "symbolic-ref",
            &format!("refs/remotes/{remote_name}/HEAD"),
            &format!("refs/remotes/{remote_name}/{default_branch}"),
        ],
    );

    let sha = git(&bare, &["rev-parse", &head_ref]).trim().to_owned();
    (bare, work, sha)
}

fn setup_origin_and_clone(root: &Path, clone_name: &str) -> (PathBuf, PathBuf, String) {
    setup_remote_and_clone(root, "origin", "main", clone_name)
}

fn build_app(settings: DevlogSettings, secrets: Option<Secrets>) -> (App, Entity) {
    let mut app = App::new();
    app.add_plugins((
        AgentPlugin,
        CurrentAgentPlugin,
        rig_harness::host::exit::ExitPlugin,
    ));
    if let Some(secrets) = secrets {
        app.insert_resource(secrets);
    }
    app.add_plugins(DevlogPlugin::with_settings(settings));
    app.finish();
    app.update();
    let world = app.world_mut();
    let existing = world
        .query_filtered::<Entity, With<rig_harness::rig_ecs::agent::Agent>>()
        .iter(world)
        .next();
    let agent = existing.unwrap_or_else(|| spawn_root(world, AgentId("main".to_owned())).id());
    app.update();
    (app, agent)
}

fn call_devlog_tool(app: &mut App, agent: Entity, call_id: &str, args: Value) -> ToolResult {
    let tool_name = ToolName::new("devlog");
    assert!(tool_name.is_ok(), "valid tool name");
    let Ok(tool_name) = tool_name else {
        return ToolResult::success(ToolOutput::text(""));
    };
    let call = ToolCall::from_wire(call_id, ToolFunction::new(tool_name, args));
    let call_entity = app
        .world_mut()
        .spawn((ToolRequest { call }, ForAgent(agent)))
        .id();
    let mut settled = None;
    for _ in 0..4 {
        app.update();
        if let Some(outcome) = app.world().get::<Outcome>(call_entity)
            && app.world().get::<Settled>(call_entity).is_some()
        {
            assert!(
                matches!(&outcome.0, Ok(Answered::ToolResult { .. })),
                "unexpected devlog outcome: {:?}",
                outcome.0
            );
            if let Ok(Answered::ToolResult { result }) = &outcome.0 {
                settled = Some(result.clone());
                break;
            }
        }
    }
    assert!(settled.is_some(), "devlog tool call did not settle");
    settled.unwrap_or_else(|| ToolResult::success(ToolOutput::text("")))
}

fn tool_effect(id: u64, name: &str, args: Value, published: Option<ToolContext>) -> EffectRecord {
    let mut record = EffectRecord::new(
        EffectId::from_raw(id),
        name.into(),
        EffectKind::ToolCall {
            name: name.to_owned(),
            args: args.to_string(),
        },
        Ok(Answered::ToolResult {
            result: ToolResult::success(ToolOutput::text("ok")),
        }),
    );
    record.published = published.map(ToolContext::into_result_context);
    record
}

fn shell_effect(id: u64, cmd: &str, code: i32) -> EffectRecord {
    let mut ctx = ToolContext::default();
    let _ = ctx.insert_result(ExitStatus::Exited(code));
    let mut record = EffectRecord::new(
        EffectId::from_raw(id),
        "shell".into(),
        EffectKind::ToolCall {
            name: "shell".to_owned(),
            args: json!({ "command": cmd }).to_string(),
        },
        Ok(Answered::ToolResult {
            result: ToolResult::success(ToolOutput::text("done")),
        }),
    );
    record.published = Some(ctx.into_result_context());
    record
}

#[derive(Resource, Default)]
struct CloseObservation {
    links_seen_during_close: Vec<(String, String)>,
}

fn observe_links_in_close(links: Query<&SessionLink>, mut observed: ResMut<CloseObservation>) {
    observed.links_seen_during_close = links
        .iter()
        .map(|link| (link.label.clone(), link.url.clone()))
        .collect();
}

#[test]
fn devlog_tool_schema_has_object_root() {
    let schema = args_schema::<DevlogToolArgs>();
    let serialized = serde_json::to_value(schema);
    assert!(serialized.is_ok(), "serialize schema: {serialized:?}");
    let Ok(value) = serialized else {
        return;
    };
    assert_eq!(value.get("type").and_then(Value::as_str), Some("object"));
    assert!(value.get("oneOf").is_none());
    assert!(value.get("anyOf").is_none());
}

#[test]
fn ref_helpers_and_github_slug_parsing() {
    assert_eq!(ref_for_issue(None, "ENG-123"), "refs/rig/devlog/ENG-123");
    assert_eq!(
        ref_for_issue(Some("  refs/custom/ "), "ENG 123"),
        "refs/custom/ENG-123"
    );
    assert_eq!(
        wip_ref_for("refs/rig/devlog/ENG-123"),
        "refs/rig/devlog-wip/ENG-123"
    );
    assert_eq!(wip_ref_for("refs/custom/devlog/"), "refs/custom-wip/devlog");
    assert_eq!(wip_ref_for("standalone"), "standalone-wip");
    assert_eq!(
        parse_github_slug("https://github.com/0xPlaygrounds/rig.git"),
        Some("0xPlaygrounds/rig".to_owned())
    );
    assert_eq!(
        parse_github_slug("git@github.com:0xPlaygrounds/rig.git"),
        Some("0xPlaygrounds/rig".to_owned())
    );
    assert_eq!(parse_github_slug("/tmp/bare.git"), None);
}

#[test]
fn env_overrides_toml_devlog_settings() {
    let toml_settings = DevlogSettings {
        enabled: Some(true),
        repo: Some(PathBuf::from("/toml/repo")),
        ref_name: Some("refs/toml/ref".to_owned()),
        ref_prefix: Some("refs/toml/prefix".to_owned()),
        issue: Some("TOML-1".to_owned()),
        remote: Some("origin".to_owned()),
    };
    let overrides = HashMap::from([
        (ENABLED_ENV, "false".to_owned()),
        (REPO_ENV, "/env/repo".to_owned()),
        (REF_ENV, "refs/env/ref".to_owned()),
        (REF_PREFIX_ENV, "refs/env/prefix".to_owned()),
        (ISSUE_ENV, "ENV-9".to_owned()),
        (REMOTE_ENV, "upstream".to_owned()),
    ]);
    let resolved = resolve_settings(&toml_settings, &|key| overrides.get(key).cloned());
    assert_eq!(resolved.enabled, Some(false));
    assert_eq!(resolved.repo, Some(PathBuf::from("/env/repo")));
    assert_eq!(resolved.ref_name.as_deref(), Some("refs/env/ref"));
    assert_eq!(resolved.ref_prefix.as_deref(), Some("refs/env/prefix"));
    assert_eq!(resolved.issue.as_deref(), Some("ENV-9"));
    assert_eq!(resolved.remote.as_deref(), Some("upstream"));

    let disable_remote = HashMap::from([(REMOTE_ENV, "   ".to_owned())]);
    let resolved_no_remote =
        resolve_settings(&toml_settings, &|key| disable_remote.get(key).cloned());
    assert_eq!(resolved_no_remote.remote.as_deref(), Some(""));
    assert_eq!(
        crate::effective_remote(&resolved_no_remote),
        None,
        "blank RIG_DEVLOG_REMOTE must disable remote sync"
    );
}

#[test]
fn settings_toml_populates_devlog_settings_and_custom_ref_prefix() {
    let root = TempRepoDir::new("settings");
    let (bare, clone, _) = setup_origin_and_clone(root.path(), "work");

    let mut app = App::new();
    app.add_plugins((
        AgentPlugin,
        CurrentAgentPlugin,
        rig_harness::host::exit::ExitPlugin,
    ))
    .insert_resource(Settings::from_toml(&format!(
        "[devlog]\nenabled = true\nrepo = {:?}\nissue = \"ENG-77\"\nref_prefix = \"refs/custom/devlog\"\n",
        clone
    )))
    .add_plugins(DevlogPlugin::new());
    app.finish();
    app.update();
    let world = app.world_mut();
    let _agent = spawn_root(world, AgentId("main".to_owned())).id();
    app.update();

    assert!(app.world().resource::<DevlogRuntime>().persistence.active());
    app.world_mut().write_message(AppExit::Success);
    app.update();

    let mut store = GitStore::new(bare, "refs/custom/devlog/ENG-77".to_owned(), None);
    let loaded = store.load_from_ref(&Launcher::default());
    assert!(
        matches!(&loaded, Ok(Some(_))),
        "expected custom ref devlog commit: {loaded:?}"
    );
    let Ok(Some(loaded)) = loaded else {
        return;
    };
    assert_eq!(loaded.state.issue.as_deref(), Some("ENG-77"));
}

#[test]
fn stays_inert_without_issue_ref_or_session_target() {
    let root = TempRepoDir::new("inert");
    let (_, clone, _) = setup_origin_and_clone(root.path(), "work");
    let settings = DevlogSettings {
        repo: Some(clone),
        ..Default::default()
    };
    let (mut app, _) = build_app(settings, None);
    assert!(!app.world().resource::<DevlogRuntime>().persistence.active());
    assert!(
        app.world_mut()
            .query::<&ToolDef>()
            .iter(app.world())
            .next()
            .is_none()
    );
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert!(!app.world().contains_resource::<SessionPlan>());
}

#[test]
fn standalone_exit_reasons_map_quit_to_done_failed_to_failed_and_signal_to_stopped() {
    let root = TempRepoDir::new("standalone-outcomes");
    let (bare, clone, _) = setup_origin_and_clone(root.path(), "work");
    let ref_name = ref_for_issue(None, "ENG-STANDALONE");

    let run_with_reason = |reason: Option<ExitReason>, exit: AppExit| {
        let (mut app, _) = build_app(
            DevlogSettings {
                enabled: Some(true),
                repo: Some(clone.clone()),
                ref_name: Some(ref_name.clone()),
                issue: Some("ENG-STANDALONE".into()),
                remote: Some("origin".into()),
                ..Default::default()
            },
            None,
        );
        if let Some(reason) = reason {
            app.insert_resource(reason);
        }
        app.world_mut().write_message(exit);
        app.update();
    };

    run_with_reason(Some(ExitReason::Quit), AppExit::Success);
    run_with_reason(Some(ExitReason::Signal), AppExit::from_code(130));
    run_with_reason(
        Some(ExitReason::Refused("bad input".into())),
        AppExit::from_code(2),
    );
    run_with_reason(None, AppExit::Success);

    let loaded = GitStore::new(bare, ref_name, None).load_from_ref(&Launcher::default());
    let Ok(Some(loaded)) = loaded else {
        assert!(
            matches!(loaded, Ok(Some(_))),
            "expected loaded runs: {loaded:?}"
        );
        return;
    };
    let outcomes: Vec<RunOutcome> = loaded.state.runs.iter().map(|r| r.outcome).collect();
    assert_eq!(
        outcomes,
        vec![
            RunOutcome::Done,
            RunOutcome::Stopped,
            RunOutcome::Failed,
            RunOutcome::Done,
        ]
    );
}

#[test]
fn corrupt_state_json_fails_closed_without_overwriting_ref_on_exit() {
    let root = TempRepoDir::new("corrupt-state");
    let (bare, clone, _) = setup_origin_and_clone(root.path(), "work");
    let ref_name = ref_for_issue(None, "ENG-CORRUPT");

    let blob = git(&clone, &["hash-object", "-w", "--stdin"]);
    let _ = blob;
    let corrupt_json = b"{not valid json";
    let mut hash_cmd = Launcher::default().command("git");
    hash_cmd
        .arg("-C")
        .arg(&bare)
        .args(["hash-object", "-w", "--stdin"]);
    let blob_out = Process::start(
        hash_cmd,
        Spawn {
            stdin: Some(corrupt_json.to_vec()),
            ..Spawn::default()
        },
    )
    .and_then(|p| p.output(None));
    let Ok(blob_out) = blob_out else {
        assert!(blob_out.is_ok(), "hash corrupt blob");
        return;
    };
    let blob_sha = String::from_utf8_lossy(&blob_out.stdout).trim().to_owned();
    let tree_entry = format!("100644 blob {blob_sha}\tstate.json\n");
    let mut mktree_cmd = Launcher::default().command("git");
    mktree_cmd.arg("-C").arg(&bare).arg("mktree");
    let tree_out = Process::start(
        mktree_cmd,
        Spawn {
            stdin: Some(tree_entry.into_bytes()),
            ..Spawn::default()
        },
    )
    .and_then(|p| p.output(None));
    let Ok(tree_out) = tree_out else {
        assert!(tree_out.is_ok(), "mktree corrupt state");
        return;
    };
    let tree_sha = String::from_utf8_lossy(&tree_out.stdout).trim().to_owned();
    let bad_commit = git(&bare, &["commit-tree", &tree_sha, "-m", "corrupt seed"])
        .trim()
        .to_owned();
    git(&bare, &["update-ref", &ref_name, &bad_commit]);

    let (mut app, agent) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone),
            ref_name: Some(ref_name.clone()),
            issue: Some("ENG-CORRUPT".into()),
            remote: Some("origin".into()),
            ..Default::default()
        },
        None,
    );

    assert!(
        !app.world().resource::<DevlogRuntime>().persistence.active(),
        "corrupt remote ref must fail closed and deactivate devlog"
    );
    assert!(
        app.world()
            .resource::<DevlogRuntime>()
            .persistence
            .store()
            .is_none()
    );

    let result = call_devlog_tool(
        &mut app,
        agent,
        "inactive-devlog",
        json!({"action": "add_decision", "decision": "Keep the existing plan."}),
    );
    assert!(result.refusal().is_some());
    assert!(
        app.world()
            .resource::<DevlogRuntime>()
            .state
            .decisions
            .is_empty()
    );

    app.world_mut().write_message(AppExit::Success);
    app.update();

    assert_eq!(
        git(&bare, &["rev-parse", &ref_name]).trim(),
        bad_commit,
        "fail-closed run must not overwrite existing ref on exit"
    );
}

#[test]
fn multi_run_pause_and_resume_restores_branch_wip_commit_plan_and_devlog_link() {
    let root = TempRepoDir::new("multi-run");
    let (bare, clone1, main_sha) = setup_origin_and_clone(root.path(), "run1");
    let bare_str = bare.to_string_lossy().into_owned();
    git(&clone1, &["switch", "-c", "eng-3262-test"]);
    write_file(&clone1.join("src_a.rs"), "pub fn a() -> i32 { 1 }\n");
    write_file(&clone1.join("obsolete.txt"), "to be deleted in wip\n");
    git(&clone1, &["add", "src_a.rs", "obsolete.txt"]);
    git(&clone1, &["commit", "-m", "feat: add a"]);
    git(&clone1, &["push", "-u", "origin", "eng-3262-test"]);

    // Point `origin` URL at GitHub while locally mapping it back to `bare` so `blob_url` resolves
    // deterministically without network access.
    git(
        &clone1,
        &[
            "remote",
            "set-url",
            "origin",
            "https://github.com/0xPlaygrounds/rig.git",
        ],
    );
    git(
        &clone1,
        &[
            "config",
            &format!("url.{bare_str}/.insteadOf"),
            "https://github.com/0xPlaygrounds/rig.git",
        ],
    );

    let ref_name = ref_for_issue(None, "ENG-3262");
    let wip_ref = wip_ref_for(&ref_name);

    // Run 1: sets plan, adds decision, records arbitrary shell command, leaves dirty modified,
    // untracked text, untracked binary, and deleted tracked files, then pauses with NeedsInput.
    let settings1 = DevlogSettings {
        enabled: Some(true),
        repo: Some(clone1.clone()),
        ref_name: Some(ref_name.clone()),
        ref_prefix: None,
        issue: Some("ENG-3262".to_owned()),
        remote: Some("origin".to_owned()),
    };
    let (mut app1, agent1) = build_app(settings1, None);
    app1.init_resource::<CloseObservation>()
        .add_systems(Last, observe_links_in_close.in_set(SessionCloseSystems));

    let set_plan = call_devlog_tool(
        &mut app1,
        agent1,
        "c1",
        json!({
            "action": "set_plan",
            "tasks": [
                { "id": "T1", "title": "Inspect failure", "status": "completed" },
                { "id": "T2", "title": "Implement fix", "status": "in_progress", "notes": "Needs DB choice" },
            ]
        }),
    );
    assert!(set_plan.error().is_none(), "{set_plan:?}");

    let add_task = call_devlog_tool(
        &mut app1,
        agent1,
        "c1b",
        json!({
            "action": "add_task",
            "id": "T3",
            "title": "Add regression test",
            "status": "pending",
        }),
    );
    assert!(add_task.error().is_none(), "{add_task:?}");

    let add_dec = call_devlog_tool(
        &mut app1,
        agent1,
        "c2",
        json!({
            "action": "add_decision",
            "decision": "Keep validation in handler."
        }),
    );
    assert!(add_dec.error().is_none());

    // Stage an unrelated marker edit in caller's index to confirm save_wip_commit uses a temp
    // index and does not clobber the real index.
    write_file(&clone1.join("src_a.rs"), "pub fn a() -> i32 { 2 }\n");
    write_file(&clone1.join("wip_helper.rs"), "pub fn helper() {}\n");
    write_file(&clone1.join("assets/logo.bin"), b"\x00\x01\x02binary-wip");
    let removed = fs::remove_file(clone1.join("obsolete.txt"));
    assert!(removed.is_ok(), "remove tracked file: {removed:?}");

    let mut changed_ctx = ToolContext::default();
    let _ = changed_ctx.insert_result(FilesChanged(vec![FileChange::modified(
        clone1.join("src_a.rs").to_string_lossy().as_ref(),
        1,
        0,
    )]));
    app1.world_mut().write_message(EffectRecorded(tool_effect(
        1,
        "edit",
        json!({ "path": clone1.join("src_a.rs") }),
        Some(changed_ctx),
    )));
    // Non-hardcoded shell command must also be recorded now (`echo ...` not just cargo/git).
    app1.world_mut()
        .write_message(EffectRecorded(shell_effect(2, "make verify-api", 2)));

    app1.insert_resource(ExternalSession {
        provider: "custom-tracker".to_owned(),
        session_id: Some("sess-1".to_owned()),
        url: Some("https://tracker.example/sessions/sess-1".to_owned()),
        issue: Some("ENG-3262".to_owned()),
    });
    app1.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: "Should empty keys return 400 or 422?".to_owned(),
        options: vec!["400 Bad Request".to_owned(), "422 Unprocessable".to_owned()],
    });
    app1.world_mut().write_message(AppExit::Success);
    app1.update();

    let links1 = &app1
        .world()
        .resource::<CloseObservation>()
        .links_seen_during_close;
    assert_eq!(links1.len(), 1);
    assert_eq!(links1.first().map(|l| l.0.as_str()), Some("Dev log"));
    assert!(links1.first().is_some_and(|l| {
        l.1.starts_with("https://github.com/0xPlaygrounds/rig/blob/")
    }));
    assert!(
        run_git_raw(&bare, &["show-ref", "--verify", "--quiet", &wip_ref])
            .is_ok_and(|out| out.status.success()),
        "WIP ref must be pushed on NeedsInput pause"
    );

    // Run 2: starts in a fresh detached clone on origin/main.
    let (_, clone2, _) = setup_origin_and_clone(root.path(), "run2");
    git(&clone2, &["switch", "--detach", &main_sha]);

    let settings2 = DevlogSettings {
        enabled: Some(true),
        repo: Some(clone2.clone()),
        ref_name: Some(ref_name.clone()),
        ref_prefix: None,
        issue: Some("ENG-3262".to_owned()),
        remote: Some("origin".to_owned()),
    };
    let (mut app2, agent2) = build_app(settings2, None);

    assert_eq!(
        git(&clone2, &["symbolic-ref", "--short", "HEAD"]).trim(),
        "eng-3262-test"
    );
    assert_eq!(
        read_file(&clone2.join("src_a.rs")),
        "pub fn a() -> i32 { 2 }\n"
    );
    assert_eq!(
        read_file(&clone2.join("wip_helper.rs")),
        "pub fn helper() {}\n"
    );
    assert_eq!(
        read_bytes(&clone2.join("assets/logo.bin")),
        b"\x00\x01\x02binary-wip"
    );
    assert!(
        !clone2.join("obsolete.txt").exists(),
        "deleted tracked file from WIP commit must stay deleted after restore"
    );
    assert!(
        git(&clone2, &["diff", "--cached", "--name-only"])
            .trim()
            .is_empty(),
        "restored WIP changes must sit unstaged in the working tree"
    );

    let plan2 = app2.world().resource::<SessionPlan>();
    assert_eq!(plan2.0.len(), 3);
    assert_eq!(
        plan2.0.first().map(|p| p.status),
        Some(PlanStatus::Completed)
    );
    assert_eq!(
        plan2.0.get(1).map(|p| p.status),
        Some(PlanStatus::InProgress)
    );

    let sections: Vec<String> = app2
        .world_mut()
        .query::<(&PromptSection, &SectionOf)>()
        .iter(app2.world())
        .filter(|(s, owner)| s.tag == PROMPT_TAG && owner.0 == agent2)
        .map(|(s, _)| s.text.clone())
        .collect();
    assert_eq!(sections.len(), 1);
    let section_text = sections.first().map(String::as_str).unwrap_or_default();
    assert!(section_text.contains("Should empty keys return 400 or 422?"));
    assert!(section_text.contains("Keep validation in handler."));
    assert!(section_text.contains("make verify-api"));

    let upd = call_devlog_tool(
        &mut app2,
        agent2,
        "c3",
        json!({ "action": "update_task", "id": "T2", "status": "completed" }),
    );
    assert!(upd.error().is_none());
    let upd3 = call_devlog_tool(
        &mut app2,
        agent2,
        "c4",
        json!({ "action": "update_task", "id": "T3", "status": "completed" }),
    );
    assert!(upd3.error().is_none());

    git(&clone2, &["add", "-A"]);
    git(&clone2, &["commit", "-m", "feat: finish fix"]);
    app2.insert_resource(ReportedOutcome {
        status: OutcomeKind::Done,
        summary: "Opened draft PR #999.".to_owned(),
        options: Vec::new(),
    });
    app2.world_mut().write_message(AppExit::Success);
    app2.update();

    assert!(
        !run_git_raw(&bare, &["show-ref", "--verify", "--quiet", &wip_ref])
            .is_ok_and(|out| out.status.success()),
        "Done outcome must remove remote WIP ref"
    );
    assert!(
        !run_git_raw(&clone2, &["show-ref", "--verify", "--quiet", &wip_ref])
            .is_ok_and(|out| out.status.success()),
        "Done outcome must remove local WIP ref"
    );

    let mut store_check = GitStore::new(bare, ref_name, None);
    let final_loaded = store_check.load_from_ref(&Launcher::default());
    let Ok(Some(final_loaded)) = final_loaded else {
        assert!(
            matches!(&final_loaded, Ok(Some(_))),
            "expected devlog present: {final_loaded:?}"
        );
        return;
    };
    assert_eq!(final_loaded.state.runs.len(), 2);
    assert_eq!(
        final_loaded.state.tasks.get(1).map(|t| t.status),
        Some(TaskStatus::Completed)
    );
    assert!(
        final_loaded
            .state
            .runs
            .first()
            .and_then(|r| r.wip_commit.as_ref())
            .is_some()
    );
    assert!(
        final_loaded
            .state
            .runs
            .get(1)
            .and_then(|r| r.wip_commit.as_ref())
            .is_none()
    );
}

#[test]
fn wip_commit_cherry_picks_cleanly_onto_moved_head() {
    let root = TempRepoDir::new("moved-head");
    let (_, clone1, _) = setup_origin_and_clone(root.path(), "run1");
    write_file(&clone1.join("file_a.rs"), "pub fn a() -> i32 { 1 }\n");
    write_file(&clone1.join("file_b.rs"), "pub fn b() -> i32 { 1 }\n");
    git(&clone1, &["add", "file_a.rs", "file_b.rs"]);
    git(&clone1, &["commit", "-m", "feat: add a and b"]);
    git(&clone1, &["push", "origin", "main"]);

    let ref_name = ref_for_issue(None, "ENG-MOVED");
    write_file(&clone1.join("file_a.rs"), "pub fn a() -> i32 { 99 }\n");
    let (mut app1, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone1),
            ref_name: Some(ref_name.clone()),
            issue: Some("ENG-MOVED".into()),
            remote: Some("origin".into()),
            ..Default::default()
        },
        None,
    );
    app1.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: "Paused on file_a.".into(),
        options: Vec::new(),
    });
    app1.world_mut().write_message(AppExit::Success);
    app1.update();

    let (_, mover, _) = setup_origin_and_clone(root.path(), "mover");
    write_file(&mover.join("file_b.rs"), "pub fn b() -> i32 { 42 }\n");
    git(&mover, &["add", "file_b.rs"]);
    git(&mover, &["commit", "-m", "feat: update b upstream"]);
    git(&mover, &["push", "origin", "main"]);

    let (_, clone2, _) = setup_origin_and_clone(root.path(), "run2");
    let (app2, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone2.clone()),
            ref_name: Some(ref_name),
            issue: Some("ENG-MOVED".into()),
            remote: Some("origin".into()),
            ..Default::default()
        },
        None,
    );

    assert!(matches!(
        app2.world().resource::<DevlogRuntime>().restore_status,
        RestoreStatus::Restored { .. }
    ));
    assert_eq!(
        read_file(&clone2.join("file_a.rs")),
        "pub fn a() -> i32 { 99 }\n"
    );
    assert_eq!(
        read_file(&clone2.join("file_b.rs")),
        "pub fn b() -> i32 { 42 }\n"
    );
}

#[test]
fn wip_conflict_leaves_clean_tree_aborts_cherry_pick_adds_note_and_preserves_wip_ref() {
    let root = TempRepoDir::new("wip-conflict");
    let (bare, clone1, _) = setup_origin_and_clone(root.path(), "run1");
    let ref_name = ref_for_issue(None, "ENG-6000");
    let wip_ref = wip_ref_for(&ref_name);

    write_file(&clone1.join("README.md"), "# paused edit\n");
    let (mut app1, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone1),
            ref_name: Some(ref_name.clone()),
            issue: Some("ENG-6000".into()),
            remote: Some("origin".into()),
            ..Default::default()
        },
        None,
    );
    app1.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: "Paused.".into(),
        options: Vec::new(),
    });
    app1.world_mut().write_message(AppExit::Success);
    app1.update();

    let saved_wip_sha = git(&bare, &["rev-parse", &wip_ref]).trim().to_owned();

    let (_, mover, _) = setup_origin_and_clone(root.path(), "mover");
    write_file(&mover.join("README.md"), "# conflicting upstream line\n");
    git(&mover, &["add", "README.md"]);
    git(&mover, &["commit", "-m", "feat: upstream change"]);
    git(&mover, &["push", "origin", "main"]);

    let (_, clone2, _) = setup_origin_and_clone(root.path(), "run2");
    let (mut app2, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone2.clone()),
            ref_name: Some(ref_name),
            issue: Some("ENG-6000".into()),
            remote: Some("origin".into()),
            ..Default::default()
        },
        None,
    );

    assert!(
        app2.world().get_resource::<ExitReason>().is_none(),
        "WIP conflict must warn cleanly rather than refusing startup"
    );
    assert!(matches!(
        &app2.world().resource::<DevlogRuntime>().restore_status,
        RestoreStatus::WipConflict { wip_commit, .. } if wip_commit == &saved_wip_sha
    ));
    assert_eq!(
        read_file(&clone2.join("README.md")),
        "# conflicting upstream line\n"
    );
    assert!(
        git(&clone2, &["status", "--porcelain"]).trim().is_empty(),
        "working tree must stay clean after aborted conflicting cherry-pick"
    );
    assert!(
        run_git_raw(
            &clone2,
            &["rev-parse", "--verify", "--quiet", "CHERRY_PICK_HEAD"]
        )
        .is_ok_and(|out| !out.status.success()),
        "CHERRY_PICK_HEAD must not remain after aborted conflict"
    );

    let has_recovery_note = app2
        .world_mut()
        .query::<&PromptSection>()
        .iter(app2.world())
        .any(|s| {
            s.tag == PROMPT_TAG && s.text.contains("git show") && s.text.contains(&saved_wip_sha)
        });
    assert!(
        has_recovery_note,
        "<devlog> must include manual WIP recovery instructions"
    );

    write_file(&clone2.join("new-after-conflict.rs"), "pub fn extra() {}\n");
    app2.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: "Paused with new edits before resolving earlier WIP.".into(),
        options: Vec::new(),
    });
    app2.world_mut().write_message(AppExit::Success);
    app2.update();

    assert_eq!(
        git(&bare, &["rev-parse", &wip_ref]).trim(),
        saved_wip_sha,
        "conflicting WIP ref must be preserved on exit"
    );
}

#[test]
fn recorded_command_redacts_loaded_values_before_shortening() {
    let root = TempRepoDir::new("command-redaction");
    let (_, clone, _) = setup_origin_and_clone(root.path(), "work");
    let placeholder = "sample-value".repeat(crate::MAX_COMMAND_LEN);
    let (mut app, _) = build_app(
        DevlogSettings {
            repo: Some(clone),
            issue: Some("ENG-5001".to_owned()),
            remote: Some(String::new()),
            ..Default::default()
        },
        Some(Secrets::from_iter([("sample", placeholder.as_str())])),
    );
    app.world_mut().write_message(EffectRecorded(shell_effect(
        1,
        &format!("printf {placeholder}"),
        0,
    )));
    app.update();

    let commands = &app.world().resource::<DevlogRuntime>().commands;
    assert_eq!(
        commands.first().map(|entry| entry.command.as_str()),
        Some("printf [REDACTED]")
    );
}

#[test]
fn wip_commit_skips_sensitive_and_secret_files_and_keeps_binary_files() {
    let root = TempRepoDir::new("wip-secret-skip");
    let (bare, clone, _) = setup_origin_and_clone(root.path(), "work");
    let ref_name = ref_for_issue(None, "ENG-5000");

    let custom_secret = "tok_CUSTOM_SECRET_VALUE_123456";
    write_file(&clone.join("ok.rs"), "pub fn safe() -> i32 { 7 }\n");
    write_file(
        &clone.join("leak.txt"),
        format!("TOKEN=\"{custom_secret}\"\n"),
    );
    write_file(&clone.join(".env"), "DATABASE_URL=postgres://secret\n");
    write_file(&clone.join(".env.local"), "API_KEY=local\n");
    write_file(&clone.join("tls/cert.pem"), "PEMDATA\n");
    write_file(&clone.join("tls/priv.key"), "KEYDATA\n");
    write_file(&clone.join("tls/creds.p12"), "P12DATA\n");
    write_file(&clone.join("tls/bundle.pfx"), "PFXDATA\n");
    write_file(&clone.join("blob.bin"), b"\x00\xff\x02binary-payload");

    let mut binary_with_secret = vec![0xff, 0x02];
    binary_with_secret.extend_from_slice(custom_secret.as_bytes());
    write_file(&clone.join("secret.bin"), binary_with_secret);

    let settings = DevlogSettings {
        enabled: Some(true),
        repo: Some(clone.clone()),
        ref_name: Some(ref_name.clone()),
        issue: Some("ENG-5000".into()),
        remote: Some("origin".into()),
        ..Default::default()
    };
    let secrets = Secrets::from_iter([("custom", custom_secret)]);
    let (mut app, _) = build_app(settings, Some(secrets));
    app.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: format!("Paused with token {custom_secret}."),
        options: Vec::new(),
    });
    app.world_mut().write_message(AppExit::Success);
    app.update();

    let loaded =
        GitStore::new(bare.clone(), ref_name.clone(), None).load_from_ref(&Launcher::default());
    let Ok(Some(loaded)) = loaded else {
        assert!(
            matches!(&loaded, Ok(Some(_))),
            "expected saved devlog present: {loaded:?}"
        );
        return;
    };
    let run = loaded.state.runs.first();
    assert!(run.is_some_and(|r| !r.summary.contains("CUSTOM_SECRET_VALUE")));
    let wip_sha = run
        .and_then(|r| r.wip_commit.as_deref())
        .unwrap_or_default();
    assert!(!wip_sha.is_empty(), "expected WIP commit SHA on RunEntry");

    let skipped = run.map(|r| r.wip_skipped_files.clone()).unwrap_or_default();
    for expected in [
        ".env",
        ".env.local",
        "leak.txt",
        "secret.bin",
        "tls/cert.pem",
        "tls/priv.key",
        "tls/creds.p12",
        "tls/bundle.pfx",
    ] {
        assert!(
            skipped.iter().any(|p| p == expected),
            "expected `{expected}` in wip_skipped_files: {skipped:?}"
        );
    }

    let tree_files = git(&bare, &["ls-tree", "-r", "--name-only", wip_sha]);
    assert!(tree_files.lines().any(|line| line == "ok.rs"));
    assert!(tree_files.lines().any(|line| line == "blob.bin"));
    for blocked in [
        ".env",
        ".env.local",
        "leak.txt",
        "secret.bin",
        "tls/cert.pem",
        "tls/priv.key",
        "tls/creds.p12",
        "tls/bundle.pfx",
    ] {
        assert!(
            !tree_files.lines().any(|line| line == blocked),
            "sensitive/secret file `{blocked}` leaked into WIP tree:\n{tree_files}"
        );
    }

    // Also verify a repo with ONLY sensitive files creates no empty WIP commit.
    let (_, only_sensitive, _) = setup_origin_and_clone(root.path(), "only-sensitive");
    write_file(&only_sensitive.join(".env"), "ONLY_SECRET=1\n");
    let store_only = GitStore::new(
        only_sensitive,
        ref_for_issue(None, "ENG-ONLY-SENSITIVE"),
        None,
    );
    let empty_wip = store_only.save_wip_commit(
        &Launcher::default(),
        Some(&Secrets::from_iter([("test", custom_secret)])),
    );
    assert!(matches!(empty_wip, Ok(None)), "{empty_wip:?}");
    let _ = clone;
}

#[test]
fn dirty_checkout_skips_restore_and_preserves_existing_wip_ref_on_exit() {
    let root = TempRepoDir::new("dirty-skip");
    let (bare, clone1, _) = setup_origin_and_clone(root.path(), "run1");
    let ref_name = ref_for_issue(None, "ENG-DIRTY");
    let wip_ref = wip_ref_for(&ref_name);

    write_file(&clone1.join("README.md"), "# saved wip edit\n");
    let (mut app1, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone1),
            ref_name: Some(ref_name.clone()),
            issue: Some("ENG-DIRTY".into()),
            remote: Some("origin".into()),
            ..Default::default()
        },
        None,
    );
    app1.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: "Saved first WIP.".into(),
        options: Vec::new(),
    });
    app1.world_mut().write_message(AppExit::Success);
    app1.update();

    let saved_wip_sha = git(&bare, &["rev-parse", &wip_ref]).trim().to_owned();

    let (_, clone2, _) = setup_origin_and_clone(root.path(), "run2");
    write_file(&clone2.join("local_uncommitted.txt"), "do not clobber\n");
    let (mut app2, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone2.clone()),
            ref_name: Some(ref_name),
            issue: Some("ENG-DIRTY".into()),
            remote: Some("origin".into()),
            ..Default::default()
        },
        None,
    );

    assert_eq!(
        app2.world().resource::<DevlogRuntime>().restore_status,
        RestoreStatus::SkippedDirty { has_wip: true }
    );
    assert_eq!(
        read_file(&clone2.join("local_uncommitted.txt")),
        "do not clobber\n"
    );
    assert_eq!(read_file(&clone2.join("README.md")), "# repo\n");

    app2.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: "Exiting dirty checkout.".into(),
        options: Vec::new(),
    });
    app2.world_mut().write_message(AppExit::Success);
    app2.update();

    assert_eq!(
        git(&bare, &["rev-parse", &wip_ref]).trim(),
        saved_wip_sha,
        "pre-existing WIP ref must not be overwritten when startup skipped restore on dirty tree"
    );
}

#[test]
fn unreachable_remote_at_startup_preserves_local_history_and_prevents_blind_push() {
    let root = TempRepoDir::new("remote-unreachable");
    let (bare, clone, _) = setup_origin_and_clone(root.path(), "work");
    let launcher = Launcher::default();
    let ref_name = ref_for_issue(None, "ENG-OFFLINE");
    let mut store = GitStore::new(clone.clone(), ref_name.clone(), Some("origin".into()));
    let mut state = DevlogState::new(Some("ENG-OFFLINE".into()));
    state.decisions.push("Remote checkpoint".into());
    assert!(store.load_from_ref(&launcher).is_ok());
    assert!(store.save_to_ref(&launcher, &state, None).is_ok());
    let remote_checkpoint = git(&bare, &["rev-parse", &ref_name]);

    let mut local_store = GitStore::new(clone.clone(), ref_name.clone(), None);
    assert!(local_store.load_from_ref(&launcher).is_ok());
    state.decisions.push("Newer local checkpoint".into());
    assert!(local_store.save_to_ref(&launcher, &state, None).is_ok());
    let local_checkpoint = git(&clone, &["rev-parse", &ref_name]);

    let missing = root.path().join("unavailable.git");
    git(
        &clone,
        &["remote", "set-url", "origin", &missing.to_string_lossy()],
    );
    let mut resumed = GitStore::new(clone.clone(), ref_name.clone(), Some("origin".into()));
    let loaded = resumed.load_from_ref(&launcher);
    let Ok(Some(mut loaded)) = loaded else {
        assert!(matches!(loaded, Ok(Some(_))), "{loaded:?}");
        return;
    };
    assert_eq!(loaded.commit, local_checkpoint.trim());
    assert_eq!(loaded.state.decisions, state.decisions);

    git(
        &clone,
        &["remote", "set-url", "origin", &bare.to_string_lossy()],
    );
    loaded.state.decisions.push("Saved after resuming".into());
    assert!(resumed.save_to_ref(&launcher, &loaded.state, None).is_err());
    assert_eq!(git(&bare, &["rev-parse", &ref_name]), remote_checkpoint);
    assert_eq!(
        git(&clone, &["rev-parse", &format!("{ref_name}^")]),
        local_checkpoint
    );

    let local = local_store.load_from_ref(&launcher);
    assert!(matches!(local, Ok(Some(saved)) if saved.state.decisions == loaded.state.decisions));
}

#[test]
fn remote_devlog_missing_state_cannot_replace_healthy_local_ref() {
    let root = TempRepoDir::new("remote-missing-state");
    let (bare, clone, _) = setup_origin_and_clone(root.path(), "work");
    let launcher = Launcher::default();
    let ref_name = ref_for_issue(None, "ENG-UNREADABLE");
    let mut store = GitStore::new(clone.clone(), ref_name.clone(), Some("origin".into()));
    assert!(store.load_from_ref(&launcher).is_ok());
    let state = DevlogState::new(Some("ENG-UNREADABLE".into()));
    assert!(store.save_to_ref(&launcher, &state, None).is_ok());
    let good = git(&bare, &["rev-parse", &ref_name]);
    let unrelated_tree = git(&bare, &["rev-parse", "HEAD^{tree}"]);
    let bad = git(
        &bare,
        &[
            "commit-tree",
            unrelated_tree.trim(),
            "-p",
            good.trim(),
            "-m",
            "Missing state",
        ],
    );
    git(&bare, &["update-ref", &ref_name, bad.trim()]);
    assert!(store.load_from_ref(&launcher).is_err());
    assert_eq!(git(&clone, &["rev-parse", &ref_name]), good);
    assert_eq!(git(&bare, &["rev-parse", &ref_name]), bad);
}

#[test]
fn load_from_ref_ancestry_reconciliation_preserves_unpushed_local_commit() {
    let root = TempRepoDir::new("ancestry");
    let (bare, clone, _) = setup_origin_and_clone(root.path(), "work");
    let ref_name = ref_for_issue(None, "ENG-ANCESTRY");

    // 1. Push Run 1 to origin.
    let mut pushed_store = GitStore::new(clone.clone(), ref_name.clone(), Some("origin".into()));
    let mut state = DevlogState::new(Some("ENG-ANCESTRY".into()));
    state.runs.push(crate::model::RunEntry {
        run: 1,
        timestamp: "2026-12-08T00:00:00Z".into(),
        session_id: None,
        session_url: None,
        outcome: RunOutcome::Stopped,
        summary: "Run 1 pushed.".into(),
        options: Vec::new(),
        files_read: Vec::new(),
        files_modified: Vec::new(),
        commands: Vec::new(),
        wip_commit: None,
        wip_skipped_files: Vec::new(),
    });
    assert!(pushed_store.load_from_ref(&Launcher::default()).is_ok());
    let save1 = pushed_store.save_to_ref(&Launcher::default(), &state, None);
    assert!(matches!(&save1, Ok(s) if s.pushed), "{save1:?}");

    // 2. Commit Run 2 locally WITHOUT pushing to origin (`remote: None`).
    let mut local_only_store = GitStore::new(clone.clone(), ref_name.clone(), None);
    state.runs.push(crate::model::RunEntry {
        run: 2,
        timestamp: "2026-12-08T01:00:00Z".into(),
        session_id: None,
        session_url: None,
        outcome: RunOutcome::Stopped,
        summary: "Run 2 local only.".into(),
        options: Vec::new(),
        files_read: Vec::new(),
        files_modified: Vec::new(),
        commands: Vec::new(),
        wip_commit: None,
        wip_skipped_files: Vec::new(),
    });
    assert!(local_only_store.load_from_ref(&Launcher::default()).is_ok());
    let save2 = local_only_store.save_to_ref(&Launcher::default(), &state, None);
    let Ok(save2) = save2 else {
        assert!(save2.is_ok(), "local save2: {save2:?}");
        return;
    };

    // 3. Reload with remote enabled: remote is an ancestor of local, so local commit must win.
    let loaded = pushed_store.load_from_ref(&Launcher::default());
    let Ok(Some(loaded)) = loaded else {
        assert!(matches!(loaded, Ok(Some(_))), "{loaded:?}");
        return;
    };
    assert_eq!(loaded.commit, save2.commit);
    assert_eq!(loaded.state.runs.len(), 2);

    // 4. Advance remote from another clone ahead of a stale clone and confirm fast-forward.
    let (_, second, _) = setup_origin_and_clone(root.path(), "second");
    let mut second_store = GitStore::new(second, ref_name.clone(), Some("origin".into()));
    let ff_check = second_store.load_from_ref(&Launcher::default());
    assert!(matches!(&ff_check, Ok(Some(l)) if l.state.runs.len() == 1));
    let Ok(Some(mut remote_state)) = ff_check.map(|opt| opt.map(|l| l.state)) else {
        return;
    };
    remote_state.decisions.push("Remote fast-forward".into());
    let pushed_ahead = second_store.save_to_ref(&Launcher::default(), &remote_state, None);
    assert!(pushed_ahead.is_ok(), "{pushed_ahead:?}");

    let (_, stale, _) = setup_origin_and_clone(root.path(), "stale");
    git(
        &stale,
        &[
            "fetch",
            "--no-tags",
            "origin",
            &format!("+{ref_name}:{ref_name}"),
        ],
    );
    // Reset stale clone back to Run 1 commit, then load_from_ref to verify fast-forward.
    let run1_sha = save1.map(|s| s.commit).unwrap_or_default();
    git(&stale, &["update-ref", &ref_name, &run1_sha]);
    let mut stale_store = GitStore::new(stale, ref_name, Some("origin".into()));
    let reloaded = stale_store.load_from_ref(&Launcher::default());
    let Ok(Some(reloaded)) = reloaded else {
        assert!(matches!(reloaded, Ok(Some(_))), "{reloaded:?}");
        return;
    };
    assert_eq!(
        reloaded.state.decisions,
        vec!["Remote fast-forward".to_owned()]
    );
    let _ = bare;
}

#[test]
fn deferred_session_issue_loads_once_external_session_populates_issue() {
    let root = TempRepoDir::new("deferred");
    let (_, clone1, _) = setup_origin_and_clone(root.path(), "seed");
    let ref_name = ref_for_issue(None, "ENG-4000");

    let mut seed_store = GitStore::new(clone1, ref_name, Some("origin".into()));
    let mut seed_state = DevlogState::new(Some("ENG-4000".into()));
    let planned = seed_state.set_plan(vec![TaskSpec {
        id: "T1".into(),
        title: "Seeded step".into(),
        status: Some(TaskStatus::Completed),
        notes: None,
    }]);
    assert!(planned.is_ok(), "valid plan: {planned:?}");
    assert!(seed_store.load_from_ref(&Launcher::default()).is_ok());
    let saved = seed_store.save_to_ref(&Launcher::default(), &seed_state, None);
    assert!(saved.is_ok(), "save seed: {saved:?}");

    let (_, clone2, _) = setup_origin_and_clone(root.path(), "attach");
    let mut app = App::new();
    app.add_plugins((
        AgentPlugin,
        CurrentAgentPlugin,
        rig_harness::host::exit::ExitPlugin,
    ))
    .insert_resource(ExternalSession {
        provider: "external-tracker".into(),
        session_id: Some("sess-deferred".into()),
        url: None,
        issue: None,
    })
    .add_plugins(DevlogPlugin::with_settings(DevlogSettings {
        repo: Some(clone2),
        remote: Some("origin".into()),
        ..Default::default()
    }));
    app.finish();
    let agent = spawn_root(app.world_mut(), AgentId("main".into())).id();
    app.update();
    assert!(matches!(
        app.world().resource::<DevlogRuntime>().persistence,
        crate::Persistence::Pending(_)
    ));

    app.world_mut().resource_mut::<ExternalSession>().issue = Some("ENG-4000".into());
    app.update();
    assert!(
        app.world()
            .resource::<DevlogRuntime>()
            .persistence
            .store()
            .is_some()
    );
    assert_eq!(app.world().resource::<SessionPlan>().0.len(), 1);
    let has_section = app
        .world_mut()
        .query::<(&PromptSection, &SectionOf)>()
        .iter(app.world())
        .any(|(s, o)| s.tag == PROMPT_TAG && o.0 == agent);
    assert!(has_section);
}

#[test]
fn await_external_issue_gates_run_start_and_restores_before_turn_one() {
    let root = TempRepoDir::new("run-start-gate");
    let (_, clone1, _) = setup_origin_and_clone(root.path(), "run1");
    let ref_name = ref_for_issue(None, "ENG-7000");

    write_file(&clone1.join("README.md"), "# restored wip edit\n");
    let (mut app1, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone1),
            ref_name: Some(ref_name),
            issue: Some("ENG-7000".into()),
            remote: Some("origin".into()),
            ..Default::default()
        },
        None,
    );
    app1.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: "Paused with WIP.".into(),
        options: Vec::new(),
    });
    app1.world_mut().write_message(AppExit::Success);
    app1.update();

    let (_, clone2, _) = setup_origin_and_clone(root.path(), "run2");
    #[derive(Component)]
    struct FakeExternalStarting;

    let mut app = App::new();
    app.insert_resource(DevlogSettings {
        enabled: None,
        repo: Some(clone2.clone()),
        remote: Some("origin".into()),
        ..Default::default()
    })
    .insert_resource(ExternalSession {
        provider: "generic-ext".into(),
        session_id: Some("sess-7000".into()),
        url: None,
        issue: None,
    })
    .add_message::<EffectRecorded>()
    .add_plugins((AgentPlugin, DevlogPlugin::default()));
    {
        use rig_harness::run::AppRunExt;
        app.run_after_start();
    }
    let ext_starting = app
        .world_mut()
        .spawn((
            Name::new("external"),
            FakeExternalStarting,
            rig_harness::run::Starting,
        ))
        .id();
    app.finish();
    let _main = spawn_root(app.world_mut(), AgentId("main".to_owned())).id();

    app.update();
    assert!(
        !app.world()
            .resource::<rig_harness::run::RunStart>()
            .is_over()
    );

    app.world_mut().resource_mut::<ExternalSession>().issue = Some("ENG-7000".into());
    app.world_mut().entity_mut(ext_starting).despawn();
    app.update();

    assert!(
        app.world()
            .resource::<rig_harness::run::RunStart>()
            .is_over()
    );
    let mut sections = app.world_mut().query::<&PromptSection>();
    let has_devlog = sections
        .iter(app.world())
        .any(|s| s.tag == PROMPT_TAG && s.text.contains("Paused with WIP."));
    assert!(
        has_devlog,
        "<devlog> prompt section must be ready before Turn 1"
    );
    assert_eq!(
        read_file(&clone2.join("README.md")),
        "# restored wip edit\n"
    );
}

#[test]
fn hide_devlog_from_subagents_strips_tool_from_subagent_requests_and_refuses_direct_calls() {
    #[derive(Resource, Default)]
    struct SeenTools(Vec<(Entity, Vec<String>)>);

    fn record_prepared_tools(
        calls: Query<(&ForAgent, &ModelRequest), Added<Admitted>>,
        mut seen: ResMut<SeenTools>,
    ) {
        for (for_agent, req) in &calls {
            seen.0.push((
                for_agent.0,
                req.request
                    .tools
                    .iter()
                    .map(|tool| tool.name.as_str().to_owned())
                    .collect(),
            ));
        }
    }

    let root = TempRepoDir::new("subagent-scoping");
    let (bare, clone, _) = setup_origin_and_clone(root.path(), "work");
    let ref_name = ref_for_issue(None, "ENG-8000");

    let mut app = App::new();
    app.add_plugins((
        AgentPlugin,
        CurrentAgentPlugin,
        rig_harness::host::exit::ExitPlugin,
    ))
    .init_resource::<SeenTools>()
    .add_open_tool(
        "edit",
        "Edit a file",
        ToolOptions::default(),
        |_: On<ToolCalled<Value>>| {},
    )
    .add_plugins(DevlogPlugin::with_settings(DevlogSettings {
        enabled: Some(true),
        repo: Some(clone.clone()),
        ref_name: Some(ref_name.clone()),
        issue: Some("ENG-8000".into()),
        remote: Some("origin".into()),
        ..Default::default()
    }))
    .add_systems(
        AgentPass,
        record_prepared_tools.in_set(PrepareSystems::Adapt),
    );
    app.finish();
    app.update();

    let main = app
        .world_mut()
        .query_filtered::<Entity, With<Agent>>()
        .iter(app.world())
        .next();
    let Some(main) = main else {
        assert!(main.is_some(), "expected main agent");
        return;
    };
    let main_id = app
        .world()
        .get::<AgentId>(main)
        .map(|id| id.0.clone())
        .unwrap_or_default();

    let subagent = rig_harness::rig_ecs::spawn::spawn(
        app.world_mut(),
        rig_harness::rig_ecs::spawn::Origin::ChildOf(main),
        AgentSpec {
            name: "worker".to_owned(),
            ..AgentSpec::default()
        },
    );
    let Ok(sub) = subagent else {
        assert!(subagent.is_ok(), "{subagent:?}");
        return;
    };

    let make_call = |app: &mut App, agent: Entity| {
        let Ok(edit_name) = ToolName::new("edit") else {
            return;
        };
        let Ok(devlog_name) = ToolName::new(crate::tool::TOOL_NAME) else {
            return;
        };
        let mut req = CompletionRequest::new("Go.");
        req.tools = vec![
            Arc::new(ToolDefinition::new(edit_name, "Edit a file", json!({}))),
            Arc::new(ToolDefinition::new(devlog_name, "Devlog", json!({}))),
        ];
        app.world_mut()
            .spawn((ModelRequest::new(req), ForAgent(agent), Admitted));
    };
    make_call(&mut app, main);
    make_call(&mut app, sub);
    app.world_mut().run_schedule(AgentPass);

    let seen = app.world().resource::<SeenTools>().0.clone();
    let main_tools = seen
        .iter()
        .find(|(agent, _)| *agent == main)
        .map(|(_, t)| t.clone());
    let sub_tools = seen
        .iter()
        .find(|(agent, _)| *agent == sub)
        .map(|(_, t)| t.clone());
    assert_eq!(
        main_tools,
        Some(vec!["edit".to_owned(), crate::tool::TOOL_NAME.to_owned()])
    );
    assert_eq!(sub_tools, Some(vec!["edit".to_owned()]));

    let direct_sub_call = call_devlog_tool(
        &mut app,
        sub,
        "sub-devlog-1",
        json!({ "action": "summarize", "summary": "Should be refused." }),
    );
    assert!(
        direct_sub_call.is_refused(),
        "subagent direct devlog call must be refused at runtime: {direct_sub_call:?}"
    );

    let completion_record = |id: u64, scope: &str, text: &str| {
        let response = CompletionResponse::new(
            vec![AssistantContent::text(text)],
            Usage::default(),
            Origin::new("anthropic", "test", "model"),
            Value::Null,
        );
        let kind = EffectKind::Completion {
            request: Arc::new(CompletionRequest::new("Prompt")),
            stream: false,
        };
        let mut rec = EffectRecord::new(
            EffectId::from_raw(id),
            "model".into(),
            kind,
            Ok(Answered::Completion(Arc::new(response))),
        );
        rec.scope = Some(scope.to_owned().into());
        rec
    };

    let mut sub_edit = tool_effect(
        3,
        "edit",
        json!({ "path": clone.join("sub_edited.rs") }),
        None,
    );
    sub_edit.scope = Some("worker-1".to_owned().into());

    app.world_mut()
        .write_message(EffectRecorded(completion_record(
            1,
            &main_id,
            "Main orchestrator summary before signal.",
        )));
    app.world_mut()
        .write_message(EffectRecorded(completion_record(
            2,
            "worker-1",
            "Worker internal report that must not overwrite main summary.",
        )));
    app.world_mut().write_message(EffectRecorded(sub_edit));
    app.insert_resource(ExitReason::Signal);
    app.world_mut().write_message(AppExit::from_code(130));
    app.update();

    let loaded = GitStore::new(bare, ref_name, None).load_from_ref(&Launcher::default());
    let Ok(Some(loaded)) = loaded else {
        assert!(matches!(loaded, Ok(Some(_))), "expected devlog: {loaded:?}");
        return;
    };
    let run = loaded.state.runs.first();
    assert_eq!(
        run.map(|r| r.summary.as_str()),
        Some("Main orchestrator summary before signal.")
    );
    assert_eq!(
        run.map(|r| r.files_modified.as_slice()),
        Some(["sub_edited.rs".to_owned()].as_slice())
    );
}

#[test]
fn restore_uses_saved_commit_ahead_of_tracking_from_detached_checkout() {
    let root = TempRepoDir::new("saved-ahead-of-tracking");
    let (_, work, _) = setup_origin_and_clone(root.path(), "work");
    git(&work, &["switch", "-c", "issue"]);
    git(&work, &["push", "-u", "origin", "issue"]);
    git(&work, &["commit", "--allow-empty", "-m", "unpushed"]);
    let saved = git(&work, &["rev-parse", "HEAD"]);

    let (_, resume, _) = setup_origin_and_clone(root.path(), "resume");
    git(
        &resume,
        &["fetch", work.to_string_lossy().as_ref(), "issue"],
    );
    git(&resume, &["switch", "--detach"]);
    let store = GitStore::new(
        resume.clone(),
        ref_for_issue(None, "ENG-AHEAD"),
        Some("origin".into()),
    );
    let status = store.restore_checkout_if_clean(
        &Launcher::default(),
        Some("issue"),
        Some(saved.trim()),
        None,
    );

    assert!(
        matches!(status, Ok(RestoreStatus::CleanNoWip)),
        "{status:?}"
    );
    assert_eq!(git(&resume, &["rev-parse", "HEAD"]).trim(), saved.trim());
    assert_eq!(git(&resume, &["branch", "--show-current"]).trim(), "issue");
}

#[test]
fn restore_skips_a_named_branch_other_than_the_saved_or_dynamic_default_branch() {
    let root = TempRepoDir::new("unrelated-named-branch");
    let (_, work, trunk) = setup_remote_and_clone(root.path(), "origin", "trunk", "work");
    git(&work, &["switch", "-c", "main"]);
    let store = GitStore::new(
        work.clone(),
        ref_for_issue(None, "ENG-UNRELATED"),
        Some("origin".into()),
    );
    let status = store.restore_checkout_if_clean(
        &Launcher::default(),
        Some("issue"),
        Some(trunk.trim()),
        Some(trunk.trim()),
    );

    assert!(
        matches!(&status, Ok(RestoreStatus::SkippedCheckout { wip_commit: Some(oid), .. }) if oid == trunk.trim()),
        "{status:?}"
    );
    assert_eq!(git(&work, &["branch", "--show-current"]).trim(), "main");
    assert!(git(&work, &["status", "--porcelain"]).is_empty());
}

#[test]
fn restore_fetches_a_legacy_saved_head_from_the_issue_branch() {
    let root = TempRepoDir::new("legacy-head-fetch");
    let (_, work, _) = setup_origin_and_clone(root.path(), "work");
    let (_, resume, _) = setup_origin_and_clone(root.path(), "resume");
    git(&work, &["switch", "-c", "newly-pushed-issue"]);
    git(
        &work,
        &["commit", "--allow-empty", "-m", "Legacy workspace"],
    );
    git(&work, &["push", "origin", "newly-pushed-issue"]);
    let saved_head = git(&work, &["rev-parse", "HEAD"]);
    assert!(
        run_git_raw(&resume, &["cat-file", "-e", saved_head.trim()])
            .is_ok_and(|out| !out.status.success())
    );

    let store = GitStore::new(
        resume.clone(),
        ref_for_issue(None, "ENG-LEGACY-FETCH"),
        Some("origin".into()),
    );
    let status = store.restore_checkout_if_clean(
        &Launcher::default(),
        Some("newly-pushed-issue"),
        Some(saved_head.trim()),
        None,
    );
    assert!(
        matches!(status, Ok(RestoreStatus::CleanNoWip)),
        "{status:?}"
    );
    assert_eq!(git(&resume, &["rev-parse", "HEAD"]), saved_head);
}

#[test]
fn restore_preserves_a_divergent_local_issue_branch_from_a_detached_checkout() {
    let root = TempRepoDir::new("divergent-local-issue");
    let (_, work, original_head) = setup_origin_and_clone(root.path(), "work");
    git(&work, &["switch", "-c", "issue"]);
    git(&work, &["commit", "--allow-empty", "-m", "Saved workspace"]);
    git(&work, &["push", "origin", "issue"]);
    let saved_head = git(&work, &["rev-parse", "HEAD"]);

    let (_, resume, _) = setup_origin_and_clone(root.path(), "resume");
    git(&resume, &["switch", "-c", "issue"]);
    git(
        &resume,
        &["commit", "--allow-empty", "-m", "Divergent local work"],
    );
    let local_head = git(&resume, &["rev-parse", "HEAD"]);
    git(&resume, &["switch", "--detach", original_head.trim()]);

    let store = GitStore::new(
        resume.clone(),
        ref_for_issue(None, "ENG-DIVERGENT"),
        Some("origin".into()),
    );
    let status = store.restore_checkout_if_clean(
        &Launcher::default(),
        Some("issue"),
        Some(saved_head.trim()),
        None,
    );

    assert!(
        matches!(&status, Ok(RestoreStatus::SkippedCheckout { detail, .. })
            if detail.contains("diverges")),
        "{status:?}"
    );
    assert_eq!(
        git(&resume, &["rev-parse", "HEAD"]).trim(),
        original_head.trim()
    );
    assert_eq!(git(&resume, &["rev-parse", "refs/heads/issue"]), local_head);
}

#[test]
fn a_clean_unpushed_issue_branch_survives_a_fresh_clone() {
    let root = TempRepoDir::new("clean-unpushed-branch");
    let (bare, work, _) = setup_origin_and_clone(root.path(), "work");
    let ref_name = ref_for_issue(None, "ENG-UNPUSHED");
    let settings = |repo| DevlogSettings {
        enabled: Some(true),
        repo: Some(repo),
        ref_name: Some(ref_name.clone()),
        ..Default::default()
    };
    let (mut run, _) = build_app(settings(work.clone()), None);
    git(&work, &["switch", "-c", "issue-unpushed"]);
    write_file(&work.join("committed.rs"), "pub fn saved() {}\n");
    git(&work, &["add", "committed.rs"]);
    git(&work, &["commit", "-m", "Save committed work"]);
    let saved_head = git(&work, &["rev-parse", "HEAD"]);
    assert!(git(&work, &["status", "--porcelain"]).is_empty());
    pause_run(&mut run, "Committed locally before stopping");

    for absent_ref in ["refs/heads/issue-unpushed", &wip_ref_for(&ref_name)] {
        assert!(
            run_git_raw(&bare, &["show-ref", "--verify", "--quiet", absent_ref])
                .is_ok_and(|out| !out.status.success()),
            "expected {absent_ref} to be absent from origin"
        );
    }
    let (_, fresh, _) = setup_origin_and_clone(root.path(), "fresh");
    git(&fresh, &["switch", "--detach"]);
    let (resumed, _) = build_app(settings(fresh.clone()), None);
    assert_eq!(
        resumed.world().resource::<DevlogRuntime>().restore_status,
        RestoreStatus::CleanNoWip
    );
    assert_eq!(
        git(&fresh, &["branch", "--show-current"]).trim(),
        "issue-unpushed"
    );
    assert_eq!(git(&fresh, &["rev-parse", "HEAD"]), saved_head);
    assert_eq!(
        read_file(&fresh.join("committed.rs")),
        "pub fn saved() {}\n"
    );
}

#[test]
fn stale_runs_preserve_the_winning_pair_in_separate_and_shared_ref_databases() {
    for share_refs in [false, true] {
        let root = TempRepoDir::new("stale-pair");
        let (bare, winner, _) = setup_origin_and_clone(root.path(), "winner");
        let loser = if share_refs {
            let linked = root.path().join("linked");
            git(
                &winner,
                &[
                    "worktree",
                    "add",
                    "--detach",
                    linked.to_string_lossy().as_ref(),
                ],
            );
            linked
        } else {
            setup_origin_and_clone(root.path(), "loser").1
        };
        let ref_name = ref_for_issue(None, "ENG-PAIRED");
        let wip_ref = wip_ref_for(&ref_name);
        let settings = |repo| DevlogSettings {
            enabled: Some(true),
            repo: Some(repo),
            ref_name: Some(ref_name.clone()),
            ..Default::default()
        };
        let (mut winning_run, _) = build_app(settings(winner.clone()), None);
        let (mut losing_run, _) = build_app(settings(loser.clone()), None);
        write_file(&winner.join("edits.rs"), "winner\n");
        write_file(&loser.join("edits.rs"), "loser\n");

        pause_run(&mut winning_run, "Winning pause");
        let winning_devlog = git(&bare, &["rev-parse", &ref_name]);
        let winning_wip = git(&bare, &["rev-parse", &wip_ref]);
        pause_run(&mut losing_run, "Stale pause");

        for (name, expected) in [(&ref_name, &winning_devlog), (&wip_ref, &winning_wip)] {
            assert_eq!(&git(&bare, &["rev-parse", name]), expected);
            if share_refs {
                assert_eq!(&git(&winner, &["rev-parse", name]), expected);
            }
        }

        let recovery = git(
            &bare,
            &[
                "for-each-ref",
                "--format=%(refname)",
                "refs/rig/devlog-recovery/",
            ],
        );
        assert_eq!(recovery.lines().count(), 2);
        let recovery_devlog = recovery.lines().find(|name| {
            git(&bare, &["ls-tree", "--name-only", name])
                .lines()
                .any(|path| path == "state.json")
        });
        let Some(recovery_devlog) = recovery_devlog else {
            assert!(recovery_devlog.is_some(), "missing retained devlog ref");
            return;
        };
        let state = git(&bare, &["show", &format!("{recovery_devlog}:state.json")]);
        let state = serde_json::from_str::<DevlogState>(&state);
        let Ok(state) = state else {
            assert!(state.is_ok(), "invalid retained devlog state");
            return;
        };
        let Some(run) = state.runs.last() else {
            assert!(
                !state.runs.is_empty(),
                "missing stale run in retained state"
            );
            return;
        };
        assert_eq!(run.summary, "Stale pause");
        let Some(wip) = run.wip_commit.as_deref() else {
            assert!(run.wip_commit.is_some(), "missing retained WIP object ID");
            return;
        };
        let recovery_wip = format!("refs/rig/devlog-recovery/{wip}");
        assert!(recovery.lines().any(|name| name == recovery_wip));
        assert_eq!(
            git(&bare, &["show", &format!("{recovery_wip}:edits.rs")]),
            "loser\n"
        );

        let (_, resumed, _) = setup_origin_and_clone(root.path(), "resumed");
        let (resumed_run, _) = build_app(settings(resumed.clone()), None);
        assert_eq!(read_file(&resumed.join("edits.rs")), "winner\n");
        let state = &resumed_run.world().resource::<DevlogRuntime>().state;
        assert_eq!(
            state.runs.last().map(|r| r.summary.as_str()),
            Some("Winning pause")
        );
    }
}

#[test]
fn a_local_pair_survives_rejected_push_and_reload_against_stale_remote() {
    let root = TempRepoDir::new("rejected-pair");
    let (bare, work, _) = setup_origin_and_clone(root.path(), "work");
    let ref_name = ref_for_issue(None, "ENG-LOCAL-PAIR");
    let wip_ref = wip_ref_for(&ref_name);
    let settings = || DevlogSettings {
        enabled: Some(true),
        repo: Some(work.clone()),
        ref_name: Some(ref_name.clone()),
        ..Default::default()
    };

    let (mut first, _) = build_app(settings(), None);
    write_file(&work.join("edits.rs"), "remote edits\n");
    pause_run(&mut first, "Published pause");
    let remote_devlog = git(&bare, &["rev-parse", &ref_name]);
    let remote_wip = git(&bare, &["rev-parse", &wip_ref]);
    git(&work, &["clean", "-fd"]);

    let (mut second, _) = build_app(settings(), None);
    assert_eq!(read_file(&work.join("edits.rs")), "remote edits\n");
    write_file(&work.join("edits.rs"), "newer local edits\n");
    git(
        &work,
        &[
            "remote",
            "set-url",
            "--push",
            "origin",
            root.path()
                .join("missing-remote")
                .to_string_lossy()
                .as_ref(),
        ],
    );
    pause_run(&mut second, "Pause with rejected push");

    assert_eq!(git(&bare, &["rev-parse", &ref_name]), remote_devlog);
    assert_eq!(git(&bare, &["rev-parse", &wip_ref]), remote_wip);
    let local_devlog = git(&work, &["rev-parse", &ref_name]);
    let local_wip = git(&work, &["rev-parse", &wip_ref]);
    assert_ne!(local_devlog, remote_devlog);
    assert_ne!(local_wip, remote_wip);
    git(&work, &["clean", "-fd"]);

    let (reloaded, _) = build_app(settings(), None);
    assert_eq!(read_file(&work.join("edits.rs")), "newer local edits\n");
    assert_eq!(git(&work, &["rev-parse", &ref_name]), local_devlog);
    assert_eq!(git(&work, &["rev-parse", &wip_ref]), local_wip);
    let state = &reloaded.world().resource::<DevlogRuntime>().state;
    assert_eq!(
        state.runs.last().map(|r| r.summary.as_str()),
        Some("Pause with rejected push")
    );
}

fn pause_run(app: &mut App, summary: &str) {
    app.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: summary.into(),
        options: Vec::new(),
    });
    app.world_mut().write_message(AppExit::Success);
    app.update();
}

#[test]
fn warm_pauses_checkpoint_wip_and_exit_does_not_repeat_the_last_pause() {
    let root = TempRepoDir::new("warm-pauses");
    let (bare, work, _) = setup_origin_and_clone(root.path(), "work");
    let issue = "ENG-41";
    let log_ref = format!("refs/rig/devlog/{issue}");
    let wip_file = format!("{}:work.rs", wip_ref_for(&log_ref));
    let (mut app, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(work.clone()),
            issue: Some(issue.to_owned()),
            ..Default::default()
        },
        None,
    );

    for (summary, content) in [
        ("First question", "first\n"),
        ("Second question", "second\n"),
    ] {
        write_file(&work.join("work.rs"), content);
        app.insert_resource(ReportedOutcome {
            status: OutcomeKind::NeedsInput,
            summary: summary.to_owned(),
            options: Vec::new(),
        });
        let wait = app.world_mut().spawn(SessionInputWait).id();
        app.update();
        assert_eq!(git(&bare, &["show", &wip_file]), content);
        app.world_mut().despawn(wait);
    }

    let before_exit = git(&bare, &["rev-parse", &log_ref]);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert_eq!(git(&bare, &["rev-parse", &log_ref]), before_exit);
    let state = &app.world().resource::<DevlogRuntime>().state;
    assert_eq!(state.runs.len(), 2);
}

#[test]
fn a_failed_warm_push_can_recover_on_exit_or_the_next_pause() {
    for resume_first in [false, true] {
        let root = TempRepoDir::new("warm-push-retry");
        let (bare, work, _) = setup_origin_and_clone(root.path(), "work");
        let log_ref = ref_for_issue(None, "ENG-41");
        let wip_ref = wip_ref_for(&log_ref);
        let (mut app, _) = build_app(
            DevlogSettings {
                enabled: Some(true),
                repo: Some(work.clone()),
                ref_name: Some(log_ref.clone()),
                ..Default::default()
            },
            None,
        );
        git(
            &work,
            &[
                "remote",
                "set-url",
                "--push",
                "origin",
                root.path()
                    .join("missing-remote")
                    .to_string_lossy()
                    .as_ref(),
            ],
        );
        write_file(&work.join("work.rs"), "first edit\n");
        let ask = |summary: &str| ReportedOutcome {
            status: OutcomeKind::NeedsInput,
            summary: summary.to_owned(),
            options: Vec::new(),
        };
        app.insert_resource(ask("First question"));
        let wait = app.world_mut().spawn(SessionInputWait).id();
        app.update();
        let local = git(&work, &["rev-parse", &log_ref]);
        assert!(!local.trim().is_empty());
        assert!(
            !run_git_raw(&bare, &["show-ref", "--verify", &log_ref])
                .is_ok_and(|output| output.status.success())
        );

        git(
            &work,
            &[
                "remote",
                "set-url",
                "--push",
                "origin",
                bare.to_string_lossy().as_ref(),
            ],
        );
        app.world_mut().despawn(wait);
        let expected = if resume_first {
            app.world_mut().remove_resource::<ReportedOutcome>();
            app.update();
            write_file(&work.join("work.rs"), "second edit\n");
            app.insert_resource(ask("Second question"));
            app.world_mut().spawn(SessionInputWait);
            "second edit\n"
        } else {
            app.world_mut().write_message(AppExit::Success);
            "first edit\n"
        };
        app.update();
        assert_eq!(
            git(&bare, &["show", &format!("{wip_ref}:work.rs")]),
            expected
        );
        let state = &app.world().resource::<DevlogRuntime>().state;
        assert_eq!(state.runs.len(), 1);
    }
}

#[test]
fn dynamic_default_branch_and_custom_remote_restore() {
    let root = TempRepoDir::new("custom-remote-trunk");
    let (_, clone1, trunk_sha) = setup_remote_and_clone(root.path(), "upstream", "trunk", "run1");
    git(&clone1, &["switch", "-c", "feat-trunk-work"]);
    write_file(&clone1.join("feature.rs"), "pub fn feat() -> i32 { 1 }\n");
    git(&clone1, &["add", "feature.rs"]);
    git(&clone1, &["commit", "-m", "feat: initial feature"]);
    git(&clone1, &["push", "-u", "upstream", "feat-trunk-work"]);

    write_file(&clone1.join("feature.rs"), "pub fn feat() -> i32 { 2 }\n");
    let ref_name = ref_for_issue(None, "ENG-UPSTREAM");

    let (mut app1, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone1),
            ref_name: Some(ref_name.clone()),
            issue: Some("ENG-UPSTREAM".into()),
            remote: Some("upstream".into()),
            ..Default::default()
        },
        None,
    );
    app1.insert_resource(ExitReason::Signal);
    app1.world_mut().write_message(AppExit::from_code(130));
    app1.update();

    let (_, clone2, _) = setup_remote_and_clone(root.path(), "upstream", "trunk", "run2");
    assert_eq!(git(&clone2, &["rev-parse", "HEAD"]).trim(), trunk_sha);
    assert_eq!(
        git(&clone2, &["symbolic-ref", "--short", "HEAD"]).trim(),
        "trunk"
    );

    let (app2, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone2.clone()),
            ref_name: Some(ref_name),
            issue: Some("ENG-UPSTREAM".into()),
            remote: Some("upstream".into()),
            ..Default::default()
        },
        None,
    );

    assert_eq!(
        git(&clone2, &["symbolic-ref", "--short", "HEAD"]).trim(),
        "feat-trunk-work"
    );
    assert_eq!(
        read_file(&clone2.join("feature.rs")),
        "pub fn feat() -> i32 { 2 }\n"
    );
    assert!(matches!(
        app2.world().resource::<DevlogRuntime>().restore_status,
        RestoreStatus::Restored { .. }
    ));
}

#[test]
fn clean_stopped_run_clears_stale_wip_ref_after_restore_and_commit() {
    let root = TempRepoDir::new("stale-wip-clear");
    let (bare, clone1, _) = setup_remote_and_clone(root.path(), "origin", "main", "run1");
    git(&clone1, &["switch", "-c", "feat-wip-clear"]);
    write_file(&clone1.join("work.rs"), "pub fn val() -> i32 { 1 }\n");
    git(&clone1, &["add", "work.rs"]);
    git(&clone1, &["commit", "-m", "feat: v1"]);
    git(&clone1, &["push", "-u", "origin", "feat-wip-clear"]);

    write_file(&clone1.join("work.rs"), "pub fn val() -> i32 { 2 }\n");
    let ref_name = ref_for_issue(None, "ENG-STALE-WIP");
    let wip_ref = wip_ref_for(&ref_name);

    let (mut app1, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone1),
            ref_name: Some(ref_name.clone()),
            issue: Some("ENG-STALE-WIP".into()),
            ..Default::default()
        },
        None,
    );
    app1.insert_resource(ReportedOutcome {
        status: OutcomeKind::NeedsInput,
        summary: "Paused with v2 uncommitted".into(),
        options: vec!["Continue".into()],
    });
    app1.world_mut().write_message(AppExit::Success);
    app1.update();

    assert!(
        run_git_raw(&bare, &["rev-parse", "--verify", "--quiet", &wip_ref])
            .is_ok_and(|out| out.status.success()),
        "expected WIP ref `{wip_ref}` on remote after Run 1 NeedsInput"
    );

    let (_, clone2, _) = setup_remote_and_clone(root.path(), "origin", "main", "run2");
    let (mut app2, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone2.clone()),
            ref_name: Some(ref_name.clone()),
            issue: Some("ENG-STALE-WIP".into()),
            ..Default::default()
        },
        None,
    );
    assert!(matches!(
        app2.world().resource::<DevlogRuntime>().restore_status,
        RestoreStatus::Restored { .. }
    ));
    assert_eq!(
        read_file(&clone2.join("work.rs")),
        "pub fn val() -> i32 { 2 }\n"
    );

    write_file(&clone2.join("work.rs"), "pub fn val() -> i32 { 3 }\n");
    git(&clone2, &["add", "work.rs"]);
    git(&clone2, &["commit", "-m", "feat: v3"]);
    git(&clone2, &["push", "origin", "feat-wip-clear"]);

    app2.insert_resource(ExitReason::Signal);
    app2.world_mut().write_message(AppExit::from_code(130));
    app2.update();

    assert!(
        !run_git_raw(&bare, &["rev-parse", "--verify", "--quiet", &wip_ref])
            .is_ok_and(|out| out.status.success()),
        "expected stale WIP ref `{wip_ref}` to be deleted after clean Stopped Run 2"
    );

    let (_, clone3, _) = setup_remote_and_clone(root.path(), "origin", "main", "run3");
    let (app3, _) = build_app(
        DevlogSettings {
            enabled: Some(true),
            repo: Some(clone3.clone()),
            ref_name: Some(ref_name),
            issue: Some("ENG-STALE-WIP".into()),
            ..Default::default()
        },
        None,
    );
    assert!(matches!(
        app3.world().resource::<DevlogRuntime>().restore_status,
        RestoreStatus::CleanNoWip
    ));
    assert_eq!(
        read_file(&clone3.join("work.rs")),
        "pub fn val() -> i32 { 3 }\n"
    );
}
