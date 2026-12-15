//! Pure Git plumbing storage for out-of-band devlogs and Git WIP commits.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bevy_log::warn;
use rig_harness::prelude::Secrets;
use rig_tools::process::{Launcher, Process, Spawn};
use thiserror::Error;

use crate::model::{DevlogState, contains_secret};
use crate::render::render_devlog_md;

/// Default Git ref prefix used when persisting issue devlogs (`refs/rig/devlog/<ISSUE>`).
pub const DEFAULT_REF_PREFIX: &str = "refs/rig/devlog";

const LOCAL_TIMEOUT: Duration = Duration::from_secs(15);
const REMOTE_TIMEOUT: Duration = Duration::from_secs(30);
const PATH_CHUNK_SIZE: usize = 64;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Error returned by Git ref persistence and checkout restore operations.
#[derive(Debug, Error)]
pub enum GitError {
    /// Spawning or waiting on a `git` subprocess failed.
    #[error("git `{args}`: {source}")]
    Spawn {
        /// Space-joined git subcommand arguments.
        args: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// A `git` subprocess exited with a non-zero status.
    #[error("git {args} failed: {stderr}")]
    CommandFailed {
        /// Space-joined git subcommand arguments.
        args: String,
        /// Trimmed standard error output.
        stderr: String,
    },
    /// The canonical handoff could not be advanced. The new snapshot remains recoverable.
    #[error("handoff retained at {recovery}: {detail}")]
    Handoff { recovery: String, detail: String },
    /// A devlog Git ref lacked `state.json`.
    #[error("ref `{0}` exists without state.json")]
    MissingState(String),
    /// Parsing or encoding `state.json` failed.
    #[error("{context}: {source}")]
    Json {
        /// Operation context naming the ref or file.
        context: String,
        /// Serialization error.
        source: serde_json::Error,
    },
}

/// Git-ref persistence target for a single issue or custom ref.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GitStore {
    /// Local repository root or working directory inside the repository.
    pub repo: PathBuf,
    /// Full Git ref path such as `refs/rig/devlog/ENG-123`.
    pub ref_name: String,
    /// Remote name to fetch and push when configured on the repo (usually `origin`).
    pub remote: Option<String>,
    pub(crate) observed: RefPair,
    remote_at_load: Option<RefPair>,
}

/// Devlog and WIP revisions observed together for one issue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RefPair {
    devlog: Option<String>,
    pub(crate) wip: Option<String>,
}

/// Devlog data loaded from Git ref storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedDevlog {
    /// Parsed `state.json` contents.
    pub state: DevlogState,
    /// Commit SHA at `ref_name`.
    pub commit: String,
}

/// Result of committing and optionally pushing a devlog snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedDevlog {
    /// Commit SHA written to `ref_name`.
    pub commit: String,
    /// Resolvable GitHub blob URL for `devlog.md`, populated only when pushed to a GitHub remote.
    pub url: Option<String>,
    /// Whether the commit was pushed to the configured remote.
    pub pushed: bool,
}

/// A WIP commit prepared for publishing with its devlog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedWip {
    /// Captured WIP commit SHA.
    pub commit: String,
    /// Workspace-relative paths omitted because they matched sensitive file patterns or contained
    /// detected secrets.
    pub skipped_files: Vec<String>,
}

/// Outcome of restoring branch checkout and any saved out-of-band WIP commit at startup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum RestoreStatus {
    /// Working copy was clean and no pending WIP commit needed application.
    #[default]
    CleanNoWip,
    /// Saved WIP commit applied cleanly onto the working tree as unstaged edits.
    Restored {
        /// Commit SHA applied from the out-of-band WIP ref.
        wip_commit: String,
    },
    /// Working tree already contained uncommitted changes so restore was skipped.
    SkippedDirty {
        /// Whether an unapplied WIP commit still exists on the WIP ref.
        has_wip: bool,
    },
    /// The saved checkout could not be restored safely.
    SkippedCheckout {
        /// Unapplied WIP commit preserved for recovery, if present.
        wip_commit: Option<String>,
        /// Reason automatic restore was skipped.
        detail: String,
    },
    /// Saved WIP could not be applied. The working tree was cleaned up and the WIP ref
    /// was preserved for manual recovery.
    WipConflict {
        /// Unapplied WIP commit preserved on the out-of-band WIP ref.
        wip_commit: String,
        /// Short Git failure summary.
        detail: String,
    },
}

/// Metadata snapshot of the working checkout at save time.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorktreeSnapshot {
    /// Active non-default branch name (`None` when detached or on the repository default branch).
    pub branch: Option<String>,
    /// Current `HEAD` commit SHA, if any.
    pub head: Option<String>,
}

/// Returns a safe single Git ref component for an issue key (e.g. `ENG-123`).
pub fn sanitize_ref_component(issue: &str) -> String {
    let mut out = String::with_capacity(issue.len());
    let mut prev_dot = false;
    for ch in issue.trim().chars() {
        let mapped = if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            ch
        } else {
            '-'
        };
        if mapped == '.' && prev_dot {
            continue;
        }
        prev_dot = mapped == '.';
        out.push(mapped);
    }
    let mut cleaned = out.trim_matches(['.', '-', '/']).to_owned();
    while cleaned.ends_with(".lock") {
        let new_len = cleaned.len().saturating_sub(5);
        cleaned.truncate(new_len);
        cleaned = cleaned.trim_matches(['.', '-', '/']).to_owned();
    }
    if cleaned.is_empty() {
        "unnamed".to_owned()
    } else {
        cleaned
    }
}

/// Formats `<prefix>/<sanitized-issue>`, falling back to [`DEFAULT_REF_PREFIX`] when `prefix`
/// is blank or trimmed empty.
pub fn ref_for_issue(prefix: Option<&str>, issue: &str) -> String {
    let normalized = prefix
        .map(str::trim)
        .map(|s| s.trim_end_matches('/'))
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_REF_PREFIX);
    format!("{normalized}/{}", sanitize_ref_component(issue))
}

/// Derives the sibling out-of-band WIP commit ref for `ref_name` (`<prefix>-wip/<key>`).
pub fn wip_ref_for(ref_name: &str) -> String {
    let trimmed = ref_name.trim_end_matches('/');
    match trimmed.rsplit_once('/') {
        Some((prefix, key)) => format!("{prefix}-wip/{key}"),
        None => format!("{trimmed}-wip"),
    }
}

/// Returns true when `path` names a secret-bearing file pattern (`.env`, `.env.*`, `.pem`, `.key`,
/// `.p12`, `.pfx`) that must never be snapshotted into a WIP commit.
pub fn is_sensitive_path(path: &Path) -> bool {
    if let Some(name) = path.file_name().and_then(OsStr::to_str) {
        let lower = name.to_ascii_lowercase();
        if lower == ".env" || lower.starts_with(".env.") {
            return true;
        }
    }
    if let Some(ext) = path.extension().and_then(OsStr::to_str) {
        let lower = ext.to_ascii_lowercase();
        if matches!(lower.as_str(), "pem" | "key" | "p12" | "pfx") {
            return true;
        }
    }
    false
}

/// Resolves the top-level Git working tree containing `start`.
pub fn discover_repo_root(launcher: &Launcher, start: &Path) -> Option<PathBuf> {
    let output = git_run(
        launcher,
        start,
        &["rev-parse", "--show-toplevel"],
        &[],
        None,
        LOCAL_TIMEOUT,
    )
    .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!path.is_empty()).then(|| PathBuf::from(path))
}

/// Captures active branch (excluding the repository default branch) and `HEAD` SHA.
pub fn inspect_worktree(
    launcher: &Launcher,
    repo: &Path,
    remote: Option<&str>,
) -> WorktreeSnapshot {
    let default_branch = detect_default_branch(launcher, repo, remote);
    let branch = git_stdout(
        launcher,
        repo,
        &["symbolic-ref", "--quiet", "--short", "HEAD"],
    )
    .ok()
    .map(|s| s.trim().to_owned())
    .filter(|b| !b.is_empty() && !is_default_branch(b, default_branch.as_deref()));
    let head = local_ref_commit(launcher, repo, "HEAD").ok().flatten();
    WorktreeSnapshot { branch, head }
}

impl GitStore {
    /// Creates a store targeting `ref_name` in `repo`.
    pub fn new(repo: PathBuf, ref_name: String, remote: Option<String>) -> Self {
        Self {
            repo,
            ref_name,
            remote,
            observed: RefPair::default(),
            remote_at_load: None,
        }
    }

    /// Loads persisted devlog state from `self.ref_name`, fetching and reconciling against
    /// `self.remote` first when configured.
    ///
    /// Returns `Ok(None)` when neither remote nor local ref exists yet, and returns `Err` when
    /// the ref exists with missing or corrupt `state.json`.
    pub fn load_from_ref(&mut self, launcher: &Launcher) -> Result<Option<LoadedDevlog>, GitError> {
        // update-ref's line protocol requires ordinary, fully qualified refnames.
        git_checked(launcher, &self.repo, &["check-ref-format", &self.ref_name])?;
        let local = self.local_refs(launcher)?;
        self.observed = local.clone();
        self.remote_at_load = None;
        if let Some(remote) = self.active_remote(launcher) {
            match self.fetch_refs(launcher, &remote) {
                Ok(fetched) => {
                    self.observed = self.reconcile(launcher, &remote, &local, &fetched)?;
                    self.remote_at_load = Some(fetched);
                }
                Err(err) if local.devlog.is_some() || local.wip.is_some() => {
                    warn!("devlog: using local handoff after remote fetch failed: {err}");
                }
                Err(err) => return Err(err),
            }
        }

        let loaded = self
            .observed
            .devlog
            .as_ref()
            .map(|commit| {
                let state_bytes = read_tree_blob(launcher, &self.repo, commit, "state.json")?
                    .ok_or_else(|| GitError::MissingState(self.ref_name.clone()))?;
                let state =
                    serde_json::from_slice(&state_bytes).map_err(|source| GitError::Json {
                        context: format!("parse {}:state.json", self.ref_name),
                        source,
                    })?;
                Ok::<_, GitError>(LoadedDevlog {
                    state,
                    commit: commit.clone(),
                })
            })
            .transpose()?;
        // Keep the last usable local pair if the advertised devlog cannot be read.
        self.update_local(launcher, &local, &self.observed)?;
        Ok(loaded)
    }

    pub(crate) fn checkout_is_dirty(&self, launcher: &Launcher) -> Result<bool, GitError> {
        Ok(
            !git_stdout(launcher, &self.repo, &["status", "--porcelain=v1"])?
                .trim()
                .is_empty(),
        )
    }

    /// Restores the saved checkout when the working tree is clean, then applies the reconciled
    /// WIP commit as unstaged edits.
    pub fn restore_checkout_if_clean(
        &self,
        launcher: &Launcher,
        saved_branch: Option<&str>,
        saved_head: Option<&str>,
        wip_oid: Option<&str>,
    ) -> Result<RestoreStatus, GitError> {
        let active_remote = self.active_remote(launcher);
        if saved_branch.is_none() && saved_head.is_none() && wip_oid.is_none() {
            return Ok(RestoreStatus::CleanNoWip);
        }

        let default_branch = detect_default_branch(launcher, &self.repo, active_remote.as_deref());
        let current = git_stdout(
            launcher,
            &self.repo,
            &["symbolic-ref", "--quiet", "--short", "HEAD"],
        )
        .ok();
        let current = current.as_deref().map(str::trim).filter(|b| !b.is_empty());
        let saved_branch = saved_branch.map(str::trim).filter(|b| !b.is_empty());
        if let Some(branch) = current
            && Some(branch) != saved_branch
            && !is_default_branch(branch, default_branch.as_deref())
        {
            return Ok(RestoreStatus::SkippedCheckout {
                wip_commit: wip_oid.map(str::to_owned),
                detail: format!("checkout is on unrelated branch `{branch}`"),
            });
        }

        if checkout_in_progress(launcher, &self.repo)? {
            return Ok(RestoreStatus::SkippedCheckout {
                wip_commit: wip_oid.map(str::to_owned),
                detail: "checkout already has a Git operation in progress".to_owned(),
            });
        }

        if self.checkout_is_dirty(launcher)? {
            return Ok(RestoreStatus::SkippedDirty {
                has_wip: wip_oid.is_some(),
            });
        }

        if let Err(err) = switch_to_saved_checkout(
            launcher,
            &self.repo,
            active_remote.as_deref(),
            saved_branch.filter(|branch| !is_default_branch(branch, default_branch.as_deref())),
            saved_head,
            current,
        ) {
            return Ok(RestoreStatus::SkippedCheckout {
                wip_commit: wip_oid.map(str::to_owned),
                detail: err.to_string(),
            });
        }

        let Some(oid) = wip_oid else {
            return Ok(RestoreStatus::CleanNoWip);
        };

        cherry_pick_wip_unstaged(launcher, &self.repo, oid)
    }

    /// Captures dirty tracked, untracked, binary, and deleted workspace changes (excluding
    /// sensitive paths and files containing detected secrets) as an out-of-band Git WIP commit.
    pub fn save_wip_commit(
        &self,
        launcher: &Launcher,
        secrets: Option<&Secrets>,
    ) -> Result<Option<SavedWip>, GitError> {
        let status_out = git_run(
            launcher,
            &self.repo,
            &["status", "--porcelain=v1", "-z", "-uall"],
            &[],
            None,
            LOCAL_TIMEOUT,
        )?;
        if !status_out.status.success() {
            return Err(GitError::CommandFailed {
                args: "status --porcelain=v1 -z -uall".to_owned(),
                stderr: String::from_utf8_lossy(&status_out.stderr)
                    .trim()
                    .to_owned(),
            });
        }
        if status_out.stdout.is_empty() {
            return Ok(None);
        }

        let partitioned = partition_wip_paths(&self.repo, &status_out.stdout, secrets);
        if partitioned.included_existing.is_empty() && partitioned.included_deleted.is_empty() {
            if !partitioned.skipped_files.is_empty() {
                warn!(
                    "devlog: omitted all {} WIP file(s) due to sensitive patterns or secrets: {}",
                    partitioned.skipped_files.len(),
                    partitioned.skipped_files.join(", ")
                );
            }
            return Ok(None);
        }

        let git_dir = resolve_git_dir(launcher, &self.repo)?;
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_index = git_dir.join(format!("rig-devlog-index-{}-{id}", std::process::id()));
        if temp_index.exists() {
            let _ = fs::remove_file(&temp_index);
        }
        let _guard = TempFileGuard(temp_index.clone());

        let head_oid = local_ref_commit(launcher, &self.repo, "HEAD")?;
        let env_pairs = [("GIT_INDEX_FILE", temp_index.as_os_str())];
        if head_oid.is_some() {
            git_checked_env(launcher, &self.repo, &["read-tree", "HEAD"], &env_pairs)?;
        }

        stage_wip_paths(
            launcher,
            &self.repo,
            &env_pairs,
            &partitioned.included_existing,
            &partitioned.included_deleted,
        )?;

        let tree_out = git_run(
            launcher,
            &self.repo,
            &["write-tree"],
            &env_pairs,
            None,
            LOCAL_TIMEOUT,
        )?;
        if !tree_out.status.success() {
            return Err(GitError::CommandFailed {
                args: "write-tree".to_owned(),
                stderr: String::from_utf8_lossy(&tree_out.stderr).trim().to_owned(),
            });
        }
        let tree_oid = String::from_utf8_lossy(&tree_out.stdout).trim().to_owned();

        if let Some(head_tree) = head_tree_oid(launcher, &self.repo)?
            && head_tree == tree_oid
        {
            if !partitioned.skipped_files.is_empty() {
                warn!(
                    "devlog: omitted {} WIP file(s) ({}), leaving no tree delta against HEAD",
                    partitioned.skipped_files.len(),
                    partitioned.skipped_files.join(", ")
                );
            }
            return Ok(None);
        }

        if !partitioned.skipped_files.is_empty() {
            warn!(
                "devlog: omitted {} sensitive/secret WIP file(s): {}",
                partitioned.skipped_files.len(),
                partitioned.skipped_files.join(", ")
            );
        }

        let commit = create_commit(
            launcher,
            &self.repo,
            &tree_oid,
            head_oid.as_deref(),
            "rig-devlog: wip snapshot",
        )?;
        Ok(Some(SavedWip {
            commit,
            skipped_files: partitioned.skipped_files,
        }))
    }

    /// Writes `devlog.md` and `state.json` to `self.ref_name` using pure Git plumbing and pushes
    /// to `self.remote` when configured.
    pub fn save_to_ref(
        &self,
        launcher: &Launcher,
        state: &DevlogState,
        wip: Option<&str>,
    ) -> Result<SavedDevlog, GitError> {
        self.clone().checkpoint(launcher, state, wip)
    }

    pub(crate) fn checkpoint(
        &mut self,
        launcher: &Launcher,
        state: &DevlogState,
        wip: Option<&str>,
    ) -> Result<SavedDevlog, GitError> {
        let state_json = serde_json::to_vec_pretty(state).map_err(|source| GitError::Json {
            context: "encode state.json".to_owned(),
            source,
        })?;
        let devlog_md = render_devlog_md(state).into_bytes();

        let devlog_blob = hash_blob(launcher, &self.repo, &devlog_md)?;
        let state_blob = hash_blob(launcher, &self.repo, &state_json)?;

        let tree_spec =
            format!("100644 blob {devlog_blob}\tdevlog.md\n100644 blob {state_blob}\tstate.json\n");
        let tree = run_git_stdin(launcher, &self.repo, &["mktree"], tree_spec.as_bytes())?;

        let mut parents = Vec::new();
        parents.extend(self.observed.devlog.as_deref());
        // The saved code must remain fetchable even if the issue branch was never pushed.
        if state
            .runs
            .last()
            .is_some_and(|run| run.outcome.should_capture_wip())
            && let Some(head) = state.head.as_deref()
        {
            parents.push(head);
        }
        let commit = create_commit(launcher, &self.repo, &tree, parents, &commit_message(state))?;
        let next = RefPair {
            devlog: Some(commit.clone()),
            wip: wip.map(str::to_owned),
        };
        let remote = self.active_remote(launcher);
        if let Err(err) = self.update_local(launcher, &self.observed, &next) {
            return Err(self.retain_failed(launcher, &next, remote.as_deref(), err)?);
        }
        self.observed = next;
        let pushed = if self.remote.is_some() {
            let delivery = match (remote.as_deref(), self.remote_at_load.as_ref()) {
                (Some(name), Some(expected)) => {
                    self.push_pair(launcher, name, expected, &self.observed)
                }
                _ => Err(GitError::CommandFailed {
                    args: "push".into(),
                    stderr: "the configured remote or its startup ref versions are unavailable"
                        .into(),
                }),
            };
            if let Err(err) = delivery {
                return Err(self.retain_failed(
                    launcher,
                    &self.observed,
                    remote.as_deref(),
                    err,
                )?);
            }
            self.remote_at_load = Some(self.observed.clone());
            true
        } else {
            false
        };
        let url = pushed.then(|| self.blob_url(launcher, &commit)).flatten();
        Ok(SavedDevlog {
            commit,
            url,
            pushed,
        })
    }

    fn local_refs(&self, launcher: &Launcher) -> Result<RefPair, GitError> {
        let wip = wip_ref_for(&self.ref_name);
        Ok(RefPair {
            devlog: local_ref_commit(launcher, &self.repo, &self.ref_name)?,
            wip: local_ref_commit(launcher, &self.repo, &wip)?,
        })
    }

    fn fetch_refs(&self, launcher: &Launcher, remote: &str) -> Result<RefPair, GitError> {
        let wip_ref = wip_ref_for(&self.ref_name);
        let listed = git_remote(
            launcher,
            &self.repo,
            &["ls-remote", "--refs", remote, &self.ref_name, &wip_ref],
        )?;
        let mut fetched = RefPair::default();
        for (oid, name) in listed.lines().filter_map(|line| line.split_once('\t')) {
            if name == self.ref_name {
                fetched.devlog = Some(oid.to_owned());
            } else if name == wip_ref {
                fetched.wip = Some(oid.to_owned());
            }
        }
        let mut args = vec![
            "fetch",
            "--quiet",
            "--no-tags",
            "--no-write-fetch-head",
            remote,
        ];
        args.extend(fetched.devlog.as_deref());
        args.extend(fetched.wip.as_deref());
        if fetched != RefPair::default() {
            git_remote(launcher, &self.repo, &args)?;
        }
        Ok(fetched)
    }

    fn reconcile(
        &self,
        launcher: &Launcher,
        remote_name: &str,
        local: &RefPair,
        remote: &RefPair,
    ) -> Result<RefPair, GitError> {
        if local == remote || remote == &RefPair::default() {
            return Ok(local.clone());
        }
        if let (Some(here), Some(there)) = (&local.devlog, &remote.devlog)
            && here != there
        {
            if git_is_ancestor(launcher, &self.repo, there, here) {
                return Ok(local.clone());
            }
            if !git_is_ancestor(launcher, &self.repo, here, there) {
                let recovery = self.retain(launcher, local)?;
                self.publish_recovery(launcher, remote_name, &recovery)?;
                warn!(
                    "devlog: divergent local handoff retained at {}",
                    recovery.join(" ")
                );
            }
        } else if local.devlog == remote.devlog && local.wip.is_some() && local.wip != remote.wip {
            // Legacy WIP commits can be siblings even when created by consecutive local runs.
            if remote.wip.is_some() {
                let recovery = self.retain(launcher, remote)?;
                self.publish_recovery(launcher, remote_name, &recovery)?;
                warn!(
                    "devlog: retained alternate remote WIP at {}",
                    recovery.join(" ")
                );
            }
            return Ok(local.clone());
        }
        if local.devlog.is_some() && remote.devlog.is_none() {
            let recovery = self.retain(launcher, remote)?;
            self.publish_recovery(launcher, remote_name, &recovery)?;
            return Ok(local.clone());
        }
        Ok(remote.clone())
    }

    fn update_local(
        &self,
        launcher: &Launcher,
        old: &RefPair,
        new: &RefPair,
    ) -> Result<(), GitError> {
        let wip_ref = wip_ref_for(&self.ref_name);
        let mut commands = String::new();
        for (name, before, after) in [
            (&self.ref_name, &old.devlog, &new.devlog),
            (&wip_ref, &old.wip, &new.wip),
        ] {
            let line = match (before, after) {
                (Some(old), Some(new)) if old == new => format!("verify {name} {old}"),
                (Some(old), Some(new)) => format!("update {name} {new} {old}"),
                (None, Some(new)) => format!("create {name} {new}"),
                (Some(old), None) => format!("delete {name} {old}"),
                (None, None) => format!("verify {name}"),
            };
            commands.push_str(&line);
            commands.push('\n');
        }
        run_git_stdin(
            launcher,
            &self.repo,
            &["update-ref", "--stdin"],
            commands.as_bytes(),
        )
        .map(|_| ())
    }

    fn push_pair(
        &self,
        launcher: &Launcher,
        remote: &str,
        old: &RefPair,
        new: &RefPair,
    ) -> Result<(), GitError> {
        let wip_ref = wip_ref_for(&self.ref_name);
        let lease = format!(
            "--force-with-lease={}:{}",
            self.ref_name,
            old.devlog.as_deref().unwrap_or("")
        );
        let wip_lease = format!(
            "--force-with-lease={wip_ref}:{}",
            old.wip.as_deref().unwrap_or("")
        );
        let devlog = format!("{}:{}", new.devlog.as_deref().unwrap_or(""), self.ref_name);
        let wip = format!("{}:{wip_ref}", new.wip.as_deref().unwrap_or(""));
        git_remote(
            launcher,
            &self.repo,
            &[
                "push", "--atomic", "--quiet", &lease, &wip_lease, remote, &devlog, &wip,
            ],
        )
        .map(|_| ())
    }

    fn retain(&self, launcher: &Launcher, pair: &RefPair) -> Result<Vec<String>, GitError> {
        let mut names = Vec::new();
        for oid in [&pair.devlog, &pair.wip].into_iter().flatten() {
            let name = format!("refs/rig/devlog-recovery/{oid}");
            git_checked(launcher, &self.repo, &["update-ref", &name, oid])?;
            names.push(name);
        }
        Ok(names)
    }

    fn publish_recovery(
        &self,
        launcher: &Launcher,
        remote: &str,
        refs: &[String],
    ) -> Result<(), GitError> {
        let mut args = vec!["push", "--quiet", "--atomic", remote];
        args.extend(refs.iter().map(String::as_str));
        git_remote(launcher, &self.repo, &args).map(|_| ())
    }

    fn retain_failed(
        &self,
        launcher: &Launcher,
        pair: &RefPair,
        remote: Option<&str>,
        cause: GitError,
    ) -> Result<GitError, GitError> {
        let refs = self.retain(launcher, pair)?;
        let location = remote
            .filter(|name| self.publish_recovery(launcher, name, &refs).is_ok())
            .map_or_else(|| self.repo.display().to_string(), str::to_owned);
        Ok(GitError::Handoff {
            recovery: format!("{location}: {}", refs.join(" ")),
            detail: cause.to_string(),
        })
    }

    fn active_remote(&self, launcher: &Launcher) -> Option<String> {
        let remote = self.remote.as_deref()?.trim();
        if remote.is_empty() {
            return None;
        }
        let remotes = git_stdout(launcher, &self.repo, &["remote"]).ok()?;
        remotes
            .lines()
            .map(str::trim)
            .any(|name| name == remote)
            .then(|| remote.to_owned())
    }

    fn blob_url(&self, launcher: &Launcher, commit: &str) -> Option<String> {
        let remote = self.active_remote(launcher)?;
        let config_key = format!("remote.{remote}.url");
        let slug = git_stdout(launcher, &self.repo, &["config", "--get", &config_key])
            .ok()
            .and_then(|url| parse_github_slug(url.trim()))
            .or_else(|| {
                git_stdout(launcher, &self.repo, &["remote", "get-url", &remote])
                    .ok()
                    .and_then(|url| parse_github_slug(url.trim()))
            })?;
        Some(format!("https://github.com/{slug}/blob/{commit}/devlog.md"))
    }
}

/// Parses `owner/repo` or GitHub HTTPS and SSH remote URLs into `owner/repo`.
pub fn parse_github_slug(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = if let Some(after) = trimmed.strip_prefix("https://github.com/") {
        after
    } else if let Some(after) = trimmed.strip_prefix("http://github.com/") {
        after
    } else if let Some(after) = trimmed.strip_prefix("ssh://git@github.com/") {
        after
    } else if let Some(after) = trimmed.strip_prefix("git@github.com:") {
        after
    } else if let Some(after) = trimmed.strip_prefix("github.com/") {
        after
    } else if !trimmed.contains("://") && !trimmed.contains(':') {
        trimmed
    } else {
        return None;
    };

    let clean = rest.strip_suffix(".git").unwrap_or(rest);
    let mut parts = clean.split('/');
    let owner = parts.next()?.trim();
    let repo = parts.next()?.trim();
    if owner.is_empty() || repo.is_empty() || parts.next().is_some() {
        return None;
    }
    Some(format!("{owner}/{repo}"))
}

fn checkout_in_progress(launcher: &Launcher, repo: &Path) -> Result<bool, GitError> {
    let paths = git_stdout(
        launcher,
        repo,
        &[
            "rev-parse",
            "--path-format=absolute",
            "--git-path",
            "CHERRY_PICK_HEAD",
            "--git-path",
            "MERGE_HEAD",
            "--git-path",
            "REVERT_HEAD",
            "--git-path",
            "rebase-apply",
            "--git-path",
            "rebase-merge",
            "--git-path",
            "sequencer",
        ],
    )?;
    Ok(paths.lines().any(|path| Path::new(path).exists()))
}

fn switch_to_saved_checkout(
    launcher: &Launcher,
    repo: &Path,
    remote: Option<&str>,
    branch: Option<&str>,
    saved_head: Option<&str>,
    current_branch: Option<&str>,
) -> Result<(), GitError> {
    let local_ref = branch.map(|branch| format!("refs/heads/{branch}"));
    if let Some(local_ref) = local_ref.as_deref() {
        git_checked(launcher, repo, &["check-ref-format", local_ref])?;
    }
    let tracking = if let (Some(branch), Some(local_ref), Some(remote)) =
        (branch, local_ref.as_deref(), remote)
    {
        let _ = git_remote(
            launcher,
            repo,
            &[
                "fetch",
                "--quiet",
                "--no-tags",
                "--no-write-fetch-head",
                "--",
                remote,
                local_ref,
            ],
        );
        local_ref_commit(launcher, repo, &format!("refs/remotes/{remote}/{branch}"))?
    } else {
        None
    };

    let saved = saved_head
        .map(|oid| {
            let valid_oid =
                matches!(oid.len(), 40 | 64) && oid.bytes().all(|b| b.is_ascii_hexdigit());
            let mut commit = if valid_oid {
                local_ref_commit(launcher, repo, oid)?
            } else {
                None
            };
            if valid_oid
                && commit.is_none()
                && let Some(remote) = remote
            {
                let _ = git_remote(
                    launcher,
                    repo,
                    &[
                        "fetch",
                        "--quiet",
                        "--no-tags",
                        "--no-write-fetch-head",
                        "--",
                        remote,
                        oid,
                    ],
                );
                commit = local_ref_commit(launcher, repo, oid)?;
            }
            commit.ok_or_else(|| GitError::CommandFailed {
                args: "restore workspace".to_owned(),
                stderr: "saved workspace commit is unavailable".to_owned(),
            })
        })
        .transpose()?;

    let (Some(branch), Some(local_ref)) = (branch, local_ref) else {
        if let Some(saved) = saved.as_deref()
            && !git_is_ancestor(launcher, repo, saved, "HEAD")
        {
            return git_checked(launcher, repo, &["switch", "--detach", saved]);
        }
        return Ok(());
    };

    let local = local_ref_commit(launcher, repo, &local_ref)?;

    let base = saved
        .as_deref()
        .or(local.as_deref())
        .or(tracking.as_deref())
        .ok_or_else(|| GitError::CommandFailed {
            args: "restore workspace".to_owned(),
            stderr: format!("saved branch `{branch}` is unavailable"),
        })?;
    let mut target = base;
    for candidate in [tracking.as_deref(), local.as_deref()]
        .into_iter()
        .flatten()
    {
        if git_is_ancestor(launcher, repo, target, candidate) {
            target = candidate;
        }
    }

    if let Some(local) = local.as_deref() {
        if !git_is_ancestor(launcher, repo, local, target) {
            return Err(GitError::CommandFailed {
                args: "restore workspace".to_owned(),
                stderr: format!("local branch `{branch}` diverges from the saved workspace"),
            });
        }
        if current_branch != Some(branch) {
            git_checked(launcher, repo, &["switch", "--", branch])?;
        }
        if local != target {
            git_checked(launcher, repo, &["merge", "--ff-only", target])?;
        }
        return Ok(());
    }

    if let Some(remote) = remote
        && tracking.as_deref() == Some(target)
    {
        let upstream = format!("refs/remotes/{remote}/{branch}");
        return git_checked(
            launcher,
            repo,
            &["switch", "-c", branch, "--track", &upstream],
        );
    }
    git_checked(launcher, repo, &["switch", "-c", branch, target])
}

fn cherry_pick_wip_unstaged(
    launcher: &Launcher,
    repo: &Path,
    wip_oid: &str,
) -> Result<RestoreStatus, GitError> {
    if local_ref_commit(launcher, repo, "HEAD")?.is_none() {
        return Ok(RestoreStatus::WipConflict {
            wip_commit: wip_oid.to_owned(),
            detail: "repository has no HEAD commit yet".to_owned(),
        });
    }

    let result = git_run(
        launcher,
        repo,
        &[
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "user.name=rig-devlog",
            "-c",
            "user.email=rig-devlog@local",
            "cherry-pick",
            "--no-commit",
            "--strategy=ort",
            wip_oid,
        ],
        &[],
        None,
        LOCAL_TIMEOUT,
    );
    let out = match result {
        Ok(out) => out,
        Err(err) => {
            abort_wip_cherry_pick(launcher, repo)?;
            return Ok(RestoreStatus::WipConflict {
                wip_commit: wip_oid.to_owned(),
                detail: err.to_string(),
            });
        }
    };
    if out.status.success() {
        git_checked(launcher, repo, &["reset", "--quiet", "HEAD"])?;
        return Ok(RestoreStatus::Restored {
            wip_commit: wip_oid.to_owned(),
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let unmerged =
        git_stdout(launcher, repo, &["diff", "--name-only", "--diff-filter=U"]).unwrap_or_default();
    let is_empty_pick = unmerged.trim().is_empty()
        && (stdout.contains("The previous cherry-pick is now empty")
            || stderr.contains("The previous cherry-pick is now empty")
            || stdout.contains("nothing to commit")
            || stderr.contains("nothing to commit"));

    abort_wip_cherry_pick(launcher, repo)?;
    if is_empty_pick {
        return Ok(RestoreStatus::CleanNoWip);
    }

    let detail = if !stderr.trim().is_empty() {
        stderr.trim().to_owned()
    } else if !stdout.trim().is_empty() {
        stdout.trim().to_owned()
    } else {
        "cherry-pick exited with conflict".to_owned()
    };
    Ok(RestoreStatus::WipConflict {
        wip_commit: wip_oid.to_owned(),
        detail,
    })
}

fn abort_wip_cherry_pick(launcher: &Launcher, repo: &Path) -> Result<(), GitError> {
    let _ = git_run(
        launcher,
        repo,
        &["cherry-pick", "--abort"],
        &[],
        None,
        LOCAL_TIMEOUT,
    );
    // `cherry-pick --no-commit` skips writing `CHERRY_PICK_HEAD`, so `--abort` fails to clean up
    // conflict markers or staged files; resetting to HEAD is safe here because the caller verified
    // the checkout was clean before invoking `cherry-pick`.
    git_checked(launcher, repo, &["reset", "--hard", "HEAD"])
}

fn detect_default_branch(launcher: &Launcher, repo: &Path, remote: Option<&str>) -> Option<String> {
    if let Some(remote) = remote {
        let remote_head = format!("refs/remotes/{remote}/HEAD");
        if let Ok(sym) = git_stdout(
            launcher,
            repo,
            &["symbolic-ref", "--quiet", "--short", &remote_head],
        ) {
            let trimmed = sym.trim();
            let prefix = format!("{remote}/");
            if let Some(stripped) = trimmed.strip_prefix(&prefix)
                && !stripped.is_empty()
            {
                return Some(stripped.to_owned());
            }
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    for candidate in ["main", "master"] {
        if git_ref_exists(launcher, repo, &format!("refs/heads/{candidate}")) {
            return Some(candidate.to_owned());
        }
        if let Some(remote) = remote
            && git_ref_exists(
                launcher,
                repo,
                &format!("refs/remotes/{remote}/{candidate}"),
            )
        {
            return Some(candidate.to_owned());
        }
    }
    None
}

fn is_default_branch(branch: &str, default_branch: Option<&str>) -> bool {
    default_branch.map_or(matches!(branch, "main" | "master"), |default| {
        branch == default
    })
}

struct WipPartition {
    included_existing: Vec<String>,
    included_deleted: Vec<String>,
    skipped_files: Vec<String>,
}

fn partition_wip_paths(repo: &Path, porcelain_z: &[u8], secrets: Option<&Secrets>) -> WipPartition {
    let mut existing = Vec::new();
    let mut deleted = Vec::new();
    let mut skipped = Vec::new();

    let mut entries = porcelain_z.split(|&b| b == 0).filter(|s| !s.is_empty());
    while let Some(entry) = entries.next() {
        let Some(entry_str) = std::str::from_utf8(entry).ok() else {
            continue;
        };
        let Some((xy, first_path)) = parse_porcelain_entry(entry_str) else {
            continue;
        };
        let is_rename_or_copy = xy.starts_with(['R', 'C']) || xy.ends_with(['R', 'C']);
        classify_wip_path(
            repo,
            first_path,
            secrets,
            &mut existing,
            &mut deleted,
            &mut skipped,
        );
        if is_rename_or_copy
            && let Some(old_bytes) = entries.next()
            && let Ok(old_path) = std::str::from_utf8(old_bytes)
        {
            classify_wip_path(
                repo,
                old_path,
                secrets,
                &mut existing,
                &mut deleted,
                &mut skipped,
            );
        }
    }

    WipPartition {
        included_existing: existing,
        included_deleted: deleted,
        skipped_files: skipped,
    }
}

fn parse_porcelain_entry(entry: &str) -> Option<(&str, &str)> {
    let (xy, rest) = entry.split_at_checked(2)?;
    let path = rest.strip_prefix(' ')?;
    (!path.is_empty()).then_some((xy, path))
}

fn classify_wip_path(
    repo: &Path,
    rel: &str,
    secrets: Option<&Secrets>,
    existing: &mut Vec<String>,
    deleted: &mut Vec<String>,
    skipped: &mut Vec<String>,
) {
    let rel_path = Path::new(rel);
    let full = repo.join(rel_path);
    let meta = match fs::symlink_metadata(&full) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            push_unique_path(deleted, rel);
            return;
        }
        Err(_) => {
            push_unique_path(skipped, rel);
            return;
        }
    };

    if meta.is_dir() {
        return;
    }
    if is_sensitive_path(rel_path) {
        push_unique_path(skipped, rel);
        return;
    }
    if meta.is_file() {
        match fs::read(&full) {
            Ok(bytes) if !contains_secret(&bytes, secrets) => {}
            _ => {
                push_unique_path(skipped, rel);
                return;
            }
        }
    }

    push_unique_path(existing, rel);
}

fn push_unique_path(target: &mut Vec<String>, path: &str) {
    if !target.iter().any(|existing| existing == path) {
        target.push(path.to_owned());
    }
}

fn stage_wip_paths(
    launcher: &Launcher,
    repo: &Path,
    env: &[(&str, &OsStr)],
    existing: &[String],
    deleted: &[String],
) -> Result<(), GitError> {
    for chunk in existing.chunks(PATH_CHUNK_SIZE) {
        let mut args: Vec<&str> = Vec::with_capacity(chunk.len() + 4);
        args.extend(["--literal-pathspecs", "add", "-f", "--"]);
        args.extend(chunk.iter().map(String::as_str));
        git_checked_env(launcher, repo, &args, env)?;
    }
    for chunk in deleted.chunks(PATH_CHUNK_SIZE) {
        let mut args: Vec<&str> = Vec::with_capacity(chunk.len() + 5);
        args.extend([
            "--literal-pathspecs",
            "rm",
            "--cached",
            "--ignore-unmatch",
            "--",
        ]);
        args.extend(chunk.iter().map(String::as_str));
        git_checked_env(launcher, repo, &args, env)?;
    }
    Ok(())
}

fn resolve_git_dir(launcher: &Launcher, repo: &Path) -> Result<PathBuf, GitError> {
    let raw = git_stdout(launcher, repo, &["rev-parse", "--git-dir"])?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(GitError::CommandFailed {
            args: "rev-parse --git-dir".to_owned(),
            stderr: "empty git-dir output".to_owned(),
        });
    }
    let path = PathBuf::from(trimmed);
    Ok(if path.is_absolute() {
        path
    } else {
        repo.join(path)
    })
}

fn head_tree_oid(launcher: &Launcher, repo: &Path) -> Result<Option<String>, GitError> {
    let out = git_run(
        launcher,
        repo,
        &["rev-parse", "--verify", "--quiet", "HEAD^{tree}"],
        &[],
        None,
        LOCAL_TIMEOUT,
    )?;
    if !out.status.success() {
        return Ok(None);
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    Ok((!sha.is_empty()).then_some(sha))
}

fn commit_message(state: &DevlogState) -> String {
    let issue = state.issue.as_deref().unwrap_or("session");
    let run = state.runs.last().map_or(0, |r| r.run);
    let outcome = state.runs.last().map_or("update", |r| r.outcome.label());
    format!("devlog({issue}): run {run} ({outcome})")
}

fn hash_blob(launcher: &Launcher, repo: &Path, content: &[u8]) -> Result<String, GitError> {
    run_git_stdin(launcher, repo, &["hash-object", "-w", "--stdin"], content)
}

fn create_commit<'a>(
    launcher: &Launcher,
    repo: &Path,
    tree: &str,
    parents: impl IntoIterator<Item = &'a str>,
    message: &str,
) -> Result<String, GitError> {
    let mut args = vec!["commit-tree", tree];
    for parent in parents {
        args.extend(["-p", parent]);
    }
    args.extend(["-m", message]);
    let author_name = std::env::var_os("GIT_AUTHOR_NAME")
        .unwrap_or_else(|| OsStr::new("Rig Agent").to_os_string());
    let author_email = std::env::var_os("GIT_AUTHOR_EMAIL")
        .unwrap_or_else(|| OsStr::new("rig@noreply.localhost").to_os_string());
    let committer_name = std::env::var_os("GIT_COMMITTER_NAME")
        .unwrap_or_else(|| OsStr::new("Rig Agent").to_os_string());
    let committer_email = std::env::var_os("GIT_COMMITTER_EMAIL")
        .unwrap_or_else(|| OsStr::new("rig@noreply.localhost").to_os_string());
    let env = [
        ("GIT_AUTHOR_NAME", author_name.as_os_str()),
        ("GIT_AUTHOR_EMAIL", author_email.as_os_str()),
        ("GIT_COMMITTER_NAME", committer_name.as_os_str()),
        ("GIT_COMMITTER_EMAIL", committer_email.as_os_str()),
    ];
    let output = git_run(launcher, repo, &args, &env, None, LOCAL_TIMEOUT)?;
    if !output.status.success() {
        return Err(GitError::CommandFailed {
            args: "commit-tree".to_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn local_ref_commit(
    launcher: &Launcher,
    repo: &Path,
    ref_name: &str,
) -> Result<Option<String>, GitError> {
    let spec = format!("{ref_name}^{{commit}}");
    let output = git_run(
        launcher,
        repo,
        &["rev-parse", "--verify", "--quiet", &spec],
        &[],
        None,
        LOCAL_TIMEOUT,
    )?;
    if !output.status.success() {
        return Ok(None);
    }
    let sha = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    Ok((!sha.is_empty()).then_some(sha))
}

fn git_ref_exists(launcher: &Launcher, repo: &Path, ref_name: &str) -> bool {
    git_run(
        launcher,
        repo,
        &["show-ref", "--verify", "--quiet", ref_name],
        &[],
        None,
        LOCAL_TIMEOUT,
    )
    .is_ok_and(|out| out.status.success())
}

fn git_is_ancestor(launcher: &Launcher, repo: &Path, ancestor: &str, descendant: &str) -> bool {
    git_run(
        launcher,
        repo,
        &["merge-base", "--is-ancestor", ancestor, descendant],
        &[],
        None,
        LOCAL_TIMEOUT,
    )
    .is_ok_and(|out| out.status.success())
}

fn read_tree_blob(
    launcher: &Launcher,
    repo: &Path,
    ref_name: &str,
    file: &str,
) -> Result<Option<Vec<u8>>, GitError> {
    let spec = format!("{ref_name}:{file}");
    let exists = git_run(
        launcher,
        repo,
        &["cat-file", "-e", &spec],
        &[],
        None,
        LOCAL_TIMEOUT,
    )?;
    if !exists.status.success() {
        return Ok(None);
    }
    let out = git_run(
        launcher,
        repo,
        &["cat-file", "blob", &spec],
        &[],
        None,
        LOCAL_TIMEOUT,
    )?;
    if !out.status.success() {
        return Err(GitError::CommandFailed {
            args: format!("cat-file blob {spec}"),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        });
    }
    Ok(Some(out.stdout))
}

fn run_git_stdin(
    launcher: &Launcher,
    repo: &Path,
    args: &[&str],
    stdin_bytes: &[u8],
) -> Result<String, GitError> {
    let output = git_run(launcher, repo, args, &[], Some(stdin_bytes), LOCAL_TIMEOUT)?;
    if !output.status.success() {
        return Err(GitError::CommandFailed {
            args: args.join(" "),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn git_stdout(launcher: &Launcher, repo: &Path, args: &[&str]) -> Result<String, GitError> {
    git_output(launcher, repo, args, LOCAL_TIMEOUT)
}

fn git_remote(launcher: &Launcher, repo: &Path, args: &[&str]) -> Result<String, GitError> {
    git_output(launcher, repo, args, REMOTE_TIMEOUT)
}

fn git_output(
    launcher: &Launcher,
    repo: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<String, GitError> {
    let output = git_run(launcher, repo, args, &[], None, timeout)?;
    if !output.status.success() {
        return Err(GitError::CommandFailed {
            args: args.join(" "),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn git_checked(launcher: &Launcher, repo: &Path, args: &[&str]) -> Result<(), GitError> {
    let _ = git_stdout(launcher, repo, args)?;
    Ok(())
}

fn git_checked_env(
    launcher: &Launcher,
    repo: &Path,
    args: &[&str],
    env: &[(&str, &OsStr)],
) -> Result<(), GitError> {
    let output = git_run(launcher, repo, args, env, None, LOCAL_TIMEOUT)?;
    if !output.status.success() {
        return Err(GitError::CommandFailed {
            args: args.join(" "),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    Ok(())
}

fn git_run(
    launcher: &Launcher,
    repo: &Path,
    args: &[&str],
    env: &[(&str, &OsStr)],
    stdin: Option<&[u8]>,
    timeout: Duration,
) -> Result<std::process::Output, GitError> {
    let mut cmd = launcher.command("git");
    cmd.arg("-C")
        .arg(repo)
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0");
    for (key, val) in env {
        cmd.env(key, val);
    }
    let spawn = Spawn {
        stdin: stdin.map(<[u8]>::to_vec),
        ..Spawn::default()
    };
    Process::start(cmd, spawn)
        .and_then(|process| process.output(Some(timeout)))
        .map_err(|source| GitError::Spawn {
            args: args.join(" "),
            source,
        })
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let lock_name = format!("{}.lock", self.0.to_string_lossy());
        let _ = fs::remove_file(lock_name);
    }
}
