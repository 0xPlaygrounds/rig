//! Pure Git plumbing storage for out-of-band devlogs and Git WIP commits.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Output;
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
    for ch in issue.trim().chars() {
        match ch {
            '.' if out.ends_with('.') => continue,
            '-' | '_' | '.' => out.push(ch),
            ch if ch.is_ascii_alphanumeric() => out.push(ch),
            _ => out.push('-'),
        }
    }
    let mut cleaned = out.trim_matches(['.', '-']);
    while let Some(prefix) = cleaned.strip_suffix(".lock") {
        cleaned = prefix.trim_matches(['.', '-']);
    }
    if cleaned.is_empty() {
        "unnamed".to_owned()
    } else {
        cleaned.to_owned()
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
    path.file_name()
        .and_then(OsStr::to_str)
        .is_some_and(|name| {
            let lower = name.to_ascii_lowercase();
            lower == ".env" || lower.starts_with(".env.")
        })
        || path.extension().and_then(OsStr::to_str).is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "pem" | "key" | "p12" | "pfx"
            )
        })
}

/// Resolves the top-level Git working tree containing `start`.
pub fn discover_repo_root(launcher: &Launcher, start: &Path) -> Option<PathBuf> {
    Git::new(launcher, start)
        .value(&["rev-parse", "--show-toplevel"])
        .ok()?
        .map(PathBuf::from)
}

/// Captures active branch (excluding the repository default branch) and `HEAD` SHA.
pub fn inspect_worktree(
    launcher: &Launcher,
    repo: &Path,
    remote: Option<&str>,
) -> WorktreeSnapshot {
    let git = Git::new(launcher, repo);
    let default = git.default_branch(remote);
    let branch = git
        .symbolic_ref("HEAD")
        .filter(|b| !is_default_branch(b, default.as_deref()));
    let head = git.commit_oid("HEAD").ok().flatten();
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
        let git = Git::new(launcher, &self.repo);
        // update-ref's line protocol requires ordinary, fully qualified refnames.
        git.checked(&["check-ref-format", &self.ref_name])?;
        let local = RefPair {
            devlog: git.commit_oid(&self.ref_name)?,
            wip: git.commit_oid(&wip_ref_for(&self.ref_name))?,
        };
        self.observed = local.clone();
        self.remote_at_load = None;
        if let Some(remote) = self.active_remote(git) {
            match self.fetch_refs(git, remote) {
                Ok(fetched) => {
                    self.observed = git.reconcile(remote, &local, &fetched)?;
                    self.remote_at_load = Some(fetched);
                }
                Err(err) if local != RefPair::default() => {
                    warn!("devlog: using local handoff after remote fetch failed: {err}");
                }
                Err(err) => return Err(err),
            }
        }

        let loaded = if let Some(commit) = &self.observed.devlog {
            let spec = format!("{commit}:state.json");
            if !git.raw(&["cat-file", "-e", &spec], None)?.status.success() {
                return Err(GitError::MissingState(self.ref_name.clone()));
            }
            let bytes = git.checked(&["cat-file", "blob", &spec])?;
            let state = serde_json::from_slice(&bytes).map_err(|source| GitError::Json {
                context: format!("parse {}:state.json", self.ref_name),
                source,
            })?;
            Some(LoadedDevlog {
                state,
                commit: commit.clone(),
            })
        } else {
            None
        };
        // Keep the last usable local pair if the advertised devlog cannot be read.
        self.update_local(git, &local, &self.observed)?;
        Ok(loaded)
    }

    pub(crate) fn checkout_is_dirty(&self, launcher: &Launcher) -> Result<bool, GitError> {
        Ok(!Git::new(launcher, &self.repo)
            .text(&["status", "--porcelain=v1"])?
            .trim()
            .is_empty())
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
        let git = Git::new(launcher, &self.repo);
        let remote = self.active_remote(git);
        if saved_branch.is_none() && saved_head.is_none() && wip_oid.is_none() {
            return Ok(RestoreStatus::CleanNoWip);
        }
        let default = git.default_branch(remote);
        let current = git.symbolic_ref("HEAD");
        let saved_branch = saved_branch.map(str::trim).filter(|b| !b.is_empty());
        let skipped = |detail| RestoreStatus::SkippedCheckout {
            wip_commit: wip_oid.map(str::to_owned),
            detail,
        };
        if let Some(branch) = current.as_deref()
            && Some(branch) != saved_branch
            && !is_default_branch(branch, default.as_deref())
        {
            return Ok(skipped(format!(
                "checkout is on unrelated branch `{branch}`"
            )));
        }
        if git.checkout_in_progress()? {
            return Ok(skipped(
                "checkout already has a Git operation in progress".to_owned(),
            ));
        }
        if self.checkout_is_dirty(launcher)? {
            return Ok(RestoreStatus::SkippedDirty {
                has_wip: wip_oid.is_some(),
            });
        }
        let branch = saved_branch.filter(|branch| !is_default_branch(branch, default.as_deref()));
        if let Err(err) =
            git.switch_to_saved_checkout(remote, branch, saved_head, current.as_deref())
        {
            return Ok(skipped(err.to_string()));
        }
        match wip_oid {
            Some(oid) => git.cherry_pick_wip_unstaged(oid),
            None => Ok(RestoreStatus::CleanNoWip),
        }
    }

    /// Captures dirty tracked, untracked, binary, and deleted workspace changes (excluding
    /// sensitive paths and files containing detected secrets) as an out-of-band Git WIP commit.
    pub fn save_wip_commit(
        &self,
        launcher: &Launcher,
        secrets: Option<&Secrets>,
    ) -> Result<Option<SavedWip>, GitError> {
        let git = Git::new(launcher, &self.repo);
        let status = git.checked(&["status", "--porcelain=v1", "-z", "-uall"])?;
        let mut existing = Vec::new();
        let mut deleted = Vec::new();
        let mut skipped_files = Vec::new();
        for rel in porcelain_paths(&status) {
            let full = self.repo.join(rel);
            let paths = match fs::symlink_metadata(&full) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => &mut deleted,
                Err(_) => &mut skipped_files,
                Ok(meta) if meta.is_dir() => continue,
                Ok(_) if is_sensitive_path(Path::new(rel)) => &mut skipped_files,
                Ok(meta) if !meta.is_file() => &mut existing,
                Ok(_) => match fs::read(&full) {
                    Ok(bytes) if !contains_secret(&bytes, secrets) => &mut existing,
                    _ => &mut skipped_files,
                },
            };
            if !paths.iter().any(|path| path == rel) {
                paths.push(rel.to_owned());
            }
        }
        if existing.is_empty() && deleted.is_empty() {
            if !skipped_files.is_empty() {
                warn!(
                    "devlog: omitted all {} WIP file(s) due to sensitive patterns or secrets: {}",
                    skipped_files.len(),
                    skipped_files.join(", ")
                );
            }
            return Ok(None);
        }

        let index = git.temp_index()?;
        let head = git.commit_oid("HEAD")?;
        let env = [("GIT_INDEX_FILE", index.0.as_os_str())];
        let staged = git.with_env(&env);
        if head.is_some() {
            staged.checked(&["read-tree", "HEAD"])?;
        }
        for (operation, paths) in [
            (["add", "-f"].as_slice(), existing),
            (["rm", "--cached", "--ignore-unmatch"].as_slice(), deleted),
        ] {
            for chunk in paths.chunks(PATH_CHUNK_SIZE) {
                let mut args = vec!["--literal-pathspecs"];
                args.extend_from_slice(operation);
                args.push("--");
                args.extend(chunk.iter().map(String::as_str));
                staged.checked(&args)?;
            }
        }
        let tree = staged.text(&["write-tree"])?;
        let tree = tree.trim();
        if git.revision("HEAD^{tree}")?.as_deref() == Some(tree) {
            if !skipped_files.is_empty() {
                warn!(
                    "devlog: omitted {} WIP file(s) ({}), leaving no tree delta against HEAD",
                    skipped_files.len(),
                    skipped_files.join(", ")
                );
            }
            return Ok(None);
        }
        if !skipped_files.is_empty() {
            warn!(
                "devlog: omitted {} sensitive/secret WIP file(s): {}",
                skipped_files.len(),
                skipped_files.join(", ")
            );
        }
        let commit = git.create_commit(tree, head.as_deref(), "rig-devlog: wip snapshot")?;
        Ok(Some(SavedWip {
            commit,
            skipped_files,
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
        let git = Git::new(launcher, &self.repo);
        let state_json = serde_json::to_vec_pretty(state).map_err(|source| GitError::Json {
            context: "encode state.json".to_owned(),
            source,
        })?;
        let hash = |content| git.input(&["hash-object", "-w", "--stdin"], content);
        let devlog_blob = hash(render_devlog_md(state).into_bytes())?;
        let state_blob = hash(state_json)?;
        let tree_spec =
            format!("100644 blob {devlog_blob}\tdevlog.md\n100644 blob {state_blob}\tstate.json\n");
        let tree = git.input(&["mktree"], tree_spec.into_bytes())?;

        let mut parents = Vec::new();
        parents.extend(self.observed.devlog.as_deref());
        // The saved code must remain fetchable even if the issue branch was never pushed.
        if state
            .runs
            .last()
            .is_some_and(|run| run.outcome.should_capture_wip())
        {
            parents.extend(state.head.as_deref());
        }
        let commit = git.create_commit(&tree, parents, &commit_message(state))?;
        let next = RefPair {
            devlog: Some(commit.clone()),
            wip: wip.map(str::to_owned),
        };
        let remote = self.active_remote(git);
        let pushed = self.remote.is_some();
        let result = self
            .update_local(git, &self.observed, &next)
            .and_then(|()| {
                if !pushed {
                    return Ok(());
                }
                match (remote, &self.remote_at_load) {
                    (Some(name), Some(expected)) => self.push_pair(git, name, expected, &next),
                    _ => Err(GitError::CommandFailed {
                        args: "push".into(),
                        stderr: "the configured remote or its startup ref versions are unavailable"
                            .into(),
                    }),
                }
            });
        if let Err(err) = result {
            let refs = git.retain(&next)?;
            let location = remote
                .filter(|name| git.publish_recovery(name, &refs).is_ok())
                .map_or_else(|| self.repo.display().to_string(), str::to_owned);
            return Err(GitError::Handoff {
                recovery: format!("{location}: {}", refs.join(" ")),
                detail: err.to_string(),
            });
        }
        let url = pushed.then(|| self.blob_url(git, &commit)).flatten();
        Ok(SavedDevlog {
            commit,
            url,
            pushed,
        })
    }

    fn fetch_refs(&self, git: Git<'_>, remote: &str) -> Result<RefPair, GitError> {
        let wip_ref = wip_ref_for(&self.ref_name);
        let listed =
            git.remote()
                .text(&["ls-remote", "--refs", remote, &self.ref_name, &wip_ref])?;
        let mut fetched = RefPair::default();
        for (oid, name) in listed.lines().filter_map(|line| line.split_once('\t')) {
            if name == self.ref_name {
                fetched.devlog = Some(oid.to_owned());
            } else if name == wip_ref {
                fetched.wip = Some(oid.to_owned());
            }
        }
        if fetched != RefPair::default() {
            let mut args = vec![
                "fetch",
                "--quiet",
                "--no-tags",
                "--no-write-fetch-head",
                remote,
            ];
            args.extend(fetched.devlog.as_deref());
            args.extend(fetched.wip.as_deref());
            git.remote().checked(&args)?;
        }
        Ok(fetched)
    }

    fn update_local(&self, git: Git<'_>, old: &RefPair, new: &RefPair) -> Result<(), GitError> {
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
        git.input(&["update-ref", "--stdin"], commands.into_bytes())
            .map(|_| ())
    }

    fn push_pair(
        &self,
        git: Git<'_>,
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
        git.remote().checked(&[
            "push", "--atomic", "--quiet", &lease, &wip_lease, remote, &devlog, &wip,
        ])?;
        Ok(())
    }

    fn active_remote(&self, git: Git<'_>) -> Option<&str> {
        let remote = self.remote.as_deref()?.trim();
        if remote.is_empty() {
            return None;
        }
        let remotes = git.text(&["remote"]).ok()?;
        remotes
            .lines()
            .any(|name| name.trim() == remote)
            .then_some(remote)
    }

    fn blob_url(&self, git: Git<'_>, commit: &str) -> Option<String> {
        let remote = self.active_remote(git)?;
        let config_key = format!("remote.{remote}.url");
        let slug = [
            ["config", "--get", config_key.as_str()],
            ["remote", "get-url", remote],
        ]
        .into_iter()
        .find_map(|args| parse_github_slug(&git.text(&args).ok()?))?;
        Some(format!("https://github.com/{slug}/blob/{commit}/devlog.md"))
    }
}

/// Parses `owner/repo` or GitHub HTTPS and SSH remote URLs into `owner/repo`.
pub fn parse_github_slug(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = [
        "https://github.com/",
        "http://github.com/",
        "ssh://git@github.com/",
        "git@github.com:",
        "github.com/",
    ]
    .into_iter()
    .find_map(|prefix| trimmed.strip_prefix(prefix))
    .or_else(|| (!trimmed.contains(':')).then_some(trimmed))?;
    let clean = rest.strip_suffix(".git").unwrap_or(rest);
    let mut parts = clean.split('/');
    let owner = parts.next()?.trim();
    let repo = parts.next()?.trim();
    if owner.is_empty() || repo.is_empty() || parts.next().is_some() {
        return None;
    }
    Some(format!("{owner}/{repo}"))
}

/// A scoped Git invocation policy. Only staging commands use the temporary index.
#[derive(Clone, Copy)]
struct Git<'a> {
    launcher: &'a Launcher,
    repo: &'a Path,
    env: &'a [(&'a str, &'a OsStr)],
    timeout: Duration,
}

impl<'a> Git<'a> {
    fn new(launcher: &'a Launcher, repo: &'a Path) -> Self {
        Self {
            launcher,
            repo,
            env: &[],
            timeout: LOCAL_TIMEOUT,
        }
    }

    fn with_env<'b>(self, env: &'b [(&'b str, &'b OsStr)]) -> Git<'b>
    where
        'a: 'b,
    {
        Git { env, ..self }
    }

    fn remote(self) -> Self {
        Self {
            timeout: REMOTE_TIMEOUT,
            ..self
        }
    }

    fn raw(self, args: &[&str], stdin: Option<Vec<u8>>) -> Result<Output, GitError> {
        let mut cmd = self.launcher.command("git");
        cmd.arg("-C")
            .arg(self.repo)
            .args(args)
            .env("GIT_TERMINAL_PROMPT", "0")
            .envs(self.env.iter().copied());
        Process::start(
            cmd,
            Spawn {
                stdin,
                ..Spawn::default()
            },
        )
        .and_then(|process| process.output(Some(self.timeout)))
        .map_err(|source| GitError::Spawn {
            args: args.join(" "),
            source,
        })
    }

    fn stdout(self, args: &[&str], stdin: Option<Vec<u8>>) -> Result<Vec<u8>, GitError> {
        let out = self.raw(args, stdin)?;
        if !out.status.success() {
            // Commit messages and parent arguments are not part of the failure label.
            let args = match args {
                ["commit-tree", ..] => "commit-tree".to_owned(),
                _ => args.join(" "),
            };
            return Err(GitError::CommandFailed {
                args,
                stderr: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
            });
        }
        Ok(out.stdout)
    }

    fn checked(self, args: &[&str]) -> Result<Vec<u8>, GitError> {
        self.stdout(args, None)
    }

    fn text(self, args: &[&str]) -> Result<String, GitError> {
        Ok(String::from_utf8_lossy(&self.checked(args)?).into_owned())
    }

    fn input(self, args: &[&str], bytes: Vec<u8>) -> Result<String, GitError> {
        Ok(String::from_utf8_lossy(&self.stdout(args, Some(bytes))?)
            .trim()
            .to_owned())
    }

    fn value(self, args: &[&str]) -> Result<Option<String>, GitError> {
        let out = self.raw(args, None)?;
        if !out.status.success() {
            return Ok(None);
        }
        let value = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        Ok((!value.is_empty()).then_some(value))
    }

    fn revision(self, spec: &str) -> Result<Option<String>, GitError> {
        self.value(&["rev-parse", "--verify", "--quiet", spec])
    }

    fn commit_oid(self, name: &str) -> Result<Option<String>, GitError> {
        self.revision(&format!("{name}^{{commit}}"))
    }

    fn succeeds(self, args: &[&str]) -> bool {
        self.raw(args, None).is_ok_and(|out| out.status.success())
    }

    fn is_ancestor(self, ancestor: &str, descendant: &str) -> bool {
        self.succeeds(&["merge-base", "--is-ancestor", ancestor, descendant])
    }

    fn create_commit<'p>(
        self,
        tree: &str,
        parents: impl IntoIterator<Item = &'p str>,
        message: &str,
    ) -> Result<String, GitError> {
        let mut args = vec!["commit-tree", tree];
        for parent in parents {
            args.extend(["-p", parent]);
        }
        args.extend(["-m", message]);
        let identity = [
            ("GIT_AUTHOR_NAME", "Rig Agent"),
            ("GIT_AUTHOR_EMAIL", "rig@noreply.localhost"),
            ("GIT_COMMITTER_NAME", "Rig Agent"),
            ("GIT_COMMITTER_EMAIL", "rig@noreply.localhost"),
        ]
        .map(|(key, default)| (key, std::env::var_os(key).unwrap_or_else(|| default.into())));
        let env = identity
            .each_ref()
            .map(|(key, value)| (*key, value.as_os_str()));
        Ok(self.with_env(&env).text(&args)?.trim().to_owned())
    }

    fn reconcile(
        self,
        remote_name: &str,
        local: &RefPair,
        remote: &RefPair,
    ) -> Result<RefPair, GitError> {
        if local == remote || remote == &RefPair::default() {
            return Ok(local.clone());
        }
        let recover = |pair| {
            let refs = self.retain(pair)?;
            self.publish_recovery(remote_name, &refs)?;
            Ok::<_, GitError>(refs.join(" "))
        };
        if let (Some(here), Some(there)) = (&local.devlog, &remote.devlog)
            && here != there
        {
            if self.is_ancestor(there, here) {
                return Ok(local.clone());
            }
            if !self.is_ancestor(here, there) {
                let recovery = recover(local)?;
                warn!("devlog: divergent local handoff retained at {}", recovery);
            }
        } else if local.devlog == remote.devlog && local.wip.is_some() && local.wip != remote.wip {
            // Legacy WIP commits can be siblings even when created by consecutive local runs.
            if remote.wip.is_some() {
                let recovery = recover(remote)?;
                warn!("devlog: retained alternate remote WIP at {}", recovery);
            }
            return Ok(local.clone());
        }
        if local.devlog.is_some() && remote.devlog.is_none() {
            recover(remote)?;
            return Ok(local.clone());
        }
        Ok(remote.clone())
    }

    fn retain(self, pair: &RefPair) -> Result<Vec<String>, GitError> {
        let mut names = Vec::new();
        for oid in [&pair.devlog, &pair.wip].into_iter().flatten() {
            let name = format!("refs/rig/devlog-recovery/{oid}");
            self.checked(&["update-ref", &name, oid])?;
            names.push(name);
        }
        Ok(names)
    }

    fn publish_recovery(self, remote: &str, refs: &[String]) -> Result<(), GitError> {
        let mut args = vec!["push", "--quiet", "--atomic", remote];
        args.extend(refs.iter().map(String::as_str));
        self.remote().checked(&args)?;
        Ok(())
    }

    fn checkout_in_progress(self) -> Result<bool, GitError> {
        let paths = self.text(&[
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
        ])?;
        Ok(paths.lines().any(|path| Path::new(path).exists()))
    }

    fn switch_to_saved_checkout(
        self,
        remote: Option<&str>,
        branch: Option<&str>,
        saved_head: Option<&str>,
        current_branch: Option<&str>,
    ) -> Result<(), GitError> {
        let fetch = |remote: &str, spec: &str| {
            let _ = self.remote().raw(
                &[
                    "fetch",
                    "--quiet",
                    "--no-tags",
                    "--no-write-fetch-head",
                    "--",
                    remote,
                    spec,
                ],
                None,
            );
        };
        let failure = |stderr| GitError::CommandFailed {
            args: "restore workspace".to_owned(),
            stderr,
        };
        let local_ref = branch.map(|name| format!("refs/heads/{name}"));
        if let Some(name) = &local_ref {
            self.checked(&["check-ref-format", name])?;
        }
        let tracking =
            if let (Some(branch), Some(name), Some(remote)) = (branch, &local_ref, remote) {
                fetch(remote, name);
                self.commit_oid(&format!("refs/remotes/{remote}/{branch}"))?
            } else {
                None
            };
        let saved = if let Some(oid) = saved_head {
            let mut commit = None;
            if matches!(oid.len(), 40 | 64) && oid.bytes().all(|b| b.is_ascii_hexdigit()) {
                commit = self.commit_oid(oid)?;
                if commit.is_none()
                    && let Some(remote) = remote
                {
                    fetch(remote, oid);
                    commit = self.commit_oid(oid)?;
                }
            }
            if commit.is_none() {
                return Err(failure("saved workspace commit is unavailable".to_owned()));
            }
            commit
        } else {
            None
        };
        let (Some(branch), Some(local_ref)) = (branch, local_ref) else {
            if let Some(saved) = saved.as_deref()
                && !self.is_ancestor(saved, "HEAD")
            {
                self.checked(&["switch", "--detach", saved])?;
            }
            return Ok(());
        };
        let local = self.commit_oid(&local_ref)?;
        let mut target = saved
            .as_deref()
            .or(local.as_deref())
            .or(tracking.as_deref())
            .ok_or_else(|| failure(format!("saved branch `{branch}` is unavailable")))?;
        for candidate in [tracking.as_deref(), local.as_deref()]
            .into_iter()
            .flatten()
        {
            if self.is_ancestor(target, candidate) {
                target = candidate;
            }
        }
        if let Some(local) = local.as_deref() {
            if !self.is_ancestor(local, target) {
                return Err(failure(format!(
                    "local branch `{branch}` diverges from the saved workspace"
                )));
            }
            if current_branch != Some(branch) {
                self.checked(&["switch", "--", branch])?;
            }
            if local != target {
                self.checked(&["merge", "--ff-only", target])?;
            }
        } else if let Some(remote) = remote
            && tracking.as_deref() == Some(target)
        {
            let upstream = format!("refs/remotes/{remote}/{branch}");
            self.checked(&["switch", "-c", branch, "--track", &upstream])?;
        } else {
            self.checked(&["switch", "-c", branch, target])?;
        }
        Ok(())
    }

    fn cherry_pick_wip_unstaged(self, oid: &str) -> Result<RestoreStatus, GitError> {
        let conflict = |detail| RestoreStatus::WipConflict {
            wip_commit: oid.to_owned(),
            detail,
        };
        if self.commit_oid("HEAD")?.is_none() {
            return Ok(conflict("repository has no HEAD commit yet".to_owned()));
        }
        let result = self.raw(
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
                oid,
            ],
            None,
        );
        let status = match result {
            Ok(out) if out.status.success() => {
                self.checked(&["reset", "--quiet", "HEAD"])?;
                return Ok(RestoreStatus::Restored {
                    wip_commit: oid.to_owned(),
                });
            }
            Err(err) => conflict(err.to_string()),
            Ok(out) => {
                let messages =
                    [&out.stderr, &out.stdout].map(|bytes| String::from_utf8_lossy(bytes));
                let unmerged = self
                    .text(&["diff", "--name-only", "--diff-filter=U"])
                    .unwrap_or_default();
                if unmerged.trim().is_empty()
                    && messages.iter().any(|s| {
                        s.contains("The previous cherry-pick is now empty")
                            || s.contains("nothing to commit")
                    })
                {
                    RestoreStatus::CleanNoWip
                } else {
                    let detail = messages
                        .iter()
                        .map(|s| s.trim())
                        .find(|s| !s.is_empty())
                        .unwrap_or("cherry-pick exited with conflict");
                    conflict(detail.to_owned())
                }
            }
        };
        let _ = self.raw(&["cherry-pick", "--abort"], None);
        // --no-commit may omit CHERRY_PICK_HEAD. The caller verified a clean checkout.
        self.checked(&["reset", "--hard", "HEAD"])?;
        Ok(status)
    }

    fn symbolic_ref(self, name: &str) -> Option<String> {
        self.value(&["symbolic-ref", "--quiet", "--short", name])
            .ok()
            .flatten()
    }

    fn default_branch(self, remote: Option<&str>) -> Option<String> {
        if let Some(remote) = remote
            && let Some(sym) = self.symbolic_ref(&format!("refs/remotes/{remote}/HEAD"))
        {
            return Some(
                sym.strip_prefix(&format!("{remote}/"))
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&sym)
                    .to_owned(),
            );
        }
        let exists = |name: &str| self.succeeds(&["show-ref", "--verify", "--quiet", name]);
        ["main", "master"]
            .into_iter()
            .find(|candidate| {
                exists(&format!("refs/heads/{candidate}"))
                    || remote.is_some_and(|r| exists(&format!("refs/remotes/{r}/{candidate}")))
            })
            .map(str::to_owned)
    }

    fn temp_index(self) -> Result<TempFileGuard, GitError> {
        let raw = self.text(&["rev-parse", "--git-dir"])?;
        let dir = raw.trim();
        if dir.is_empty() {
            return Err(GitError::CommandFailed {
                args: "rev-parse --git-dir".to_owned(),
                stderr: "empty git-dir output".to_owned(),
            });
        }
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = self
            .repo
            .join(dir)
            .join(format!("rig-devlog-index-{}-{id}", std::process::id()));
        if path.exists() {
            let _ = fs::remove_file(&path);
        }
        Ok(TempFileGuard(path))
    }
}

fn is_default_branch(branch: &str, default_branch: Option<&str>) -> bool {
    default_branch.map_or(matches!(branch, "main" | "master"), |default| {
        branch == default
    })
}

fn porcelain_paths(status: &[u8]) -> impl Iterator<Item = &str> {
    let mut old_path = false;
    status
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .filter_map(move |entry| {
            if std::mem::take(&mut old_path) {
                return std::str::from_utf8(entry).ok();
            }
            let (xy, rest) = std::str::from_utf8(entry).ok()?.split_at_checked(2)?;
            let path = rest.strip_prefix(' ').filter(|path| !path.is_empty())?;
            old_path = xy.starts_with(['R', 'C']) || xy.ends_with(['R', 'C']);
            Some(path)
        })
}

fn commit_message(state: &DevlogState) -> String {
    let issue = state.issue.as_deref().unwrap_or("session");
    let run = state.runs.last().map_or(0, |r| r.run);
    let outcome = state.runs.last().map_or("update", |r| r.outcome.label());
    format!("devlog({issue}): run {run} ({outcome})")
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let lock_name = format!("{}.lock", self.0.to_string_lossy());
        let _ = fs::remove_file(lock_name);
    }
}
