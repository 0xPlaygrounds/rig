//! Rendering helpers for human-readable `devlog.md` and compact `<devlog>` prompt context.

use std::fmt::Write as _;

use crate::git::RestoreStatus;
use crate::model::{DevlogState, RunEntry, RunOutcome, Task, TaskStatus};

/// Maximum approximate byte budget for `<devlog>` prompt injection (~1,000 to 1,200 tokens).
const MAX_PROMPT_BYTES: usize = 4_800;

/// Maximum summary excerpt length shown in `<devlog>`.
const MAX_SUMMARY_EXCERPT_BYTES: usize = 700;

/// Renders the full human-inspectable `devlog.md` artifact stored in Git.
pub fn render_devlog_md(state: &DevlogState) -> String {
    let mut out = String::new();
    let title = state.issue.as_deref().unwrap_or("Session");
    let _ = writeln!(out, "# Dev Log: {title}\n");

    let _ = writeln!(out, "## Status");
    let _ = writeln!(out, "- **Runs:** {}", state.runs.len());
    if let Some(branch) = &state.branch {
        let _ = writeln!(out, "- **Branch:** `{branch}`");
    }
    if let Some(head) = &state.head {
        let _ = writeln!(out, "- **HEAD:** `{head}`");
    }
    if let Some(last) = state.runs.last() {
        let _ = writeln!(
            out,
            "- **Latest outcome:** `{}` ({})",
            last.outcome.label(),
            last.timestamp
        );
    }
    out.push('\n');

    if !state.tasks.is_empty() {
        let _ = writeln!(out, "## Tasks");
        for task in &state.tasks {
            write_task_line(&mut out, task, true);
        }
        out.push('\n');
    }

    if !state.decisions.is_empty() {
        let _ = writeln!(out, "## Decisions & Answers");
        for decision in &state.decisions {
            let _ = writeln!(out, "- {decision}");
        }
        out.push('\n');
    }

    if !state.runs.is_empty() {
        let _ = writeln!(out, "## Run History");
        for run in &state.runs {
            write_run_md(&mut out, run);
        }
    }

    out
}

/// Renders a bounded `<devlog>` cold-start prompt section for resuming sessions.
pub fn render_prompt_section(state: &DevlogState, restore_status: &RestoreStatus) -> String {
    let mut out = String::new();
    let issue = state.issue.as_deref().unwrap_or("current session");
    let _ = writeln!(
        out,
        "Prior session state loaded for {issue} ({} prior run(s)). Trust this devlog over \
         re-exploring already-understood files.",
        state.runs.len()
    );

    if state.branch.is_some() || state.head.is_some() {
        let branch = state.branch.as_deref().unwrap_or("(default/detached)");
        let head = state.head.as_deref().map(short_sha).unwrap_or("(unknown)");
        let _ = writeln!(out, "Saved git context: branch `{branch}`, HEAD `{head}`.");
    }

    write_restore_status(&mut out, restore_status);

    if let Some(last) = state.runs.last() {
        let _ = writeln!(
            out,
            "\nLast run (#{}, {} at {}):\n{}",
            last.run,
            last.outcome.label(),
            last.timestamp,
            truncate_chars(&last.summary, MAX_SUMMARY_EXCERPT_BYTES)
        );
        if let Some(wip_commit) = &last.wip_commit {
            let _ = writeln!(
                out,
                "Last run saved WIP commit: `{}`.",
                short_sha(wip_commit)
            );
        }
        if !last.wip_skipped_files.is_empty() {
            let _ = writeln!(
                out,
                "Files omitted from last WIP commit (sensitive/secret): {}",
                join_capped(&last.wip_skipped_files, 10)
            );
        }
        if !last.options.is_empty() {
            let heading = if last.outcome == RunOutcome::NeedsInput {
                "Questions / options from paused run:"
            } else {
                "Options offered last run:"
            };
            let _ = writeln!(out, "{heading}");
            for opt in &last.options {
                let _ = writeln!(out, "  - {opt}");
            }
        }
        if !last.files_modified.is_empty() {
            let _ = writeln!(
                out,
                "Files modified last run: {}",
                join_capped(&last.files_modified, 15)
            );
        }
        let failed: Vec<&str> = last
            .commands
            .iter()
            .filter(|cmd| !cmd.succeeded)
            .map(|cmd| cmd.command.as_str())
            .collect();
        if !failed.is_empty() {
            let _ = writeln!(out, "Failed commands last run:");
            for cmd in failed.into_iter().take(6) {
                let _ = writeln!(out, "  - `{}`", truncate_chars(cmd, 140));
            }
        }
    }

    if !state.tasks.is_empty() {
        let _ = writeln!(out, "\nTasks:");
        for task in state.tasks.iter().take(20) {
            write_task_line(&mut out, task, false);
        }
        if state.tasks.len() > 20 {
            let _ = writeln!(out, "- ... ({} more tasks omitted)", state.tasks.len() - 20);
        }
    }

    if !state.decisions.is_empty() {
        let _ = writeln!(out, "\nDecisions & answers:");
        let start = state.decisions.len().saturating_sub(10);
        if let Some(recent) = state.decisions.get(start..) {
            for decision in recent {
                let _ = writeln!(out, "- {}", truncate_chars(decision, 200));
            }
        }
    }

    let _ = write!(
        out,
        "\nUse the `devlog` tool (`set_plan`, `add_task`, `update_task`, `add_decision`, \
         `summarize`) to keep task status, decisions, and handoff notes current."
    );

    truncate_chars(&out, MAX_PROMPT_BYTES)
}

fn write_restore_status(out: &mut String, restore_status: &RestoreStatus) {
    match restore_status {
        RestoreStatus::CleanNoWip => {}
        RestoreStatus::Restored { wip_commit } => {
            let _ = writeln!(
                out,
                "Restored uncommitted WIP changes from `{}` onto the working tree.",
                short_sha(wip_commit)
            );
        }
        RestoreStatus::SkippedDirty { has_wip: true } => {
            let _ = writeln!(
                out,
                "WARNING: Workspace already had local uncommitted changes on startup, so automatic \
                 WIP restore was skipped and the existing out-of-band WIP ref was preserved."
            );
        }
        RestoreStatus::SkippedDirty { has_wip: false } => {}
        RestoreStatus::SkippedCheckout { wip_commit, detail } => {
            let _ = writeln!(
                out,
                "WARNING: Automatic checkout recovery was skipped ({}). The saved workspace \
                 was preserved. Resume from a clean checkout of the saved issue branch or \
                 the repository default branch.",
                truncate_chars(detail, 240)
            );
            if let Some(wip_commit) = wip_commit {
                let _ = writeln!(out, "Inspect the saved edits with `git show {wip_commit}`.");
            }
        }
        RestoreStatus::WipConflict { wip_commit, detail } => {
            let _ = writeln!(
                out,
                "WARNING: Saved WIP commit `{}` (`{wip_commit}`) could not be applied during resume ({}). \
                 The working tree was left clean and the WIP ref was preserved. Inspect or recover manually with:\n  \
                 git show {wip_commit}\n  \
                 git cherry-pick --no-commit {wip_commit}",
                short_sha(wip_commit),
                truncate_chars(detail, 240)
            );
        }
    }
}

fn write_task_line(out: &mut String, task: &Task, verbose: bool) {
    let checkbox = match task.status {
        TaskStatus::Pending => "[ ]",
        TaskStatus::InProgress => "[~]",
        TaskStatus::Completed => "[x]",
        TaskStatus::Canceled => "[-]",
    };
    let _ = writeln!(out, "- {checkbox} **{}**: {}", task.id, task.title);
    if let Some(notes) = &task.notes {
        if verbose {
            let _ = writeln!(out, "  - Note: {notes}");
        } else {
            let _ = writeln!(out, "  - {}", truncate_chars(notes, 140));
        }
    }
}

fn write_run_md(out: &mut String, run: &RunEntry) {
    let _ = writeln!(
        out,
        "\n### Run {} (`{}`, {})",
        run.run,
        run.outcome.label(),
        run.timestamp
    );
    if let Some(url) = &run.session_url {
        let _ = writeln!(out, "- **Session:** {url}");
    } else if let Some(id) = &run.session_id {
        let _ = writeln!(out, "- **Session ID:** `{id}`");
    }
    if let Some(wip_commit) = &run.wip_commit {
        let _ = writeln!(out, "- **WIP commit:** `{}`", short_sha(wip_commit));
    }
    if !run.wip_skipped_files.is_empty() {
        let _ = writeln!(
            out,
            "- **WIP skipped files:** {}",
            join_backticked(&run.wip_skipped_files)
        );
    }
    let _ = writeln!(out, "\n{}", run.summary);
    if !run.options.is_empty() {
        let _ = writeln!(out, "\n**Options offered:**");
        for opt in &run.options {
            let _ = writeln!(out, "- {opt}");
        }
    }
    if !run.files_modified.is_empty() {
        let _ = writeln!(
            out,
            "\n**Files modified:** {}",
            join_backticked(&run.files_modified)
        );
    }
    if !run.files_read.is_empty() {
        let _ = writeln!(
            out,
            "\n**Files read:** {}",
            join_backticked(&run.files_read)
        );
    }
    if !run.commands.is_empty() {
        let _ = writeln!(out, "\n**Commands:**");
        for cmd in &run.commands {
            let status = match (cmd.succeeded, cmd.exit_code) {
                (true, Some(code)) => format!("ok ({code})"),
                (true, None) => "ok".to_owned(),
                (false, Some(code)) => format!("failed ({code})"),
                (false, None) => "failed".to_owned(),
            };
            let _ = writeln!(out, "- `{}` ({status})", cmd.command);
        }
    }
    out.push('\n');
}

fn join_backticked(items: &[String]) -> String {
    items
        .iter()
        .map(|item| format!("`{item}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn join_capped(items: &[String], max: usize) -> String {
    let shown: Vec<String> = items
        .iter()
        .take(max)
        .map(|item| format!("`{item}`"))
        .collect();
    if items.len() > max {
        format!(
            "{} (+{} more)",
            shown.join(", "),
            items.len().saturating_sub(max)
        )
    } else {
        shown.join(", ")
    }
}

fn short_sha(sha: &str) -> &str {
    sha.get(..12).unwrap_or(sha)
}

fn truncate_chars(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes.saturating_sub(3);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = text.get(..end).unwrap_or_default().trim_end();
    format!("{prefix}...")
}
