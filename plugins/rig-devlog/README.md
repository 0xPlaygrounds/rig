# rig-devlog

`rig_devlog::DevlogPlugin` persists a cross-session devlog, ordered task
checklist, and out-of-band Git WIP commits for a `rig` run (`refs/rig/devlog/<ISSUE>`
and `refs/rig/devlog-wip/<ISSUE>` by default), so resumed runs restore their
branch, uncommitted edits, and concise `<devlog>` context without polluting
branch PR diffs or replaying full transcripts.

Turn it on with:

```sh
rig plugin enable rig_devlog::DevlogPlugin
```

When enabled, it stays inert (no `devlog` tool registered, no prompt section,
no Git I/O) unless an issue, ref, or `ExternalSession` target is present, and
`RIG_DEVLOG_ENABLED=0` forces it off.

## What it persists

- `state.json`: structured run history, ordered task checklist (`status`,
  `notes`), decisions, files read/modified, commands, and WIP commit SHAs.
- `devlog.md`: human-inspectable Markdown summary rendered from `state.json`
  (linked onto external sessions via `rig_basics::external_session::SessionLink`
  as `"Dev log"` when pushed to a GitHub remote).
- `refs/rig/devlog-wip/<ISSUE>`: real Git WIP commit snapshots created from a
  temporary index without modifying the caller's staged index, capturing
  modified, untracked, binary, and deleted files while skipping sensitive path
  patterns (`.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`), files containing
  known harness secret values, UTF-8 files containing recognized secret patterns,
  and regular files that cannot be read.

WIP snapshots are captured when a run pauses (`needs_input`) or stops/fails
(`stopped`, `failed`) and automatically cleared after a clean `done` or
`gave_up` exit.

When an external session stays open while waiting for a reply, devlog publishes
the checkpoint once the current work settles. An exit retries a failed pause
checkpoint and reuses a successful one.

On a paused or interrupted run’s cold resume onto a clean detached or default checkout, `DevlogPlugin`
switches back to the saved branch, cherry-picks the saved WIP commit unstaged
onto `HEAD`, injects a bounded `<devlog>` prompt section, and seeds
`SessionPlan`. If the WIP commit conflicts with `HEAD`, `DevlogPlugin` aborts the
cherry-pick cleanly so the working copy stays intact, preserves the WIP ref, and
adds recovery instructions (`git show` / `git cherry-pick --no-commit`) to `<devlog>`.
If `state.json` exists but cannot be parsed, startup fails closed and leaves
the existing devlog ref untouched on exit.

The devlog and WIP refs advance together. If another run has already saved the
same issue, its handoff stays in place. The losing run records recovery refs under
`refs/rig/devlog-recovery/<commit>` and tries to publish them to the configured
remote. A saved resumable code revision stays reachable even when the issue
branch was never pushed. Starting on an unrelated branch skips automatic restore
and gives the agent recovery instructions. A completed run with no pending WIP
restores its devlog context and leaves the checkout selected by the caller.

## Configuration

Settings in `RIG_HOME/settings.toml` (all optional; `RIG_DEVLOG_*` environment
variables take precedence):

```toml
[devlog]
enabled = true
ref_prefix = "refs/rig/devlog"
remote = "origin"
```

| Env var | Meaning |
| --- | --- |
| `RIG_DEVLOG_ENABLED` | `0`/`false`/`no`/`off` disables; `1`/`true`/`yes`/`on` enables when a target resolves |
| `RIG_DEVLOG_ISSUE` | Explicit issue/session key override (fallback: `ExternalSession.issue`) |
| `RIG_DEVLOG_REF` | Exact Git ref override (wins over `RIG_DEVLOG_REF_PREFIX`) |
| `RIG_DEVLOG_REF_PREFIX` | Ref prefix for `<ref_prefix>/<ISSUE>` (default: `refs/rig/devlog`) |
| `RIG_DEVLOG_REPO` | Repository directory override (default: current working directory) |
| `RIG_DEVLOG_REMOTE` | Git remote to fetch/push (default: `origin`; empty disables remote I/O) |

Disposable checkout launchers can set `RIG_DEVLOG_FAILURE_MARKER` to an unused file
path. On a load, capture, or publication failure the plugin writes a recovery
message there before exit so the launcher can report it and retain the checkout.

## External session seams

- `rig_basics::external_session::SessionPlan`: mirrored from `devlog` task
  mutations (`set_plan`, `add_task`, `update_task`) and on resume. Only the main
  agent sees the `devlog` tool (stripped from subagent `ModelRequest`s in
  `PrepareSystems::Edit` and refused at runtime, while subagent file reads/edits
  and commands are still recorded).
- `rig_basics::external_session::ReportedOutcome`: read on `AppExit` to record
  run outcome, summary, and `needs_input` options. Without an explicit
  `ReportedOutcome`, `ExitReason::Quit` maps to `done`, failures/refusals to
  `failed`, and signals/reloads/switches to `stopped`.
- `rig_basics::external_session::ExternalSession`: resolves session issue
  identity when deferred by an external session plugin.
- `rig_basics::external_session::SessionLink` and `SessionCloseSystems`: spawns
  the `"Dev log"` link `.before(SessionCloseSystems)` after `StopTurnsOnExit`
  and `RecordRedactSystems`.
