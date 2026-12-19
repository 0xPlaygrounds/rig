# Workspaces: the agent multiplexer

`rig_voice::WorkspacesPlugin` provides the terminal controls. `VoicePlugin` includes it. The keyboard and the voice operator control the same agents in one ECS world.

## Move between agents

- The workspace bar sits in its own row under the input. It lists every live workspace by number and name, with `●` for work in its tree, `*` for a turn that finished while it was off screen and `?qN` for an open question. A second row lists the agents of the current workspace that are shown, working or asking.
- **F6** and **F7** move to the previous and next workspace. **Shift+F6** and **Shift+F7** move between the agents inside the current workspace, in spawn order, the orchestrator first.
- **F8** (`/orchestrator attention`) goes to the next workspace that needs you: one with an open question first, then one that finished unseen. **Shift+F8** (`/orchestrator last`) returns to the workspace shown before. A closed workspace is never returned to.
- `/orchestrator send 2 TEXT` sends work to workspace 2 without moving the view, as the voice operator's `send_prompt` does.
- A question or a finished turn in a workspace that is not on screen asks the terminal for a desktop notification once. Set `notify = false` under `[workspaces]` to turn that off.

## Rename an agent

- Run `/orchestrator rename NAME` to rename the agent on screen. On a workspace that is its orchestrator; on a sub-agent it is that sub-agent, as a multiplexer renames the current tab.
- Run `/orchestrator rename 2 NAME` to rename workspace 2 from anywhere. A leading number is an address only when a name follows it. Say **“Rename agent two to billing.”** and the operator calls `rename_agent` with the explicit number.
- The name is a label. The number, the agent id, running work, drafts and history do not change, and messages between agents keep using ids. The new name is saved with the session and shown in the status bar, `/orchestrators`, the close picker and `/agents`.
- A name is one line of at most 40 characters with a letter in it, so it cannot be mistaken for an agent number. A refusal changes nothing.

## Close an agent

- Press **F9** or run `/orchestrator close` to choose a numbered agent. The selection starts on the current workspace. Enter closes it; Esc cancels. Use `/orchestrator close 2` to address a workspace directly, even in the background.
- Say **“Close agent two.”** The operator calls `close_agent` with the explicit number. This is not `stop_turn`, `/quit` or deletion of the session.
- A number identifies a top-level orchestrator. Closing it retires the whole idle tree, including finished workers. If you are viewing a worker, the picker highlights its **orchestrator**, not just that worker. `/agents --all` lists retained agents, not retired ones.
- A refusal leaves the tree and focus intact. Resolve outstanding questions, send or clear drafts, and wait for pending work or explicitly stop it before retrying. Closing never implies permission to stop work. The last workspace stays open.
- Closing a background workspace leaves the exact shown agent alone. If the shown agent belongs to the closed tree, focus goes to the next higher live number, or the previous lower one at the end. Numbers are not compacted or recycled. The voice session stays connected.
- Retirement keeps the conversation in the session log, marked retired. Resuming the session does not restart that agent. This is **not** a new history browser, an undo command or a promise of crash durability before the next successful log flush.

## Concept map

The reference is [Zellij at ffc52e2](https://github.com/zellij-org/zellij/tree/ffc52e2e4ddb7896b264f5b4b91566d6d7e6fbd9). The correspondence is semantic, not a dependency. A terminal pane combines a running program and a viewport. Rig separates the worker, its history, its outstanding work and the view reading it.

```text
Rig session                         Zellij session
  owns numbered roots                 owns tabs
    root + SpawnedBy descendants        tab + panes
      agent owns effects                  program runs in a PTY
      agent has a conversation            pane has terminal state and scrollback
  view shows an agent                 client focuses a tab and pane
  operator addresses an agent         action can name a tab or pane ID
```

| Concept | Zellij source and meaning | Rig equivalent or deliberate difference |
|---|---|---|
| Runtime and persistence | `zellij-server/src/lib.rs`, `zellij-utils/src/session_serialization.rs`: server, clients, serialized layout and pane contents | One app/world and saved session logs. Reload restarts the app; it is not a detach from a persistent server. |
| Workspace | `screen.rs::close_tab_by_id`, `data.rs::TabInfo`: tab is the top-level unit of navigation | One numbered root and its spawn tree. A numbered **close is tab-like**, not a kill of a pane's process. |
| Worker and view | `data.rs::PaneId`, `PaneInfo`, `tab/mod.rs`: terminal or plugin pane | `AgentId` identifies a worker; `TranscriptPane` displays it. An orchestrator is both a workspace's root and a readable agent. A child is an owned dependency, not an arbitrary layout child. |
| Identity, label, order | `screen.rs` distinguishes stable `id` from changing `position`; `SessionInfo` stores per-client histories | Saved `Seats` resolve a number to a stable agent ID, then a live entity. Neither a label nor a picker row is an address. Gaps remain closed across resume. |
| Focus and client | `active_tab_ids`, `tab_history`, `move_clients_from_closed_tab` | `ShownAgent` is the exact screen target. Following `SpawnedBy` gives the selected root; `CurrentAgent` is the session default. Rig has one terminal focus, not independent attached clients. Voice is a controller, not another workspace. |
| Input and commands | `zellij-client/src/input_handler.rs`, `input/actions.rs`, `route.rs`: keys, modes, targeted writes and actions | `TuiKeys` and `InputBatch` drive the real editor. `send_prompt` sends literal work to a number without switching. `answer_question` targets a decision, not an input line. |
| Reading and editing | Pane scrollback, search, focus and cursor | `Conversation` entries retain authors and tool results; `AgentPositions` keeps unsent text, cursor and held transcript position. Stored history is not a replay of terminal bytes. |
| Activity and attention | `attention/tracker.rs`, `attention/signals.rs`, `attention.rs`: aggregate pane activity, completion, failure and attention | Active turns, receipts, pending results, drains, approvals and question IDs are explicit ECS facts. A completed turn is not necessarily an idle workspace. Rig does not infer permission from quiet output. |
| Jobs and ownership | `pty.rs::close_pane` aborts readers, releases PTY state or unloads a plugin | `ForAgent`, `AgentWork`, `CallOf`, `Detached` and `BackgroundResult` describe lifetimes. `StopTurn` interrupts; `Retire` saves and despawns. A live tool must not be silently cancelled by close. |
| Groups and communication | `pane_groups.rs` and synchronized input: grouping and broadcast | Spawn relationships define lifetime, not broadcast. Task, message, wait and join carry dependency and reply obligations. No implicit fan-out of input. |
| Visibility | `tab/mod.rs::suppress_pane`, `PaneInfo::is_suppressed` | Switching and filtering `/agents` are presentation changes. Inactive workers may still be addressed. Only retirement removes a workspace from the live roster. |
| Overlays and extension points | Floating panes, popup capture, plugin panes, `session_events.rs` | Pickers, question overlays, status items and plugins. The bar, picker and voice roster project live entities; no independent tab database. |
| Close, detach, quit, delete | `screen.rs::close_prompt_request`, `lib.rs::DetachSession` and `KillSession` handling | Close retires one idle tree. Turning off voice does not stop agents. `/quit` exits Rig. Session deletion is separate. Unlike Zellij's last-tab path, close never exits Rig. |
| Remote and spatial features | `session_link.rs`, `pane_mirror/`, `input/layout.rs`: remote links, mirrored panes, splits, floating and swap layouts | No direct counterpart in this single-view multiplexer. Remote sessions, movable panes, layout templates, broadcast and multi-client focus are not acceptance criteria for [#3768](https://github.com/0xPlaygrounds/rig/issues/3768). |

### Operation boundary

Zellij's client routes `CloseTabById` to `ScreenInstruction::CloseTabWithId`; `Screen` updates focus and delegates resource cleanup to `Pty`. Rig deliberately uses one exclusive operation instead: the picker stores a numbered command, the command and voice tool both call `workspaces::close`, and that operation rechecks the live target before retirement. No caller should decide that an agent is safe to close from a previously drawn label. No missing number may fall back to the selected agent.

See `plugins/rig-voice/src/{workspaces,roster,tools}.rs`, `plugins/rig-tui/src/view/positions.rs`, `crates/rig-ecs/src/session_log.rs::Retire`, and `crates/rig-memory/src/session.rs::Session::{read,active_agents}`. Regression cases live in `plugins/rig-voice/src/plugin/tests/close.rs`.
