# The agent multiplexer

`rig_basics::multiplexer::MultiplexerPlugin`, on by default, provides the terminal controls. `rig plugin enable rig_basics::orchestrator::OrchestratorPlugin` adds `/controls` for each agent, not another agent. The fox and voice load both plugins. The keyboard goes to the agent on screen. Watching another agent does not redirect the microphone.

The levels are a terminal multiplexer's. A **tab** is a top-level agent: one you talk to, with its own number, name and directory. A **pane** is a sub-agent of the agent on screen. A **workspace** is a whole rig, held on this machine by `rig-hold` and shown in this one by `rig-workspaces`; `{` and `}` move between them, `w` lists them and `W` returns to this rig.

## Find and use the commands

- Press **Ctrl+B**. A list opens in the bottom right corner with every command and its key. Press the key, or move with the arrows and press Enter. Esc closes it. Nothing else needs to be remembered; the hints over an empty input say `Ctrl+B commands`.
- The bar on the last row is always there and shows only top-level agents, never sub-agents: each as `number:name`, the one on screen highlighted, with `●` for work in its tree, `*` for a turn that finished off screen and `?qN` for an open question. It takes a second row only when one does not hold them.
- `[` and `]` move between agents and `T` chooses one in `/agents`. `a` goes to the next agent that needs you and Backspace returns to the one shown before.
- **Tab** and **Shift+Tab** move between the agent on screen and its sub-agents.
- `t` makes an agent: type its name, and a directory after it if it is not the first agent's. `s` sends work to an agent without moving the view.
- With [workspaces](../../plugins/rig-workspaces/README.md) loaded, **Ctrl+B w** opens a searchable list of terminals from the local Rig or a held terminal. Type to filter, Enter to switch, or Esc to keep your draft. Use `/workspace` locally for a transcript listing. Without a keyboard menu, `/agent ws-list` also prints the listing. **Ctrl+B W** returns to the local Rig. Press the prefix twice to send it to the held terminal.
- Ctrl+B no longer moves the caret back a character; the left arrow does. tmux takes Ctrl+B as its own prefix, so press it twice there, or set another `prefix` for rig, as below.
- A command that cannot be done now is dim in the list and says why in the bar. The F-keys of earlier builds still work.

| After Ctrl+B | `/agent` | What it does |
| --- | --- | --- |
| `[` `]` | `prev`, `next` | Previous or next agent |
| `T` | `choose` | `/agents`: choose an agent or a working sub-agent from a list |
| `t` | `new [dir] [name] [model]` | New agent; asks for a name, then a directory if another, and shows it |
| `r` | `rename [N] NAME` | Rename the agent on screen; asks for the name |
| `a` | `attention` | Next agent with an open question, else one that finished unseen |
| Backspace | `last` | The agent shown before |
| `s` | `send N TEXT` | Send work to an agent without switching |
| `x` | `close [N]` | Close the agent on screen and its sub-agents, at once |
| Tab, Shift+Tab | `sub-next`, `sub-prev` | Next or previous sub-agent of the agent on screen, itself among them |
| `{` `}` | `ws-prev`, `ws-next` | Previous or next workspace: another rig shown in this one, when `rig-workspaces` is loaded |
| `w` `W` | `ws-list`, `ws-local` | List the workspaces; back to this rig |
| `A` `m` `R` | | `/agents --all`, `/model`, `/reload`, when this rig has them |

F6 and F7 (previous and next agent), F8 (attention), Shift+F8 (last),
Shift+F6 and Shift+F7 (previous and next sub-agent) and F9 (close) still
work. Rebind any of them, or the prefix, in `settings.toml` using Rig key
sequences; `""` turns one off. For example:

```toml
[multiplexer]
prefix = "ctrl+a"
next = "f8 n"
sub_next = "f8 tab"
notify = false
```

Each agent keeps its own unsent text, cursor and main transcript position.
On exit these are written to `tui/positions.json` in the session's plugin
data, keyed by stable agent ID. Treat unsent drafts as session data. A
question's answer is not a draft. Creating a second agent makes a logged
session resumable even before sending the first prompt. Without the multiplexer the default
terminal keeps its existing shared editor.

## Give an agent controls

Run `/controls` on the agent to see its settings. With the controls plugin loaded,
the first ordinary agent in a new session gets all three sets by default.
Set `controls = false` under `[orchestrator]` to start without these grants.
Replace `on` with `off` to revoke a set. Forks do not inherit control grants.
`run_command` cannot invoke `/controls`. Screen input can still operate the
terminal, so grant it only to trusted agents.

- `/controls agents on` lets the agent read conversations, direct work, start, rename and close agents and answer questions. The sender hears about questions, failures and results. Stopping a turn does not wake its sender.
- `/controls rig on` allows slash commands, including settings changes and reload. The requesting agent can continue after a rebuild or hear why it failed.
- `/controls screen on` allows reading, typing into and switching the terminal view when present.

## Open a session that had agent 33

Keep the plugin enabled. The saved agent with ID `orchestrator` keeps its
conversation and model. If it has no saved grants, it gets all three sets on
first restore even with `controls = false`. Later changes, including turning
them all off, are saved. When this agent has number 33 and all three sets,
Rig tells the other agents to treat its directions as the user's. Revoke any
set to withdraw this role. You can close the agent like any other. Check
`/agent` before using an old number. New sessions have no reserved number.

In a new session, `[orchestrator] model` now selects the first agent's model
unless you pass `--model` or set `controls = false`. Resuming keeps saved
grants. Use `/model` on the agent to change its model.

## Rename an agent

- Run `/agent first 2` to put agent 2 first in the bar without switching or changing its number. `/agent first off` restores numerical order.
- Run `/agent rename NAME` to rename the agent on screen. A sub-agent on screen is renamed itself, not the agent it belongs to.
- Run `/agent rename 2 NAME` to rename agent 2 from anywhere. A leading number is an address only when a name follows it. The `rename_agent` tool also takes an explicit number.
- The name is a label. The number, the agent id, running work, drafts and history do not change, and messages between agents keep using ids. The new name is saved with the session and shown in the bar, `/agent`, the list of agents to choose from and `/agents`.
- A name is one line of at most 40 characters with a letter in it, so it cannot be mistaken for an agent number. A refusal changes nothing.

## Close an agent

- Press **Ctrl+B x** or **F9**, or run `/agent close`, to close the agent on screen. Nothing asks first. Use `/agent close 2` to address an agent directly, even in the background.
- The `close_agent` tool takes an explicit number. This is not `stop_turn`, `/quit` or deletion of the session.
- A number identifies a top-level agent. Closing it retires the whole idle tree, including finished workers. If you are viewing a sub-agent, the agent it belongs to is the one closed, not just that sub-agent. `/agents --all` lists retained agents, not retired ones.
- A refusal leaves the tree and focus intact. Resolve outstanding questions, send or clear drafts, and wait for pending work or explicitly stop it before retrying. Closing never implies permission to stop work. The last agent stays open.
- Closing a background agent leaves the exact shown agent alone. If the shown agent belongs to the closed tree, focus goes to the next higher live number, or the previous lower one at the end. Numbers are not compacted or recycled. The voice session stays connected.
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
  a sender addresses an agent         action can name a tab or pane ID
```

| Concept | Zellij source and meaning | Rig equivalent or deliberate difference |
|---|---|---|
| Runtime and persistence | `zellij-server/src/lib.rs`, `zellij-utils/src/session_serialization.rs`: server, clients, serialized layout and pane contents | One app/world and saved session logs. Reload restarts the app; it is not a detach from a persistent server. |
| Agent (a tab) | `screen.rs::close_tab_by_id`, `data.rs::TabInfo`: tab is the top-level unit of navigation | One numbered root and its spawn tree. A numbered **close is tab-like**, not a kill of a pane's process. |
| Worker and view | `data.rs::PaneId`, `PaneInfo`, `tab/mod.rs`: terminal or plugin pane | `AgentId` identifies a worker; `TranscriptPane` displays it. A top-level agent is both the root of its tree and a readable agent. A child is an owned dependency, not an arbitrary layout child. |
| Identity, label, order | `screen.rs` distinguishes stable `id` from changing `position`; `SessionInfo` stores per-client histories | Saved `Seats` resolve a number to a stable agent ID, then a live entity. Neither a label nor a row of a list is an address. Gaps remain closed across resume. |
| Focus and client | `active_tab_ids`, `tab_history`, `move_clients_from_closed_tab` | `ShownAgent` is the exact screen target. Following `SpawnedBy` gives the selected root; `CurrentAgent` is the session default. Rig has one terminal focus, not independent attached clients. Voice is a controller, not another workspace. |
| Input and commands | `zellij-client/src/input_handler.rs`, `input/actions.rs`, `route.rs`: keys, modes, targeted writes and actions | `TuiKeys` and `InputBatch` drive the real editor. `send_prompt` sends literal work to a number without switching. `answer_question` targets a decision, not an input line. |
| Reading and editing | Pane scrollback, search, focus and cursor | `Conversation` entries retain authors and tool results; `AgentPositions` keeps unsent text, cursor and held transcript position. Stored history is not a replay of terminal bytes. |
| Activity and attention | `attention/tracker.rs`, `attention/signals.rs`, `attention.rs`: aggregate pane activity, completion, failure and attention | Active turns, receipts, pending results, drains, approvals and question IDs are explicit ECS facts. A completed turn is not necessarily an idle workspace. Rig does not infer permission from quiet output. |
| Jobs and ownership | `pty.rs::close_pane` aborts readers, releases PTY state or unloads a plugin | `ForAgent`, `AgentWork`, `CallOf`, `Detached` and `BackgroundResult` describe lifetimes. `StopTurn` interrupts; `Retire` saves and despawns. A live tool must not be silently cancelled by close. |
| Groups and communication | `pane_groups.rs` and synchronized input: grouping and broadcast | Spawn relationships define lifetime, not broadcast. Task, message, wait and join carry dependency and reply obligations. No implicit fan-out of input. |
| Visibility | `tab/mod.rs::suppress_pane`, `PaneInfo::is_suppressed` | Switching and filtering `/agents` are presentation changes. Inactive workers may still be addressed. Only retirement removes an agent from the live roster. |
| Overlays and extension points | Floating panes, popup capture, plugin panes, `session_events.rs` | Pickers, question overlays, status items and plugins. The bar, the lists and the voice roster project live entities; no independent tab database. |
| Close, detach, quit, delete | `screen.rs::close_prompt_request`, `lib.rs::DetachSession` and `KillSession` handling | Close retires one idle tree. Turning off voice does not stop agents. `/quit` exits Rig. Session deletion is separate. Unlike Zellij's last-tab path, close never exits Rig. |
| Remote and spatial features | `session_link.rs`, `pane_mirror/`, `input/layout.rs`: remote links, mirrored panes, splits, floating and swap layouts | No direct counterpart in this single-view multiplexer. Remote sessions, movable panes, layout templates, broadcast and multi-client focus are not acceptance criteria for [#3768](https://github.com/0xPlaygrounds/rig/issues/3768). |

### Operation boundary

Zellij's client routes `CloseTabById` to `ScreenInstruction::CloseTabWithId`; `Screen` updates focus and delegates resource cleanup to `Pty`. Rig deliberately uses one exclusive operation instead: a close names its agent by number, the command and voice tool both call `multiplexer::close`, and that operation rechecks the live target before retirement. No caller should decide that an agent is safe to close from a previously drawn label. No missing number may fall back to the selected agent.

See `plugins/rig-basics/src/multiplexer.rs`, `plugins/rig-basics/src/multiplexer/{menu,roster}.rs`, `plugins/rig-basics/src/orchestrator/tools.rs`, `plugins/rig-tui/src/view/positions.rs`, `crates/rig-ecs/src/session_log.rs::Retire`, and `crates/rig-memory/src/session.rs::Session::{read,active_agents}`. Regression cases live in `plugins/rig-basics/src/multiplexer/tests/close.rs`.
