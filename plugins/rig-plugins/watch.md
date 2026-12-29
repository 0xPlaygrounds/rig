# WatchPlugin

`rig_plugins::watch::WatchPlugin` wakes the rig agent when something it waits on
happens. It is off by default. Turn it on with `rig plugin enable
rig_plugins::watch::WatchPlugin`, in `/plugins`, or in `$RIG_HOME/settings.toml`:

```toml
[plugins]
enable = ["rig_plugins::watch::WatchPlugin"]
```

An agent that directs other processes (workers in terminal panes, reviewers,
a build) ends its turn and then hears nothing until the user types. With the
`watch` tool it says what it waits on. That can be a fact of a file:

| kind | holds when |
|---|---|
| `exists` | the file or folder is there |
| `gone` | it is not |
| `has` | the file's first 4 KiB hold a text |
| `lacks` | they do not; a file that is not there lacks every text |

Every five seconds the plugin looks. A watch whose fact holds fires once: the
agent gets a message that names it, which starts a turn if the agent is idle.
An agent in a turn is looked at when the turn is over, so no wake waits
behind its work. While nothing fires, a message comes every `every_minutes`
(10 unless the call says otherwise), so that a worker that hangs is noticed.
A wake starts with the local time it was sent at:

```
[watch] 2026-11-23 17:19:14 -08:00
Fired:
  worker report: exists /work/reports/07.md
Still watched:
  worker idle: has /run/panes/worker/title "idle"
```

## Checks

What no file tells, such as a CI run, a deploy, a server or a job on another
machine, a `check` asks with a command:

```json
{ "label": "CI run 7", "kind": "check",
  "check": "gh run view 7 --json status,conclusion -q '.status, .conclusion'",
  "until": ["completed"], "while": ["queued", "in_progress"] }
```

About every 45 seconds the command runs, for at most 30 seconds, and the
first line it prints is read:

| the first line | what happens |
|---|---|
| in `until` | the wait is over, and the agent gets all the output |
| in `while` | it goes on |
| in neither, twice in a row | the agent gets the output, once for each such line, and the wait goes on |
| in neither, and no `while` was given | it goes on, such as while a queue drains |

A command that exits nonzero, takes too long or prints nothing is broken, not
waiting. The agent is told once when that has lasted five minutes, and the
command is still tried. A command that hides its errors
(`2>/dev/null || true`) hides them here too.

- A check is a call of the agent's own `shell` tool. Redaction, guards and
  the agent's directory apply to it, and an approval is asked for each run.
- Checks run while the agent is in a turn. What they say waits for its end.
- Checks alone bring no wakes every few minutes.
- A stop of the agent (Esc) ends its checks. The agent reads so with its next
  model call.
- A fork starts with no checks.

## Ending

The agent ends single waits with `end` and their labels, and all of them with
`done: true`. `/watch` lists
what is watched and `/watch off` ends it. An arming also ends by itself after
60 wakes. What is watched is saved with the session, so it goes on after
`/reload`, a restart and `/resume`.

A wake is a turn, and costs what a turn costs. A check that says nothing new
costs none. The plugin reads no file beyond its first 4 KiB.
