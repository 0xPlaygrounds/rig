# WatchPlugin

`rig_plugins::watch::WatchPlugin` lets the rig agent wait for anything a
command can ask, such as a CI run, a deploy, a server, a job on another
machine or a file, and wakes it when that happens. It is on by default. Turn
it off with `rig plugin disable rig_plugins::watch::WatchPlugin`, in `/plugins`,
or in `$RIG_HOME/settings.toml`:

```toml
[plugins]
disable = ["rig_plugins::watch::WatchPlugin"]
```

The agent calls the `watch` tool and ends its turn:

```json
{ "add": [{ "label": "web", "check": "deployctl status web",
            "until": ["live"], "while": ["building", "deploying"] }] }
```

The command runs again and again, 5 to 45 seconds after its last answer: a
tenth of the time waited so far. It may take 30 seconds. The first line it
prints is read:

| first line | what happens |
|---|---|
| in `until` | The wait is over. The agent gets all the output. |
| in `while` | The wait goes on. |
| in neither, twice in a row | The agent gets the output, once for each such line. The wait goes on. |
| in neither, and no `while` was given | The wait goes on, such as while a queue drains. An end that is not listed is missed. |

A command that exits nonzero, takes too long or prints nothing is no answer.
The agent is told once that has lasted five minutes, and the command is still
tried. A command that hides its errors (`2>/dev/null || true`) hides them here
too.

- Each check is a call of the agent's own `shell` tool. Redaction, guards and
  the agent's directory apply, and an approval is asked for each one.
- Each wait has a row above the input: how long it has lasted, and what was
  last heard and when.
- Checks run while the agent is in a turn. What they say waits for its end.
- Waits are saved with the session and go on after a restart. A fork starts
  with none.
- `end` ends waits by label, and `/watch off` ends all. A stop of the agent
  (Esc) ends them too. `/watch` lists them.

A wake is a turn, and costs what a turn costs. A check that brings no news
costs none.
