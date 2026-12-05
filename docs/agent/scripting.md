# Scripting

Part of the [agent guide](../agent.md). This page covers running rig
without the terminal view: one prompt at a time, from a pipe, or driven by
another program.

## One prompt

```bash
rig -p "fix the failing test"
```

`rig -p` answers one prompt and exits. The answer goes to stdout and
failures go to stderr.

### Piped input

- Text piped in follows the prompt: `git diff | rig -p "review this"`.
- Piped in without `-p`, it is the prompt. `rig` runs the terminal view
  only on an interactive terminal.
- Piped input is read until stdin closes. Give `</dev/null` for none.
- Piped input over 64 MiB, input that fails to read and input that is not
  UTF-8 are refused with exit code 2.

### Exit codes

| Code | When |
| --- | --- |
| 0 | The turn ended with an answer, a slash command succeeded, or a run restarted on a reload had nothing left to do. |
| 1 | The turn failed or ended with no answer, or a plugin such as the budget stopped its work, answer or not. |
| 1 | No model can be reached and none was named. |
| 1 | The agent did not start because `RIG_HOME/settings.toml` cannot be read, is not TOML or has a `[plugins]` table that does not read. stderr says why. |
| 2 | `rig -p` got no prompt and nothing was piped in. With no model to reach either, that is said first, with 1. |
| 2 | A slash command was refused. |
| 2 | A plugin's settings table does not read. |
| 2 | Piped input is over 64 MiB, fails to read or is not UTF-8. |
| 2 | `-m` named a model the catalog lacks or that does not connect ([Models](models.md#picking-a-model)). |
| 2 | `--tools` named a tool that does not exist. |
| 2 | `rig -r <id or name> -p` with no prompt found no turn to carry on ([Resuming](#resuming-a-session)). |
| 130 | The run was cut off, as by a signal or a reader of stdout that went away. |

A run of several turns exits with the worst of their codes. A launcher that
a signal such as SIGTERM ends exits as that signal says (143), while its
agent's `exit` line says 130.

### Slash commands

A prompt may be a slash command, such as `rig -p "/login chatgpt"`.

- A command that would open a list to pick from is refused, with the
  commands to type instead (`/model chatgpt/gpt-6.2-sol`). That covers
  `/model`, `/effort`, `/resume`, `/login` and `/fork at`.
- Text after a command that takes none (`/new hello`) is refused too.
- A prompt that starts with a path, `//` or a `/` and a space is no
  command, and goes to the model.

### What is printed

| Stream | On a terminal | Piped or redirected |
| --- | --- | --- |
| stdout | The answer's markdown, drawn and word-wrapped to the terminal's width (`COLUMNS`, else its size), with code lines kept whole | The answer's raw markdown, unchanged |
| stderr | Failures, warnings and each tool's progress lines (every notice for a slash command), and a dim row per tool call after the narration before it, fit to the width of the terminal stderr is | The same, with no narration and no row per tool call |

The rows for tool calls show on a terminal stderr whatever stdout is. A
shell call shows its command, one line per command line, wrapped. `read`,
`write` and `edit` show their path. Any other tool shows its name. Each is on one row.

`NO_COLOR` leaves out the colors.

## Resuming a session

`-r <id or name>` resumes a given session instead of starting a new one.

- It goes wherever an option goes, but not among a command's words or after
  `--`.
- `rig -r <id or name> <command>` runs a plugin's command in that session.
- `rig -r <id or name> -p` with no prompt goes on only with a turn a plugin
  carries on, such as a batch that waits, and prints its answer.
- A turn a quit, a signal or a crash cut short is stopped, not finished. So
  with nothing carried on, it exits 2.

A plugin may keep such a run going, sending the agent work over time
(`KeepRunning`). Each answer is then printed as it comes.

## Reloads in a headless run

A `-p` run in which a plugin asks for a reload waits for it and carries on
on the new build.

A `-p` or `--json` run whose launcher was replaced, by its own `/update` or
from outside, does not reload. It says so and goes on with its build, a
`-p` run ending as usual with its exit line. The next run starts the new
version.

## Driving rig from a program

To drive rig from a script or another agent, over pipes and nothing else:

| Command | What it does |
| --- | --- |
| `rig -p --json "task"` | Writes the run as JSON lines, ending with an `exit` line that carries the final answer |
| `rig --json` | Stays up, one request per line on stdin and one event per line on stdout, until stdin closes |
| `rig help-agents` | Prints the whole protocol, with a Python driver |

An editor can drive rig over the Agent Client Protocol instead, with the
optional [`rig-acp`](../../plugins/rig-acp) plugin.

## Helpers

The optional `rig_basics::helpers::HelpersPlugin` gives the model the
`helper` tool, which hands tasks to one-shot rig children and returns their
final answers.

- A call's tasks run four at a time while the rest wait their turn, or in
  order as a chain.
- Each runs for at most 600 seconds unless the call gives its own
  `timeout`.
- `[helpers] at_once` and `timeout_secs` in `settings.toml` change both.
  Each is at least 1.

What a child spends, its own helpers included, is the caller's as it
reports it. `/usage` shows it live as purpose `helper`, beside what each
agent and the agents below it spent.

A helper is a fresh `rig -p --json` in the same home, so plugins changed
since its parent started can give it another build. It gets its budget from
its parent ([Budget](terminal.md#budget)).
