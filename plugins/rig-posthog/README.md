# rig-posthog

`rig_posthog::PosthogPlugin` logs a rig run to PostHog's
[LLM analytics](https://posthog.com/docs/ai-observability), so a session can be followed call by
call: each turn's model call as an `$ai_generation` naming the tools it called, each tool call as
an `$ai_span` under it, and the session as an `$ai_trace` from the user's prompt to the main
agent's last reply.

The launcher lists it off. Turn it on with:

```sh
rig plugin enable rig_posthog::PosthogPlugin
```

On, it sends nothing unless it has a project key.

It reads the records the kernel keeps rather than asking the model to log, so the log is
complete, costs no tool call, and holds no call the model did not make.

## How it works

rig's kernel sends an `EffectRecorded` message for every effect that settles. Each one carries
the tool name, the raw arguments, the outcome, the start and finish times, the disposition and
who decided it. Refused and failed calls are included. The plugin reads these records in `Last`
(after `StopTurnsOnExit`, before `SaveSystems`) and turns each turn's model call (purpose `turn`)
into an `$ai_generation` and each tool call into an `$ai_span`. When the app exits, it sends the
session's `$ai_trace`. Records whose disposition is `Superseded` (calls a retry replaced) are
skipped.

Events are posted to PostHog's `/batch` endpoint by a task on rig's tokio runtime, so no frame
waits on the network. Each frame with settled turns or tool calls sends one batch. When the app
exits (quit, `/reload`, session switch), the plugin waits up to 5 seconds for the last batch to
be sent.

## The events

The whole session is one trace: `$ai_trace_id` is the rig session id. Every event has a
`timestamp` (when the turn or call finished) and these properties:

| Property             | Value                                                      |
| -------------------- | ---------------------------------------------------------- |
| `distinct_id`        | The operator: `user@host` from `$USER` and the hostname    |
| `$session_id`        | The rig session id                                         |
| `$ai_trace_id`       | The rig session id too                                     |
| `$ai_span_id`        | The effect's id and start time                             |
| `$ai_latency`        | How long the model call or tool call ran, in seconds       |
| `$ai_is_error`       | Whether the turn or the call failed                        |
| `agent`, `turn`      | The rig agent's id and the turn it was in                  |
| `agent_name`         | `main` for the main agent, else the subagent's task title  |
| A capture's property | The value it found, once found (see [Captures](#captures)) |

### `$ai_generation`: a turn

| Property                                                          | Value                                                                      |
| ----------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `$ai_model`, `$ai_provider`                                       | The model the provider reported (else the one asked for), and the provider |
| `$ai_tools_called`                                                | The tools the reply called, comma-separated, such as `shell,read`          |
| `$ai_tool_call_count`                                             | How many calls the reply asked for                                         |
| `$ai_output_choices`                                              | The reply: its text, and each call with its command or arguments           |
| `$ai_stop_reason`                                                 | `stop`, `tool_use`, `max_tokens`, `error`, `aborted` or `other`            |
| `$ai_error`                                                       | The provider's error, when the turn failed                                 |
| `$ai_input_tokens`, `$ai_output_tokens`                           | The token counts                                                           |
| `$ai_cache_read_input_tokens`, `$ai_cache_creation_input_tokens`  | The cached part of the input tokens                                        |
| `$ai_input_cost_usd`, `$ai_output_cost_usd`, `$ai_total_cost_usd` | The cost, when rig priced the turn                                         |

A turn whose model call failed, or was stopped, is a generation too: `$ai_is_error` is `true`,
`$ai_stop_reason` is `error` (or `aborted`), `$ai_error` holds the error, and it has no output or
tokens. The session's trace then has `$ai_is_error: true`.

rig counts cached tokens in `input_tokens`, so every generation sets
`$ai_cache_reporting_exclusive: false`: PostHog would otherwise count them twice for Anthropic
models. `$ai_input` is not sent: the prompt carries the tools' output, which the plugin never
sends.

### `$ai_span`: a tool call

| Property          | Value                                                                                                                     |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `$ai_parent_id`   | The `$ai_span_id` of the generation that asked for the call                                                               |
| `$ai_span_name`   | The tool's name, as `tool`                                                                                                |
| `$ai_input_state` | The call's input: `{"command": …}` or its arguments                                                                       |
| `$ai_error`       | When it failed, as `error_kind`                                                                                           |
| `tool`            | The tool's name, such as `shell`, `read` or `exec`                                                                        |
| `command`         | For the tools that take one (`shell`, an MCP server's `exec`): the command line, redacted and cut                         |
| `arguments`       | For any other tool: its arguments as JSON, such as a `read`'s path or a `task`'s prompt, redacted and cut                 |
| `intent`          | What the model wrote in its reply before the call, such as "Let me find where the store is created"                       |
| `duration_ms`     | How long the call ran                                                                                                     |
| `success`         | `false` for refused, failed or skipped calls, and for commands that exit non-zero                                         |
| `error_kind`      | When it failed: `refused`, `exit_code`, `timed_out`, `signaled`, `killed`, `skipped`, or a tool error such as `not_found` |
| `exit_code`       | A failing command's exit code                                                                                             |

The `shell` tool answers a command that exits non-zero as a successful tool call. The plugin reads
the `ExitStatus` the tool publishes and logs such a call as failed, with `error_kind: exit_code`.

The kernel records each turn's model call before the tool calls of its reply. The plugin keeps
the text and the generation of each agent's last reply and puts them on the calls that follow
(`intent` and `$ai_parent_id`), up to that agent's next reply. A reply with no text clears the
intent. Reasoning is left out.

### `$ai_trace`: the session

Sent when the app exits, if the user asked anything.

| Property           | Value                                                                               |
| ------------------ | ----------------------------------------------------------------------------------- |
| `$ai_span_name`    | `trace_name` in the settings, `rig` by default                                      |
| `$ai_input_state`  | The user's prompts, as `[{"role": "user", "content": …}]`, each cut at 2000         |
| `$ai_output_state` | The main agent's last reply with text, as `[{"role": "assistant", …}]`, cut at 4000 |
| `$ai_latency`      | From the session's first record to its last, in seconds                             |
| `$ai_is_error`     | Whether the main agent's last turn failed                                           |

Only messages a user wrote count as prompts: a subagent's task, which its parent agent wrote, does
not. The prompts and the reply are kept with the session (saved resource `posthog.trace`), so
after a `/reload` or `/resume` the next exit sends the trace again with everything since the first
prompt.

## What is sent, and redaction

The plugin sends text written by the user and the model: the user's prompts, what the model wrote
in each reply, and each tool call's input. It never sends a tool's output, nor a turn's prompt
(`$ai_input`), which carries the tools' output: that is where file contents and the data of logs
and APIs show up.

The text it sends is redacted for secrets only. A prompt can quote an error message, a reply can
restate what the agent read, and a command can filter on a user's email. Send it only to a
PostHog project whose access matches that of what the agent reads.

- Every string goes through `rig_core::redact`, which replaces API keys, tokens, private keys and
  values assigned to secret-named variables (`GH_TOKEN=…`) with `[REDACTED]`.
- A `command` is cut after 1000 characters, each string of `arguments` after 500, an `intent`
  after 500, a prompt after 2000 and the trace's reply after 4000, each ending in `…`.
- A capture's value is sent as found.

## Key

The secret `posthog`: a PostHog project key (`phc_…`). Give it in the environment as
`RIG_SECRET_POSTHOG`. rig passes secrets to the agent's process only: no tool, shell command or
other child process can read them. The plugin does not prompt for it, so a run without the key
sends nothing and asks nothing.

## Settings

The `[posthog]` table of `RIG_HOME/settings.toml`:

```toml
[posthog]
# Where events go; PostHog US by default.
host = "https://us.i.posthog.com"
# The id of the project the key belongs to.
project_id = "12345"
# The trace's $ai_span_name.
trace_name = "triage agent"
```

`RIG_POSTHOG_PROJECT_ID`, when set and not empty, overrides `project_id`.

With `project_id`, the plugin adds a `posthog` section to the system prompt, and publishes a
`"PostHog trace"` `SessionLink` for an external session front such as
[`rig-linear`](../rig-linear): the link to the session's calls (`$ai_span`) in PostHog's activity
explorer (`/project/<id>/activity/explore`, filtered on `$session_id`, oldest first), which the
agent can cite instead of listing its calls.
The app's host is the ingestion host without `.i` (`us.i.posthog.com` → `us.posthog.com`).

## Captures

A capture finds a value in the session, without the model's help, and puts it on every event from
then on as the property it names: what the session is about, such as the issue it was given.

```toml
# The issue id in the first error tracking link of a user's prompt.
[[posthog.captures]]
property = "issue_id"
from = "prompt"
pattern = 'error[-_]tracking/([A-Za-z0-9-]+)'

# The first release a tracker's MCP server returns.
[[posthog.captures]]
property = "release"
from = "output"
tools = ["tracker-*__exec"]
pattern = '"version":\s*"(v\d+\.\d+\.\d+)"'
```

- `from = "prompt"` reads the messages a user wrote, not a subagent's task.
- `from = "output"` reads the text output of the tool calls whose names match one of `tools`
  (globs), or of every tool when `tools` is empty. Naming the tools keeps a file or log the agent
  reads from giving another value.
- `pattern` is a regular expression; the value is its first group, or its whole match when it has
  none.

The first value found is kept for the rest of the session (saved resource `posthog.captured`), so
it survives `/reload` and `/resume`. A capture never replaces a property the plugin sets itself.
A pattern or glob that does not parse refuses the run, naming the table.
