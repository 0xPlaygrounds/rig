# Models and sign-in

Part of the [agent guide](../agent.md).

## Picking a model

`/model` opens a picker of the models you can use now:

- those of a provider whose key is exported or saved with `/login`,
- those of a sign-in,
- those of a local server that needs no key (Ollama, llama.cpp), listed last.
  They appear once `OLLAMA_API_BASE_URL` or `LLAMACPP_API_BASE_URL` names the
  server, or its key variable is set.

The picker opens on the current model, which it always lists. With no model
to list, it says how to get one.

`/model vendor/model` names any catalog model directly, such as a local one
at its default address. A model that does not connect, such as one with no
key, is refused and the current model stays.

`-m vendor/model` on the command line picks a model for that run only. It
uses the saved reasoning setting when that model takes it. When the model
does not connect, the run has no model, and a headless run exits 2.

## Reasoning

`/effort` sets the model's reasoning setting. It takes a level the model
lists, such as `high`, or a budget the model takes, such as
`/effort 4096 tokens`. On a model that takes a budget and no levels, `low`,
`medium` and `high` are budgets.

## Fast mode

`rig plugin enable rig_basics::fast::FastPlugin` adds `/fast`. `/fast on` asks
for faster answers at a higher price, for this agent alone; `/fast off` ends
it, and `/fast` changes it. New agents, subagents too, start without it. The
status line says `fast` while it is on. A model that offers none refuses it.

| Models of | What is asked for |
| --- | --- |
| OpenAI, ChatGPT, Codex | the `priority` tier, Codex's Fast |
| Anthropic | `speed: "fast"` |
| Claude Code | its fast mode, paid from usage credits on a subscription |

Claude Code changes speed only as it starts, so the next turn starts it again
and reads the conversation anew. When it leaves fast mode off, a notice says
why. Costs are shown at the standard prices.

## What a new session starts with

A new session starts with the model and reasoning you last picked with
`/model` and `/effort`. The pick is saved once that model has answered. An
`/effort` is saved with a model you picked with `/model` or saved before.

They are saved as `[model]` in `RIG_HOME/settings.toml`:

```toml
[model]
default = "vendor/model"
effort = "high"   # or "default", "off", another level, or "1024 tokens"
```

- You may set both by hand. Rig rewrites only those two keys and keeps your
  comments.
- `effort` is read the way the starting model reads `/effort`. A value that
  is not `default`, `off`, a level or `<n> tokens` refuses the start and
  names the key. A value that model does not take is reset to its default
  with a warning.
- A project's `[model]` is not read.
- `-m`, an editor's choice over ACP and an automatic pick are never saved.

### The automatic pick

With nothing saved or named, the terminal view, a headless run and an
editor's new session all start on the same pick, the first of these that
exists:

1. The ChatGPT plan's latest frontier model, when you are signed in and your
   account offers it.
2. The first model a key or a sign-in reaches, in catalog order.
3. A local server's model.

The sign-in goes first because you signed in within rig, while an exported
key may be there for other tools.

The pick lands once the start is over, after MCP servers start and ChatGPT
says which models your account may use. A model you pick meanwhile stays.
With no model to reach, the terminal view shows
"no model: /login signs in, /model picks one", or only the `/model` half
with the sign-in plugin off.

## API keys

`/login` without arguments lets you pick the ChatGPT plan or a provider that
takes an API key.

`/login <provider>`, such as `/login anthropic`, asks for the provider's key,
hidden as you type or paste it.

- The key is saved in `RIG_HOME/auth/keys/<provider>.json`, readable by you
  alone.
- A saved key is used before the provider's environment variable
  (`ANTHROPIC_API_KEY`).
- With a saved key, the provider's other variables, such as a base URL, are
  not read.
- If the agent has no model yet, the model picker opens on the provider's
  models.

`/logout` lets you pick what to remove of what `/login` stored, or takes its
name (`/logout anthropic`). Environment variables are never touched.

An exported provider key works in every home. A `/login` is per home
([Files](files.md#home-and-project)).

## The ChatGPT plan

A ChatGPT subscription can pay for the model calls instead of an API key.

### Signing in

`/login chatgpt` opens your browser on the ChatGPT sign-in page and shows
its URL in case the browser does not open. The page returns to a one-shot
listener on `127.0.0.1` port 1455, or 1457 when 1455 is taken.

It shows a code to enter at `https://auth.openai.com/codex/device` instead,
as `/login chatgpt --device` does, in three cases:

- there is no graphical session (no `DISPLAY` or `WAYLAND_DISPLAY` on Linux
  and the BSDs),
- you are connected over SSH,
- both ports are taken.

Print mode prints the URL or code, so `rig -p "/login chatgpt"` signs in
without the terminal view. Esc or a second `/login` cancels a sign-in that
waits.

The pages the browser lands on tell you to return to rig. An app built on
rig's harness names itself there with `[login] app_name = "..."` in
`settings.toml`. An empty or blank name is refused.

A successful sign-in switches the agent to the plan's latest frontier model
for that session.

### The plan's models

Once signed in, `/model` lists the plan's models as `chatgpt/...`, marked
"(ChatGPT plan)". They are the models ChatGPT says your account may use.

- Rig asks once per run, when first needed, and once more if ChatGPT refuses
  a model it listed.
- Until ChatGPT answers, the models are marked as being checked.
- A timeout or an unavailable backend is retried up to twice, with a model
  call's waits. `[retry]` does not change this.
- If it still cannot be asked, the plan's models are refused with the
  reason. The next request asks again, after any wait ChatGPT asked for, and
  so does `/model` 10 seconds later.
- Only a failed sign-in asks you to sign in again.

### The credential

The credential is kept in `RIG_HOME/auth/chatgpt.json`, readable by you
alone. It is refreshed before a request when it has expired, so a long
session keeps working. Rig processes running at once take turns refreshing
it.

`/logout chatgpt` asks OpenAI to revoke it, then deletes it.

It is rig's own sign-in, separate from the Codex CLI's. A
`CHATGPT_ACCESS_TOKEN` in the environment, with `CHATGPT_ACCOUNT_ID`, is
used instead when set.
