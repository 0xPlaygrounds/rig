# The terminal view

Part of the [agent guide](../agent.md).

## Typing

The input takes several lines.

| Key | What it does |
| --- | --- |
| Enter | Sends the message |
| Shift+Enter, Alt+Enter, Ctrl+J, or `\` before Enter | Starts a new line |
| Up, Down | Move between lines, then through earlier prompts |
| Ctrl+P, Ctrl+N | Move the same way, even with a completion list open. Ctrl+P goes to the history from anywhere on the first line |
| Ctrl+A/E/K/U/W, Alt+B/F/D | The usual emacs editing keys |
| Ctrl+C | Clears the input |
| Ctrl+D on an empty input | Quits |
| Ctrl+V | Pastes the clipboard's image or text ([Attachments](#attachments)) |
| Alt+Up | Selects an earlier message or tool call |
| PageUp, PageDown, Shift+Up/Down | Scroll the transcript |
| Esc | Stops the running turn |

`/help` lists the commands.

## Prompt history

Up and Down walk the prompts sent before in this project, each once, the
shown conversation's first. They are kept in
`RIG_HOME/projects/<name>-<key>/tui/history.jsonl`.

- Up on the first line of your own text goes to its start. Only Up again
  from there shows an earlier prompt.
- Down past the newest prompt brings your text back.
- While an earlier prompt is shown unchanged, Up and Down keep walking the
  prompts, slash commands included. No completion list opens until you type
  or press Tab. While a turn runs, Tab queues it.
- Text you drop without sending goes into the history, so Up brings it
  back. That covers Ctrl+C and sending an earlier prompt in its place.
- While an earlier prompt is shown, the input's top row says "An earlier
  prompt · Down back to your draft" (or "to an empty input").

While [redaction](sessions.md#redaction) is on, every prompt Up brings back,
sent or not, shows its secrets and placeholders as `[REDACTED]`, and sending
it again sends `[REDACTED]`.

## Completion and commands

A leading `/` completes command names. `@` completes the paths of the shown
agent's working directory, skipping what `.gitignore` leaves out. Tab or
Enter takes the selected one.

Can't remember a command name? Type `/` and a word from its description.
When no name matches, **Help matches** lists commands whose help contains
that text, ignoring case. For example, type `/earlier`, select `/resume`
with the arrow keys, then press Tab to put `/resume ` in the editor. Press
Enter to open the session picker. In a help list, **only Tab completes**:
Enter submits what you typed, and Esc closes the list without changing it.

- A paste opens no list on its last word unless that word already names the
  selected item, so Enter sends it as pasted, or only closes its quote.
- A path that a space or trailing punctuation would cut is inserted quoted,
  `@"my notes.md"`. That is also how to type one by hand.

Some text that starts with `/` is no command and goes to the model as typed:

- a `/` followed by a space,
- a first word with another `/` in it, such as a path
  (`/etc/hosts: what is this?`) or `//x`.

A command you typed that is unknown or refused comes back in the input with
the reason. Enter on it unchanged sends it to the model as it is. Changed,
or cleared with Ctrl+C and typed again, it is a command again. A command
picked from a list or run by a key only shows the reason.

## The status line

While nothing is typed, the input's top row shows the keys and its bottom
row shows the status line:

- the model, the reasoning setting and the prompt-cache retention,
- what the agent is doing, and for how long
  ([If rig seems stuck](context.md#if-rig-seems-stuck)),
- the shown agent's tokens: uncached input, output
  and cache reads (`/usage` shows cache writes and reasoning),
- its cost: the provider's figure, else the catalog's list price, with `+`
  when some calls had no price,
- the context in use against the model's window. After a compaction it shows
  `?` until the next reply measures it (`ctx ?/1.0M`).

`/usage` breaks them down.

The status line is its own plugin, `rig_tui::status::StatusLinePlugin`, on
by default. `rig plugin disable rig_tui::status::StatusLinePlugin` leaves
the input's bottom row empty. That also takes away the model's name and
what the agent is doing.

### Hiding parts

`[status] hide` in `settings.toml` leaves single parts out by name:

```toml
[status]
hide = ["cost", "cache"]
```

The parts rig draws are `session`, `title` (a subagent's name), `model`,
`reasoning`, `cache_retention`, `status` (what the agent is doing),
`subagents`, `others` (other agents at work), `turn` (what the running turn
spent), `reload`, `copied`, `tokens`, `cache`, `cost`, `budget` and `context`.

- Another plugin's parts are hidden by their names in the same way. A name
  nothing draws does nothing.
- Hidden parts are only not drawn. Plugins still read them.
- With no agent, the line says `no agent`, which is no part.
- A hand edit applies at the next start. `/plugins` shows and hides parts at
  once.

While the status line is on, `/plugins` ends with a "Status line parts"
branch. It lists rig's parts by a short label, such as "Cost" or "Context
used", drawn yet or not, and another plugin's parts by name once they are
drawn.

- They are settings, not plugins. Each shows "shown" or "hidden".
- Enter on one writes `[status] hide` and changes the line at once, with no
  question when you leave.
- Unticking the branch hides them all.
- When `settings.toml` cannot be written, a notice says why and the row goes
  back.
- `/plugins defaults` shows every part again at once. Without a terminal it
  writes nothing and names the `hide` line to delete.

### Other rows and marks

| Plugin | What it does |
| --- | --- |
| Key hints, `rig_tui::hints::KeyHintsPlugin` | Lists the default keys in the top row. Disabled, only plugin-added hints, a question's keys, and a panel's "Esc gives them back" still show. |
| Sticky prompt, `rig_tui::sticky::StickyPromptPlugin`, on by default | Pins your most recent message over the top row of the transcript whenever it has scrolled off screen, and hides it again once that message is visible. |
| Activity, `rig_basics::activity::ActivityPlugin`, on by default | Besides the status, gives each tool call the shown agent left in the background, and each thing it waits on with `watch`, a row above the input: how long it has lasted, and what was last heard and when. |
| Working animation, `rig_basics::activity::animation::WorkingAnimationPlugin` | While the agent works, a small wave of six bars moves before what it is doing, and rig's mark in the welcome at the top of the transcript pulses with it. |

`[activity] animate = false` in `settings.toml` keeps the bars and the mark
still. With the working animation plugin off (`rig plugin disable` with that
path), the status has no bars, still says `thinking… 12s`, and the mark
stays still.

## Budget

The optional `rig_basics::budget::BudgetPlugin` bounds what a session
spends:

```bash
rig plugin enable rig_basics::budget::BudgetPlugin
```

`/budget 2.00` sets a limit in dollars and `/budget 500000 tokens` one in
tokens. `[budget] usd` and `tokens` in `settings.toml` set it for new
sessions.

- At the limit the running turns stop and new model calls are refused,
  naming `/budget`.
- A model call in flight then is cancelled. It counts what its provider
  reported, else an estimate, so the bill can pass the limit by about that
  call.
- After a stopped call whose spend is not known, the next model call is
  refused until you set `/budget` again.
- `RIG_BUDGET_USD` and `RIG_BUDGET_TOKENS` hold a run the same way, and
  their refusal names them.
- Dollars count only priced calls. A subscription model's call, such as a
  `chatgpt/*` one, has no price, so bound those by tokens.

## Typing while the agent works

Typing while the agent works is fine.

- **Enter steers the running turn.** The message goes with the model's next
  call, which no longer waits for the tool calls. Those that have not ended
  go on in the background, and a message brings each result.
- **Tab queues a follow-up.** It is sent when the turn would end.

Both wait under the transcript. Up on an empty input pulls the last waiting
message back to edit or cancel.

**Esc stops the turn** and puts the waiting messages back in the input.

- What the reply had streamed stays in the transcript, saved as stopped.
- A tool call cut while its arguments streamed stays as a row that says it
  never ran. The model later reads the reply's text and a note that the call
  never ran, never the call.

Messages still waiting when the agent exits come back when the session is
resumed.

## Attachments

`@path` attaches the file: its text, or, for a PNG, JPEG, GIF or WebP file,
the image when the model reads images.

- What counts is where the file is for the running rig: started in an SSH
  session or a container, it attaches the files it sees there. Only a path on
  a host of `[remote.hosts]`, such as `@bench:~/notes.md`
  ([Remote hosts](tools.md#remote-hosts)), is not attached: the agent is told
  to read it, if it has the `read` tool. In an app whose whole workspace is
  elsewhere, only what looks like a path is told so, not `@Makefile`.
- A reference that looks like a path (it has a `/` or an extension) with no
  file there, or one that cannot be read, is warned about with the reason.
  The model's message says the same, so the model knows it got no file.

Ctrl+V pastes the clipboard's image, a PNG, JPEG or WebP, as such a path,
through `wl-paste`, `xclip` or `pngpaste`. It pastes the clipboard's text
when it holds no image. Each image file dropped on the terminal becomes a
path too, also as a `file://` URL.

When a paste cannot work, it says why: the program that is not installed,
no clipboard reachable from this machine (over SSH, say), or a program that
did not answer within 5 seconds.

Pasted images are kept in `RIG_HOME/sessions/<id>/images/`.

## How the transcript is drawn

Answers are drawn as markdown, edits as diffs, and each built-in tool's
call in its own way.

- By default every call is drawn whole: its arguments and result, every
  diff and every note, nothing cut or folded.
- A call's row is tinted by where it stands: waiting, running, done or
  failed.
- Code is highlighted in the terminal's own palette, so it follows the
  terminal's theme.
- With `NO_COLOR` set, nothing is drawn in color.

A diff is drawn from what the session keeps of it. With
[redaction](sessions.md#redaction) on, a secret in it shows as a
placeholder. An edit whose diff holds a private key block shows its reply
instead, as one whose diff passes 256 KiB always does.

### Folded output

The optional [`rig_plugins::fold::FoldPlugin`](../../plugins/rig-plugins/fold.md) folds each
finished call to its header, its first lines (`[fold] head`, 4), a line
counting those left out, and its last lines (`[fold] tail`, 8). It is off by
default:

```bash
rig plugin enable rig_plugins::fold::FoldPlugin
```

- Ctrl+O (`[fold] key`) shows the call selected with Alt+Up whole, or every
  call when none is selected, and folds them again.
- A failed, stopped or running call stays whole.
- The model, the session log, `--json`, ACP and exports still get every
  line.

### Drawing a plugin's tools

A plugin draws its tools' calls with ordinary systems in
`rig_tui::TranscriptRender`, selecting inputs through
`rig_tui::RenderBatch::tools_mut` and writing their output lines. The
[plugin guide](../../crates/rig-harness/PLUGINS.md) covers the terminal
view.

## Copying

Dragging over the screen with the mouse copies what it covers when the
button comes up. The status line says `Copied 3 lines` until the next key or
click.

- The copy goes to the terminal (OSC 52) and to `wl-copy`, `xclip` or
  `pbcopy`. When the clipboard program is not installed, the first copy says
  so.
- Shift and a drag reach the terminal's own selection instead.
- Inside tmux, OSC 52 needs `set -g set-clipboard on`.
