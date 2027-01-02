# The page

One small HTML, CSS and JavaScript client for the agents of several machines.
`Page` in `rig-nodes` handles the session protocol. It tells the page what
to show and takes what the page asks for. `rig node open` shows it
in a tab of the browser the person has. `tab/` is the page of that tab, which
holds versions of this one in frames and says what it hears to Rig.

An agent can edit the page: files in `$RIG_HOME/node/page` take the place of
those in `ui/`. A change is tried in the tab on made-up data, out of sight, and
offered only if it passed `traces/trial.js`, which is short. Scrolling, long chats
and the keyboard are tested for the shipped page alone. `$RIG_HOME/node/page-verdict.txt` says what
came of it. **Change to it** reloads the tab with the edited page.

**Only accept a page you trust.** The trial catches mistakes, not malicious
code. A page in use can read conversations, send messages and start or end
sessions as you. The browser's frame policy does not rule out network traffic,
including DNS, preconnect and WebRTC. In its own Chromium window, Rig also
restricts name resolution to its local addresses and disables non-proxied
WebRTC UDP. These switches do not apply to your browser.

Choose **Go back** above an edited page or press Ctrl+B then `b` to switch
versions. `rig node open --built-in` opens the shipped page independently
of the edited one. Going back does not undo anything the page already did.

```sh
node run.js                       # the client without a browser
node person.js                    # the boxes and the numbers, for a test that loses, kills and waits
node hands.js                     # the tab in Firefox, for a test of the plugin that runs it
```

Five rules keep the page apart from what is behind it:

- A target is an opaque string that `Page` made up. It refuses any other.
- What a person does is for what was in sight as they did it: an action names its agent, and a
  stop its turn. Once another agent is chosen the page is for that one, whatever still comes.
- `Page` keeps all that must outlive the page: whom the person looks at, and for each agent the
  draft and the messages in order. It is on disk before the tab is told that it was taken.
- Each thing the person did has a number. The tab says it again until it is taken, and `Page`
  takes each number once. Until then it is in `tab/stream.js`, in memory. A page
  that is loaded anew gives it to the next one of its tab, which tells Rig before anything else.
- The page cannot approve a call, pair a machine or change its own version.

The page owns the menu, session form and confirmations. It uses `rig.call` with
`{ op: 'session', action, ...fields }`. Use a null target for `choices`, `start`
and `started` with a machine `node`. A start takes `folder`, optional `model`
and a fresh `id`. Ask `started` with the same `id` to learn what became of it.
`close`, `fresh` and `end` name an agent by its target. `fresh` asks for
confirmation if the agent is busy. Only install pages you trust to make these calls.

Before `close` or `end`, the tab waits for the node to take the numbered
stream, including `draft`, `answer_draft` and `files` (the count in a tray).
`close` refuses unsent work. `end` with `sure: false` returns `asks` with the
session counts. If a listed agent has unsent work, `asks.unsent` describes it
by agent, kind and amount. Pass `asks.revision` back as `revision` with
`sure: true` to end anyway. Changed drafts ask again. The node first saves
unsent words through `keep`, as for Ctrl+C. If that fails, it does not stop
the session. File contents and selected choices do not enter history.

The outer tab can read the visible agent's virtual desktop with `POST /desktop`
and the same `x-rig-token` as `/call`. Send `{"target":"opaque key","after":null}`
first, then the last `x-rig-frame` string in `after`. Make only one request at a
time while visible. Discard the picture and cursor on a switch. A 200 holds a
whole PNG and `x-rig-size` gives the original desktop dimensions. The image can
be smaller to fit the link. An unchanged screen waits up to a second and returns
204. A missing or stale view returns 404. A replaced tab gets 403. The stream
accepts no keyboard or pointer input and does not show the person's screen.

## Settings

A settings request names a live agent by its opaque `world` key. The owner
reports the tables read by its installed plugins, not raw TOML. The frame
bridge calls the same operation as the command below. A `null` target asks
for the first local session. Without a local session the result is `gone`.

```js
const form = await rig.call(target, {op: 'settings'})
const update = await rig.call(target, {op: 'settings', revision: form.revision})
if (update.sections) render(update.sections)
```

```sh
printf '%s\n' '{"op":"settings"}' | rig node json call "$session"
printf '%s\n' '{"op":"settings"}' | rig node json --node "$machine" call "$session" "$agent"
```

Scripts pass JSON on stdin, at most 64 KiB. The result has `ok` with the
form or `error` with `why` and `text`. The page gets the form directly, or
its promise rejects with the error. An unchanged revision returns only
`revision`. Otherwise `sections` lists `{name, description, fields}`. Each
field has a `path` of literal keys, a `description`, `kind`, `choices`
(value and label pairs), `default`, `apply` (`now` or `reload`) and `secret`.
A missing `value` means the file has no public override. A null `default`
means no literal default is available. Secrets report only `set`, never a
stored value or default. Do not construct inputs for `unsupported` shapes.

An owner with `changes: true` accepts `set`, `reset` and `undo`. Supply the
full form's `revision` and the field's `path`, plus `value` for `set`. For
`undo` supply only the revision and only when the form has `undo: true`.
Each returns the new form. `conflict` means read it again. `history` holds
up to 32 edits in this running session, without values. Secret edits cannot
be undone. Settings that take effect on reload stay pending until then.

```js
const path = ['retry', 'max_retries']
const changed = await rig.call(target, {op: 'set', path, value: 3, revision: form.revision})
if (changed.undo) await rig.call(target, {op: 'undo', revision: changed.revision})
```

## Plugins

Ask the selected agent for `plugins`. Each row gives its `id`, `parent`,
`name`, `help`, `more`, `state`, `default`, running `on`, own `wanted`
setting, and `needs` listing what provided it. A `branch` can turn off a
whole group without changing its members' individual settings. Check `why`
before disabling an essential plugin. A `turn` writes the whole batch or
nothing. A `build` queues the session's normal rebuild and reload once idle.
`blocked` gives the owner's reason when it cannot rebuild. In that case a
`packaged` agent still accepts `turn` for included built-ins at the next start.
Disable switches marked `unavailable`. A plugin another plugin provides
can still run with its own switch off.

```js
const before = await rig.call(target, {op: 'plugins'})
const changes = [{id: 'rig_basics::fast::FastPlugin', on: true}]
const saved = await rig.call(target, {op: 'turn', revision: before.revision, changes})
if (!saved.blocked) await rig.call(target, {op: 'build', revision: saved.revision})
```

Poll `plugins` for `build` (`null` when idle, otherwise `{now, failed}`).
Cancel with `{op: 'run', line: '/reload cancel'}`. A failed build leaves
the previous agent running. `now` gives a safe diagnosis. Raw diagnostics
stay on its machine. Building requires Cargo and the plugin sources there,
even for a prebuilt agent.

For `rig-cli/prebuilt-agent`, generate the agent with `rig plugin check --build`
using every built-in the package should offer. Ship the same launcher and
agent with only the desired start-up choices in `settings.toml`. Build-only
extras stay registered even when omitted from the shipped file.

```sh
printf '%s\n' '{"op":"plugins"}' | rig node json --node "$machine" call "$session" "$agent"
```

## A part in a file of its own

A view, a command or a key of its own goes into a file in `ui/`, without a line in
`app.js`, `tab.js` or Rust. Write the file, and name it in `ui/parts.js`:

```js
import { mine } from './mine.js'
export const parts = [mine]
```

A part is a function. It gets `page`, and gives what it hooks into, all of it optional:

```js
export const mine = page => ({
  /** By the name of a message of Rig or of the tab, after the page itself has heard it. */
  hear: { mine(message) {} },
  /** In the list behind Ctrl+B and /, with a key of its own if that is free. With `args`, `does` gets the line. */
  commands: [{ key: 'g', name: 'say hello', group: 'Mine', does: () => page.write('hello') }],
  /** A key pressed in the line to write in, before the page looks at it. True if it was for this part. */
  key: (event, line) => false,
  /** What is in the line is about to be sent. True if this part took it, and then it is not. */
  takes: line => false,
  /** A row of a conversation that was just drawn: what Rig told, and its node to add to. */
  row(told, node) {},
  /** The agent in sight is another one, or something of it changed. */
  mark(agent) {},
})
```

`page` has `target` (the key of the agent in sight), `agent`, `agents`, `rows`, `line` (the
box to write in), `write(text, from, to)`, `send(message)`, `show(agent)`, `notice(text)`,
`put(target, text)` (before what is in the line of an agent that need not be in sight), `row(className, text)`, `call(target, request)` (asks the node, and is a Promise that fails with
`{ text, why }`), `commandsChanged()` after a part has other commands, `$` (an element by its id) and `over(node)`, which puts something
over the line, such as a list to choose from, and gives the function that takes it away.
Ask it each time, as all of it changes. Its looks go into `style.css` under a name of its own.

What a part sends, Rig has to know: an action is added in `Did` of `src/node/tab.rs`, and is
only sent by what the person did. The names of Rig's own commands and keys stay as they are.

## Session commands

An agent in `world` has `commands`, the bits of what its session understands
(`SessionCommand::capability` in `rig-nodes`), if its node tells them.
`page.lacks(target, bit)` says whether one is missing. A refused call says
nothing about the others.

What begins with `/` stays in the line, and a list over it shows the commands
that match by name or help. Enter and Tab complete the marked name. Enter runs
a command whose whole name is there, or one chosen with the arrows or a click.
Escape closes the list and keeps the words. Words such as `/hepl` that only look
like a command are refused and stay in the line, and the next Enter sends them.
A first word with another `/`, as `/home/me`, is a path and is sent at once.
Pasting opens no list. Escape closes a command's reply. Commands run as the
person, on the selected agent's own machine.

```js
const { commands } = await rig.call(target, { op: 'commands' })
const { notices } = await rig.call(target, { op: 'run', line: '/help' })
```

```sh
printf '%s\n' '{"op":"commands"}' | rig node json call "$session" "$agent"
printf '%s\n' '{"op":"run","line":"/help"}' | rig node json --node "$machine" call "$session" "$agent"
```

Each command has `name` (including the slash), `help`, and `args` (whether
it accepts text). `notices` contains immediate replies, not the eventual
result of background work. A lost reply may leave the result uncertain.

When a command opens a picker, type to filter it, press Enter to choose,
or Escape to cancel. In a part, call `page.checkPicker(target)` after a
command to show its choices. For a page of your own, read `picker` (null
when closed) and send the returned item IDs with the same revision:

```js
const { picker } = await rig.call(target, { op: 'picker' })
if (picker) {
  const { id, revision } = picker
  await rig.call(target, { op: 'cancel', id, revision })
}
```

For `choose`, include `items` (an array of IDs) and, if the picker accepts
free text, optional `text`. A changed list refuses an older selection.
When `/agents` selects an agent, `choose` returns `show`, the target key
for a page to display. Only the window that made the choice follows it.

## Questions

`await rig.call(target, {op:'question'})` returns `question`, null or the oldest
open question, with `id`, `title`, `text`, `choices` (id and label), `free`,
`multiple`, `inline`, `multiline`, `initial` and `allowed`. Send the question ID
and the chosen IDs, not their labels. An expired question is never answered.

```js
await rig.call(target, {op:'answer', question:id, choices:['yes'], text:'Once'})
```

```sh
printf '%s\n' '{"op":"question"}' | rig node json call "$session" "$agent"
```

A question holding a call can only be answered at the terminal unless you
write `tool_approvals = true` under `[page]` by hand in the session machine's
`settings.toml`. This lets every installed page and paired script answer it.

## Names, models and reasoning

Ctrl+B r renames the current agent, with a separate button for the session.
Ctrl+B m changes the agent's model. Look for “reasoning effort” to change
its effort. Read the choices again after changing the model.

```js
await rig.call(target, {op:'rename', name:'billing api'})
await rig.call(target, {op:'rename', session:true, name:'accounts'})
const { model, models, effort, efforts } = await rig.call(target, {op:'model_options'})
await rig.call(target, {op:'model', model:'ollama/qwen3'})
```

```sh
printf '%s\n' '{"op":"model","effort":"default"}' | rig node json call "$session" "$agent"
```

## Status line

Press `…` on the status line for the session, working directory, Rig version,
full model name and status items that did not fit. The owner supplies the
same plugin items as the terminal, excluding names hidden by `[status] hide`.
`await rig.call(target, {op:'status'})` returns `directory`, `version`, the
open `question` number or null, `hide` and `parts`. Each part has `name`,
`text`, `side`, `order` and `keep`. The owner sends up to 64 parts with at
most 1 KiB each and 16 KiB total in names and text.

## Plugin display

`await rig.call(target, { op: 'presentation' })` reports `hints`, `status` and
`animate` for the selected owner. Include `width` in columns (clamped to 20–240)
to run the owner’s transcript render systems instead. The reply gives plain
text `lines`, newest last, and `omitted`, the number of earlier lines outside
the 64 KiB tail. The shipped page offers this snapshot under `/plugin transcript`.

## Running work

`await rig.call(target, { op: 'work' })` reads the selected agent's `calls`,
`finished` details (exit or read line range), and `background.rows` (detached
commands and watches). Clocks are seconds on the owner. The page samples once
a second while visible, with at most one request outstanding. Each sample
has room for 32 foreground calls sharing 8 KiB of live output, 32 completed
calls with details and 32 background rows. The `omitted` counts report excess
foreground and background work. The regular transcript still has tool results.

Reasoning text the provider shows, arguments being received and calls cut off
before dispatch appear as notice rows. The owner also keeps the last 200
session and agent notices in their transcript positions across a reload.
These notices do not become messages to the model.

## New agent

Ctrl+B t asks for a name and a working directory. Both can be empty. A
relative path starts at the project on the session machine. An empty path
keeps the copied agent's working directory. The new agent starts without
the conversation. `made` is its key in the next list of agents.

```js
const { made } = await rig.call(target, {op:'create_agent', name:'review', folder:'tests'})
```

```sh
printf '%s\n' '{"op":"create_agent","name":"review","folder":"tests"}' | rig node json call "$session" "$agent"
```

## Desktop notifications

While the window is connected, its node asks the desktop to notify you
when a background agent asks a question or finishes work. The message
names the agent, not the content of the question. Set `notify = false`
under `[multiplexer]` on the session machine to disable this. Linux needs
`notify-send` and a notification service in the window node's environment.

## Agent and workspace keys

Alt+Up selects the newest item in the conversation and steps back. Alt+Down
steps forward. Escape clears the selection. With Forks and rewind enabled,
Enter branches at a selected message, even with modifiers held. A person's
message becomes the draft on a branch just before it. Without that plugin,
Enter returns to the line without sending it.
Plain Up walks the input history. Alt+PageUp and Alt+PageDown switch agents,
including helpers.

After Ctrl+B, `T` lists agents and active helpers. `A` includes idle helpers.
Filter by machine, name, number or status. `s` picks a destination for a
literal message without leaving the current agent or changing its draft.
`R` runs `/reload` on the selected session. Use `/update` from the command
list when that session provides it.

With `rig-workspaces` enabled on the owner, `w` opens the workspace picker,
`{` and `}` step through workspaces and `W` detaches. The window shows the
owner's active held terminal. The terminal and window share the workspace,
not independent copies. A paired page with access to the session can read
it and send input. Do not enter secrets in a shared terminal.

`rig.call(target, {op: 'terminal'})` gives `terminal`, either null or an
object with `name`, `id` and visible `text`. Send the same `id` with
`terminal_key` (`key` in Rig notation), `terminal_paste` (`text`) or
`terminal_size` (`cols`, `rows`). A detached view cannot send input to the
next attachment.

## Files with a message

Paste or drop files, or press `+` beside the message. Each agent has its own
list. A file with `…` is still uploading. Press its name to remove it. Send
after the uploads finish, with or without text. The owner takes up to eight
UTF-8 text files or PNG, JPEG, GIF and WebP pictures of at most 8 MiB each.
A model that does not read pictures gets their names instead.

For an editable page, send each file through `rig.call(target, {op:'put',
id, name, kind, at, more, data})`. Use a fresh ID per file, a filename without
a path, the MIME type, a byte offset starting at zero and up to 40 KiB of
base64 per call. Set `more` to false for the last part. The answer gives the
next offset and, on the final part, a sealed `id`. Put those IDs in `attached`
on the `prompt` action. They are valid once, on this agent and this session
run only, for an hour. Reloading the page before sending loses the selection.
`rig.call(target, {op:'image', row, at})` reads a saved image by row ID and
base64 offset, starting at zero, returning `kind`, `data` and `more`.
