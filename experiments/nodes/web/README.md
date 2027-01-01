# nodes-web

An experiment: one small HTML, CSS and JavaScript client for agents on several
nodes, and the traces and broken edits every shell that shows it must handle
the same way. **It is a proposal, not current behavior.** It has no network, no
session and no real agent. All of its data is made up.

```sh
node run.js plain                  # no engine, no dependency
npm install --no-package-lock
node run.js chrome                 # the one installed; `npx playwright install webkit` for webkit
```

The `nodes-web` workflow runs it on pushes to `nodes/interface` and compiles
nothing. A push without a pull request starts none of the repository's gate.

## The seam

A trusted shell serves the page's files, puts `seam/host.js` before them, and
passes JSON both ways. The page gets `rig.listen(messages => …)` and
`rig.send(action)`.

| Told to the page | Fields |
| --- | --- |
| `world` | `nodes`: `name`, `why` it is unreachable or null; `agents`: `target`, `node`, `name`, `status` in words, `state` (`Idle`, `Working`, `Done`, `Waiting`, `Uncertain`, `Failed`, `Unknown`), `old` if that may have changed since, `busy`; `companion`: a target or null |
| `chat` | All of the conversation shown: `target`, `draft`, `place`, `items`, `pending`. An item's kind `k` is `user`, `text`, `thought` (each with `text`) or `tool`: `name`, `args`, `output` or null, and `status`: `running`, `done`, `failed`, `refused`, `uncertain` or `unclear`. Any may have `id`, `by` and `cut`. `first` is how many rows there are above `items` |
| `items` | `items` in place of all from `at` on, counted from the first row the page has |
| `older` | `target`, `items` to go above those the page has, `first` as in `chat` |
| `whole` | `target`, `id`, and all of that row as `item`, or `why` not |
| `live` | `text` to add to the reply being written, or its start if `fresh` |
| `pending` | `pending`: prompts not in `items` yet: `text`, `state` (`sending`, `refused`, `unknown`), `why` |
| `notice` | `level`, `text` |

| Asked by the page | Fields |
| --- | --- |
| `prompt`, `draft` | `target`, `text` |
| `show`, `stop` | `target` |
| `place` | `target`, `at`: where the person reads, in words of the page's own, given back with the next `chat` |
| `older` | `target`: the rows above those it has |
| `whole` | `target`, `id`: all of a row that is `cut` |

Three rules keep it independent of the protocol and of the engine:

- **A target is an opaque string the shell makes up.** The shell maps it to a
  node, session and agent. The shell refuses one it did not hand out.
- **The shell owns everything that must survive the page**: command IDs,
  cursors, reconnection, duplicates, drafts and the prompts on their way. A
  prompt ends its draft in the same step. The
  page can be replaced between a prompt and its receipt. `items` and `live`
  always belong to the last `chat`, so the shell drops what is late.
- **The page cannot approve, pair, retarget the companion, or change its own
  version.** The shell or the companion draws those. An agent can write this
  page, so the page must not approve that agent's calls.

`seam/shell.js` is the trusted half over the frozen protocol in
`experiments/nodes/transport` (`ea4f9fd7b`). It reads only granted targets,
drops a reply to an earlier selection, asks a session one thing at a time, asks
a busy one again without a word, refuses a
cursor JavaScript would round, and repeats a lost submission under its first
ID. `control.js` runs a client, this half and two made-up nodes together, and
plants one fault for each case to show that the case can fail.

`client.js` is a whole client: that half, the page in use, and how a version
takes its place. `screen()` reads from the page what a person can see, with the
digest of the version in use. `evidence` has every version tried, why it
failed, and whether it was ever shown. A test adapter uses these and not what
the page was told. `serve.js` offers the same over stdin and stdout to an
adapter in another language, which answers the requests for nodes itself.

`seam/play.js` states what an engine has to offer as a driver.
`drivers/plain.js` is a client with no engine, written apart from `ui/`. It
shows that the traces ask for nothing only a browser has.

## Daily use

`bench/` measures typing, scrolling and going between 20 agents while replies
grow, for the page in `ui/` and the one before it, `bench/before/`, in turn.
`bench/workload.js` has the workload and the targets, fixed before the first
run. `bench/daily.js` asks what must still work when only a part of a long chat
is laid out: to find, select, copy, hear and jump.

```sh
node bench/bench.js chrome         # or webkit
```

`node bench/bench.js chrome,servo` compares engines on one machine. Servo runs in
the program of PR 3951, as it was built there: `SERVO_SHELL` names it, and it
needs an X server and python3-xlib. Its keys come through that server and those of
Chrome through its debugging port, so read "key from outside" beside "key".

CI has no GPU, so compare the two pages and not these numbers with a desktop.
The newer page also shows less of each tool call, which is part of its gain.

## Two questions, kept apart

**Interface.** An agent can change the page while sessions go on, and no edit
in `traces/edits.js` reaches the page in use. It is refuted by a broken edit
that goes live, a good edit that is refused, or a page in use that is
disturbed.

**Scripting.** Headless JavaScript with granted capabilities does automations
that a small native API cannot do without new privileged calls. It is refuted
if the control does the same tasks. The control exists: `rig --json` takes
`send`, `stop`, `answer` and `state` from a program in any language. It has no
targets on other nodes, replay cursor or stable command ID, which the node
protocol adds for every client. So the order is: give that control the node
protocol, run the tasks with it, and embed a JavaScript engine only for tasks
that need one. Neither result decides the other, and a headless script never
uses the page's seam.

Tasks to develop with: ask two nodes and compare the answers; start the next
step when a turn ends, across a reconnect; stop a turn after a deadline; report
waiting approvals without answering them; react once to an event that is
replayed. The evaluator should keep unseen ones. Record tasks completed, new
privileged calls, start time, memory, and what a script reached without a grant.

## Approvals, proposed

Nothing here is built. Until it is, the web client cannot approve, and a test
adapter says `Unsupported`. The terminal approves.

- **Another surface.** The shell opens a window of its own for a decision. It
  is not in, over or a child of the page's view, loads nothing that can be
  edited, and shares no process with the page.
- **Another path.** The node's event goes to that window from the shell. The
  page is told only that an agent asked. The window shows node, session, agent,
  tool and arguments whole, as text, or says that it cannot and offers no
  approval.
- **A held decision.** The shell keeps the event as it came and builds
  `Approve` from that copy: target, `pending` and a fresh ID. No action of a
  page names a `pending`, and a page's action never reaches this code. The owner
  binds `pending` to one call and its arguments, and refuses it once stale.
- **A deliberate act.** It takes no focus from typing, has no default on Enter,
  ignores input for its first half second, and closes when the approval is
  settled, replaced, or its node is lost.

To be refuted by: a page that asks to approve; one that draws its own dialog
with other arguments; an approval replaced while the window is open; the same
title from two agents; Enter typed as it opens; a page that hangs meanwhile. In
each the node must see no decision, or only the one for what the window showed.

What it cannot stop is a page that lies about what the window means. The
protocol has `Approve` but no way to refuse one call, so refusing is
`Unsupported`. "Stop turn" is another action, says what it ends, and is never
offered as a refusal. Whether windows are told apart on a real desktop cannot be shown in CI.

## With `rig/nodes/2`, planned

The proposed protocol reads in pages and can leave a payload out. The trusted
half then follows one rule: **it acts only on what it has whole and
understands.** Nothing below is built.

- An event of an unknown kind, or a payload that is absent, cut or not what its
  digest says, is a row that says so. It offers no approval, is not spoken, and
  changes no status.
- While `through` is before `until`, the conversation is behind. It says so, and
  offers no approval, as a later page may settle it.
- A cursor is a generation and a decimal string. Within a generation it is
  compared as a `BigInt`, and never across two.
- A checkpoint replaces the view. Nothing in it is spoken or run. A prompt it
  leaves out is in omitted history, not lost.
- The page gets two things more: a mark where history is left out, and `older`
  to ask for it. It never gets a reference to a payload.

## Engines, on paper

Read on 31 December 2026. Sizes are downloads for Linux ARM64. Nothing here is
a measurement of speed.

| | Servo 0.9.0 | Chromium | System WebView (wry 0.58.3) |
| --- | --- | --- | --- |
| Ships as | Source build, linked in | The browser installed, 154 MB in Fedora, or CEF 158, 436 MB | The system's library, WebKitGTK 38 MB |
| A page that hangs | Restart the shell: one process | End the renderer | Separate web process, no portable way to end it |
| Sandbox | Off by default, off in PR 3951 | On by default | Off by default in WebKitGTK 4.1, and wry does not turn it on |
| Only its own files | Done in PR 3951 | `Fetch` over the debugging pipe; a complete block is unproven | Custom protocol; no portable hook for every request |
| Rehearsal out of sight, same engine | Done in PR 3951 | Headless, same program | No portable way; a private X server on Linux |
| Accessibility | In progress, absent from PR 3951 | AT-SPI, NSAccessibility, UIA | The system's |
| CI | About half an hour to build, then cached | Nothing to build | Compiles wry |

Build these, in this order:

1. **Servo**, because PR 3951 exists. Its rehearsal plays `traces/` instead of
   its own fixed steps, and its shell is otherwise unchanged.
2. **An installed Chromium** in app mode over its debugging pipe, with a
   profile of its own. It answers what Chromium would give before anyone pays
   for CEF. CEF follows only if Chromium wins and needing an installed browser
   is not acceptable.

wry waits. It is the smallest, but lacks a portable rehearsal and request
block. WebKit in `run.js` is Playwright's build: it shows whether the page is
portable, not that wry works.

## Comparing them

Planned, not built: `run.js` takes one engine and one seed. Same page, traces,
edits and runner, engines in random order within a repetition, seeds paired
between them.

- **Out at once:** a prompt sent twice or elsewhere, a broken edit that goes
  live, a request that leaves, a lost draft.
- **Then measured:** key to paint and streaming with 1, 100 and 500 items,
  memory of the process tree, time to a verdict, time to a working page after
  a hang and after a kill, size on disk.
- **Baselines:** the native window of `rig-tui` with PR 3951's `bench.py`, and
  `drivers/plain.js` for behavior. The native window needs the node protocol
  before it can play a trace. Until then it compares speed only.
- **By hand, on real hardware:** the accessibility tree, input methods on
  Wayland, scaling, a GPU, and ARM64 with 16 KiB pages. CI answers none of
  these.

## Known gaps

- A rehearsal guards against accidents. A hostile page can pass it, show what
  is not so, and prompt in the user's name.
- The probe does not see text covered by something that ignores the pointer,
  or in the color of its background.
- `host.js` carries an action in a request header, as Servo shows no body. How
  long a prompt may be in each engine is not known.
- The protocol has whole answers and no push, so `live` has no source yet, and
  the shell must poll. Nor does it list sessions: grants are given.
- A prompt can show twice for a moment, when its event arrives before its
  receipt. A snapshot that leaves out old prompts is taken at its word.
- `call` must end by itself. One that never does holds up `resume`.
- The link ends a reply of more than 512 KiB, so a conversation whose snapshot
  is longer can never be read.
- In WebKit, going back to a chat of 500 steps takes about 190 ms in CI, and the
  target is 100. Why is not known: it is not where the wheel is listened to.
- No pagination: `chat` carries the conversation whole.
- The evaluator has not seen these cases, and their author wrote the client.
