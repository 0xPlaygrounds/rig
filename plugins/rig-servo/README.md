# rig-servo

An experimental window for the rig agent, drawn by the
[Servo](https://servo.org) browser engine from plain HTML, CSS and JavaScript
files you can edit while the agents work.

**Status: experiment.** It is not a member of the rig workspace and is not
published. It shows conversations, streams replies, sends prompts, switches
and stops agents, and reloads its interface. It has no pickers, slash
commands, approvals or attachments: use the terminal view for those.

## Use

Build the window's program once. It holds Servo, so it takes a while, and
needs [what Servo needs](https://book.servo.org/building/linux.html):

```sh
cargo build --release --locked --manifest-path plugins/rig-servo/shell/Cargo.toml --target-dir target/servo
mkdir -p ~/.rig/servo && cp target/servo/release/rig-servo-shell ~/.rig/servo/
```

Then install the plugin, a copy as for [rig-voice](../rig-voice/README.md#use),
and open the window. The plugin itself does not build Servo.

```sh
rsync -rlc --delete --exclude target --exclude Cargo.lock --exclude shell plugins/rig-servo/ ~/.rig/plugins/rig-servo/
rig plugin add rig_servo::ServoPlugin --path ~/.rig/plugins/rig-servo --crate rig-servo
rig --servo
```

`[servo]` in `settings.toml` may set `shell`, the program, and `ui`, the
directory of the interface.

## Change the interface

Edit the files in `~/.rig/servo/ui`, or have an agent do it, and save. There
is no build step. Rig copies the files, tries the copy out of sight, and shows
it if it works. The agents, the conversation and your unsent text are not
touched.

A copy works if, in a process of its own, it starts, shows a short
conversation and a streamed reply, sends what is typed into its text box when
Enter is pressed, shows another agent, and is drawn in more than one color.
What went wrong is shown in the window and written to
`~/.rig/servo/last-rehearsal.txt`, which an agent can read.

The last five versions that worked are in `~/.rig/servo/versions`. If one
fails in the window after all, by an error in what it does with a message, a
script that does not end, or a crash, Rig goes back to the one before it, at
last to the one this crate ships.

### What a page can do

Rig puts `rig` in front of the page's own scripts:

- `rig.listen(messages => …)` says that the page is ready. Each call gets a
  list of messages, drawn as one.
- `rig.send(action)` asks for something.

| Message | Fields |
| --- | --- |
| `hello` | `draft`: the unsent text. First, once |
| `agents` | `shown`: an id; `agents`: `id`, `name`, `parent`, `model`, `status`, `busy` |
| `items` | `agent`; `items` in place of all from item `at` on. An item's kind `k` is `user` (`text`, `from`), `text`, `thought` or `tool` (`name`, `args`, `output`, `failed`) |
| `live` | `text`, `thought` to add to the reply being written, or its start if `fresh`; `tools` |
| `notice` | `level`, `text` |

| Action | Fields |
| --- | --- |
| `prompt` | `agent`, `text` |
| `show`, `stop` | `agent` |
| `draft` | `text` |

`src/wire.rs` defines them.

## How it is built

```text
rig (agents, sessions, tools, keys)          rig-servo-shell (Servo)
  ServoPlugin ── messages, one JSON line ──▶ page
              ◀── four kinds of action ─────
```

- `src/view.rs` compares what the page was told with the ECS world and tells
  the difference. It waits until the page took the last of it, so a slow page
  gets fewer, larger updates and never a queue.
- `src/host.rs` runs the shell, checks and does what the page asks, and
  replaces what fails. `src/versions.rs` keeps the copies.
- `shell/` is a window with one Servo web view and a second one for the next
  interface. It has its own lockfile.
- `ui/` is the interface. `examples/agent.rs` is the agent with this window
  and rig-tui's, which the benchmark compares.

## What a page cannot do

An interface may be written by a model, so it gets no authority of its own.

- It can load only its own files and talk only to Rig: its origin exists
  nowhere else, its content security policy allows no other, and the shell
  refuses every other request and navigation.
- It asks for four actions. A prompt is always sent as text, never run as a
  slash command. Rig refuses anything else.
- The shell's process gets the variables it needs for the screen and fonts,
  and no others, so no keys. Links in the interface's directory are not
  followed.
- Text from models becomes DOM text. The page has no HTML parser for it.

What remains: a page shows what it likes and can send prompts as you. An
interface that lies, or that sends a prompt you did not write, passes the
rehearsal. So approvals are not shown in it: Rig treats the window as one
where nobody can answer, as it does `--print`. The shell runs as you, without
a sandbox, so a hole in Servo is a hole in your account.

## Measurements

[bench/README.md](bench/README.md).
