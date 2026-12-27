# The kit, for builders

You write two files, `src/pNN_name.rs` and `src/pNN_name/tests.rs` (declare it with `#[cfg(test)] mod tests;`), and more under
`src/pNN_name/` if you need them. Do not touch `lib.rs`, `Cargo.toml` or the kit; if something is missing, ask.

The plugin uses only the public API of rig-harness, rig-ecs, rig-tools and rig-core. Its tests use only `crate::kit`: they say what a user,
a model or a tool sees, and **name no kernel type**, because the same tests will run on another kernel. A test that must name one says so in
a comment. Mark assertions that check a FREE line with a comment that starts with `Free:`.

```rust
use crate::kit::{Companion, Kit, Reply, json};

#[test]
fn a_the_call_runs_after_a_yes() {
    let mut run = Kit::new("pNN-a")                    // unique: names its directory and transcript
        .plugin::<MyPlugin>()                          // needs Default; else .setup(|app| { app.add_plugins(..); })
        .settings("[my_plugin]\nevery = 2")
        .with(Companion::asks("careful", "shell", "rm"))
        .start();
    run.say("clean up");
    run.reply("own", Reply::calls("shell", json!({ "command": "rm x" })));
    run.choose("Yes");
    run.finish("shell", "ok");
    assert!(run.last_asked("own").has("ok"));
}
```

**Nothing happens by itself.** Each act runs the app until it only waits for you. Never sleep.

| | |
|---|---|
| Models | `own` (every agent's), `strong`, `helper`, more with `.model("B")`. A plugin names them `kit/own` and so on. |
| Answer | `run.reply("own", Reply::..)` answers the oldest open request; `reply_about(model, text, ..)` one that says `text`; `run.will("own", [..])` answers the next ones at once; `stream` sends a piece; `reply_late` answers after a stop. Not answering is a model that never does. |
| `Reply` | `says`, `calls`, `.call`, `.cut()`, `.cut_in_call(tool, "{\"pa")`, `.without_reason()`, `.tokens(in, out)`, `overloaded()` (asked again after 2 s: `run.wait(3)`), `refused(why)`, `too_long()` |
| Requests | `asked(model)`, `last_asked(model)`: `.system`, `.messages`, `.tools`, `.agent`, `.has`, `.count`, `.before(a, b)`, `.result_of("shell")`; `waiting(model)` |
| Tools | `read`, `write`, `edit` are the real ones, in the run's own directory. `shell {command}` (may change things) and `grep {query}` (reads) wait for `finish(tool, text)`, `fail_call(tool, why)` or `finish_about(..)`; `.at_once("shell", ..)` answers by itself. A `shell` with `rm <files>` removes them when it ends well. More with `.reading_tool("fetch", "url")`, `.changing_tool(..)`. `started(tool)`, `cancelled(tool)`. |
| Other services | `let tracker = kit.outside("tracker")`; the plugin awaits `tracker.ask(what)` in a `Running` task, you answer with `finish("tracker", ..)`. Anything a plugin waits for must come through this, a tool, a model or the clock. |
| Files | `.file(path, text)`, `run.file(path)`, `write_file`, `remove_file` |
| User | `say`, `queue`, `stop`, commands with `say("/perf")`; `question()`, `choose(text)`, `choose_with(text, note)`, `tick(text, on)` then `confirm(note)`, `close_question()`, `confirm_late()`. Lists open as questions too. `.nobody_there()` |
| The screen | `conversation()`, `notices()`, `told(text)`, `input()`, `streaming()`, `sees(text)`, `busy()`, `turns()`, `used()` |
| Agents | `main` is the first; `add_agent("P")`, `say_to`, `stop_agent`, `conversation_of`. A plugin's agents go by their names, a second `scout` as `scout 2`. |
| Clock | `wait(secs)`, `wait_ms(ms)` in steps of 100 ms; `wait_until(secs, what, \|run\| ..)` for what comes through another thread, such as a file watch |
| Life | `kill()` or `quit()` (how it ended), then `restart()`, `restart_with(\|kit\| ..)` or `new_session(\|kit\| ..)`; `.option("replay", Some(id))`, `session()`, `ended()` when the app ended itself |
| Companions | `asks`, `refuses`, `holds(name, What::.., Until::..)`, `adds_section`, `drops_tool`, `says`, `lists`; `.only_for(agent)`, `.after(n)` lets the first n pass. Order in the kit is the order plugins are added in. |

**In the middle of a command.** Acts wait for what a plugin runs for real, such as a formatter. To stop it half way, let the script write
`started` and wait for a file that never comes, and wait for both the file and the process, as the script can write before its process is
listed: `run.act_until("it runs", |run| run.file("started").is_some() && !run.processes().is_empty(), |run| run.reply(..))`, then
`run.stop()`. A process started through rig-tools that outlives the app fails the test; `run.processes_end()` checks it earlier.

**Transcript.** A failing test prints everything seen from outside, in order. With `PILOT_TRANSCRIPTS=<dir>` every test writes its own to
`<dir>/<name>.txt`; a judge compares those of two kernels. So give each scenario one test that plays it as written, named by its letter.

**Good to know.** What the kernel stamps with the machine's clock follows the test's clock instead (`Started::at`, `StreamTiming`, `FirstStreamed`,
`Backoff`, `WakeAt`), but not the machine's clock itself: a time a plugin takes with `SystemTime::now()` or `Instant::now()`, the times in
effect records (a call that ran 30 s by the test's clock is recorded as 0 s), and when a conversation's entry was made stay behind. Keep your own times from Bevy's `Time`. One `Run` at a time per test (`drop` the first). A plugin that spawns things while the app runs says so with `ProvidedBy`,
if other plugins should know whose they are. The kit reminds agents of unfinished calls after 15 s, as rig does; `.reminds_after(60)` changes
it.

CI only: `bash /home/gsc/code/rig-trim-notes/pilot-ci.sh LANE COMMIT`. `rustfmt --edition 2024 src/lib.rs` is fine locally.
