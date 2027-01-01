# rig-tui

The terminal view of the [rig coding agent](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-harness), and the
front of a run on an interactive terminal. `TuiPlugin` is `TuiViewPlugin`
(terminal, keys, frame) plus `DefaultScreenPlugin` (transcript, input), and
the default screen is built from the same public widgets a plugin places in
panels of its own. `status::StatusLinePlugin` draws the status line under the
input, leaving out the parts `[status] hide` in `settings.toml` names. A
plugin declares the parts it draws with `app.add_status_part(&item, "Label")`
(`AppStatusPartsExt`), so `/plugins` lists them to show and hide. The default keys listed over an empty input are a plugin of their own,
`hints::KeyHintsPlugin`, so a user can turn them off; plugins append their
own keys after them with `app.add_key_hint(KeyHint::new(..))` (`AppKeyHintsExt`). `sticky::StickyPromptPlugin` pins the most recent
user message scrolled above the top of a transcript pane over its top row, and
hides it while that message is visible. An app or test that adds the view
itself adds `TuiPlugins`, the view with such parts.

When no command name matches a leading slash and a word, the editor looks
in the help text registered with `add_command`. Tab inserts the selected
command. Enter in a help list still submits the original line.

On Linux and macOS the optional `WindowPlugin` (`window` feature) presents the same
screen in a native window. Enable it with `rig plugin enable rig_tui::WindowPlugin`,
then run `rig --window` or `rig --terminal`. The two use the same session
home, `TuiKeys` schedule, panel layout and frame composition. Bindings and
panels need no window-specific code. The window draws in JetBrains Mono,
which it carries, with the system's fonts for what that lacks. Ctrl+Shift+V or Shift+Insert pastes
text in the window. Ctrl+V keeps its image binding on both backends. On a
Mac Cmd+V pastes too, and Option types characters instead of being Alt, but
with the arrows, Enter, Backspace and Delete.
`TerminalWrite` sends terminal escape
sequences only to a terminal. A window started without a terminal cannot
supply one to an interactive `RunInTerminal` program.

With `rig --window` alone, **Keep Rig running** closes the main window
and microphone while the agents continue. Run `rig --window` to return.
Use `/window keep`, `/window quit` or `/window ask` to change what closing
does. `/quit` and Cmd+Q still exit.

`TerminalTitlePlugin` (`rig_tui::title`, on by default) tells the terminal when
a turn of an agent nothing spawned runs, as a shell does a command: OSC 133 marks (`C` as it starts, `D;1` as it fails or
`D;0` as it answers or stops, then `A` and `B`), a state report
(`133;S;activity=busy` or `reading`) for a multiplexer such as fux, and the
title (`rig · working`, `rig · idle`, `rig · error` only after a failed turn).
When the shell's marks carry a nonce, `mark_nonce_env` under `[title]` in
`settings.toml` names the variable holding it (for fux, `FUX_MARK_NONCE`).
Off, rig writes neither. `TuiPlugins` is `TuiPlugin` with it, for an app that
lists its own plugins.

A mouse drag copies text. Click twice for a word, path or URL, three times
for a logical line, or four times for a nonblank transcript block. Drag after
the last press to extend the selection by that unit. Transcript selections join
soft wraps; a popup uses only its own painted rows. A single click clears
the selection without copying.

Plugins add panels, transcript looks, status line items, key bindings, key hints
and completion without touching the view. The plugin guide points at an example of each
([PLUGINS.md](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-harness/PLUGINS.md#the-terminal-view)),
and the crate docs list every type. Transcript looks are systems in
`TranscriptRender`, ordered in `RenderSystems::Render`, `Decorate`, and `Edit`.
They select owned inputs from `RenderBatch` and write lines and named
contributions to `RenderOutput`. The batch includes the pane, source agent and
width; exports run the same systems with no pane. A cached item enters the
batch again when its inputs change; increment `RenderRevision.0` when anything
else a look reads changes, or when looks are added or removed at runtime.

For command output, use `ToolRender::command_lines(path)` instead of
`result_lines()`. Like the Cargo and shell looks, this recognizes unified
diffs, JSON and fenced code blocks. Supply a filename for syntax colors on
numbered listings. The view uses only captured text and the filename, never
opens the file, and leaves tool results unchanged. Unrecognized text, errors
and progress keep their ordinary presentation. Detection beyond diffs is
limited to successful results of at most 64 KiB.

A crate that also builds without the view puts its rig-tui code behind a
default `tui` feature. `rig_tui::ratatui` and `rig_tui::crossterm` are
re-exported. Without rig-tui the agent answers `-p` or piped stdin only. Tests
run the view without a terminal by adding the plugin and then `add_view`, put
keys in `PendingInput`, and read a frame from a `TuiTestScreen`.
