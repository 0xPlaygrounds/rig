# Native Rig window

On Linux enable `rig_canvas::CanvasPlugin` and `rig_owner::OwnerPlugin` in the same build. On a graphical terminal, bare `rig` opens a native window. Use `rig --terminal` for the text interface. Each managed session runs separately. Closing a view is not stopping a worker.

The window starts in keyboard Insert. `Esc` enters Normal, `i` returns to editing. `SPC SPC` finds commands; `:new` starts a session, `gt` cycles, and `:connect <public-key>` attaches to a trusted host using iroh discovery. Use `rig host` with the host plugin for identity and gateway management. The pane title reports the selected session path.

In an empty Insert editor, type `/` for owner commands. Tab completes names. Normal-mode `/` still searches. Pasted or dictated drafts are literal, not executable commands.

For Grok voice, focus a **local** session and type `/login xai`, then Enter. Wait for the masked **API key for xai** picker before typing or pasting the key (Ctrl+V or Ctrl+Shift+V). Enter saves it in Rig's private login store. Do not put a key on the command line or in a message. Use `/logout xai` to forget it. For a deliberate remote sign-in, `:owner:login xai` targets the remote host, not local voice.

Voice is off by default. Voice reads the local `/login` keys for `xai`, `openai` and `gcp.gemini` before environment variables when connecting. Use `Esc`, then `:voice-provider grok` and `:voice` to listen. With provider credentials configured, use `:voice-provider gemini`, `:voice` and `:hush`. For hands-free startup, explicitly set both `RIG_VOICE_HANDS_FREE=1` and `RIG_VOICE_PROVIDER` (`gpt`, `gemini`, `grok` or `realtime`). This opts in to microphone capture and sending audio to the selected cloud provider. Do not put keys in arguments. `RIG_VOICE_INPUT_DEVICE` and `RIG_VOICE_OUTPUT_DEVICE` select audio devices. Check the mic indicator before speaking. Speech is conversational, independent of the keyboard mode.

The current client uses terminal-style owner transcripts; the older local-only Markdown overlay is not available for owner sessions.

## Control a running window

Start a trusted development window with `RIG_CANVAS_CONTROL=1 rig --canvas`. This grants **all processes running as your local OS user** access to the window's client commands, including microphone capture, sending drafts, reports and rebuilding from source. Leave it unset on shared or untrusted setups. There is no network listener. Quit the launcher and restart without the variable to revoke access.

Use `rig control --list` in the same Rig home. Choose the intended launcher PID explicitly. For example, if it is `1234`:

```sh
rig control 1234 status
rig control 1234 :voice-provider grok
rig control 1234 status  # wait for provider=grok_voice ready=true
rig control 1234 :voice on
rig control 1234 status
rig control 1234 :voice off
rig control 1234 :client:reload
```

Check `provider=grok_voice ready=true` and `mic_open=true` before speaking. `:voice on` requires a ready provider. Control accepts explicit `on` and `off`, not the keyboard's bare toggle. A dispatch reply does not mean a connection or rebuild succeeded. After a timeout check state before retrying. `status` reports `reload` progress and `window_pid`. The launcher ID survives a window reload.

Only Canvas commands are accepted. They use the window's current focus, not the calling agent's session. Finish open prompts and pickers in the window first. `status` and `:voice off` remain available. Never pass credentials or private text on the command line. The control interface does not type keys or answer approval prompts.

## Develop the window from inside Rig

Use a launcher built from this checkout with `RIG_SOURCE` set to its absolute path. Start a local session in that same checkout, for example `:client:new /home/me/code/rig`. Use a private development home so changes to the plugin set do not affect other installations.

1. Focus the local coding agent and run `:client:report-to` to pin it. A change of focus never redirects a report. Pin again if that owner restarts.
2. Reproduce the issue. Run `:client:report The overview selects the wrong row. Reproduce, fix and test it.` This sends the description, window context and a screenshot to the pinned agent. It becomes a message in that session, not a private annotation. Check what is visible first, including drafts and desktop panes. Use `:client:report --no-shot <description>` for text only. Mixed-session views and secret pickers can prevent capture. Use an image-capable coding model for screenshots.
3. Review the result. Run `:client:reload` to build and restart the **window**, not the focused owner. `:owner:reload` instead targets that owner, even on another machine. `:client:reload cancel` cancels a queued build, running build or waiting cutover. Finish open prompts or pickers to let a staged reload proceed.

Voice uses the same commands. For example: “Pin this local agent for bug reports”, “Send a bug report with a screenshot: the overview selects the wrong row. Fix it and run the tests”, then “Rebuild and reload this window.” A queued command is not proof that the build succeeded.

Compilation failure leaves the window running. If a trial fails before it signals startup, the launcher can start the previous build with the same handoff. This does not undo source changes or protect against later crashes. A reload does not replace the launcher itself.

The launcher holds up to 8 MiB of workspace state in memory during replacement. If it cannot accept the handoff, the window stays open. This is not a save file: quitting is different from reloading. The new window reconnects to the same owners, restores panes, drafts and editing state, and asks for outstanding request status without replaying commands. Missing outcomes can remain unknown. Hands-free listening reconnects to the selected provider; live audio, provider conversation history and the recent-speech ring are not transferred.
