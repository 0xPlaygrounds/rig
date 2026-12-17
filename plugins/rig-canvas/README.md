# Native Rig window

On Linux enable `rig_canvas::CanvasPlugin` and `rig_owner::OwnerPlugin` in the same build. On a graphical terminal, bare `rig` opens a native window. Use `rig --terminal` for the text interface. Each managed session runs separately. Closing a view is not stopping a worker.

The window starts in keyboard Insert. `Esc` enters Normal, `i` returns to editing. `SPC SPC` finds commands; `:new` starts a session, `gt` cycles, and `:connect <public-key>` attaches to a trusted host using iroh discovery. Use `rig host` with the host plugin for identity and gateway management. The pane title reports the selected session path.

Voice is off by default. With provider credentials configured, use `:voice-provider gemini`, `:voice` and `:hush`. For hands-free startup, explicitly set both `RIG_VOICE_HANDS_FREE=1` and `RIG_VOICE_PROVIDER` (`gpt`, `gemini`, `grok` or `realtime`). This opts in to microphone capture and sending audio to the selected cloud provider. Do not put keys in arguments. `RIG_VOICE_INPUT_DEVICE` and `RIG_VOICE_OUTPUT_DEVICE` select audio devices. Check the mic indicator before speaking. Speech is conversational, independent of the keyboard mode.

The current client uses terminal-style owner transcripts; the older local-only Markdown overlay is not available for owner sessions.
