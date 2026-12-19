# rig-voice

Voice control of the rig agent through a live model: OpenAI Realtime, Gemini
Live or Grok Voice. An open microphone, toggled with a key, streams to the
model; the model operates rig with a few general tools and speaks its answers.

**Status: working prototype, in development.** It is not yet a member of the
rig workspace: it builds as a user plugin, outside the workspace lints and
lockfile.

## Use

```sh
rig plugin add rig_voice::VoicePlugin --path plugins/rig-voice --crate rig-voice
```

`/reload`, then Ctrl+T opens and closes the microphone; the status line shows
`● mic <provider>`. `/voice [on|off|openai|gemini|xai]` does the same and
chooses the provider. The key is read from `RIG_HOME/auth/keys/<provider>.json`
(`/login <provider>`), else `OPENAI_API_KEY`, `GEMINI_API_KEY` or `XAI_API_KEY`.

`[voice]` in `settings.toml`: `provider`, `openai_model`, `gemini_model`,
`xai_model`, `voice`, `key`, `barge_in` (keep listening while a reply plays:
headphones), `gate` (how loud the microphone must be to send, default 350),
`instructions`, `mute`, and `clip` (a WAV file in the microphone's place, for
tests).

## How it is built

- `engine.rs`: one live session on its own thread, generic over rig-core's
  `Voice` machines. It gates the microphone by loudness, closes it while the
  speaker sounds, plays replies and hands tool calls to its holder.
- `plugin.rs`: the rig side. The model's tools are `run_command` (any slash
  command), `list_commands`, `send_prompt`, `type_text`, `press_keys`, `look`.
- `audio.rs`: the default microphone and speaker through `cpal`.
- `examples/probe.rs` speaks a clip to one provider and prints what it heard,
  said and called; `examples/devices.rs` checks the microphone and speaker.

## Known gaps

- No tool stops a running turn, and nothing keeps the model from quitting rig.
- The model starts with no knowledge of the session; `look` reads only the end
  of the drawn transcript.
- What was heard and said is shown as notices in the agent's transcript and
  saved nowhere; a reload or reconnect starts the model from nothing.
- GPT Live is not supported: it takes no tool list.
- The echo gate is untested beyond one laptop's speakers.
