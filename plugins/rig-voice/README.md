# rig-voice

Voice control of the rig agent through a live model: OpenAI Realtime, Gemini
Live or Grok Voice. An open microphone, toggled with a key, streams to the
model; the model operates rig with a few general tools and speaks its answers.

**Status: working prototype, in development.** It is not yet a member of the
rig workspace: it builds as a user plugin, outside the workspace lints and
lockfile.

## Use

Rig refuses a plugin listed by path from inside another rig checkout than the
one the agent is built from, so install a copy in `RIG_HOME`. Copy without
file times: cargo would take an older copy for unchanged.

```sh
rsync -rlc --delete --exclude target --exclude Cargo.lock plugins/rig-voice/ ~/.rig/plugins/rig-voice/
rig plugin add rig_voice::VoicePlugin --path ~/.rig/plugins/rig-voice --crate rig-voice
```

`/reload`, then Ctrl+T opens and closes the microphone; the status line shows
`● mic <provider>`. `/voice [on|off|openai|gemini|xai]` does the same and
chooses the provider; `/voice log` shows the voice log's panel while the
microphone is closed. The key is read from
`RIG_HOME/auth/keys/<provider>.json` (`/login <provider>`), else
`OPENAI_API_KEY`, `GEMINI_API_KEY` or `XAI_API_KEY`.

`[voice]` in `settings.toml`: `provider`, `openai_model`, `gemini_model`,
`xai_model`, `voice`, `key`, `barge_in` (keep listening while a reply plays:
headphones), `gate` (how loud the microphone must be to send, default 350),
`instructions`, `mute`, `panel_width`, and `clip` (a WAV file in the
microphone's place, for tests).

## What the model can do

- `send_prompt`, and `stop_turn` to interrupt the agent without leaving rig.
- `run_command` for any slash command. `/quit`, `/new`, `/resume`, `/update`
  and `/logout`, and Ctrl+D, go ahead only after the person answered a
  question about them aloud: rig refuses the first call, or the model asked
  in words that name the action.
- `read_conversation` for what the user and the agent said, and `look` for
  the screen. On connect the model is briefed on the session: the agent's
  state, the latest messages, and the end of the voice log.
- `answer_question` for a question rig asks; `type_text` and `press_keys`.
- Rig tells it when the agent's turn ends or fails and when a question opens.

What was heard, said and done is kept in `voice/log.jsonl` of the session's
directory, apart from the agent's conversation, and shown in a panel on the
right. It survives `/reload` and resuming the session, and its end briefs the
next live session, which otherwise remembers nothing.

## How it is built

- `engine.rs`: one live session on its own thread, generic over rig-core's
  `Voice` machines. It gates the microphone by loudness, closes it while the
  speaker sounds, plays replies, hands tool calls to its holder, and passes
  notes to the model once it is silent.
- `tools.rs`: the model's tools and the guard on session-ending actions.
- `log.rs`: the voice log, its file and its panel.
- `plugin.rs`: settings, `/voice`, the key, the briefing and the events.
- `audio.rs`: the default microphone and speaker through `cpal`.
- `examples/probe.rs` speaks a clip to one provider and prints what it heard,
  said and called; `examples/devices.rs` checks the microphone and speaker.

## Known gaps

- Checked with spoken test clips in a private rig on all three providers, not
  yet by a person at a microphone. The echo gate is untested beyond one
  laptop's speakers.
- A live session that the provider ends is replaced by a new one that knows
  only the briefing.
- The toggle key does nothing while a list or question is open.
- GPT Live is not supported: it takes no tool list.
- No tests in the crate; it is outside the workspace lints and lockfile.
