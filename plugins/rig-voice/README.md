# rig-voice

Talk to agent 33, the orchestrator, through a live model: OpenAI Realtime,
Gemini Live or Grok Voice. An open microphone, toggled with a key, streams to
the model, which speaks and listens as 33: it directs every agent with 33's
tools and speaks its answers. Or, with no live model, through [speech to text
and text to speech](#without-a-live-model) around 33's own model.

**Status: working prototype, in development.** It is not yet a member of the
rig workspace: it builds as a user plugin, outside the workspace lints and
lockfile. CI formats, lints and tests it on its own (`cargo xtask verify
--check guard-voice`).

## Use

Rig refuses a plugin listed by path from inside another rig checkout than the
one the agent is built from, so install a copy in `RIG_HOME`. Copy without
file times: cargo would take an older copy for unchanged.

```sh
rsync -rlc --delete --exclude target --exclude Cargo.lock plugins/rig-voice/ ~/.rig/plugins/rig-voice/
rig plugin add rig_voice::VoicePlugin --path ~/.rig/plugins/rig-voice --crate rig-voice
```

`/reload`, then the talk key opens and closes the microphone; the status line shows
`● mic <provider>`. `/voice [on|off|openai|gemini|xai|pipeline]` does the same and
chooses the provider. The key is read from
`RIG_HOME/auth/keys/<provider>.json` (`/login <provider>`), else
`OPENAI_API_KEY`, `GEMINI_API_KEY` or `XAI_API_KEY`.

`[voice]` in `settings.toml`: `provider`, `openai_model`, `gemini_model`,
`xai_model`, `voice` (each provider speaks in a female voice unless one is
named: marin, Kore, Ara), `talk` (`hold`, the default: she listens for as long as the key to talk is down; `toggle`: a short press opens the
microphone until the next one), `barge_in` (keep listening while a reply plays:
headphones), `echo_cancel` (the same on loudspeakers, below), `gate` (how loud the microphone must be to send, default 350),
`instructions`, `mute`, `debug`, `record`, and `clip` (a WAV
file in the microphone's place, for tests).

On loudspeakers the microphone hears the reply, so it is closed while one
plays and you cannot speak over it. `echo_cancel = true` loads PipeWire's
echo canceller (`module-echo-cancel`, WebRTC) for as long as voice is on,
moves this rig's microphone and speaker streams to it and keeps the
microphone open. Your default devices and other programs' sound are not
touched, and the module is unloaded when voice closes; one left by a rig
that crashed is unloaded by the next. It needs `pactl`.

`/voice-config` lists `echo_cancel`, `barge_in`, `mute` and `gate` with their
values; `/voice-config echo_cancel on` sets one for this session, over the
settings file, and `/voice-config gate default` returns one to it. A running
voice session reopens with the change.

OpenAI uses semantic turn detection at default eagerness. To use silence
instead, set `turn_detection = { type = "server_vad", silence_duration_ms = 700 }`
under `[voice]`. This table replaces the default `audio.input.turn_detection`;
Gemini and xAI ignore it.

After interrupted replies or several utterances in a row, 33 gets one
quiet-time note listing the requests and tools already called (`recovered` in
the debug trace).

## The talk key

It works in any application, and is the fox's: turn on `rig_computer_use::FoxPlugin`.
She glows green while the microphone is open.

- **Hyprland:** choose one, `hl.bind("SUPER + D", hl.dsp.global("rig:talk"))` in a
  Lua configuration or `bind = SUPER, D, global, rig:talk` in one of the older kind.
- **KDE Plasma:** give "Talk to agent 33" a key in System Settings > Keyboard > Shortcuts, under Rig. It is
  listed once Rig ran with the fox there.
- **macOS:** Control+Option+Command+T, by its place on a US keyboard.

Anywhere, holding the fox still is holding the key, with the mouse or a finger. `/voice` alone does
what a tap of the key does.

## Without a live model

`/voice pipeline`, or `provider = "pipeline"` under `[voice]`, talks to 33's own
model instead, so 33 has all its tools. Your speech is transcribed and sent to
33 as your message, and its answer is read aloud a sentence at a time while it
streams.

- **Hold the talk key while you speak and let go to send. Or tap it, speak, and
  tap it again to send.** Starting to
  record stops what is being spoken. The microphone is open only in between, for
  at most 5 minutes. `/voice off` drops a recording.
- The status line shows `● rec`, `transcribing …` and `speaking`, or `voice` when
  it waits for you.
- 33's answers are spoken from when you speak to it until you type to it, those
  to news of work it gave other agents too. One that begins while you record is
  not. Code blocks, tables and links' addresses are skipped.
- The interrupt key, with 33 on screen, stops the speech too.

Both services speak OpenAI's audio endpoints, `/audio/transcriptions` and
`/audio/speech` with `response_format = "pcm"` (24 kHz, 16-bit mono). With no
tables they are OpenAI's, with the key saved by `/login openai` or in
`OPENAI_API_KEY`:

| | `[voice.stt]` | `[voice.tts]` |
| --- | --- | --- |
| `base_url` | OpenAI | OpenAI |
| `model` | `gpt-4o-transcribe` | `gpt-4o-mini-tts` |
| `voice` | | `marin` |
| `speed` | | 1 |
| `key_env` | | |

With another `base_url`, name its `model` and `voice`. Your OpenAI key is never
sent there: a server that needs a key gets the one in the environment variable
`key_env` names.

All local, both on [Speaches](https://speaches.ai), once its two models are
downloaded:

```toml
[voice]
provider = "pipeline"

[voice.stt]
base_url = "http://localhost:8000/v1"
model = "Systran/faster-distil-whisper-small.en"

[voice.tts]
base_url = "http://localhost:8000/v1"
model = "speaches-ai/Kokoro-82M-v1.0-ONNX"
voice = "af_heart"
```

Mixed, OpenAI hears and a local
[Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) speaks:

```toml
[voice]
provider = "pipeline"

[voice.tts]
base_url = "http://localhost:8880/v1"
model = "kokoro"
voice = "af_heart"
```

Any server with OpenAI's audio endpoints works. Of the other `[voice]`
settings, only `mute` applies.

## A call is a conversation with 33

The microphone always goes to 33, whichever agent is on screen, unless you
[picked another agent](../rig-node/README.md#talk-to-one-of-them) to talk to. The keyboard
goes to the agent on screen. There is one conversation, 33's, saved with the
session, whether you speak or type:

- **During a call**, what you type to 33, and the news it is sent, goes to the
  live model. A slash command still runs, and a message with an image still goes
  to 33's own model. A turn 33 is in when the call starts finishes first, and
  takes what is typed meanwhile.
- **With no call**, 33 answers with its own model and knows what was said.
- What was heard and said, and a line for each tool call, goes in 33's
  conversation. Look at 33 to read it. What is said while a turn of 33 runs is
  added when that turn ends.

On connect the live model is told what 33's own model is (its instructions, the
project's and yours from `AGENTS.md`), how to speak, `[voice] instructions`, the
agents, the selection and the end of the conversation. It has 33's tools below,
not the file, shell and web tools 33 has when you type: it gives that work to an
agent.

## Numbered agents

33 stays on the line while several coding agents work. The first
is agent 1; there is no need to say a number when working with just one.
Try “create an agent named api”, “switch to agent two”, “check the build”,
“switch back to one”, and later “what is two doing?” Switching changes the
terminal view without moving a task, interrupting work or reopening voice.
Looking at a sub-agent selects the top-level agent it belongs to for voice tasks.

- `/agent` or `list_agents` lists numbers, names, selection,
  directories, models, activity, sub-agents and open questions. Numbers
  survive `/reload` and resume. Closed numbers aren't reassigned.
- `/agent new [dir] [name] [model]` or `new_agent` (optional `directory`,
  `name`, `model`) creates without switching. Settings come from agent 1,
  or the oldest surviving agent, **not** whichever is on screen.
  The command takes whitespace-separated words; the tool accepts spaces
  in paths and names. Models are catalog names like `vendor/model`.
- A directory must exist. `~` and `~/…` start at home; other relative
  paths start at the session directory.
  An explicit `WorkDir` confines file tools and sets the shell's starting
  directory; it is not a shell sandbox. It does **not** reload project
  instructions: Rig's `AGENTS.md` section is shared across the session.
- `/agent N` or `switch_agent` with `agent: N` selects and shows N.
  The keyboard and voice use the same selection. A switch is never `/new`
  or `/resume`.
- `/agent rename NAME` renames the agent on screen, a top-level agent or
  one of its sub-agents. `/agent rename 2 NAME` and “Rename agent two
  to …” (`rename_agent` with `agent: 2`) rename a top-level agent by number
  without switching. Numbers, ids, work and history stay. A name has a
  letter in it and at most 40 characters.
- **Ctrl+B x**, F9 or `/agent close` closes the agent on screen. `/agent close 2`
  and “Close agent two” (`close_agent` with `agent: 2`) close by stable number
  without first switching. This retires the idle tree, not its saved conversation history.
  Resolve questions, finish or stop outstanding work and clear drafts first.
  The last agent cannot be closed. If the current tree closes, the next live
  number is selected, or the previous one at the end. See the [multiplexer
  model](../../docs/agent/multiplexer.md).

33 is a normal agent, which `VoicePlugin` adds with the agent bar: see
[the agent multiplexer](../../docs/agent/multiplexer.md).

## What the model can do

- `send_prompt` requires `agent` and `text`. 33 supplies the number
  intended when the person spoke, even if the view has since moved.
  The roster remembers the last recipient separately from the selection.
  `stop_turn` also requires `agent`: asking 33 to be quiet should
  leave agents working. `agent_status` and `read_conversation` take optional `agent`,
  defaulting to the selected agent. Status includes the last task,
  open or recent tools with arguments and the end of the latest reply.
- `run_command` for any slash command, `/quit` and `/reload` included. Nothing
  asks first.
- `read_conversation` for what the user and the agent said, and `look` for
  the screen. A list shows the first 1,500 characters of each message, or
  the text around a search's match, and says how many there are; `message`
  (the number in brackets) and `from` read one message in parts of up to
  6,000 characters, so a long answer or code block is read whole. News of
  an answer that was cut says so.
- `answer_question` with `question` (an id like `q7`), `choice` and/or `text`.
  Only a lone question can be answered without its id. `type_text` and
  `press_keys` operate on the screen at execution, not on a numbered root.
  A voice paste and its optional Enter go through the regular key filters
  before the next voice action. If the destination changes, Enter is refused;
  any text already entered stays put. Explicit key sequences can still move
  focus. An interrupted batch is not retried. Use `send_prompt` for a task
  meant for a particular agent, even if the view changes.
- History and the briefing identify Rig, plugin and agent messages by
  their recorded authors, even when the provider calls their role `user`.
  `look` reads the current input, but the status line is from the last draw.
- On a call too, 33 is told when work it gave ends, fails or asks a question.
  Work you gave an agent yourself is not announced. The live model is also told,
  silently, when you change the selection.

## Testing with a second voice

On Unix, two live providers can talk without microphones or speakers. Both
sessions incur provider charges. Use a **private** test home and a fresh,
short, absolute directory (mode 0700) for the two sockets. Set `[voice]`
`wire = "/absolute/dir"` in that home's settings.
Start Rig, turn voice on, and wait for `● mic` before starting the caller.
The caller reads only its provider's key environment variable. For example,
from the plugin directory:

```sh
cargo run --example caller -- xai grok-voice-latest /absolute/dir \
  /absolute/persona.txt /absolute/caller.jsonl --idle 20 --max-seconds 90
```

The persona file is plain text, for example:

> You're a developer at a keyboard you cannot use. Ask which agent is
> selected. Ask to switch to agent two. Ask what it is doing. Report whether
> 33 named agent two and described its state.

The caller starts speaking, waits for spoken replies, and ends with
`done {verdict, notes}`. It defaults to 20 seconds idle and 90 seconds total.
**Stop the call in Rig separately** with `/voice off`; the caller limits do not
limit Rig. The sockets `operator.sock` and `caller.sock` carry one 40 ms
frame per datagram (24 kHz mono s16le). Missing peers sound like silence;
a slow reader loses packets. Keep both traces private. Provider usage, when
reported in a non-audio frame, is copied to `t: "usage"` under `usage`
before the frame text is shortened. Don't count the same usage again from
`wire_received` or aggregate cumulative updates as deltas.

## Finding out what went wrong

The session's `voice` directory holds:

- `debug.jsonl`, unless `debug = false`: one JSON object a line with `at_ms`
  and `t`. `session_open` has the settings and the instructions with their
  briefing; `gate` each time the microphone's gate or the echo hold changed,
  with the loudness; `levels` every five seconds (frames, how many were sent,
  peak and mean loudness: what to choose `gate` from); `person_started`,
  `person_stopped`, `reply_started`, `reply_sounded` and `reply_ended` for
  latency; `heard` and `said`; `call`, `tool` (arguments, the result, how long
  it took) and `result_sent`; `note_sent`; `usage` where the machine reports
  it; `problem`; `session_over`; and `wire_startup`, `wire_sent` and
  `wire_received`, the provider's frames without their audio, which hold its
  own usage counts. It holds what was said and the session's briefing: treat
  it as the session itself.
- `mic-<time>.wav` with `record = true`: everything the microphone took in
  while it was open, sent or not. Off by default: it records the room.

The agent's side is in rig's effect log
(`rig plugin enable rig_basics::telemetry::effect_log::EffectLogPlugin`):
the prompts voice sent and what the agent did with them. Rig's traffic log
does not record websockets, so it shows nothing of a live session.

## How it is built

- `engine.rs`: one live session on its own thread, generic over rig-core's
  `LiveMachine<Link = LiveSocket>` machines. It gates the microphone by loudness, closes it while the
  speaker sounds, plays replies, hands tool calls to its holder, and passes
  notes to the model once it is silent.
- `pipeline.rs`: talking with no live model: its thread, the two services and
  what is read aloud; `sentences.rs` cuts an answer into what is said.
- `plugin.rs`: settings, `/voice`, the key, and what joins a call to 33.
- `trace.rs`: the debug trace.
- `audio.rs`: the default microphone and speaker through `cpal`, and the filter
  that keeps sound above the services' sample rates out of the speech.
- `examples/probe.rs` speaks a clip to one provider and prints what it heard,
  said and called; `examples/devices.rs` checks the microphone and speaker.

## Known gaps

- Checked with spoken test clips in a private rig on all three providers, not
  yet by a person at a microphone. The echo gate is untested beyond one
  laptop's speakers.
- A live session that the provider ends is replaced by a new one that knows
  only its instructions and the briefing. What was typed to 33 just before a
  session ends is answered by 33's own model, in writing.
- What a provider allows for the length of the instructions is not checked: a
  long `AGENTS.md` may be refused.
- The pipeline has not been tried with a real service, microphone or speaker.
  It has no voice activity detection, so you cannot speak over an answer without
  the key, and a transcriber may make words up from silence.
- GPT Live is not supported: it takes no tool list.

Run `cargo test` in `plugins/rig-voice` in this checkout for headless
switching and session-restore tests with an offline scripted model.
